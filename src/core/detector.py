"""PatchCore anomaly detection engine."""

import logging
import os
import pickle
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from src.core import backbones
from src.core import features as feature_modules
from src.core import sampler as sampler_modules

LOGGER = logging.getLogger(__name__)


class PatchCore(torch.nn.Module):
    """Unsupervised anomaly detector using a frozen backbone and a patch memory bank."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device

    def load(
        self,
        backbone: torch.nn.Module,
        layers_to_extract_from: Sequence[str],
        device: torch.device,
        input_shape: Sequence[int],
        pretrain_embed_dimension: int,
        target_embed_dimension: int,
        patchsize: int = 3,
        patchstride: int = 1,
        anomaly_score_num_nn: int = 1,
        featuresampler: Optional[object] = None,
        nn_method: Optional[feature_modules.FaissNN] = None,
        **kwargs,
    ) -> None:
        """Configure the backbone, feature extractors, coreset sampler, and FAISS scorer."""
        self.backbone = backbone.to(device)
        self.layers_to_extract_from = list(layers_to_extract_from)
        self.input_shape = tuple(input_shape)
        self.device = device
        self.patch_maker = PatchMaker(patchsize, stride=patchstride)

        self.forward_modules = torch.nn.ModuleDict({})

        feature_aggregator = feature_modules.NetworkFeatureAggregator(
            self.backbone, self.layers_to_extract_from, self.device
        )
        feature_dimensions = feature_aggregator.feature_dimensions(self.input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator

        preprocessing = feature_modules.Preprocessing(
            feature_dimensions, pretrain_embed_dimension
        )
        self.forward_modules["preprocessing"] = preprocessing

        self.target_embed_dimension = target_embed_dimension
        preadapt_aggregator = feature_modules.Aggregator(
            target_dim=target_embed_dimension
        ).to(self.device)
        self.forward_modules["preadapt_aggregator"] = preadapt_aggregator

        self.anomaly_scorer = feature_modules.NearestNeighbourScorer(
            n_nearest_neighbours=anomaly_score_num_nn,
            nn_method=nn_method if nn_method is not None else feature_modules.FaissNN(False, 4),
        )
        self.anomaly_segmentor = feature_modules.RescaleSegmentor(
            device=self.device, target_size=self.input_shape[-2:]
        )
        self.featuresampler = (
            featuresampler
            if featuresampler is not None
            else sampler_modules.IdentitySampler()
        )

    def embed(self, data):
        """Extract patch embeddings for a tensor batch or an entire DataLoader."""
        if isinstance(data, torch.utils.data.DataLoader):
            extracted = []
            for batch in data:
                images = batch["image"] if isinstance(batch, dict) else batch
                with torch.no_grad():
                    input_image = images.to(torch.float).to(self.device)
                    extracted.append(self._embed(input_image))
            return extracted
        return self._embed(data)

    def _embed(self, images: torch.Tensor, detach: bool = True, provide_patch_shapes: bool = False):
        """Run the backbone, unfold local patches, align layers, and pool embeddings."""

        def _detach(tensors):
            if detach:
                return [x.detach().cpu().numpy() for x in tensors]
            return tensors

        self.forward_modules["feature_aggregator"].eval()
        with torch.no_grad():
            layer_outputs = self.forward_modules["feature_aggregator"](images)

        layer_features = [layer_outputs[layer] for layer in self.layers_to_extract_from]
        patched = [
            self.patch_maker.patchify(x, return_spatial_info=True)
            for x in layer_features
        ]
        patch_shapes = [item[1] for item in patched]
        layer_features = [item[0] for item in patched]
        ref_num_patches = patch_shapes[0]

        # Align deeper feature maps spatially to match the first hooked layer's grid.
        for i in range(1, len(layer_features)):
            _features = layer_features[i]
            patch_dims = patch_shapes[i]

            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:]
            )
            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1]
            )
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            layer_features[i] = _features

        layer_features = [x.reshape(-1, *x.shape[-3:]) for x in layer_features]
        pooled = self.forward_modules["preprocessing"](layer_features)
        pooled = self.forward_modules["preadapt_aggregator"](pooled)

        if provide_patch_shapes:
            return _detach(pooled), patch_shapes
        return _detach(pooled)

    def fit(self, training_data) -> None:
        """Extract normal training patch embeddings, subsample, and index in FAISS."""
        self._fill_memory_bank(training_data)

    def _fill_memory_bank(self, input_data) -> None:
        self.forward_modules.eval()

        extracted = []
        with tqdm.tqdm(
            input_data, desc="Extracting normal features", leave=False
        ) as data_iterator:
            for batch in data_iterator:
                images = batch["image"] if isinstance(batch, dict) else batch
                with torch.no_grad():
                    input_image = images.to(torch.float).to(self.device)
                    extracted.append(self._embed(input_image))

        all_features = np.concatenate(extracted, axis=0)
        subsampled = self.featuresampler.run(all_features)
        LOGGER.info(
            "Memory bank ready: %d -> %d patch embeddings (dim=%d)",
            len(all_features),
            len(subsampled),
            subsampled.shape[-1],
        )
        self.anomaly_scorer.fit(detection_features=[subsampled])

    def predict(self, data):
        """Return anomaly scores and pixel heatmaps for a DataLoader or tensor batch."""
        if isinstance(data, torch.utils.data.DataLoader):
            return self._predict_dataloader(data)
        return self._predict(data)

    def _predict_dataloader(self, dataloader):
        self.forward_modules.eval()

        scores = []
        masks = []
        labels_gt = []
        masks_gt = []
        with tqdm.tqdm(dataloader, desc="Inferring", leave=False) as data_iterator:
            for batch in data_iterator:
                if isinstance(batch, dict):
                    labels_gt.extend(batch["is_anomaly"].numpy().tolist())
                    masks_gt.extend(batch["mask"].numpy().tolist())
                    images = batch["image"]
                else:
                    images = batch
                batch_scores, batch_masks = self._predict(images)
                scores.extend(batch_scores)
                masks.extend(batch_masks)
        return scores, masks, labels_gt, masks_gt

    def _predict(self, images: torch.Tensor):
        images = images.to(torch.float).to(self.device)
        self.forward_modules.eval()

        batchsize = images.shape[0]
        with torch.no_grad():
            embeddings, patch_shapes = self._embed(images, provide_patch_shapes=True)
            embeddings = np.asarray(embeddings)

            patch_scores = image_scores = self.anomaly_scorer.predict([embeddings])[0]
            image_scores = self.patch_maker.unpatch_scores(
                image_scores, batchsize=batchsize
            )
            image_scores = image_scores.reshape(*image_scores.shape[:2], -1)
            image_scores = self.patch_maker.score(image_scores)

            patch_scores = self.patch_maker.unpatch_scores(
                patch_scores, batchsize=batchsize
            )
            scales = patch_shapes[0]
            patch_scores = patch_scores.reshape(batchsize, scales[0], scales[1])
            masks = self.anomaly_segmentor.convert_to_segmentation(patch_scores)

        return list(image_scores), list(masks)

    @staticmethod
    def _params_file(filepath: str, prepend: str = "") -> str:
        return os.path.join(filepath, prepend + "patchcore_params.pkl")

    def save_to_path(self, save_path: str, prepend: str = "") -> None:
        """Save the FAISS index and model metadata to ``save_path``."""
        os.makedirs(save_path, exist_ok=True)
        LOGGER.info("Saving PatchCore model to %s", save_path)
        self.anomaly_scorer.save(
            save_path, save_features_separately=False, prepend=prepend
        )
        patchcore_params = {
            "backbone.name": self.backbone.name,
            "layers_to_extract_from": self.layers_to_extract_from,
            "input_shape": self.input_shape,
            "pretrain_embed_dimension": self.forward_modules["preprocessing"].output_dim,
            "target_embed_dimension": self.forward_modules["preadapt_aggregator"].target_dim,
            "patchsize": self.patch_maker.patchsize,
            "patchstride": self.patch_maker.stride,
            "anomaly_score_num_nn": self.anomaly_scorer.n_nearest_neighbours,
        }
        with open(self._params_file(save_path, prepend), "wb") as save_file:
            pickle.dump(patchcore_params, save_file, pickle.HIGHEST_PROTOCOL)

    def load_from_path(
        self,
        load_path: str,
        device: torch.device,
        nn_method: Optional[feature_modules.FaissNN] = None,
        prepend: str = "",
        pretrained: bool = True,
    ) -> None:
        """Load a saved PatchCore model and its FAISS memory bank from ``load_path``."""
        LOGGER.info("Loading PatchCore model from %s", load_path)
        with open(self._params_file(load_path, prepend), "rb") as load_file:
            patchcore_params = pickle.load(load_file)

        # Backward compatibility with checkpoints saved under the old typo key.
        if (
            "anomaly_scorer_num_nn" in patchcore_params
            and "anomaly_score_num_nn" not in patchcore_params
        ):
            patchcore_params["anomaly_score_num_nn"] = patchcore_params.pop(
                "anomaly_scorer_num_nn"
            )

        backbone_name = patchcore_params.pop("backbone.name")
        patchcore_params["backbone"] = backbones.load(backbone_name, pretrained=pretrained)
        patchcore_params["backbone"].name = backbone_name

        self.load(
            **patchcore_params,
            device=device,
            nn_method=nn_method if nn_method is not None else feature_modules.FaissNN(False, 4),
        )
        self.anomaly_scorer.load(load_path, prepend)


class PatchMaker:
    """Unfolds 2D feature maps into overlapping local neighborhoods and scores them."""

    def __init__(self, patchsize: int, stride: int = 1) -> None:
        self.patchsize = patchsize
        self.stride = stride

    def patchify(self, features: torch.Tensor, return_spatial_info: bool = False):
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1
        )
        unfolded = unfolder(features)
        grid_shape = [
            int((s + 2 * padding - (self.patchsize - 1) - 1) / self.stride + 1)
            for s in features.shape[-2:]
        ]
        unfolded = unfolded.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded = unfolded.permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return unfolded, grid_shape
        return unfolded

    def unpatch_scores(self, x: np.ndarray, batchsize: int) -> np.ndarray:
        return x.reshape(batchsize, -1, *x.shape[1:])

    def score(self, x):
        was_numpy = isinstance(x, np.ndarray)
        if was_numpy:
            x = torch.from_numpy(x)
        while x.ndim > 1:
            x = torch.max(x, dim=-1).values
        return x.numpy() if was_numpy else x
