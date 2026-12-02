"""High-level training and evaluation runners for PatchCore experiments."""

import logging
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.core import backbones
from src.core import detector
from src.core import features
from src.core import sampler as sampler_modules
from src.datasets import DatasetSplit, MVTecDataset
from src.evaluation import metrics, utils

LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
    """Set a clean timestamped log format for CLI scripts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_dataloader(
    data_dir: str,
    category: str,
    split: DatasetSplit,
    resize: int,
    imagesize: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for a single MVTec AD category and split."""
    dataset = MVTecDataset(
        source=data_dir,
        classname=category,
        resize=resize,
        imagesize=imagesize,
        split=split,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def normalize_array(values: np.ndarray) -> np.ndarray:
    """Min-max normalize an array to ``[0, 1]``, safely handling constant arrays."""
    min_val = float(values.min())
    max_val = float(values.max())
    if max_val - min_val == 0.0:
        return np.zeros_like(values, dtype=np.float32)
    return (values - min_val) / (max_val - min_val)


def evaluate_predictions(
    scores: np.ndarray,
    segmentations: np.ndarray,
    test_dataloader: torch.utils.data.DataLoader,
    masks_gt: List,
    save_heatmaps_dir: Optional[str] = None,
) -> Dict[str, float]:
    """Compute image-level and pixel-level AUROC metrics and optionally save heatmaps."""
    scores = normalize_array(np.asarray(scores, dtype=np.float32))
    segmentations = normalize_array(np.asarray(segmentations, dtype=np.float32))

    dataset = test_dataloader.dataset
    anomaly_labels = [row[1] != "good" for row in dataset.data_to_iterate]

    if save_heatmaps_dir is not None:
        image_paths = [row[2] for row in dataset.data_to_iterate]
        mask_paths = [row[3] for row in dataset.data_to_iterate]

        def _image_transform(image):
            in_std = np.array(dataset.transform_std).reshape(-1, 1, 1)
            in_mean = np.array(dataset.transform_mean).reshape(-1, 1, 1)
            tensor = dataset.transform_img(image)
            return np.clip((tensor.numpy() * in_std + in_mean) * 255, 0, 255).astype(
                np.uint8
            )

        def _mask_transform(mask):
            return dataset.transform_mask(mask).numpy()

        utils.plot_segmentation_images(
            save_heatmaps_dir,
            image_paths,
            segmentations,
            anomaly_scores=scores,
            mask_paths=mask_paths,
            image_transform=_image_transform,
            mask_transform=_mask_transform,
        )

    instance_auroc = float(
        metrics.compute_imagewise_retrieval_metrics(scores, anomaly_labels)["auroc"]
    )
    full_pixel_auroc = float(
        metrics.compute_pixelwise_retrieval_metrics(segmentations, masks_gt)["auroc"]
    )

    anomalous_indices = [i for i, mask in enumerate(masks_gt) if np.sum(mask) > 0]
    if anomalous_indices:
        anomaly_pixel_auroc = float(
            metrics.compute_pixelwise_retrieval_metrics(
                [segmentations[i] for i in anomalous_indices],
                [masks_gt[i] for i in anomalous_indices],
            )["auroc"]
        )
    else:
        anomaly_pixel_auroc = float("nan")

    return {
        "instance_auroc": instance_auroc,
        "full_pixel_auroc": full_pixel_auroc,
        "anomaly_pixel_auroc": anomaly_pixel_auroc,
    }


def _build_sampler(coreset_ratio: float, device: torch.device):
    if coreset_ratio >= 1.0:
        return sampler_modules.IdentitySampler()
    return sampler_modules.ApproximateGreedyCoresetSampler(
        percentage=coreset_ratio, device=device
    )


def train_and_evaluate(
    backbone_name: str,
    data_dir: str,
    categories: Sequence[str],
    output_dir: str,
    layers: Optional[Sequence[str]] = None,
    embed_dim: Optional[int] = None,
    resize: int = 256,
    imagesize: int = 224,
    patchsize: int = 3,
    num_nn: int = 1,
    coreset_ratio: float = 0.1,
    batch_size: int = 8,
    num_workers: int = 4,
    device_name: str = "auto",
    seed: int = 0,
    save_model: bool = False,
    save_heatmaps: bool = False,
    pretrained: bool = True,
) -> List[Tuple[str, Dict[str, float]]]:
    """Fit PatchCore on normal training images and evaluate on the test split."""
    device = utils.resolve_device(device_name)
    resolved_layers = (
        list(layers) if layers else backbones.get_default_layers(backbone_name)
    )
    resolved_embed_dim = (
        embed_dim if embed_dim is not None else backbones.get_default_embed_dim(backbone_name)
    )
    pin_memory = device.type == "cuda"

    LOGGER.info("Device         : %s", utils.format_device_info(device))
    LOGGER.info(
        "Backbone       : %s (pretrained=%s, layers=%s, embed_dim=%d)",
        backbone_name,
        pretrained,
        resolved_layers,
        resolved_embed_dim,
    )
    LOGGER.info(
        "Config         : resize=%d, imagesize=%d, patchsize=%d, num_nn=%d, coreset=%.2f, seed=%d",
        resize,
        imagesize,
        patchsize,
        num_nn,
        coreset_ratio,
        seed,
    )

    summary: List[Tuple[str, Dict[str, float]]] = []
    for category in categories:
        utils.fix_seeds(seed)
        run_dir = os.path.join(output_dir, f"{backbone_name}_{category}")
        os.makedirs(run_dir, exist_ok=True)

        train_loader = build_dataloader(
            data_dir, category, DatasetSplit.TRAIN, resize, imagesize, batch_size, num_workers, pin_memory
        )
        test_loader = build_dataloader(
            data_dir, category, DatasetSplit.TEST, resize, imagesize, batch_size, num_workers, pin_memory
        )
        LOGGER.info(
            "Category [%s]  : %d train images, %d test images",
            category,
            len(train_loader.dataset),
            len(test_loader.dataset),
        )

        backbone = backbones.load(backbone_name, pretrained=pretrained)
        model = detector.PatchCore(device)
        model.load(
            backbone=backbone,
            layers_to_extract_from=resolved_layers,
            device=device,
            input_shape=train_loader.dataset.imagesize,
            pretrain_embed_dimension=resolved_embed_dim,
            target_embed_dimension=resolved_embed_dim,
            patchsize=patchsize,
            anomaly_score_num_nn=num_nn,
            featuresampler=_build_sampler(coreset_ratio, device),
            nn_method=features.FaissNN(on_gpu=False, num_workers=max(1, num_workers)),
        )

        t0 = time.perf_counter()
        model.fit(train_loader)
        fit_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        scores, segmentations, _, masks_gt = model.predict(test_loader)
        infer_seconds = time.perf_counter() - t1

        heatmaps_dir = os.path.join(run_dir, "heatmaps") if save_heatmaps else None
        result = evaluate_predictions(scores, segmentations, test_loader, masks_gt, heatmaps_dir)
        summary.append((f"mvtec_{category}", result))

        LOGGER.info(
            "Results  [%s]  : instance_auroc=%.4f | full_pixel_auroc=%.4f | anomaly_pixel_auroc=%.4f (fit=%.1fs, test=%.1fs)",
            category,
            result["instance_auroc"],
            result["full_pixel_auroc"],
            result["anomaly_pixel_auroc"],
            fit_seconds,
            infer_seconds,
        )

        utils.compute_and_store_final_results(
            run_dir,
            [[result["instance_auroc"], result["full_pixel_auroc"], result["anomaly_pixel_auroc"]]],
            row_names=[f"mvtec_{category}"],
        )

        if save_model:
            model.save_to_path(os.path.join(run_dir, "model"))

    return summary


def evaluate_saved_model(
    model_dir: str,
    data_dir: str,
    category: str,
    output_dir: str,
    resize: int = 256,
    imagesize: int = 224,
    batch_size: int = 8,
    num_workers: int = 4,
    device_name: str = "auto",
    seed: int = 0,
    save_heatmaps: bool = False,
    pretrained: bool = True,
    *,
    clip: bool = False,
    clip_compare: bool = False,
    clip_roi_threshold: float = 0.6,
    clip_roi_margin: float = 0.15,
    clip_anomaly_threshold: Optional[float] = None,
    clip_cache_dir: Optional[str] = None,
) -> Dict[str, float]:
    """Load a saved PatchCore model from ``model_dir`` and evaluate on ``category``."""
    if (clip or clip_compare) and category != "pill":
        raise ValueError("CLIP prompts are available for the pill category only.")
    if clip_compare and clip_anomaly_threshold is not None:
        raise ValueError("CLIP comparison requires classification without an anomaly score gate.")
    device = utils.resolve_device(device_name)
    utils.fix_seeds(seed)
    pin_memory = device.type == "cuda"

    LOGGER.info("Device         : %s", utils.format_device_info(device))
    LOGGER.info("Model dir      : %s", model_dir)

    test_loader = build_dataloader(
        data_dir, category, DatasetSplit.TEST, resize, imagesize, batch_size, num_workers, pin_memory
    )
    LOGGER.info("Category [%s]  : %d test images", category, len(test_loader.dataset))

    model = detector.PatchCore(device)
    model.load_from_path(
        load_path=model_dir,
        device=device,
        nn_method=features.FaissNN(on_gpu=False, num_workers=max(1, num_workers)),
        pretrained=pretrained,
    )

    t0 = time.perf_counter()
    scores, segmentations, _, masks_gt = model.predict(test_loader)
    infer_seconds = time.perf_counter() - t0

    os.makedirs(output_dir, exist_ok=True)
    heatmaps_dir = os.path.join(output_dir, "heatmaps") if save_heatmaps else None
    result = evaluate_predictions(scores, segmentations, test_loader, masks_gt, heatmaps_dir)

    LOGGER.info(
        "Results  [%s]  : instance_auroc=%.4f | full_pixel_auroc=%.4f | anomaly_pixel_auroc=%.4f (test=%.1fs)",
        category,
        result["instance_auroc"],
        result["full_pixel_auroc"],
        result["anomaly_pixel_auroc"],
        infer_seconds,
    )
    utils.compute_and_store_final_results(
        output_dir,
        [[result["instance_auroc"], result["full_pixel_auroc"], result["anomaly_pixel_auroc"]]],
        row_names=[f"mvtec_{category}"],
    )
    if clip or clip_compare:
        from src.classification.clip import ClipClassifier, classify_defects, compare_clip_inputs

        classifier = ClipClassifier(device, cache_dir=clip_cache_dir)
        dataset_rows = test_loader.dataset.data_to_iterate
        predictions = classify_defects(
            classifier,
            dataset_rows,
            scores,
            segmentations,
            output_dir,
            resize=resize,
            batch_size=batch_size,
            roi_threshold=clip_roi_threshold,
            roi_margin=clip_roi_margin,
            anomaly_threshold=clip_anomaly_threshold,
        )
        if clip_compare:
            compare_clip_inputs(
                classifier, dataset_rows, predictions, output_dir,
                batch_size=batch_size, roi_margin=clip_roi_margin,
            )
    return result
