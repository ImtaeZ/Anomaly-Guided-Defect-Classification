"""Unit tests for PatchCore fitting, prediction, saving, and loading."""

import numpy as np
import torch
import torch.utils.data

from src.core import backbones
from src.core import detector
from src.core import features as feature_modules
from src.core import sampler as sampler_modules


def _dummy_constant_dataloader(num_examples: int, shape):
    data = torch.ones((num_examples, *shape), dtype=torch.float32)
    return torch.utils.data.DataLoader(data, batch_size=2)


def _dummy_various_dataloader(num_examples: int, shape):
    images = torch.ones((num_examples, *shape), dtype=torch.float32)
    multiplier = torch.arange(num_examples, dtype=torch.float32) / float(num_examples)
    for _ in range(images.ndim - 1):
        multiplier = multiplier.unsqueeze(-1)
    return torch.utils.data.DataLoader(multiplier * images, batch_size=2)


def _standard_patchcore(image_dimension: int, num_nn: int = 1) -> detector.PatchCore:
    torch.manual_seed(0)
    backbone = backbones.load("wideresnet50", pretrained=False)
    model = detector.PatchCore(torch.device("cpu"))
    model.load(
        backbone=backbone,
        layers_to_extract_from=backbones.get_default_layers("wideresnet50"),
        device=torch.device("cpu"),
        input_shape=[3, image_dimension, image_dimension],
        pretrain_embed_dimension=256,
        target_embed_dimension=256,
        patchsize=3,
        patchstride=1,
        anomaly_score_num_nn=num_nn,
    )
    return model


def test_dummy_patchcore():
    image_dimension = 112
    model = _standard_patchcore(image_dimension)
    train_loader = _dummy_constant_dataloader(4, [3, image_dimension, image_dimension])
    model.fit(train_loader)

    test_images = torch.full((2, 3, image_dimension, image_dimension), 2.0)
    scores, masks = model.predict(test_images)

    assert all(score > 0 for score in scores)
    for mask in masks:
        assert mask.shape == (image_dimension, image_dimension)


def test_patchcore_on_dataloader():
    """Training inputs queried against their own memory bank should score near zero."""
    image_dimension = 112
    model = _standard_patchcore(image_dimension)
    train_loader = _dummy_constant_dataloader(4, [3, image_dimension, image_dimension])
    model.fit(train_loader)

    scores, masks, _, _ = model.predict(train_loader)

    assert all(score < 1e-3 for score in scores)
    for mask in masks:
        assert mask.shape == (image_dimension, image_dimension)


def test_patchcore_save_and_load_roundtrip(tmp_path):
    """Saved FAISS index, k-NN count, and predictions survive a full save/load round-trip."""
    image_dimension = 112
    model = _standard_patchcore(image_dimension, num_nn=3)
    train_loader = _dummy_constant_dataloader(4, [3, image_dimension, image_dimension])
    model.fit(train_loader)
    model.save_to_path(str(tmp_path), prepend="temp_")

    test_images = torch.full((2, 3, image_dimension, image_dimension), 1.234)
    original_scores, original_masks = model.predict(test_images)

    torch.manual_seed(0)
    reloaded = detector.PatchCore(torch.device("cpu"))
    reloaded.load_from_path(
        load_path=str(tmp_path),
        device=torch.device("cpu"),
        nn_method=feature_modules.FaissNN(False, 4),
        prepend="temp_",
        pretrained=False,
    )

    assert reloaded.anomaly_scorer.n_nearest_neighbours == 3
    reloaded_scores, reloaded_masks = reloaded.predict(test_images)
    assert np.allclose(original_scores, reloaded_scores, atol=1e-5)
    for orig_mask, new_mask in zip(original_masks, reloaded_masks):
        assert np.allclose(orig_mask, new_mask, atol=1e-5)


def test_patchcore_with_coreset_sampler():
    image_dimension = 112
    model = _standard_patchcore(image_dimension)
    model.featuresampler = sampler_modules.ApproximateGreedyCoresetSampler(
        percentage=0.1,
        device=torch.device("cpu"),
        number_of_starting_points=5,
        dimension_to_project_features_to=64,
    )

    train_loader = _dummy_various_dataloader(8, [3, image_dimension, image_dimension])
    model.fit(train_loader)

    test_loader = _dummy_various_dataloader(3, [3, image_dimension, image_dimension])
    scores, masks, _, _ = model.predict(test_loader)

    assert len(scores) == 3
    for mask in masks:
        assert mask.shape == (image_dimension, image_dimension)
