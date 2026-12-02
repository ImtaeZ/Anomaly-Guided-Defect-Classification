"""Offline unit tests for backbone loading, ViT/Swin spatial adaptation, and PatchCore round-trips."""

import numpy as np
import pytest
import torch
import torch.utils.data

from src.core import backbones
from src.core import detector
from src.core import hooks


def test_reshape_cnn_4d_passthrough():
    x = torch.randn(2, 64, 16, 16)
    out = hooks.reshape_to_spatial_4d(x)
    assert out.shape == (2, 64, 16, 16)


def test_reshape_swin_nhwc_to_nchw():
    x = torch.randn(2, 14, 14, 512)
    out = hooks.reshape_to_spatial_4d(x)
    assert out.shape == (2, 512, 14, 14)


def test_reshape_vit_3d_strips_cls_token():
    # 14x14 = 196 patch tokens + 1 CLS token = 197
    x = torch.randn(2, 197, 768)
    out = hooks.reshape_to_spatial_4d(x)
    assert out.shape == (2, 768, 14, 14)


def test_reshape_dinov2_3d_strips_cls_and_registers():
    # 16x16 = 256 patch tokens + 1 CLS + 4 registers = 261
    x = torch.randn(2, 261, 384)
    out = hooks.reshape_to_spatial_4d(x)
    assert out.shape == (2, 384, 16, 16)


def test_reshape_invalid_rank_raises():
    with pytest.raises(ValueError):
        hooks.reshape_to_spatial_4d(torch.randn(2, 384))


def test_unknown_backbone_raises():
    with pytest.raises(ValueError, match="Unknown backbone"):
        backbones.load("not_a_real_model", pretrained=False)


@pytest.mark.parametrize("backbone_name", backbones.list_backbones())
def test_backbone_hook_outputs_are_4d_spatial(backbone_name):
    """Every registered backbone hooks its default layers and outputs [B, C, H, W] maps."""
    model = backbones.load(backbone_name, pretrained=False).eval()
    layers = backbones.get_default_layers(backbone_name)
    aggregator = hooks.NetworkFeatureAggregator(model, layers, torch.device("cpu"))

    dummy_images = torch.randn(2, 3, 224, 224)
    outputs = aggregator(dummy_images)

    assert set(outputs.keys()) == set(layers)
    for layer in layers:
        feat = outputs[layer]
        assert feat.ndim == 4
        assert feat.shape[0] == 2
        assert feat.shape[1] > 0
        assert feat.shape[2] == feat.shape[3] >= 7


@pytest.mark.parametrize("backbone_name", backbones.list_backbones())
def test_patchcore_fit_predict_save_load_all_backbones(backbone_name, tmp_path):
    """Every backbone runs full PatchCore fit -> predict -> save -> load -> predict offline."""
    device = torch.device("cpu")
    layers = backbones.get_default_layers(backbone_name)
    embed_dim = backbones.get_default_embed_dim(backbone_name)

    torch.manual_seed(123)
    backbone = backbones.load(backbone_name, pretrained=False)
    model = detector.PatchCore(device)
    model.load(
        backbone=backbone,
        layers_to_extract_from=layers,
        device=device,
        input_shape=(3, 224, 224),
        pretrain_embed_dimension=embed_dim,
        target_embed_dimension=embed_dim,
        patchsize=3,
        anomaly_score_num_nn=1,
    )

    train_loader = torch.utils.data.DataLoader(torch.zeros(2, 3, 224, 224), batch_size=2)
    model.fit(train_loader)

    test_batch = torch.ones(1, 3, 224, 224)
    scores, masks = model.predict(test_batch)
    assert len(scores) == 1
    assert scores[0] > 0
    assert masks[0].shape == (224, 224)

    save_dir = str(tmp_path / backbone_name)
    model.save_to_path(save_dir)

    torch.manual_seed(123)
    reloaded = detector.PatchCore(device)
    reloaded.load_from_path(save_dir, device=device, pretrained=False)
    reloaded_scores, reloaded_masks = reloaded.predict(test_batch)

    assert np.allclose(scores, reloaded_scores, atol=1e-4)
    assert np.allclose(masks[0], reloaded_masks[0], atol=1e-4)
