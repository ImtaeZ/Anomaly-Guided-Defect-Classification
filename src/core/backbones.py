"""Backbone registry for PatchCore feature extraction.

Supports the original PatchCore CNN baseline (``wideresnet50``) alongside
three Vision Transformer architectures (``dinov2``, ``vit``, ``swin``).
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import timm
import torch
import torchvision.models as tv_models


@dataclass(frozen=True)
class BackboneSpec:
    """Configuration for a registered feature-extraction backbone."""

    name: str
    family: str
    description: str
    default_layers: Tuple[str, ...]
    default_embed_dim: int
    builder: Callable[[bool], torch.nn.Module]


def _load_wideresnet50(pretrained: bool) -> torch.nn.Module:
    weights = tv_models.Wide_ResNet50_2_Weights.DEFAULT if pretrained else None
    return tv_models.wide_resnet50_2(weights=weights)


def _load_timm_transformer(model_name: str, pretrained: bool) -> torch.nn.Module:
    """Load a timm Transformer with dynamic input-size support when available."""
    try:
        return timm.create_model(
            model_name,
            pretrained=pretrained,
            dynamic_img_size=True,
        )
    except TypeError:
        return timm.create_model(model_name, pretrained=pretrained)


BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "wideresnet50": BackboneSpec(
        name="wideresnet50",
        family="CNN (Baseline)",
        description="WideResNet-50-2 (original PatchCore backbone)",
        default_layers=("layer2", "layer3"),
        default_embed_dim=1024,
        builder=_load_wideresnet50,
    ),
    "dinov2": BackboneSpec(
        name="dinov2",
        family="Self-Supervised ViT",
        description="DINOv2 ViT-Small/14 (timm: vit_small_patch14_dinov2.lvd142m)",
        default_layers=("blocks.7", "blocks.11"),
        default_embed_dim=384,
        builder=lambda pretrained: _load_timm_transformer(
            "vit_small_patch14_dinov2.lvd142m", pretrained
        ),
    ),
    "vit": BackboneSpec(
        name="vit",
        family="Supervised ViT",
        description="ViT-Base/16 (timm: vit_base_patch16_224)",
        default_layers=("blocks.7", "blocks.11"),
        default_embed_dim=768,
        builder=lambda pretrained: _load_timm_transformer(
            "vit_base_patch16_224", pretrained
        ),
    ),
    "swin": BackboneSpec(
        name="swin",
        family="Hierarchical Transformer",
        description="Swin-Base (timm: swin_base_patch4_window7_224)",
        default_layers=("layers.1", "layers.2"),
        default_embed_dim=512,
        builder=lambda pretrained: _load_timm_transformer(
            "swin_base_patch4_window7_224", pretrained
        ),
    ),
}


def list_backbones() -> List[str]:
    """Return the list of supported backbone names."""
    return list(BACKBONE_SPECS.keys())


def get_spec(name: str) -> BackboneSpec:
    """Look up a backbone specification by name."""
    if name not in BACKBONE_SPECS:
        available = ", ".join(list_backbones())
        raise ValueError(f"Unknown backbone '{name}'. Choose from: {available}")
    return BACKBONE_SPECS[name]


def load(name: str, pretrained: bool = True) -> torch.nn.Module:
    """Instantiate a backbone model by name and attach ``model.name``."""
    spec = get_spec(name)
    model = spec.builder(pretrained)
    model.name = spec.name
    return model


def get_default_layers(name: str) -> List[str]:
    """Return the recommended intermediate layers for ``name``."""
    return list(get_spec(name).default_layers)


def get_default_embed_dim(name: str) -> int:
    """Return the recommended PatchCore embedding dimension for ``name``."""
    return get_spec(name).default_embed_dim
