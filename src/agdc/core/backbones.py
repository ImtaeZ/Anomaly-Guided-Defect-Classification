"""Backbone registry supporting classic CNNs, modern ConvNets, DINOv2/ViT, and lightweight edge models."""
from typing import Dict, List

import timm
import torch
import torchvision.models as models


def _load_torchvision(model_fn, pretrained: bool = True):
    """Loads a torchvision model compatible with both new weights API and legacy pretrained flag."""
    try:
        weights = "DEFAULT" if pretrained else None
        return model_fn(weights=weights)
    except TypeError:
        return model_fn(pretrained=pretrained)


def _load_dinov2(timm_name: str, hub_name: str, pretrained: bool = True):
    """Loads DINOv2 via timm (with dynamic_img_size=True for arbitrary resolutions like 224x224) or torch.hub fallback."""
    try:
        return timm.create_model(
            timm_name,
            pretrained=pretrained,
            dynamic_img_size=True,
        )
    except Exception:
        return torch.hub.load("facebookresearch/dinov2", hub_name, pretrained=pretrained)


def _load_timm_vit(model_name: str, pretrained: bool = True):
    """Loads a timm Vision Transformer with dynamic_img_size support when available."""
    try:
        return timm.create_model(
            model_name,
            pretrained=pretrained,
            dynamic_img_size=True,
        )
    except TypeError:
        return timm.create_model(model_name, pretrained=pretrained)


# Default intermediate layers to extract per backbone family
DEFAULT_LAYERS: Dict[str, List[str]] = {
    # Baseline CNNs
    "wideresnet50": ["layer2", "layer3"],
    "wideresnet101": ["layer2", "layer3"],
    "resnet50": ["layer2", "layer3"],
    "resnet101": ["layer2", "layer3"],
    "resnext101": ["layer2", "layer3"],
    "densenet121": ["features.denseblock2", "features.denseblock3"],
    "densenet201": ["features.denseblock2", "features.denseblock3"],
    # Modern ConvNets (ConvNeXt V1 & V2)
    "convnext_tiny": ["stages.1", "stages.2"],
    "convnext_small": ["stages.1", "stages.2"],
    "convnext_base": ["stages.1", "stages.2"],
    "convnextv2_tiny": ["stages.1", "stages.2"],
    "convnextv2_base": ["stages.1", "stages.2"],
    # Self-Supervised Vision Transformers (DINOv2)
    "dinov2_vits14": ["blocks.7", "blocks.11"],
    "dinov2_vitb14": ["blocks.7", "blocks.11"],
    "dinov2_vitl14": ["blocks.15", "blocks.23"],
    # Supervised Vision Transformers (ViT / DeiT / Swin)
    "vit_small": ["blocks.7", "blocks.11"],
    "vit_base": ["blocks.7", "blocks.11"],
    "vit_large": ["blocks.15", "blocks.23"],
    "vit_deit_base": ["blocks.7", "blocks.11"],
    "vit_swin_base": ["layers.1", "layers.2"],
    # Lightweight / Edge Backbones
    "mobilenetv3_large": ["blocks.2", "blocks.4"],
    "efficientnet_b0": ["blocks.2", "blocks.4"],
    "efficientnet_b3": ["blocks.2", "blocks.4"],
    "efficientnetv2_s": ["blocks.2", "blocks.4"],
    "efficientnetv2_m": ["blocks.2", "blocks.4"],
}


_BACKBONE_BUILDERS = {
    # Classic / Baseline CNNs
    "alexnet": lambda p: _load_torchvision(models.alexnet, p),
    "resnet50": lambda p: _load_torchvision(models.resnet50, p),
    "resnet101": lambda p: _load_torchvision(models.resnet101, p),
    "resnext101": lambda p: _load_torchvision(models.resnext101_32x8d, p),
    "resnet200": lambda p: timm.create_model("resnet200", pretrained=p),
    "resnest50": lambda p: timm.create_model("resnest50d_4s2x40d", pretrained=p),
    "resnetv2_50_bit": lambda p: timm.create_model("resnetv2_50x3_bitm", pretrained=p),
    "resnetv2_50_21k": lambda p: timm.create_model("resnetv2_50x3_bitm_in21k", pretrained=p),
    "resnetv2_101_bit": lambda p: timm.create_model("resnetv2_101x3_bitm", pretrained=p),
    "resnetv2_101_21k": lambda p: timm.create_model("resnetv2_101x3_bitm_in21k", pretrained=p),
    "resnetv2_152_bit": lambda p: timm.create_model("resnetv2_152x4_bitm", pretrained=p),
    "resnetv2_152_21k": lambda p: timm.create_model("resnetv2_152x4_bitm_in21k", pretrained=p),
    "resnetv2_152_384": lambda p: timm.create_model("resnetv2_152x2_bit_teacher_384", pretrained=p),
    "resnetv2_101": lambda p: timm.create_model("resnetv2_101", pretrained=p),
    "vgg11": lambda p: _load_torchvision(models.vgg11, p),
    "vgg19": lambda p: _load_torchvision(models.vgg19, p),
    "vgg19_bn": lambda p: _load_torchvision(models.vgg19_bn, p),
    "wideresnet50": lambda p: _load_torchvision(models.wide_resnet50_2, p),
    "wideresnet101": lambda p: _load_torchvision(models.wide_resnet101_2, p),
    "mnasnet_100": lambda p: timm.create_model("mnasnet_100", pretrained=p),
    "mnasnet_a1": lambda p: timm.create_model("mnasnet_a1", pretrained=p),
    "mnasnet_b1": lambda p: timm.create_model("mnasnet_b1", pretrained=p),
    "densenet121": lambda p: timm.create_model("densenet121", pretrained=p),
    "densenet201": lambda p: timm.create_model("densenet201", pretrained=p),
    "inception_v4": lambda p: timm.create_model("inception_v4", pretrained=p),
    # Modern ConvNets (ConvNeXt V1 & V2)
    "convnext_tiny": lambda p: timm.create_model("convnext_tiny", pretrained=p),
    "convnext_small": lambda p: timm.create_model("convnext_small", pretrained=p),
    "convnext_base": lambda p: timm.create_model("convnext_base", pretrained=p),
    "convnextv2_tiny": lambda p: timm.create_model("convnextv2_tiny", pretrained=p),
    "convnextv2_base": lambda p: timm.create_model("convnextv2_base", pretrained=p),
    # Self-Supervised Vision Transformers (DINOv2)
    "dinov2_vits14": lambda p: _load_dinov2("vit_small_patch14_dinov2.lvd142m", "dinov2_vits14", p),
    "dinov2_vitb14": lambda p: _load_dinov2("vit_base_patch14_dinov2.lvd142m", "dinov2_vitb14", p),
    "dinov2_vitl14": lambda p: _load_dinov2("vit_large_patch14_dinov2.lvd142m", "dinov2_vitl14", p),
    # Supervised Vision Transformers (ViT / DeiT / Swin)
    "vit_small": lambda p: _load_timm_vit("vit_small_patch16_224", p),
    "vit_base": lambda p: _load_timm_vit("vit_base_patch16_224", p),
    "vit_large": lambda p: _load_timm_vit("vit_large_patch16_224", p),
    "vit_r50": lambda p: _load_timm_vit("vit_large_r50_s32_224", p),
    "vit_deit_base": lambda p: _load_timm_vit("deit_base_patch16_224", p),
    "vit_deit_distilled": lambda p: _load_timm_vit("deit_base_distilled_patch16_224", p),
    "vit_swin_base": lambda p: _load_timm_vit("swin_base_patch4_window7_224", p),
    "vit_swin_large": lambda p: _load_timm_vit("swin_large_patch4_window7_224", p),
    # Lightweight / Edge Backbones
    "mobilenetv3_large": lambda p: timm.create_model("mobilenetv3_large_100", pretrained=p),
    "efficientnet_b0": lambda p: timm.create_model("efficientnet_b0", pretrained=p),
    "efficientnet_b7": lambda p: timm.create_model("tf_efficientnet_b7", pretrained=p),
    "efficientnet_b5": lambda p: timm.create_model("tf_efficientnet_b5", pretrained=p),
    "efficientnet_b3": lambda p: timm.create_model("tf_efficientnet_b3", pretrained=p),
    "efficientnet_b1": lambda p: timm.create_model("tf_efficientnet_b1", pretrained=p),
    "efficientnetv2_s": lambda p: timm.create_model("tf_efficientnetv2_s", pretrained=p),
    "efficientnetv2_m": lambda p: timm.create_model("tf_efficientnetv2_m", pretrained=p),
    "efficientnetv2_l": lambda p: timm.create_model("tf_efficientnetv2_l", pretrained=p),
    "efficientnet_b3a": lambda p: timm.create_model("efficientnet_b3a", pretrained=p),
}

# Keep _BACKBONES alias for backward compatibility
_BACKBONES = list(_BACKBONE_BUILDERS.keys())


def load(name: str, pretrained: bool = True) -> torch.nn.Module:
    """Loads a backbone architecture by name.

    Args:
        name: Key in `_BACKBONE_BUILDERS` (e.g., 'wideresnet50', 'convnext_tiny',
            'dinov2_vits14', 'mobilenetv3_large').
        pretrained: Whether to load pretrained weights (default True).
    """
    if name not in _BACKBONE_BUILDERS:
        raise ValueError(
            f"Unknown backbone '{name}'. Available backbones: {sorted(_BACKBONE_BUILDERS.keys())}"
        )
    model = _BACKBONE_BUILDERS[name](pretrained)
    model.name = name
    return model


def get_default_layers(name: str) -> List[str]:
    """Returns recommended intermediate extraction layers for a given backbone."""
    if name not in DEFAULT_LAYERS:
        raise ValueError(
            f"No default layers registered for '{name}'. Please specify layers explicitly."
        )
    return list(DEFAULT_LAYERS[name])
