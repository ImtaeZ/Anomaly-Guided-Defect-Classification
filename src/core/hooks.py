"""Intermediate-layer forward hooks and ViT/Swin spatial feature adapter."""

import math
from typing import Dict, List, Sequence

import torch


def reshape_to_spatial_4d(tensor: torch.Tensor) -> torch.Tensor:
    """Convert a hooked backbone output into a standard ``[B, C, H, W]`` map.

    Handles three layouts automatically:
    - CNN 4D feature maps ``[B, C, H, W]``: returned unchanged.
    - Channel-last 4D maps ``[B, H, W, C]`` (e.g. Swin): permuted to ``[B, C, H, W]``.
    - Transformer 3D token sequences ``[B, N_tokens, C]`` (e.g. ViT, DINOv2):
      strips leading non-spatial prefix tokens (``[CLS]`` and optional registers)
      and reshapes patch tokens into ``[B, C, H_p, W_p]``.
    """
    if isinstance(tensor, (tuple, list)):
        tensor = tensor[0]

    if tensor.ndim == 4:
        _, d1, d2, d3 = tensor.shape
        # Swin stages output channel-last [B, H, W, C] where H == W and C != H.
        if d1 == d2 and d3 != d1:
            return tensor.permute(0, 3, 1, 2).contiguous()
        return tensor

    if tensor.ndim == 3:
        batch_size, n_tokens, channels = tensor.shape
        grid_size = math.isqrt(n_tokens)
        n_spatial = grid_size * grid_size
        n_prefix = n_tokens - n_spatial
        if grid_size == 0 or n_prefix < 0:
            raise ValueError(
                f"Cannot reshape 3D token tensor of shape {tuple(tensor.shape)} into a 2D spatial grid."
            )
        patch_tokens = tensor[:, n_prefix:, :]
        return (
            patch_tokens.permute(0, 2, 1)
            .contiguous()
            .reshape(batch_size, channels, grid_size, grid_size)
        )

    raise ValueError(
        f"Unsupported feature tensor rank {tensor.ndim} with shape {tuple(tensor.shape)}."
    )


def _resolve_submodule(backbone: torch.nn.Module, layer_path: str) -> torch.nn.Module:
    """Resolve a dot-separated layer path such as ``layer2``, ``blocks.7``, or ``layers.1``."""
    return backbone.get_submodule(layer_path)


class LastLayerToExtractReachedException(Exception):
    """Internal control-flow signal to stop the forward pass after the final hooked layer."""


class ForwardHook:
    """Captures a layer's output as a 4D spatial tensor and optionally triggers early exit."""

    def __init__(
        self,
        hook_dict: Dict[str, torch.Tensor],
        layer_name: str,
        last_layer_to_extract: str,
    ) -> None:
        self.hook_dict = hook_dict
        self.layer_name = layer_name
        self.raise_exception_to_break = layer_name == last_layer_to_extract

    def __call__(self, module, module_input, output):
        self.hook_dict[self.layer_name] = reshape_to_spatial_4d(output)
        if self.raise_exception_to_break:
            raise LastLayerToExtractReachedException()
        return None


class NetworkFeatureAggregator(torch.nn.Module):
    """Runs a backbone up to the last requested layer and returns 4D spatial maps."""

    def __init__(
        self,
        backbone: torch.nn.Module,
        layers_to_extract_from: Sequence[str],
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layers_to_extract_from = list(layers_to_extract_from)
        self.backbone = backbone
        self.device = device
        self.outputs: Dict[str, torch.Tensor] = {}

        if not hasattr(backbone, "hook_handles"):
            self.backbone.hook_handles = []
        for handle in self.backbone.hook_handles:
            handle.remove()
        self.backbone.hook_handles = []

        last_layer = self.layers_to_extract_from[-1]
        for layer_name in self.layers_to_extract_from:
            hook = ForwardHook(self.outputs, layer_name, last_layer)
            target_module = _resolve_submodule(backbone, layer_name)
            if isinstance(target_module, torch.nn.Sequential):
                handle = target_module[-1].register_forward_hook(hook)
            else:
                handle = target_module.register_forward_hook(hook)
            self.backbone.hook_handles.append(handle)

        self.to(self.device)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.outputs.clear()
        with torch.no_grad():
            try:
                _ = self.backbone(images)
            except LastLayerToExtractReachedException:
                pass
        return self.outputs

    def feature_dimensions(self, input_shape: Sequence[int]) -> List[int]:
        """Infer channel counts for every hooked layer using a dummy input."""
        dummy_input = torch.ones([1, *input_shape], device=self.device)
        outputs = self(dummy_input)
        return [outputs[layer].shape[1] for layer in self.layers_to_extract_from]
