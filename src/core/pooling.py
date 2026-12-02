"""Feature dimension pooling and pixel-level heatmap upsampling."""

from typing import List, Sequence, Tuple, Union

import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn.functional as F


class MeanMapper(torch.nn.Module):
    """Projects a flattened patch tensor to ``preprocessing_dim`` via 1D adaptive pooling."""

    def __init__(self, preprocessing_dim: int) -> None:
        super().__init__()
        self.preprocessing_dim = preprocessing_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features.reshape(len(features), 1, -1)
        return F.adaptive_avg_pool1d(features, self.preprocessing_dim).squeeze(1)


class Preprocessing(torch.nn.Module):
    """Maps each extracted layer's patch features to a shared embedding dimension."""

    def __init__(self, input_dims: Sequence[int], output_dim: int) -> None:
        super().__init__()
        self.input_dims = list(input_dims)
        self.output_dim = output_dim
        self.preprocessing_modules = torch.nn.ModuleList(
            [MeanMapper(output_dim) for _ in input_dims]
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        mapped = [
            module(feature)
            for module, feature in zip(self.preprocessing_modules, features)
        ]
        return torch.stack(mapped, dim=1)


class Aggregator(torch.nn.Module):
    """Combines multi-layer patch embeddings into a single ``target_dim`` vector."""

    def __init__(self, target_dim: int) -> None:
        super().__init__()
        self.target_dim = target_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # [N, num_layers, input_dim] -> [N, target_dim]
        features = features.reshape(len(features), 1, -1)
        features = F.adaptive_avg_pool1d(features, self.target_dim)
        return features.reshape(len(features), -1)


class RescaleSegmentor:
    """Upsamples patch-grid anomaly scores to image resolution and applies Gaussian blur."""

    def __init__(
        self,
        device: torch.device,
        target_size: Union[int, Tuple[int, int]] = 224,
        smoothing: float = 4.0,
    ) -> None:
        self.device = device
        self.target_size = target_size
        self.smoothing = smoothing

    def convert_to_segmentation(
        self, patch_scores: Union[np.ndarray, torch.Tensor]
    ) -> List[np.ndarray]:
        with torch.no_grad():
            if isinstance(patch_scores, np.ndarray):
                patch_scores = torch.from_numpy(patch_scores)
            scores = patch_scores.to(self.device).unsqueeze(1)
            scores = F.interpolate(
                scores, size=self.target_size, mode="bilinear", align_corners=False
            )
            upsampled = scores.squeeze(1).cpu().numpy()

        return [
            ndimage.gaussian_filter(score_map, sigma=self.smoothing)
            for score_map in upsampled
        ]
