"""Coreset subsampling strategies to compress the PatchCore memory bank."""

import abc
from typing import Union

import numpy as np
import torch
import tqdm


class IdentitySampler:
    """No-op sampler that keeps every extracted patch embedding."""

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        return features


class BaseSampler(abc.ABC):
    """Base interface for feature subsamplers."""

    def __init__(self, percentage: float) -> None:
        if not 0 < percentage <= 1:
            raise ValueError("Percentage value must be in (0, 1].")
        self.percentage = percentage

    @abc.abstractmethod
    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        pass

    def _store_type(self, features: Union[torch.Tensor, np.ndarray]) -> None:
        self.features_is_numpy = isinstance(features, np.ndarray)
        if not self.features_is_numpy:
            self.features_device = features.device

    def _restore_type(self, features: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        if self.features_is_numpy:
            return features.cpu().numpy()
        return features.to(self.features_device)


class GreedyCoresetSampler(BaseSampler):
    """Exact minimax greedy coreset subsampling with random linear projection."""

    def __init__(
        self,
        percentage: float,
        device: torch.device,
        dimension_to_project_features_to: int = 128,
    ) -> None:
        super().__init__(percentage)
        self.device = device
        self.dimension_to_project_features_to = dimension_to_project_features_to

    def _reduce_features(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = features.to(self.device)
            if features.shape[1] == self.dimension_to_project_features_to:
                return features
            mapper = torch.nn.Linear(
                features.shape[1], self.dimension_to_project_features_to, bias=False
            ).to(self.device)
            return mapper(features)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Subsample ``[N, D]`` patch features using greedy coreset selection."""
        if self.percentage == 1:
            return features
        self._store_type(features)
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)
        with torch.no_grad():
            reduced_features = self._reduce_features(features)
            sample_indices = self._compute_greedy_coreset_indices(reduced_features)
            subsampled = features[sample_indices]
        return self._restore_type(subsampled)

    @staticmethod
    def _compute_batchwise_differences(
        matrix_a: torch.Tensor, matrix_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute pairwise Euclidean distances between rows of two matrices."""
        a_times_a = matrix_a.unsqueeze(1).bmm(matrix_a.unsqueeze(2)).reshape(-1, 1)
        b_times_b = matrix_b.unsqueeze(1).bmm(matrix_b.unsqueeze(2)).reshape(1, -1)
        a_times_b = matrix_a.mm(matrix_b.T)
        return (-2 * a_times_b + a_times_a + b_times_b).clamp(0, None).sqrt()

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        distance_matrix = self._compute_batchwise_differences(features, features)
        coreset_anchor_distances = torch.norm(distance_matrix, dim=1)

        coreset_indices = []
        num_coreset_samples = max(1, int(len(features) * self.percentage))

        for _ in range(num_coreset_samples):
            select_idx = torch.argmax(coreset_anchor_distances).item()
            coreset_indices.append(select_idx)

            select_distance = distance_matrix[:, select_idx : select_idx + 1]
            coreset_anchor_distances = torch.cat(
                [coreset_anchor_distances.unsqueeze(-1), select_distance], dim=1
            )
            coreset_anchor_distances = torch.min(coreset_anchor_distances, dim=1).values

        return np.array(coreset_indices)


class ApproximateGreedyCoresetSampler(GreedyCoresetSampler):
    """Memory-efficient greedy coreset sampling seeded from a few anchor points."""

    def __init__(
        self,
        percentage: float,
        device: torch.device,
        number_of_starting_points: int = 10,
        dimension_to_project_features_to: int = 128,
    ) -> None:
        self.number_of_starting_points = number_of_starting_points
        super().__init__(percentage, device, dimension_to_project_features_to)

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        num_starts = int(np.clip(self.number_of_starting_points, 1, len(features)))
        start_points = np.random.choice(len(features), num_starts, replace=False).tolist()

        approximate_distance_matrix = self._compute_batchwise_differences(
            features, features[start_points]
        )
        anchor_distances = torch.mean(approximate_distance_matrix, dim=-1).reshape(-1, 1)

        coreset_indices = []
        num_coreset_samples = max(1, int(len(features) * self.percentage))

        with torch.no_grad():
            for _ in tqdm.tqdm(range(num_coreset_samples), desc="Subsampling...", leave=False):
                select_idx = torch.argmax(anchor_distances).item()
                coreset_indices.append(select_idx)
                select_distance = self._compute_batchwise_differences(
                    features, features[select_idx : select_idx + 1]
                )
                anchor_distances = torch.cat([anchor_distances, select_distance], dim=-1)
                anchor_distances = torch.min(anchor_distances, dim=1).values.reshape(-1, 1)

        return np.array(coreset_indices)


class RandomSampler(BaseSampler):
    """Uniformly samples a random subset of patch features."""

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        num_random_samples = max(1, int(len(features) * self.percentage))
        subset_indices = np.random.choice(
            len(features), num_random_samples, replace=False
        )
        return features[np.array(subset_indices)]
