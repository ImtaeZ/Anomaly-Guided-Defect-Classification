"""FAISS nearest-neighbor search and patch anomaly scoring."""

import os
import pickle
from typing import List, Optional, Tuple

import faiss
import numpy as np


class FaissNN:
    """Exact L2 nearest-neighbor search backed by FAISS."""

    def __init__(self, on_gpu: bool = False, num_workers: int = 4) -> None:
        faiss.omp_set_num_threads(num_workers)
        self.on_gpu = on_gpu
        self.search_index = None

    def _gpu_cloner_options(self):
        return faiss.GpuClonerOptions()

    def _index_to_gpu(self, index):
        if self.on_gpu:
            return faiss.index_cpu_to_gpu(
                faiss.StandardGpuResources(), 0, index, self._gpu_cloner_options()
            )
        return index

    def _index_to_cpu(self, index):
        if self.on_gpu:
            return faiss.index_gpu_to_cpu(index)
        return index

    def _create_index(self, dimension: int):
        if self.on_gpu:
            return faiss.GpuIndexFlatL2(
                faiss.StandardGpuResources(), dimension, faiss.GpuIndexFlatConfig()
            )
        return faiss.IndexFlatL2(dimension)

    def _train(self, _index, _features: np.ndarray) -> None:
        pass

    def fit(self, features: np.ndarray) -> None:
        """Build a new FAISS index from an ``[N, D]`` float32 feature array."""
        if self.search_index:
            self.reset_index()
        self.search_index = self._create_index(features.shape[-1])
        self._train(self.search_index, features)
        self.search_index.add(features)

    def run(
        self,
        n_nearest_neighbours: int,
        query_features: np.ndarray,
        index_features: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(distances, indices)`` for the ``k`` nearest neighbors."""
        if index_features is None:
            return self.search_index.search(query_features, n_nearest_neighbours)

        search_index = self._create_index(index_features.shape[-1])
        self._train(search_index, index_features)
        search_index.add(index_features)
        return search_index.search(query_features, n_nearest_neighbours)

    def save(self, filename: str) -> None:
        faiss.write_index(self._index_to_cpu(self.search_index), filename)

    def load(self, filename: str) -> None:
        self.search_index = self._index_to_gpu(faiss.read_index(filename))

    def reset_index(self) -> None:
        if self.search_index:
            self.search_index.reset()
            self.search_index = None


class ApproximateFaissNN(FaissNN):
    """Approximate IVF-PQ nearest-neighbor search for large memory banks."""

    def _train(self, index, features: np.ndarray) -> None:
        index.train(features)

    def _gpu_cloner_options(self):
        cloner = faiss.GpuClonerOptions()
        cloner.useFloat16 = True
        return cloner

    def _create_index(self, dimension: int):
        index = faiss.IndexIVFPQ(
            faiss.IndexFlatL2(dimension),
            dimension,
            512,  # n_centroids
            64,  # sub-quantizers
            8,  # nbits per code
        )
        return self._index_to_gpu(index)


class _BaseMerger:
    """Base class for flattening and concatenating feature arrays."""

    def merge(self, features: List[np.ndarray]) -> np.ndarray:
        reduced = [self._reduce(feature) for feature in features]
        return np.concatenate(reduced, axis=1)

    @staticmethod
    def _reduce(features: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class AverageMerger(_BaseMerger):
    """Spatially averages each ``[N, C, H, W]`` tensor to ``[N, C]``."""

    @staticmethod
    def _reduce(features: np.ndarray) -> np.ndarray:
        return features.reshape([features.shape[0], features.shape[1], -1]).mean(axis=-1)


class ConcatMerger(_BaseMerger):
    """Flattens each feature array to ``[N, -1]`` before concatenation."""

    @staticmethod
    def _reduce(features: np.ndarray) -> np.ndarray:
        return features.reshape(len(features), -1)


class NearestNeighbourScorer:
    """Computes patch-level anomaly distances against the stored memory bank."""

    def __init__(
        self,
        n_nearest_neighbours: int,
        nn_method: Optional[FaissNN] = None,
    ) -> None:
        self.feature_merger = ConcatMerger()
        self.n_nearest_neighbours = n_nearest_neighbours
        self.nn_method = nn_method if nn_method is not None else FaissNN(False, 4)
        self.detection_features: Optional[np.ndarray] = None

    def fit(self, detection_features: List[np.ndarray]) -> None:
        """Store support patch embeddings in the FAISS index."""
        self.detection_features = self.feature_merger.merge(detection_features)
        self.nn_method.fit(self.detection_features)

    def predict(
        self, query_features: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score test patch embeddings by mean distance to their ``k`` nearest neighbors."""
        merged = self.feature_merger.merge(query_features)
        query_distances, query_nns = self.nn_method.run(
            self.n_nearest_neighbours, merged
        )
        anomaly_scores = np.mean(query_distances, axis=-1)
        return anomaly_scores, query_distances, query_nns

    @staticmethod
    def _detection_file(folder: str, prepend: str = "") -> str:
        return os.path.join(folder, prepend + "nnscorer_features.pkl")

    @staticmethod
    def _index_file(folder: str, prepend: str = "") -> str:
        return os.path.join(folder, prepend + "nnscorer_search_index.faiss")

    @staticmethod
    def _save(filename: str, features: Optional[np.ndarray]) -> None:
        if features is None:
            return
        with open(filename, "wb") as save_file:
            pickle.dump(features, save_file, pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def _load(filename: str):
        with open(filename, "rb") as load_file:
            return pickle.load(load_file)

    def save(
        self,
        save_folder: str,
        save_features_separately: bool = False,
        prepend: str = "",
    ) -> None:
        self.nn_method.save(self._index_file(save_folder, prepend))
        if save_features_separately:
            self._save(
                self._detection_file(save_folder, prepend), self.detection_features
            )

    def save_and_reset(self, save_folder: str) -> None:
        self.save(save_folder)
        self.nn_method.reset_index()

    def load(self, load_folder: str, prepend: str = "") -> None:
        self.nn_method.load(self._index_file(load_folder, prepend))
        detection_file = self._detection_file(load_folder, prepend)
        if os.path.exists(detection_file):
            self.detection_features = self._load(detection_file)
