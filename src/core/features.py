"""Facade re-exporting hooking, pooling, and FAISS search helpers.

The implementation lives in focused submodules for readability:
- ``src.core.hooks``: intermediate-layer hooks and ViT/Swin spatial adapter
- ``src.core.pooling``: feature dimension pooling and heatmap upsampling
- ``src.core.nn_search``: FAISS nearest-neighbor search and anomaly scoring
"""

from src.core.hooks import (
    ForwardHook,
    LastLayerToExtractReachedException,
    NetworkFeatureAggregator,
    _resolve_submodule,
    reshape_to_spatial_4d,
)
from src.core.nn_search import (
    ApproximateFaissNN,
    AverageMerger,
    ConcatMerger,
    FaissNN,
    NearestNeighbourScorer,
)
from src.core.pooling import (
    Aggregator,
    MeanMapper,
    Preprocessing,
    RescaleSegmentor,
)

__all__ = [
    "Aggregator",
    "ApproximateFaissNN",
    "AverageMerger",
    "ConcatMerger",
    "FaissNN",
    "ForwardHook",
    "LastLayerToExtractReachedException",
    "MeanMapper",
    "NearestNeighbourScorer",
    "NetworkFeatureAggregator",
    "Preprocessing",
    "RescaleSegmentor",
    "_resolve_submodule",
    "reshape_to_spatial_4d",
]
