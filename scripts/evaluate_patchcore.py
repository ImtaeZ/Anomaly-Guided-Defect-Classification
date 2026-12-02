"""Evaluate a saved PatchCore model on an MVTec AD test split."""

import argparse
import math
from pathlib import Path
import sys

# Ensure the project root is importable when running `python scripts/evaluate_patchcore.py`.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.runner import configure_logging, evaluate_saved_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a saved PatchCore model and evaluate it on MVTec AD."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Directory containing patchcore_params.pkl and nnscorer_search_index.faiss.",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to the MVTec AD root folder (e.g. data/mvtec).",
    )
    parser.add_argument(
        "--category",
        "-c",
        default="pill",
        help="MVTec AD category name (default: pill).",
    )
    parser.add_argument(
        "--output-dir",
        default="eval_results",
        help="Where to write results.csv and optional heatmaps (default: eval_results).",
    )
    parser.add_argument("--resize", type=int, default=256, help="Resize shorter edge (default: 256).")
    parser.add_argument("--imagesize", type=int, default=224, help="Center-crop size (default: 224).")
    parser.add_argument("--batch-size", type=int, default=8, help="DataLoader batch size (default: 8).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default: 4).")
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: 'auto', 'cpu', 'cuda', or 'cuda:0' (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--save-heatmaps", action="store_true", help="Save test heatmap visualizations.")
    parser.add_argument("--clip", action="store_true", help="Classify PatchCore regions with zero-shot CLIP (pill only).")
    parser.add_argument(
        "--clip-compare", action="store_true",
        help="Compare CLIP on full images, PatchCore crops, and ground-truth crops of pill defects.",
    )
    parser.add_argument("--clip-roi-threshold", type=float, default=0.6, help="Fraction of each heatmap's range used to select a region (default: 0.6).")
    parser.add_argument("--clip-roi-margin", type=float, default=0.15, help="Fraction of the region size added to each side (default: 0.15).")
    parser.add_argument("--clip-anomaly-threshold", type=float, help="Skip CLIP when the raw PatchCore image score is below this value.")
    parser.add_argument("--clip-cache-dir", help="Where to cache pretrained CLIP weights.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip downloading pretrained weights when rebuilding backbone (for offline tests).",
    )
    args = parser.parse_args()
    if (args.clip or args.clip_compare) and args.category != "pill":
        parser.error("--clip and --clip-compare currently support only --category pill")
    if args.clip_compare and args.clip_anomaly_threshold is not None:
        parser.error("--clip-compare cannot be combined with --clip-anomaly-threshold")
    if not 0 < args.clip_roi_threshold <= 1:
        parser.error("--clip-roi-threshold must be in (0, 1]")
    if not 0 <= args.clip_roi_margin <= 1:
        parser.error("--clip-roi-margin must be in [0, 1]")
    if args.clip_anomaly_threshold is not None and not math.isfinite(args.clip_anomaly_threshold):
        parser.error("--clip-anomaly-threshold must be finite")
    return args


def main() -> None:
    configure_logging()
    args = parse_args()
    evaluate_saved_model(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        category=args.category,
        output_dir=args.output_dir,
        resize=args.resize,
        imagesize=args.imagesize,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
        seed=args.seed,
        save_heatmaps=args.save_heatmaps,
        pretrained=not args.no_pretrained,
        clip=args.clip,
        clip_compare=args.clip_compare,
        clip_roi_threshold=args.clip_roi_threshold,
        clip_roi_margin=args.clip_roi_margin,
        clip_anomaly_threshold=args.clip_anomaly_threshold,
        clip_cache_dir=args.clip_cache_dir,
    )


if __name__ == "__main__":
    main()
