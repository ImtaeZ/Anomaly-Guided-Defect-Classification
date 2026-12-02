"""Train and evaluate PatchCore with a CNN or Transformer backbone on MVTec AD."""

import argparse
from pathlib import Path
import sys

# Ensure the project root is importable when running `python scripts/train_patchcore.py`.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import backbones
from src.runner import configure_logging, train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a PatchCore memory bank on normal images and evaluate on MVTec AD."
    )
    parser.add_argument(
        "--backbone",
        "-b",
        choices=backbones.list_backbones(),
        default="wideresnet50",
        help="Feature extraction backbone (default: wideresnet50).",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        default=None,
        help="Optional layer names to hook. Uses backbone defaults when omitted.",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=None,
        help="Optional patch embedding dimension. Uses backbone defaults when omitted.",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to the MVTec AD root folder (e.g. data/mvtec).",
    )
    parser.add_argument(
        "--category",
        "-c",
        nargs="+",
        default=["pill"],
        help="One or more MVTec AD categories (default: pill).",
    )
    parser.add_argument("--output-dir", default="results", help="Output folder (default: results).")
    parser.add_argument("--resize", type=int, default=256, help="Resize shorter edge (default: 256).")
    parser.add_argument("--imagesize", type=int, default=224, help="Center-crop size (default: 224).")
    parser.add_argument("--patchsize", type=int, default=3, help="Local neighborhood size (default: 3).")
    parser.add_argument("--num-nn", type=int, default=1, help="Nearest neighbors for scoring (default: 1).")
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=0.1,
        help="Fraction of normal patches kept in memory bank (default: 0.1).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="DataLoader batch size (default: 8).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default: 4).")
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: 'auto', 'cpu', 'cuda', or 'cuda:0' (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--save-model", action="store_true", help="Save FAISS index and model params.")
    parser.add_argument("--save-heatmaps", action="store_true", help="Save test heatmap visualizations.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use random backbone weights (for offline smoke testing only).",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    train_and_evaluate(
        backbone_name=args.backbone,
        data_dir=args.data_dir,
        categories=args.category,
        output_dir=args.output_dir,
        layers=args.layers,
        embed_dim=args.embed_dim,
        resize=args.resize,
        imagesize=args.imagesize,
        patchsize=args.patchsize,
        num_nn=args.num_nn,
        coreset_ratio=args.coreset_ratio,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
        seed=args.seed,
        save_model=args.save_model,
        save_heatmaps=args.save_heatmaps,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
