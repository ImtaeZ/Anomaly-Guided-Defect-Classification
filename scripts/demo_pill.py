"""Run PatchCore and few-shot CLIP classification on still images."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classification.pill_demo import PillDemo, add_model_arguments
from src.runner import normalize_array


def render_preview(path, image, detector_view, heatmap, roi, record):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    original = image.copy()
    if roi is not None:
        ImageDraw.Draw(original).rectangle(
            (roi[0], roi[1], roi[2] - 1, roi[3] - 1),
            outline="#00e5ff", width=max(2, min(original.size) // 110),
        )
    figure, axes = plt.subplots(1, 3, figsize=(10, 4))
    result = record["decision"].upper()
    label = record["defect_type"]
    if label:
        result += f" | {label.replace('_', ' ')}"
    figure.suptitle(result, fontsize=19, weight="bold")
    figure.text(
        0.5, 0.88,
        f"PatchCore score {record['patchcore_score']:.3f}   |   Threshold {record['threshold']:.3f}",
        ha="center", fontsize=10,
    )
    axes[0].imshow(original)
    axes[0].set_title("Original image" if roi is None else "Original image + ROI")
    axes[1].imshow(detector_view)
    axes[1].imshow(normalize_array(heatmap), cmap="magma", alpha=0.70, vmin=0, vmax=1)
    axes[1].set_title("PatchCore heatmap")
    if roi is not None:
        axes[2].imshow(image.crop(roi))
        axes[2].set_title("Crop sent to CLIP")
    else:
        axes[2].text(0.5, 0.5, "No crop sent to CLIP", ha="center", va="center", fontsize=12)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout(rect=(0.02, 0.02, 0.98, 0.83))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results/still-image-demo")
    add_model_arguments(parser)
    args = parser.parse_args()
    demo = PillDemo(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for number, path in enumerate(args.images, start=1):
        with Image.open(path) as source:
            original = source.convert("RGB")
        prediction = demo.predict(original)
        preview = args.output_dir / f"{number:02d}-{path.stem}.png"
        record = dict(image=str(path.resolve()), **prediction.summary(), preview=str(preview.resolve()))
        render_preview(preview, original, prediction.detector_view, prediction.heatmap, prediction.roi, record)
        results.append(record)
        label = f" ({prediction.defect_type})" if prediction.defect_type else ""
        print(f"{path.name}: {prediction.decision}{label} [{prediction.score:.3f}]", flush=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(dict(calibration_images=demo.calibration, support_images=demo.support, predictions=results), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
