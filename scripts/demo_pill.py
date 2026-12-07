"""Run PatchCore and few-shot CLIP classification on still images."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classification.clip import (
    BOX_COLUMNS, PILL_PROMPTS, ClipClassifier, anomaly_box, build_clip_rbf_svm, fuse_clip_views,
)
from src.core.detector import PatchCore
from src.core.features import FaissNN
from src.datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD
from src.evaluation.utils import resolve_device
from src.runner import normalize_array


def load_support(path, split):
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if int(row["split"]) == split:
                return row["support_5shot"].split("|")
    raise ValueError(f"Support split {split} was not found in {path}.")


def calibrate_threshold(rows):
    """Use the first half of the sorted normal test images for demo calibration."""
    normals = sorted(name for name, row in rows.items() if row["ground_truth"] == "good")
    calibration = normals[: len(normals) // 2]
    if not calibration:
        raise ValueError("Need at least two labeled normal images or an explicit --threshold.")
    scores = [float(rows[name]["patchcore_score"]) for name in calibration]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Calibration scores must be finite.")
    return max(scores), calibration


def train_classifier(classifier, support, rows, data_dir):
    labels = [rows[name]["ground_truth"] for name in support]
    if len(set(support)) != len(support) or Counter(labels) != dict.fromkeys(PILL_PROMPTS, 5):
        raise ValueError("Expected five distinct support images for each of the seven pill defects.")

    batches = []
    for start in range(0, len(support), 8):
        views = []
        for name in support[start : start + 8]:
            row = rows[name]
            box = tuple(int(row[key]) for key in BOX_COLUMNS)
            with Image.open(data_dir / name) as source:
                image = source.convert("RGB")
                views.extend((image, image.crop(box)))
        embeddings = classifier.encode_images(views).cpu().numpy()
        batches.append(fuse_clip_views(embeddings[::2], embeddings[1::2]))
    return build_clip_rbf_svm().fit(np.concatenate(batches), labels)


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
    parser.add_argument("--model-dir", type=Path, default=ROOT_DIR / "results/dinov2_pill/model")
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data/mvtec")
    parser.add_argument("--scores-csv", type=Path, default=ROOT_DIR / "results/clip-comparison/clip_predictions.csv")
    parser.add_argument("--support-csv", type=Path,
                        default=ROOT_DIR / "results/clip-demo-classifier/demo_classifier_support_images.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results/still-image-demo")
    parser.add_argument("--threshold", type=float, help="Override the raw PatchCore threshold.")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.resize < 1 or (args.threshold is not None and not math.isfinite(args.threshold)):
        parser.error("resize must be positive and threshold must be finite")

    with args.scores_csv.open(newline="", encoding="utf-8") as source:
        rows = {row["image"]: row for row in csv.DictReader(source)}
    if args.threshold is None:
        threshold, calibration = calibrate_threshold(rows)
    else:
        threshold, calibration = args.threshold, []
    support = load_support(args.support_csv, args.split)
    device = resolve_device(args.device)
    model = PatchCore(device)
    model.load_from_path(str(args.model_dir), device, nn_method=FaissNN(False, 1))
    view_transform = transforms.Compose([transforms.Resize(args.resize), transforms.CenterCrop(model.input_shape[-2:])])
    tensor_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    classifier = svm = None
    results = []
    for number, path in enumerate(args.images, start=1):
        with Image.open(path) as source:
            original = source.convert("RGB")
        detector_view = view_transform(original)
        scores, heatmaps = model.predict(tensor_transform(detector_view).unsqueeze(0))
        score, heatmap = float(scores[0]), np.asarray(heatmaps[0])
        if not math.isfinite(score) or not np.isfinite(heatmap).all():
            raise RuntimeError(f"PatchCore returned non-finite scores for {path}.")
        decision = "defect" if score > threshold else "good"
        roi = anomaly_box(heatmap, original.size, args.resize, 0.6, 0.15) if decision == "defect" else None
        label = None
        if roi is not None:
            if classifier is None:
                classifier = ClipClassifier(device)
                svm = train_classifier(classifier, support, rows, args.data_dir)
            embeddings = classifier.encode_images([original, original.crop(roi)]).cpu().numpy()
            label = str(svm.predict(fuse_clip_views(embeddings[:1], embeddings[1:]))[0])
        preview = args.output_dir / f"{number:02d}-{path.stem}.png"
        record = dict(
            image=str(path.resolve()), decision=decision, defect_type=label,
            classification_status="classified" if label else ("no_roi" if decision == "defect" else "skipped_good"),
            patchcore_score=score, threshold=threshold, roi=roi, preview=str(preview.resolve()),
        )
        render_preview(preview, original, detector_view, heatmap, roi, record)
        results.append(record)
        print(f"{path.name}: {decision}{f' ({label})' if label else ''} [{score:.3f}]", flush=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(dict(calibration_images=calibration, support_images=support, predictions=results), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
