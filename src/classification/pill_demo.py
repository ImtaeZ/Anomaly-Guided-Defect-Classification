"""Shared inference for the still-image and camera demos."""

from collections import Counter
import csv
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

from src.classification.clip import (
    BOX_COLUMNS, PILL_PROMPTS, ClipClassifier, anomaly_box, build_clip_rbf_svm, fuse_clip_views,
)
from src.core.detector import PatchCore
from src.core.features import FaissNN
from src.datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD
from src.evaluation.utils import resolve_device

ROOT = Path(__file__).resolve().parents[2]


def add_model_arguments(parser):
    parser.add_argument("--model-dir", type=Path, default=ROOT / "results/dinov2_pill/model")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/mvtec")
    parser.add_argument("--scores-csv", type=Path, default=ROOT / "results/clip-comparison/clip_predictions.csv")
    parser.add_argument("--support-csv", type=Path,
                        default=ROOT / "results/clip-demo-classifier/demo_classifier_support_images.csv")
    parser.add_argument("--threshold", type=float, help="Override the raw PatchCore threshold.")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--device", default="auto")


def _load_support(path, split):
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if int(row["split"]) == split:
                return row["support_5shot"].split("|")
    raise ValueError(f"Support split {split} was not found in {path}.")


def _calibrate_threshold(rows):
    normals = sorted(name for name, row in rows.items() if row["ground_truth"] == "good")
    calibration = normals[: len(normals) // 2]
    if not calibration:
        raise ValueError("Need at least two labeled normal images or an explicit --threshold.")
    scores = [float(rows[name]["patchcore_score"]) for name in calibration]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Calibration scores must be finite.")
    return max(scores), calibration


@dataclass
class DemoPrediction:
    score: float
    threshold: float
    decision: str
    defect_type: str | None
    roi: tuple[int, int, int, int] | None
    detector_view: Image.Image
    heatmap: np.ndarray

    def summary(self):
        if self.defect_type is not None:
            status = "classified"
        else:
            status = "skipped_good" if self.decision == "good" else "no_roi"
        return dict(
            decision=self.decision, defect_type=self.defect_type, classification_status=status,
            patchcore_score=self.score, threshold=self.threshold, roi=self.roi,
        )


class PillDemo:
    def __init__(self, args):
        if args.resize < 1 or (args.threshold is not None and not math.isfinite(args.threshold)):
            raise ValueError("Resize must be positive and threshold must be finite.")
        with args.scores_csv.open(newline="", encoding="utf-8") as source:
            self.rows = {row["image"]: row for row in csv.DictReader(source)}
        self.calibration = []
        self.threshold = args.threshold
        if self.threshold is None:
            self.threshold, self.calibration = _calibrate_threshold(self.rows)
        self.support = _load_support(args.support_csv, args.split)
        self.data_dir = args.data_dir
        self.resize = args.resize
        self.device = resolve_device(args.device)
        self.model = PatchCore(self.device)
        self.model.load_from_path(str(args.model_dir), self.device, nn_method=FaissNN(False, 1))
        self.view_transform = transforms.Compose([
            transforms.Resize(self.resize), transforms.CenterCrop(self.model.input_shape[-2:]),
        ])
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.classifier = self.svm = None

    def prepare_classifier(self):
        if self.classifier is not None:
            return
        labels = [self.rows[name]["ground_truth"] for name in self.support]
        if len(set(self.support)) != len(self.support) or Counter(labels) != dict.fromkeys(PILL_PROMPTS, 5):
            raise ValueError("Expected five distinct support images for each of the seven pill defects.")

        classifier = ClipClassifier(self.device)
        batches = []
        for start in range(0, len(self.support), 8):
            views = []
            for name in self.support[start : start + 8]:
                box = tuple(int(self.rows[name][key]) for key in BOX_COLUMNS)
                with Image.open(self.data_dir / name) as source:
                    image = source.convert("RGB")
                    views.extend((image, image.crop(box)))
            embeddings = classifier.encode_images(views).cpu().numpy()
            batches.append(fuse_clip_views(embeddings[::2], embeddings[1::2]))
        self.svm = build_clip_rbf_svm().fit(np.concatenate(batches), labels)
        self.classifier = classifier

    def predict(self, image, *, threshold=None):
        threshold = self.threshold if threshold is None else threshold
        detector_view = self.view_transform(image)
        scores, heatmaps = self.model.predict(self.tensor_transform(detector_view).unsqueeze(0))
        score, heatmap = float(scores[0]), np.asarray(heatmaps[0])
        if not math.isfinite(score) or not np.isfinite(heatmap).all():
            raise RuntimeError("PatchCore returned non-finite scores.")
        decision = "defect" if score > threshold else "good"
        roi = anomaly_box(heatmap, image.size, self.resize, 0.6, 0.15) if decision == "defect" else None
        label = None
        if roi is not None:
            self.prepare_classifier()
            embeddings = self.classifier.encode_images([image, image.crop(roi)]).cpu().numpy()
            label = str(self.svm.predict(fuse_clip_views(embeddings[:1], embeddings[1:]))[0])
        return DemoPrediction(score, threshold, decision, label, roi, detector_view, heatmap)
