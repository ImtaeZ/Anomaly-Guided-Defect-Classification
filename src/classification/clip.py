"""Zero-shot CLIP classification and comparison of defect image regions."""

import csv
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import recall_score
from sklearn.svm import SVC
import torch
from torch.nn import functional as F


LOGGER = logging.getLogger(__name__)
PILL_PROMPTS = {
    "color": "a close-up of a lozenge with an abnormal patch of discoloration",
    "combined": "a close-up of a lozenge with multiple different visible defects",
    "contamination": "a close-up of a lozenge with foreign material or a dark contaminant speck",
    "crack": "a close-up of a lozenge with a deep crack splitting its surface",
    "faulty_imprint": "a close-up of a lozenge with a malformed or incomplete stamped logo",
    "pill_type": "a close-up of a different type of lozenge with a different shape or imprint",
    "scratch": "a close-up of a lozenge with a thin shallow scratch on its surface",
}
BOX_COLUMNS = ("left", "top", "right", "bottom")
PREDICTION_COLUMNS = ("image", "ground_truth", "status", "prediction", "clip_similarity", *BOX_COLUMNS)


def fuse_clip_views(full: np.ndarray, crops: np.ndarray) -> np.ndarray:
    """Concatenate normalized view embeddings with equal weight."""
    return np.concatenate((full, crops), axis=1) / np.sqrt(2)


def build_clip_rbf_svm() -> SVC:
    return SVC(kernel="rbf", C=4, gamma="scale")


def _center_crop_offset(resized: int, cropped: int) -> int:
    if resized < cropped:
        return -((cropped - resized) // 2)
    return round((resized - cropped) / 2)


def anomaly_box(
    heatmap: np.ndarray,
    image_size: tuple[int, int],
    resize: int,
    threshold: float,
    margin: float,
) -> tuple[int, int, int, int] | None:
    """Map a thresholded center-crop heatmap to a PIL box in the original image."""
    width, height = image_size
    map_height, map_width = heatmap.shape
    shorter_edge = min(width, height)
    resized_width = resize * width // shorter_edge
    resized_height = resize * height // shorter_edge
    offset_x = _center_crop_offset(resized_width, map_width)
    offset_y = _center_crop_offset(resized_height, map_height)

    # CenterCrop can pad when the resized image is smaller than its output.
    # Exclude those pixels before determining the range and the threshold.
    valid_x = max(0, -offset_x)
    valid_y = max(0, -offset_y)
    visible = heatmap[
        valid_y : min(map_height, resized_height - offset_y),
        valid_x : min(map_width, resized_width - offset_x),
    ]
    if not np.isfinite(visible).all():
        return None
    low, high = float(visible.min()), float(visible.max())
    if high <= low:
        return None

    ys, xs = np.nonzero(visible >= low + threshold * (high - low))
    if not len(xs):
        return None
    left = (int(xs.min()) + valid_x + offset_x) * width / resized_width
    right = (int(xs.max()) + valid_x + offset_x + 1) * width / resized_width
    top = (int(ys.min()) + valid_y + offset_y) * height / resized_height
    bottom = (int(ys.max()) + valid_y + offset_y + 1) * height / resized_height
    return _pad_box((left, top, right, bottom), image_size, margin)


def _pad_box(
    box: tuple[float, float, float, float], image_size: tuple[int, int], margin: float,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    width, height = image_size
    pad_x = (right - left) * margin
    pad_y = (bottom - top) * margin
    return (
        max(0, math.floor(left - pad_x)),
        max(0, math.floor(top - pad_y)),
        min(width, math.ceil(right + pad_x)),
        min(height, math.ceil(bottom + pad_y)),
    )


class ClipClassifier:
    def __init__(self, device: torch.device, cache_dir: str | None = None) -> None:
        try:
            import open_clip
        except ModuleNotFoundError as exc:
            if exc.name != "open_clip":
                raise
            raise RuntimeError("Install dependencies with `pip install -r requirements.txt`.") from exc

        model_name = "ViT-B-32-quickgelu"
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
            cache_dir=cache_dir,
            image_resize_mode="longest",
        )
        self.model.eval()
        self.labels = tuple(PILL_PROMPTS)
        tokenizer = open_clip.get_tokenizer(model_name)
        tokens = tokenizer(list(PILL_PROMPTS.values())).to(device)
        with torch.inference_mode():
            self.text_features = F.normalize(self.model.encode_text(tokens).float(), dim=-1)

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device)
        return F.normalize(self.model.encode_image(pixels).float(), dim=-1)

    @torch.inference_mode()
    def predict(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        features = self.encode_images(images)
        similarities = features @ self.text_features.T
        scores, indices = similarities.max(dim=-1)
        return [(self.labels[index], score) for index, score in zip(indices.tolist(), scores.tolist())]


def _score_inputs(classifier: ClipClassifier, inputs: list[tuple[dict, Image.Image]]) -> None:
    if inputs:
        predictions = classifier.predict([image for _, image in inputs])
        for (row, _), (label, similarity) in zip(inputs, predictions, strict=True):
            row.update(status="classified", prediction=label, clip_similarity=similarity)


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def classify_defects(
    classifier: ClipClassifier,
    dataset_rows: list,
    scores: list,
    heatmaps: list,
    output_dir: str,
    *,
    resize: int,
    batch_size: int,
    roi_threshold: float,
    roi_margin: float,
    anomaly_threshold: float | None,
) -> list[dict]:
    """Classify PatchCore proposals in test order and save one row per test image."""
    results = []
    for start in range(0, len(dataset_rows), batch_size):
        end = start + batch_size
        inputs = []
        for row, score, heatmap in zip(
            dataset_rows[start:end], scores[start:end], heatmaps[start:end], strict=True
        ):
            category, defect, image_path, _ = row
            result = {
                "image": f"{category}/test/{defect}/{Path(image_path).name}",
                "ground_truth": defect,
                "patchcore_score": float(score),
                "status": "below_anomaly_threshold",
            }
            results.append(result)
            if anomaly_threshold is not None and score < anomaly_threshold:
                continue

            with Image.open(image_path) as image:
                box = anomaly_box(np.asarray(heatmap), image.size, resize, roi_threshold, roi_margin)
                if box is None:
                    result["status"] = "no_roi"
                    continue
                inputs.append((result, image.crop(box).convert("RGB")))
            result.update(zip(BOX_COLUMNS, box))
        _score_inputs(classifier, inputs)

    output_path = Path(output_dir) / "clip_predictions.csv"
    columns = (
        "image", "ground_truth", "patchcore_score", *PREDICTION_COLUMNS[2:],
    )
    _write_csv(output_path, columns, results)

    defects = [row for row in results if row["ground_truth"] != "good"]
    classified = sum(row["status"] == "classified" for row in defects)
    correct = sum(row.get("prediction") == row["ground_truth"] for row in defects)
    LOGGER.info("CLIP predictions written to %s", output_path)
    if defects:
        LOGGER.info(
            "CLIP defect top-1: %.1f%% (%d/%d correct, %d/%d classified)",
            100 * correct / len(defects), correct, len(defects), classified, len(defects),
        )
    return results


def compare_clip_inputs(
    classifier: ClipClassifier,
    dataset_rows: list,
    patchcore_predictions: list[dict],
    output_dir: str,
    *,
    batch_size: int,
    roi_margin: float,
) -> None:
    """Compare full images and both crop sources on the same labeled defects."""
    defects = [
        (row, prediction)
        for row, prediction in zip(dataset_rows, patchcore_predictions, strict=True)
        if row[1] != "good"
    ]
    if not defects:
        raise ValueError("CLIP comparison requires labeled defective test images.")

    results = {"full_image": [], "patchcore_crop": [], "ground_truth_crop": []}
    for start in range(0, len(defects), batch_size):
        full_inputs = []
        mask_inputs = []
        for (_, _, image_path, mask_path), patchcore_row in defects[start : start + batch_size]:
            fields = {key: patchcore_row[key] for key in ("image", "ground_truth")}
            results["patchcore_crop"].append(
                {key: patchcore_row[key] for key in PREDICTION_COLUMNS if key in patchcore_row}
            )
            full_row = dict(fields, status="no_roi")
            mask_row = dict(fields, status="no_roi")
            results["full_image"].append(full_row)
            results["ground_truth_crop"].append(mask_row)
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            full_inputs.append((full_row, image))
            if mask_path is None:
                raise ValueError(f"Missing ground-truth mask for {image_path}.")
            with Image.open(mask_path) as mask:
                if mask.size != image.size:
                    raise ValueError(f"Ground-truth mask size differs from image size for {image_path}.")
                target_box = mask.convert("L").getbbox()
            if target_box is not None:
                box = _pad_box(target_box, image.size, roi_margin)
                mask_row.update(zip(BOX_COLUMNS, box))
                mask_inputs.append((mask_row, image.crop(box)))
        _score_inputs(classifier, full_inputs)
        _score_inputs(classifier, mask_inputs)

    predictions = []
    summary = []
    for method, rows in results.items():
        labels = [row["ground_truth"] for row in rows]
        predicted = [row.get("prediction", "") for row in rows]
        correct = sum(label == prediction for label, prediction in zip(labels, predicted, strict=True))
        classified = sum(row["status"] == "classified" for row in rows)
        top1 = correct / len(rows)
        macro_recall = recall_score(labels, predicted, labels=sorted(set(labels)), average="macro", zero_division=0)
        summary.append(dict(method=method, total=len(rows), classified=classified,
                            correct=correct, top1_accuracy=top1, macro_recall=macro_recall))
        predictions.extend(dict(row, method=method) for row in rows)
        LOGGER.info("CLIP %-17s top-1 %.2f%% (%d/%d), macro recall %.2f%%",
                    method, 100 * top1, correct, len(rows), 100 * macro_recall)

    output = Path(output_dir)
    _write_csv(output / "clip_comparison_predictions.csv", ("method", *PREDICTION_COLUMNS), predictions)
    _write_csv(output / "clip_comparison_summary.csv",
               ("method", "total", "classified", "correct", "top1_accuracy", "macro_recall"), summary)
