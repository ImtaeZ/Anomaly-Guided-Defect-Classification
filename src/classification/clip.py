"""Zero-shot CLIP classification on regions proposed by PatchCore."""

import csv
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image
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
    def predict(self, crops: list[Image.Image]) -> list[tuple[str, float]]:
        images = torch.stack([self.preprocess(crop) for crop in crops]).to(self.device)
        features = F.normalize(self.model.encode_image(images).float(), dim=-1)
        similarities = features @ self.text_features.T
        scores, indices = similarities.max(dim=-1)
        return [(self.labels[index], score) for index, score in zip(indices.tolist(), scores.tolist())]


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
) -> None:
    """Classify PatchCore proposals in test order and save one row per test image."""
    results = []
    for start in range(0, len(dataset_rows), batch_size):
        end = start + batch_size
        candidates = []
        crops = []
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
                crops.append(image.crop(box).convert("RGB"))
            result.update(zip(("left", "top", "right", "bottom"), box))
            candidates.append(result)

        if crops:
            for result, (label, similarity) in zip(candidates, classifier.predict(crops), strict=True):
                result.update(status="classified", prediction=label, clip_similarity=similarity)

    output_path = Path(output_dir) / "clip_predictions.csv"
    columns = (
        "image", "ground_truth", "patchcore_score", "status", "prediction",
        "clip_similarity", "left", "top", "right", "bottom",
    )
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    defects = [row for row in results if row["ground_truth"] != "good"]
    classified = sum(row["status"] == "classified" for row in defects)
    correct = sum(row.get("prediction") == row["ground_truth"] for row in defects)
    LOGGER.info("CLIP predictions written to %s", output_path)
    if defects:
        LOGGER.info(
            "CLIP defect top-1: %.1f%% (%d/%d correct, %d/%d classified)",
            100 * correct / len(defects), correct, len(defects), classified, len(defects),
        )
