"""Pure ONNX Runtime + FAISS + SVM inference engine for pill defect inspection."""

import base64
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import pickle

import faiss
from matplotlib import colormaps
import numpy as np
import onnxruntime as ort
from PIL import Image
import scipy.ndimage as ndimage


def _center_crop_offset(resized: int, cropped: int) -> int:
    if resized < cropped:
        return -((cropped - resized) // 2)
    return round((resized - cropped) / 2)


def _pad_box(
    box: tuple[float, float, float, float], image_size: tuple[int, int], margin: float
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


def normalize_array(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    low, high = float(arr.min()), float(arr.max())
    if high <= low:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - low) / (high - low)


def image_to_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render_heatmap_overlay(detector_view: Image.Image, heatmap: np.ndarray) -> Image.Image:
    colors = colormaps["magma"](normalize_array(heatmap), bytes=True)[..., :3]
    overlay = Image.fromarray(np.ascontiguousarray(colors))
    return Image.blend(detector_view, overlay, 0.65)


@dataclass
class DemoPrediction:
    score: float
    threshold: float
    decision: str
    defect_type: str | None
    roi: tuple[int, int, int, int] | None
    detector_view: Image.Image
    heatmap: np.ndarray

    def to_payload(self, elapsed_ms: int, original_image: Image.Image) -> dict:
        if self.defect_type is not None:
            status = "classified"
        else:
            status = "skipped_good" if self.decision == "good" else "no_roi"
        return {
            "decision": self.decision,
            "defect_type": self.defect_type,
            "classification_status": status,
            "patchcore_score": self.score,
            "threshold": self.threshold,
            "roi": self.roi,
            "heatmap": image_to_data_url(render_heatmap_overlay(self.detector_view, self.heatmap)),
            "crop": image_to_data_url(original_image.crop(self.roi)) if self.roi is not None else None,
            "elapsed_ms": elapsed_ms,
        }


class OnnxPillInspector:
    """Thread-safe ONNX Runtime + FAISS + SVM pill defect inspector."""

    def __init__(self, artifacts_dir: Path, intra_op_threads: int = 2) -> None:
        config_path = artifacts_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Missing {config_path}. Run `python scripts/export_demo.py` first."
            )
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.threshold = float(self.config["threshold"])
        self.resize = int(self.config["resize"])
        self.input_h, self.input_w = self.config["input_shape"][-2:]
        self.patch_h, self.patch_w = self.config["patch_grid"]
        self.num_nn = int(self.config["anomaly_score_num_nn"])
        self.smoothing = float(self.config["smoothing"])
        self.roi_threshold = float(self.config["roi_threshold"])
        self.roi_margin = float(self.config["roi_margin"])

        self.imagenet_mean = np.asarray(self.config["imagenet_mean"], dtype=np.float32).reshape(1, 1, 3)
        self.imagenet_std = np.asarray(self.config["imagenet_std"], dtype=np.float32).reshape(1, 1, 3)
        self.clip_size = int(self.config["clip_input_size"])
        self.clip_mean = np.asarray(self.config["clip_mean"], dtype=np.float32).reshape(1, 1, 3)
        self.clip_std = np.asarray(self.config["clip_std"], dtype=np.float32).reshape(1, 1, 3)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        self.patchcore_session = ort.InferenceSession(
            str(artifacts_dir / "patchcore_backbone.onnx"), sess_options=opts, providers=providers
        )
        self.clip_session = ort.InferenceSession(
            str(artifacts_dir / "clip_visual.onnx"), sess_options=opts, providers=providers
        )
        self.faiss_index = faiss.read_index(str(artifacts_dir / "nnscorer_search_index.faiss"))
        with (artifacts_dir / "svm_classifier.pkl").open("rb") as handle:
            self.svm = pickle.load(handle)

    def _preprocess_patchcore(self, image: Image.Image) -> tuple[Image.Image, np.ndarray]:
        w, h = image.size
        short = min(w, h)
        new_w = round(self.resize * w / short)
        new_h = round(self.resize * h / short)
        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - self.input_w) // 2
        top = (new_h - self.input_h) // 2
        detector_view = resized.crop((left, top, left + self.input_w, top + self.input_h))
        arr = np.asarray(detector_view, dtype=np.float32) / 255.0
        arr = (arr - self.imagenet_mean) / self.imagenet_std
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return detector_view, tensor

    def _preprocess_clip(self, images: list[Image.Image]) -> np.ndarray:
        batch = []
        for image in images:
            w, h = image.size
            scale = self.clip_size / max(w, h)
            new_w = max(1, round(w * scale))
            new_h = max(1, round(h * scale))
            resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (self.clip_size, self.clip_size), (0, 0, 0))
            canvas.paste(resized, ((self.clip_size - new_w) // 2, (self.clip_size - new_h) // 2))
            arr = np.asarray(canvas, dtype=np.float32) / 255.0
            arr = (arr - self.clip_mean) / self.clip_std
            batch.append(arr.transpose(2, 0, 1))
        return np.ascontiguousarray(np.stack(batch, axis=0), dtype=np.float32)

    def predict(self, image: Image.Image, *, threshold: float | None = None) -> DemoPrediction:
        active_threshold = self.threshold if threshold is None else threshold
        detector_view, tensor = self._preprocess_patchcore(image)

        embeddings = self.patchcore_session.run(["embeddings"], {"images": tensor})[0]
        distances, _ = self.faiss_index.search(
            np.ascontiguousarray(embeddings, dtype=np.float32), self.num_nn
        )
        patch_scores = np.mean(distances, axis=-1)
        score = float(np.max(patch_scores))
        if not math.isfinite(score):
            raise RuntimeError("PatchCore returned non-finite score.")

        grid = patch_scores.reshape(self.patch_h, self.patch_w).astype(np.float32)
        upsampled = np.asarray(
            Image.fromarray(grid, mode="F").resize(
                (self.input_w, self.input_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        heatmap = ndimage.gaussian_filter(upsampled, sigma=self.smoothing)
        if not np.isfinite(heatmap).all():
            raise RuntimeError("PatchCore returned non-finite heatmap.")

        decision = "defect" if score > active_threshold else "good"
        roi = (
            anomaly_box(heatmap, image.size, self.resize, self.roi_threshold, self.roi_margin)
            if decision == "defect"
            else None
        )
        label = None
        if roi is not None:
            clip_pixels = self._preprocess_clip([image, image.crop(roi)])
            clip_emb = self.clip_session.run(["embeddings"], {"pixels": clip_pixels})[0]
            fused = np.concatenate((clip_emb[:1], clip_emb[1:]), axis=1) / np.sqrt(2.0)
            label = str(self.svm.predict(fused)[0])

        return DemoPrediction(score, active_threshold, decision, label, roi, detector_view, heatmap)
