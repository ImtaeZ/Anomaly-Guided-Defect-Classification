"""Export the PatchCore + CLIP pill inspection pipeline to ONNX and static artifacts."""

import argparse
from collections import Counter
import csv
import inspect
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
import shutil
import sys

import faiss
import numpy as np
from PIL import Image
import scipy.ndimage as ndimage
import torch
from torch.nn import functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classification.clip import (
    BOX_COLUMNS,
    PILL_PROMPTS,
    ClipClassifier,
    anomaly_box,
    build_clip_rbf_svm,
    fuse_clip_views,
)
from src.core.detector import PatchCore
from src.core.features import FaissNN
from src.core.hooks import reshape_to_spatial_4d
from src.datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD

PRESET_LABELS = ("good", "crack", "contamination", "scratch", "color")

CLIP_OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


class PatchCoreONNXWrapper(torch.nn.Module):
    """Hook-free, exception-free PatchCore feature extractor for ONNX export."""

    def __init__(self, patchcore: PatchCore) -> None:
        super().__init__()
        self.backbone = patchcore.backbone
        self.layers = list(patchcore.layers_to_extract_from)
        self.patch_maker = patchcore.patch_maker
        self.preprocessing = patchcore.forward_modules["preprocessing"]
        self.preadapt_aggregator = patchcore.forward_modules["preadapt_aggregator"]

    def _extract_layers(self, images: torch.Tensor) -> list[torch.Tensor]:
        layer_set = set(self.layers)
        captured: dict[str, torch.Tensor] = {}

        if hasattr(self.backbone, "blocks") and all(name.startswith("blocks.") for name in self.layers):
            target_indices = {int(name.split(".")[1]): name for name in self.layers}
            max_idx = max(target_indices)
            x = self.backbone.patch_embed(images)
            x = self.backbone._pos_embed(x)
            x = self.backbone.patch_drop(x)
            x = self.backbone.norm_pre(x)
            for idx, block in enumerate(self.backbone.blocks):
                x = block(x)
                if idx in target_indices:
                    captured[target_indices[idx]] = reshape_to_spatial_4d(x)
                if idx == max_idx:
                    break
        elif hasattr(self.backbone, "layers") and all(name.startswith("layers.") for name in self.layers):
            target_indices = {int(name.split(".")[1]): name for name in self.layers}
            max_idx = max(target_indices)
            x = self.backbone.patch_embed(images)
            for idx, stage in enumerate(self.backbone.layers):
                x = stage(x)
                if idx in target_indices:
                    captured[target_indices[idx]] = reshape_to_spatial_4d(x)
                if idx == max_idx:
                    break
        elif hasattr(self.backbone, "layer1") and all(name.startswith("layer") for name in self.layers):
            x = self.backbone.conv1(images)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            for name in ("layer1", "layer2", "layer3", "layer4"):
                x = getattr(self.backbone, name)(x)
                if name in layer_set:
                    captured[name] = reshape_to_spatial_4d(x)
                    if len(captured) == len(layer_set):
                        break
        else:
            raise ValueError(f"Unsupported backbone/layer configuration for ONNX export: {self.layers}")

        return [captured[name] for name in self.layers]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        layer_features = self._extract_layers(images)
        patched = [
            self.patch_maker.patchify(feat, return_spatial_info=True)
            for feat in layer_features
        ]
        patch_shapes = [item[1] for item in patched]
        layer_features = [item[0] for item in patched]
        ref_num_patches = patch_shapes[0]

        for i in range(1, len(layer_features)):
            _features = layer_features[i]
            patch_dims = patch_shapes[i]
            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:]
            )
            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1]
            )
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            layer_features[i] = _features

        layer_features = [x.reshape(-1, *x.shape[-3:]) for x in layer_features]
        pooled = self.preprocessing(layer_features)
        return self.preadapt_aggregator(pooled)


class ClipVisualONNXWrapper(torch.nn.Module):
    """Wraps OpenCLIP's image encoder with L2 normalization."""

    def __init__(self, clip_model: torch.nn.Module) -> None:
        super().__init__()
        self.clip_model = clip_model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        features = self.clip_model.encode_image(pixels).float()
        return F.normalize(features, dim=-1)


def _export_onnx(
    module: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    input_name: str,
    output_name: str,
) -> None:
    module.eval()
    kwargs: dict = {
        "export_params": True,
        "opset_version": 18,
        "do_constant_folding": True,
        "input_names": [input_name],
        "output_names": [output_name],
    }
    if "external_data" in inspect.signature(torch.onnx.export).parameters:
        kwargs["external_data"] = False
    torch.onnx.export(module, (dummy_input,), str(output_path), **kwargs)


def _load_support(path: Path, split: int) -> list[str]:
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if int(row["split"]) == split:
                return row["support_5shot"].split("|")
    raise ValueError(f"Support split {split} was not found in {path}.")


def _calibrate_threshold(rows: dict[str, dict[str, str]]) -> float:
    normals = sorted(name for name, row in rows.items() if row["ground_truth"] == "good")
    calibration = normals[: len(normals) // 2]
    if not calibration:
        raise ValueError("Need at least two labeled normal images or an explicit --threshold.")
    scores = [float(rows[name]["patchcore_score"]) for name in calibration]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Calibration scores must be finite.")
    return max(scores)


def _jpeg_roundtrip(image: Image.Image) -> Image.Image:
    """Re-encode an RGB image as JPEG (quality=90) so presets match saved bytes."""
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    with Image.open(buffer) as reloaded:
        return reloaded.convert("RGB")


def _build_onnx_predictor(output_dir: Path):
    """Return a predictor backed by the deployed ONNX pipeline, or None if unavailable."""
    required = ("config.json", "patchcore_backbone.onnx", "clip_visual.onnx",
                "nnscorer_search_index.faiss", "svm_classifier.pkl")
    if not all((output_dir / name).exists() for name in required):
        return None
    try:
        import onnxruntime  # noqa: F401
    except ModuleNotFoundError:
        return None

    deploy_dir = str(ROOT_DIR / "deploy")
    if deploy_dir not in sys.path:
        sys.path.insert(0, deploy_dir)
    from app.inference import OnnxPillInspector

    inspector = OnnxPillInspector(output_dir)

    def _predict(image: Image.Image) -> tuple[float, str, str | None]:
        pred = inspector.predict(image)
        return pred.score, pred.decision, pred.defect_type

    return _predict


def _build_torch_predictor(
    patchcore_wrapper: PatchCoreONNXWrapper,
    faiss_index: faiss.Index,
    classifier: ClipClassifier,
    svm,
    config: dict,
):
    """Fallback predictor using hook-free PyTorch modules when onnxruntime is absent."""
    resize = int(config["resize"])
    input_h, input_w = config["input_shape"][-2:]
    patch_h, patch_w = config["patch_grid"]
    num_nn = int(config["anomaly_score_num_nn"])
    smoothing = float(config["smoothing"])
    threshold = float(config["threshold"])
    roi_threshold = float(config["roi_threshold"])
    roi_margin = float(config["roi_margin"])
    mean = np.asarray(config["imagenet_mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config["imagenet_std"], dtype=np.float32).reshape(1, 1, 3)

    @torch.inference_mode()
    def _predict(image: Image.Image) -> tuple[float, str, str | None]:
        w, h = image.size
        short = min(w, h)
        new_w = round(resize * w / short)
        new_h = round(resize * h / short)
        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - input_w) // 2
        top = (new_h - input_h) // 2
        view = resized.crop((left, top, left + input_w, top + input_h))

        arr = np.asarray(view, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...]))

        embeddings = patchcore_wrapper(tensor).cpu().numpy()
        distances, _ = faiss_index.search(np.ascontiguousarray(embeddings, dtype=np.float32), num_nn)
        patch_scores = np.mean(distances, axis=-1)
        score = float(np.max(patch_scores))

        grid = patch_scores.reshape(patch_h, patch_w).astype(np.float32)
        upsampled = np.asarray(
            Image.fromarray(grid, mode="F").resize((input_w, input_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        heatmap = ndimage.gaussian_filter(upsampled, sigma=smoothing)
        decision = "defect" if score > threshold else "good"
        roi = anomaly_box(heatmap, image.size, resize, roi_threshold, roi_margin) if decision == "defect" else None
        defect_type = None
        if roi is not None:
            clip_emb = classifier.encode_images([image, image.crop(roi)]).cpu().numpy()
            fused = fuse_clip_views(clip_emb[:1], clip_emb[1:])
            defect_type = str(svm.predict(fused)[0])
        return score, decision, defect_type

    return _predict


def _select_verified_presets(
    predict_fn,
    rows: dict[str, dict[str, str]],
    support: list[str],
    data_dir: Path,
    presets_dir: Path,
    threshold: float,
) -> None:
    """Cherry-pick one JPEG-verified preset per label, preferring held-out test images."""
    support_set = set(support)
    print("Selecting verified preset images...", flush=True)

    for label in PRESET_LABELS:
        if label == "good":
            candidates = sorted(
                (name for name, row in rows.items() if row["ground_truth"] == "good"),
                key=lambda name: float(rows[name]["patchcore_score"]),
            )
        else:
            above = [
                name
                for name, row in rows.items()
                if row["ground_truth"] == label and float(row["patchcore_score"]) > threshold
            ]
            held_out = sorted(
                (name for name in above if name not in support_set),
                key=lambda name: float(rows[name]["patchcore_score"]),
                reverse=True,
            )
            in_support = sorted(
                (name for name in above if name in support_set),
                key=lambda name: float(rows[name]["patchcore_score"]),
                reverse=True,
            )
            candidates = held_out + in_support

        chosen = None
        for name in candidates:
            src_img = data_dir / name
            if not src_img.exists():
                continue
            with Image.open(src_img) as img:
                jpeg_img = _jpeg_roundtrip(img)
            score, decision, defect_type = predict_fn(jpeg_img)
            is_match = decision == "good" if label == "good" else (decision == "defect" and defect_type == label)
            if is_match:
                chosen = (name, jpeg_img, score, decision, defect_type)
                break

        if chosen is None:
            raise RuntimeError(f"Could not find any correctly predicted preset image for '{label}'.")

        name, jpeg_img, score, decision, defect_type = chosen
        jpeg_img.save(presets_dir / f"{label}.jpg", format="JPEG", quality=90)
        split_tag = "support" if name in support_set else "held-out"
        print(
            f"  {label}: {name} (score={score:.3f}, decision={decision}, "
            f"defect_type={defect_type}, split={split_tag})",
            flush=True,
        )


def _load_and_verify_patchcore(model_dir: Path, device: torch.device) -> tuple[PatchCore, PatchCoreONNXWrapper, list[int]]:
    print("Loading PatchCore model...", flush=True)
    patchcore = PatchCore(device)
    patchcore.load_from_path(str(model_dir), device, nn_method=FaissNN(False, 1))
    patchcore.eval()

    dummy_input = torch.randn(1, *patchcore.input_shape, device=device)
    with torch.no_grad():
        ref_embeddings, patch_shapes = patchcore._embed(dummy_input, provide_patch_shapes=True)
        ref_tensor = torch.from_numpy(np.asarray(ref_embeddings))
    patch_grid = [int(patch_shapes[0][0]), int(patch_shapes[0][1])]

    # Remove exception-raising forward hooks before hook-free ONNX export.
    for handle in getattr(patchcore.backbone, "hook_handles", []):
        handle.remove()
    patchcore.backbone.hook_handles = []

    wrapper = PatchCoreONNXWrapper(patchcore).eval()
    with torch.no_grad():
        wrapped_tensor = wrapper(dummy_input)
    if not torch.allclose(ref_tensor, wrapped_tensor, atol=1e-4):
        max_diff = float((ref_tensor - wrapped_tensor).abs().max())
        raise RuntimeError(f"Hook-free PatchCore wrapper diverged from reference (max diff={max_diff:.6f}).")

    return patchcore, wrapper, patch_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT_DIR / "results/dinov2_pill/model")
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data/mvtec")
    parser.add_argument("--scores-csv", type=Path, default=ROOT_DIR / "results/clip-comparison/clip_predictions.csv")
    parser.add_argument(
        "--support-csv",
        type=Path,
        default=ROOT_DIR / "results/clip-demo-classifier/demo_classifier_support_images.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "deploy/artifacts")
    parser.add_argument("--presets-dir", type=Path, default=ROOT_DIR / "deploy/app/static/presets")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument(
        "--presets-only",
        action="store_true",
        help="Skip ONNX export and only regenerate verified preset images in deploy/app/static/presets/.",
    )
    args = parser.parse_args()

    device = torch.device("cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.presets_dir.mkdir(parents=True, exist_ok=True)

    with args.scores_csv.open(newline="", encoding="utf-8") as source:
        rows = {row["image"]: row for row in csv.DictReader(source)}

    support = _load_support(args.support_csv, args.split)
    labels = [rows[name]["ground_truth"] for name in support]
    if len(set(support)) != len(support) or Counter(labels) != dict.fromkeys(PILL_PROMPTS, 5):
        raise ValueError("Expected five distinct support images for each of the seven pill defects.")

    if args.presets_only:
        config_path = args.output_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing {config_path}. Run without --presets-only first.")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        threshold = float(config["threshold"])
        predict_fn = _build_onnx_predictor(args.output_dir)
        if predict_fn is None:
            print("onnxruntime unavailable; falling back to PyTorch modules for preset verification...", flush=True)
            _, patchcore_wrapper, _ = _load_and_verify_patchcore(args.model_dir, device)
            classifier = ClipClassifier(device)
            faiss_index = faiss.read_index(str(args.output_dir / "nnscorer_search_index.faiss"))
            with (args.output_dir / "svm_classifier.pkl").open("rb") as handle:
                svm = pickle.load(handle)
            predict_fn = _build_torch_predictor(patchcore_wrapper, faiss_index, classifier, svm, config)
        _select_verified_presets(predict_fn, rows, support, args.data_dir, args.presets_dir, threshold)
        print(f"Preset refresh complete -> {args.presets_dir}", flush=True)
        return

    threshold = args.threshold if args.threshold is not None else _calibrate_threshold(rows)
    patchcore, patchcore_wrapper, patch_grid = _load_and_verify_patchcore(args.model_dir, device)
    dummy_patchcore_input = torch.randn(1, *patchcore.input_shape, device=device)

    print("Exporting PatchCore backbone to ONNX...", flush=True)
    patchcore_onnx = args.output_dir / "patchcore_backbone.onnx"
    _export_onnx(patchcore_wrapper, dummy_patchcore_input, patchcore_onnx, "images", "embeddings")

    print("Loading OpenCLIP and fitting 5-shot RBF SVM...", flush=True)
    classifier = ClipClassifier(device)
    batches = []
    for start in range(0, len(support), 8):
        views = []
        for name in support[start : start + 8]:
            box = tuple(int(rows[name][key]) for key in BOX_COLUMNS)
            with Image.open(args.data_dir / name) as source:
                image = source.convert("RGB")
                views.extend((image, image.crop(box)))
        embeddings = classifier.encode_images(views).cpu().numpy()
        batches.append(fuse_clip_views(embeddings[::2], embeddings[1::2]))
    svm = build_clip_rbf_svm().fit(np.concatenate(batches), labels)

    svm_path = args.output_dir / "svm_classifier.pkl"
    with svm_path.open("wb") as handle:
        pickle.dump(svm, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Exporting OpenCLIP visual encoder to ONNX...", flush=True)
    clip_onnx = args.output_dir / "clip_visual.onnx"
    dummy_clip_input = torch.randn(2, 3, 224, 224, device=device)
    clip_wrapper = ClipVisualONNXWrapper(classifier.model).eval()
    _export_onnx(clip_wrapper, dummy_clip_input, clip_onnx, "pixels", "embeddings")

    faiss_src = args.model_dir / "nnscorer_search_index.faiss"
    faiss_dst = args.output_dir / "nnscorer_search_index.faiss"
    shutil.copy2(faiss_src, faiss_dst)

    config = {
        "threshold": float(threshold),
        "resize": int(args.resize),
        "input_shape": [int(x) for x in patchcore.input_shape],
        "patch_grid": patch_grid,
        "anomaly_score_num_nn": int(patchcore.anomaly_scorer.n_nearest_neighbours),
        "smoothing": float(patchcore.anomaly_segmentor.smoothing),
        "roi_threshold": 0.6,
        "roi_margin": 0.15,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "clip_input_size": 224,
        "clip_mean": list(CLIP_OPENAI_MEAN),
        "clip_std": list(CLIP_OPENAI_STD),
    }
    config_path = args.output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    predict_fn = _build_onnx_predictor(args.output_dir)
    if predict_fn is None:
        faiss_index = faiss.read_index(str(faiss_dst))
        predict_fn = _build_torch_predictor(patchcore_wrapper, faiss_index, classifier, svm, config)

    _select_verified_presets(predict_fn, rows, support, args.data_dir, args.presets_dir, threshold)
    print(f"Export complete -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
