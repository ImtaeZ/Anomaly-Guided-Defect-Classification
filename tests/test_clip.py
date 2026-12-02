"""Offline coverage for the PatchCore-to-CLIP crop and evaluation handoff."""

import csv

import numpy as np
from PIL import Image

from scripts.compare_clip_few_shot import bootstrap_fusion_effects
from src.classification.clip import anomaly_box, classify_defects, compare_clip_inputs


def test_box_maps_center_crop_to_original_image():
    heatmap = np.zeros((6, 6))
    heatmap[1:3, 2:4] = 4

    assert anomaly_box(heatmap, (40, 20), 10, 0.6, 0.25) == (17, 5, 23, 11)


def test_box_ignores_center_crop_padding_and_flat_maps():
    heatmap = np.zeros((6, 6))
    heatmap[0] = 100
    assert anomaly_box(heatmap, (8, 8), 4, 0.6, 0.15) is None

    heatmap[1:3, 1:3] = 4
    assert anomaly_box(heatmap, (8, 8), 4, 0.6, 0.25) == (0, 0, 5, 5)


def test_clip_predictions_preserve_test_order_and_use_patchcore_gate(tmp_path):
    path = tmp_path / "000.png"
    Image.new("RGB", (8, 8)).save(path)
    hotspot = np.zeros((4, 4))
    hotspot[1:3, 1:3] = 4
    dataset_rows = [["pill", label, str(path), None] for label in ("good", "crack", "scratch")]

    class Classifier:
        def predict(self, crops):
            assert [crop.size for crop in crops] == [(4, 4)]
            return [("scratch", 0.4)]

    classify_defects(
        Classifier(), dataset_rows, [0.2, 0.9, 1.1], [hotspot, hotspot * 0, hotspot],
        str(tmp_path), resize=4, batch_size=2, roi_threshold=0.6, roi_margin=0,
        anomaly_threshold=0.5,
    )

    with (tmp_path / "clip_predictions.csv").open(newline="", encoding="utf-8") as output:
        rows = list(csv.DictReader(output))
    assert [row["status"] for row in rows] == ["below_anomaly_threshold", "no_roi", "classified"]
    assert [row["ground_truth"] for row in rows] == ["good", "crack", "scratch"]
    assert [row["prediction"] for row in rows] == ["", "", "scratch"]
    assert [rows[-1][key] for key in ("left", "top", "right", "bottom")] == ["2", "2", "6", "6"]


def test_comparison_keeps_same_defects_and_uses_native_ground_truth_crop(tmp_path):
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    Image.new("RGB", (12, 8)).save(image_path)
    mask = Image.new("L", (12, 8))
    mask.paste(255, (6, 1, 10, 5))
    mask.save(mask_path)
    dataset_rows = [["pill", label, image_path, mask_path] for label in ("good", "scratch", "crack")]
    patchcore_rows = [
        dict(image="normal", ground_truth="good", status="no_roi"),
        dict(image="defect-a", ground_truth="scratch", status="classified", prediction="scratch"),
        dict(image="defect-b", ground_truth="crack", status="no_roi"),
    ]

    class Classifier:
        def predict(self, images):
            labels_by_size = {(12, 8): "crack", (6, 6): "scratch"}
            return [(labels_by_size[image.size], 0.4) for image in images]

    compare_clip_inputs(
        Classifier(), dataset_rows, patchcore_rows, str(tmp_path), batch_size=2, roi_margin=0.25,
    )

    with (tmp_path / "clip_comparison_predictions.csv").open(newline="", encoding="utf-8") as output:
        rows = list(csv.DictReader(output))
    assert [row["image"] for row in rows] == ["defect-a", "defect-b"] * 3
    assert [rows[-1][key] for key in ("left", "top", "right", "bottom")] == ["5", "0", "11", "6"]

    with (tmp_path / "clip_comparison_summary.csv").open(newline="", encoding="utf-8") as output:
        summary = {row["method"]: row for row in csv.DictReader(output)}
    assert [row["total"] for row in summary.values()] == ["2", "2", "2"]
    assert [row["top1_accuracy"] for row in summary.values()] == ["0.5", "0.5", "0.5"]
    assert summary["patchcore_crop"]["classified"] == "1"


def test_fusion_bootstrap_uses_paired_query_counts_and_equal_class_weights():
    query_counts = np.array([2, 4, 4, 2])
    differences = {"full_image": np.array([2, 4, -2, -1])}
    class_members = [np.array([0, 1]), np.array([2, 3])]

    (effect,) = bootstrap_fusion_effects(differences, query_counts, class_members, seed=0, draws=100)

    assert effect["difference"] == effect["ci95_low"] == effect["ci95_high"] == 0.25
    assert effect["images"] == 4
