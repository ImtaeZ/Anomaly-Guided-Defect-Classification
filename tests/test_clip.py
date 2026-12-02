"""Offline coverage for the PatchCore-to-CLIP crop and evaluation handoff."""

import csv

import numpy as np
from PIL import Image

from src.classification.clip import anomaly_box, classify_defects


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
