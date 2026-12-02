"""Offline end-to-end smoke tests for the training and evaluation CLI scripts."""

import os
import subprocess
import sys

import numpy as np
from PIL import Image


def _create_synthetic_mvtec(root_dir: str, category: str = "pill") -> None:
    """Create a tiny MVTec-formatted dataset with normal and synthetic defect images."""
    train_good = os.path.join(root_dir, category, "train", "good")
    test_good = os.path.join(root_dir, category, "test", "good")
    test_scratch = os.path.join(root_dir, category, "test", "scratch")
    gt_scratch = os.path.join(root_dir, category, "ground_truth", "scratch")

    for folder in (train_good, test_good, test_scratch, gt_scratch):
        os.makedirs(folder, exist_ok=True)

    normal_img = np.full((64, 64, 3), 200, dtype=np.uint8)
    for i in range(2):
        Image.fromarray(normal_img).save(os.path.join(train_good, f"00{i}.png"))
        Image.fromarray(normal_img).save(os.path.join(test_good, f"00{i}.png"))

    defect_img = normal_img.copy()
    defect_img[24:40, 24:40] = 20
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[24:40, 24:40] = 255
    for i in range(2):
        Image.fromarray(defect_img).save(os.path.join(test_scratch, f"00{i}.png"))
        Image.fromarray(mask).save(os.path.join(gt_scratch, f"00{i}_mask.png"))


def test_train_and_evaluate_cli_offline(tmp_path):
    data_dir = str(tmp_path / "mvtec")
    results_dir = str(tmp_path / "results")
    eval_dir = str(tmp_path / "eval_results")
    _create_synthetic_mvtec(data_dir, category="pill")

    train_cmd = [
        sys.executable,
        "scripts/train_patchcore.py",
        "--backbone",
        "dinov2",
        "--data-dir",
        data_dir,
        "--category",
        "pill",
        "--output-dir",
        results_dir,
        "--coreset-ratio",
        "0.2",
        "--batch-size",
        "2",
        "--num-workers",
        "0",
        "--device",
        "cpu",
        "--save-model",
        "--no-pretrained",
    ]
    train_proc = subprocess.run(train_cmd, capture_output=True, text=True, check=False)
    assert train_proc.returncode == 0, train_proc.stderr

    model_dir = os.path.join(results_dir, "dinov2_pill", "model")
    assert os.path.exists(os.path.join(results_dir, "dinov2_pill", "results.csv"))
    assert os.path.exists(os.path.join(model_dir, "patchcore_params.pkl"))
    assert os.path.exists(os.path.join(model_dir, "nnscorer_search_index.faiss"))

    eval_cmd = [
        sys.executable,
        "scripts/evaluate_patchcore.py",
        "--model-dir",
        model_dir,
        "--data-dir",
        data_dir,
        "--category",
        "pill",
        "--output-dir",
        eval_dir,
        "--batch-size",
        "2",
        "--num-workers",
        "0",
        "--device",
        "cpu",
        "--no-pretrained",
    ]
    eval_proc = subprocess.run(eval_cmd, capture_output=True, text=True, check=False)
    assert eval_proc.returncode == 0, eval_proc.stderr
    assert os.path.exists(os.path.join(eval_dir, "results.csv"))
