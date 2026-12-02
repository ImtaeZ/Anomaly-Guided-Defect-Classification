"""Device selection, seeding, CSV logging, and heatmap plotting utilities."""

import csv
import logging
import os
import random
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import PIL
import torch
import tqdm

LOGGER = logging.getLogger(__name__)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve ``'auto'``, ``'cpu'``, ``'cuda'``, or ``'cuda:N'`` to a ``torch.device``."""
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        LOGGER.warning("CUDA requested (%s) but not available; falling back to CPU.", device)
        return torch.device("cpu")
    return selected


def format_device_info(device: torch.device) -> str:
    """Return a human-readable string describing the active compute device."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        return f"cuda:{idx} ({props.name}, {vram_gb:.1f} GB VRAM)"
    return "cpu"


def set_torch_device(gpu_ids: Sequence[int]) -> torch.device:
    """Legacy helper returning ``cuda:<id>`` when ``gpu_ids`` is non-empty, else CPU."""
    if len(gpu_ids) and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_ids[0]}")
    return torch.device("cpu")


def fix_seeds(seed: int, with_torch: bool = True, with_cuda: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    if with_torch:
        torch.manual_seed(seed)
    if with_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def plot_segmentation_images(
    savefolder: str,
    image_paths,
    segmentations,
    anomaly_scores=None,
    mask_paths=None,
    image_transform=lambda x: x,
    mask_transform=lambda x: x,
    save_depth: int = 4,
) -> None:
    """Save side-by-side input, optional ground-truth mask, and predicted heatmap images."""
    masks_provided = mask_paths is not None
    if not masks_provided:
        mask_paths = [None for _ in range(len(image_paths))]
    if anomaly_scores is None:
        anomaly_scores = [None for _ in range(len(image_paths))]

    os.makedirs(savefolder, exist_ok=True)

    for image_path, mask_path, anomaly_score, segmentation in tqdm.tqdm(
        zip(image_paths, mask_paths, anomaly_scores, segmentations),
        total=len(image_paths),
        desc="Saving heatmaps",
        leave=False,
    ):
        image = PIL.Image.open(image_path).convert("RGB")
        image = image_transform(image)
        if not isinstance(image, np.ndarray):
            image = image.numpy()

        num_panels = 3 if masks_provided else 2
        fig, axes = plt.subplots(1, num_panels)
        axes[0].imshow(image.transpose(1, 2, 0))
        axes[0].set_title("Input")
        axes[0].axis("off")

        if masks_provided:
            if mask_path is not None:
                mask = PIL.Image.open(mask_path).convert("RGB")
                mask = mask_transform(mask)
                if not isinstance(mask, np.ndarray):
                    mask = mask.numpy()
            else:
                mask = np.zeros_like(image)
            axes[1].imshow(mask.transpose(1, 2, 0))
            axes[1].set_title("Ground Truth")
            axes[1].axis("off")

        heatmap_ax = axes[2] if masks_provided else axes[1]
        heatmap_ax.imshow(segmentation)
        title = f"Heatmap ({anomaly_score:.3f})" if anomaly_score is not None else "Heatmap"
        heatmap_ax.set_title(title)
        heatmap_ax.axis("off")

        parts = os.path.normpath(image_path).split(os.sep)
        savename = os.path.join(savefolder, "_".join(parts[-save_depth:]))
        fig.set_size_inches(3 * num_panels, 3)
        fig.tight_layout()
        fig.savefig(savename)
        plt.close(fig)


def create_storage_folder(
    main_folder_path: str, project_folder: str, group_folder: str, mode: str = "iterate"
) -> str:
    os.makedirs(main_folder_path, exist_ok=True)
    project_path = os.path.join(main_folder_path, project_folder)
    os.makedirs(project_path, exist_ok=True)
    save_path = os.path.join(project_path, group_folder)
    if mode == "iterate":
        counter = 0
        while os.path.exists(save_path):
            save_path = os.path.join(project_path, f"{group_folder}_{counter}")
            counter += 1
        os.makedirs(save_path)
    elif mode == "overwrite":
        os.makedirs(save_path, exist_ok=True)
    return save_path


def compute_and_store_final_results(
    results_path: str,
    results,
    row_names=None,
    column_names=(
        "instance_auroc",
        "full_pixel_auroc",
        "anomaly_pixel_auroc",
    ),
):
    """Write per-category and mean metrics to ``results.csv``."""
    os.makedirs(results_path, exist_ok=True)
    column_names = list(column_names)
    if row_names is not None:
        assert len(row_names) == len(results), "#Rownames != #Result-rows."

    mean_metrics = {}
    for i, key in enumerate(column_names):
        mean_metrics[key] = float(np.mean([row[i] for row in results]))

    savename = os.path.join(results_path, "results.csv")
    with open(savename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        header = (["Row Names"] + column_names) if row_names is not None else column_names
        writer.writerow(header)
        for i, row in enumerate(results):
            writer.writerow(([row_names[i]] + list(row)) if row_names is not None else row)
        mean_row = list(mean_metrics.values())
        writer.writerow((["Mean"] + mean_row) if row_names is not None else mean_row)

    LOGGER.info("Saved metrics CSV to %s", savename)
    return {f"mean_{key}": value for key, value in mean_metrics.items()}
