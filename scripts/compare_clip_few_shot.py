"""Measure whether PatchCore crop locations improve few-shot CLIP classification."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classification.clip import BOX_COLUMNS, ClipClassifier
from src.evaluation.utils import resolve_device


METHODS = ("full_image", "patchcore_crop", "center_crop", "ground_truth_crop")
FULL_PATCHCORE = "full_plus_patchcore"
FULL_CENTER = "full_plus_center"
FUSION_BASELINES = ("full_image", FULL_CENTER)
CONFUSION_METHODS = ("full_image", FULL_CENTER, FULL_PATCHCORE)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--fuse-views", action="store_true",
        help="Compare full-image scores with equal-weight full-image and crop scores.",
    )
    parser.add_argument("--confusion-svg", type=Path, help="Save the three fusion comparison matrices as SVG.")
    args = parser.parse_args()
    if min(args.shots, args.repeats, args.batch_size) < 1 or args.seed < 0:
        parser.error("shots, repeats and batch size must be positive, and seed must be non-negative")
    if args.confusion_svg and not args.fuse_views:
        parser.error("--confusion-svg requires --fuse-views")
    return args


def load_comparison(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = {method: {} for method in METHODS if method != "center_crop"}
        for row in csv.DictReader(source):
            method, name = row["method"], row["image"]
            if name in rows[method]:
                raise ValueError(f"Duplicate {method} row for {name}.")
            rows[method][name] = row

    full = rows["full_image"]
    predicted = rows["patchcore_crop"]
    annotated = rows["ground_truth_crop"]
    if not full or full.keys() != predicted.keys() or full.keys() != annotated.keys():
        raise ValueError("Expected the same images for full, PatchCore and ground-truth views.")

    samples = []
    for name, row in sorted(full.items()):
        label = row["ground_truth"]
        if label == "good":
            raise ValueError("Expected the comparison CSV of labeled defective images.")
        boxes = []
        for crop in (predicted[name], annotated[name]):
            if crop["ground_truth"] != label or crop["status"] != "classified":
                raise ValueError(f"Expected both crops and consistent labels for {name}.")
            boxes.append(tuple(int(crop[key]) for key in BOX_COLUMNS))
        samples.append((name, label, *boxes))
    return samples


def image_views(image, predicted_box, annotated_box):
    width, height = image.size
    for left, top, right, bottom in (predicted_box, annotated_box):
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Crop coordinates are outside the original image: {image.filename}")
    crop_width = predicted_box[2] - predicted_box[0]
    crop_height = predicted_box[3] - predicted_box[1]
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    center_box = (left, top, left + crop_width, top + crop_height)
    return image, image.crop(predicted_box), image.crop(center_box), image.crop(annotated_box)


def extract_embeddings(classifier, samples, data_dir, batch_size, *, methods=METHODS):
    batches = {method: [] for method in methods}
    for offset in range(0, len(samples), batch_size):
        inputs = {method: [] for method in methods}
        for name, _, predicted_box, annotated_box in samples[offset : offset + batch_size]:
            with Image.open(data_dir / name) as source:
                views = image_views(source, predicted_box, annotated_box)
                for method, view in zip(METHODS, views, strict=True):
                    if method in inputs:
                        inputs[method].append(view.convert("RGB"))
        for method, images in inputs.items():
            batches[method].append(classifier.encode_images(images).cpu().numpy())
    return {method: np.concatenate(parts) for method, parts in batches.items()}


def prototype_scores(features, support, query):
    prototypes = features[support].mean(axis=1)
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    prototypes /= np.maximum(norms, 1e-12)
    return features[query] @ prototypes.T


def evaluate_splits(embeddings, labels, names, shots, repeats, seed, *, fuse_views=False, collect_confusion=False):
    classes = np.unique(labels)
    class_members = [np.flatnonzero(labels == label) for label in classes]
    if any(len(members) <= shots for members in class_members):
        raise ValueError(f"Each class needs at least {shots + 1} images.")
    rng = np.random.default_rng(seed)
    metrics = []
    splits = []
    query_counts = np.zeros(len(labels), dtype=np.int32)
    paired_differences = {method: np.zeros_like(query_counts) for method in FUSION_BASELINES}
    confusion = {
        method: np.zeros((len(classes), len(classes)), dtype=int)
        for method in CONFUSION_METHODS
    } if collect_confusion else {}
    for split in range(repeats):
        support = np.stack([rng.choice(members, shots, replace=False) for members in class_members])
        query = np.ones(len(labels), dtype=bool)
        query[support.ravel()] = False
        truth = labels[query]
        splits.append(dict(split=split, support_images="|".join(names[index] for index in support.ravel())))
        scores = {
            method: prototype_scores(features, support, query)
            for method, features in embeddings.items()
        }
        if fuse_views:
            full_scores = scores["full_image"]
            scores[FULL_PATCHCORE] = 0.5 * (full_scores + scores["patchcore_crop"])
            scores[FULL_CENTER] = 0.5 * (full_scores + scores["center_crop"])
        correctness = {}
        for method, method_scores in scores.items():
            predicted = method_scores.argmax(axis=1)
            if method in confusion:
                np.add.at(confusion[method], (np.searchsorted(classes, truth), predicted), 1)
            correct = classes[predicted] == truth
            correctness[method] = correct
            metrics.append(dict(
                split=split, method=method, queries=len(truth),
                top1_accuracy=correct.mean(),
                macro_recall=np.mean([correct[truth == label].mean() for label in classes]),
            ))
        if fuse_views:
            query_counts[query] += 1
            proposed_correct = correctness[FULL_PATCHCORE].astype(np.int32)
            for baseline, differences in paired_differences.items():
                differences[query] += proposed_correct - correctness[baseline]
    effects = (
        bootstrap_fusion_effects(paired_differences, query_counts, class_members, seed)
        if fuse_views else []
    )
    return metrics, splits, effects, confusion


def bootstrap_fusion_effects(paired_differences, query_counts, class_members, seed, draws=10_000):
    """Resample paired original images within classes, keeping their query appearances together."""
    rng = np.random.default_rng(seed)
    macro_deltas = {baseline: 0.0 for baseline in paired_differences}
    bootstrap = {baseline: np.zeros(draws) for baseline in paired_differences}
    for members in class_members:
        evaluated = members[query_counts[members] > 0]
        sampled = rng.choice(evaluated, size=(draws, len(evaluated)), replace=True)
        sampled_counts = query_counts[sampled].sum(axis=1)
        for baseline, differences in paired_differences.items():
            macro_deltas[baseline] += differences[evaluated].sum() / query_counts[evaluated].sum()
            bootstrap[baseline] += differences[sampled].sum(axis=1) / sampled_counts
    effects = []
    for baseline in paired_differences:
        low, high = np.quantile(bootstrap[baseline] / len(class_members), [0.025, 0.975])
        effects.append(dict(
            method=FULL_PATCHCORE, baseline=baseline, metric="macro_recall",
            difference=macro_deltas[baseline] / len(class_members),
            ci95_low=low, ci95_high=high, bootstrap_draws=draws,
            images=int(np.count_nonzero(query_counts)),
        ))
    return effects


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion(path, matrices, classes):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    titles = ("A. Full image", "B. Full + center crop", "C. Full + PatchCore crop")
    display_names = {"contamination": "Contam.", "faulty_imprint": "Imprint"}
    labels = [display_names.get(label, label.replace("_", " ").capitalize()) for label in classes]
    plt.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "pill-confusion", "font.size": 11})
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.55), sharey=True)
    figure.subplots_adjust(left=0.098, right=0.923, bottom=0.24, top=0.91, wspace=0.11)
    for axis, title, matrix in zip(axes, titles, matrices.values(), strict=True):
        percentages = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        image = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        axis.set_title(title, fontsize=12, fontweight="bold", pad=8)
        axis.set_xticks(range(len(classes)), labels, rotation=46, ha="right", rotation_mode="anchor")
        axis.set_yticks(range(len(classes)), labels)
        axis.tick_params(length=0, pad=4)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for (row, column), value in np.ndenumerate(percentages):
            axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=10,
                      color="white" if value >= 60 else "#14283c",
                      weight="bold" if row == column else "normal")
    figure.supxlabel("Predicted class", y=0.015)
    figure.supylabel("True class", x=0.012)
    color_axis = figure.add_axes((0.942, 0.245, 0.012, 0.64))
    colorbar = figure.colorbar(image, cax=color_axis, ticks=[0, 50, 100])
    colorbar.ax.tick_params(length=2, labelsize=9)
    colorbar.outline.set_visible(False)
    figure.savefig(path, metadata={"Date": None})
    plt.close(figure)


def main():
    args = parse_args()
    samples = load_comparison(args.comparison_csv)
    names, labels, _, _ = zip(*samples, strict=True)
    classifier = ClipClassifier(resolve_device(args.device))
    print(f"Encoding {len(samples)} images from {len(set(labels))} classes in four views.", flush=True)
    embeddings = extract_embeddings(classifier, samples, args.data_dir, args.batch_size)
    metrics, splits, effects, confusion = evaluate_splits(
        embeddings, np.asarray(labels), names, args.shots, args.repeats, args.seed,
        fuse_views=args.fuse_views, collect_confusion=bool(args.confusion_svg),
    )
    summary = []
    reported_methods = (*METHODS, FULL_PATCHCORE, FULL_CENTER) if args.fuse_views else METHODS
    for method in reported_methods:
        rows = [row for row in metrics if row["method"] == method]
        top1 = np.array([row["top1_accuracy"] for row in rows])
        recall = np.array([row["macro_recall"] for row in rows])
        summary.append(dict(
            method=method, shots=args.shots, repeats=args.repeats, seed=args.seed,
            queries_per_split=rows[0]["queries"],
            mean_top1_accuracy=top1.mean(), sd_top1_accuracy=top1.std(),
            mean_macro_recall=recall.mean(), sd_macro_recall=recall.std(),
        ))
        print(f"{method:20} top-1 {top1.mean():.2%}, macro recall {recall.mean():.2%}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "few_shot_summary.csv", summary)
    write_csv(args.output_dir / "few_shot_split_metrics.csv", metrics)
    write_csv(args.output_dir / "few_shot_support_images.csv", splits)
    if effects:
        write_csv(args.output_dir / "few_shot_fusion_effects.csv", effects)
        for row in effects:
            print(
                f"Macro recall vs {row['baseline']}: {row['difference']:+.2%} "
                f"(95% CI {row['ci95_low']:+.2%}, {row['ci95_high']:+.2%})",
                flush=True,
            )
    if confusion:
        classes = sorted(set(labels))
        plot_confusion(args.confusion_svg, confusion, classes)
        counts = [
            dict(method=method, true_class=classes[row], predicted_class=classes[column], count=count)
            for method, matrix in confusion.items()
            for (row, column), count in np.ndenumerate(matrix)
        ]
        write_csv(args.output_dir / "few_shot_confusion_counts.csv", counts)


if __name__ == "__main__":
    main()
