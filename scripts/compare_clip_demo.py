"""Compare few-shot CLIP classifiers with the same query images."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

from compare_clip_few_shot import extract_embeddings, load_comparison, prototype_scores, write_csv
from src.classification.clip import ClipClassifier
from src.evaluation.utils import resolve_device


def evaluate_demo_classifiers(full, crops, labels, names, repeats, seed):
    classes = np.unique(labels)
    class_members = [np.flatnonzero(labels == label) for label in classes]
    if any(len(members) <= 5 for members in class_members):
        raise ValueError("At least six images per class are needed for a 5-shot comparison.")
    fused = np.concatenate((full, crops), axis=1) / np.sqrt(2)
    svm_configs = [
        ("linear_svm_5shot_full", full, SVC(kernel="linear", C=1)),
        ("linear_svm_5shot_full_plus_crop", fused, SVC(kernel="linear", C=1)),
        ("rbf_svm_5shot_full", full, SVC(kernel="rbf", C=4, gamma="scale")),
        ("rbf_svm_5shot_full_plus_crop", fused, SVC(kernel="rbf", C=4, gamma="scale")),
    ]
    metrics = []
    splits = []
    rng = np.random.default_rng(seed)
    for split in range(repeats):
        support = np.stack([rng.choice(members, 5, replace=False) for members in class_members])
        query = np.ones(len(labels), dtype=bool)
        query[support.ravel()] = False
        truth = labels[query]
        splits.append(dict(
            split=split,
            support_3shot="|".join(names[index] for index in support[:, :3].ravel()),
            support_5shot="|".join(names[index] for index in support.ravel()),
        ))

        predictions = {}
        for shots in (3, 5):
            reference = support[:, :shots]
            scores = 0.5 * (prototype_scores(full, reference, query) + prototype_scores(crops, reference, query))
            predictions[f"prototype_{shots}shot_full_plus_crop"] = classes[scores.argmax(axis=1)]
        reference = support.ravel()
        for name, features, svm in svm_configs:
            svm.fit(features[reference], labels[reference])
            predictions[name] = svm.predict(features[query])

        for method, predicted in predictions.items():
            correct = truth == predicted
            metrics.append(dict(
                split=split, method=method, queries=len(truth),
                top1_accuracy=correct.mean(),
                macro_recall=np.mean([correct[truth == label].mean() for label in classes]),
            ))
    return metrics, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.repeats, args.batch_size) < 1 or args.seed < 0:
        parser.error("repeats and batch size must be positive, and seed must be non-negative")

    samples = load_comparison(args.comparison_csv)
    names, labels, _, _ = zip(*samples, strict=True)
    classifier = ClipClassifier(resolve_device(args.device))
    print(f"Encoding {len(samples)} images and their PatchCore crops.", flush=True)
    embeddings = extract_embeddings(
        classifier, samples, args.data_dir, args.batch_size, methods=("full_image", "patchcore_crop"),
    )
    metrics, splits = evaluate_demo_classifiers(
        embeddings["full_image"], embeddings["patchcore_crop"], np.asarray(labels),
        names, args.repeats, args.seed,
    )
    summary = []
    for method in dict.fromkeys(row["method"] for row in metrics):
        rows = [row for row in metrics if row["method"] == method]
        accuracy = np.array([row["top1_accuracy"] for row in rows])
        recall = np.array([row["macro_recall"] for row in rows])
        summary.append(dict(
            method=method, repeats=args.repeats, seed=args.seed, queries_per_split=rows[0]["queries"],
            mean_top1_accuracy=accuracy.mean(), sd_top1_accuracy=accuracy.std(),
            mean_macro_recall=recall.mean(), sd_macro_recall=recall.std(),
        ))
        print(f"{method:35} top-1 {accuracy.mean():.2%}, macro recall {recall.mean():.2%}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "demo_classifier_summary.csv", summary)
    write_csv(args.output_dir / "demo_classifier_split_metrics.csv", metrics)
    write_csv(args.output_dir / "demo_classifier_support_images.csv", splits)


if __name__ == "__main__":
    main()
