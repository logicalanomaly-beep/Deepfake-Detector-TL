import csv
import json

from pathlib import Path
from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.video_aggregation import (
    aggregate_video,
    AGGREGATION_METHODS
)

from summarize_benchmark import calculate_metrics


OUTPUT = Path("outputs")

MANIFEST = OUTPUT / "benchmark_manifest.json"

BENCHMARK = OUTPUT / "benchmark" / "development"

THRESHOLDS = list(range(0, 101, 5))

MIN_COVERAGE = 0.5

CONFIGURATIONS = [
    "baseline_p0_n10",
    "baseline_p20_n10",
    "alternative_p0_n10",
    "alternative_p20_n10",
    "specialized_p0_n10",
    "specialized_p20_n10"
]

def load_results():

    with open(MANIFEST) as file:
        manifest = json.load(file)

    expected = {
        sample["path"]: (
            sample["actual"],
            sample["group"]
        )
        for sample in manifest["samples"]
        if sample["split"] == "development"
    }

    if not expected:
        raise ValueError("No development samples found")

    datasets = {}

    for configuration in CONFIGURATIONS:

        path = BENCHMARK / f"{configuration}.json"

        with open(path) as file:
            records = json.load(file)

        observed = {
            record["path"]: (
                record["actual"],
                record["group"]
            )
            for record in records
        }

        if (
            observed != expected
            or len(records) != len(expected)
            or any(
                record["split"] != "development"
                for record in records
            )
        ):

            raise ValueError(
                f"Benchmark mismatch: {path}"
            )

        datasets[configuration] = records

        print(
            f"Loaded {configuration}: "
            f"{len(records)} videos"
        )

    return datasets

def extract_video_scores(records, method):

    scored_videos = []

    for record in records:

        if record["status"] != "ok":
            continue

        summary = aggregate_video(
            record["result"],
            method=method,
            threshold=0.5,
            min_coverage=MIN_COVERAGE
        )

        if summary["label"] == "Inconclusive":
            continue

        score = summary["video_score"]

        if score is not None:

            scored_videos.append((
                record["actual"],
                score
            ))

    return scored_videos

def calculate_roc(scored_videos):

    positives = sum(
        actual == "Fake"
        for actual, score in scored_videos
    )

    negatives = sum(
        actual == "Real"
        for actual, score in scored_videos
    )

    if positives == 0 or negatives == 0:

        return [], None

    thresholds = sorted(
        {
            score
            for actual, score in scored_videos
        },
        reverse=True
    )

    points = [(0.0, 0.0)]

    for threshold in thresholds:

        tp = sum(
            actual == "Fake"
            and score >= threshold
            for actual, score in scored_videos
        )

        fp = sum(
            actual == "Real"
            and score >= threshold
            for actual, score in scored_videos
        )

        tpr = tp / positives

        fpr = fp / negatives

        points.append((fpr, tpr))

    auc = 0.0

    for i in range(1, len(points)):

        x1, y1 = points[i - 1]

        x2, y2 = points[i]

        area = (
            (x2 - x1) *
            (y1 + y2) / 2
        )

        auc += area

    return points, auc

def search_thresholds(datasets):

    rows = []

    roc_details = {}

    for configuration, records in datasets.items():

        for method in AGGREGATION_METHODS:

            scored_videos = extract_video_scores(
                records,
                method
            )

            points, auc = calculate_roc(
                scored_videos
            )

            roc_details[(configuration, method)] = {
                "points": points,
                "auc": auc,
                "scored_videos": len(scored_videos),
                "total_videos": len(records)
            }

            for threshold in THRESHOLDS:

                metrics = calculate_metrics(
                    records,
                    method=method,
                    threshold=threshold / 100
                )

                real_total = (
                    metrics["tn"]
                    + metrics["fp"]
                    + metrics["unclassified_real"]
                )

                fake_total = (
                    metrics["tp"]
                    + metrics["fn"]
                    + metrics["unclassified_fake"]
                )

                real_success = (
                    metrics["tn"] / real_total
                )

                fake_success = (
                    metrics["tp"] / fake_total
                )

                row = {
                    "configuration": configuration,
                    "aggregation": method,
                    "threshold": threshold,
                    "auc": auc,
                    "auc_samples": len(scored_videos),
                    "real_success": real_success,
                    "fake_success": fake_success,
                    "worst_class_success": min(
                        real_success,
                        fake_success
                    ),
                    **metrics
                }

                rows.append(row)

    rows.sort(
        key=lambda row: (
            -row["overall_success"],
            -row["worst_class_success"],
            abs(row["threshold"] - 50),
            row["configuration"],
            row["aggregation"]
        )
    )

    return rows, roc_details

def plot_roc_curves(roc_details, method):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for (configuration, aggregation), detail in (
        roc_details.items()
    ):

        if aggregation != method:
            continue

        if detail["auc"] is None:
            continue

        fpr, tpr = zip(
            *detail["points"]
        )

        ax.plot(
            fpr,
            tpr,
            marker="o",
            markersize=3,
            label=(
                f"{configuration} "
                f"(AUC={detail['auc']:.3f})"
            )
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random discrimination"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        f"Development ROC Curves — {method}"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.legend(fontsize=8)

    ax.grid(alpha=0.25)

    fig.tight_layout()

    path = OUTPUT / "development_roc.png"

    fig.savefig(path, dpi=150)

    plt.close(fig)

    print("ROC plot saved:", path)

def plot_confusion_matrix(best):

    matrix = [
        [
            best["tn"],
            best["fp"],
            best["unclassified_real"]
        ],
        [
            best["fn"],
            best["tp"],
            best["unclassified_fake"]
        ]
    ]

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks([0, 1, 2])

    ax.set_xticklabels([
        "Real",
        "Fake",
        "Unclassified"
    ])

    ax.set_yticks([0, 1])

    ax.set_yticklabels([
        "Real",
        "Fake"
    ])

    ax.set_xlabel("Predicted label")

    ax.set_ylabel("Actual label")

    maximum = max(
        max(row) for row in matrix
    )

    for i in range(2):

        for j in range(3):

            value = matrix[i][j]

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=16,
                color=(
                    "white"
                    if value > maximum / 2
                    else "black"
                )
            )

    ax.set_title(
        f"{best['configuration']}\n"
        f"{best['aggregation']} | "
        f"Threshold: {best['threshold']}%"
    )

    fig.tight_layout()

    path = OUTPUT / "development_confusion.png"

    fig.savefig(path, dpi=150)

    plt.close(fig)

    print("Confusion matrix saved:", path)

def analyze_errors(records, best):

    rows = []

    for record in records:

        actual = record["actual"]

        score = None
        coverage = None

        if record["status"] != "ok":

            predicted = "Error"

        else:

            summary = aggregate_video(
                record["result"],
                method=best["aggregation"],
                threshold=best["threshold"] / 100,
                min_coverage=MIN_COVERAGE
            )

            predicted = summary["label"]

            score = summary["video_score"]

            coverage = summary["coverage"]

        if predicted not in ["Real", "Fake"]:

            outcome = "Unclassified"

        elif actual == "Fake":

            outcome = (
                "TP"
                if predicted == "Fake"
                else "FN"
            )

        else:

            outcome = (
                "TN"
                if predicted == "Real"
                else "FP"
            )

        rows.append({
            "video": record["path"],
            "group": record["group"],
            "actual": actual,
            "predicted": predicted,
            "video_score": score,
            "coverage": coverage,
            "outcome": outcome
        })

    return rows
def save_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)

    print("Saved:", path)

def main():

    datasets = load_results()

    rows, roc_details = search_thresholds(
        datasets
    )

    print("\nTotal combinations:", len(rows))

    print("\n--- TOP 10 CONFIGURATIONS ---")

    print(
        f"{'Configuration':<25}"
        f"{'Method':<10}"
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Success':<12}"
        f"{'F1':<12}"
    )

    for row in rows[:10]:

        f1_text = (
            f"{row['f1']:.2%}"
            if row["f1"] is not None
            else "N/A"
        )

        accuracy_text = (
            f"{row['accuracy']:.2%}"
            if row["accuracy"] is not None
            else "N/A"
        )

        print(
            f"{row['configuration']:<25}"
            f"{row['aggregation']:<10}"
            f"{row['threshold']:<12}"
            f"{accuracy_text:<12}"
            f"{row['overall_success']:<12.2%}"
            f"{f1_text:<12}"
        )

    best = rows[0]

    print("\n--- LEADING DEVELOPMENT CONFIGURATION ---")

    for key in [
        "configuration",
        "aggregation",
        "threshold",
        "accuracy",
        "overall_success",
        "precision",
        "recall",
        "f1",
        "specificity",
        "auc",
        "classification_coverage",
        "tp",
        "tn",
        "fp",
        "fn"
    ]:

        print(f"{key}: {best[key]}")

    save_csv(
        OUTPUT / "development_threshold_search.csv",
        rows
    )

    # Save AUC for all model-padding-method combinations.

    auc_rows = []

    for (configuration, method), detail in (
        roc_details.items()
    ):

        auc_rows.append({
            "configuration": configuration,
            "aggregation": method,
            "auc": detail["auc"],
            "scored_videos": detail["scored_videos"],
            "total_videos": detail["total_videos"]
        })

    auc_rows.sort(
        key=lambda row: (
            row["auc"]
            if row["auc"] is not None
            else -1
        ),
        reverse=True
    )

    print("\n--- ROC-AUC RESULTS ---")

    for row in auc_rows:

        print(
            row["configuration"],
            row["aggregation"],
            row["auc"]
        )

    save_csv(
        OUTPUT / "development_auc.csv",
        auc_rows
    )

    # Save provisional configuration.

    candidate_path = (
        OUTPUT / "development_candidate.json"
    )

    with open(candidate_path, "w") as file:

        json.dump({
            "status": "provisional",
            "min_coverage": MIN_COVERAGE,
            **best
        }, file, indent=4)

    # Generate visualizations.

    plot_roc_curves(
        roc_details,
        best["aggregation"]
    )

    plot_confusion_matrix(best)

    # Examine individual video outcomes.

    error_rows = analyze_errors(
        datasets[best["configuration"]],
        best
    )

    save_csv(
        OUTPUT / "development_video_predictions.csv",
        error_rows
    )

    print("\n--- CLASSIFICATION ERRORS ---")

    for row in error_rows:

        if row["outcome"] not in ["TP", "TN"]:

            score = row["video_score"]

            score_text = (
                f"{score:.2%}"
                if score is not None
                else "N/A"
            )

            print(
                Path(row["video"]).name,
                row["actual"],
                "->",
                row["predicted"],
                score_text,
                row["outcome"]
            )

    # Examine performance across source groups.

    totals = Counter(
        row["group"]
        for row in error_rows
    )

    correct = Counter(
        row["group"]
        for row in error_rows
        if row["outcome"] in ["TP", "TN"]
    )

    print("\n--- SOURCE GROUP PERFORMANCE ---")

    for group in sorted(totals):

        print(
            group,
            f"{correct[group]}/{totals[group]}"
        )

    # Check nearby thresholds.

    print("\n--- NEARBY THRESHOLDS ---")

    for row in sorted(
        rows,
        key=lambda row: row["threshold"]
    ):

        if (
            row["configuration"]
            == best["configuration"]

            and row["aggregation"]
            == best["aggregation"]

            and abs(
                row["threshold"]
                - best["threshold"]
            ) <= 5
        ):

            print(
                row["threshold"],
                f"{row['overall_success']:.2%}"
            )

    print(
        "\nDevelopment analysis complete. "
        "Held-out test set not evaluated."
    )


if __name__ == "__main__":
    main()
