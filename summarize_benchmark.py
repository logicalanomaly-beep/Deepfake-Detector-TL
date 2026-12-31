
import argparse
import csv
import json

from pathlib import Path
from statistics import mean

from src.video_aggregation import (
    aggregate_video,
    AGGREGATION_METHODS
)


BENCHMARK = Path("outputs/benchmark")

MANIFEST = Path(
    "outputs/benchmark_manifest.json"
)


def safe_divide(numerator, denominator):

    if denominator == 0:
        return None

    return numerator / denominator


def format_percent(value):

    if value is None:
        return "N/A"

    return f"{value:.2%}"


def calculate_metrics(
    records,
    method="mean",
    threshold=0.5
):

    tp = tn = fp = fn = 0

    inconclusive = 0
    errors = 0

    unclassified_real = 0
    unclassified_fake = 0

    coverages = []
    processing_times = []

    for record in records:

        actual = record["actual"]

        processing_times.append(
            record["processing_time"]
        )

        if record["status"] != "ok":

            errors += 1

            predicted = "Error"

        else:

            result = record["result"]

            coverages.append(
                result["coverage"]
            )

            summary = aggregate_video(
                result,
                method=method,
                threshold=threshold,
                min_coverage=0.5
            )

            predicted = summary["label"]

        if predicted == "Inconclusive":

            inconclusive += 1

        if predicted not in ["Real", "Fake"]:

            if actual == "Real":
                unclassified_real += 1
            else:
                unclassified_fake += 1

            continue

        if actual == "Fake":

            if predicted == "Fake":
                tp += 1
            else:
                fn += 1

        else:

            if predicted == "Real":
                tn += 1
            else:
                fp += 1

    total = len(records)

    classified = tp + tn + fp + fn

    accuracy = safe_divide(
        tp + tn,
        classified
    )

    overall_success = safe_divide(
        tp + tn,
        total
    )

    precision = safe_divide(
        tp,
        tp + fp
    )

    recall = safe_divide(
        tp,
        tp + fn
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    specificity = safe_divide(
        tn,
        tn + fp
    )

    false_positive_rate = safe_divide(
        fp,
        fp + tn
    )

    false_negative_rate = safe_divide(
        fn,
        fn + tp
    )

    return {
        "total_videos": total,
        "classified": classified,
        "inconclusive": inconclusive,
        "errors": errors,
        "unclassified_real": unclassified_real,
        "unclassified_fake": unclassified_fake,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "overall_success": overall_success,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "classification_coverage": safe_divide(
            classified,
            total
        ),
        "mean_face_coverage": (
            mean(coverages)
            if coverages else None
        ),
        "mean_processing_time": (
            mean(processing_times)
            if processing_times else None
        )
    }


def main():

    parser = argparse.ArgumentParser(
        description="Summarize benchmark results"
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=10
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=50
    )

    args = parser.parse_args()

    if not 0 <= args.threshold <= 100:

        parser.error(
            "Threshold must be between 0 and 100"
        )

    folder = BENCHMARK / "development"

    paths = sorted(
        folder.glob(
            f"*_n{args.frames}.json"
        )
    )

    if not paths:

        raise FileNotFoundError(
            "No benchmark results found"
        )

    with open(MANIFEST) as file:

        manifest = json.load(file)

    expected_samples = {
        sample["path"]: sample["actual"]
        for sample in manifest["samples"]
        if sample["split"] == "development"
    }

    rows = []

    for path in paths:

        with open(path) as file:

            records = json.load(file)

        actual_samples = {
            record["path"]: record["actual"]
            for record in records
        }

        if (
            actual_samples != expected_samples
            or len(records) != len(expected_samples)
        ):

            raise ValueError(
                f"Incomplete or mismatched results: {path}"
            )

        for method in AGGREGATION_METHODS:

            metrics = calculate_metrics(
                records,
                method=method,
                threshold=args.threshold / 100
            )

            row = {
                "configuration": path.stem,
                "aggregation": method,
                "threshold": args.threshold,
                **metrics
            }

            rows.append(row)

    rows.sort(
        key=lambda row: (
            -1
            if row["overall_success"] is None
            else row["overall_success"]
        ),
        reverse=True
    )

    print("\n--- DEVELOPMENT BENCHMARK ---")

    print(
        f"{'Configuration':<25}"
        f"{'Method':<10}"
        f"{'Accuracy':<12}"
        f"{'Success':<12}"
        f"{'F1':<12}"
        f"{'Coverage':<12}"
    )

    print("-" * 83)

    for row in rows:

        print(
            f"{row['configuration']:<25}"
            f"{row['aggregation']:<10}"
            f"{format_percent(row['accuracy']):<12}"
            f"{format_percent(row['overall_success']):<12}"
            f"{format_percent(row['f1']):<12}"
            f"{format_percent(row['classification_coverage']):<12}"
        )

    output_path = Path(
        f"outputs/development_metrics_"
        f"n{args.frames}_"
        f"t{args.threshold:g}.csv"
    )

    with open(
        output_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\nMetrics saved to:", output_path)


if __name__ == "__main__":
    main()
