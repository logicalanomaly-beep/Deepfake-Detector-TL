import argparse
import hashlib
import json
import subprocess
import sys

from pathlib import Path

from summarize_benchmark import calculate_metrics

from analyze_benchmark import (
    extract_video_scores,
    calculate_roc,
    analyze_errors,
    save_csv
)


OUTPUT = Path("outputs")

MANIFEST = OUTPUT / "benchmark_manifest.json"

CANDIDATE = OUTPUT / "development_candidate.json"

FROZEN = OUTPUT / "final_configuration.json"

TEST_FOLDER = OUTPUT / "benchmark" / "test"
def manifest_hash():

    return hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest()

def freeze_configuration():

    if FROZEN.exists():

        raise FileExistsError(
            "A final configuration is already frozen."
        )

    if any(TEST_FOLDER.glob("*.json")):

        raise RuntimeError(
            "Held-out benchmark results already exist. "
            "Do not select a configuration after "
            "examining test results."
        )

    with open(CANDIDATE) as file:

        candidate = json.load(file)

    model, padding, frames = (
        candidate["configuration"].rsplit("_", 2)
    )

    padding = int(padding[1:])

    frames = int(frames[1:])

    if model not in [
        "baseline",
        "alternative",
        "specialized"
    ]:

        raise ValueError("Unexpected model")

    if candidate["min_coverage"] != 0.5:

        raise ValueError(
            "Minimum coverage does not match "
            "the benchmark metric implementation"
        )

    frozen = {
        "status": "frozen",
        "model": model,
        "padding": padding,
        "frames": frames,
        "aggregation": candidate["aggregation"],
        "threshold": candidate["threshold"],
        "min_coverage": candidate["min_coverage"],
        "development_accuracy": candidate["accuracy"],
        "development_success": candidate["overall_success"],
        "development_auc": candidate["auc"],
        "manifest_sha256": manifest_hash()
    }

    with open(FROZEN, "x") as file:

        json.dump(frozen, file, indent=4)

    print("\n--- FROZEN CONFIGURATION ---")

    for key, value in frozen.items():

        print(f"{key}: {value}")

    print("\nSaved:", FROZEN)

def run_test_benchmark(frozen):

    if frozen["manifest_sha256"] != manifest_hash():

        raise RuntimeError(
            "Dataset manifest changed after "
            "configuration selection"
        )

    command = [
        sys.executable,
        "benchmark.py",
        "--split", "test",
        "--model", frozen["model"],
        "--padding", str(frozen["padding"]),
        "--frames", str(frozen["frames"])
    ]

    print("Running held-out benchmark...")

    subprocess.run(
        command,
        check=True
    )

    output_path = TEST_FOLDER / (
        f"{frozen['model']}_"
        f"p{frozen['padding']}_"
        f"n{frozen['frames']}.json"
    )

    with open(output_path) as file:

        records = json.load(file)

    return records

def validate_test_records(records, frozen):

    with open(MANIFEST) as file:

        manifest = json.load(file)

    expected = {
        sample["path"]: (
            sample["actual"],
            sample["group"]
        )
        for sample in manifest["samples"]
        if sample["split"] == "test"
    }

    observed = {
        record["path"]: (
            record["actual"],
            record["group"]
        )
        for record in records
    }

    if not expected:

        raise ValueError("Empty test set")

    if (
        expected != observed
        or len(records) != len(expected)
    ):

        raise ValueError(
            "Incomplete or mismatched test results"
        )

    for record in records:

        if record["split"] != "test":

            raise ValueError("Wrong dataset split")

        if record["model"] != frozen["model"]:

            raise ValueError("Wrong classifier")

        if record["padding"] != frozen["padding"]:

            raise ValueError("Wrong padding")

        if record["status"] == "ok":

            if (
                record["result"]["requested_frames"]
                != frozen["frames"]
            ):

                raise ValueError(
                    "Wrong frame sampling configuration"
                )

    print("Held-out prediction validation passed")

def evaluate_final_configuration():

    with open(FROZEN) as file:

        frozen = json.load(file)

    if frozen["status"] != "frozen":

        raise ValueError(
            "Invalid final configuration"
        )

    if frozen["min_coverage"] != 0.5:

        raise ValueError(
            "Unexpected coverage requirement"
        )

    records = run_test_benchmark(frozen)

    validate_test_records(records, frozen)

    metrics = calculate_metrics(
        records,
        method=frozen["aggregation"],
        threshold=frozen["threshold"] / 100
    )

    scored_videos = extract_video_scores(
        records,
        frozen["aggregation"]
    )

    points, auc = calculate_roc(
        scored_videos
    )

    report = {
        "configuration": frozen,
        "test_metrics": metrics,
        "test_auc": auc,
        "auc_samples": len(scored_videos),
        "roc_points": points,
        "generalization_gap": (
            frozen["development_success"]
            - metrics["overall_success"]
        )
    }

    output_path = (
        OUTPUT / "final_test_results.json"
    )

    with open(output_path, "w") as file:

        json.dump(report, file, indent=4)

    predictions = analyze_errors(
        records,
        frozen
    )

    save_csv(
        OUTPUT / "final_test_predictions.csv",
        predictions
    )

    print("\n--- FINAL HELD-OUT RESULTS ---")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    print("ROC-AUC:", auc)

    print(
        "Development overall success:",
        frozen["development_success"]
    )

    print(
        "Test overall success:",
        metrics["overall_success"]
    )

    print(
        "Generalization gap:",
        report["generalization_gap"]
    )

    print("\nSaved:", output_path)

    return report

def plot_final_results(report):

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    metrics = report["test_metrics"]

    matrix = [
        [
            metrics["tn"],
            metrics["fp"],
            metrics["unclassified_real"]
        ],
        [
            metrics["fn"],
            metrics["tp"],
            metrics["unclassified_fake"]
        ]
    ]

    # Confusion matrix

    fig, ax = plt.subplots(figsize=(7, 5))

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

    ax.set_title(
        "Final Held-Out Test Confusion Matrix"
    )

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

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "final_test_confusion.png",
        dpi=150
    )

    plt.close(fig)

    # ROC curve

    points = report["roc_points"]

    auc = report["test_auc"]

    if points and auc is not None:

        fpr, tpr = zip(*points)

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        ax.plot(
            fpr,
            tpr,
            marker="o",
            label=f"ROC-AUC = {auc:.3f}"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random discrimination"
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")

        ax.set_title("Final Held-Out Test ROC Curve")

        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / "final_test_roc.png",
            dpi=150
        )

        plt.close(fig)

    print("Final test visualizations saved.")

def main():

    parser = argparse.ArgumentParser(
        description="Final held-out deepfake evaluation"
    )

    parser.add_argument(
        "action",
        choices=["freeze", "evaluate"]
    )

    args = parser.parse_args()

    if args.action == "freeze":

        freeze_configuration()

    elif args.action == "evaluate":

        report = evaluate_final_configuration()

        plot_final_results(report)


if __name__ == "__main__":
    main()
