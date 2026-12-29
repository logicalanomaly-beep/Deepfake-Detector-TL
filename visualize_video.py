
import argparse
import json
import math

from pathlib import Path

import matplotlib.pyplot as plt

from src.video_aggregation import aggregate_video


def visualize_results(json_path):

    with open(json_path, "r") as file:
        result = json.load(file)

    frames = result["frame_results"]

    if not frames:
        raise ValueError("No sampled frames found")

    summary = result.get("summary")

    if summary is None:
        summary = aggregate_video(result)

    timestamps_available = all(
        frame["timestamp"] is not None
        for frame in frames
    )

    if timestamps_available:

        x_values = [
            frame["timestamp"]
            for frame in frames
        ]

        x_label = "Timestamp (seconds)"

    else:

        x_values = [
            frame["frame_index"]
            for frame in frames
        ]

        x_label = "Frame index"

    scores = [
        frame["max_fake_score"] * 100
        if frame["max_fake_score"] is not None
        else math.nan
        for frame in frames
    ]

    plt.figure(figsize=(10, 5))

    plt.plot(
        x_values,
        scores,
        marker="o",
        linewidth=2,
        label="Frame fake score"
    )

    plt.axhline(
        y=50,
        linestyle="--",
        label="Frame voting threshold"
    )

    plt.xlabel(x_label)

    plt.ylabel("Fake score (%)")

    plt.ylim(0, 105)

    plt.title(
        f"Video Deepfake Analysis — "
        f"{summary['label']}\n"
        f"Face coverage: "
        f"{summary['coverage']:.0%}"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_path = Path(json_path).with_suffix(".png")

    plt.savefig(
        output_path,
        dpi=150
    )

    plt.close()

    print("Visualization saved to:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Visualize video deepfake scores"
    )

    parser.add_argument("json_path")

    args = parser.parse_args()

    visualize_results(args.json_path)


if __name__ == "__main__":
    main()
