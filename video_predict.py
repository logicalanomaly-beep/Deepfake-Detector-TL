
import argparse
import json
import time

from pathlib import Path

from src.deepfake_classifier import (
    DeepfakeClassifier,
    BASELINE_MODEL,
    ALTERNATIVE_MODEL
)

from src.video_detector import analyze_video

from src.video_aggregation import (
    aggregate_video,
    AGGREGATION_METHODS
)


def main():

    parser = argparse.ArgumentParser(
        description="Video deepfake detection"
    )

    parser.add_argument(
        "video_path",
        nargs="?",
        default="samples/video.mp4"
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "alternative"],
        default="baseline"
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=10
    )

    parser.add_argument(
        "--padding",
        type=int,
        default=0
    )

    parser.add_argument(
        "--aggregation",
        choices=AGGREGATION_METHODS,
        default="mean"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=50
    )

    parser.add_argument(
        "--min-coverage",
        type=float,
        default=50
    )

    args = parser.parse_args()

    # Validate arguments

    if not 1 <= args.frames <= 30:
        parser.error(
            "--frames must be between 1 and 30"
        )

    if not 0 <= args.padding <= 40:
        parser.error(
            "--padding must be between 0 and 40"
        )

    if not 0 <= args.threshold <= 100:
        parser.error(
            "--threshold must be between 0 and 100"
        )

    if not 0 <= args.min_coverage <= 100:
        parser.error(
            "--min-coverage must be between 0 and 100"
        )

    if not Path(args.video_path).is_file():
        parser.error("Video file does not exist")

    # Select and load model

    model_id = (
        BASELINE_MODEL
        if args.model == "baseline"
        else ALTERNATIVE_MODEL
    )

    print("Loading model:", model_id)

    classifier = DeepfakeClassifier(model_id)

    print("Analyzing video...")

    # Perform video analysis

    start_time = time.perf_counter()

    result = analyze_video(
        args.video_path,
        classifier,
        n_frames=args.frames,
        padding=args.padding / 100
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    # Display video metadata

    print("\n--- Video Information ---")

    info = result["video_info"]

    print("FPS:", info["fps"])
    print("Total frames:", info["total_frames"])
    print("Duration:", info["duration"])

    # Display individual frame predictions

    print("\n--- Frame Predictions ---")

    for frame in result["frame_results"]:

        index = frame["frame_index"]
        timestamp = frame["timestamp"]

        print(f"\nFrame {index}")

        if timestamp is not None:
            print(f"Timestamp: {timestamp:.2f}s")

        print("Faces detected:", frame["face_count"])

        if frame["face_count"] == 0:

            print("No face detected")
            continue

        for i, prediction in enumerate(
            frame["predictions"]
        ):

            print(
                f"Face {i+1}: "
                f"{prediction['label']} | "
                f"Fake score: "
                f"{prediction['fake_score']:.2%}"
            )

        print(
            f"Maximum fake score: "
            f"{frame['max_fake_score']:.2%}"
        )

        print(
            f"Mean fake score: "
            f"{frame['mean_fake_score']:.2%}"
        )

    # Display analysis summary

    print("\n--- Analysis Summary ---")

    print("Model:", args.model)
    print("Padding:", args.padding, "%")

    print(
        "Frames requested:",
        result["requested_frames"]
    )

    print(
        "Frames sampled:",
        result["sampled_frames"]
    )

    print(
        "Frames with faces:",
        result["frames_with_faces"]
    )

    print(
        "Total face detections:",
        result["total_faces"]
    )

    print(
        f"Face detection coverage: "
        f"{result['coverage']:.2%}"
    )

    print(
        f"Processing time: "
        f"{elapsed_time:.2f} seconds"
    )

    if result["frames_with_faces"] == 0:

        print(
            "Insufficient facial information "
            "for video classification."
        )

    result["processing_time"] = elapsed_time

    # Day 9: Aggregate video scores

    summary = aggregate_video(
        result,
        method=args.aggregation,
        threshold=args.threshold / 100,
        min_coverage=args.min_coverage / 100
    )

    result["summary"] = summary

    # Display video-level prediction

    print("\n--- Video-Level Prediction ---")

    print("Prediction:", summary["label"])

    print(
        "Aggregation method:",
        summary["method"]
    )

    if summary["video_score"] is not None:

        print(
            f"Video score: "
            f"{summary['video_score']:.2%}"
        )

    else:

        print("Video score: N/A")

    print(
        f"Decision threshold: "
        f"{summary['threshold']:.2%}"
    )

    print(
        f"Minimum coverage required: "
        f"{summary['min_coverage']:.2%}"
    )

    print("Real frames:", summary["real_frames"])
    print("Fake frames:", summary["fake_frames"])

    if summary["reason"]:
        print("Reason:", summary["reason"])

    # Compare all aggregation methods

    print("\n--- Aggregation Comparison ---")

    for method, score in summary["scores"].items():

        if score is None:
            print(f"{method}: N/A")

        else:
            print(f"{method}: {score:.2%}")

    print(
        "\nWarning: Model scores are not "
        "definitive evidence of authenticity."
    )

    # Save results to JSON

    output_dir = Path("outputs")

    output_dir.mkdir(exist_ok=True)

    video_name = Path(args.video_path).stem

    output_path = output_dir / (
        f"{video_name}_{args.model}_"
        f"p{args.padding}_n{args.frames}_"
        f"{args.aggregation}_"
        f"t{args.threshold:g}_"
        f"c{args.min_coverage:g}.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
