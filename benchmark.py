
import argparse
import json
import time

from pathlib import Path

from src.deepfake_classifier import (
    DeepfakeClassifier,
    BASELINE_MODEL,
    ALTERNATIVE_MODEL,
    SPECIALIZED_MODEL
)

from src.video_detector import analyze_video


MANIFEST = Path(
    "outputs/benchmark_manifest.json"
)

OUTPUT = Path("outputs/benchmark")

MODELS = {
    "baseline": BASELINE_MODEL,
    "alternative": ALTERNATIVE_MODEL,
    "specialized": SPECIALIZED_MODEL
}

PADDINGS = [0, 20]


def load_samples(split):

    with open(MANIFEST) as file:

        manifest = json.load(file)

    return [
        sample
        for sample in manifest["samples"]
        if sample["split"] == split
    ]


def evaluate_configuration(
    samples,
    classifier,
    model_name,
    padding,
    n_frames,
    split
):

    records = []

    output_dir = OUTPUT / split

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        f"{model_name}_p{padding}_"
        f"n{n_frames}.json"
    )

    if output_path.exists():

        print(
            "Already evaluated:",
            output_path
        )

        return

    print("\n" + "=" * 50)

    print(
        f"Model: {model_name} | "
        f"Padding: {padding}%"
    )

    for i, sample in enumerate(
        samples,
        start=1
    ):

        path = sample["path"]

        record = {
            **sample,
            "model": model_name,
            "padding": padding
        }

        start_time = time.perf_counter()

        try:

            result = analyze_video(
                path,
                classifier,
                n_frames=n_frames,
                padding=padding / 100
            )

            record["status"] = "ok"

            record["result"] = result

        except Exception as error:

            record["status"] = "error"

            record["error"] = str(error)

        elapsed = (
            time.perf_counter() - start_time
        )

        record["processing_time"] = elapsed

        records.append(record)

        print(
            f"[{i}/{len(samples)}] "
            f"{Path(path).name} | "
            f"{sample['actual']} | "
            f"{record['status']} | "
            f"{elapsed:.2f}s"
        )

    # Save all predictions for later analysis.

    with open(output_path, "w") as file:

        json.dump(records, file, indent=4)

    print("\nSaved:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="FaceForensics++ benchmark"
    )

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development"
    )

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default=None
    )

    parser.add_argument(
        "--padding",
        type=int,
        choices=PADDINGS,
        default=None
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if not 1 <= args.frames <= 30:

        parser.error(
            "--frames must be between 1 and 30"
        )

    if args.split == "test" and (
        args.model is None
        or args.padding is None
    ):

        parser.error(
            "Test evaluation requires a selected "
            "model and padding configuration"
        )

    samples = load_samples(args.split)

    if not samples:

        raise ValueError(
            "No samples found for this split"
        )

    models = (
        [args.model]
        if args.model is not None
        else list(MODELS)
    )

    paddings = (
        [args.padding]
        if args.padding is not None
        else PADDINGS
    )

    print("Dataset split:", args.split)
    print("Total videos:", len(samples))
    print("Sampled frames:", args.frames)

    total_start = time.perf_counter()

    for model_name in models:

        print("\nLoading model:", model_name)

        classifier = DeepfakeClassifier(
            MODELS[model_name]
        )

        for padding in paddings:

            evaluate_configuration(
                samples,
                classifier,
                model_name,
                padding,
                args.frames,
                args.split
            )

        del classifier

    total_time = (
        time.perf_counter() - total_start
    )

    print(
        f"\nTotal benchmark time: "
        f"{total_time:.2f}s"
    )


if __name__ == "__main__":
    main()
