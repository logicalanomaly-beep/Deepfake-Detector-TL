
import argparse
import cv2

from pathlib import Path

from src.image_processing import load_image

from src.deepfake_classifier import (
    DeepfakeClassifier,
    BASELINE_MODEL,
    ALTERNATIVE_MODEL
)

from src.image_detector import analyze_image


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image_path",
        nargs="?",
        default="samples/Friends.jpg"
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "alternative"],
        default="baseline"
    )

    args = parser.parse_args()

    image = load_image(args.image_path)

    print("Loading deepfake classifier...")

    model_id = (
        BASELINE_MODEL
        if args.model == "baseline"
        else ALTERNATIVE_MODEL
    )

    classifier = DeepfakeClassifier(model_id)

    print("Using model:", model_id)

    results = analyze_image(
        image,
        classifier
    )

    if not results:

        print("No face detected. Unable to classify.")

        return

    annotated = image.copy()

    for i, result in enumerate(results):

        x, y, w, h = result["box"]

        label = result["label"]

        confidence = result["confidence"] * 100

        print(f"\n--- Face {i + 1} ---")

        print("Prediction:", label)

        print(f"Confidence: {confidence:.2f}%")

        print(
            f"Real score: "
            f"{result['real_score'] * 100:.2f}%"
        )

        print(
            f"Fake score: "
            f"{result['fake_score'] * 100:.2f}%"
        )

        if label.lower() == "fake":
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        text = f"{label}: {confidence:.1f}%"

        cv2.putText(
            annotated,
            text,
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    output_dir = Path("outputs")

    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir
        / f"{Path(args.image_path).stem}_{args.model}_prediction.jpg"
    )

    if not cv2.imwrite(str(output_path), annotated):
        raise OSError("Could not save prediction image")

    print("\nPrediction saved:", output_path)


if __name__ == "__main__":
    main()
