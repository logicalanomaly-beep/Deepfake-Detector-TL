
import csv

from pathlib import Path

from src.image_processing import load_image
from src.face_detection import detect_faces
from src.image_detector import analyze_image

from src.deepfake_classifier import (
    DeepfakeClassifier,
    BASELINE_MODEL,
    ALTERNATIVE_MODEL
)


DATASET = Path("datasets/day7")

PADDINGS = [0.0, 0.1, 0.2, 0.3]

MODELS = {
    "Baseline": BASELINE_MODEL,
    "Alternative": ALTERNATIVE_MODEL
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main():

    samples = []
    rows = []

    # Load labelled images and detect faces once.

    for ground_truth in ["real", "fake"]:

        folder = DATASET / ground_truth

        for path in sorted(folder.iterdir()):

            if path.suffix.lower() not in EXTENSIONS:
                continue

            image = load_image(path)

            boxes = detect_faces(image)

            samples.append({
                "path": path,
                "image": image,
                "boxes": boxes,
                "actual": ground_truth
            })

    if not samples:
        raise ValueError("No evaluation images found")

    if {s["actual"] for s in samples} != {"real", "fake"}:
        raise ValueError("Both real and fake samples are required")

    print("Total samples:", len(samples))

    # Compare both models.

    for model_name, model_id in MODELS.items():

        print(f"\nLoading {model_name} model")

        classifier = DeepfakeClassifier(model_id)

        for padding in PADDINGS:

            correct = 0
            classified = 0

            for sample in samples:

                image = sample["image"]
                boxes = sample["boxes"]
                actual = sample["actual"]

                # This experiment expects one face per image.

                if len(boxes) != 1:

                    prediction = "Unclassified"
                    fake_score = ""
                    status = "Expected exactly one face"

                else:

                    results = analyze_image(
                        image,
                        classifier,
                        padding=padding,
                        boxes=boxes
                    )

                    if not results:

                        prediction = "Unclassified"
                        fake_score = ""
                        status = "Empty crop"

                    else:

                        prediction = results[0]["label"].lower()

                        fake_score = results[0]["fake_score"]

                        classified += 1

                        if prediction == actual:
                            correct += 1

                        status = "Classified"

                rows.append({
                    "image": str(
                        sample["path"].relative_to(DATASET)
                    ),
                    "actual": actual,
                    "prediction": prediction,
                    "model": model_name,
                    "padding": padding,
                    "fake_score": fake_score,
                    "status": status
                })

            coverage = classified / len(samples)

            print(f"\nModel: {model_name}")
            print(f"Padding: {padding:.0%}")
            print(f"Classified: {classified}/{len(samples)}")
            print(f"Correct: {correct}/{len(samples)}")
            print(f"Coverage: {coverage:.2%}")

            if classified > 0:

                accuracy = correct / classified

                print(
                    f"Accuracy on classified samples: "
                    f"{accuracy:.2%}"
                )

            else:
                print("Accuracy: N/A")

            print(
                f"Overall success rate: "
                f"{correct / len(samples):.2%}"
            )

        del classifier

    output = Path("outputs/padding_results.csv")
    output.parent.mkdir(exist_ok=True)

    with open(output, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "actual",
                "prediction",
                "model",
                "padding",
                "fake_score",
                "status"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
