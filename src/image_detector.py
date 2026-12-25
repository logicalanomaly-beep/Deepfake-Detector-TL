
import cv2
from src.face_detection import detect_faces
from src.image_processing import crop_image


def analyze_image(image, classifier):

    boxes = detect_faces(image)

    results = []

    for x, y, w, h in boxes:

        face = crop_image(image, x, y, w, h)

        if face.size == 0:
            continue

        prediction = classifier.predict(face)

        results.append({
            "box": [
                int(x),
                int(y),
                int(w),
                int(h)
            ],
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "real_score": prediction["real_score"],
            "fake_score": prediction["fake_score"]
        })

    return results
def annotate_predictions(image, results):

    annotated = image.copy()

    for i, result in enumerate(results):

        x, y, w, h = result["box"]

        label = result["label"]

        confidence = result["confidence"] * 100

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

        text = f"F{i + 1}: {label} {confidence:.1f}%"

        cv2.putText(
            annotated,
            text,
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return annotated