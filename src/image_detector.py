
import cv2
from src.face_detection import detect_faces
from src.image_processing import crop_image, expand_box


def analyze_image(image, classifier, padding=0.0, boxes=None):

    if boxes is None:
        boxes = detect_faces(image)

    results = []

    for x, y, w, h in boxes:

        x, y, w, h = map(int, (x, y, w, h))

        crop_box = expand_box(
            image,
            x, y, w, h,
            padding
        )

        face = crop_image(image, *crop_box)

        if face.size == 0:
            continue

        prediction = classifier.predict(face)

        results.append({
            "box": [x, y, w, h],
            "crop_box": list(crop_box),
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