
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
