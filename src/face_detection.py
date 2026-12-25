
import cv2
import math

from functools import lru_cache
from huggingface_hub import hf_hub_download

from src.image_processing import crop_image


@lru_cache(maxsize=1)
def load_face_detector():

    model_path = hf_hub_download(
        repo_id="opencv/opencv_zoo",
        filename="models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )

    detector = cv2.FaceDetectorYN.create(
        model_path,
        "",
        (320, 320),
        0.8,
        0.3,
        5000
    )

    return detector


def detect_faces(image):

    if image is None or image.size == 0:
        raise ValueError("Invalid image")

    detector = load_face_detector()

    height, width = image.shape[:2]

    scale = min(1.0, 960 / max(width, height))

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    detector.setInputSize(
        (new_width, new_height)
    )

    _, detections = detector.detect(resized)

    boxes = []

    if detections is None:
        return boxes

    scale_x = new_width / width
    scale_y = new_height / height

    for detection in detections:

        x, y, w, h = detection[:4]

        x1 = max(0, math.floor(x / scale_x))
        y1 = max(0, math.floor(y / scale_y))

        x2 = min(width, math.ceil((x + w) / scale_x))
        y2 = min(height, math.ceil((y + h) / scale_y))

        if x2 > x1 and y2 > y1:

            boxes.append(
                (x1, y1, x2 - x1, y2 - y1)
            )

    return boxes


def extract_faces(image, boxes):

    cropped_faces = []

    for x, y, w, h in boxes:

        face = crop_image(image, x, y, w, h)

        if face.size > 0:
            cropped_faces.append(face)

    return cropped_faces


def draw_bounding_boxes(image, boxes):

    result = image.copy()

    for x, y, w, h in boxes:

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return result
