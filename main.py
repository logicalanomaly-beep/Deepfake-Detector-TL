import cv2
import argparse

from pathlib import Path

from src.image_processing import (
    load_image,
    resize_image
)

from src.face_detection import (
    detect_faces,
    extract_faces,
    draw_bounding_boxes
)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "image_path",
        nargs="?",
        default="samples/photo.jpg"
    )
    args = parser.parse_args()

    image = load_image(args.image_path)

    print("Original shape:", image.shape)

    boxes = detect_faces(image)

    print("Faces detected:", len(boxes))

    if len(boxes) == 0:
        print("No faces detected")
        return

    faces = extract_faces(image, boxes)

    output_dir = Path("outputs") / Path(args.image_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    result = draw_bounding_boxes(image, boxes)

    cv2.imwrite(
        str(output_dir / "detected_faces.jpg"),
        result
    )

    for i, face in enumerate(faces):

        path = output_dir / f"face_{i+1}.jpg"

        cv2.imwrite(str(path), face)

        resized = resize_image(face, 224, 224)

        print(f"Face {i+1} saved:", path)
        print("Original face shape:", face.shape)
        print("Resized face shape:", resized.shape)

    print("Face detection completed")


if __name__ == "__main__":
    main()