import cv2
import argparse

from pathlib import Path

from src.video_processing import (
    get_video_info,
    sample_frames
)

from src.face_detection import (
    detect_faces,
    extract_faces,
    draw_bounding_boxes
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "video_path",
        nargs="?",
        default="samples/video.mp4"
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=10
    )

    args = parser.parse_args()

    info = get_video_info(args.video_path)

    print("Video information:", info)

    frames = sample_frames(
        args.video_path,
        args.frames
    )

    print("Sampled frames:", len(frames))

    output_dir = (
        Path("outputs")
        / Path(args.video_path).stem
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    frames_dir = output_dir / "frames"
    faces_dir = output_dir / "faces"

    frames_dir.mkdir(exist_ok=True)
    faces_dir.mkdir(exist_ok=True)

    total_faces = 0
    frames_with_faces = 0

    for frame_index, frame in frames:

        boxes = detect_faces(frame)

        faces = extract_faces(frame, boxes)

        if len(faces) > 0:
            frames_with_faces += 1

        total_faces += len(faces)

        annotated_frame = draw_bounding_boxes(
            frame,
            boxes
        )

        cv2.imwrite(
            str(frames_dir / f"frame_{frame_index}.jpg"),
            annotated_frame
        )

        for i, face in enumerate(faces):

            filename = f"frame_{frame_index}_face_{i+1}.jpg"

            cv2.imwrite(
                str(faces_dir / filename),
                face
            )

        print(
            f"Frame {frame_index}: "
            f"{len(faces)} face(s)"
        )

    print("\n--- Video Processing Summary ---")

    print("Frames sampled:", len(frames))
    print("Frames with faces:", frames_with_faces)
    print("Total faces extracted:", total_faces)

    coverage = (
        frames_with_faces / len(frames)
    ) * 100

    print(f"Face detection coverage: {coverage:.2f}%")

    print("Results saved in:", output_dir)


if __name__ == "__main__":
    main()