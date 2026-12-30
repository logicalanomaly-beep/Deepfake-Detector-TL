
import math

from src.video_processing import (
    get_video_info,
    sample_frames
)

from src.image_detector import analyze_image


def analyze_video(
    path,
    classifier,
    n_frames=10,
    padding=0.0,
    preview_callback=None
):

    if not 1 <= n_frames <= 30:
        raise ValueError(
            "Number of sampled frames must be between 1 and 30"
        )

    if not 0 <= padding <= 1:
        raise ValueError(
            "Padding must be between 0 and 1"
        )

    info = get_video_info(path)

    frames = sample_frames(
        path,
        n_frames
    )

    fps = info["fps"]

    frame_results = []

    total_faces = 0

    frames_with_faces = 0

    for frame_index, frame in frames:

        predictions = analyze_image(
            frame,
            classifier,
            padding=padding
        )
        if preview_callback is not None:
            preview_callback(
            int(frame_index),
        frame,
        predictions
    )

        face_count = len(predictions)

        total_faces += face_count

        if fps > 0 and math.isfinite(fps):

            timestamp = frame_index / fps

        else:

            timestamp = None

        if face_count > 0:

            frames_with_faces += 1

            fake_scores = [
                result["fake_score"]
                for result in predictions
            ]

            max_fake_score = max(fake_scores)

            mean_fake_score = (
                sum(fake_scores) / len(fake_scores)
            )

        else:

            max_fake_score = None

            mean_fake_score = None

        frame_results.append({
            "frame_index": int(frame_index),
            "timestamp": timestamp,
            "face_count": face_count,
            "max_fake_score": max_fake_score,
            "mean_fake_score": mean_fake_score,
            "predictions": predictions
        })

    sampled_count = len(frames)

    coverage = (
        frames_with_faces / sampled_count
        if sampled_count > 0
        else 0.0
    )

    return {
        "model_id": classifier.model_id,
        "padding": padding,
        "video_info": info,
        "requested_frames": n_frames,
        "sampled_frames": sampled_count,
        "frames_with_faces": frames_with_faces,
        "total_faces": total_faces,
        "coverage": coverage,
        "frame_results": frame_results
    }
