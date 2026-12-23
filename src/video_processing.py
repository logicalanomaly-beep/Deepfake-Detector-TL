import cv2
import numpy as np


def get_video_info(path):

    cap = cv2.VideoCapture(str(path))

    try:

        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        duration = total_frames / fps if fps > 0 else None

        return {
            "fps": fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration": duration
        }
    finally:
        cap.release()
def sample_frames(path, n_frames=10):

    if n_frames <= 0:
        raise ValueError("Number of frames must be positive")

    cap = cv2.VideoCapture(str(path))

    try:

        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {path}")

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise ValueError("Video frame count is unavailable")

        n_frames = min(n_frames, total_frames)

        if n_frames == 1:
            indices = {total_frames // 2}
        else:
            indices = set(
                np.linspace(
                    0,
                    total_frames - 1,
                    n_frames,
                    dtype=int
                )
            )

        sampled_frames = []
        frame_index = 0

        while len(sampled_frames) < n_frames:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_index in indices:

                sampled_frames.append(
                    (frame_index, frame)
                )

            frame_index += 1

        if not sampled_frames:
            raise ValueError("No frames could be extracted")

        return sampled_frames

    finally:
        cap.release()
