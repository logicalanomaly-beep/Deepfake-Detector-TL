
import cv2
import numpy as np
import streamlit as st
import json
import math
import time
import hashlib

from pathlib import Path
from threading import Lock
from tempfile import TemporaryDirectory
from matplotlib.figure import Figure

from src.deepfake_classifier import (
    DeepfakeClassifier,
    BASELINE_MODEL,
    ALTERNATIVE_MODEL
)

from src.image_detector import (
    analyze_image,
    annotate_predictions
)

from src.face_detection import detect_faces

from src.video_processing import get_video_info

from src.video_detector import analyze_video

from src.video_aggregation import (
    aggregate_video,
    AGGREGATION_METHODS
)


# ----------------------------------------
# Page configuration
# ----------------------------------------

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)


MODEL_IDS = {
    "Baseline": BASELINE_MODEL,
    "Alternative": ALTERNATIVE_MODEL
}

MAX_IMAGE_MB = 10
MAX_VIDEO_MB = 50
MAX_VIDEO_DURATION = 30


# ----------------------------------------
# Model caching
# ----------------------------------------

@st.cache_resource
def load_classifier(model_id):

    return DeepfakeClassifier(model_id)


@st.cache_resource
def get_analysis_lock():

    return Lock()


# ----------------------------------------
# Helper functions
# ----------------------------------------

def format_score(score):

    if score is None:
        return "N/A"

    return f"{score:.2%}"


def decode_image(data):

    array = np.frombuffer(
        data,
        dtype=np.uint8
    )

    if array.size == 0:
        return None

    return cv2.imdecode(
        array,
        cv2.IMREAD_COLOR
    )


def selected_models(choice):

    if choice == "Compare both models":
        return ["Baseline", "Alternative"]

    return [choice]


def create_signature(data, settings):

    file_hash = hashlib.sha256(
        data
    ).hexdigest()

    return (file_hash, *settings)


# ----------------------------------------
# Image analysis
# ----------------------------------------

def run_image_analysis(
    image,
    models,
    padding
):

    results = {}

    with get_analysis_lock():

        boxes = detect_faces(image)

        for model_name in models:

            classifier = load_classifier(
                MODEL_IDS[model_name]
            )

            predictions = analyze_image(
                image,
                classifier,
                padding=padding,
                boxes=boxes
            )

            results[model_name] = predictions

    return results


def display_image_results(
    image,
    predictions,
    model_name
):

    st.subheader(model_name)

    if not predictions:

        st.warning("No analyzable faces detected.")
        return

    annotated = annotate_predictions(
        image,
        predictions
    )

    st.image(
        annotated,
        channels="BGR",
        width="stretch"
    )

    st.metric(
        "Faces detected",
        len(predictions)
    )

    rows = []

    for i, prediction in enumerate(
        predictions,
        start=1
    ):

        rows.append({
            "Face": i,
            "Prediction": prediction["label"],
            "Fake score": format_score(
                prediction["fake_score"]
            ),
            "Real score": format_score(
                prediction["real_score"]
            )
        })

    st.table(rows)

    with st.expander(
        "Individual face analysis"
    ):

        for i, prediction in enumerate(
            predictions,
            start=1
        ):

            x, y, w, h = prediction.get(
                "crop_box",
                prediction["box"]
            )

            face = image[
                y:y+h,
                x:x+w
            ]

            st.markdown(
                f"**Face {i}: "
                f"{prediction['label']}**"
            )

            if face.size > 0:

                st.image(
                    face,
                    channels="BGR",
                    width=150
                )

            st.progress(
                float(prediction["real_score"]),
                text=(
                    "Real score: "
                    f"{prediction['real_score']:.2%}"
                )
            )

            st.progress(
                float(prediction["fake_score"]),
                text=(
                    "Fake score: "
                    f"{prediction['fake_score']:.2%}"
                )
            )

            st.divider()


# ----------------------------------------
# Video validation
# ----------------------------------------

def validate_video(path):

    info = get_video_info(path)

    duration = info["duration"]

    if (
        duration is None
        or not math.isfinite(duration)
        or duration <= 0
    ):

        raise ValueError(
            "Unable to determine video duration."
        )

    if duration > MAX_VIDEO_DURATION:

        raise ValueError(
            "Please upload a video of "
            "30 seconds or less."
        )

    width = info["width"]
    height = info["height"]

    if width <= 0 or height <= 0:

        raise ValueError(
            "Invalid video dimensions."
        )

    if width * height > 1920 * 1080:

        raise ValueError(
            "Please upload a video with "
            "1080p resolution or lower."
        )

    if not 0 < info["total_frames"] <= 1800:

        raise ValueError(
            "Unsupported video frame count."
        )

    return info


# ----------------------------------------
# Annotated video previews
# ----------------------------------------

def encode_preview(frame, predictions):

    annotated = annotate_predictions(
        frame,
        predictions
    )

    height, width = annotated.shape[:2]

    scale = min(
        1.0,
        640 / max(width, height)
    )

    if scale < 1.0:

        annotated = cv2.resize(
            annotated,
            (
                max(1, int(width * scale)),
                max(1, int(height * scale))
            )
        )

    success, buffer = cv2.imencode(
        ".jpg",
        annotated,
        [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    if success:
        return buffer.tobytes()

    return None


# ----------------------------------------
# Video analysis
# ----------------------------------------

def run_video_analysis(
    data,
    models,
    n_frames,
    padding
):

    results = {}

    with TemporaryDirectory() as directory:

        video_path = (
            Path(directory) / "upload.mp4"
        )

        video_path.write_bytes(data)

        validate_video(video_path)

        with get_analysis_lock():

            for model_name in models:

                classifier = load_classifier(
                    MODEL_IDS[model_name]
                )

                previews = {}

                def save_preview(
                    frame_index,
                    frame,
                    predictions
                ):

                    preview = encode_preview(
                        frame,
                        predictions
                    )

                    if preview is not None:

                        previews[
                            frame_index
                        ] = preview

                start_time = time.perf_counter()

                result = analyze_video(
                    video_path,
                    classifier,
                    n_frames=n_frames,
                    padding=padding,
                    preview_callback=save_preview
                )

                result["processing_time"] = (
                    time.perf_counter()
                    - start_time
                )

                results[model_name] = {
                    "result": result,
                    "previews": previews
                }

    return results


# ----------------------------------------
# Video score chart
# ----------------------------------------

def display_score_chart(result):

    frames = result["frame_results"]

    timestamps_available = all(
        frame["timestamp"] is not None
        for frame in frames
    )

    if timestamps_available:

        x_values = [
            frame["timestamp"]
            for frame in frames
        ]

        x_label = "Timestamp (seconds)"

    else:

        x_values = [
            frame["frame_index"]
            for frame in frames
        ]

        x_label = "Frame index"

    scores = [
        frame["max_fake_score"] * 100
        if frame["max_fake_score"] is not None
        else math.nan
        for frame in frames
    ]

    with get_analysis_lock():

        figure = Figure(
            figsize=(8, 4)
        )

        axis = figure.subplots()

        axis.plot(
            x_values,
            scores,
            marker="o",
            label="Frame fake score"
        )

        axis.axhline(
            y=50,
            linestyle="--",
            label="Frame voting threshold"
        )

        axis.set_xlabel(x_label)

        axis.set_ylabel(
            "Fake score (%)"
        )

        axis.set_ylim(0, 105)

        axis.set_title(
            "Frame-Level Deepfake Scores"
        )

        axis.legend()
        axis.grid(alpha=0.3)

        figure.tight_layout()

        st.pyplot(
            figure,
            clear_figure=True
        )


# ----------------------------------------
# Display video results
# ----------------------------------------

def display_video_results(
    analysis,
    model_name,
    aggregation,
    threshold,
    min_coverage
):

    result = analysis["result"]

    previews = analysis["previews"]

    summary = aggregate_video(
        result,
        method=aggregation,
        threshold=threshold,
        min_coverage=min_coverage
    )

    st.subheader(model_name)

    if summary["label"] == "Fake":

        st.error("Video prediction: Fake")

    elif summary["label"] == "Real":

        st.success("Video prediction: Real")

    else:

        st.warning(
            "Video prediction: Inconclusive"
        )

    if summary["reason"]:

        st.caption(summary["reason"])

    c1, c2 = st.columns(2)

    score_label = (
        "Fake-frame vote share"
        if aggregation == "vote"
        else "Video fake score"
    )

    c1.metric(
        score_label,
        format_score(
            summary["video_score"]
        )
    )

    c2.metric(
        "Face detection coverage",
        format_score(
            result["coverage"]
        )
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "Analyzed frames",
        (
            f"{result['frames_with_faces']}/"
            f"{result['sampled_frames']}"
        )
    )

    c4.metric(
        "Processing time",
        f"{result['processing_time']:.2f}s"
    )

    st.caption(
        f"Aggregation: {aggregation} | "
        f"Video threshold: {threshold:.0%}"
    )

    st.caption(
        f"Real frame votes: "
        f"{summary['real_frames']} | "
        f"Fake frame votes: "
        f"{summary['fake_frames']}"
    )

    st.subheader(
        "Aggregation comparison"
    )

    st.table([
        {
            "Method": method,
            "Score": format_score(score)
        }
        for method, score
        in summary["scores"].items()
    ])

    display_score_chart(result)

    # Frame-level prediction table

    rows = []

    for frame in result["frame_results"]:

        timestamp = frame["timestamp"]

        rows.append({
            "Frame": frame["frame_index"],
            "Time (s)": (
                round(timestamp, 2)
                if timestamp is not None
                else None
            ),
            "Faces": frame["face_count"],
            "Fake score": format_score(
                frame["max_fake_score"]
            )
        })

    st.subheader("Frame-level results")

    st.dataframe(
        rows,
        hide_index=True,
        width="stretch"
    )

    # Annotated frame viewer

    if previews:

        st.subheader(
            "Inspect sampled frames"
        )

        frame_lookup = {
            frame["frame_index"]: frame
            for frame in result["frame_results"]
        }

        def frame_label(index):

            frame = frame_lookup[index]

            timestamp = frame["timestamp"]

            if timestamp is None:
                return f"Frame {index}"

            return (
                f"Frame {index} — "
                f"{timestamp:.2f}s"
            )

        selected_frame = st.selectbox(
            "Select a sampled frame",
            options=sorted(previews.keys()),
            format_func=frame_label,
            key=f"preview_{model_name}"
        )

        st.image(
            previews[selected_frame],
            caption=frame_label(
                selected_frame
            ),
            width="stretch"
        )

        frame = frame_lookup[
            selected_frame
        ]

        for i, prediction in enumerate(
            frame["predictions"],
            start=1
        ):

            st.write(
                f"Face {i}: "
                f"{prediction['label']} | "
                f"Fake score: "
                f"{prediction['fake_score']:.2%}"
            )

    # JSON report

    report = {
        **result,
        "summary": summary
    }

    st.download_button(
        label="Download JSON report",
        data=json.dumps(
            report,
            indent=4
        ),
        file_name=(
            f"{model_name.lower()}_"
            "video_analysis.json"
        ),
        mime="application/json",
        key=f"download_{model_name}"
    )


# ----------------------------------------
# Main application
# ----------------------------------------

def main():

    st.title("Deepfake Detector")

    st.caption(
        "AI-powered Image & Video Analyzer"
    )

    st.sidebar.header(
        "Detection Settings"
    )

    mode = st.sidebar.radio(
        "Analysis type",
        ["Image", "Video"]
    )

    model_choice = st.sidebar.selectbox(
        "Select detection model",
        [
            "Baseline",
            "Alternative",
            "Compare both models"
        ]
    )

    padding_percent = st.sidebar.slider(
        "Face crop padding (%)",
        min_value=0,
        max_value=40,
        value=0,
        step=5
    )

    padding = padding_percent / 100

    models = selected_models(
        model_choice
    )

    # Video-specific settings

    if mode == "Video":

        n_frames = st.sidebar.slider(
            "Number of sampled frames",
            min_value=1,
            max_value=30,
            value=10
        )

        aggregation = st.sidebar.selectbox(
            "Aggregation method",
            AGGREGATION_METHODS
        )

        threshold = st.sidebar.slider(
            "Video decision threshold (%)",
            min_value=0,
            max_value=100,
            value=50
        ) / 100

        min_coverage = st.sidebar.slider(
            "Minimum face coverage (%)",
            min_value=0,
            max_value=100,
            value=50
        ) / 100

    else:

        n_frames = None

    st.sidebar.caption(
        "Model performance depends on "
        "input quality and preprocessing."
    )

    # File upload

    if mode == "Image":

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            key="image_upload"
        )

        max_size = MAX_IMAGE_MB

    else:

        uploaded_file = st.file_uploader(
            "Upload a short MP4 video",
            type=["mp4"],
            key="video_upload"
        )

        max_size = MAX_VIDEO_MB

        st.caption(
            "Maximum duration: 30 seconds. "
            "Maximum resolution: 1080p."
        )

    if uploaded_file is None:

        st.session_state.pop(
            "analysis",
            None
        )

        st.info(
            f"Upload an {mode.lower()} "
            "to begin analysis."
            if mode == "Image"
            else "Upload a video to begin analysis."
        )

        return

    if uploaded_file.size > (
        max_size * 1024 * 1024
    ):

        st.session_state.pop(
            "analysis",
            None
        )

        st.error(
            f"Maximum file size is "
            f"{max_size} MB."
        )

        return

    data = uploaded_file.getvalue()

    # Identify the current inference settings

    signature = create_signature(
        data,
        (
            mode,
            model_choice,
            padding_percent,
            n_frames
        )
    )

    stored = st.session_state.get(
        "analysis"
    )

    if (
        stored is not None
        and stored["signature"] != signature
    ):

        st.session_state.pop(
            "analysis",
            None
        )

    # Original media preview

    if mode == "Image":

        image = decode_image(data)

        if image is None:

            st.error("Invalid image file.")
            return

        st.image(
            image,
            caption="Original image",
            channels="BGR",
            width="stretch"
        )

    else:

        st.video(data)

    # Run inference only when requested

    if st.button(
        f"Analyze {mode}",
        type="primary"
    ):

        st.session_state.pop(
            "analysis",
            None
        )

        try:

            with st.spinner(
                "Analyzing media..."
            ):

                if mode == "Image":

                    results = run_image_analysis(
                        image,
                        models,
                        padding
                    )

                else:

                    results = run_video_analysis(
                        data,
                        models,
                        n_frames,
                        padding
                    )

                st.session_state["analysis"] = {
                    "signature": signature,
                    "results": results
                }

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )

    # Display saved results

    stored = st.session_state.get(
        "analysis"
    )

    if stored is not None:

        results = stored["results"]

        st.divider()

        st.header("Analysis Results")

        if len(models) == 2:

            columns = st.columns(2)

        else:

            columns = [st.container()]

        for column, model_name in zip(
            columns,
            models
        ):

            with column:

                if mode == "Image":

                    display_image_results(
                        image,
                        results[model_name],
                        model_name
                    )

                else:

                    display_video_results(
                        results[model_name],
                        model_name,
                        aggregation,
                        threshold,
                        min_coverage
                    )

        if mode == "Video":

            st.info(
                "Aggregation and threshold settings "
                "can be changed without repeating "
                "video inference."
            )

    else:

        st.caption(
            "Click Analyze to generate predictions."
        )


# ----------------------------------------
# Start application
# ----------------------------------------

main()


# ----------------------------------------
# Footer
# ----------------------------------------

st.divider()

st.markdown(
    "#### Model Performance & Limitations"
)

st.caption(
    "The baseline and alternative classifiers "
    "have different strengths and limitations. "
    "Preliminary experiments have revealed "
    "false positives on genuine media and "
    "false negatives on manipulated media."
)

st.caption(
    "Video analysis uses independent sampled "
    "frames rather than explicit temporal "
    "deepfake modelling."
)

st.warning(
    "Model scores are not calibrated probabilities "
    "or definitive evidence of media authenticity."
)

st.caption(
    "Deepfake Detection Project | "
    "Image & Video Analyzer"
)
