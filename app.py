
import cv2
import numpy as np
import streamlit as st
from src.face_detection import detect_faces
from threading import Lock

from src.deepfake_classifier import (
    DeepfakeClassifier,
    BASELINE_MODEL,
    ALTERNATIVE_MODEL
)

from src.image_detector import (
    analyze_image,
    annotate_predictions
)


# -----------------------------------
# Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)


# -----------------------------------
# Model caching
# -----------------------------------

@st.cache_resource
def load_classifier(model_id):

    return DeepfakeClassifier(model_id)


@st.cache_resource
def get_analysis_lock():

    return Lock()


# -----------------------------------
# Image decoding
# -----------------------------------

def decode_image(uploaded_file):

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    if file_bytes.size == 0:
        return None

    return cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )


# -----------------------------------
# Display prediction results
# -----------------------------------

def display_results(image, results):

    if not results:

        st.warning(
            "No face detected. "
            "Unable to classify this image."
        )

        return

    annotated = annotate_predictions(
        image,
        results
    )

    st.image(
        annotated,
        channels="BGR",
        caption="Detected faces",
        width="stretch"
    )

    st.metric(
        "Faces analyzed",
        len(results)
    )

    rows = []

    for i, result in enumerate(results):

        rows.append({
            "Face": i + 1,
            "Prediction": result["label"],
            "Confidence": f"{result['confidence']:.2%}",
            "Real score": f"{result['real_score']:.2%}",
            "Fake score": f"{result['fake_score']:.2%}"
        })

    st.table(rows)

    st.subheader("Individual face analysis")

    for i, result in enumerate(results):

        st.markdown(f"#### Face {i + 1}")

        x, y, w, h = result["crop_box"]

        face = image[y:y+h, x:x+w]

        left, right = st.columns([1, 3])

        with left:

            st.image(
                face,
                channels="BGR",
                width="stretch"
            )

        with right:

            st.write(
                "Predicted class:",
                result["label"]
            )

            st.progress(
                float(result["real_score"]),
                text=f"Real score: {result['real_score']:.2%}"
            )

            st.progress(
                float(result["fake_score"]),
                text=f"Fake score: {result['fake_score']:.2%}"
            )

        st.divider()


# -----------------------------------
# Main interface
# -----------------------------------

st.title("Deepfake Detector")

st.subheader("Image and Video Analyzer")

st.write(
    "Analyze facial regions using "
    "pretrained deep learning models."
)

st.caption(
    "Educational computer vision project "
    "using OpenCV, PyTorch and Hugging Face."
)


# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.header("Detection Settings")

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
    step=5,
    help="Include additional context around detected faces."
)

padding = padding_percent / 100

st.sidebar.caption(
    "Experimental preprocessing setting. "
    "Higher padding does not necessarily improve accuracy."
)
st.sidebar.markdown("---")

st.sidebar.subheader("Supported models")

st.sidebar.write("Baseline: dima806 ViT")

st.sidebar.write("Alternative: prithivMLmods")

st.sidebar.info(
    "Different models may produce "
    "different predictions."
)


# -----------------------------------
# File upload
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload an image for analysis",
    type=["jpg", "jpeg", "png"]
)

st.warning(
    "Predictions are model estimates, "
    "not definitive proof of authenticity."
)

if uploaded_file is not None:

    if uploaded_file.size > 10 * 1024 * 1024:

        st.error("Please upload an image under 10 MB.")
        st.stop()

    try:

        image = decode_image(uploaded_file)

    except cv2.error:

        st.error("The uploaded image could not be decoded.")
        st.stop()

    if image is None:

        st.error("Unable to decode the uploaded image.")
        st.stop()

    st.subheader("Original image")

    st.image(
        image,
        channels="BGR",
        width="stretch"
    )

    st.caption(
        f"Image dimensions: "
        f"{image.shape[1]} x {image.shape[0]}"
    )

    if st.button(
        "Analyze Image",
        type="primary"
    ):

        try:

            if model_choice == "Compare both models":

                with st.spinner("Analyzing with both models..."):

                    baseline = load_classifier(
                        BASELINE_MODEL
                    )

                    alternative = load_classifier(
                        ALTERNATIVE_MODEL
                    )

                    with get_analysis_lock():
                        boxes = detect_faces(image)
                        baseline_results = analyze_image(
                            image, baseline,padding=padding,boxes=boxes
                        )

                        alternative_results = analyze_image(
                            image, alternative,padding=padding,boxes=boxes
                        )

                st.subheader("Model Comparison")

                left, right = st.columns(2)

                with left:

                    st.markdown("### Baseline Model")

                    display_results(
                        image,
                        baseline_results
                    )

                with right:

                    st.markdown("### Alternative Model")

                    display_results(
                        image,
                        alternative_results
                    )

            else:

                model_id = (
                    BASELINE_MODEL
                    if model_choice == "Baseline"
                    else ALTERNATIVE_MODEL
                )

                with st.spinner("Analyzing image..."):

                    classifier = load_classifier(
                        model_id
                    )

                    with get_analysis_lock():

                        results = analyze_image(
                            image,
                            classifier,
                            padding=padding
                        )

                st.subheader("Detection Results")

                display_results(
                    image,
                    results
                )

        except Exception as error:

            st.error("Image analysis failed.")

            st.code(str(error))

else:

    st.info("Upload an image to get started.")


st.divider()

st.markdown("#### Model Performance & Limitations")

st.caption(
    "The baseline model (dima806) was trained on an "
    "older dataset and may struggle to generalize "
    "to certain images."
)

st.caption(
    
    
    "On Day 7 the baseline model was used along with padding and showed much better accuracy and results."
    "However, both models can produce incorrect predictions."
)

st.caption(
    "Formal benchmark evaluation is required to establish "
    "the comparative accuracy of both models."
)

st.caption(
    "Deepfake Detection Project | Image Classification MVP"
)
