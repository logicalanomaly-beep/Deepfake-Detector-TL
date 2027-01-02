# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```



### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video
## Implementation — Gauri Tripathi

### Project Objective

To develop an end-to-end deepfake detection application that analyses facial regions in images and short videos using pre-trained deep learning models and provides Real/Fake predictions with associated confidence scores.

### Proposed Methodology

#### 1. Image and Video Preprocessing

- Load and process images using OpenCV and NumPy.
- Extract representative frames from uploaded videos.
- Perform image resizing, colour conversion and normalization according to model requirements.

#### 2. Face Detection and Extraction

- Detect facial regions using MediaPipe or MTCNN.
- Crop detected faces and prepare them for classification.
- Handle images and video frames where no faces are detected.

#### 3. Deepfake Classification

- Explore open-source pre-trained deepfake classification models available on Hugging Face.
- Use PyTorch for model inference.
- Generate Real/Fake predictions and associated classification scores for detected faces.

#### 4. Video Analysis

- Sample frames from uploaded videos.
- Perform face detection and classification on sampled frames.
- Aggregate frame-level scores to generate an overall video-level assessment.

#### 5. Model Evaluation

- Evaluate the detector using a labelled subset of a publicly available deepfake dataset.
- Calculate accuracy, precision, recall and F1-score.
- Generate a confusion matrix and analyse incorrect predictions.

#### 6. Model Comparison and Fine-Tuning

- Compare two suitable pre-trained deepfake detection models on the same evaluation samples.
- Explore fine-tuning a selected model, subject to dataset availability, computational resources and project time constraints.
- Compare performance before and after fine-tuning, if completed.

#### 7. Web Application and Deployment

- Develop an interactive Streamlit application supporting image and video uploads.
- Display classification results, confidence scores and video analysis summaries.
- Deploy the application using Streamlit Community Cloud or Hugging Face Spaces.

### Proposed Technology Stack

- Python
- NumPy
- OpenCV
- MediaPipe / MTCNN
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Matplotlib
- Streamlit
- Git and GitHub

### Expected Deliverables

- Image-based deepfake detection pipeline
- Video-based deepfake detection pipeline
- Model evaluation and performance comparison
- Interactive deployed web application
- Project documentation
- Two-minute demonstration video

### Limitations

 Performance may vary depending on image quality, face visibility, compression and manipulation techniques.

### Current Status

- [x] Python and NumPy fundamentals
- [x] Machine learning and PyTorch fundamentals
- [x] Image preprocessing and face extraction
- [x] Pre-trained model integration
- [x] Image detection pipeline
- [x] Video detection pipeline
- [x] Model evaluation and comparison
- [ ] Optional fine-tuning
- [ ] Web application and deployment
- [ ] Final documentation and demonstration
## Running the Application

Install the required dependencies:

pip install -r requirements.txt

Run the Streamlit application:

python -m streamlit run app.py

The application currently supports:

- Image uploads
- Automatic face detection and extraction
- Real/Fake classification scores
- Individual face analysis
- Comparison of two pretrained detection models

Video classification and benchmark evaluation
are under development.
## Face Detection and Preprocessing

The application uses YuNet, a lightweight neural
network-based face detector, through OpenCV.

Detected facial regions are extracted and passed
to pretrained deepfake classification models.

The application supports configurable face crop
padding to investigate the effect of surrounding
facial context on classification performance.

## Model Evaluation

Two pretrained classifiers are supported:

- dima806/deepfake_vs_real_image_detection
- prithivMLmods/Deep-Fake-Detector-v2-Model

Preliminary experiments compare both classifiers
under identical face detection and preprocessing
conditions.

Formal benchmark evaluation is used to assess
classification performance and limitations.

Model confidence scores should not be interpreted
as definitive evidence of media authenticity.
## Face Crop Padding Experiment

A preliminary experiment was conducted to investigate the effect of facial context on pretrained deepfake classification models.

The experiment compared padding values of 0%, 10%, 20%, and 30% while maintaining the same face detection pipeline.

### Preliminary Findings

- The baseline model achieved an overall success rate of 40% without padding and 70% with 20% padding.
- The alternative model achieved its highest observed success rate of 60% without padding.
- Increasing facial context did not consistently improve both models.
- Different pre-trained classifiers may benefit from different preprocessing strategies.

These results were obtained on a small development dataset and should not be interpreted as general benchmark accuracy. Further evaluation on independent labelled samples is required.

## Video Deepfake Detection

The video detection pipeline extends the existing image classifier to short videos.

The implementation uses the following steps:

1. Read video metadata using OpenCV.
2. Uniformly sample a configurable number of frames.
3. Detect faces in each sampled frame using YuNet.
4. Extract facial regions with configurable crop padding.
5. Classify detected faces using pretrained deepfake detection models.
6. Record individual face predictions, frame-level scores and approximate timestamps.
7. Calculate face detection coverage and save structured results in JSON format.

### Running Video Detection

```bash
python video_predict.py samples/video.mp4 --model baseline --frames 10 --padding 20
```

Supported classifiers include the baseline dima806 model and the alternative prithivMLmods model.

### Current Limitations

The video pipeline performs independent image-based classification on sampled frames rather than explicit temporal deepfake analysis. Sampling may miss short manipulated segments, and incorrect face detections or classification predictions may affect results.

Frames without detected faces are reported as unclassified rather than assigned a Real or Fake score.


The video detection pipeline supports four aggregation methods:

Mean fake score

Median fake score

Maximum fake score

Majority voting

The application provides a configurable video-level decision threshold and minimum face detection coverage requirement.

Frames without detected faces are excluded from score aggregation. Videos with insufficient analyzable facial information receive an Inconclusive result.

Frame-level predictions are saved in JSON format, allowing aggregation experiments to be performed without repeating model inference
##Running Video Detection:
python video_predict.py samples/video.mp4 --model baseline --frames 10 --padding 20 --aggregation mean --threshold 50
##Visualizing Predictions:
python visualize_video.py outputs/result.json
The visualization displays frame-level fake scores across the video timeline.
##Limitations:

Video-level aggregation may reduce the impact of isolated incorrect frame predictions but cannot reliably correct systematic model errors.

The current implementation performs frame-based classification rather than explicit temporal modelling. Model scores are not calibrated probabilities or definitive evidence of media authenticity.

Formal benchmark evaluation is required to determine the most suitable model, preprocessing configuration, aggregation method and decision threshold.

## Streamlit Image & Video Analyzer

The project provides a unified Streamlit interface for image-based and frame-based video deepfake detection.

### Features

- Image and short MP4 video uploads.
- Automatic face detection using YuNet.
- Configurable face crop padding.
- Two pretrained deepfake classifiers.
- Side-by-side model comparison.
- Configurable video frame sampling.
- Mean, median, maximum and voting aggregation.
- Adjustable video-level decision thresholds.
- Inconclusive results when facial information is insufficient.
- Annotated face bounding boxes and sampled frame previews.
- Frame-level fake score visualization.
- Downloadable JSON video analysis reports.

### Running the Application

```bash
python -m streamlit run app.py
```

### Supported Inputs

Images: JPG, JPEG and PNG, up to 10 MB.

Videos: MP4, up to 50 MB and 30 seconds, with a maximum pixel count equivalent to 1080p.

### Implementation Details

Pretrained classifiers are cached to avoid repeated model initialization. Analysis results are retained using Streamlit Session State.

Changing video aggregation methods, decision thresholds or minimum coverage requirements does not require additional neural network inference.

Uploaded videos are processed using temporary files, which are removed after analysis.

### Limitations

The detector performs frame-based video analysis rather than explicit temporal modelling. Preliminary experiments demonstrate both false positives and false negatives.

Model scores are not calibrated probabilities and should not be treated as definitive evidence of authenticity. Formal benchmark evaluation is required to establish classification reliability.
### Preliminary Development Benchmark Results

The evaluation was conducted on 20 videos from FaceForensics++, comprising 10 genuine and 10 manipulated videos.

A total of 48 combinations of classifiers, crop padding, aggregation methods and decision thresholds were evaluated.

| Metric | Best observed result |
| Development accuracy | 75.00% |
| Precision | 85.71% |
| Recall | 60.00% |
| F1-score | 70.59% |
| Classification coverage | 100.00% |

The best observed configuration used the alternative pretrained classifier with 20% face crop padding, median aggregation, ten sampled frames and a 70% decision threshold.
The results demonstrate the importance of preprocessing and score aggregation in deepfake detection. However, these settings were selected using the development dataset, and their performance must be verified on the separate held-out test subset.
### Development Threshold Optimization Results

A grid search evaluated 336 combinations of pretrained classifiers, crop padding, aggregation methods and decision thresholds using 20 development videos.

The selected provisional configuration was:

- Classifier: `prithivMLmods/Deep-Fake-Detector-v2-Model`
- Face crop padding: 0%
- Sampled frames: 10
- Aggregation: Median
- Decision threshold: 40%
- Minimum face detection coverage: 50%

| Metric | Development result |
|---|---:|
| Accuracy | 75.00% |
| Precision | 77.78% |
| Recall | 70.00% |
| F1-score | 73.68% |
| Specificity | 80.00% |
| ROC-AUC | 0.730 |
| Classification coverage | 100.00% |

The configuration achieved seven true positives, eight true negatives, two false positives and three false negatives.

The alternative classifier achieved consistently higher development ROC-AUC values than the baseline across the tested aggregation methods and padding configurations. The highest observed ROC-AUC was 0.750, achieved using the alternative classifier with 20% padding and median aggregation.

The selected configuration maintained the previous maximum development accuracy of 75% while improving deepfake recall from 60% to 70%.

These findings remain preliminary because the development dataset contains only five related source-pair groups. Final configuration selection and independent held-out evaluation are required before reporting validated test performance.
## Final Model Selection and Evaluation Results

Three pretrained deepfake classifiers were compared using a locally downloaded FaceForensics++ subset containing 20 genuine and 20 manipulated videos at c23 compression quality.

A source-group-aware split was used to construct balanced development and held-out test subsets, each containing 20 videos.

A grid search evaluated 504 combinations of classifiers, face crop padding, aggregation methods and decision thresholds on the development subset.

### Selected Configuration

| Parameter | Value |
|---|---|
| Model | `hamzenium/ViT-Deepfake-Classifier` |
| Architecture | Vision Transformer |
| Face crop padding | 0% |
| Sampled frames | 10 |
| Aggregation method | Mean |
| Decision threshold | 50% |
| Minimum face detection coverage | 50% |

The selected configuration was frozen before held-out evaluation.

### Final Performance

| Metric | Development | Held-out Test |
|---|---:|---:|
| Accuracy | 100.00% | 85.00% |
| Precision | 100.00% | 88.89% |
| Recall | 100.00% | 80.00% |
| F1-score | 100.00% | 84.21% |
| Specificity | 100.00% | 90.00% |
| ROC-AUC | 1.000 | 0.960 |
| Classification coverage | 100.00% | 100.00% |

The final configuration correctly classified 17 of 20 held-out videos, producing eight true positives, nine true negatives, one false positive and two false negatives.

Average held-out video processing time was approximately 2.53 seconds on the local CPU-based environment, excluding model initialization.

### Findings and Limitations

The specialized facial forgery classifier substantially outperformed the original classifiers on the development subset.

The final held-out evaluation demonstrated strong score discrimination, with a ROC-AUC of 0.960 and an accuracy of 85%.

No neural network weights were modified during this project. Improvements were obtained through pretrained model selection, preprocessing experiments, score aggregation and threshold optimization.

The evaluation is limited to a small FaceForensics++ subset containing a restricted number of source groups, one manipulation category and one compression setting. Possible overlap with the pretrained models' original training data cannot be ruled out.

The results should not be interpreted as universal deepfake detection accuracy. Model outputs are not calibrated probabilities or definitive evidence of media authenticity.