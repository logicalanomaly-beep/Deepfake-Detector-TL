
import torch

from PIL import Image

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

from src.image_processing import to_rgb


BASELINE_MODEL = "dima806/deepfake_vs_real_image_detection"

ALTERNATIVE_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"

MODEL_ID = BASELINE_MODEL


class DeepfakeClassifier:

    def __init__(self, model_id=MODEL_ID):

        self.model_id = model_id

        self.device = torch.device("cpu")

        self.processor = AutoImageProcessor.from_pretrained(
            model_id,
            use_fast=False
        )

        self.model = AutoModelForImageClassification.from_pretrained(
            model_id,
            use_safetensors=True
        )

        self.model.to(self.device)

        self.model.eval()

    def predict(self, face):

        if face is None or face.size == 0:
            raise ValueError("Invalid face image")

        rgb_face = to_rgb(face)

        image = Image.fromarray(rgb_face)

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = inputs.to(self.device)

        with torch.inference_mode():

            outputs = self.model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        predicted_index = probabilities.argmax().item()

        label_mapping = {
            "real": "real",
            "realism": "real",
            "fake": "fake",
            "deepfake": "fake"
        }

        scores = {}

        for index, score in enumerate(probabilities):

            label = self.model.config.id2label[index].lower()

            normalized_label = label_mapping[label]

            scores[normalized_label] = score.item()

        if set(scores) != {"real", "fake"}:
            raise ValueError("Unexpected model labels")

        predicted_label = label_mapping[
            self.model.config.id2label[predicted_index].lower()
        ].capitalize()

        return {
            "label": predicted_label,
            "confidence": probabilities[predicted_index].item(),
            "real_score": scores["real"],
            "fake_score": scores["fake"]
        }
