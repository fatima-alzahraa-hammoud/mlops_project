"""Package YOLO + CNN as ONE MLflow model (a "pyfunc").

Why a pyfunc?  MLflow knows how to save a plain PyTorch model, but our model is
two models plus Python glue (crop, resize, combine scores). A pyfunc lets us save
all of it together. Whoever loads it only calls .predict(), without knowing what
is inside.

What is saved in one registered version:
    artifacts/detector.pt      the YOLO weights           (or nothing, for a test model)
    artifacts/classifier.pth   the CNN weights
    artifacts/config.json      architecture + detector type
    code/tajweed/              this package (so the model can be loaded anywhere)

Input of predict():  a pandas DataFrame with one column "image" holding the raw
                     bytes of each page (JPEG or PNG).
Output of predict(): a list with one entry per page; every entry is a list of
                     detections {box, rule, arabic_name, score, ...}.
"""

import io
import json

import mlflow.pyfunc
import pandas as pd
import torch
from PIL import Image

from tajweed.model import build_model
from tajweed.pipeline import FixedBoxDetector, TajweedPipeline, YoloDetector


class TajweedPyfunc(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        # Runs once, when the model is loaded (not at every prediction).
        with open(context.artifacts["config"], encoding="utf-8") as f:
            config = json.load(f)

        classifier = build_model(config["architecture"])
        classifier.load_state_dict(torch.load(context.artifacts["classifier"], map_location="cpu"))

        if config["detector"] == "yolo":
            detector = YoloDetector(context.artifacts["detector"],
                                    conf=config.get("yolo_conf", 0.25),
                                    max_det=config.get("yolo_max_boxes", 100))
        elif config["detector"] == "fixed":   # test model only
            detector = FixedBoxDetector()
        else:
            raise ValueError(f"Unknown detector type {config['detector']!r}")

        self.config = config
        self.pipeline = TajweedPipeline(detector, classifier)

    def predict(self, context, model_input: pd.DataFrame, params=None):
        results = []
        for image_bytes in model_input["image"]:
            page = Image.open(io.BytesIO(image_bytes))
            results.append([d.to_dict() for d in self.pipeline.predict(page)])
        return results
