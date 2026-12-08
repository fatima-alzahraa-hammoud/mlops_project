"""YOLO finds the rules, the CNN names them (notebook section 12, detect_rules).

The pipeline does not care *which* detector it gets, as long as the detector has
a detect(page) method. The real app uses YoloDetector; the tests use a fake
detector that always returns the same boxes, so CI needs no YOLO weights.
"""

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from PIL import Image

from tajweed.labels import ARABIC_LABELS, CLASSES
from tajweed.preprocessing import crop_bounds, eval_transform, to_rgb

YOLO_CONF = 0.25       # keep a box only if YOLO is at least 25% sure
YOLO_MAX_BOXES = 100   # at most 100 boxes per page
YOLO_IMGSZ = 640       # the v27 pages are 640x640


@dataclass
class Detection:
    box: list[float]      # [x1, y1, x2, y2] in pixels of the input page
    rule: str             # one of CLASSES
    arabic_name: str
    score: float          # YOLO confidence x CNN confidence
    detector_conf: float
    classifier_conf: float

    def to_dict(self) -> dict:
        return {
            "box": [round(v, 1) for v in self.box],
            "rule": self.rule,
            "arabic_name": self.arabic_name,
            "score": round(self.score, 4),
            "detector_conf": round(self.detector_conf, 4),
            "classifier_conf": round(self.classifier_conf, 4),
        }


class Detector(Protocol):
    def detect(self, page: Image.Image) -> tuple[list[list[float]], list[float]]:
        """Return (boxes [[x1, y1, x2, y2], ...], confidences [...]) for one page."""
        ...


class YoloDetector:
    """The real rule finder: YOLO11s trained with a single class "rule"."""

    def __init__(self, weights_path: str, conf: float = YOLO_CONF,
                 max_det: int = YOLO_MAX_BOXES, imgsz: int = YOLO_IMGSZ):
        from ultralytics import YOLO  # imported here so the tests do not need ultralytics

        self.model = YOLO(weights_path)
        self.conf = conf
        self.max_det = max_det
        self.imgsz = imgsz

    def detect(self, page):
        result = self.model.predict(page, imgsz=self.imgsz, conf=self.conf,
                                    max_det=self.max_det, verbose=False)[0]
        return result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()


class FixedBoxDetector:
    """A fake detector for tests and the CI smoke test: always the same boxes.

    It lets us build a small "test model" with no YOLO weights, so CI is fast
    and does not depend on the real model or the shared registry.
    """

    def __init__(self, boxes=None, conf: float = 0.9):
        self.boxes = boxes if boxes is not None else [[10, 10, 60, 60], [100, 100, 150, 160]]
        self.conf = conf

    def detect(self, page):
        # keep only boxes that are inside the page, like a real detector would
        boxes = [b for b in self.boxes if b[2] <= page.width and b[3] <= page.height]
        return boxes, [self.conf] * len(boxes)


class TajweedPipeline:
    """detector (where are the rules?) + classifier (which rule is it?)."""

    def __init__(self, detector: Detector, classifier: torch.nn.Module, device: str = "cpu"):
        self.detector = detector
        self.device = torch.device(device)
        self.classifier = classifier.to(self.device).eval()  # eval(): no dropout, BatchNorm in test mode

    @torch.no_grad()
    def predict(self, page: Image.Image) -> list[Detection]:
        page = to_rgb(page)
        boxes, det_conf = self.detector.detect(page)
        if len(boxes) == 0:  # nothing found on this page
            return []

        # cut every box out of the page and prepare it like a training patch
        patches = []
        for x1, y1, x2, y2 in boxes:
            patch = page.crop(crop_bounds(x1, y1, x2, y2, page.width, page.height))
            patches.append(eval_transform(patch))
        batch = torch.stack(patches).to(self.device)

        # the CNN names every patch
        probs = F.softmax(self.classifier(batch), dim=1).cpu()
        cls_conf, rule_ids = torch.max(probs, 1)

        detections = []
        for i, box in enumerate(boxes):
            rule = CLASSES[int(rule_ids[i])]
            detections.append(Detection(
                box=[float(v) for v in box],
                rule=rule,
                arabic_name=ARABIC_LABELS[rule],
                score=float(det_conf[i]) * float(cls_conf[i]),
                detector_conf=float(det_conf[i]),
                classifier_conf=float(cls_conf[i]),
            ))
        return detections
