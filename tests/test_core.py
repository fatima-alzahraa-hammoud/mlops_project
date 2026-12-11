"""Unit tests for the core package src/tajweed: labels, preprocessing, CNNs and the pipeline.

Each test checks one piece alone (no registry, no app, no network). The app and the
training scripts all rely on these pieces, so a mistake here would break serving and
training in the same way, often with no error at all (training/serving skew).
"""

import pytest
import torch
from PIL import Image

from tajweed.labels import ARABIC_LABELS, CLASSES, DATASET_RULE_NAMES, NUM_CLASSES
from tajweed.model import Net, NetBN, build_model
from tajweed.pipeline import FixedBoxDetector, TajweedPipeline
from tajweed.preprocessing import IMAGENET_MEAN, IMAGENET_STD, PATCH_SIZE, crop_bounds, eval_transform, to_rgb


# ---------------------------------------------------------------- labels
def test_classes_are_alphabetical_like_imagefolder():
    # the CNN's output i is CLASSES[i]; training used ImageFolder, which sorts folder names
    assert CLASSES == sorted(CLASSES) and NUM_CLASSES == len(CLASSES) == 8


def test_every_rule_has_an_arabic_name_and_a_dataset_name():
    assert set(ARABIC_LABELS) == set(CLASSES)
    assert all(ARABIC_LABELS[c].strip() for c in CLASSES)
    assert sorted(n.replace(" ", "_") for n in DATASET_RULE_NAMES) == CLASSES


# ---------------------------------------------------------------- preprocessing
@pytest.mark.parametrize("box, expected", [
    ((10.2, 20.7, 50.1, 60.9), (10, 20, 51, 61)),        # left/top rounded down, right/bottom up
    ((0, 0, 640, 640), (0, 0, 640, 640)),                 # exactly the page
    ((600.5, 610.0, 700.0, 700.0), (600, 610, 640, 640)),  # past the right/bottom edge: clipped
    ((-5.0, -3.5, 30.0, 40.0), (0, 0, 30, 40)),           # negative coordinates: clipped to 0
])
def test_crop_bounds_rounds_outward_and_stays_on_the_page(box, expected):
    assert crop_bounds(*box, width=640, height=640) == expected


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "RGB"])
def test_to_rgb_gives_three_channels(mode):
    image = Image.new(mode, (20, 10))
    out = to_rgb(image)
    assert out.mode == "RGB" and out.size == (20, 10)


def test_to_rgb_keeps_an_rgb_image_as_it_is():
    image = Image.new("RGB", (5, 5))
    assert to_rgb(image) is image


def test_eval_transform_gives_a_normalised_64x64_tensor():
    white = Image.new("RGB", (123, 45), (255, 255, 255))      # any size is resized to 64x64
    x = eval_transform(white)
    assert tuple(x.shape) == (3, PATCH_SIZE, PATCH_SIZE) == (3, 64, 64)
    expected = torch.tensor([(1 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)])
    assert torch.allclose(x[:, 0, 0], expected, atol=1e-5)  # white pixel after ImageNet normalisation


# ---------------------------------------------------------------- CNNs
@pytest.mark.parametrize("name, cls", [("net", Net), ("net_bn", NetBN)])
def test_build_model_gives_8_scores_per_patch(name, cls):
    model = build_model(name).eval()
    assert isinstance(model, cls)
    with torch.no_grad():
        assert tuple(model(torch.zeros(4, 3, 64, 64)).shape) == (4, NUM_CLASSES)


def test_unknown_architecture_is_refused():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("resnet")


# ---------------------------------------------------------------- pipeline
class FixedClassifier(torch.nn.Module):
    """Always gives the same scores, so the pipeline's output can be checked exactly."""

    def __init__(self, winner: int, logit: float = 4.0):
        super().__init__()
        self.winner, self.logit = winner, logit

    def forward(self, x):
        scores = torch.zeros(x.shape[0], NUM_CLASSES)
        scores[:, self.winner] = self.logit
        return scores


def test_pipeline_names_each_box_and_multiplies_the_confidences():
    winner = CLASSES.index("Iqlab")
    detector = FixedBoxDetector(boxes=[[10, 10, 60, 60], [100.4, 100, 150, 160.6]], conf=0.8)
    page = Image.new("RGB", (640, 640), "white")
    detections = TajweedPipeline(detector, FixedClassifier(winner)).predict(page)
    cnn_conf = torch.softmax(FixedClassifier(winner)(torch.zeros(1, 3, 64, 64)), 1)[0, winner].item()
    assert len(detections) == 2
    for d, box in zip(detections, detector.boxes, strict=True):
        assert d.box == [float(v) for v in box]
        assert d.rule == "Iqlab" and d.arabic_name == ARABIC_LABELS["Iqlab"]
        assert d.detector_conf == pytest.approx(0.8) and d.classifier_conf == pytest.approx(cnn_conf)
        assert d.score == pytest.approx(0.8 * cnn_conf)
    assert set(detections[0].to_dict()) == {"box", "rule", "arabic_name", "score", "detector_conf",
                                            "classifier_conf"}


def test_pipeline_accepts_grayscale_pages():
    detections = TajweedPipeline(FixedBoxDetector(), FixedClassifier(0)).predict(Image.new("L", (640, 640)))
    assert len(detections) == 2 and detections[0].rule == CLASSES[0]


def test_pipeline_returns_nothing_when_no_box_is_found():
    detector = FixedBoxDetector(boxes=[[10, 10, 60, 60]])
    assert TajweedPipeline(detector, FixedClassifier(0)).predict(Image.new("RGB", (40, 40))) == []
