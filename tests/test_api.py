"""Test 1: predictions, their output format, and bad inputs.

The test model uses FixedBoxDetector, which always "finds" two boxes:
[10, 10, 60, 60] and [100, 100, 150, 160] (only those inside the page).
So we know exactly how many detections to expect.
"""

import io
import random

import pytest
from PIL import Image

from helpers import image_bytes, upload
from tajweed.labels import ARABIC_LABELS, CLASSES

EXPECTED_KEYS = {"model_name", "model_version", "image_size", "n_detections", "detections", "latency_ms"}
DETECTION_KEYS = {"box", "rule", "arabic_name", "score", "detector_conf", "classifier_conf"}


# ---------- successful predictions and their output format ----------
def test_valid_page_returns_full_schema(client, shared_model):
    r = upload(client, image_bytes((640, 640)))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == EXPECTED_KEYS
    assert body["model_name"] == shared_model
    assert body["model_version"] == "1"                  # the champion, not the newer v2
    assert body["image_size"] == [640, 640]
    assert body["n_detections"] == len(body["detections"]) == 2


def test_every_detection_is_well_formed(client):
    body = upload(client, image_bytes((640, 480))).json()
    width, height = body["image_size"]
    for d in body["detections"]:
        assert set(d) == DETECTION_KEYS
        assert d["rule"] in CLASSES                       # one of the 8 rules
        assert d["arabic_name"] == ARABIC_LABELS[d["rule"]]
        assert 0.0 <= d["score"] <= 1.0
        assert d["score"] == pytest.approx(d["detector_conf"] * d["classifier_conf"], abs=1e-3)
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height   # box inside the page


@pytest.mark.parametrize("size, expected", [
    ((640, 640), 2),   # both fixed boxes fit
    ((80, 80), 1),     # only the first box fits
    ((40, 40), 0),     # no box fits: an empty list, not an error
])
def test_number_of_detections_depends_on_page(client, size, expected):
    body = upload(client, image_bytes(size)).json()
    assert body["n_detections"] == expected
    assert body["detections"] == [] if expected == 0 else len(body["detections"]) == expected


@pytest.mark.parametrize("mode, fmt", [
    ("RGB", "PNG"),
    ("L", "PNG"),      # grayscale
    ("RGBA", "PNG"),   # with transparency
    ("P", "PNG"),      # palette image
    ("RGB", "WEBP"),
])
def test_other_image_kinds_are_converted(client, mode, fmt):
    r = upload(client, image_bytes((320, 320), mode=mode, fmt=fmt), filename=f"page.{fmt.lower()}")
    assert r.status_code == 200, r.text
    assert r.json()["n_detections"] == 2


# ---------- malformed and out-of-range inputs ----------
def truncated_jpeg() -> bytes:
    buf = io.BytesIO()
    rng = random.Random(0)
    noise = Image.frombytes("RGB", (300, 300), bytes(rng.randrange(256) for _ in range(300 * 300 * 3)))
    noise.save(buf, format="JPEG")
    return buf.getvalue()[:2000]   # cut the file: header OK, pixels missing


def gif_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, format="GIF")
    return buf.getvalue()


@pytest.mark.parametrize("case, data, status, message", [
    ("empty file", b"", 400, "empty"),
    ("text file", b"hello, this is not an image", 400, "not a valid image"),
    ("truncated JPEG", truncated_jpeg(), 400, "not a valid image"),
    ("GIF format", gif_bytes(), 400, "unsupported image format"),
    ("too small", image_bytes((10, 10)), 400, "too small"),
    ("too wide", image_bytes((5000, 100), fmt="PNG"), 400, "too large"),
])
def test_bad_inputs_get_a_clear_400(client, case, data, status, message):
    r = upload(client, data)
    assert r.status_code == status, case
    assert message in r.json()["detail"]


@pytest.mark.parametrize("error", [
    ModuleNotFoundError("No module named 'pi_heif'"),   # raised in Docker by ultralytics' Image.open
    ValueError("decoder failed"),
    RuntimeError("unexpected"),
])
def test_any_failure_to_open_an_upload_is_400_not_500(client, monkeypatch, error):
    # the real YOLO model replaces PIL's Image.open; whatever it raises for a bad
    # file must still be a clear 400 for the user, never a server error
    def broken_open(*args, **kwargs):
        raise error

    monkeypatch.setattr("app.main.Image.open", broken_open)
    r = upload(client, b"hello, this is not an image")
    assert r.status_code == 400
    assert "not a valid image" in r.json()["detail"]


def test_missing_file_field_is_422(client):
    assert client.post("/predict").status_code == 422


def test_upload_over_size_limit_is_413(shared_model, make_client):
    from app.model_service import ModelService
    small_limit = make_client(ModelService(shared_model, "champion"), MAX_UPLOAD_MB=1)
    big = b"\xff\xd8" + b"0" * (1024 * 1024 + 10)   # just over 1 MB
    assert upload(small_limit, big).status_code == 413


# ---------- other endpoints ----------
def test_health_and_samples(client):
    assert client.get("/health").json() == {"status": "alive"}
    assert "samples" in client.get("/samples").json()
    assert client.get("/samples/..%2F..%2Fparams.yaml").status_code == 404   # no path tricks
    assert client.get("/samples/does_not_exist.jpg").status_code == 404


def test_web_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Tajweed rule detection" in r.text
