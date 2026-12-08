"""Small helpers shared by the test files."""

import io

from PIL import Image

from ml.register_model import register_pipeline

TEST_EXPERIMENT = "tajweed-tests"


def register_test_model(name, architecture="net", alias=None, approved=True) -> str:
    """Register a small test model (fixed boxes + untrained CNN) in the test registry."""
    return register_pipeline(name, architecture, test_model=True, alias=alias,
                             dataset_version="test", experiment=TEST_EXPERIMENT, approved=approved)


def image_bytes(size=(640, 640), mode="RGB", fmt="JPEG", color="white") -> bytes:
    buf = io.BytesIO()
    if mode == "P":
        Image.new("RGB", size, color).convert("P").save(buf, format=fmt)
    else:
        Image.new(mode, size, color if mode != "L" else 255).save(buf, format=fmt)
    return buf.getvalue()


def upload(client, data: bytes, filename="page.jpg"):
    return client.post("/predict", files={"file": (filename, data, "application/octet-stream")})
