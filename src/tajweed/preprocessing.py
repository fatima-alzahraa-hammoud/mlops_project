"""How a picture is prepared before it goes into the CNN (notebook sections 2 and 5).

Training, evaluation and the app must all use exactly these functions.
If the app resized to 128x128 while training used 64x64, predictions would be wrong
with no error at all: this is called training/serving skew.
"""

import math

import torchvision.transforms as transforms
from PIL import Image

PATCH_SIZE = 64
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# The transform for evaluation and serving (no random augmentation here)
eval_transform = transforms.Compose([
    transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def crop_bounds(x1, y1, x2, y2, width, height):
    """Box -> whole pixels: round left/top down, right/bottom up, and stay inside the page."""
    return (
        max(0, math.floor(x1)),
        max(0, math.floor(y1)),
        min(width, math.ceil(x2)),
        min(height, math.ceil(y2)),
    )


def to_rgb(image: Image.Image) -> Image.Image:
    """Grayscale, RGBA or palette pictures -> 3-channel RGB, as the models expect."""
    return image if image.mode == "RGB" else image.convert("RGB")
