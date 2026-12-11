"""Cut the rule patches out of a dataset version (data/pages) for the CNN.

The CNN names a rule from a small picture of it. Every box of one of our 8 rules
becomes one patch, cut and prepared EXACTLY as the app does at prediction time
(crop_bounds + eval_transform from src/tajweed), so training and serving see the
same input (no training/serving skew).

    X, y = load_split(Path("data/pages"), "train")   # X: (N, 3, 64, 64) float, y: (N,) in 0..7

Boxes of the other 27 Roboflow classes are skipped. Patches are kept in memory:
dataset v2 has about 10 600 train, 460 valid and 1 800 test patches.
"""

from pathlib import Path

import torch
import yaml
from PIL import Image

from tajweed.labels import CLASSES
from tajweed.preprocessing import crop_bounds, eval_transform

SPLITS = ("train", "valid", "test")


def class_mapping(root: Path) -> dict[int, int]:
    """Roboflow class number (data.yaml) -> index in CLASSES, for our 8 rules only.

    data.yaml writes 'Idgham Bighunnah', CLASSES writes 'Idgham_Bighunnah'.
    """
    with open(root / "data.yaml", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    mapping = {i: CLASSES.index(name.replace(" ", "_"))
               for i, name in enumerate(names) if name.replace(" ", "_") in CLASSES}
    if len(mapping) != len(CLASSES):
        missing = set(CLASSES) - {CLASSES[j] for j in mapping.values()}
        raise ValueError(f"data.yaml does not contain all 8 rules, missing: {sorted(missing)}")
    return mapping


def page_boxes(label_path: Path, mapping: dict[int, int], width: int, height: int):
    """(class index, x1, y1, x2, y2) in pixels for every box of our 8 rules in a label file."""
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 5 or int(values[0]) not in mapping:
            continue                                  # empty line or one of the other 27 classes
        x, y, w, h = (float(v) for v in values[1:])
        boxes.append((mapping[int(values[0])],
                      (x - w / 2) * width, (y - h / 2) * height,
                      (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def load_split(root: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """All patches of one split: X (N, 3, 64, 64) and y (N,) class indices."""
    mapping = class_mapping(root)
    patches, labels = [], []
    for image_path in sorted((root / split / "images").iterdir()):
        label_path = root / split / "labels" / (image_path.stem + ".txt")
        if not label_path.exists():
            continue
        with Image.open(image_path) as im:
            page = im.convert("RGB")
        for cls, x1, y1, x2, y2 in page_boxes(label_path, mapping, page.width, page.height):
            left, top, right, bottom = crop_bounds(x1, y1, x2, y2, page.width, page.height)
            if right - left < 2 or bottom - top < 2:
                continue                              # degenerate box: nothing to see
            patches.append(eval_transform(page.crop((left, top, right, bottom))))
            labels.append(cls)
    if not patches:
        return torch.empty(0, 3, 64, 64), torch.empty(0, dtype=torch.long)
    return torch.stack(patches), torch.tensor(labels, dtype=torch.long)


def load_all(root: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {split: load_split(root, split) for split in SPLITS}
