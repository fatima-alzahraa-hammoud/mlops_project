"""Step 1 check: run the refactored pipeline on one real test page.

Usage:
    python scripts/check_pipeline.py --yolo <yolo .pt> --cnn <cnn .pth> --arch net --page <page.jpg>

It should find the same kind of rules the notebook's live demo found.
"""

import argparse
import time

import torch
from PIL import Image

from tajweed.model import build_model
from tajweed.pipeline import TajweedPipeline, YoloDetector

parser = argparse.ArgumentParser()
parser.add_argument("--yolo", required=True, help="YOLO weights (.pt)")
parser.add_argument("--cnn", required=True, help="CNN state_dict (.pth)")
parser.add_argument("--arch", default="net", help="net or net_bn")
parser.add_argument("--page", required=True, help="a Quran page image")
args = parser.parse_args()

cnn = build_model(args.arch)
cnn.load_state_dict(torch.load(args.cnn, map_location="cpu"))
pipeline = TajweedPipeline(YoloDetector(args.yolo), cnn)

page = Image.open(args.page)
start = time.time()
detections = pipeline.predict(page)
print(f"{len(detections)} rules found in {1000 * (time.time() - start):.0f} ms")
for d in detections[:10]:
    print(d.to_dict())
