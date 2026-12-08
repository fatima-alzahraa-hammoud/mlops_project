"""Step 2 check: load the model the way the app will, and predict on a sample page.

    python scripts/load_champion.py --page samples/page_1.jpg
"""

import argparse
import json
import os
import time

import mlflow
import pandas as pd

from tajweed.registry import load_by_alias

p = argparse.ArgumentParser()
p.add_argument("--name", default="tajweed-pipeline")
p.add_argument("--alias", default="champion")
p.add_argument("--page", default="samples/page_1.jpg")
args = p.parse_args()

if not os.environ.get("MLFLOW_TRACKING_URI"):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

start = time.time()
loaded = load_by_alias(args.name, args.alias)
print(f"Loaded in {time.time() - start:.1f} s")
print(json.dumps(loaded.info(), indent=2))

with open(args.page, "rb") as f:
    result = loaded.model.predict(pd.DataFrame({"image": [f.read()]}))

detections = result[0]
print(f"\n{len(detections)} rules found by version {loaded.version}:")
for d in detections:
    print(f"  {d['rule']:20s} {d['arabic_name']:18s} score {d['score']:.2f}  box {d['box']}")
