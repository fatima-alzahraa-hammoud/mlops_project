"""Build the drift reference (app/drift_reference.json) from the training pages.

    python ml/drift_profile.py --data data/pages

For each numeric feature of app/drift.py: 10 bins cut at the deciles of the training pages
(so each bin holds about 10 % of them) and the share in each bin. For the rules: the share of
each of the 8 rules among the labelled boxes of the training pages. Run it again when the
champion is trained on a new dataset version, and commit the file (a reviewed change).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.drift import NUMERIC_FEATURES, REFERENCE_PATH, bin_shares, page_features  # noqa: E402
from ml.train import dataset_identity  # noqa: E402
from tajweed.labels import CLASSES, DATASET_RULE_NAMES  # noqa: E402


def build_reference(data: Path, split: str = "train", n_bins: int = 10) -> dict:
    images = sorted(p for p in (data / split / "images").iterdir() if p.is_file())
    feats = []
    for path in images:
        with Image.open(path) as im:
            feats.append(page_features(im))
    reference = {**dataset_identity(data), "split": split, "n_pages": len(images), "features": {}}
    for name in NUMERIC_FEATURES:
        values = np.array([f[name] for f in feats])
        edges = sorted(set(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]).round(6).tolist()))
        shares = [round(s, 6) for s in bin_shares(values, edges)]
        mean = round(float(values.mean()), 6)
        reference["features"][name] = {"edges": edges, "shares": shares, "mean": mean}

    names = yaml.safe_load((data / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    rule_of = {names.index(n): n.replace(" ", "_") for n in DATASET_RULE_NAMES}
    counts = Counter()
    for label in (data / split / "labels").glob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and parts[0].isdigit() and int(parts[0]) in rule_of:
                counts[rule_of[int(parts[0])]] += 1
    total = sum(counts.values())
    reference["features"]["rule_mix"] = {"rules": CLASSES,
                                         "shares": [round(counts[r] / total, 6) for r in CLASSES]}
    return reference


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/pages"))
    p.add_argument("--out", type=Path, default=REFERENCE_PATH)
    args = p.parse_args(argv)
    ref = build_reference(args.data)
    args.out.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    print(f"drift reference from {ref['n_pages']} {ref['split']} pages of dataset {ref['dataset_version']} "
          f"(DVC {ref['dvc_md5'][:8]}) -> {args.out}")
    for name in NUMERIC_FEATURES:
        print(f"  {name:13s} mean {ref['features'][name]['mean']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
