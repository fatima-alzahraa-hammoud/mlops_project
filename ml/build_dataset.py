"""Build a dataset version (v1 or v2) from the Roboflow export, for DVC to track.

The source is a static Roboflow export, so new data arriving is simulated with
reproducible batches of training pages (the brief allows this):

    v1 = test + valid + batch 1 of the training pages  (the first usable dataset)
    v2 = test + valid + batch 1 + batch 2             (new labeled pages arrived)

Rules that keep the evaluation fair:
  * The TEST split is identical in every version: it is the held-out set on which
    the champion and a candidate are compared. Nothing is ever trained or tuned on it.
  * VALID is identical in every version (used only to pick the best epoch).
  * Batches are made of SOURCE PAGES, not files: Roboflow stored 3 augmented copies
    of each training page (<page>.rf.<hash>.jpg). All copies of a page go in the
    same batch, so v1 never holds a half page.
  * The batch split is seeded, so anyone can rebuild exactly the same v1 and v2.
  * No evaluation page may appear in training. The same Quran page was sometimes
    uploaded twice under DIFFERENT file names, so names are not enough: every
    training source page that is a near-copy of a valid or test image (content
    compared after cropping to the ink, confirmed with the labels: see the DUP_*
    constants) is removed from training, with all its augmented copies, and listed
    in dataset_info.json["excluded_train_pages"].

Output (the folder DVC tracks):
    data/pages/{train,valid,test}/{images,labels}/...
    data/pages/data.yaml          class names (35, from Roboflow) + split paths
    data/pages/dataset_info.json  version, seed, counts, page lists -> part of the snapshot

Usage:
    python ml/build_dataset.py --version v1 --source "<path to Deteksi Hukum-Hukum Tajwid.v27i.yolov8>"
    python ml/build_dataset.py --version v2 --source "..."
"""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

SEED = 42
BATCH1_FRACTION = 0.5          # v1 gets half of the training source pages
VERSIONS = {"v1": ["batch1"], "v2": ["batch1", "batch2"]}
SPLITS = ["train", "valid", "test"]

# Near-duplicate detection (same values as the data validation in params.yaml).
# Each image is cropped to its ink (dark pixels) and compared at 64x64 (correlation).
# A training image is a duplicate of a valid/test image if:
#   full pages (either image has >= FULL_PAGE_BOXES boxes): correlation >= DUP_FULL_PAGE
#               and label overlap >= DUP_LABEL_OVERLAP (a frame/layout alone is not enough)
#   word crops: correlation >= DUP_IDENTICAL (near-identical, whatever the labels), or
#               correlation >= DUP_SIMILAR and label overlap >= DUP_LABEL_OVERLAP
FULL_PAGE_BOXES = 10
DUP_FULL_PAGE = 0.8
DUP_IDENTICAL = 0.9
DUP_SIMILAR = 0.6
DUP_LABEL_OVERLAP = 0.7
# How these were chosen, on this data (pairs checked by eye):
#  - real duplicates (the same page or word crop uploaded twice, with Roboflow's
#    augmentation): correlation 0.68-1.00, label overlap mostly 1.0; two identical
#    word crops were even annotated with DIFFERENT rules (overlap 0, correlation 1.0);
#  - DIFFERENT full pages printed with the same mushaf frame/layout: correlation up to
#    0.80 (with label overlap 0.40-0.53) or label overlap up to 0.72 (with correlation
#    <= 0.76); the one real full-page duplicate (Ad-Dukhan p. 498) scores 0.83 / 0.75;
#  - 400 random unrelated pairs: correlation <= 0.37;
#  - two different photos of the same word (e.g. "Ha Mim"): ~0.44, not duplicates.


def source_page(filename: str) -> str:
    """'1-lanjutan_png.rf.0af6e9....jpg' -> '1-lanjutan_png' (all augmented copies share it)."""
    return filename.split(".rf.")[0]


def train_batches(train_images: list[str]) -> dict[str, list[str]]:
    """Split the training files into batch1 / batch2 by source page, reproducibly."""
    pages = defaultdict(list)
    for name in train_images:
        pages[source_page(name)].append(name)
    page_ids = sorted(pages)                       # sorted first: same order on every OS
    random.Random(SEED).shuffle(page_ids)
    cut = round(len(page_ids) * BATCH1_FRACTION)
    return {
        "batch1": sorted(f for p in page_ids[:cut] for f in pages[p]),
        "batch2": sorted(f for p in page_ids[cut:] for f in pages[p]),
    }


def ink_feature(path: Path, size: int = 64) -> np.ndarray:
    """Compare content, not position: crop the image to its ink (dark pixels after
    autocontrast), resize to size x size, and return it as a zero-mean, unit-length vector.
    The dot product of two such vectors is their correlation (1 = same, ~0 = unrelated)."""
    with Image.open(path) as im:
        gray = ImageOps.autocontrast(im.convert("L"))
    pixels = np.asarray(gray, dtype=np.float32)
    ys, xs = np.nonzero(pixels < 128)
    if len(xs) >= 50:                               # enough ink: crop to it
        gray = gray.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    v = np.asarray(gray.resize((size, size)), dtype=np.float32).flatten()
    v -= v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def label_classes(label_path: Path) -> Counter:
    """How many boxes of each class a label file has."""
    lines = label_path.read_text(encoding="utf-8").splitlines()
    return Counter(line.split()[0] for line in lines if line.strip())


def label_overlap(a: Counter, b: Counter) -> float:
    """Share of boxes whose class appears in both label files (1.0 = same rules)."""
    n = max(sum(a.values()), sum(b.values()))
    return sum((a & b).values()) / n if n else 1.0


def duplicates_of_eval_pages(source: Path, files: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Training source pages that are near-copies of a valid or test image.

    Compares every training image with every valid/test image (one matrix product),
    then confirms similar-but-not-identical pairs with their labels.
    Returns {train source page: [{"train_file", "eval_split", "eval_file", "correlation", "label_overlap"}]}.
    """
    def labels(split, image):
        return label_classes(source / split / "labels" / (Path(image).stem + ".txt"))

    eval_items = [(s, f) for s in ("valid", "test") for f in files[s]]
    eval_vecs = np.stack([ink_feature(source / s / "images" / f) for s, f in eval_items])
    train_vecs = np.stack([ink_feature(source / "train" / "images" / f) for f in files["train"]])
    corr = train_vecs @ eval_vecs.T                 # (n_train, n_eval) correlations
    found = defaultdict(list)
    for i, j in zip(*np.nonzero(corr >= DUP_SIMILAR), strict=True):
        name = files["train"][i]
        split, eval_file = eval_items[j]
        c = float(corr[i, j])
        train_labels, eval_labels = labels("train", name), labels(split, eval_file)
        overlap = label_overlap(train_labels, eval_labels)
        full_page = max(sum(train_labels.values()), sum(eval_labels.values())) >= FULL_PAGE_BOXES
        if full_page:
            duplicate = c >= DUP_FULL_PAGE and overlap >= DUP_LABEL_OVERLAP
        else:
            duplicate = c >= DUP_IDENTICAL or overlap >= DUP_LABEL_OVERLAP
        if duplicate:
            found[source_page(name)].append({
                "train_file": name, "eval_split": split, "eval_file": eval_file,
                "correlation": round(c, 3), "label_overlap": round(overlap, 2),
            })
    return dict(found)


def copy_pair(src: Path, dst: Path, split: str, image: str) -> None:
    label = Path(image).with_suffix(".txt").name
    for sub, name in (("images", image), ("labels", label)):
        (dst / split / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / split / sub / name, dst / split / sub / name)


def build(version: str, source: Path, out: Path) -> dict:
    if version not in VERSIONS:
        raise SystemExit(f"unknown version {version!r}, choose one of {list(VERSIONS)}")
    for split in SPLITS:
        if not (source / split / "images").is_dir():
            raise SystemExit(f"{source} has no {split}/images folder: is it the Roboflow YOLO export?")

    if out.exists():
        shutil.rmtree(out)                         # rebuilt from scratch: no leftovers
    files = {s: sorted(p.name for p in (source / s / "images").iterdir()) for s in SPLITS}
    batches = train_batches(files["train"])       # batch of every page, decided BEFORE removal
    excluded = duplicates_of_eval_pages(source, files)

    selected = {
        "train": sorted(f for b in VERSIONS[version] for f in batches[b]
                        if source_page(f) not in excluded),
        "valid": files["valid"],
        "test": files["test"],
    }
    for split, images in selected.items():
        for image in images:
            copy_pair(source, out, split, image)

    # data.yaml with paths relative to this folder (Ultralytics format)
    with open(source / "data.yaml", encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    data_yaml = {"path": ".", "train": "train/images", "val": "valid/images", "test": "test/images",
                 "nc": meta["nc"], "names": meta["names"]}
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    info = {
        "dataset_version": version,
        "source": {
            "name": "Deteksi Hukum-Hukum Tajwid",
            "roboflow_version": meta.get("roboflow", {}).get("version"),
            "url": meta.get("roboflow", {}).get("url"),
            "license": meta.get("roboflow", {}).get("license"),
        },
        "seed": SEED,
        "train_batches": VERSIONS[version],
        "counts": {
            split: {"files": len(images), "source_pages": len({source_page(i) for i in images})}
            for split, images in selected.items()
        },
        "excluded_train_pages": {
            page: {"batch": next(b for b in batches if any(source_page(f) == page for f in batches[b])),
                   "matches": matches}
            for page, matches in sorted(excluded.items())
        },
        "train_source_pages": sorted({source_page(i) for i in selected["train"]}),
    }
    with open(out / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", required=True, choices=sorted(VERSIONS))
    p.add_argument("--source", required=True, type=Path, help="the Roboflow YOLOv8 export folder")
    p.add_argument("--out", default=Path("data/pages"), type=Path)
    args = p.parse_args()

    info = build(args.version, args.source, args.out)
    print(f"Built {info['dataset_version']} in {args.out}")
    for page, item in info["excluded_train_pages"].items():
        m = max(item["matches"], key=lambda x: x["correlation"])
        print(f"  removed from train ({item['batch']}): {page}  = {m['eval_split']} {m['eval_file']}"
              f"  (correlation {m['correlation']}, label overlap {m['label_overlap']})")
    for split, c in info["counts"].items():
        print(f"  {split:5s}: {c['files']:5d} files from {c['source_pages']:4d} source pages")


if __name__ == "__main__":
    main()
