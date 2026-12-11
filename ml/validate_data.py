"""Validate a dataset version before training: the gate at the start of continuous training.

The brief (CT step 1): "check the data contract, required values, label validity where
applicable, and train/evaluation separation. A validation failure stops the run before any
production changes." So this script looks at one dataset folder (data/pages, built by
ml/build_dataset.py and tracked by DVC) and exits with

    0  every check passed (warnings allowed): training may go on
    1  at least one ERROR: stop the workflow

The checks (the data contract):
     1 structure      data.yaml, dataset_info.json and {train,valid,test}/{images,labels} exist
     2 version        dataset_info.json says the version we asked for
     3 classes        data.yaml has the 35 Roboflow classes, including our 8 rules
     4 pairs          every image has its label file and every label file its image
     5 images         every image opens and is 640x640
     6 labels         every label line is "class x y w h", class 0..34, numbers in [0, 1], box inside the page
     7 coverage       each of our 8 rules has enough boxes in train and in test
     8 shared_files   no file name appears in two splits
     9 duplicates     no valid/test image is a near-copy of a train image (same rule as the builder)
    10 fingerprint    the test split is exactly the frozen held-out set (params.yaml)
    11 empty_labels   (WARNING only) label files with no box

Usage:
    python ml/validate_data.py --data data/pages --expect-version v2 [--report reports/data_validation.json]
    python ml/validate_data.py --data data/pages --print-fingerprint
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

# `python ml/validate_data.py` puts ml/ (not the repo root) on the path: add the root,
# so the builder's duplicate detection can be imported and shared, not copied.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.build_dataset import duplicates_of_eval_pages  # noqa: E402  (same rule as the builder)
from tajweed.labels import DATASET_RULE_NAMES  # noqa: E402

SPLITS = ["train", "valid", "test"]
NUM_CLASSES = 35          # classes in the Roboflow v27 data.yaml (we use 8 of them)
IMAGE_SIZE = (640, 640)   # Roboflow resized every page to 640x640
BOX_TOLERANCE = 0.01      # a box may stick out of the page by 1 % (annotation rounding)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PARAMS_PATH = REPO_ROOT / "params.yaml"
MAX_PRINTED = 5           # messages printed per check (the JSON report has them all)


# ---------------------------------------------------------------- reading the folder
def images_of(root: Path, split: str) -> list[Path]:
    folder = root / split / "images"
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def labels_of(root: Path, split: str) -> list[Path]:
    folder = root / split / "labels"
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix == ".txt")


def load_class_names(root: Path) -> list[str]:
    with open(root / "data.yaml", encoding="utf-8") as f:
        names = (yaml.safe_load(f) or {}).get("names", [])
    if isinstance(names, dict):                     # Ultralytics also allows {0: name, ...}
        names = [names[k] for k in sorted(names)]
    return list(names)


def rule_ids(root: Path) -> dict[str, int]:
    """Our 8 rule names -> their class number in data.yaml (rules missing from it are left out).
    An unreadable data.yaml gives {}: check_classes reports it, the other checks must not crash."""
    try:
        names = load_class_names(root)
    except (OSError, yaml.YAMLError):
        return {}
    return {rule: names.index(rule) for rule in DATASET_RULE_NAMES if rule in names}


def parse_line(line: str) -> tuple[int, float, float, float, float] | None:
    """'3 0.5 0.5 0.1 0.1' -> (3, 0.5, 0.5, 0.1, 0.1), or None if the line is malformed."""
    parts = line.split()
    if len(parts) != 5:
        return None
    try:
        cls = int(parts[0])
        x, y, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return None
    return cls, x, y, w, h


def count_boxes(root: Path) -> dict[str, dict[str, int]]:
    """Boxes of each of our 8 rules, per split (malformed lines are not counted)."""
    ids = rule_ids(root)
    by_id = {i: rule for rule, i in ids.items()}
    counts = {}
    for split in SPLITS:
        c = Counter()
        for label in labels_of(root, split):
            for line in label.read_text(encoding="utf-8").splitlines():
                parsed = parse_line(line)
                if parsed and parsed[0] in by_id:
                    c[by_id[parsed[0]]] += 1
        counts[split] = {rule: c[rule] for rule in DATASET_RULE_NAMES}
    return counts


def fingerprint_of_test_split(root: Path) -> str:
    """SHA-256 of the test split: for test/images then test/labels, every file sorted by
    name contributes its name then its bytes. Any added, removed, renamed or edited file changes it."""
    digest = hashlib.sha256()
    for sub in ("images", "labels"):
        folder = root / "test" / sub
        files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
        for p in files:
            digest.update(p.name.encode("utf-8"))
            digest.update(p.read_bytes())
    return digest.hexdigest()


# ---------------------------------------------------------------- the checks
# Every check takes the dataset folder and returns a list of messages (empty = OK).

def check_structure(root: Path) -> list[str]:
    errors = [f"missing file {name}" for name in ("data.yaml", "dataset_info.json")
              if not (root / name).is_file()]
    errors += [f"missing folder {split}/{sub}" for split in SPLITS for sub in ("images", "labels")
               if not (root / split / sub).is_dir()]
    return errors


def check_version(root: Path, expected: str) -> list[str]:
    try:
        with open(root / "dataset_info.json", encoding="utf-8") as f:
            found = json.load(f).get("dataset_version")
    except (OSError, ValueError) as exc:
        return [f"cannot read dataset_info.json: {exc}"]
    if found != expected:
        return [f"dataset_info.json says version {found!r}, expected {expected!r}"]
    return []


def check_classes(root: Path) -> list[str]:
    try:
        with open(root / "data.yaml", encoding="utf-8") as f:
            nc = (yaml.safe_load(f) or {}).get("nc")
        names = load_class_names(root)
    except (OSError, yaml.YAMLError) as exc:
        return [f"cannot read data.yaml: {exc}"]
    errors = []
    if nc != NUM_CLASSES:
        errors.append(f"data.yaml nc is {nc}, expected {NUM_CLASSES}")
    if len(names) != NUM_CLASSES:
        errors.append(f"data.yaml has {len(names)} names, expected {NUM_CLASSES}")
    errors += [f"rule {rule!r} is not in data.yaml names" for rule in DATASET_RULE_NAMES
               if rule not in names]
    return errors


def check_pairs(root: Path) -> list[str]:
    errors = []
    for split in SPLITS:
        image_stems = {p.stem for p in images_of(root, split)}
        label_stems = {p.stem for p in labels_of(root, split)}
        errors += [f"{split}: image {stem} has no label file" for stem in sorted(image_stems - label_stems)]
        errors += [f"{split}: label {stem}.txt has no image" for stem in sorted(label_stems - image_stems)]
    return errors


def check_images(root: Path) -> list[str]:
    errors = []
    for split in SPLITS:
        for path in images_of(root, split):
            try:
                with Image.open(path) as im:
                    size = im.size
                    # decode every pixel: verify() only checks the header, so a cut-off JPEG
                    # (e.g. an interrupted download) would pass it and crash later checks
                    im.load()
            except Exception as exc:
                errors.append(f"{split}: {path.name} cannot be read ({type(exc).__name__})")
                continue
            if size != IMAGE_SIZE:
                errors.append(f"{split}: {path.name} is {size[0]}x{size[1]}, "
                              f"expected {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    return errors


def line_problem(line: str) -> str | None:
    """Why a non-empty label line is invalid, or None if it is valid."""
    if len(line.split()) != 5:
        return f"{len(line.split())} values instead of 5"
    parsed = parse_line(line)
    if parsed is None:
        return "not a class number followed by 4 numbers"
    cls, x, y, w, h = parsed
    if not 0 <= cls < NUM_CLASSES:
        return f"class {cls} not in 0..{NUM_CLASSES - 1}"
    if not all(0 <= v <= 1 for v in (x, y, w, h)):
        return "coordinates must be in [0, 1]"
    if w <= 0 or h <= 0:
        return "width and height must be > 0"
    t = BOX_TOLERANCE
    if x - w / 2 < -t or x + w / 2 > 1 + t or y - h / 2 < -t or y + h / 2 > 1 + t:
        return "box goes outside the page"
    return None


def check_labels(root: Path) -> list[str]:
    errors = []
    for split in SPLITS:
        for label in labels_of(root, split):
            for n, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
                if line.strip() and (problem := line_problem(line)):
                    errors.append(f"{split}: {label.name} line {n}: {problem} ({line.strip()!r})")
    return errors


def check_coverage(root: Path, min_train: int, min_test: int) -> list[str]:
    counts = count_boxes(root)
    errors = []
    for split, minimum in (("train", min_train), ("test", min_test)):
        errors += [f"{split}: rule {rule!r} has {n} boxes, at least {minimum} needed"
                   for rule, n in counts[split].items() if n < minimum]
    return errors


def check_shared_files(root: Path) -> list[str]:
    seen: dict[str, list[str]] = {}
    for split in SPLITS:
        for path in images_of(root, split):
            seen.setdefault(path.name, []).append(split)
    return [f"{name} is in {' and '.join(splits)}" for name, splits in sorted(seen.items())
            if len(splits) > 1]


def find_duplicates(root: Path) -> list[dict]:
    """Near-copies of valid/test images in train, with the builder's own rule."""
    files = {s: [p.name for p in images_of(root, s)] for s in SPLITS}
    if not files["train"] or not (files["valid"] or files["test"]):
        return []
    found = duplicates_of_eval_pages(root, files)
    return [match for matches in found.values() for match in matches]


def check_duplicates(root: Path) -> tuple[list[str], list[dict]]:
    duplicates = find_duplicates(root)
    errors = [f"train {d['train_file']} is a near-copy of {d['eval_split']} {d['eval_file']} "
              f"(correlation {d['correlation']}, label overlap {d['label_overlap']})" for d in duplicates]
    return errors, duplicates


def check_fingerprint(root: Path, expected: str | None) -> list[str]:
    if not expected:
        return ["no test_fingerprint recorded (params.yaml data.test_fingerprint)"]
    found = fingerprint_of_test_split(root)
    if found != expected:
        return [f"test split changed: fingerprint {found[:12]}... != recorded {expected[:12]}... "
                "(the held-out set must stay the same in every version)"]
    return []


def check_empty_labels(root: Path) -> list[str]:
    return [f"{split}: {label.name} has no box" for split in SPLITS for label in labels_of(root, split)
            if not label.read_text(encoding="utf-8").strip()]


# ---------------------------------------------------------------- run everything
def validate(root: Path, expected_version: str, *, min_train_boxes: int = 50, min_test_boxes: int = 10,
             expected_fingerprint: str | None = None) -> dict:
    """Run all checks and return the report (report["ok"] is False if any check has an ERROR)."""
    root = Path(root)
    checks: dict[str, dict] = {}

    def record(name, messages, level="ERROR"):
        checks[name] = {"status": level if messages else "OK", "messages": messages}

    def skip(name, reason):
        checks[name] = {"status": "SKIPPED", "messages": [reason]}

    record("structure", check_structure(root))
    duplicates: list[dict] = []
    if checks["structure"]["status"] == "OK":
        record("version", check_version(root, expected_version))
        record("classes", check_classes(root))
        record("pairs", check_pairs(root))
        record("images", check_images(root))
        record("labels", check_labels(root))
        record("coverage", check_coverage(root, min_train_boxes, min_test_boxes))
        record("shared_files", check_shared_files(root))
        # the comparison opens every image and its label file: only safe once both are sound
        if checks["pairs"]["status"] == "OK" and checks["images"]["status"] == "OK":
            errors, duplicates = check_duplicates(root)
            record("duplicates", errors)
        else:
            skip("duplicates", "needs valid image/label pairs (see pairs and images)")
        record("fingerprint", check_fingerprint(root, expected_fingerprint))
        record("empty_labels", check_empty_labels(root), level="WARNING")
    else:
        for name in ("version", "classes", "pairs", "images", "labels", "coverage", "shared_files",
                     "duplicates", "fingerprint", "empty_labels"):
            skip(name, "the folder structure is incomplete")

    errors = [f"{name}: {m}" for name, c in checks.items() if c["status"] == "ERROR" for m in c["messages"]]
    warnings = [f"{name}: {m}" for name, c in checks.items() if c["status"] == "WARNING"
                for m in c["messages"]]
    structure_ok = checks["structure"]["status"] == "OK"
    info = {}
    if structure_ok:
        try:
            info = json.loads((root / "dataset_info.json").read_text(encoding="utf-8"))
        except ValueError:
            info = {}
    return {
        "data": str(root),
        "expected_version": expected_version,
        "dataset_version": info.get("dataset_version"),
        "ok": not errors,
        "counts": {s: {"images": len(images_of(root, s)), "labels": len(labels_of(root, s))} for s in SPLITS},
        "boxes_per_rule": count_boxes(root) if structure_ok else {},
        "duplicates": duplicates,
        "test_fingerprint": fingerprint_of_test_split(root) if structure_ok else None,
        "thresholds": {"min_train_boxes_per_rule": min_train_boxes,
                       "min_test_boxes_per_rule": min_test_boxes},
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }


def summary(report: dict) -> str:
    """One line per check (OK / ERROR / WARNING / SKIPPED), then the counts."""
    lines = [f"Data validation of {report['data']} (expected version {report['expected_version']})"]
    for name, c in report["checks"].items():
        msgs = c["messages"]
        if c["status"] == "OK":
            lines.append(f"  {name:<13} OK")
            continue
        lines.append(f"  {name:<13} {c['status']}: {len(msgs)} problem(s)" if c["status"] != "SKIPPED"
                     else f"  {name:<13} SKIPPED: {msgs[0]}")
        if c["status"] != "SKIPPED":
            lines += [f"      - {m}" for m in msgs[:MAX_PRINTED]]
            if len(msgs) > MAX_PRINTED:
                lines.append(f"      ... and {len(msgs) - MAX_PRINTED} more (see the JSON report)")
    counts = report["counts"]
    lines.append("  images: " + ", ".join(f"{s} {counts[s]['images']}" for s in SPLITS))
    for split, per_rule in report["boxes_per_rule"].items():
        lines.append(f"  {split} boxes: " + ", ".join(f"{r} {n}" for r, n in per_rule.items()))
    lines.append("RESULT: " + ("OK, training may go on" if report["ok"]
                               else f"INVALID ({len(report['errors'])} error(s)), stop"))
    return "\n".join(lines)


def load_data_params(path: Path = PARAMS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("data", {})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/pages"), help="the dataset folder")
    p.add_argument("--expect-version", help="the version the folder must hold, e.g. v2")
    p.add_argument("--report", type=Path, help="write the full JSON report here")
    p.add_argument("--params", type=Path, default=PARAMS_PATH, help="thresholds and test fingerprint")
    p.add_argument("--print-fingerprint", action="store_true",
                   help="only print the fingerprint of the test split, then exit")
    args = p.parse_args(argv)

    if args.print_fingerprint:
        print(fingerprint_of_test_split(args.data))
        return 0
    if not args.expect_version:
        p.error("--expect-version is required (or use --print-fingerprint)")

    params = load_data_params(args.params)
    report = validate(args.data, args.expect_version,
                      min_train_boxes=params.get("min_train_boxes_per_rule", 50),
                      min_test_boxes=params.get("min_test_boxes_per_rule", 10),
                      expected_fingerprint=params.get("test_fingerprint"))
    print(summary(report))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report written to {args.report}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
