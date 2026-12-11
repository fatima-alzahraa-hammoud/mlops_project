"""Test 4: data validation, the gate at the start of continuous training.

Every test builds a tiny VALID dataset in a temporary folder (same layout as data/pages),
breaks exactly one thing, and checks that exactly the expected check fails.
Thresholds are lowered (1 box per rule) so the mini datasets stay small and fast.
"""

import json
import shutil

import numpy as np
import pytest
import yaml
from PIL import Image

from ml.validate_data import fingerprint_of_test_split, main, validate
from tajweed.labels import DATASET_RULE_NAMES

OTHER_CLASSES = [f"Other rule {i}" for i in range(35 - len(DATASET_RULE_NAMES))]
NAMES = DATASET_RULE_NAMES + OTHER_CLASSES          # 35 classes, our 8 rules are 0..7
SPLIT_SIZES = {"train": 4, "valid": 2, "test": 2}
_seed = iter(range(10_000))


def page_image(path, seed=None, size=(640, 640)):
    """A random 'page': 64x64 random gray blocks scaled up. Two such pages are unrelated
    (correlation ~0), so the duplicate check finds nothing unless a test copies one."""
    rng = np.random.default_rng(next(_seed) if seed is None else seed)
    blocks = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    Image.fromarray(blocks).resize(size, Image.NEAREST).convert("RGB").save(path, quality=95)


def label_text(rules=range(len(DATASET_RULE_NAMES))):
    """One small box per rule, spread over the page (YOLO format)."""
    return "".join(f"{r} {0.1 + 0.1 * i:.2f} 0.50 0.05 0.05\n" for i, r in enumerate(rules))


def make_dataset(root, version="v2", train_rules=range(len(DATASET_RULE_NAMES))):
    """Write a valid mini dataset; train labels hold `train_rules`, the others all 8 rules."""
    for split, n in SPLIT_SIZES.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(n):
            page_image(root / split / "images" / f"{split}_{i}.jpg")
            rules = train_rules if split == "train" else range(len(DATASET_RULE_NAMES))
            (root / split / "labels" / f"{split}_{i}.txt").write_text(label_text(rules), encoding="utf-8")
    data_yaml = {"path": ".", "train": "train/images", "val": "valid/images", "test": "test/images",
                 "nc": len(NAMES), "names": NAMES}
    (root / "data.yaml").write_text(yaml.safe_dump(data_yaml), encoding="utf-8")
    (root / "dataset_info.json").write_text(json.dumps({"dataset_version": version, "seed": 42}),
                                            encoding="utf-8")
    return root


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path / "pages")


def run(root, version="v2", fingerprint=None):
    """Validate with small thresholds. By default the fingerprint is the CURRENT one, so only
    the fingerprint test (which passes an older one) fails on it."""
    return validate(root, version, min_train_boxes=1, min_test_boxes=1,
                    expected_fingerprint=fingerprint or fingerprint_of_test_split(root))


def failed(report):
    return {name for name, c in report["checks"].items() if c["status"] == "ERROR"}


def write_label(root, split, name, text):
    (root / split / "labels" / name).write_text(text, encoding="utf-8")


# ---------- the valid dataset passes ----------
def test_valid_dataset_passes(dataset):
    report = run(dataset)
    assert report["ok"] is True, report["errors"]
    assert failed(report) == set() and report["warnings"] == []
    assert all(c["status"] == "OK" for c in report["checks"].values())
    assert report["counts"]["train"] == {"images": 4, "labels": 4}
    assert report["boxes_per_rule"]["test"] == dict.fromkeys(DATASET_RULE_NAMES, 2)
    assert report["duplicates"] == []


def test_cli_exit_codes_and_report(dataset, tmp_path, capsys):
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump({"data": {
        "min_train_boxes_per_rule": 1, "min_test_boxes_per_rule": 1,
        "test_fingerprint": fingerprint_of_test_split(dataset)}}), encoding="utf-8")
    report_path = tmp_path / "reports" / "data_validation.json"
    args = ["--data", str(dataset), "--params", str(params), "--report", str(report_path)]

    assert main(args + ["--expect-version", "v2"]) == 0          # valid: go on
    assert json.loads(report_path.read_text(encoding="utf-8"))["ok"] is True
    assert "RESULT: OK" in capsys.readouterr().out

    assert main(args + ["--expect-version", "v1"]) == 1          # wrong version: stop
    assert "RESULT: INVALID" in capsys.readouterr().out

    assert main(["--data", str(dataset), "--print-fingerprint"]) == 0
    assert capsys.readouterr().out.strip() == fingerprint_of_test_split(dataset)


# ---------- structure, version, classes ----------
def test_missing_folder_or_file_fails_structure(dataset):
    shutil.rmtree(dataset / "valid" / "labels")
    (dataset / "dataset_info.json").unlink()
    report = validate(dataset, "v2")
    assert failed(report) == {"structure"} and report["ok"] is False
    assert any("dataset_info.json" in e for e in report["errors"])
    assert any("valid/labels" in e for e in report["errors"])
    assert report["checks"]["labels"]["status"] == "SKIPPED"     # nothing else is run on a broken folder


def test_wrong_version_fails(dataset):
    report = run(dataset, version="v1")
    assert failed(report) == {"version"}
    assert "expected 'v1'" in report["errors"][0]


@pytest.mark.parametrize("change, message", [
    (lambda d: {**d, "nc": 34}, "nc is 34"),
    (lambda d: {**d, "names": d["names"][:34]}, "34 names"),
    (lambda d: {**d, "names": ["Ikhfaa" if n == "Ikhfa" else n for n in d["names"]]}, "'Ikhfa'"),
])
def test_wrong_classes_fail(dataset, change, message):
    path = dataset / "data.yaml"
    path.write_text(yaml.safe_dump(change(yaml.safe_load(path.read_text(encoding="utf-8")))),
                    encoding="utf-8")
    report = run(dataset)
    assert "classes" in failed(report)
    assert any(message in e for e in report["errors"])


# ---------- pairs and images ----------
def test_broken_data_yaml_is_reported_not_a_crash(dataset):
    # the coverage check and the report also read data.yaml: they must not crash on bad YAML
    (dataset / "data.yaml").write_text("names: [unclosed\n", encoding="utf-8")
    report = run(dataset)
    assert "classes" in failed(report)
    assert any("cannot read data.yaml" in e for e in report["errors"])
    assert report["ok"] is False


def test_image_without_label_fails_pairs(dataset):
    (dataset / "train" / "labels" / "train_0.txt").unlink()
    report = run(dataset)
    assert failed(report) == {"pairs"}
    assert "train: image train_0 has no label file" in report["errors"][0]
    assert report["checks"]["duplicates"]["status"] == "SKIPPED"


def test_label_without_image_fails_pairs(dataset):
    write_label(dataset, "valid", "orphan.txt", label_text())
    report = run(dataset)
    assert failed(report) == {"pairs"}
    assert "valid: label orphan.txt has no image" in report["errors"][0]


def test_unreadable_image_fails(dataset):
    (dataset / "train" / "images" / "train_1.jpg").write_bytes(b"not an image")
    report = run(dataset)
    assert failed(report) == {"images"}
    assert "train_1.jpg cannot be read" in report["errors"][0]


def test_truncated_image_fails(dataset):
    # a real JPEG cut off after its header: the size can still be read and verify() accepts it,
    # only decoding the pixels reveals that the file is incomplete (e.g. an interrupted download)
    path = dataset / "train" / "images" / "train_1.jpg"
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    report = run(dataset)
    assert "images" in failed(report)
    assert any("train_1.jpg cannot be read" in e for e in report["errors"])


def test_wrong_image_size_fails(dataset):
    page_image(dataset / "valid" / "images" / "valid_0.jpg", size=(640, 480))
    report = run(dataset)
    assert failed(report) == {"images"}
    assert "640x480" in report["errors"][0]


# ---------- label lines ----------
@pytest.mark.parametrize("line, message", [
    ("0 0.5 0.5 0.1", "4 values instead of 5"),
    ("0 0.5 0.5 0.1 0.1 0.9", "6 values instead of 5"),
    ("40 0.5 0.5 0.1 0.1", "class 40 not in 0..34"),
    ("-1 0.5 0.5 0.1 0.1", "class -1"),
    ("abc 0.5 0.5 0.1 0.1", "not a class number"),
    ("0 1.3 0.5 0.1 0.1", "in [0, 1]"),
    ("0 0.5 0.5 0 0.1", "must be > 0"),
    ("0 0.99 0.5 0.2 0.1", "outside the page"),
])
def test_bad_label_line_fails(dataset, line, message):
    write_label(dataset, "test", "test_0.txt", label_text() + line + "\n")
    report = run(dataset)
    assert failed(report) == {"labels"}
    assert "test_0.txt line 9" in report["errors"][0] and message in report["errors"][0]


def test_box_on_the_edge_within_tolerance_is_valid(dataset):
    write_label(dataset, "test", "test_0.txt", label_text() + "0 0.955 0.5 0.1 0.1\n")   # right edge 1.005
    assert run(dataset)["ok"] is True


# ---------- coverage ----------
def test_rule_missing_in_train_fails_coverage(tmp_path):
    root = make_dataset(tmp_path / "missing", train_rules=range(7))   # no "Ikhfa Syafawi" in train
    report = run(root)
    assert failed(report) == {"coverage"}
    assert "train: rule 'Ikhfa Syafawi' has 0 boxes" in report["errors"][0]


def test_coverage_uses_the_thresholds(dataset):
    report = validate(dataset, "v2", min_train_boxes=5, min_test_boxes=3,
                      expected_fingerprint=fingerprint_of_test_split(dataset))
    assert failed(report) == {"coverage"}
    assert len(report["errors"]) == 16        # 8 rules: 4 boxes < 5 in train, 2 < 3 in test


# ---------- train / evaluation separation ----------
def test_same_file_name_in_two_splits_fails(dataset):
    page_image(dataset / "test" / "images" / "train_2.jpg")          # different content, same name
    write_label(dataset, "test", "train_2.txt", label_text())
    report = run(dataset)
    assert failed(report) == {"shared_files"}
    assert "train_2.jpg is in train and test" in report["errors"][0]


@pytest.mark.parametrize("darken", [1.0, 0.9])
def test_copy_of_a_train_image_in_test_fails_duplicates(dataset, darken):
    src = dataset / "train" / "images" / "train_3.jpg"
    with Image.open(src) as im:
        copy = im.point(lambda v: int(v * darken))                   # optionally a bit darker
    copy.save(dataset / "test" / "images" / "uploaded_again.jpg", quality=90)
    labels = dataset / "train" / "labels"
    shutil.copy(labels / "train_3.txt", dataset / "test" / "labels" / "uploaded_again.txt")
    report = run(dataset)
    assert failed(report) == {"duplicates"}
    [dup] = report["duplicates"]
    assert dup["train_file"] == "train_3.jpg" and dup["eval_file"] == "uploaded_again.jpg"
    assert dup["correlation"] >= 0.9


def test_changed_test_split_fails_fingerprint(dataset):
    recorded = fingerprint_of_test_split(dataset)
    write_label(dataset, "test", "test_1.txt", label_text(range(7)))  # one test label edited
    report = run(dataset, fingerprint=recorded)
    assert failed(report) == {"fingerprint"}
    assert "test split changed" in report["errors"][0]


def test_fingerprint_must_be_recorded(dataset):
    report = validate(dataset, "v2", min_train_boxes=1, min_test_boxes=1, expected_fingerprint=None)
    assert failed(report) == {"fingerprint"}


def test_fingerprint_ignores_train_and_valid(dataset):
    before = fingerprint_of_test_split(dataset)
    page_image(dataset / "train" / "images" / "train_0.jpg")
    write_label(dataset, "valid", "valid_0.txt", label_text(range(3)))
    assert fingerprint_of_test_split(dataset) == before


# ---------- warnings do not stop the run ----------
def test_empty_label_file_is_only_a_warning(dataset):
    write_label(dataset, "train", "train_0.txt", "")
    report = run(dataset)
    assert report["ok"] is True and failed(report) == set()
    assert report["checks"]["empty_labels"]["status"] == "WARNING"
    assert report["warnings"] == ["empty_labels: train: train_0.txt has no box"]
