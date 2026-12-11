"""Tests for the detector training log (ml/train_yolo.py), without training YOLO.

A fake Ultralytics output folder (results.csv + weights/best.pt) is logged to the temporary
registry of conftest.py, exactly as after a real training.
"""

import json

import pytest
import yaml
from mlflow import MlflowClient

from ml.train_yolo import (
    RECIPE,
    absolute_data_yaml,
    best_epoch,
    log_run,
    read_epochs,
    rule_class_ids,
)
from test_data_validation import make_dataset

HEADER = ("epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),"
          "metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2")
ROWS = ["1,90,1.5,2.0,1.4,0.30,0.40,0.35,0.20,1.2,1.8,1.3,0.001,0.001,0.001",
        "2,180,1.2,1.5,1.2,0.50,0.60,0.58,0.36,1.0,1.2,1.2,0.001,0.001,0.001",     # best (mAP50-95)
        "3,270,1.1,1.3,1.1,0.52,0.61,0.60,0.34,1.0,1.1,1.1,0.001,0.001,0.001"]
TEST = {"test_precision": 0.55, "test_recall": 0.65, "test_mAP50": 0.62, "test_mAP50_95": 0.40}


@pytest.fixture
def pages(tmp_path):
    root = make_dataset(tmp_path / "pages", version="v2")
    (tmp_path / "pages.dvc").write_text("outs:\n- md5: feedbeef.dir\n  path: pages\n", encoding="utf-8")
    return root


@pytest.fixture
def save_dir(tmp_path):
    d = tmp_path / "train"
    (d / "weights").mkdir(parents=True)
    # Ultralytics pads its column names with spaces
    (d / "results.csv").write_text("\n".join([", ".join(f"{h:>12}" for h in HEADER.split(","))] + ROWS),
                                   encoding="utf-8")
    (d / "weights" / "best.pt").write_bytes(b"fake weights")
    return d


def test_rule_class_ids_are_our_8_rules(pages):
    assert rule_class_ids(pages / "data.yaml") == list(range(8))     # the test dataset lists them first


def test_data_yaml_gets_an_absolute_path(pages, tmp_path):
    cfg = yaml.safe_load(absolute_data_yaml(pages, tmp_path).read_text(encoding="utf-8"))
    assert cfg["path"] == str(pages.resolve()) and cfg["test"] == "test/images"


def test_epochs_are_read_with_mlflow_safe_names_and_the_best_is_by_valid_map50_95(save_dir):
    epochs = read_epochs(save_dir / "results.csv")
    assert [e["epoch"] for e in epochs] == [1, 2, 3]
    assert epochs[1]["valid_mAP50"] == 0.58 and "metrics/mAP50(B)" not in epochs[1]
    assert best_epoch(epochs)["epoch"] == 2           # 0.36 > 0.34, even though epoch 3 has a higher mAP50


def test_log_run_makes_one_complete_mlflow_run(registry, pages, save_dir):
    s = log_run(save_dir, TEST, data=pages, recipe=RECIPE, classes=list(range(8)),
                experiment="tajweed-tests", run_name="yolo-detector-test")
    client = MlflowClient()
    run = client.get_run(s["run_id"])
    assert run.data.tags["purpose"] == "detector-training" and run.data.tags["dataset_version"] == "v2"
    assert run.data.tags["dvc_md5"] == "feedbeef.dir"
    assert run.data.params["epochs"] == "50" and run.data.params["fliplr"] == "0.0"
    assert run.data.params["n_test_images"] == "2"
    m = run.data.metrics
    assert m["best_epoch"] == 2 and m["best_valid_mAP50"] == 0.58 and m["test_mAP50"] == 0.62
    assert [h.step for h in client.get_metric_history(s["run_id"], "valid_mAP50_95")] == [1, 2, 3]
    files = {f.path for f in client.list_artifacts(s["run_id"])} | \
            {f.path for f in client.list_artifacts(s["run_id"], "weights")}
    assert "weights/best.pt" in files and "results.csv" in files and "metrics.json" in files
    assert json.loads((save_dir / "metrics.json").read_text())["test_mAP50"] == 0.62
