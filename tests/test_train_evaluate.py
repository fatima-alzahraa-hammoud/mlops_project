"""Tests for patch cutting, training, MLflow logging, registration and evaluation (PR 8).

Mini datasets are written with the helper of the data validation tests (8 small boxes per
page, one per rule); training runs 1-2 epochs on CPU in a few seconds, and logs to the
temporary test registry of conftest.py (never DagsHub).
"""

from pathlib import Path

import pytest
import torch
from mlflow import MlflowClient

from helpers import TEST_EXPERIMENT
from ml.evaluate import evaluate_classifier, load_registered_classifier, scores
from ml.patches import load_split
from ml.train import dataset_identity, run, train
from tajweed.labels import CLASSES
from test_data_validation import SPLIT_SIZES, make_dataset

N_RULES = len(CLASSES)


@pytest.fixture
def pages(tmp_path):
    root = make_dataset(tmp_path / "pages")
    dvc_pointer = "outs:\n- md5: 0123456789abcdef.dir\n  path: pages\n"
    (tmp_path / "pages.dvc").write_text(dvc_pointer, encoding="utf-8")
    return root


# ---------------- patches ----------------
def test_patches_shape_and_labels(pages):
    for split, n_pages in SPLIT_SIZES.items():
        X, y = load_split(pages, split)
        assert X.shape == (n_pages * N_RULES, 3, 64, 64)      # one patch per rule box
        assert sorted(set(y.tolist())) == list(range(N_RULES))
        assert X.dtype == torch.float32


def test_other_classes_and_bad_lines_are_skipped(pages):
    label = pages / "train" / "labels" / "train_0.txt"
    extra = "20 0.5 0.5 0.1 0.1\n\nnot a box\n"            # class 20 is not one of our rules
    label.write_text(label.read_text() + extra, encoding="utf-8")
    X, _ = load_split(pages, "train")
    assert len(X) == SPLIT_SIZES["train"] * N_RULES


def test_dataset_identity_reads_version_and_dvc_hash(pages):
    assert dataset_identity(pages) == {"dataset_version": "v2", "dvc_md5": "0123456789abcdef.dir"}


# ---------------- metrics ----------------
def test_scores_perfect_and_wrong_predictions():
    y = list(range(N_RULES)) * 2
    perfect = scores(y, y)
    assert perfect["macro_f1"] == 1.0 and perfect["accuracy"] == 1.0
    assert set(perfect["f1_per_rule"]) == set(CLASSES)
    wrong = scores(y, [(c + 1) % N_RULES for c in y])
    assert wrong["macro_f1"] == 0.0
    assert sum(map(sum, wrong["confusion_matrix"])) == len(y)


# ---------------- training ----------------
def test_training_picks_best_epoch_on_valid_and_scores_test(pages):
    result = train(pages, epochs=2, batch_size=8, log=lambda *_: None)
    assert 1 <= result["best_epoch"] <= 2
    assert len(result["history"]) == 2
    assert 0.0 <= result["test"]["macro_f1"] <= 1.0
    assert result["counts"] == {s: n * N_RULES for s, n in SPLIT_SIZES.items()}


def test_same_seed_gives_same_result(pages):
    a = train(pages, epochs=1, batch_size=8, seed=7, log=lambda *_: None)
    b = train(pages, epochs=1, batch_size=8, seed=7, log=lambda *_: None)
    assert a["history"] == b["history"]
    assert a["test"]["macro_f1"] == b["test"]["macro_f1"]


def test_empty_split_is_an_error(pages):
    for f in (pages / "test" / "labels").iterdir():
        f.write_text("", encoding="utf-8")                     # no boxes in test
    with pytest.raises(ValueError, match="empty split"):
        train(pages, epochs=1, log=lambda *_: None)


# ---------------- MLflow logging + registration ----------------
def test_run_logs_everything_and_registers_a_candidate(registry, pages, tmp_path):
    name = "tajweed-train-test"
    s = run(pages, epochs=2, batch_size=8, experiment=TEST_EXPERIMENT, register=True,
            fixed_detector=True, model_name=name, output_dir=tmp_path / "out")
    client = MlflowClient()
    r = client.get_run(s["run_id"])

    # what the brief requires on a training run
    assert r.data.tags["git_sha"] and r.data.tags["dataset_version"] == "v2"
    assert r.data.params["dvc_md5"] == "0123456789abcdef.dir"
    for p in ("arch", "epochs", "lr", "weight_decay", "batch_size", "seed"):
        assert p in r.data.params
    assert {"test_macro_f1", "test_accuracy", "best_epoch"} <= set(r.data.metrics)
    assert len(client.get_metric_history(s["run_id"], "valid_macro_f1")) == 2       # one point per epoch
    artifacts = {a.path for a in client.list_artifacts(s["run_id"])}
    expected = {"classifier.pth", "confusion_matrix.png", "classification_report.json", "metrics.json"}
    assert expected <= artifacts

    # a CANDIDATE: not approved, no alias moved
    v = client.get_model_version(name, s["registered_version"])
    assert v.tags["approved"] == "false"
    assert v.tags["training_run_id"] == s["run_id"]
    assert v.run_id == s["run_id"]                     # ONE run holds the metrics and the model
    assert v.aliases == []
    assert r.data.tags["registered_version"] == s["registered_version"]
    assert (tmp_path / "out" / "metrics.json").exists()


def test_registered_version_scores_like_the_trained_model(registry, pages, tmp_path):
    name = "tajweed-train-eval-test"
    s = run(pages, epochs=1, batch_size=8, experiment=TEST_EXPERIMENT, register=True,
            fixed_detector=True, model_name=name, output_dir=tmp_path / "out")
    model, config = load_registered_classifier(name, s["registered_version"])
    X, y = load_split(pages, "test")
    assert config["architecture"] == "net"
    assert evaluate_classifier(model, X, y)["macro_f1"] == pytest.approx(s["test_macro_f1"])


def test_one_run_per_training_when_registering(registry, pages, tmp_path):
    experiment_runs = lambda: MlflowClient().search_runs(  # noqa: E731
        [MlflowClient().get_experiment_by_name(TEST_EXPERIMENT).experiment_id])
    before = len(experiment_runs())
    run(pages, epochs=1, batch_size=8, experiment=TEST_EXPERIMENT, register=True,
        fixed_detector=True, model_name="tajweed-one-run-test", output_dir=tmp_path / "out")
    assert len(experiment_runs()) == before + 1          # no separate "register-net" run


def test_register_without_yolo_weights_is_refused(registry, pages, tmp_path):
    with pytest.raises(ValueError, match="yolo-weights"):
        run(pages, epochs=1, batch_size=8, experiment=TEST_EXPERIMENT, register=True,
            model_name="never", output_dir=Path(tmp_path) / "out")
