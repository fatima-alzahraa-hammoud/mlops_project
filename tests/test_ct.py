"""Tests for the continuous-training decision (ml/ct.py).

A mini dataset (random pages, 8 rule boxes each) and small test models (fake detector) in the
temporary registry of conftest.py. A tiny model cannot reach the real 0.90 floor on random
images, so each test sets the gates it needs (floor 0 = anything passes, floor 1.01 = nothing passes).
"""

import itertools

import pytest
from mlflow import MlflowClient

import ml.ct as ct
from helpers import TEST_EXPERIMENT
from ml.decide import DetectorGates, Gates
from ml.register_model import register_pipeline
from ml.validate_data import fingerprint_of_test_split
from test_data_validation import make_dataset

_names = itertools.count(1)


@pytest.fixture
def pages(tmp_path):
    root = make_dataset(tmp_path / "pages", version="v2")
    (tmp_path / "pages.dvc").write_text("outs:\n- md5: feedbeef.dir\n  path: pages\n", encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def no_detector_configured(monkeypatch):
    """Tests do not depend on params.yaml detector.run_id; the detector tests set their own."""
    monkeypatch.setattr(ct, "load_detector_config", lambda: ("", DetectorGates()))


@pytest.fixture
def name(registry):
    return f"tajweed-ct-test-{next(_names)}"


def set_gates(monkeypatch, floor, min_improvement=0.005):
    monkeypatch.setattr(ct, "load_gates", lambda: Gates("macro_f1", True, floor, min_improvement))


def run(pages, name, version="v2"):
    return ct.run_ct(pages, version, name=name, epochs=1, experiment=TEST_EXPERIMENT, fixed_detector=True,
                     validation_kwargs={"min_train_boxes": 1, "min_test_boxes": 1,
                                        "expected_fingerprint": fingerprint_of_test_split(pages)})


def champion_of(name):
    try:
        return str(MlflowClient().get_model_version_by_alias(name, "champion").version)
    except Exception:
        return None


def versions_of(name):
    return sorted(int(v.version) for v in MlflowClient().search_model_versions(f"name='{name}'"))


def add_champion(name, dataset_version):
    return register_pipeline(name, "net", test_model=True, dataset_version=dataset_version,
                             alias="champion", experiment=TEST_EXPERIMENT)


# ---------------- first release ----------------
def test_first_release_with_no_champion_promotes_a_candidate_that_passes(pages, name, monkeypatch):
    set_gates(monkeypatch, floor=0.0)
    report = run(pages, name)
    assert report["decision"] == "promoted" and report["promoted"] is True
    assert report["champion_before"] is None and "first release" in report["reason"]
    assert champion_of(name) == report["candidate_version"]
    v = MlflowClient().get_model_version(name, report["candidate_version"])
    assert v.tags["approved"] == "true" and v.tags["promotion_reason"]


def test_champion_from_an_unknown_dataset_is_not_a_valid_reference(pages, name, monkeypatch):
    # like the AIDE500 model (dataset "aide500-v27"): CT must behave as a first release
    old = add_champion(name, "aide500-v27")
    set_gates(monkeypatch, floor=0.0, min_improvement=10.0)    # vs a valid champion nothing could pass
    report = run(pages, name)
    assert report["champion_is_valid_reference"] is False
    assert "no valid champion" in report["retrain"]["reason"] and "aide500-v27" in report["retrain"]["reason"]
    assert report["decision"] == "promoted" and "first release" in report["reason"]
    assert champion_of(name) == report["candidate_version"] != old


# ---------------- retraining rule ----------------
def test_same_dataset_and_good_champion_means_no_retraining(pages, name, monkeypatch):
    add_champion(name, "v2")
    before = versions_of(name)
    set_gates(monkeypatch, floor=0.0)
    report = run(pages, name)
    assert report["decision"] == "kept" and report["retrain"]["accept"] is False
    assert versions_of(name) == before                          # nothing trained
    runs = MlflowClient().search_runs([MlflowClient().get_experiment_by_name(TEST_EXPERIMENT).experiment_id],
                                      filter_string="tags.purpose = 'ct-decision'")
    assert runs                                                  # the decision is still logged


def test_new_dataset_version_triggers_retraining_and_promotion(pages, name, monkeypatch):
    add_champion(name, "v1")
    set_gates(monkeypatch, floor=0.0, min_improvement=-1.0)     # any candidate beats it
    report = run(pages, name)
    assert report["retrain"]["accept"] is True and "new dataset version" in report["retrain"]["reason"]
    assert report["champion_is_valid_reference"] is True
    assert report["decision"] == "promoted" and champion_of(name) == report["candidate_version"]


# ---------------- champion kept ----------------
def test_candidate_below_the_floor_is_not_promoted(pages, name, monkeypatch):
    old = add_champion(name, "v1")
    set_gates(monkeypatch, floor=1.01)                          # nothing can pass
    report = run(pages, name)
    assert report["decision"] == "kept" and "quality floor" in report["reason"]
    assert champion_of(name) == old                             # champion unchanged
    candidate = MlflowClient().get_model_version(name, report["candidate_version"])
    assert candidate.tags["approved"] == "false"
    tags = MlflowClient().get_run(report["candidate_run_id"]).data.tags
    assert tags["ct_decision"] == "kept" and "quality floor" in tags["ct_reason"]


# ---------------- invalid data ----------------
def test_invalid_data_stops_before_any_change(pages, name, monkeypatch):
    old = add_champion(name, "v1")
    before = versions_of(name)
    set_gates(monkeypatch, floor=0.0)
    report = run(pages, name, version="v3")                     # the folder holds v2
    assert report["decision"] == "stopped" and report["validation"]["ok"] is False
    assert versions_of(name) == before and champion_of(name) == old


def test_the_test_model_has_no_detector_to_reuse(pages, name):
    v = add_champion(name, "v1")
    with pytest.raises(ValueError, match="no YOLO detector"):
        ct.detector_weights(name, v, pages.parent / "dl")


# ---------------- a new YOLO detector (params.yaml detector.run_id) ----------------
def detector_run(score):
    """A fake ml/train_yolo.py run: only its test_mAP50 matters to CT (the test model has a fake detector)."""
    import mlflow
    mlflow.set_experiment(TEST_EXPERIMENT)
    with mlflow.start_run(run_name="yolo-detector-test") as r:
        mlflow.set_tag("purpose", "detector-training")
        if score is not None:
            mlflow.log_metric("test_mAP50", score)
    return r.info.run_id


def use_detector(monkeypatch, run_id, floor=0.55):
    monkeypatch.setattr(ct, "load_detector_config", lambda: (run_id, DetectorGates("test_mAP50", floor)))


def test_new_detector_triggers_retraining_and_is_promoted_through_its_gate(pages, name, monkeypatch):
    old = add_champion(name, "v2")                               # same dataset: only the detector is new
    run_id = detector_run(0.62)
    use_detector(monkeypatch, run_id)
    set_gates(monkeypatch, floor=0.0, min_improvement=1.0)      # tiny CNNs: allow any CNN difference
    report = run(pages, name)
    assert report["new_detector"] is True and report["detector_score"] == pytest.approx(0.62)
    assert "new detector" in report["retrain"]["reason"]
    assert report["decision"] == "promoted" and "passes its floor" in report["reason"]
    assert champion_of(name) == report["candidate_version"] != old
    v = MlflowClient().get_model_version(name, report["candidate_version"])
    assert v.tags["detector_run_id"] == run_id                  # lineage: which detector it carries


def test_new_detector_below_its_floor_keeps_the_champion(pages, name, monkeypatch):
    old = add_champion(name, "v2")
    use_detector(monkeypatch, detector_run(0.40))
    set_gates(monkeypatch, floor=0.0, min_improvement=1.0)
    report = run(pages, name)
    assert report["decision"] == "kept" and "detector floor" in report["reason"]
    assert champion_of(name) == old


def test_detector_already_used_by_the_champion_is_not_new(pages, name, monkeypatch):
    old = add_champion(name, "v2")
    run_id = detector_run(0.62)
    MlflowClient().set_model_version_tag(name, old, "detector_run_id", run_id)
    use_detector(monkeypatch, run_id)
    set_gates(monkeypatch, floor=0.0)
    report = run(pages, name)
    assert report["new_detector"] is False and report["retrain"]["accept"] is False
    assert report["decision"] == "kept" and champion_of(name) == old
