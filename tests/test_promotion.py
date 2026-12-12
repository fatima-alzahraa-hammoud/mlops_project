"""Test 3: the promotion rule, with candidates that pass and candidates that fail.

Gates (params.yaml): macro-F1, higher is better, floor 0.90, minimum improvement 0.005.
"""

import math

import pytest

from ml.decide import (
    DetectorGates,
    Gates,
    load_detector_config,
    load_gates,
    new_detector_decision,
    promotion_decision,
    should_retrain,
)

GATES = Gates(metric="macro_f1", higher_is_better=True, quality_floor=0.90, min_improvement=0.005)


def test_gates_in_params_yaml_are_the_documented_ones():
    # if someone edits params.yaml, this test makes the change visible in the PR
    assert load_gates() == GATES


# ---------- promotion: candidate vs champion ----------
@pytest.mark.parametrize("candidate, champion, promote, reason", [
    # candidates that PASS
    (0.950, 0.930, True, "beats champion"),            # clear improvement
    (0.935, 0.930, True, "beats champion"),            # exactly the minimum improvement (+0.005)
    (0.920, None, True, "first release"),              # no champion yet: only the floor applies
    (0.900, None, True, "first release"),              # exactly on the floor
    (0.910, 0.850, True, "beats champion"),            # champion was below the floor (it degraded)
    # candidates that FAIL
    (0.934, 0.930, False, "improvement"),              # better, but by less than 0.005
    (0.930, 0.930, False, "improvement"),              # equal: no reason to change
    (0.920, 0.940, False, "improvement"),              # worse than the champion
    (0.890, 0.800, False, "quality floor"),            # much better than champion, but below the floor
    (0.850, None, False, "quality floor"),             # first release below the floor
    (float("nan"), 0.930, False, "not a number"),      # broken evaluation
    (None, 0.930, False, "missing"),                   # evaluation did not run
    (0.950, float("nan"), False, "could not be measured"),  # champion broken: a human must decide
])
def test_promotion_decision(candidate, champion, promote, reason):
    decision = promotion_decision(candidate, champion, GATES)
    assert decision.accept is promote
    assert reason in decision.reason       # the reason is logged to MLflow, so it must be useful


def test_lower_is_better_metric_flips_the_rule():
    # e.g. an error rate: lower is better, the "floor" becomes a ceiling
    gates = Gates(metric="error_rate", higher_is_better=False, quality_floor=0.10, min_improvement=0.005)
    assert promotion_decision(0.05, 0.07, gates).accept is True        # lower error: promote
    assert promotion_decision(0.068, 0.07, gates).accept is False      # only 0.002 lower
    assert promotion_decision(0.12, None, gates).accept is False       # above the ceiling
    assert promotion_decision(0.08, 0.05, gates).accept is False       # worse


def test_reason_reports_the_numbers():
    d = promotion_decision(0.934, 0.930, GATES)
    assert "0.9340" in d.reason and "0.9300" in d.reason and "+0.0040" in d.reason


# ---------- retraining rule: do we train a candidate at all? ----------
@pytest.mark.parametrize("new_data, champion_data, champion_score, retrain, reason", [
    ("v1", None, None, True, "no champion"),               # first release
    ("v2", "v1", 0.93, True, "new dataset version"),       # new data arrived
    ("v1", "v1", 0.85, True, "dropped below the floor"),   # same data, champion got worse
    ("v1", "v1", math.nan, True, "could not be measured"),
    ("v1", "v1", 0.93, False, "no retraining"),            # nothing changed: skip
    ("v2", "v2", 0.90, False, "no retraining"),            # exactly on the floor is still fine
])
def test_should_retrain(new_data, champion_data, champion_score, retrain, reason):
    decision = should_retrain(new_data, champion_data, champion_score, GATES)
    assert decision.accept is retrain
    assert reason in decision.reason


# ---------- a new YOLO detector (params.yaml detector, ml/decide.py new_detector_decision) ----------
DETECTOR = DetectorGates(metric="test_mAP50", quality_floor=0.55)


def test_detector_gate_in_params_yaml_is_the_documented_one():
    run_id, gates = load_detector_config()
    assert gates == DETECTOR and isinstance(run_id, str)


@pytest.mark.parametrize("detector, candidate, champion, promote, reason", [
    (0.62, 0.935, 0.935, True, "no regression"),          # same CNN quality, good detector
    (0.62, 0.931, 0.935, True, "no regression"),          # CNN 0.004 lower: within the tolerance
    (0.55, 0.920, None, True, "passes the floor"),         # no valid champion: floors only
    (0.62, 0.928, 0.935, False, "worse than champion"),    # CNN 0.007 lower: regression
    (0.54, 0.950, 0.935, False, "detector floor"),         # detector below its floor
    (None, 0.950, 0.935, False, "missing"),                # detector score not logged
    (0.62, 0.890, 0.935, False, "quality floor"),          # CNN below its floor
])
def test_new_detector_decision(detector, candidate, champion, promote, reason):
    decision = new_detector_decision(detector, candidate, champion, GATES, DETECTOR)
    assert decision.accept is promote and reason in decision.reason


def test_a_new_detector_triggers_retraining_even_on_the_same_dataset():
    assert should_retrain("v2", "v2", 0.935, GATES).accept is False
    decision = should_retrain("v2", "v2", 0.935, GATES, new_detector_run="abcdef1234")
    assert decision.accept is True and "new detector" in decision.reason
