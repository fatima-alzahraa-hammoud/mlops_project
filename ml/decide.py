"""The two decisions of continuous training, as plain functions with no MLflow inside.

    should_retrain()         step 2 of CT: do we train a new candidate at all?
    promotion_decision()     step 3 of CT: does the candidate replace the champion?
    new_detector_decision()  step 3 when the candidate also brings a new YOLO detector

Keeping them "pure" (numbers in, decision out) means we can test every case in
milliseconds, and the CT workflow, the tests and the docs all use the same rule.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

PARAMS_PATH = Path(__file__).resolve().parent.parent / "params.yaml"
EPS = 1e-9  # so 0.905 - 0.900 counts as exactly 0.005 despite float rounding


@dataclass(frozen=True)
class Gates:
    metric: str = "macro_f1"
    higher_is_better: bool = True
    quality_floor: float = 0.90
    min_improvement: float = 0.005


@dataclass(frozen=True)
class DetectorGates:
    metric: str = "test_mAP50"
    quality_floor: float = 0.55


@dataclass(frozen=True)
class Decision:
    accept: bool      # promote (or: retrain)
    reason: str       # logged to MLflow and printed in the workflow summary


def load_gates(path: Path = PARAMS_PATH) -> Gates:
    with open(path, encoding="utf-8") as f:
        return Gates(**yaml.safe_load(f)["gates"])


def load_detector_config(path: Path = PARAMS_PATH) -> tuple[str, DetectorGates]:
    """The detector run to use ("" = keep the champion's) and the detector gate."""
    with open(path, encoding="utf-8") as f:
        cfg = dict(yaml.safe_load(f).get("detector") or {})
    run_id = str(cfg.pop("run_id", "") or "").strip()
    return run_id, DetectorGates(**cfg)


def _invalid(score) -> bool:
    return score is None or not isinstance(score, (int, float)) or math.isnan(score)


def _passes_floor(score: float, gates: Gates) -> bool:
    if gates.higher_is_better:
        return score >= gates.quality_floor - EPS
    return score <= gates.quality_floor + EPS   # for lower-is-better metrics the floor is a ceiling


def _improvement(candidate: float, champion: float, gates: Gates) -> float:
    return candidate - champion if gates.higher_is_better else champion - candidate


def promotion_decision(candidate_score, champion_score, gates: Gates) -> Decision:
    """Promote the candidate only if it passes the floor AND clearly beats the champion.

    champion_score is None when there is no champion yet (the first release):
    then only the floor applies.
    """
    m = gates.metric
    if _invalid(candidate_score):
        return Decision(False, f"candidate {m} is missing or not a number ({candidate_score!r})")
    if not _passes_floor(candidate_score, gates):
        return Decision(False, f"candidate {m}={candidate_score:.4f} fails the quality floor "
                               f"{gates.quality_floor:.4f}")
    if champion_score is None:
        return Decision(True, f"first release: candidate {m}={candidate_score:.4f} passes the floor")
    if _invalid(champion_score):
        return Decision(False, f"champion {m} could not be measured ({champion_score!r}); "
                               "refusing to promote automatically")
    gain = _improvement(candidate_score, champion_score, gates)
    if gain < gates.min_improvement - EPS:
        return Decision(False, f"candidate {m}={candidate_score:.4f} vs champion {champion_score:.4f}: "
                               f"improvement {gain:+.4f} < required {gates.min_improvement:.4f}")
    return Decision(True, f"candidate {m}={candidate_score:.4f} beats champion {champion_score:.4f} "
                          f"by {gain:+.4f}")


def new_detector_decision(detector_score, candidate_score, champion_score, gates: Gates,
                          detector_gates: DetectorGates) -> Decision:
    """A candidate that brings a NEW detector replaces the champion only if:

      1. the new detector passes its own floor (params.yaml detector.quality_floor), and
      2. the candidate's CNN passes the CNN floor and is not worse than the champion's by more
         than min_improvement (no regression; with no valid champion, only the floor).

    The new detector is not compared with the old one: the old detector was trained on the
    original export, which contains copies of test pages, so its test score is inflated
    (the same reason the first champion is not a valid reference).
    """
    dm, m = detector_gates.metric, gates.metric
    if _invalid(detector_score):
        return Decision(False, f"new detector {dm} is missing or not a number ({detector_score!r})")
    if detector_score < detector_gates.quality_floor - EPS:
        return Decision(False, f"new detector {dm}={detector_score:.4f} fails the detector floor "
                               f"{detector_gates.quality_floor:.4f}")
    cnn = promotion_decision(candidate_score, None, gates)          # CNN floor only
    if not cnn.accept:
        return cnn
    floor = detector_gates.quality_floor
    detector_ok = f"new detector {dm}={detector_score:.4f} passes its floor {floor:.4f}"
    if champion_score is None:
        return Decision(True, f"{detector_ok}; candidate {m}={candidate_score:.4f} passes the floor")
    if _invalid(champion_score):
        return Decision(False, f"champion {m} could not be measured ({champion_score!r}); "
                               "refusing to promote automatically")
    drop = -_improvement(candidate_score, champion_score, gates)
    if drop > gates.min_improvement + EPS:
        return Decision(False, f"{detector_ok}, but candidate {m}={candidate_score:.4f} is worse than "
                               f"champion {champion_score:.4f} by {drop:.4f} (> {gates.min_improvement:.4f})")
    return Decision(True, f"{detector_ok}; candidate {m}={candidate_score:.4f} vs champion "
                          f"{champion_score:.4f}: no regression")


def should_retrain(new_dataset_version: str, champion_dataset_version: str | None,
                   champion_score, gates: Gates, new_detector_run: str | None = None) -> Decision:
    """Train a candidate if there is no champion, the data is new, a new detector is configured,
    or the champion got worse."""
    if champion_dataset_version is None:
        return Decision(True, "no champion yet: train the baseline")
    if new_dataset_version != champion_dataset_version:
        return Decision(True, f"new dataset version {new_dataset_version} "
                              f"(champion was trained on {champion_dataset_version})")
    if new_detector_run:
        return Decision(True, f"new detector (run {new_detector_run[:8]}) configured in params.yaml: "
                              "train a candidate with it")
    if _invalid(champion_score):
        return Decision(True, f"champion {gates.metric} could not be measured: retrain")
    if not _passes_floor(champion_score, gates):
        return Decision(True, f"champion {gates.metric}={champion_score:.4f} dropped below the floor "
                              f"{gates.quality_floor:.4f}")
    return Decision(False, f"same dataset ({new_dataset_version}) and champion "
                           f"{gates.metric}={champion_score:.4f} still passes: no retraining")
