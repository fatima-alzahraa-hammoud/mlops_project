"""The two decisions of continuous training, as plain functions with no MLflow inside.

    should_retrain()       step 2 of CT: do we train a new candidate at all?
    promotion_decision()   step 3 of CT: does the candidate replace the champion?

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
class Decision:
    accept: bool      # promote (or: retrain)
    reason: str       # logged to MLflow and printed in the workflow summary


def load_gates(path: Path = PARAMS_PATH) -> Gates:
    with open(path, encoding="utf-8") as f:
        return Gates(**yaml.safe_load(f)["gates"])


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


def should_retrain(new_dataset_version: str, champion_dataset_version: str | None,
                   champion_score, gates: Gates) -> Decision:
    """Train a candidate if there is no champion, the data is new, or the champion got worse."""
    if champion_dataset_version is None:
        return Decision(True, "no champion yet: train the baseline")
    if new_dataset_version != champion_dataset_version:
        return Decision(True, f"new dataset version {new_dataset_version} "
                              f"(champion was trained on {champion_dataset_version})")
    if _invalid(champion_score):
        return Decision(True, f"champion {gates.metric} could not be measured: retrain")
    if not _passes_floor(champion_score, gates):
        return Decision(True, f"champion {gates.metric}={champion_score:.4f} dropped below the floor "
                              f"{gates.quality_floor:.4f}")
    return Decision(False, f"same dataset ({new_dataset_version}) and champion "
                           f"{gates.metric}={champion_score:.4f} still passes: no retraining")
