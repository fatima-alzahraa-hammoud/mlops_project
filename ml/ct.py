"""Continuous training (CT): from a new dataset version to a promoted (or kept) champion.

    python ml/ct.py --data data/pages --dataset-version v2 [--epochs 15] [--report reports/ct.json]

The steps of the brief (the GitHub workflow ct.yml fetches the data first, and reloads and
checks the live app after):

  1. Validate the release      ml/validate_data.py; any error stops here, nothing is changed
  2. Evaluate the champion     score it on the held-out test patches (ml/evaluate.py) and
                               decide whether to train (ml/decide.py should_retrain):
                               new dataset version, champion below the floor, or no valid champion
  3. Train and compare         ml/train.py on the selected training split (registered as a
                               candidate, approved=false), then ml/decide.py promotion_decision:
                               quality floor 0.90 and +0.005 over the champion (params.yaml)
  4. Promote                   candidate tagged approved=true and alias "champion" moved to it;
                               when it fails, the champion is kept and the reason is logged

A champion is a VALID reference only if it was trained on one of our DVC dataset versions
(model version tag dataset_version = v1, v2, ...). The first champion (the AIDE500 model,
dataset "aide500-v27") was trained on data that contains copies of test images, so its test
score is inflated: against it, CT behaves as a first release (only the floor applies).
See ml/README_experiments.md.

The YOLO detector is not retrained here (it needs a GPU): it comes from the MLflow run named in
params.yaml (detector.run_id, trained by ml/train_yolo.py), or from the champion when that is
empty. When the configured detector is not the champion's (version tag detector_run_id), CT
trains a candidate with it, and new_detector_decision applies: the detector floor, the CNN floor,
and no CNN regression against the champion.

Every decision is written to the report (JSON) and to MLflow (tags of the candidate's run,
or a short "ct-decision" run when nothing is trained). Exit code: 0 when the run completed
(promoted, kept, or no retraining needed), 1 when the data is invalid.
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.decide import (  # noqa: E402
    load_detector_config,
    load_gates,
    new_detector_decision,
    promotion_decision,
    should_retrain,
)
from ml.evaluate import evaluate_classifier, load_registered_classifier  # noqa: E402
from ml.patches import load_split  # noqa: E402
from ml.train import run as train_run  # noqa: E402
from ml.validate_data import load_data_params, summary, validate  # noqa: E402

MODEL_NAME = "tajweed-pipeline"
CHAMPION = "champion"
OUR_DATASET = re.compile(r"^v\d+$")      # our DVC dataset versions: v1, v2, ...
DETECTOR_WEIGHTS = "weights/best.pt"      # where ml/train_yolo.py logs the detector in its run


# ---------------------------------------------------------------- registry helpers
def current_champion(name: str = MODEL_NAME):
    """The champion's model version, or None if the alias does not exist yet."""
    try:
        return MlflowClient().get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        return None


def is_valid_reference(version) -> bool:
    """A champion can be compared with only if it was trained on one of our dataset versions."""
    return version is not None and bool(OUR_DATASET.match(version.tags.get("dataset_version", "")))


def detector_weights(name: str, version: str, dst: Path) -> Path:
    """The fixed YOLO detector of a registered version (CT retrains only the CNN)."""
    import yaml
    uri = f"models:/{name}/{version}"
    root = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dst)))
    mlmodel = yaml.safe_load((root / "MLmodel").read_text(encoding="utf-8"))
    roles = mlmodel["flavors"]["python_function"]["artifacts"]
    if "detector" not in roles:
        raise ValueError(f"version {version} has no YOLO detector (a test model?)")
    return root / roles["detector"]["path"]


def detector_from_run(run_id: str, dst: Path) -> Path:
    """The YOLO weights logged by ml/train_yolo.py in that run."""
    return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=DETECTOR_WEIGHTS,
                                                    dst_path=str(dst)))


def detector_score(run_id: str, metric: str):
    """The detector's quality metric, as logged in its training run (None if missing)."""
    return MlflowClient().get_run(run_id).data.metrics.get(metric)


def promote(name: str, version: str, reason: str) -> None:
    client = MlflowClient()
    client.set_model_version_tag(name, version, "approved", "true")
    client.set_model_version_tag(name, version, "promotion_reason", reason)
    client.set_registered_model_alias(name, CHAMPION, version)


# ---------------------------------------------------------------- the CT run
def run_ct(data: Path, dataset_version: str, *, name: str = MODEL_NAME, epochs: int = 15,
           arch: str = "net", experiment: str = "tajweed-training", yolo_weights: str | None = None,
           fixed_detector: bool = False, validation_kwargs: dict | None = None) -> dict:
    """One CT run. Returns the report (also the source of the MLflow decision tags)."""
    report: dict = {"dataset_version": dataset_version, "model_name": name, "promoted": False}

    # 1. validate the release: a failure stops before any registry change
    params = load_data_params()
    vkw = validation_kwargs or {"min_train_boxes": params.get("min_train_boxes_per_rule", 50),
                                "min_test_boxes": params.get("min_test_boxes_per_rule", 10),
                                "expected_fingerprint": params.get("test_fingerprint")}
    validation = validate(data, dataset_version, **vkw)
    print(summary(validation))
    report["validation"] = {"ok": validation["ok"], "errors": validation["errors"]}
    if not validation["ok"]:
        report.update(step="validate", decision="stopped", champion_after=None,
                      reason=f"data validation failed ({len(validation['errors'])} errors): nothing changed")
        return report

    # 2. evaluate the champion and decide whether to train
    gates = load_gates()
    champion = current_champion(name)
    report["champion_before"] = str(champion.version) if champion else None
    valid_ref = is_valid_reference(champion)
    champion_score = None
    if champion is not None:
        model, _ = load_registered_classifier(name, champion.version)
        X, y = load_split(data, "test")
        champion_score = evaluate_classifier(model, X, y)["macro_f1"]
        report["champion_score"] = champion_score
        print(f"champion: version {champion.version} (dataset {champion.tags.get('dataset_version')}), "
              f"test macro-F1 {champion_score:.4f}" + ("" if valid_ref else
              " -> NOT a valid reference (not trained on one of our dataset versions): first release"))
    report["champion_is_valid_reference"] = valid_ref

    # which detector: the one configured in params.yaml, else the champion's
    detector_run, detector_gates = load_detector_config()
    champion_detector = champion.tags.get("detector_run_id") if champion is not None else None
    new_detector = bool(detector_run) and detector_run != champion_detector
    det_score = detector_score(detector_run, detector_gates.metric) if detector_run else None
    report.update(detector_run_id=detector_run or champion_detector, new_detector=new_detector,
                  detector_score=det_score)
    if detector_run:
        print(f"detector: run {detector_run} ({detector_gates.metric} {det_score}), "
              + ("NEW (the champion uses another one)" if new_detector else "same as the champion"))

    retrain = should_retrain(dataset_version, champion.tags.get("dataset_version") if valid_ref else None,
                             champion_score if valid_ref else None, gates,
                             new_detector_run=detector_run if new_detector else None)
    if champion is not None and not valid_ref:      # say what really happened, not "no champion yet"
        trained_on = champion.tags.get("dataset_version")
        reason = (f"no valid champion (version {champion.version} was trained on {trained_on!r}, "
                  "not one of our dataset versions): first release, train the baseline")
        retrain = type(retrain)(retrain.accept, reason)
    report["retrain"] = {"accept": retrain.accept, "reason": retrain.reason}
    print(f"retrain? {retrain.accept}: {retrain.reason}")
    if not retrain.accept:
        report.update(step="decide", decision="kept", reason=retrain.reason,
                      champion_after=report["champion_before"])
        log_decision_only(experiment, report)
        return report

    # 3. train a candidate on this dataset version and compare on the same test patches
    if not (yolo_weights or fixed_detector):
        if champion is None:
            raise ValueError("no champion to take the YOLO detector from: pass --yolo-weights")
        dst = Path(tempfile.mkdtemp(prefix="yolo_"))
        yolo_weights = str(detector_from_run(detector_run, dst) if detector_run
                           else detector_weights(name, champion.version, dst))
    out = Path(tempfile.mkdtemp(prefix="ct_train_"))
    summary_ = train_run(data, arch=arch, epochs=epochs, experiment=experiment,
                         run_name=f"ct-{arch}-{dataset_version}", register=True,
                         yolo_weights=yolo_weights, fixed_detector=fixed_detector,
                         model_name=name, output_dir=out)
    candidate = str(summary_["registered_version"])
    if report["detector_run_id"]:        # lineage: which detector run this version carries
        MlflowClient().set_model_version_tag(name, candidate, "detector_run_id", report["detector_run_id"])
    report.update(candidate_version=candidate, candidate_score=summary_["test_macro_f1"],
                  candidate_run_id=summary_["run_id"])
    if new_detector:
        decision = new_detector_decision(det_score, summary_["test_macro_f1"],
                                         champion_score if valid_ref else None, gates, detector_gates)
    else:
        decision = promotion_decision(summary_["test_macro_f1"], champion_score if valid_ref else None, gates)
    report["promotion"] = {"accept": decision.accept, "reason": decision.reason}
    print(f"promote? {decision.accept}: {decision.reason}")

    # 4. promote, or keep the champion and say why
    if decision.accept:
        promote(name, candidate, decision.reason)
        report.update(step="promote", decision="promoted", promoted=True, reason=decision.reason,
                      champion_after=candidate)
    else:
        report.update(step="compare", decision="kept", reason=decision.reason,
                      champion_after=report["champion_before"])
    client = MlflowClient()
    for key in ("decision", "reason", "champion_before", "champion_after"):
        client.set_tag(summary_["run_id"], f"ct_{key}", str(report.get(key)))
    client.set_tag(summary_["run_id"], "ct_champion_score", str(champion_score))
    return report


def log_decision_only(experiment: str, report: dict) -> None:
    """When no model is trained, the decision is still recorded in MLflow."""
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"ct-decision-{report['dataset_version']}"):
        mlflow.set_tags({f"ct_{k}": str(report.get(k)) for k in ("decision", "reason", "champion_before")}
                        | {"purpose": "ct-decision", "dataset_version": report["dataset_version"]})
        if report.get("champion_score") is not None:
            mlflow.log_metric("champion_test_macro_f1", report["champion_score"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/pages"))
    p.add_argument("--dataset-version", required=True, help="the DVC dataset version in --data, e.g. v2")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--arch", default="net")
    p.add_argument("--name", default=MODEL_NAME, help="registered model name (a staging name for demos)")
    p.add_argument("--experiment", default="tajweed-training")
    p.add_argument("--yolo-weights", help="YOLO weights; default: the champion's detector")
    p.add_argument("--report", type=Path, default=Path("reports/ct.json"))
    args = p.parse_args(argv)

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    report = run_ct(args.data, args.dataset_version, name=args.name, epochs=args.epochs, arch=args.arch,
                    experiment=args.experiment, yolo_weights=args.yolo_weights)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nCT decision: {report['decision'].upper()} - {report['reason']}")
    after = report.get("champion_after") or report.get("champion_before") or "unchanged"
    print(f"champion: before {report.get('champion_before')}, after {after}")
    return 1 if report["decision"] == "stopped" else 0


if __name__ == "__main__":
    sys.exit(main())
