"""Score a CNN on the held-out test patches: the measure behind every promotion decision.

The champion and a candidate are always scored on the SAME test patches of the
dataset folder (the test split is identical in every dataset version), with the
same function, so their numbers are comparable.

Primary metric: macro-F1 (higher is better): the F1 of each of the 8 rules,
averaged so that every rule counts the same, rare or common.

    python ml/evaluate.py --data data/pages --cnn model.pth --arch net
    python ml/evaluate.py --data data/pages --model-version 3     # a registered tajweed-pipeline version
    python ml/evaluate.py --data data/pages --alias champion       # what CT step 2 needs

We score the classifier on patches, not the whole YOLO pipeline: the CNN is what
continuous training retrains; the YOLO detector stays fixed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
import torch
import yaml
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:                      # `python ml/evaluate.py` from the repo root
    sys.path.insert(0, str(REPO_ROOT))

from ml.patches import load_split  # noqa: E402
from tajweed.labels import CLASSES  # noqa: E402
from tajweed.model import build_model  # noqa: E402


@torch.no_grad()
def predict(model: torch.nn.Module, X: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()                                        # dropout off, BatchNorm in test mode
    return torch.cat([model(X[i:i + batch_size]).argmax(1) for i in range(0, len(X), batch_size)])


def scores(y_true, y_pred) -> dict:
    """All the metrics we log, from true and predicted class indices."""
    y_true, y_pred = list(map(int, y_true)), list(map(int, y_pred))
    labels = list(range(len(CLASSES)))
    per_rule = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_per_rule": {rule: float(f) for rule, f in zip(CLASSES, per_rule, strict=True)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                        zero_division=0, output_dict=True),
        "n": len(y_true),
    }


def evaluate_classifier(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor) -> dict:
    return scores(y, predict(model, X))


def load_state_dict_model(cnn_path: Path, architecture: str) -> torch.nn.Module:
    model = build_model(architecture)
    model.load_state_dict(torch.load(cnn_path, map_location="cpu"))
    return model


def resolve_version(name: str, version: str | None = None, alias: str | None = None) -> str:
    if alias:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    return str(version)


def load_registered_classifier(name: str, version: str) -> tuple[torch.nn.Module, dict]:
    """The CNN inside a registered tajweed-pipeline version, rebuilt from its own artifacts."""
    # through the registry (models:/), not runs:/<run>/model: with MLflow 3 the model's files
    # live with the logged model, and the runs:/ path fails on DagsHub's server
    root = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}"))
    # files are found by ROLE (as the app's pyfunc does): MLflow keeps the original file names,
    # e.g. version 1 holds "A0_baseline.pth", later versions "classifier.pth"
    mlmodel = yaml.safe_load((root / "MLmodel").read_text(encoding="utf-8"))
    files = {role: root / item["path"]
             for role, item in mlmodel["flavors"]["python_function"]["artifacts"].items()}
    config = json.loads(files["config"].read_text(encoding="utf-8"))
    return load_state_dict_model(files["classifier"], config["architecture"]), config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/pages"))
    p.add_argument("--split", default="test", choices=["test", "valid"])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--cnn", type=Path, help="a CNN state_dict (.pth)")
    src.add_argument("--model-version", help="a registered version of --name")
    src.add_argument("--alias", help="a registry alias of --name, e.g. champion")
    p.add_argument("--arch", default="net", help="architecture of --cnn (net or net_bn)")
    p.add_argument("--name", default="tajweed-pipeline", help="registered model name")
    p.add_argument("--output", type=Path, help="write the metrics as JSON here")
    args = p.parse_args(argv)

    if (args.model_version or args.alias) and not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    if args.cnn:
        model, source = load_state_dict_model(args.cnn, args.arch), {"cnn": str(args.cnn)}
    else:
        version = resolve_version(args.name, args.model_version, args.alias)
        model, config = load_registered_classifier(args.name, version)
        source = {"model_name": args.name, "model_version": version, "alias": args.alias,
                  "architecture": config["architecture"]}

    X, y = load_split(args.data, args.split)
    result = {**source, "split": args.split, **evaluate_classifier(model, X, y)}
    print(f"{args.split} macro-F1 {result['macro_f1']:.4f} | accuracy {result['accuracy']:.4f} | "
          f"{result['n']} patches | {source}")
    for rule, f in result["f1_per_rule"].items():
        print(f"  {rule:20s} F1 {f:.3f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
