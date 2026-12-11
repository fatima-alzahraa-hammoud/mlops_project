"""Log YOLO + CNN as one MLflow model, register it, and (optionally) set an alias.

Examples (from the repo root, with PYTHONPATH=src):

  # the real model, made champion
  python ml/register_model.py --yolo <yolo.pt> --cnn <A0_baseline.pth> --arch net \
      --dataset-version aide500-v27 --alias champion

  # a tiny test model (fake detector, random CNN) for tests and CI smoke tests
  python ml/register_model.py --test-model --name tajweed-pipeline-test --alias champion

Where it goes is decided by the MLFLOW_TRACKING_URI environment variable:
  not set                 -> sqlite:///mlflow.db (local file, for learning and tests)
  https://dagshub.com/... -> the shared team registry (later)
"""

import argparse
import json
import os
import subprocess
import tempfile
from contextlib import nullcontext

import mlflow
import torch
from mlflow import MlflowClient
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from tajweed.labels import CLASSES
from tajweed.model import build_model
from tajweed.pyfunc import TajweedPyfunc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = os.path.join(REPO_ROOT, "src", "tajweed")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "no-commit-yet"


def register_pipeline(name: str, architecture: str = "net", *, test_model: bool = False,
                      yolo_path: str | None = None, cnn_path: str | None = None,
                      dataset_version: str = "unknown", alias: str | None = None,
                      experiment: str = "tajweed-registration", approved: bool = True) -> str:
    """Log + register one pipeline version and return its version number (as text).

    If an MLflow run is already open (e.g. the training run of ml/train.py), the model is
    logged INTO that run: one run then holds the training metrics AND the model. Otherwise
    a separate "register-<arch>" run is opened. The tests call this function directly to
    build their own small test registry.
    """
    inside_run = mlflow.active_run() is not None
    if not inside_run:
        mlflow.set_experiment(experiment)

    tmp = tempfile.mkdtemp()
    config = {"architecture": architecture, "classes": CLASSES,
              "detector": "fixed" if test_model else "yolo",
              "yolo_conf": 0.25, "yolo_max_boxes": 100}
    config_path = os.path.join(tmp, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    if test_model:
        # fake detector (no YOLO weights needed); the CNN is the given one, or an untrained one
        if not cnn_path:
            torch.manual_seed(0)
            cnn_path = os.path.join(tmp, "classifier.pth")
            torch.save(build_model(architecture).state_dict(), cnn_path)
        artifacts = {"config": config_path, "classifier": cnn_path}
    else:
        if not (yolo_path and cnn_path):
            raise ValueError("yolo_path and cnn_path are required (or use test_model=True)")
        artifacts = {"config": config_path, "classifier": cnn_path, "detector": yolo_path}

    # what the model accepts: a table with one column "image" of raw bytes
    signature = ModelSignature(inputs=Schema([ColSpec("binary", "image")]))

    run = nullcontext() if inside_run else mlflow.start_run(run_name=f"register-{architecture}")
    with run:
        if inside_run:                         # the open run already has its own params and tags
            mlflow.log_params({"detector": config["detector"], "yolo_conf": config["yolo_conf"]})
        else:
            mlflow.log_params({"architecture": architecture, "detector": config["detector"],
                               "dataset_version": dataset_version, "yolo_conf": config["yolo_conf"]})
            mlflow.set_tags({"git_sha": git_sha(), "purpose": "test" if test_model else "serving"})
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=TajweedPyfunc(),
            artifacts=artifacts,
            code_paths=[PACKAGE_DIR],          # ship our package inside the model
            signature=signature,
            pip_requirements=["torch", "torchvision", "ultralytics", "pillow", "pandas", "mlflow"],
            registered_model_name=name,        # creates the next version (1, 2, 3, ...)
        )

    version = str(info.registered_model_version)
    client = MlflowClient()
    for key, value in {"architecture": architecture, "dataset_version": dataset_version,
                       "git_sha": git_sha(), "approved": str(approved).lower()}.items():
        client.set_model_version_tag(name, version, key, value)
    if alias:
        client.set_registered_model_alias(name, alias, version)
    return version


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="tajweed-pipeline", help="registered model name")
    p.add_argument("--yolo", help="YOLO weights (.pt)")
    p.add_argument("--cnn", help="CNN state_dict (.pth)")
    p.add_argument("--arch", default="net", help="net or net_bn")
    p.add_argument("--dataset-version", default="unknown")
    p.add_argument("--alias", help="set this alias on the new version, e.g. champion")
    p.add_argument("--experiment", default="tajweed-registration")
    p.add_argument("--test-model", action="store_true",
                   help="fake detector + untrained CNN (no weights needed)")
    args = p.parse_args()
    if not args.test_model and not (args.yolo and args.cnn):
        p.error("--yolo and --cnn are required (or use --test-model)")

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")

    version = register_pipeline(args.name, args.arch, test_model=args.test_model,
                                yolo_path=args.yolo, cnn_path=args.cnn,
                                dataset_version=args.dataset_version, alias=args.alias,
                                experiment=args.experiment)
    print(f"Registered {args.name} version {version}"
          + (f", alias '{args.alias}' -> {version}" if args.alias else ", no alias"))


if __name__ == "__main__":
    main()
