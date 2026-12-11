"""Train the YOLO rule detector on a dataset version and log it as ONE MLflow run.

    python ml/train_yolo.py --data data/pages --device 0              # the real run (GPU, ~1.5 h)
    python ml/train_yolo.py --data data/pages --device 0 --epochs 1   # a quick check

The detector finds WHERE the rules are (one class, "rule"); the CNN names them. It is trained
once on a GPU (GitHub runners only have a CPU), so continuous training does not retrain it: CT
takes the detector from the run named in params.yaml (detector.run_id) and only retrains the CNN.

Same recipe as the AIDE500 detector, so that only the data changes: YOLO11s from the COCO
weights, 50 epochs, 640 px, batch 4, AdamW lr 0.002, seed 0, one class, only the boxes of our
8 rules, and no left-right flips (Arabic is written right to left: a flipped word is not a word).

Steps:
  1. train on TRAIN; after every epoch Ultralytics scores VALID and keeps the best epoch
     (best.pt, highest mAP50-95 on valid). TEST is never used while training.
  2. score best.pt ONCE on TEST (the same held-out pages as the CNN)
  3. log to MLflow (DagsHub when the MLFLOW_* variables are set, else ./mlflow.db):
       tags    purpose=detector-training, git_sha, dataset_version, dvc_md5
       params  the recipe above, image counts
       metrics per epoch: train/valid losses, valid precision, recall, mAP50, mAP50-95
               final: best_epoch, best_valid_* and test_* (precision, recall, mAP50, mAP50_95)
       files   weights/best.pt, results.csv, training plots, metrics.json
The run id printed at the end is what goes into params.yaml (detector.run_id).
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import mlflow
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ml.register_model import git_sha  # noqa: E402
from ml.train import dataset_identity  # noqa: E402
from tajweed.labels import DATASET_RULE_NAMES  # noqa: E402

# The AIDE500 recipe (read from the old detector's checkpoint); only the data changes.
RECIPE = {
    "model": "yolo11s.pt", "epochs": 50, "imgsz": 640, "batch": 4, "optimizer": "AdamW",
    "lr0": 0.002, "warmup_bias_lr": 0.0, "seed": 0, "deterministic": True, "single_cls": True,
    "fliplr": 0.0, "iou": 0.7, "workers": 2,
}
WEIGHTS_ARTIFACT = "weights/best.pt"       # where CT downloads the detector from

# Ultralytics column -> MLflow metric name (MLflow names cannot contain "(" or ")")
EPOCH_COLUMNS = {
    "train/box_loss": "train_box_loss", "train/cls_loss": "train_cls_loss",
    "train/dfl_loss": "train_dfl_loss",
    "val/box_loss": "valid_box_loss", "val/cls_loss": "valid_cls_loss", "val/dfl_loss": "valid_dfl_loss",
    "metrics/precision(B)": "valid_precision", "metrics/recall(B)": "valid_recall",
    "metrics/mAP50(B)": "valid_mAP50", "metrics/mAP50-95(B)": "valid_mAP50_95",
}


def rule_class_ids(data_yaml: Path) -> list[int]:
    """The dataset class ids of our 8 rules (the other 27 classes are not detected)."""
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    missing = [r for r in DATASET_RULE_NAMES if r not in names]
    if missing:
        raise ValueError(f"{data_yaml} has no class {missing}")
    return [names.index(r) for r in DATASET_RULE_NAMES]


def absolute_data_yaml(data: Path, dst: Path) -> Path:
    """data.yaml with an absolute path (Ultralytics resolves "path: ." against its own folder)."""
    cfg = yaml.safe_load((data / "data.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(data.resolve())
    out = dst / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def read_epochs(results_csv: Path) -> list[dict]:
    """Ultralytics' results.csv as one dict per epoch, with MLflow-safe names."""
    with open(results_csv, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    epochs = []
    for row in rows:
        e = {"epoch": int(float(row["epoch"]))}
        e.update({new: float(row[old]) for old, new in EPOCH_COLUMNS.items() if row.get(old, "") != ""})
        epochs.append(e)
    return epochs


def best_epoch(epochs: list[dict]) -> dict:
    """The epoch Ultralytics keeps as best.pt: highest mAP50-95 on valid."""
    return max(epochs, key=lambda e: e.get("valid_mAP50_95", float("-inf")))


def box_metrics(result, prefix: str) -> dict:
    """precision, recall, mAP50, mAP50-95 of an Ultralytics validation result."""
    box = result.box
    return {f"{prefix}_precision": float(box.mp), f"{prefix}_recall": float(box.mr),
            f"{prefix}_mAP50": float(box.map50), f"{prefix}_mAP50_95": float(box.map)}


def count_images(data: Path, split: str) -> int:
    folder = data / split / "images"
    return sum(1 for f in folder.iterdir() if f.is_file()) if folder.exists() else 0


def log_run(save_dir: Path, test: dict, *, data: Path, recipe: dict, classes: list[int],
            experiment: str, run_name: str) -> dict:
    """Log one finished training (an Ultralytics save_dir + the test scores) as one MLflow run."""
    epochs = read_epochs(save_dir / "results.csv")
    best = best_epoch(epochs)
    identity = dataset_identity(data)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"purpose": "detector-training", "git_sha": git_sha(), "model_type": "yolo-detector",
                         **identity})
        mlflow.log_params({**{k: v for k, v in recipe.items() if k != "workers"},
                           "classes": ",".join(map(str, classes)), "rules": ",".join(DATASET_RULE_NAMES),
                           **identity, **{f"n_{s}_images": count_images(data, s)
                                          for s in ("train", "valid", "test")}})
        for e in epochs:
            mlflow.log_metrics({k: v for k, v in e.items() if k != "epoch"}, step=e["epoch"])
        final = {"best_epoch": best["epoch"],
                 **{f"best_{k}": v for k, v in best.items() if k.startswith("valid_") and "loss" not in k},
                 **test}
        mlflow.log_metrics(final)
        summary = {"run_id": run.info.run_id, **identity, **final}
        (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(save_dir / "weights" / "best.pt"), artifact_path="weights")
        for name in ("results.csv", "results.png", "args.yaml", "metrics.json", "BoxPR_curve.png",
                     "BoxF1_curve.png", "confusion_matrix.png", "val_batch0_pred.jpg"):
            if (save_dir / name).exists():
                mlflow.log_artifact(str(save_dir / name))
    return summary


def train_and_log(data: Path, *, epochs: int, device: str, experiment: str, run_name: str,
                  output_dir: Path) -> dict:
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})     # we log ourselves: one run, our names, our tags
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = rule_class_ids(data / "data.yaml")
    data_yaml = absolute_data_yaml(data, output_dir)
    recipe = {**RECIPE, "epochs": epochs}
    model = YOLO(recipe["model"])
    model.train(data=str(data_yaml), classes=classes, device=device, project=str(output_dir), name="train",
                exist_ok=True, plots=True, **{k: v for k, v in recipe.items() if k != "model"})
    save_dir = output_dir / "train"
    best = YOLO(str(save_dir / "weights" / "best.pt"))
    common = dict(data=str(data_yaml), classes=classes, single_cls=True, imgsz=recipe["imgsz"],
                  batch=recipe["batch"], device=device, plots=False, project=str(output_dir), exist_ok=True)
    test = box_metrics(best.val(split="test", name="test", **common), "test")
    return log_run(save_dir, test, data=data, recipe=recipe, classes=classes,
                   experiment=experiment, run_name=run_name)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/pages"))
    p.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    p.add_argument("--device", default="0", help='"0" = the first GPU, "cpu" = no GPU (very slow)')
    p.add_argument("--experiment", default="tajweed-detector")
    p.add_argument("--run-name", default=None, help="default: yolo-detector-<dataset version>")
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args(argv)

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    version = dataset_identity(args.data)["dataset_version"]
    out = args.output_dir or Path(tempfile.mkdtemp(prefix="yolo_train_"))
    s = train_and_log(args.data, epochs=args.epochs, device=args.device, experiment=args.experiment,
                      run_name=args.run_name or f"yolo-detector-{version}", output_dir=out)
    print(f"\nrun {s['run_id']}: YOLO detector on {s['dataset_version']} (DVC {s['dvc_md5'][:8]}), "
          f"best epoch {s['best_epoch']}")
    print(f"  valid mAP50 {s['best_valid_mAP50']:.4f} | TEST mAP50 {s['test_mAP50']:.4f}, "
          f"mAP50-95 {s['test_mAP50_95']:.4f}, precision {s['test_precision']:.4f}, "
          f"recall {s['test_recall']:.4f}")
    print(f"  files in {out / 'train'}")
    print(f"\nTo use it: set detector.run_id: {s['run_id']} in params.yaml (reviewed PR), then run CT.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
