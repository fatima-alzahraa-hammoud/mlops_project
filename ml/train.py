"""Train the CNN on a dataset version and log everything to MLflow (a candidate model).

    python ml/train.py --data data/pages --arch net --epochs 15
    python ml/train.py --data data/pages --arch net --register --yolo-weights <yolo .pt>

Steps:
  1. cut the patches of the 8 rules from data/pages (ml/patches.py), per split
  2. train with Adam + cross-entropy (the AIDE500 notebook's settings by default)
  3. after every epoch, score on VALID and keep the best epoch (valid macro-F1);
     the test split is never used while training: it stays held out
  4. score the best epoch on TEST with ml/evaluate.py (the same function used for the champion)
  5. log to MLflow (DagsHub when the MLFLOW_* variables are set, else ./mlflow.db):
       tags    git_sha, dataset_version, dvc_md5
       params  arch, epochs, lr, weight_decay, batch_size, seed, dataset_version, dvc_md5, patch counts
       metrics per epoch: train_loss, train_accuracy, valid_loss, valid_macro_f1, valid_accuracy
               final: best_epoch, test_macro_f1 (primary), test_accuracy, test_f1_<rule>
       files   classifier.pth, metrics.json, classification_report.json, confusion_matrix.png
  6. with --register: the model (YOLO + this CNN) is logged in the SAME run and registered as a
     new tajweed-pipeline version tagged approved=false.
     Training only makes a CANDIDATE: only the promotion step (CT) approves it and moves champion.

Writes <output-dir>/metrics.json (also read by the CT workflow).
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from mlflow import MlflowClient
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.evaluate import evaluate_classifier  # noqa: E402
from ml.patches import load_all  # noqa: E402
from ml.register_model import git_sha, register_pipeline  # noqa: E402
from tajweed.labels import CLASSES  # noqa: E402
from tajweed.model import build_model  # noqa: E402


def set_seed(seed: int) -> None:
    """Same random start for every run with the same seed (fair, repeatable comparisons)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dataset_identity(data: Path) -> dict:
    """The dataset version (dataset_info.json) and its DVC hash (the md5 in <data>.dvc)."""
    info = json.loads((data / "dataset_info.json").read_text(encoding="utf-8"))
    dvc_file = data.parent / (data.name + ".dvc")
    md5 = "unknown"
    if dvc_file.exists():
        for line in dvc_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("- md5:") or line.strip().startswith("md5:"):
                md5 = line.split("md5:")[1].strip()
                break
    return {"dataset_version": info.get("dataset_version", "unknown"), "dvc_md5": md5}


@torch.no_grad()
def mean_loss(model, X, y, criterion, batch_size=256) -> float:
    model.eval()
    total = sum(criterion(model(X[i:i + batch_size]), y[i:i + batch_size]).item() * len(y[i:i + batch_size])
                for i in range(0, len(X), batch_size))
    return total / max(len(X), 1)


def train(data: Path, arch: str = "net", epochs: int = 15, lr: float = 1e-3, weight_decay: float = 1e-4,
          batch_size: int = 128, seed: int = 42, log=print) -> dict:
    """Train and return {"model", "history", "best_epoch", "test", "counts"} (no MLflow here)."""
    set_seed(seed)
    splits = load_all(data)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = splits["train"], splits["valid"], splits["test"]
    if len(X_tr) == 0 or len(X_va) == 0 or len(X_te) == 0:
        raise ValueError(f"empty split in {data}: train {len(X_tr)}, valid {len(X_va)}, test {len(X_te)}")
    counts = {s: len(splits[s][1]) for s in splits}

    model = build_model(arch)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    history, best = [], {"macro_f1": -1.0}
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total_loss, correct = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
        valid = evaluate_classifier(model, X_va, y_va)
        row = {"epoch": epoch, "train_loss": total_loss / len(y_tr), "train_accuracy": correct / len(y_tr),
               "valid_loss": mean_loss(model, X_va, y_va, criterion),
               "valid_macro_f1": valid["macro_f1"], "valid_accuracy": valid["accuracy"]}
        history.append(row)
        if valid["macro_f1"] > best["macro_f1"]:          # best epoch chosen on VALID only
            best = {"macro_f1": valid["macro_f1"], "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        log(f"epoch {epoch:2d}/{epochs}  train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f}  "
            f"valid macro-F1 {row['valid_macro_f1']:.4f}  ({time.time() - start:.0f}s)")

    model.load_state_dict(best["state"])
    test = evaluate_classifier(model, X_te, y_te)            # the held-out score, once, at the end
    return {"model": model, "history": history, "best_epoch": best["epoch"], "test": test, "counts": counts}


def confusion_png(matrix, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", fontsize=8,
                    color="white" if v > max(map(max, matrix)) / 2 else "black")
    ax.set_xlabel("predicted rule")
    ax.set_ylabel("true rule")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(data: Path, arch="net", epochs=15, lr=1e-3, weight_decay=1e-4, batch_size=128, seed=42,
        experiment="tajweed-training", run_name=None, register=False, yolo_weights=None,
        model_name="tajweed-pipeline", output_dir: Path | None = None, fixed_detector=False) -> dict:
    """Train + log one MLflow run (+ register). Returns the metrics dict also written to metrics.json.

    fixed_detector=True registers the trained CNN with the fake test detector instead of YOLO
    (tests and CI smoke runs, where the YOLO weights are not available)."""
    if register and not (yolo_weights or fixed_detector):
        raise ValueError("--register needs --yolo-weights (the fixed YOLO detector)")
    identity = dataset_identity(data)
    mlflow.set_experiment(experiment)
    out = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="train_"))
    out.mkdir(parents=True, exist_ok=True)
    params = {"arch": arch, "epochs": epochs, "lr": lr, "weight_decay": weight_decay,
              "batch_size": batch_size, "seed": seed, **identity}

    with mlflow.start_run(run_name=run_name or f"{arch}-{identity['dataset_version']}") as active:
        mlflow.set_tags({"git_sha": git_sha(), "purpose": "training", **identity})
        result = train(data, arch, epochs, lr, weight_decay, batch_size, seed)
        mlflow.log_params({**params, **{f"n_{s}_patches": n for s, n in result["counts"].items()}})
        for row in result["history"]:
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
        test = result["test"]
        metrics = {"best_epoch": result["best_epoch"], "test_macro_f1": test["macro_f1"],
                   "test_accuracy": test["accuracy"],
                   **{f"test_f1_{rule}": f for rule, f in test["f1_per_rule"].items()}}
        mlflow.log_metrics(metrics)

        torch.save(result["model"].state_dict(), out / "classifier.pth")
        confusion_png(test["confusion_matrix"], out / "confusion_matrix.png",
                      f"{arch} on {identity['dataset_version']}: test macro-F1 {test['macro_f1']:.3f}")
        report = json.dumps(test["report"], indent=2)
        (out / "classification_report.json").write_text(report, encoding="utf-8")
        summary = {"run_id": active.info.run_id, **params, **metrics, "counts": result["counts"],
                   "confusion_matrix": test["confusion_matrix"], "registered_version": None}
        (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if register:                   # inside the training run: ONE run holds metrics AND model
            version = register_pipeline(model_name, arch, test_model=fixed_detector,
                                        yolo_path=str(yolo_weights) if yolo_weights else None,
                                        cnn_path=str(out / "classifier.pth"),
                                        dataset_version=identity["dataset_version"],
                                        experiment=experiment, approved=False)
            client = MlflowClient()
            for key, value in {"training_run_id": active.info.run_id, "dvc_md5": identity["dvc_md5"],
                               "test_macro_f1": f"{test['macro_f1']:.4f}"}.items():
                client.set_model_version_tag(model_name, version, key, value)
            mlflow.set_tag("registered_version", version)
            summary["registered_version"] = version
            (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name in ("classifier.pth", "confusion_matrix.png", "classification_report.json", "metrics.json"):
            mlflow.log_artifact(str(out / name))
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/pages"))
    p.add_argument("--arch", default="net", help="net (A0) or net_bn (A6)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--experiment", default="tajweed-training")
    p.add_argument("--run-name")
    p.add_argument("--register", action="store_true",
                   help="register as a tajweed-pipeline version (approved=false)")
    p.add_argument("--yolo-weights", help="YOLO detector weights for --register (local path)")
    p.add_argument("--name", default="tajweed-pipeline", help="registered model name")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/train"))
    args = p.parse_args(argv)

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    s = run(args.data, args.arch, args.epochs, args.lr, args.weight_decay, args.batch_size, args.seed,
            args.experiment, args.run_name, args.register, args.yolo_weights, args.name, args.output_dir)
    registered = s["registered_version"]
    print(f"\nrun {s['run_id']}: {s['arch']} on {s['dataset_version']} (DVC {s['dvc_md5'][:8]})  "
          f"best epoch {s['best_epoch']}  TEST macro-F1 {s['test_macro_f1']:.4f}  "
          f"accuracy {s['test_accuracy']:.4f}"
          + (f"  -> registered version {registered} (approved=false)" if registered else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
