"""Roll the champion back (or forward) to an earlier APPROVED model version.

    python ml/rollback.py --list                    # the approved versions, and which is champion
    python ml/rollback.py                           # back to the previous approved version
    python ml/rollback.py --to 5                    # to a chosen approved version (also "roll forward")

Only versions tagged approved=true (they passed the promotion gates) can become champion: a
rollback never puts an unapproved candidate in production. The alias is the only thing that
moves; the models themselves are never changed. Every rollback is recorded: tags on the target
version (rolled_back_from, rollback_reason) and a short "rollback" run in MLflow.

The GitHub workflow rollback.yml runs this, then reloads the live app and checks it serves the
restored version with a real prediction (see DEPLOYMENT.md).

Exit code 0 when the alias was moved (or --list), 1 when the request is refused.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "tajweed-pipeline"
CHAMPION = "champion"


class RollbackRefused(Exception):
    """The requested rollback is not allowed (nothing was changed)."""


def approved_versions(name: str = MODEL_NAME) -> list:
    """Approved versions, oldest first."""
    versions = MlflowClient().search_model_versions(f"name='{name}'")
    return sorted((v for v in versions if v.tags.get("approved") == "true"), key=lambda v: int(v.version))


def champion_version(name: str = MODEL_NAME) -> str | None:
    try:
        return str(MlflowClient().get_model_version_by_alias(name, CHAMPION).version)
    except MlflowException:
        return None


def choose_target(name: str, to: str | None) -> str:
    """The version to restore: the one asked for, or the newest approved version older than the champion."""
    current = champion_version(name)
    if current is None:
        raise RollbackRefused(f"{name} has no champion: nothing to roll back")
    if to is not None:
        try:
            target = MlflowClient().get_model_version(name, str(to))
        except MlflowException:
            raise RollbackRefused(f"version {to} of {name} does not exist") from None
        if str(target.version) == current:
            raise RollbackRefused(f"version {to} is already the champion")
        if target.tags.get("approved") != "true":
            raise RollbackRefused(f"version {to} is not approved (it did not pass the promotion gates): "
                                  "only approved versions can become champion")
        return str(target.version)
    older = [v for v in approved_versions(name) if int(v.version) < int(current)]
    if not older:
        raise RollbackRefused(f"no approved version older than the champion (version {current})")
    return str(older[-1].version)


def rollback(name: str = MODEL_NAME, to: str | None = None, reason: str = "manual rollback",
             experiment: str = "tajweed-rollbacks") -> dict:
    """Move champion to the target version and record it. Raises RollbackRefused (nothing changed)."""
    previous = champion_version(name)
    target = choose_target(name, to)
    client = MlflowClient()
    client.set_registered_model_alias(name, CHAMPION, target)
    client.set_model_version_tag(name, target, "rolled_back_from", previous)
    client.set_model_version_tag(name, target, "rollback_reason", reason)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"rollback-{previous}-to-{target}") as run:
        mlflow.set_tags({"purpose": "rollback", "model_name": name, "champion_before": previous,
                         "champion_after": target, "reason": reason})
    return {"model_name": name, "champion_before": previous, "champion_after": target,
            "reason": reason, "run_id": run.info.run_id}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", default=MODEL_NAME)
    p.add_argument("--to", help="version to restore (default: the previous approved version)")
    p.add_argument("--reason", default="manual rollback")
    p.add_argument("--list", action="store_true", help="only list the approved versions")
    p.add_argument("--report", type=Path, help="write the result as JSON here")
    args = p.parse_args(argv)

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    if args.list:
        current = champion_version(args.name)
        for v in approved_versions(args.name):
            mark = "  <- champion" if str(v.version) == current else ""
            print(f"version {v.version}: dataset {v.tags.get('dataset_version')}, "
                  f"test macro-F1 {v.tags.get('test_macro_f1', '-')}{mark}")
        return 0
    try:
        result = rollback(args.name, args.to, args.reason)
    except RollbackRefused as refused:
        print(f"ROLLBACK REFUSED: {refused} (nothing changed)")
        return 1
    before, after = result["champion_before"], result["champion_after"]
    print(f"champion moved: version {before} -> {after} ({args.reason})")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
