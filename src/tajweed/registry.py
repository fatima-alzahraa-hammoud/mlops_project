"""Find and load the approved model from the MLflow Model Registry.

The brief asks: "Resolve the alias to a concrete version when the inference
process starts or refreshes its model."  So we do it in two steps:

    1. alias -> version   ("champion" -> "3"), asked once
    2. load   models:/<name>/3   (the number, never "@champion")

If we loaded "models:/<name>@champion" directly, the alias could move between
step 1 and the load, and we would report a version we did not load.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient


@dataclass
class LoadedModel:
    model: object                 # the mlflow.pyfunc model, ready to .predict()
    name: str                     # registered model name
    alias: str                    # the alias we resolved ("champion")
    version: str                  # the concrete version we loaded
    run_id: str                   # the MLflow run that produced it
    tags: dict = field(default_factory=dict)
    loaded_at: str = ""

    def info(self) -> dict:
        """What /model-info will show."""
        return {
            "model_name": self.name,
            "alias": self.alias,
            "model_version": self.version,
            "run_id": self.run_id,
            "tags": self.tags,
            "loaded_at": self.loaded_at,
        }


def resolve_alias(name: str, alias: str, client: MlflowClient | None = None):
    """alias -> ModelVersion. Raises an MlflowException if the alias does not exist."""
    client = client or MlflowClient()
    return client.get_model_version_by_alias(name, alias)


def load_by_alias(name: str, alias: str = "champion") -> LoadedModel:
    """Resolve the alias once, then load that exact version."""
    mv = resolve_alias(name, alias)
    model = mlflow.pyfunc.load_model(f"models:/{name}/{mv.version}")
    return LoadedModel(
        model=model,
        name=name,
        alias=alias,
        version=str(mv.version),
        run_id=mv.run_id,
        tags=dict(mv.tags),
        loaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
