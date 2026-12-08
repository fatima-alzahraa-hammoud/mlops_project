"""Shared test fixtures.

CI must run the tests "using controlled fixtures or a test registry" (the brief).
So every test session builds its OWN MLflow registry in a temporary folder:

    sqlite file + artifact folder in tmp  ->  nothing touches DagsHub or mlflow.db
    test models = FixedBoxDetector + untrained CNN  ->  no YOLO weights, fast

The registry looks like production at the moment a candidate is waiting:
    version 1  (net)     alias "champion"
    version 2  (net_bn)  newer, NO alias
"""

import itertools
import os

import mlflow
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_service import ModelService
from helpers import TEST_EXPERIMENT, register_test_model

_counter = itertools.count(1)


@pytest.fixture(scope="session")
def registry(tmp_path_factory):
    """Point MLflow at a fresh temporary registry for the whole test session."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    old = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    # artifacts (the saved models) go to the temp folder too, not to ./mlruns
    mlflow.create_experiment(TEST_EXPERIMENT, artifact_location=(root / "artifacts").as_uri())
    yield uri
    if old is None:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    else:
        os.environ["MLFLOW_TRACKING_URI"] = old


@pytest.fixture(scope="session")
def shared_model(registry):
    """Read-only registry model: v1 = champion, v2 = newer candidate without alias."""
    name = "tajweed-test-shared"
    assert register_test_model(name, "net", alias="champion") == "1"
    assert register_test_model(name, "net_bn") == "2"
    return name


@pytest.fixture
def own_model(registry):
    """Same layout as shared_model, but a new name per test: the test may move or delete the alias."""
    name = f"tajweed-test-{next(_counter)}"
    register_test_model(name, "net", alias="champion")
    register_test_model(name, "net_bn")
    return name


@pytest.fixture
def make_client(monkeypatch):
    """Build the app around a given ModelService and open a TestClient (startup included)."""
    clients = []

    def _make(service, **env):
        for key, value in env.items():
            monkeypatch.setenv(key, str(value))
        client = TestClient(create_app(service, load_in_background=False))
        client.__enter__()          # runs the startup (lifespan): the model loads here
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(shared_model, make_client):
    """App serving the shared test registry, already loaded."""
    return make_client(ModelService(shared_model, "champion"), ADMIN_TOKEN="test-token")
