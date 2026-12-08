"""Test 2: the app loads the APPROVED model and only says ready when it can predict.

Registry layout in every test: v1 = "champion", v2 = newer, no alias.
"""

import threading
import time

from fastapi.testclient import TestClient
from mlflow import MlflowClient

from app.main import create_app
from app.model_service import ModelService
from helpers import image_bytes, register_test_model, upload
from tajweed.registry import load_by_alias

AUTH = {"Authorization": "Bearer test-token"}


# ---------- loading the approved version when a newer candidate exists ----------
def test_loader_resolves_alias_not_latest(shared_model):
    loaded = load_by_alias(shared_model, "champion")
    assert loaded.version == "1"                       # v2 is newer, but not approved
    assert loaded.tags["architecture"] == "net"
    assert loaded.tags["approved"] == "true"


def test_app_reports_the_loaded_version_everywhere(client):
    assert client.get("/ready").json()["model_version"] == "1"
    info = client.get("/model-info").json()
    assert info["model_version"] == "1" and info["alias"] == "champion"
    assert info["run_id"]                              # traceable to an MLflow run
    assert upload(client, image_bytes()).json()["model_version"] == "1"


# ---------- readiness ----------
def test_ready_is_503_while_loading_then_200(own_model):
    # the model load is held back on purpose, so we can query the app while it loads
    release = threading.Event()

    def slow_loader(name, alias):
        release.wait(timeout=30)
        return load_by_alias(name, alias)

    app = create_app(ModelService(own_model, "champion", loader=slow_loader), load_in_background=True)
    with TestClient(app) as client:
        r = client.get("/ready")
        assert r.status_code == 503 and r.json()["status"] == "loading"
        assert client.get("/health").status_code == 200       # alive, but not ready
        assert upload(client, image_bytes()).status_code == 503
        assert client.get("/model-info").status_code == 503
        release.set()
        for _ in range(120):                                   # wait up to 60 s
            if client.get("/ready").status_code == 200:
                break
            time.sleep(0.5)
        assert client.get("/ready").json()["model_version"] == "1"


def test_no_champion_alias_means_not_ready(registry, make_client):
    name = "tajweed-test-no-alias"
    register_test_model(name, "net")              # registered, but never approved as champion
    client = make_client(ModelService(name, "champion"))
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["status"] == "failed" and "champion" in r.json()["error"]
    assert upload(client, image_bytes()).status_code == 503


def test_unknown_model_name_means_not_ready(registry, make_client):
    client = make_client(ModelService("no-such-model", "champion"))
    assert client.get("/ready").status_code == 503


def test_failed_warm_up_means_not_ready(own_model, make_client):
    class BrokenModel:
        def predict(self, _):
            raise RuntimeError("weights are corrupt")

    def broken_loader(name, alias):
        loaded = load_by_alias(name, alias)
        loaded.model = BrokenModel()
        return loaded

    client = make_client(ModelService(own_model, "champion", loader=broken_loader))
    r = client.get("/ready")
    assert r.status_code == 503 and "weights are corrupt" in r.json()["error"]


# ---------- refresh: promotion, failed reload, rollback ----------
def test_reload_follows_the_alias(own_model, make_client):
    client = make_client(ModelService(own_model, "champion"), ADMIN_TOKEN="test-token")
    mlflow_client = MlflowClient()

    mlflow_client.set_registered_model_alias(own_model, "champion", "2")      # promotion
    r = client.post("/admin/reload", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"reloaded": True, "previous_version": "1", "serving_version": "2"}
    assert client.get("/model-info").json()["model_version"] == "2"
    assert upload(client, image_bytes()).json()["model_version"] == "2"

    mlflow_client.set_registered_model_alias(own_model, "champion", "1")      # rollback
    assert client.post("/admin/reload", headers=AUTH).json()["serving_version"] == "1"
    assert client.get("/model-info").json()["model_version"] == "1"


def test_failed_reload_keeps_serving_the_old_model(own_model, make_client):
    client = make_client(ModelService(own_model, "champion"), ADMIN_TOKEN="test-token")
    MlflowClient().delete_registered_model_alias(own_model, "champion")       # broken model change
    r = client.post("/admin/reload", headers=AUTH)
    assert r.status_code == 500 and r.json()["reloaded"] is False
    assert r.json()["serving_version"] == "1"
    assert client.get("/ready").status_code == 200                            # still ready
    assert upload(client, image_bytes()).json()["model_version"] == "1"


def test_reload_needs_the_admin_token(client, shared_model, make_client):
    assert client.post("/admin/reload").status_code == 401
    assert client.post("/admin/reload", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/admin/reload", headers={"Authorization": "test-token"}).status_code == 401
    # with no ADMIN_TOKEN configured, reload is switched off
    no_token = make_client(ModelService(shared_model, "champion"), ADMIN_TOKEN="")
    assert no_token.post("/admin/reload", headers=AUTH).status_code == 403
