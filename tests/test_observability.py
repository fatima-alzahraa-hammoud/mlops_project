"""Integration tests for logs and metrics: the app with the temporary test registry."""

import json

from helpers import image_bytes, upload


def json_lines(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                                    # library lines that are not ours
    return out


def metric(client, name: str, **labels) -> float:
    """Sum of the samples of one metric whose labels match (0 if none)."""
    total = 0.0
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            head, value = line.rsplit(" ", 1)
            if head.split("{")[0] == name and all(f'{k}="{v}"' in head for k, v in labels.items()):
                total += float(value)
    return total


def test_metrics_lists_every_metric(client):
    upload(client, image_bytes())
    text = client.get("/metrics").text
    for name in ("http_requests_total", "http_request_duration_seconds", "predictions_total",
                 "detections_total", "detections_per_page", "model_info", "model_ready", "feature_drift"):
        assert f"# TYPE {name}" in text, name
    assert metric(client, "model_info", model_version="1", alias="champion") == 1
    assert metric(client, "model_ready") == 1


def test_a_prediction_increments_the_counters(client):
    before = metric(client, "predictions_total", model_version="1")
    requests_before = metric(client, "http_requests_total", path="/predict", status="200")
    detections_before = metric(client, "detections_total", model_version="1")
    body = upload(client, image_bytes()).json()
    assert metric(client, "predictions_total", model_version="1") == before + 1
    assert metric(client, "http_requests_total", path="/predict", status="200") == requests_before + 1
    assert metric(client, "detections_total", model_version="1") == detections_before + body["n_detections"]


def test_request_id_is_returned_and_on_every_log_line(client, capsys):
    capsys.readouterr()
    r = client.post("/predict", files={"file": ("p.jpg", image_bytes(), "image/jpeg")},
                    headers={"X-Request-ID": "demo-123"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "demo-123"
    lines = [entry for entry in json_lines(capsys.readouterr().out) if entry.get("request_id") == "demo-123"]
    events = {entry["event"] for entry in lines}
    assert {"request", "prediction_made"} <= events
    pred = next(entry for entry in lines if entry["event"] == "prediction_made")
    assert pred["model_version"] == "1" and pred["n_detections"] == 2 and "latency_ms" in pred
    assert {"brightness", "ink_ratio"} <= set(pred) and pred["level"] == "info" and pred["timestamp"]
    req = next(entry for entry in lines if entry["event"] == "request")
    assert req["method"] == "POST" and req["path"] == "/predict" and req["status"] == 200
    assert "duration_ms" in req


def test_a_request_id_is_created_when_missing_and_a_bad_one_is_replaced(client):
    created = client.get("/samples").headers["X-Request-ID"]
    replaced = client.get("/samples", headers={"X-Request-ID": "bad id with spaces"}).headers["X-Request-ID"]
    assert len(created) == 12 and len(replaced) == 12 and replaced != "bad id with spaces"


def test_failures_are_logged_with_the_right_level_and_never_the_upload(client, capsys):
    capsys.readouterr()
    secret_bytes = b"top secret payload " * 20
    r = client.post("/predict", files={"file": ("x.txt", secret_bytes, "text/plain")},
                    headers={"X-Request-ID": "bad-upload-1"})
    assert r.status_code == 400
    out = capsys.readouterr().out
    assert "top secret payload" not in out                     # the upload is never logged
    lines = [entry for entry in json_lines(out) if entry.get("request_id") == "bad-upload-1"]
    req = next(entry for entry in lines if entry["event"] == "request")
    assert req["level"] == "warning" and req["status"] == 400   # the client's mistake: a warning


def test_a_crash_is_a_logged_500_with_its_request_id(client, capsys, monkeypatch):
    service = client.app.state.service
    monkeypatch.setattr(service, "predict", lambda data: (_ for _ in ()).throw(RuntimeError("boom")))
    capsys.readouterr()
    r = client.post("/predict", files={"file": ("p.jpg", image_bytes(), "image/jpeg")},
                    headers={"X-Request-ID": "crash-1"})
    assert r.status_code == 500 and r.headers["X-Request-ID"] == "crash-1"
    assert r.json()["request_id"] == "crash-1"
    lines = [entry for entry in json_lines(capsys.readouterr().out) if entry.get("request_id") == "crash-1"]
    assert any(entry["level"] == "error" and entry["event"] == "request" and entry["status"] == 500
               for entry in lines)
    assert metric(client, "http_requests_total", path="/predict", status="500") >= 1


def test_probes_are_not_logged_at_info(client, capsys):
    capsys.readouterr()
    client.get("/health")
    client.get("/metrics")
    assert not [entry for entry in json_lines(capsys.readouterr().out) if entry.get("event") == "request"]


def test_drift_is_published_after_enough_pages(client):
    drift = client.app.state.drift
    drift.every, drift.window = 3, 3
    for _ in range(3):
        upload(client, image_bytes())                        # white pages: far from real Quran pages
    assert drift.latest and drift.latest["brightness"] > 0.2
    assert metric(client, "feature_drift", feature="brightness") == drift.latest["brightness"]
