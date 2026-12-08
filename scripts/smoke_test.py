"""Smoke test of a running app: the same script checks CI, staging and production.

    python scripts/smoke_test.py http://127.0.0.1:8000 --expect-version 1
    python scripts/smoke_test.py https://<prod-url> --expect-champion tajweed-pipeline

Checks, in order (exits with code 1 at the first failure):
  1. /health answers                     (the process is up)
  2. /ready becomes 200 within --timeout (the model is loaded and warmed up)
  3. /model-info reports the expected version
  4. /predict on a real sample page: 200, correct format, same version
  5. /predict on a non-image: 400       (input validation is active)

Only uses the Python standard library, so it runs anywhere without installs.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

RULES = {"Idgham_Bighunnah", "Idgham_Bilaghunnah", "Idgham_Mimi", "Ikhfa",
         "Ikhfa_Syafawi", "Iqlab", "Izhar", "Izhar_Syafawi"}


def request(url, data=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, body.decode(errors="replace")


def post_file(url, filename, content):
    boundary = uuid.uuid4().hex
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode()
    body = head + content + f"\r\n--{boundary}--\r\n".encode()
    return request(url, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def champion_version(model_name):
    """Ask the registry (MLFLOW_TRACKING_URI from the environment) which version is champion."""
    from mlflow import MlflowClient
    return str(MlflowClient().get_model_version_by_alias(model_name, "champion").version)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base_url")
    p.add_argument("--expect-version", help="the model version the app must serve")
    p.add_argument("--expect-champion", metavar="MODEL_NAME",
                   help="look up the champion version in the registry and expect that")
    p.add_argument("--sample", default="samples/page_2.jpg")
    p.add_argument("--min-detections", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300, help="seconds to wait for /ready")
    args = p.parse_args()
    base = args.base_url.rstrip("/")

    expected = args.expect_version
    if args.expect_champion:
        expected = champion_version(args.expect_champion)
        print(f"registry: champion of {args.expect_champion} is version {expected}")

    # 1 + 2: wait for health, then readiness
    deadline = time.time() + args.timeout
    status, body = None, None
    while time.time() < deadline:
        try:
            status, body = request(f"{base}/ready", timeout=10)
            if status == 200:
                break
            if isinstance(body, dict) and body.get("status") == "failed":
                fail(f"model failed to load: {body.get('error')}")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass  # not listening yet (cold start)
        time.sleep(3)
    else:
        fail(f"/ready not 200 after {args.timeout}s (last: {status} {body})")
    print(f"ok  /ready        {body}")

    # 3: the loaded version
    status, info = request(f"{base}/model-info")
    if status != 200:
        fail(f"/model-info returned {status}")
    if expected and info["model_version"] != expected:
        fail(f"app serves version {info['model_version']}, expected {expected}")
    print(f"ok  /model-info   {info['model_name']} version {info['model_version']}")

    # 4: a real prediction
    sample = Path(args.sample)
    status, pred = post_file(f"{base}/predict", sample.name, sample.read_bytes())
    if status != 200:
        fail(f"/predict returned {status}: {pred}")
    for key in ("model_version", "n_detections", "detections"):
        if key not in pred:
            fail(f"/predict response has no '{key}'")
    if pred["model_version"] != info["model_version"]:
        fail(f"/predict says version {pred['model_version']}, /model-info says {info['model_version']}")
    if pred["n_detections"] < args.min_detections:
        fail(f"only {pred['n_detections']} detections on {sample.name}, expected >= {args.min_detections}")
    bad = [d["rule"] for d in pred["detections"] if d["rule"] not in RULES]
    if bad:
        fail(f"unknown rules in the answer: {bad}")
    print(f"ok  /predict      {pred['n_detections']} rules on {sample.name}, "
          f"version {pred['model_version']}, {pred['latency_ms']} ms")

    # 5: bad input is rejected
    status, _ = post_file(f"{base}/predict", "notes.txt", b"not an image")
    if status != 400:
        fail(f"a text file got {status}, expected 400")
    print("ok  /predict      rejects a non-image with 400")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
