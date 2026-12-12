# Tajweed rule detection: ML in production

Upload a Quran page image and the app finds the places where one of 8 Tajweed rules
(Noon Sakinah, Tanween and Meem Sakinah rules) applies, and names each rule in English and Arabic.

- **Live app:** https://tajweed-app.mangodune-41a35694.francecentral.azurecontainerapps.io (Azure Container Apps, France Central)
- **Sample inputs:** [`samples/`](samples/) (3 pages from the held-out test split). Open the app and click *Sample 1–3*, or:
  ```bash
  curl -F "file=@samples/page_2.jpg" https://<prod-url>/predict
  curl https://<prod-url>/model-info
  ```

## How it works

```
page image ──► YOLO11s (finds rule boxes) ──► crop each box ──► CNN (names the rule) ──► boxes + rules + scores
```

Both models are packaged as **one MLflow model** (`tajweed-pipeline`, a pyfunc). The app does not
contain the model: at startup it asks the MLflow registry which version has the alias **`champion`**,
loads that exact version, and reports it in the page header, in every `/predict` response and at `/model-info`.

| Endpoint | Purpose |
| :-- | :-- |
| `GET /` | Web page: upload or pick a sample, see the boxes |
| `POST /predict` | Image upload → detections + `model_version` |
| `GET /model-info` | Loaded model name, alias, version, run id, tags |
| `GET /health` | Liveness: the process is up |
| `GET /ready` | Readiness: 200 only after the champion is loaded **and** a warm-up prediction worked |
| `POST /admin/reload` | Re-resolve `champion` and swap models if the new one works (bearer `ADMIN_TOKEN`) |

## Shared model registry (MLflow on DagsHub)

- Tracking server and Model Registry: https://dagshub.com/fatima-alzahraa-hammoud/mlops_project (Experiments and Models tabs)
- Tracking URI: `https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow`
- Registered model: `tajweed-pipeline`. The app serves the version with alias **`champion`**.
- Version 1 = YOLO11s detector + A0 CNN (`net`), dataset `aide500-v27`, registered on 2026-12-08 from commit `5c7adf8`.

Access: ask the DagsHub repo owner to add you as a collaborator, then use your own DagsHub username
and token. Set them as environment variables, never in a file in Git (see `.env.example`):

    $env:MLFLOW_TRACKING_URI      = "https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow"
    $env:MLFLOW_TRACKING_USERNAME = "<your DagsHub username>"
    $env:MLFLOW_TRACKING_PASSWORD = "<your DagsHub token>"

GitHub Actions reads the same three values from the repository secrets of the same names.
CI tests do not use DagsHub: they run a temporary registry with a small test model.

## Repository layout

| Path | Content |
| :-- | :-- |
| `src/tajweed/` | Shared code: labels, CNNs, preprocessing, YOLO+CNN pipeline, MLflow pyfunc, registry loader |
| `app/` | FastAPI app and web page |
| `ml/` | Data (`build_dataset.py`, `validate_data.py`), CNN training and evaluation (`train.py`, `evaluate.py`), detector training (`train_yolo.py`, GPU, its own MLflow run), registration, gates (`decide.py`), continuous training (`ct.py`), rollback (`rollback.py`) |
| `tests/` | Pytest suite, runs on a temporary MLflow registry with small test models |
| `scripts/` | `smoke_test.py` (CI, staging, prod), `replay.py` (traffic for monitoring), `search_logs.py` (search the JSON logs) |
| `params.yaml` | Quality gates of the CNN (metric, floor, minimum improvement), the detector run CT uses and its gate, the data contract |
| `.github/workflows/` | CI/CD and continuous training workflows |
| `monitoring/`, `docker-compose.yml` | Prometheus and Grafana (dashboard, alert rules), provisioned from files |

## Branch flow

```
feature/<name> ──PR──► dev ──PR──► staging ──PR──► main
```

- Work happens on short-lived `feature/*` branches created **from `dev`**.
- Every change reaches `dev` through a **reviewed pull request** (1 approval from a teammate).
- Integrated changes are promoted `dev` → `staging` → `main`, also by pull request.
- `dev`, `staging` and `main` are **protected**: no direct pushes, a PR is required, and the
  checks `lint`, `test` and `docker-smoke` must pass before merging.

## Workflows and their triggers

| Workflow | Trigger | What it does |
| :-- | :-- | :-- |
| `ci.yml` | Pull request into `dev`, `staging` or `main` | `lint` (ruff), `test` (unit tests, then integration tests), `docker-smoke` (build the image, start it with a test model from a throw-away MLflow registry, run `scripts/smoke_test.py`, then the end-to-end browser test against the same container). See [Testing](#testing) |
| `staging.yml` | Push (merge) to `staging`, or manual run | Build the release candidate image, push it to GHCR as `ghcr.io/fatima-alzahraa-hammoud/mlops_project:sha-<commit>` (and `:staging`), start it in Actions with the DagsHub secrets, and run `scripts/smoke_test.py --expect-champion tajweed-pipeline`: a real prediction that must be served by the version the registry's `champion` alias points to |
| `deploy.yml` | Push (merge) to `main`, or manual run | Build the image for the merged commit and push it to GHCR as `:sha-<commit>`, log in to Azure with OIDC (managed identity, no stored password), sync the app secrets, roll out a new revision of the Azure Container App `tajweed-app` with that image, wait until it is healthy (`/ready`), then smoke test the **live URL**: a real prediction served by the version the registry's `champion` alias points to |
| `ct.yml` | Manual (`workflow_dispatch`; inputs: dataset version `v1`/`v2`, epochs, model name) | Continuous training (`ml/ct.py`): pull the DVC version from Azure and validate it (any error stops the run), score the champion (a champion not trained on one of our dataset versions is not a valid reference: first release), decide whether to train, train a candidate, apply the gates (floor 0.90, +0.005), promote it (`approved=true`, alias `champion`) or keep the champion and log why; when promoted, reload the live app, wait for the new version and smoke test it, and move the alias back if that fails |
| `rollback.yml` | Manual (`workflow_dispatch`; inputs: version, reason) | Move `champion` to an earlier **approved** version (`ml/rollback.py`; unapproved versions are refused), reload the live app, wait for that version and smoke test it with a real prediction; undo the rollback if that check fails. See `DEPLOYMENT.md` |

## Monitoring and logging (bonus)

JSON logs with a request ID on every line, Prometheus metrics at `/metrics` (requests, latency,
predictions per rule and per model version, served version, data drift), a Grafana dashboard and
email alerts (API down, error rate, drift), all started with `docker compose up --build -d`.
See [MONITORING.md](MONITORING.md): each part, its concept, and where to see the result.

## Testing

Each layer catches a different kind of problem, from the cheapest check to the most realistic one.
Every test has exactly one layer (`tests/conftest.py`, `LAYERS`), so `-m unit` and `-m integration`
together run the whole suite.

| Layer | What it checks | Files | Runs in | Trigger |
| :-- | :-- | :-- | :-- | :-- |
| Lint (static analysis) | The code without running it: style, import order, unused names, likely bugs (ruff) | the whole repo | `ci.yml` → `lint` | every PR |
| Unit | One function alone, no registry, app or network: labels, preprocessing, CNN shapes, the YOLO+CNN pipeline with a fake detector, the promotion / retraining / detector rules, the data contract, metrics | `test_core.py`, `test_promotion.py`, `test_data_validation.py`, parts of `test_train_evaluate.py` and `test_train_yolo.py` | `ci.yml` → `test` (`pytest -m unit`) | every PR |
| Integration | Real parts together on a temporary MLflow registry with small test models: the API, loading by alias, readiness, reload, the CT decision flow, rollback, training + registration | `test_api.py`, `test_model_loading.py`, `test_ct.py`, `test_rollback.py`, the rest of `test_train_evaluate.py` and `test_train_yolo.py` | `ci.yml` → `test` (`pytest -m integration`) | every PR |
| Smoke | The running container or site: `/health`, `/ready`, the served version, a real `/predict`, a bad upload refused | `scripts/smoke_test.py` | `ci.yml` (container), `staging.yml` (release candidate), `deploy.yml` (live URL), `ct.yml` and `rollback.yml` (after a model change) | every PR, release, deploy, model change |
| End-to-end | A real browser uses the web page like a person: model version shown, a sample page gives boxes and Arabic rule names, a non-image upload shows the error, no JavaScript error | `test_user_journey.py` | `ci.yml` → `docker-smoke` (`pytest -m e2e`, against the built container) | every PR |

The end-to-end test found two bugs the other layers could not see: a non-image upload crashed the
page's JavaScript (the error message never appeared), and the empty picture area showed as a grey box
before any upload.

## Run locally

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install --no-deps -e .               # makes `import tajweed` work everywhere

python -m pytest -q                      # unit + integration tests
python -m pytest -q -m e2e               # end-to-end (browser): pip install playwright; playwright install chromium
E2E_HEADED=1 python -m pytest -m e2e     # the same, in a visible browser window, slowed down
ruff check .                             # lint

# the app (needs a registry with a champion; see ml/register_model.py)
uvicorn app.main:app --port 8000
```

With Docker (the registry URL and credentials are given at runtime, never baked into the image):

```bash
docker build -t tajweed .
docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=<registry-url> -e MODEL_NAME=tajweed-pipeline tajweed
python scripts/smoke_test.py http://127.0.0.1:8000
```
