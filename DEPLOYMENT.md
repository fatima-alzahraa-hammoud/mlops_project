# Deployment

Production: https://tajweed-app.mangodune-41a35694.francecentral.azurecontainerapps.io
(Azure Container Apps, France Central). `GET /model-info` shows the model version being served.

## Architecture

    GitHub (code, PRs) ──CI──► image ghcr.io/fatima-alzahraa-hammoud/mlops_project:sha-<commit>
                                        │
                     merge to main ─► deploy.yml ─► Azure Container App "tajweed-app"
                                                     │  env + secrets at runtime
                                                     ▼
                         DagsHub MLflow registry: tajweed-pipeline @champion ─► model downloaded at startup

One container serves the web page, the API and the model inference (FastAPI + YOLO + CNN).
The image holds code and dependencies only; the model is fetched from the registry at runtime.

## Branches and the workflow each one triggers

| Trigger | Workflow / job | What it does |
| :-- | :-- | :-- |
| Pull request into `dev`, `staging` or `main` | `ci.yml`: `lint`, `test`, `docker-smoke` | Ruff; pytest on a temporary MLflow registry; build the image, start it with a test model, run `scripts/smoke_test.py`. Required checks: a failing PR cannot be merged. |
| Push (merge) into `staging`, or manual run | `staging.yml`: `release-candidate` | Build and push `:sha-<commit>` and `:staging`, start that image in Actions against the shared DagsHub registry, smoke test with a real prediction served by the current `champion` version. |
| Push (merge) into `main`, or manual run | `deploy.yml`: `deploy` | Build and push `:sha-<commit>`, log in to Azure with OIDC, sync the app secrets, roll out a new revision with that image, wait until it is healthy, smoke test the live URL (real prediction + champion version), check the live image is this commit's. |
| Manual (`workflow_dispatch`) | `ct.yml` (Part 3) | Continuous training: validate data, evaluate champion, retrain, compare, promote or keep. |
| Manual (`workflow_dispatch`) | `rollback.yml` (Part 3) | Move `champion` to an earlier approved version, reload, verify. |

Branch flow: `feature/*` → PR → `dev` → PR → `staging` → PR → `main`. All three long-lived
branches are protected (PR + 1 approval + required checks, no force push).

## Secrets and settings (names only, values never in Git)

| Name | Where | Used for |
| :-- | :-- | :-- |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | GitHub secrets; on Azure as env vars / secret `mlflow-password` | Access to the DagsHub MLflow registry |
| `ADMIN_TOKEN` | GitHub secret; Azure secret `admin-token` | Protects `POST /admin/reload` |
| `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` | GitHub secrets | OIDC login of the deploy workflow (IDs, not passwords) |
| `MODEL_NAME=tajweed-pipeline`, `MODEL_ALIAS=champion`, `PORT=8000` | Azure env vars (`deploy/azure/containerapp.yaml`) | Which model the app serves, port |

The deploy workflow copies the GitHub secrets to the Azure app on every deploy, so GitHub is the
single source of truth.

## How GitHub Actions logs in to Azure (OIDC, no password)

The deploy workflow must log in to Azure to update the app. We use a **user-assigned managed
identity** (`tajweed-github-deployer`) with **OpenID Connect (OIDC)** instead of a service
principal with a password:

1. When `deploy.yml` runs, GitHub issues a short-lived signed token (`permissions: id-token: write`)
   that says which repo, branch and environment the job runs for.
2. `azure/login@v2` sends it to Azure. Azure accepts it only if it matches one of the identity's
   **federated credentials** (trusted issuer `https://token.actions.githubusercontent.com` + exact subject).
3. Azure returns temporary access as the managed identity, which has **Contributor on `tajweed-rg` only**.

Why this design:
- **No secret to store or rotate**: GitHub holds only three IDs (`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`,
  `AZURE_SUBSCRIPTION_ID`); without the trust they are useless.
- **Narrow trust**: only workflows of this repo, on branch `main` or in the `production` environment.
- **It works on our university tenant**: creating a service principal needs Entra ID directory
  permission, which our accounts do not have (`az ad sp create-for-rbac` failed with "Insufficient
  privileges"). A managed identity is a normal resource in the resource group, so no directory
  permission is needed.

Issue met and fixed: the first deploy failed with `AADSTS700213: No matching federated identity
record found`. GitHub now writes the subject with numeric IDs
(`repo:<owner>@<owner_id>/<repo>@<repo_id>:environment:production`), while we had only trusted
`repo:<owner>/<repo>:...`. Azure compares subjects exactly. `deploy/azure/setup.sh` now creates both
formats (for `main` and for `production`).

## How to reproduce a deployment

Prerequisites: Azure CLI (`az login`), an Azure subscription, the repo cloned, the image package
on GHCR set to public.

1. Create the Azure resources once (re-runnable, keeps what exists):

       bash deploy/azure/setup.sh

   It creates the resource group `tajweed-rg`, the Container Apps environment `tajweed-env`, the app
   `tajweed-app` (1 vCPU, 2 GiB, 1 replica, HTTPS, probes) and the managed identity
   `tajweed-github-deployer` trusted by GitHub OIDC (this repo, branch `main` and environment
   `production`), Contributor on `tajweed-rg` only. It prints the three `AZURE_*` IDs.
2. Add the GitHub secrets listed above.
3. Merge into `main` (or Actions → Deploy → Run workflow). The deploy workflow does the rest.

Deploy a specific earlier image by hand (code rollback):

    az containerapp update -n tajweed-app -g tajweed-rg \
      --image ghcr.io/fatima-alzahraa-hammoud/mlops_project:sha-<commit> --revision-suffix manual1

Every image is tagged with the commit it was built from, so any deployed version can be traced
back to its code and redeployed without rebuilding.

Tear down (stops all costs): `az group delete -n tajweed-rg`

## What happens if the app does not become ready

- The container has three probes (`deploy/azure/containerapp.yaml`): startup on `/health`
  (up to ~5 min for the first model download), readiness on `/ready`, liveness on `/health`.
- `/ready` returns 200 only after the `champion` model is loaded **and** a warm-up prediction
  worked (`app/model_service.py`).
- A new revision receives traffic only when it is ready. The app runs in single-revision mode:
  the previous revision keeps serving until the new one is ready.
- If the new revision never becomes healthy, `deploy.yml` fails after 10 minutes and prints the
  container logs; production keeps the previous revision.
- Observed during setup: with a wrong DagsHub token the revision stayed "Activating" and got no
  traffic, `/ready` reported 503 with the 401 error from the registry.
- Model refresh without redeploy: `POST /admin/reload` (bearer `ADMIN_TOKEN`) loads the new
  champion next to the old one and switches only if it passes the warm-up; otherwise the old
  model keeps serving.
- (Part 3) Rollback of the model: see `rollback.yml`.

## The twelve factors

| # | Factor | How this project implements it |
| :-: | :-- | :-- |
| I | Codebase | One GitHub repo; the same code is deployed to CI, staging (Actions) and production (Azure). |
| II | Dependencies | Declared and pinned in `requirements.txt` (serving) and `requirements-dev.txt` (dev/CI); installed into the image; CPU-only PyTorch. Nothing relies on system packages. |
| III | Config | Only environment variables: `MLFLOW_TRACKING_URI`, `MODEL_NAME`, `MODEL_ALIAS`, `ADMIN_TOKEN`, `PORT`, ... (`.env.example`). Secrets come from GitHub/Azure secrets, never from files in Git or in the image. |
| IV | Backing services | The MLflow registry (DagsHub) and the DVC data store (Azure Blob) are attached resources reached by URL; switching registry = changing `MLFLOW_TRACKING_URI` (CI uses a throw-away local registry the same way). |
| V | Build, release, run | Build: image tagged `sha-<commit>`. Release: that image + the app's env/secrets = a new Azure revision. Run: the container. A release is never edited in place: a change creates a new revision. |
| VI | Processes | The app is stateless: the model is downloaded at startup, uploads are processed in memory, nothing is written that must survive a restart. |
| VII | Port binding | The app serves HTTP itself (uvicorn) on `$PORT`; Azure ingress routes HTTPS to it. |
| VIII | Concurrency | Scale out by adding replicas (`maxReplicas`). Limited relevance here: one replica is enough for the course load, and each replica needs ~1.5 GB for the model, so scaling has a real memory cost. |
| IX | Disposability | Starts in about a minute (model download + warm-up); `/ready` gates traffic; uvicorn stops cleanly on SIGTERM; a reload never leaves the app without a model. |
| X | Dev/prod parity | The same image runs in CI, staging and production; same Python (3.14) locally. Gap: local experiments may use a local `mlflow.db` instead of DagsHub, but the deployed app and the workflows always use the shared registry. |
| XI | Logs | Written to stdout/stderr as event streams; collected by Azure (Log Analytics), read with `az containerapp logs show`. |
| XII | Admin processes | One-off tasks run as separate commands/workflows on the same codebase: model registration (`ml/register_model.py`), the smoke test, and in Part 3 continuous training (`ct.yml`) and rollback (`rollback.yml`). |

## Notes

- Image size ~2.5 GB (PyTorch + Ultralytics). It could be reduced by exporting the models to ONNX
  and serving with onnxruntime.
- Cost: about $20–25/month with one replica always on (Azure for Students credit). After grading:
  `az group delete -n tajweed-rg`.
