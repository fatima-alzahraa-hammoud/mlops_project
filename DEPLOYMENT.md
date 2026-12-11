# Deployment

Our Tajweed rule detection app runs as one Docker container on Azure Container Apps, in the
France Central region, at https://tajweed-app.mangodune-41a35694.francecentral.azurecontainerapps.io.
To see which model is live, open `GET /model-info`: it returns the registered model name, the
alias (`champion`) and the exact version number the app loaded.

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
| Manual (`workflow_dispatch`: dataset version, epochs, model name) | `ct.yml`: `continuous-training` | Continuous training (`ml/ct.py`): pull and validate the DVC version, score the champion, decide whether to train, train a candidate, apply the gates, promote it or keep the champion; when promoted, reload the live app, wait for the new version, smoke test it, and move the alias back if that fails. |
| Manual (`workflow_dispatch`: version, reason) | `rollback.yml`: `rollback` | Move `champion` to an earlier approved version (`ml/rollback.py`), reload the live app, wait for that version, smoke test it with a real prediction; undo if the check fails. |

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

**1. How the app decides it is ready.** When the container starts, the app asks the registry
which version the `champion` alias points to, downloads that version and runs one warm-up
prediction on a blank page (`app/model_service.py`). Only when both steps succeed does `/ready`
answer 200. Before that, or if a step failed, it answers 503 with the reason.

**2. What Azure does with a revision that is not ready.** The container has three probes
(`deploy/azure/containerapp.yaml`): a startup probe on `/health` that gives the first model
download up to ~5 min, a readiness probe on `/ready`, and a liveness probe on `/health`. Azure
sends traffic to a new revision only once its readiness probe passes. Because the app runs in
single-revision mode, the previous revision keeps serving users until then, so a broken release
never replaces a working one.

**3. What the deploy workflow does.** `deploy.yml` checks the new revision every 10 seconds. If
it is still not healthy after 10 minutes, the workflow prints the container logs and fails, and
production stays on the previous revision.

**4. A real example.** During setup we used a wrong DagsHub token. The registry answered 401, so
the model could not be loaded, `/ready` returned 503 with that 401 error, and the revision stayed
"Activating" without receiving any traffic.

**5. Changing the model without a redeploy.** `POST /admin/reload` (with the bearer
`ADMIN_TOKEN`) loads the new champion next to the model already in use. It switches only if the
new model passes its warm-up; if it fails, the old model simply keeps serving.

**6. When the new MODEL does not become ready (after CT or a rollback).** Changing the champion
never redeploys the container: the workflow calls `/admin/reload`, which loads the new version
next to the old one (point 5). If the new version cannot be loaded or fails its warm-up, the app
keeps serving the previous model. The workflow then sees that `/model-info` does not report the
expected version within 10 minutes (or the smoke test fails), moves the `champion` alias back to
the version it was before, reloads again and fails, so the registry and the live app agree again
and the failure is visible on the run page.

## Rolling back the model

The champion can be moved back (or forward) to any **approved** version, i.e. one that passed the
promotion gates. Unapproved candidates, the current champion or a missing version are refused, and
nothing changes.

Repeatable workflow (recommended): Actions → **Rollback** → Run workflow, with `version` (empty =
the previous approved version) and a `reason`. It moves the alias, reloads the live app, waits for
the restored version, and smoke tests it with a real prediction; if that fails, it undoes the
rollback (point 6). The rollback is recorded in MLflow (experiment `tajweed-rollbacks`, and tags
`rolled_back_from` / `rollback_reason` on the restored version).

Same thing from a terminal with the DagsHub `MLFLOW_*` variables set:

    python ml/rollback.py --list                 # approved versions, and which one is champion
    python ml/rollback.py --to <version> --reason "why"
    curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" <live URL>/admin/reload
    python scripts/smoke_test.py <live URL> --expect-champion tajweed-pipeline

## The twelve factors

| # | Factor | How this project implements it |
| :-: | :-- | :-- |
| I | Codebase | Everything lives in a single GitHub repository. CI, staging (in Actions) and production (on Azure) all run builds of that same code. |
| II | Dependencies | Every package is listed with an exact `==` version: `requirements.txt` for serving and `requirements-dev.txt` for development and CI. The Docker image installs them itself (CPU-only PyTorch), so nothing depends on what is already installed on the machine. |
| III | Config | The app reads all its settings from environment variables (`MLFLOW_TRACKING_URI`, `MODEL_NAME`, `MODEL_ALIAS`, `ADMIN_TOKEN`, `PORT`, ...), listed in `.env.example` and at the top of `app/main.py`. Secrets are given by GitHub and Azure secrets at runtime; they are never in a file in Git or in the image. |
| IV | Backing services | The MLflow registry (DagsHub) is an attached resource reached by URL: switching registry = changing `MLFLOW_TRACKING_URI`, with no code change (CI attaches a throw-away local registry the same way). The DVC data store (Azure Blob Storage, remote `myazure` in `.dvc/config`) is attached the same way: its URL is configuration, and each member adds the access token locally (`dvc remote modify --local`). |
| V | Build, release, run | The three stages are separate. Build: `deploy.yml` builds the image and tags it `sha-<commit>`. Release: that image plus the app's environment and secrets becomes a new Azure revision. Run: Azure starts the container. A release is never changed in place; any change makes a new revision. |
| VI | Processes | The app keeps no state of its own: it downloads the model when it starts and handles each upload in memory. Nothing it writes needs to survive a restart. |
| VII | Port binding | The app is its own web server (uvicorn) and listens on the port given in `$PORT` (default 8000, set in the `Dockerfile`). Azure's ingress forwards HTTPS traffic to that port. |
| VIII | Concurrency | We would scale by running more replicas (`maxReplicas`). Limited relevance here: `minReplicas` and `maxReplicas` are both 1, because one replica is enough for the course load and each extra replica needs about 1.5 GB of memory for the model. |
| IX | Disposability | A new container gets up to ~5 min to download the model and pass its warm-up; until `/ready` returns 200 it receives no traffic. uvicorn runs as the main process and shuts down cleanly on SIGTERM. A model reload never leaves the app without a working model. |
| X | Dev/prod parity | CI, staging and production run the very same image, on Python 3.14. Gap: for local experiments we may use a local `mlflow.db` instead of DagsHub, but the deployed app and all workflows always use the shared registry. |
| XI | Logs | The app writes its logs as a stream to stdout/stderr (`logging.basicConfig` in `app/main.py`) and never manages log files. Azure collects them in Log Analytics; we read them with `az containerapp logs show -n tajweed-app -g tajweed-rg`. |
| XII | Admin processes | One-off jobs run as separate commands or workflows from the same code: registering a model (`ml/register_model.py`), the smoke test (`scripts/smoke_test.py`), and in Part 3 continuous training (`ct.yml`) and rollback (`rollback.yml`). |

## Notes

- Image size ~2.5 GB (PyTorch + Ultralytics). It could be reduced by exporting the models to ONNX
  and serving with onnxruntime.
- Cost: about $20–25/month with one replica always on (Azure for Students credit). After grading:
  `az group delete -n tajweed-rg`.
