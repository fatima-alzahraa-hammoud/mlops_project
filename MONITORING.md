# Logging, monitoring and alerting (bonus)

Once a model is in production, three questions matter: **what did the app do** (logs), **how is it
doing right now** (metrics), and **who is told when something goes wrong** (alerts). This guide
follows the course's monitoring exercise, adapted to the Tajweed app: the inputs are page images,
not table rows.

| Part | Tool | Where you see it |
| :-- | :-- | :-- |
| 1. Structured logs | `structlog` (JSON lines, request IDs) | `docker compose logs app`, Azure **Log stream** |
| 2. Search logs | `scripts/search_logs.py` | your terminal |
| 3. Metrics | `prometheus_client` at `GET /metrics` | http://localhost:8000/metrics, live site `/metrics` |
| 4. Data drift | PSI per page feature vs the training pages | metric `feature_drift`, Grafana drift panel |
| 5. Collect | Prometheus | http://localhost:9090 (Targets, Graph) |
| 6. Dashboard | Grafana, provisioned from `monitoring/` | http://localhost:3000 → Dashboards → Tajweed → **Tajweed app** |
| 7. Alerts by email | Grafana alert rules + SMTP | your inbox; Grafana → Alerting → Alert rules |
| 8. Rollback, watched | the same dashboard and logs | panels "Model version served", "Predictions by model version" |

## 0. Start the stack

Docker Desktop must be running. From the repository root:

```powershell
docker compose up --build -d
```

This starts three containers: `app` (the same image as production, serving the **champion** from
DagsHub: the repository is public, so no token is needed), `prometheus` and `grafana`. Optional
settings go in `.env` (never committed; see `.env.example`).

Check: http://localhost:8000/ready shows `"status": "ready"` and the champion's version (about a
minute after the start: the model is downloaded from DagsHub first).

Traffic for the demo comes from `scripts/replay.py`: **normal traffic** = the champion's own
training pages, shuffled (as in the course exercise), so it has the same distribution as training:

```powershell
python scripts/replay.py --limit 100
```

## 1. Structured logs

**Concept.** A normal log line is text for a human (`Loaded version 6 in 4.2 s`). A **structured**
log line is data: one JSON object per line with the same fields every time, so a tool can filter on
`level`, `request_id` or `model_version` instead of guessing from the text. A **request ID** ties
together every line written while serving one request: give it to someone and they can follow
that request from start to end.

**What the app logs** (`app/observability.py`, `app/main.py`):

| Event | Fields |
| :-- | :-- |
| `app_starting`, `model_loaded` | model name, **model version**, alias, load time |
| `request` (every request) | `method`, `path`, `status`, `duration_ms`, `request_id` |
| `prediction_made` (every page) | **`model_version`**, `n_detections`, `rules` found, `mean_score`, `latency_ms`, image size, page features |
| `upload_rejected` | why (not a valid image), size in bytes |
| `drift_updated` | the drift of each feature, the features above 0.20 |
| `model_reloaded`, `model_reload_failed` | previous and new version |

Rules: every line is one JSON object on standard output; the level comes from `LOG_LEVEL`; the
request ID is read from the `X-Request-ID` header or created, is on every line of that request, and
is returned in the response's `X-Request-ID` header. A server failure (5xx) is logged at level
`error`, a rejected upload (4xx, the client's mistake) at `warning`. Health checks and Prometheus
scrapes (`/health`, `/ready`, `/metrics`, called every few seconds) are logged only at `DEBUG`. The
uploaded image and credentials are **never** logged.

**Where to see it:**

```powershell
docker compose logs app --no-log-prefix --tail 20
```

On the live app: Azure portal → `tajweed-app` → **Monitoring → Log stream**, or
`az containerapp logs show -n tajweed-app -g tajweed-rg --follow`.

## 2. Manage and search logs

**Concept.** Logs grow forever unless they are **rotated**: `docker-compose.yml` keeps at most 3
files of 10 MB, the oldest deleted first. Searching works because every line is JSON.

`scripts/search_logs.py` does what `jq` does in the exercise, in Python, so it works on Windows too:

```powershell
# only errors and warnings
docker compose logs app --no-log-prefix | python scripts/search_logs.py --level warning
# every line of ONE request (copy an id printed by replay.py)
docker compose logs app --no-log-prefix | python scripts/search_logs.py --request-id replay-1a2b3c4d
# number of predictions per model version
docker compose logs app --no-log-prefix | python scripts/search_logs.py --event prediction_made --count-by model_version
```

To see failures: `python scripts/replay.py --broken --limit 5` sends files that are not images
(answer 400), then run the `--level warning` search.

## 3. Metrics

**Concept.** Logs describe single events; **metrics** are numbers measured over time, cheap to
store and to graph. Three kinds:
a **counter** only goes up (requests served); Prometheus turns it into a rate (requests per second).
A **histogram** counts values in buckets, so percentiles can be computed (95 % of requests are faster
than X). A **gauge** goes up and down (the served version, the drift).

The app serves them at `GET /metrics` (Prometheus text format):

| Metric | Type | Labels | Meaning |
| :-- | :-- | :-- | :-- |
| `http_requests_total` | counter | method, path, status | requests served |
| `http_request_duration_seconds` | histogram | path | response time |
| `predictions_total` | counter | model_version | pages predicted, per version |
| `detections_total` | counter | rule, model_version | rules found, per rule (predictions per class) |
| `detections_per_page` | histogram | | rules found on one page |
| `model_info` | gauge (always 1) | model_name, model_version, alias | the version served |
| `model_ready` | gauge | | 1 = loaded and warmed up |
| `model_reloads_total` | counter | result | reloads after a promotion or a rollback |
| `feature_drift` | gauge | feature | drift of each page feature (part 4) |

**Where to see it:** http://localhost:8000/metrics (and `/metrics` on the live URL once this version
is deployed).

## 4. Data drift

**Concept.** A model is only reliable on data like its training data. **Drift** = the inputs in
production move away from the training data (other scans, photos taken with a phone, dark pages),
and quality drops silently: there is no label in production to tell us. So we watch the inputs.

Each uploaded page gives cheap features: `brightness`, `contrast`, `ink_ratio` (share of dark
pixels), `aspect_ratio`, plus `rule_mix` (which rules the model finds: a prediction drift). Each is
compared with the **4,320 training pages of dataset v2** (the champion's data;
`app/drift_reference.json`, built by `ml/drift_profile.py`) with the **Population Stability Index**:

    PSI = sum over bins of (recent% - training%) * ln(recent% / training%)
    < 0.10 no change, 0.10-0.20 moderate, >= 0.20 significant drift

The drift is recomputed every `DRIFT_EVERY` (50) pages over the last `DRIFT_WINDOW` (200) pages.

**Example** (real numbers, 200 pages each, `app/drift.py`):

| Pages sent | brightness | contrast | ink_ratio | aspect_ratio |
| :-- | :-: | :-: | :-: | :-: |
| 200 training pages, shuffled (normal traffic) | 0.02 | 0.04 | 0.03 | 0.00 |
| the held-out **test** pages | **0.98** | **1.04** | 0.11 | 0.00 |
| `replay.py --drift` (inverted, portrait crop, darkened) | **1.79** | **0.56** | **1.91** | **2.86** |

Brightness, for example: the training pages are cut into 10 bins of 10 % each (deciles). 200 random
training pages fall about 10 % per bin (8 %, 12 %, 9 %, 10 % ...), so PSI = 0.02. Darkened pages
all fall in the darkest bin (100 % instead of 10 %): PSI = 8.3.

**A real finding:** the test pages are darker (mean brightness 0.74) and the valid pages brighter
(0.86) than the training pages (0.79): Roboflow's split is not random with respect to the scans.
The monitor flags exactly this kind of shift; random training pages never do (PSI 0.01 to 0.03).

**Try it:** `python scripts/replay.py --limit 200` (normal: drift stays low), then
`python scripts/replay.py --drift --limit 200` (drift rises above 0.20), or
`python scripts/replay.py --folder data/pages/test/images` (the darker test scans).

**Where to see it:** Grafana panel "Drift per feature" (red line at 0.20), metric `feature_drift`,
log event `drift_updated`.

## 5. Prometheus

**Concept.** Prometheus **pulls**: every 5 seconds it calls `GET /metrics` on each target and stores
the numbers as time series. It scrapes two targets (`monitoring/prometheus.yml`): `app` (the local
container) and `production` (the live Azure app; DOWN until a version with `/metrics` is deployed).

**Where to see it:** http://localhost:9090/targets (`app` must be **UP**), then **Graph** with a query
such as `rate(http_requests_total{path="/predict"}[1m])`.

## 6. Grafana dashboard

**Concept.** Grafana draws Prometheus queries as panels. Everything is **provisioned from Git**
(`monitoring/grafana/`): the data source, the dashboard and the alert rules appear at start-up,
nothing is clicked by hand, and a teammate gets exactly the same dashboard.

Open http://localhost:3000, log in with `admin` / `admin` (set a new password or Skip), then
**Dashboards → Tajweed → Tajweed app**. The **Environment** selector at the top switches between
`app` (local) and `production` (live site). Panels:

| Panel | Question it answers |
| :-- | :-- |
| Model version served / Model ready | Which version is live, and can it answer? |
| Target up | Can Prometheus reach the app? |
| Requests per second (/predict) | How much traffic, by status? |
| Failed requests (%) | Share of 5xx (server) and 4xx (rejected uploads); red line at 5 % |
| Latency p50 / p95 | How fast are predictions? |
| Rules found per second, by rule | Predictions per class |
| Drift per feature | Do the pages still look like the training pages? Red line at 0.20 |
| Predictions per second, by model version | Which version served each prediction (rollback) |
| Rules found per page | A sudden drop: other pages, or a worse detector |
| Model reloads | Promotions and rollbacks |

The request panels use `path="/predict"`: Prometheus's own visits to `/metrics` are requests too.

## 7. Email alerts

**Concept.** Nobody watches a dashboard all day: an **alert rule** checks a query every 30 s and,
when its condition has held for a while (to avoid alarms on a single spike), sends an email; another
email follows when it is **resolved**.

Rules (`monitoring/grafana/provisioning/alerting/alerts.yml`), all sent to the contact point
`team-email` (`ALERT_EMAIL`):

| Rule | Fires when | No data |
| :-- | :-- | :-- |
| API down | `up` = 0 for 1 minute | alerting |
| High error rate on /predict | more than 5 % of `/predict` requests failed over 2 minutes | OK |
| Data drift | a feature's drift is at or above 0.20 for 2 minutes; the summary says to **investigate, not retrain automatically** | OK |

**Email account** (in `.env`, never committed), then `docker compose up -d grafana`:
- Gmail: turn on 2-Step Verification, create an app password at https://myaccount.google.com/apppasswords;
  `SMTP_HOST=smtp.gmail.com:587`, `SMTP_USER` and `SMTP_FROM` your Gmail address, `SMTP_PASSWORD` the
  16-character app password, `ALERT_EMAIL` the address that receives the alerts.
- or Mailtrap (test inbox on mailtrap.io): copy its host:port, user and password.

Check: Grafana → Alerting → Contact points → `team-email` → **Test**: the test email arrives.

**Trigger each alert** (an alert fires about 2 to 3 minutes after the problem starts; the resolved
email can take up to 5 minutes):

| Alert | Trigger | Back to normal |
| :-- | :-- | :-- |
| API down | `docker compose stop app` | `docker compose start app` |
| Error rate | `python scripts/replay.py --broken --limit 300 --rate 3` | normal traffic |
| Drift | `python scripts/replay.py --drift --limit 400 --rate 3` | `python scripts/replay.py --limit 400 --rate 3` |

**Where to see it:** your inbox, and Grafana → Alerting → Alert rules (state Normal / Pending / Firing).

## 8. Roll back and watch

1. Note the champion in DagsHub (and in the dashboard's "Model version served").
2. Run **Actions → Rollback** (version empty = the previous approved version). It moves the alias
   and reloads the **live** app. For the local container: `docker compose restart app`.
3. Send traffic: `python scripts/replay.py --limit 100`.
4. The dashboard shows the change in "Model version served" and "Predictions by model version", and
   the logs show it per request:
   `docker compose logs app --no-log-prefix | python scripts/search_logs.py --event prediction_made --count-by model_version`.
5. Roll forward with **Rollback** (version = the previous champion), then `docker compose restart app`.

## Stop

```powershell
docker compose down          # keeps the Grafana data volume
docker compose down -v       # also deletes it
```

## Limitations

- The drift reference is the training data of dataset v2 (the current champion's). After a champion
  trained on another dataset version, rebuild it with `python ml/drift_profile.py` (a reviewed change).
- Drift uses cheap image features and the rules found, not the true labels: production has no labels,
  so drift is a warning to investigate, not proof the model is wrong.
- `/metrics` on the live app is public (counts and versions only, no user data).
