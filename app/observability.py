"""Logging and metrics: what the app did (logs) and how it is doing (metrics).

Structured logs
    Every line is ONE JSON object on standard output, with the same fields every time:
        {"timestamp": "...", "level": "info", "logger": "tajweed.app", "request_id": "3f9c1a2b7d4e",
         "event": "prediction_made", "model_version": "6", "n_detections": 14, ...}
    Docker, Azure and any log tool can then filter on a field instead of guessing from text.
    The level comes from LOG_LEVEL (DEBUG, INFO, WARNING, ERROR).
    Request ID: taken from the X-Request-ID header, or created; every line logged while serving
    that request carries it, and the response returns it, so one request can be followed
    from its first line to its last.
    Never logged: the uploaded image and any credential.

Metrics (Prometheus format at GET /metrics)
    Counters only go up; Prometheus computes rates from them (requests per second, ...).
    A histogram counts values in buckets, from which percentiles are computed (p95 latency).
    A gauge is a value that goes up and down (the drift of a feature, the served version).
"""

import logging
import os
import re
import sys
import time
import uuid

import structlog
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

PROBE_PATHS = {"/health", "/ready", "/metrics"}     # called every few seconds: logged at DEBUG only
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")  # a client's id is kept only if it looks like one

# ---------------------------------------------------------------- metrics
HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests handled", ["method", "path", "status"])
HTTP_DURATION = Histogram("http_request_duration_seconds", "Time to answer an HTTP request", ["path"],
                          buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16))
PREDICTIONS = Counter("predictions_total", "Pages predicted", ["model_version"])
DETECTIONS = Counter("detections_total", "Tajweed rules found, per rule", ["rule", "model_version"])
DETECTIONS_PER_PAGE = Histogram("detections_per_page", "Rules found on one page",
                                buckets=(0, 1, 2, 5, 10, 15, 20, 30, 50, 100))
MODEL_INFO = Gauge("model_info", "The model being served (always 1)",
                   ["model_name", "model_version", "alias"])
MODEL_READY = Gauge("model_ready", "1 when the model is loaded and warmed up, else 0")
MODEL_RELOADS = Counter("model_reloads_total", "Model reloads (after a promotion or a rollback)", ["result"])
FEATURE_DRIFT = Gauge("feature_drift", "Drift of a feature over the recent pages vs the training pages (PSI)",
                      ["feature"])


def metrics_response(service) -> Response:
    """The /metrics page. The served version is read at scrape time, so it is always current."""
    MODEL_INFO.clear()
    if service.current is not None:
        MODEL_INFO.labels(service.current.name, str(service.current.version), service.alias).set(1)
    MODEL_READY.set(1 if service.is_ready else 0)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- logging
class _StdoutHandler(logging.StreamHandler):
    """Writes to the CURRENT sys.stdout (pytest swaps it per test), one JSON object per line."""

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _value):
        pass


def configure_logging(level: str | None = None) -> None:
    """JSON logs on standard output for our code AND for the libraries that use logging."""
    level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    shared = [
        structlog.contextvars.merge_contextvars,          # request_id, bound per request
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    structlog.configure(
        processors=[structlog.stdlib.filter_by_level, *shared,
                    structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,                          # lines from logging.getLogger(...) users
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                    structlog.processors.format_exc_info,
                    structlog.processors.JSONRenderer(ensure_ascii=False)],
    )
    root = logging.getLogger()
    for h in [h for h in root.handlers if getattr(h, "_tajweed", False)]:
        root.removeHandler(h)
    handler = _StdoutHandler()
    handler._tajweed = True
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(level)
    for noisy in ("httpx", "urllib3", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, root.level))


def get_logger(name: str = "tajweed.app"):
    return structlog.get_logger(name)


# ---------------------------------------------------------------- per-request middleware
def route_path(request: Request) -> str:
    """The route template (/samples/{name}), not the raw URL: one metric series per endpoint."""
    route = request.scope.get("route")
    return getattr(route, "path", None) or ("unmatched" if request.url.path not in PROBE_PATHS
                                             else request.url.path)


def install_request_observer(app) -> None:
    log = get_logger("tajweed.http")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        given = request.headers.get("x-request-id", "")
        request_id = given if _REQUEST_ID.match(given) else uuid.uuid4().hex[:12]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            status = 500
            log.exception("request_crashed", method=request.method, path=request.url.path)
            response = JSONResponse({"detail": "internal server error", "request_id": request_id},
                                    status_code=500)
        duration = time.perf_counter() - start
        path = route_path(request)
        HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
        HTTP_DURATION.labels(path).observe(duration)
        fields = {"method": request.method, "path": path, "status": status,
                  "duration_ms": round(1000 * duration, 1)}
        if status >= 500:
            log.error("request", **fields)                # a server failure
        elif status >= 400:
            log.warning("request", **fields)              # the client sent something wrong
        elif path in PROBE_PATHS:
            log.debug("request", **fields)                # health checks and scrapes: noise at INFO
        else:
            log.info("request", **fields)
        response.headers["X-Request-ID"] = request_id
        structlog.contextvars.clear_contextvars()
        return response
