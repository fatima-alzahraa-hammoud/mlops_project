"""The web app: upload a Quran page, get the Tajweed rules found on it.

Endpoints
    GET  /              the web page (upload, samples, boxes drawn on the page)
    POST /predict       image upload -> detections + the model version that made them
    GET  /model-info    which registered version is loaded (name, alias, version, tags)
    GET  /health        liveness: the process is up (always 200)
    GET  /ready         readiness: 200 only when the champion is loaded and warmed up
    POST /admin/reload  re-resolve the alias and load the new champion (needs ADMIN_TOKEN)
    GET  /samples       sample pages for the grader;  GET /samples/<name> one sample

All settings come from environment variables (twelve-factor, factor III):
    MLFLOW_TRACKING_URI  where the registry is            (default: sqlite:///mlflow.db, local only)
    MODEL_NAME           registered model name            (default: tajweed-pipeline)
    MODEL_ALIAS          alias to serve                   (default: champion)
    ADMIN_TOKEN          secret for /admin/reload         (unset = reload disabled)
    MAX_UPLOAD_MB        largest accepted upload          (default: 10)
    MAX_IMAGE_SIDE       largest accepted width/height    (default: 4096)
    SAMPLES_DIR          folder with sample pages         (default: samples)

Run locally:   uvicorn app.main:app --port 8000
"""

import io
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from app.model_service import ModelService

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tajweed.app")

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
SAMPLE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def create_app(service: ModelService | None = None, load_in_background: bool = True) -> FastAPI:
    """Build the app. Tests pass their own service (with a test registry)."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"
        log.warning("MLFLOW_TRACKING_URI not set, using the local sqlite:///mlflow.db")

    service = service or ModelService(os.environ.get("MODEL_NAME", "tajweed-pipeline"),
                                      os.environ.get("MODEL_ALIAS", "champion"))
    admin_token = os.environ.get("ADMIN_TOKEN")
    max_upload = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    max_side = int(os.environ.get("MAX_IMAGE_SIDE", "4096"))
    samples_dir = Path(os.environ.get("SAMPLES_DIR", "samples"))

    @asynccontextmanager
    async def lifespan(_app):
        # Load in a background thread: the server starts at once, /health answers,
        # and /ready says 503 until the model is really able to predict.
        if load_in_background:
            threading.Thread(target=service.load, daemon=True).start()
        else:
            service.load()
        yield

    app = FastAPI(title="Tajweed rule detection", version="0.1.0", lifespan=lifespan)
    app.state.service = service

    # ---------------- probes ----------------
    @app.get("/health")
    def health():
        return {"status": "alive"}

    @app.get("/ready")
    def ready():
        body = {"status": service.status, "model_name": service.model_name, "alias": service.alias}
        if service.current:
            body["model_version"] = service.current.version
        if service.error:
            body["error"] = service.error
        return JSONResponse(body, status_code=200 if service.is_ready else 503)

    @app.get("/model-info")
    def model_info():
        if service.current is None:
            raise HTTPException(503, f"no model loaded yet (status: {service.status})")
        return service.current.info()

    # ---------------- prediction ----------------
    @app.post("/predict")
    def predict(file: UploadFile = File(...)):
        # `def`, not `async def`: FastAPI runs it in a thread pool, so a slow
        # prediction does not block /health and /ready.
        if not service.is_ready:
            raise HTTPException(503, "model not ready")

        data = file.file.read(max_upload + 1)
        if len(data) == 0:
            raise HTTPException(400, "empty file")
        if len(data) > max_upload:
            raise HTTPException(413, f"file larger than {max_upload // (1024 * 1024)} MB")
        try:
            with Image.open(io.BytesIO(data)) as img:
                # check format and size BEFORE decoding: a huge image is rejected cheaply
                if img.format not in ALLOWED_FORMATS:
                    raise HTTPException(400, f"unsupported image format {img.format}, use JPEG or PNG")
                width, height = img.size
                if width < 32 or height < 32:
                    raise HTTPException(400, f"image too small ({width}x{height}), at least 32x32")
                if max(width, height) > max_side:
                    raise HTTPException(
                        400, f"image too large ({width}x{height}), at most {max_side} px per side")
                # decode every pixel now: verify() only reads the header, so a cut-off
                # JPEG would pass it and then crash inside the model with a 500
                img.load()
        except HTTPException:
            raise  # our own clear messages (format, size) pass through unchanged
        except Exception:
            # ANY failure to open or decode an upload is the client's bad file, not a
            # server error. Not only PIL's own errors: ultralytics replaces Image.open
            # with a version that tries to import an optional HEIF plugin for unknown
            # files and raises ModuleNotFoundError when it is missing (found in Docker).
            log.info("rejected an upload that is not a valid image", exc_info=True)
            raise HTTPException(400, "the file is not a valid image") from None

        start = time.time()
        detections, model = service.predict(data)
        return {
            "model_name": model.name,
            "model_version": model.version,
            "image_size": [width, height],
            "n_detections": len(detections),
            "detections": detections,
            "latency_ms": round(1000 * (time.time() - start), 1),
        }

    # ---------------- admin ----------------
    @app.post("/admin/reload")
    def admin_reload(authorization: str | None = Header(default=None)):
        if not admin_token:
            raise HTTPException(403, "reload is disabled (ADMIN_TOKEN not set)")
        expected = f"Bearer {admin_token}"
        if authorization is None or not secrets.compare_digest(authorization, expected):
            raise HTTPException(401, "invalid or missing token")
        result = service.reload()
        return JSONResponse(result, status_code=200 if result["reloaded"] else 500)

    # ---------------- web page and samples ----------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    def list_samples() -> list[str]:
        if not samples_dir.is_dir():
            return []
        return sorted(p.name for p in samples_dir.iterdir() if p.suffix.lower() in SAMPLE_SUFFIXES)

    @app.get("/samples")
    def samples():
        return {"samples": list_samples()}

    @app.get("/samples/{name}")
    def sample(name: str):
        if name not in list_samples():   # only files from the list: no ../ tricks
            raise HTTPException(404, "no such sample")
        return FileResponse(samples_dir / name)

    return app


app = create_app()
