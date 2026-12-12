"""Holds the model the app serves, and knows whether it is ready.

States:
    loading  -> the champion is being resolved and loaded (/ready = 503)
    ready    -> loaded AND a warm-up prediction worked (/ready = 200)
    failed   -> loading or warm-up failed (/ready = 503, error explains why)

Reload (after a promotion or a rollback) loads the new version NEXT TO the old
one. Only when the new one passes its warm-up do we swap. If it fails, the app
keeps serving the old model: a bad model change never takes the app down.
"""

import io
import threading
import time

import pandas as pd
import structlog
from PIL import Image

from tajweed.registry import LoadedModel, load_by_alias

log = structlog.get_logger("tajweed.model_service")


def warmup_image_bytes() -> bytes:
    """A blank white 640x640 page. Predicting on it runs the whole code path
    (decode, detector, crop, CNN) without shipping any dataset image in the app."""
    buf = io.BytesIO()
    Image.new("RGB", (640, 640), "white").save(buf, format="JPEG")
    return buf.getvalue()


class ModelService:

    def __init__(self, model_name: str, alias: str, loader=load_by_alias):
        self.model_name = model_name
        self.alias = alias
        self._loader = loader              # injectable, so tests can use a test registry
        self._current: LoadedModel | None = None
        self.status = "loading"
        self.error: str | None = None
        self._reload_lock = threading.Lock()   # one load/reload at a time

    # ---------- loading ----------
    def _load_and_warm_up(self) -> LoadedModel:
        start = time.time()
        loaded = self._loader(self.model_name, self.alias)
        result = loaded.model.predict(pd.DataFrame({"image": [warmup_image_bytes()]}))
        if not isinstance(result, list) or len(result) != 1:
            raise RuntimeError(f"warm-up prediction returned an unexpected result: {result!r}")
        log.info("model_loaded", model_name=loaded.name, model_version=str(loaded.version), alias=self.alias,
                 load_seconds=round(time.time() - start, 1))
        return loaded

    def load(self) -> None:
        """First load, at startup."""
        with self._reload_lock:
            self.status = "loading"
            try:
                self._current = self._load_and_warm_up()
                self.status, self.error = "ready", None
            except Exception as exc:  # any failure means "not ready"
                log.exception("model_load_failed", model_name=self.model_name, alias=self.alias)
                self.status, self.error = "failed", f"{type(exc).__name__}: {exc}"

    def reload(self) -> dict:
        """Resolve the alias again. Swap only if the new model works."""
        with self._reload_lock:
            old_version = self._current.version if self._current else None
            try:
                new = self._load_and_warm_up()
            except Exception as exc:
                log.exception("model_reload_failed", kept_version=old_version)
                if self._current is None:
                    self.status, self.error = "failed", f"{type(exc).__name__}: {exc}"
                return {"reloaded": False, "error": f"{type(exc).__name__}: {exc}",
                        "serving_version": old_version}
            self._current = new
            self.status, self.error = "ready", None
            return {"reloaded": True, "previous_version": old_version, "serving_version": new.version}

    # ---------- serving ----------
    @property
    def is_ready(self) -> bool:
        return self.status == "ready" and self._current is not None

    @property
    def current(self) -> LoadedModel | None:
        return self._current

    def predict(self, image_bytes: bytes) -> tuple[list[dict], LoadedModel]:
        # take a reference first: if a reload swaps the model meanwhile, this
        # request still uses one model and reports that model's version
        model = self._current
        if model is None:
            raise RuntimeError("model not loaded")
        result = model.model.predict(pd.DataFrame({"image": [image_bytes]}))
        return result[0], model
