"""Data drift: do the pages users send still look like the pages the model was trained on?

A model is only as good as the match between its training data and real traffic. Drift is
measured, per feature, between the training pages (the reference) and the most recent pages
the app received, with the Population Stability Index (PSI):

    PSI = sum over bins of (recent% - reference%) * ln(recent% / reference%)
    < 0.10 no real change,  0.10-0.20 moderate,  >= 0.20 significant drift (DRIFT_THRESHOLD)

Features (cheap, measured on every uploaded page, never stored):
    brightness    mean grey level of the page (0 = black, 1 = white)
    contrast      spread of the grey levels
    ink_ratio     share of dark pixels (the text)
    aspect_ratio  width / height
    rule_mix      which rules the model finds (shares of the 8 rules); a prediction drift

The reference (app/drift_reference.json) is built from the training pages of the dataset
version the champion was trained on, by ml/drift_profile.py. Drift is recalculated every
DRIFT_EVERY pages over the last DRIFT_WINDOW pages, and exposed as the feature_drift metric.
"""

import json
import math
import threading
from collections import Counter, deque
from pathlib import Path

import numpy as np
from PIL import Image

DRIFT_THRESHOLD = 0.20
NUMERIC_FEATURES = ("brightness", "contrast", "ink_ratio", "aspect_ratio")
REFERENCE_PATH = Path(__file__).parent / "drift_reference.json"
_EPS = 1e-4          # an empty bin counts as 0.01 %, so ln() stays finite


def page_features(image: Image.Image) -> dict:
    """The numeric features of one page (on a small grey copy: about 1 ms)."""
    width, height = image.size
    grey = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32) / 255.0
    return {"brightness": float(grey.mean()), "contrast": float(grey.std()),
            "ink_ratio": float((grey < 0.5).mean()), "aspect_ratio": width / height}


def psi(reference: list[float], recent: list[float]) -> float:
    """PSI between two distributions given as shares per bin (same bins)."""
    total = 0.0
    for e, a in zip(reference, recent, strict=True):
        e, a = max(e, _EPS), max(a, _EPS)
        total += (a - e) * math.log(a / e)
    return total


def bin_shares(values, edges: list[float]) -> list[float]:
    """Share of the values in each bin; edges are the inner bin limits (len(edges) + 1 bins)."""
    counts = np.bincount(np.searchsorted(edges, np.asarray(values, dtype=float), side="right"),
                         minlength=len(edges) + 1)
    return (counts / max(1, counts.sum())).tolist()


def load_reference(path: Path = REFERENCE_PATH) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class DriftMonitor:
    """Keeps the features of the last `window` pages and recomputes the drift every `every` pages."""

    def __init__(self, reference: dict | None, window: int = 200, every: int = 50, on_update=None):
        self.reference = reference
        self.window, self.every = window, every
        self.on_update = on_update            # called with {feature: psi} after each recalculation
        self._pages = deque(maxlen=window)    # (features, rules found on the page)
        self._since = 0
        self._lock = threading.Lock()
        self.latest: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return self.reference is not None

    def observe(self, features: dict, rules: list[str]) -> dict | None:
        """Record one page; returns the new drift values when they were just recalculated."""
        if not self.enabled:
            return None
        with self._lock:
            self._pages.append((features, rules))
            self._since += 1
            if self._since < self.every or len(self._pages) < self.every:
                return None
            self._since = 0
            pages = list(self._pages)
        drift = self.compute(pages)
        self.latest = drift
        if self.on_update:
            self.on_update(drift)
        return drift

    def compute(self, pages) -> dict:
        ref = self.reference["features"]
        drift = {}
        for name in NUMERIC_FEATURES:
            recent = bin_shares([f[name] for f, _ in pages], ref[name]["edges"])
            drift[name] = round(psi(ref[name]["shares"], recent), 4)
        rules = ref["rule_mix"]["rules"]
        found = Counter(r for _, page_rules in pages for r in page_rules)
        if sum(found.values()) > 0:
            recent = [found[r] / sum(found.values()) for r in rules]
            drift["rule_mix"] = round(psi(ref["rule_mix"]["shares"], recent), 4)
        return drift
