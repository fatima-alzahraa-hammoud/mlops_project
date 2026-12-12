"""Unit tests for the drift measure (app/drift.py): PSI, bins, page features, the window."""

import pytest
from PIL import Image

from app.drift import DRIFT_THRESHOLD, DriftMonitor, bin_shares, load_reference, page_features, psi

REFERENCE = {"features": {
    "brightness": {"edges": [0.25, 0.5, 0.75], "shares": [0.25, 0.25, 0.25, 0.25]},
    "contrast": {"edges": [0.1], "shares": [0.5, 0.5]},
    "ink_ratio": {"edges": [0.1], "shares": [0.5, 0.5]},
    "aspect_ratio": {"edges": [1.0], "shares": [0.0, 1.0]},
    "rule_mix": {"rules": ["A", "B"], "shares": [0.5, 0.5]},
}}


def test_psi_is_zero_for_the_same_distribution_and_grows_with_the_shift():
    same = psi([0.25] * 4, [0.25] * 4)
    small = psi([0.25] * 4, [0.30, 0.25, 0.25, 0.20])
    big = psi([0.25] * 4, [0.85, 0.05, 0.05, 0.05])
    assert same == 0 and 0 < small < 0.1 and big > DRIFT_THRESHOLD


def test_psi_handles_empty_bins():
    assert psi([0.5, 0.5], [1.0, 0.0]) > DRIFT_THRESHOLD     # finite, and clearly drift


def test_bin_shares_puts_values_in_the_right_bins():
    assert bin_shares([0.1, 0.3, 0.6, 0.9], [0.25, 0.5, 0.75]) == [0.25, 0.25, 0.25, 0.25]
    assert bin_shares([1.0, 1.0], [1.0]) == [0.0, 1.0]       # on an edge: the upper bin


def test_page_features_of_a_white_and_a_dark_page():
    white = page_features(Image.new("RGB", (640, 640), "white"))
    dark = page_features(Image.new("RGB", (400, 800), (20, 20, 20)))
    assert white["brightness"] == pytest.approx(1.0) and white["ink_ratio"] == 0
    assert white["aspect_ratio"] == 1
    assert dark["brightness"] < 0.1 and dark["ink_ratio"] == 1 and dark["aspect_ratio"] == 0.5


def test_monitor_recomputes_every_n_pages_and_flags_a_shift():
    updates = []
    monitor = DriftMonitor(REFERENCE, window=8, every=4, on_update=updates.append)
    normal = [{"brightness": b, "contrast": c, "ink_ratio": c, "aspect_ratio": 1.0}
              for b, c in ((0.1, 0.05), (0.4, 0.2), (0.6, 0.05), (0.9, 0.2))]
    for f, rules in zip(normal[:3], (["A"], ["B"], ["A"]), strict=True):
        assert monitor.observe(f, rules) is None                         # not yet 4 pages
    drift = monitor.observe(normal[3], ["B"])
    assert drift["brightness"] == 0 and drift["rule_mix"] < DRIFT_THRESHOLD and len(updates) == 1
    for _ in range(8):                                                   # now only dark, portrait pages
        monitor.observe({"brightness": 0.05, "contrast": 0.05, "ink_ratio": 0.9, "aspect_ratio": 0.7}, ["A"])
    assert monitor.latest["brightness"] > DRIFT_THRESHOLD and monitor.latest["aspect_ratio"] > DRIFT_THRESHOLD
    assert monitor.latest["rule_mix"] > DRIFT_THRESHOLD                   # only rule A any more


def test_monitor_without_reference_does_nothing():
    assert DriftMonitor(None).observe({"brightness": 1.0}, []) is None


def test_the_committed_reference_covers_every_feature():
    ref = load_reference()
    assert ref["dataset_version"] and ref["n_pages"] > 0
    assert set(ref["features"]) == {"brightness", "contrast", "ink_ratio", "aspect_ratio", "rule_mix"}
    for f in ref["features"].values():
        assert sum(f["shares"]) == pytest.approx(1.0, abs=1e-3)
