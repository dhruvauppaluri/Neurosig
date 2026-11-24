"""The hybrid injector must put spikes where its truth says, at the amplitude it says."""

import numpy as np

from scripts.phase7.hybrid import CONFIGS, denoise, inject
from scripts.phase5.detectors import run_detector

V2 = CONFIGS["v2"]


def _template(n_channels=32, peak_channel=5):
    t = np.arange(90)
    pulse = -np.exp(-0.5 * ((t - 30) / 3.0) ** 2) + 0.25 * np.exp(-0.5 * ((t - 42) / 6.0) ** 2)
    tmpl = np.zeros((90, n_channels))
    for c, gain in ((peak_channel, 1.0), (peak_channel - 1, 0.45), (peak_channel + 1, 0.45)):
        tmpl[:, c] = 100.0 * gain * pulse
    return tmpl


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 5.0, size=(30_000, 32))
    coords = np.stack([np.zeros(32), 20.0 * np.arange(32), np.zeros(32)], axis=1)
    run = run_detector(v, V2, coords)
    library = [{"template": denoise(_template()), "n": 100}]
    return rng, v, coords, run["sigma"], library


def test_truth_time_contact_and_amplitude():
    rng, v, coords, sigma, library = _setup()
    hybrid, truth = inject(v, library, sigma, V2, rng, n_inj=12, amp_range=(8.0, 10.0))
    assert len(truth["sample"]) == 12
    events = run_detector(hybrid, V2, coords)["events"]
    ratios = []
    for s, c, a in zip(truth["sample"], truth["contact"], truth["amp"]):
        near = [e for e in events if abs(e.sample - s) <= 2]
        assert near, f"no event near injected spike at {s}"
        best = max(near, key=lambda e: e.normalized_amplitude)
        assert abs(coords[best.channel, 1] - coords[c, 1]) <= 60.0
        ratios.append(best.normalized_amplitude / a)
    assert 0.8 < float(np.median(ratios)) < 1.25, ratios


def test_truth_contact_is_the_peak_contact():
    rng, v, coords, sigma, library = _setup(1)
    _, truth = inject(v, library, sigma, V2, rng, n_inj=5, amp_range=(5.0, 6.0))
    assert set(truth["contact"].tolist()) <= {4, 5, 6}
    assert (truth["contact"] == 5).all()


def test_injection_is_deterministic_and_leaves_input_untouched():
    rng, v, coords, sigma, library = _setup(2)
    before = v.copy()
    h1, t1 = inject(v, library, sigma, V2, np.random.default_rng(3), n_inj=8)
    h2, t2 = inject(v, library, sigma, V2, np.random.default_rng(3), n_inj=8)
    assert np.array_equal(v, before)
    assert np.array_equal(h1, h2) and np.array_equal(t1["sample"], t2["sample"])
