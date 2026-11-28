"""Phase 16 detector candidates: reductions to v2.1, whitening, matched filter and the two-stage gate."""

import numpy as np

from scripts.phase5.detectors import merge_nms, run_detector
from scripts.phase7.hybrid import denoise, inject
from scripts.phase16.detectors16 import (D16, V2, V21, build_kernel, fast_nms, fit_logistic, front_end, run16,
                                         zca_matrix)

COORDS = np.stack([np.zeros(32), 20.0 * np.arange(32), np.zeros(32)], axis=1)


def _template(peak_channel=10):
    t = np.arange(90)
    pulse = -np.exp(-0.5 * ((t - 30) / 3.0) ** 2) + 0.25 * np.exp(-0.5 * ((t - 42) / 6.0) ** 2)
    tmpl = np.zeros((90, 32))
    for c, gain in ((peak_channel, 1.0), (peak_channel - 1, 0.45), (peak_channel + 1, 0.45)):
        tmpl[:, c] = 100.0 * gain * pulse
    return denoise(tmpl)


def _hybrid(seed=0, n_inj=60, amp=(6.0, 8.0), noise=5.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, noise, size=(30_000, 32))
    sigma = run_detector(v, V2, COORDS)["sigma"]
    lib = [{"template": _template(10)}, {"template": _template(22)}]
    hyb, truth = inject(v, lib, sigma, V2, rng, n_inj, amp_range=amp)
    return v, hyb, truth, lib


def test_all_options_off_equals_v21():
    _, hyb, _, _ = _hybrid(1)
    a = run_detector(hyb, V21, COORDS)["events"]
    b = run16(hyb, D16(), COORDS)["events"]
    assert a == b and len(a) > 0


def test_fast_nms_equals_merge_nms():
    _, hyb, _, _ = _hybrid(2)
    cands = run_detector(hyb, V21.replace(threshold_sigma=3.0), COORDS)["candidates"]
    assert fast_nms(cands, COORDS, V21) == merge_nms(cands, COORDS, V21)


def test_whitening_matrix_is_near_identity_on_white_noise():
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 4.0, size=(60_000, 32))
    w = zca_matrix(x, np.zeros(32), np.full(32, 4.0), eps_rel=0.01, clip_sigma=4.0)
    assert np.allclose(w, np.eye(32), atol=0.05)


def test_whitening_decorrelates_correlated_noise():
    rng = np.random.default_rng(4)
    common = rng.normal(0.0, 3.0, size=(60_000, 1))
    x = rng.normal(0.0, 2.0, size=(60_000, 32)) + common
    w = zca_matrix(x, np.zeros(32), x.std(axis=0), eps_rel=1e-6, clip_sigma=6.0)
    c = np.corrcoef(((x - x.mean(0)) @ w.T).T)
    assert np.abs(c[~np.eye(32, dtype=bool)]).max() < 0.05


def test_matched_filter_recovers_injected_spikes_at_the_trough():
    _, hyb, truth, lib = _hybrid(5)
    kernel = build_kernel([u["template"] for u in lib])
    ev = run16(hyb, D16(mf=True, mf_neighbor_weight=0.5), COORDS, kernel=kernel)["events"]
    s = np.array([e.sample for e in ev])
    hits = sum(np.min(np.abs(s - t)) <= 3 for t in truth["sample"])
    assert hits >= 0.95 * len(truth["sample"])


def test_two_stage_without_classifier_keeps_only_strong_candidates():
    _, hyb, _, _ = _hybrid(6, amp=(3.0, 6.0))
    a = run16(hyb, D16(two_stage=True), COORDS)       # no model: sub-keep_sigma candidates are dropped
    assert all(e.normalized_amplitude >= 4.0 for e in a["events"])
    assert len(a["candidates"]) > len(a["events"])


def test_logistic_separates_simple_classes_and_is_deterministic():
    rng = np.random.default_rng(7)
    x = np.vstack([rng.normal(1.0, 1.0, (200, 5)), rng.normal(-1.0, 1.0, (400, 5))])
    y = np.r_[np.ones(200), np.zeros(400)]
    m1, m2 = fit_logistic(x, y), fit_logistic(x, y)
    acc = ((m1.score(x) > 0) == (y > 0)).mean()
    assert acc > 0.9 and np.allclose(m1.w, m2.w)


def test_front_end_whitened_sigma_is_finite():
    _, hyb, _, _ = _hybrid(8)
    fe = front_end(hyb, D16(whiten=True), COORDS)
    assert np.isfinite(fe["sd"]).all() and (fe["sd"] > 0).all()


def test_mlp_gate_round_trip_and_five_contact_features():
    from scripts.phase16.detectors16 import MLPGate, load_gate
    rng = np.random.default_rng(9)
    _, hyb, _, _ = _hybrid(9, amp=(3.0, 6.0))
    g = MLPGate(rng.normal(size=(160, 8)), rng.normal(size=8), rng.normal(size=8), 0.1, np.zeros(160), np.ones(160), 5)
    g2 = load_gate(g.as_dict())
    x = rng.normal(size=(20, 160))
    assert np.allclose(g.score(x), g2.score(x)) and isinstance(g2, MLPGate)
    out = run16(hyb, D16(two_stage=True, clf_threshold=-1e9), COORDS, model=g)   # accept every candidate
    kept = run16(hyb, D16(two_stage=True, clf_threshold=-1e9, low_sigma=3.0), COORDS, model=g2)
    assert out["events"] == kept["events"] and len(out["events"]) >= len(run16(hyb, D16(), COORDS)["events"])


def test_phase_surrogate_keeps_spectra_and_destroys_spikes():
    from scripts.phase16.noise16 import phase_surrogate
    rng = np.random.default_rng(10)
    common = rng.normal(0.0, 3.0, size=(30_000, 1))
    noise = rng.normal(0.0, 5.0, size=(30_000, 32)) + common
    s = phase_surrogate(noise, np.random.default_rng(1))
    a, b = np.abs(np.fft.rfft(noise - noise.mean(0), axis=0)), np.abs(np.fft.rfft(s - s.mean(0), axis=0))
    assert np.allclose(a, b, rtol=1e-6, atol=1e-6)                                   # every power spectrum kept
    assert np.allclose(np.corrcoef(noise.T), np.corrcoef(s.T), atol=0.03)            # cross-contact correlation kept
    # spike-free noise: the surrogate gives the same false-detection rate as the original (within sampling error)
    n_o = len(run16(noise, D16(), COORDS)["events"])
    n_s = len(run16(s, D16(), COORDS)["events"])
    assert abs(n_o - n_s) <= 4 * np.sqrt(max(n_o, 1)) + 5
    # injected spikes are not reproduced as spikes
    _, hyb, truth, _ = _hybrid(11, amp=(10.0, 12.0))
    ev = run16(phase_surrogate(hyb, np.random.default_rng(2)), D16(), COORDS)["events"]
    t = np.array([e.sample for e in ev]) if ev else np.array([-10 ** 9])
    assert np.mean([np.min(np.abs(t - x)) <= 3 for x in truth["sample"]]) < 0.2
