"""Adapters that run the repo's detectors, localizers and decoder on simulated or real traces, and score them.

Nothing here changes a detector, localizer or golden model. Every scoring number is accuracy against simulator
ground truth (or, for real sessions, consistency with the sorter), and is labelled that way.

Frozen configurations: the real_* detectors load ``reports/phase5/detector-v2.json`` (the ``v2`` entry) and the
integer reference ``V2_SPEC`` (fixed-v1.1). ``mearec_golden`` is ``scripts/detect_spikes`` on
``scripts/filter_iir`` (no CAR, 300-6000 Hz, negative 6 sigma), which is only frozen at 32 kHz.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

from edge.localize import LOCALIZATION_METHODS, get_localizer
from edge.localize.beamform import default_scan_grid_um
from edge.localize.common import fold_linear_probe_ambiguity
from edge.localize.template import default_training_xyz_um
from edge.types import ElectrodeArray, ElectrodeSite, Snippet, snippet_sample_counts
from scripts.detect_spikes import MAD_NORMAL_SCALE, DetectorConfig, detect_candidates, merge_channel_events
from scripts.filter_iir import IirConfig, design_sos
from scripts.phase5.detectors import P5Config, run_detector
from scripts.phase5.fixed_detector import V2_SPEC, adc_quantize, run_fixed
from simfactory.contracts import TRIAL_COLUMNS, Behavior
from simfactory.seeds import SeedTree
from simfactory.stats import binned_counts

DETECTORS = ("mearec_golden", "real_v2", "real_v2_fixed")
REAL_RATE_HZ = 30_000.0
MEAREC_RATE_HZ = 32_000.0
BANK_CHANNELS = 32
BANK_MERGE_MS = 0.5
BANK_RADIUS_UM = 100.0
MIN_NOISE_UV = 0.01
FROZEN_V2_PATH = Path(__file__).resolve().parents[1] / "reports" / "phase5" / "detector-v2.json"
PEAK_CHANNEL_METHOD = "peak_channel_position"
NULL_SHIFT_MS = 20.0
NULL_DROP_MS = 1.5
NULL_DROP_UM = 150.0
MIN_EVENTS_PER_NEURON = 5
MIN_TRIALS = 20
CHANCE_SHIFTS_MS = (37.3, 151.7, 463.1)
SNR_EDGES = (0.0, 3.0, 4.0, 5.0, 7.0, np.inf)
DECODE_WINDOW_S = 0.3
MOVE_WINDOW_S = 0.1
MOVE_BIN_S = 0.05
MOVE_LAGS = 5
MOVE_COMPONENTS = 40
CV_FOLDS = 5
CV_BLOCK_TRIALS = 10
RIDGE_LAMBDAS = tuple(10.0 ** np.arange(0, 7))


# ------------------------------------------------------------------ detection
@dataclass(frozen=True)
class Detections:
    sample: np.ndarray        # int64 [E] trough sample
    channel: np.ndarray       # int32 [E] channel index of the trough
    score_sigma: np.ndarray   # float64 [E] trough depth in units of the channel noise SD
    detector: str
    note: str

    def __len__(self) -> int:
        return int(self.sample.size)


def load_frozen_v2() -> P5Config:
    """The frozen detector-v2.0 float configuration, read from the frozen JSON (its ``v2`` entry)."""
    payload = json.loads(FROZEN_V2_PATH.read_text())
    return P5Config(**payload["configs"]["v2"])


def _active_channels(x: np.ndarray) -> np.ndarray:
    """Channels with a usable noise level. Dead or flat channels are masked out, as fixed_detector's ``active``."""
    base = np.median(x, axis=0)
    mad = np.median(np.abs(x - base), axis=0) / MAD_NORMAL_SCALE
    return mad > MIN_NOISE_UV


def _run_mearec_golden(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    filtered = signal.sosfilt(design_sos(IirConfig(sample_rate_hz=fs, highpass_hz=300.0, lowpass_hz=6000.0)), x, axis=0)
    base = np.median(filtered, axis=0)
    sigma = np.median(np.abs(filtered - base), axis=0) / MAD_NORMAL_SCALE
    keep = np.flatnonzero(sigma > 0)
    cfg = DetectorConfig(sample_rate_hz=fs, threshold_sigma=6.0)
    cands = detect_candidates(filtered[:, keep], base[keep], sigma[keep], cfg)
    merged = merge_channel_events(cands, cfg)
    sample = np.array([e.sample for e in merged], dtype=np.int64)
    channel = np.array([keep[e.channel] for e in merged], dtype=np.int64)
    score = np.array([e.normalized_amplitude for e in merged], dtype=np.float64)
    return sample, channel, score


def _run_real_v2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    events = run_detector(x, load_frozen_v2())["events"]
    return (np.array([e.sample for e in events], dtype=np.int64),
            np.array([e.channel for e in events], dtype=np.int64),
            np.array([e.normalized_amplitude for e in events], dtype=np.float64))


def _run_real_v2_fixed(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = adc_quantize(x, V2_SPEC)
    events = run_fixed(codes, V2_SPEC, active=np.ones(x.shape[1], dtype=bool))["events"]
    return (np.array([e.sample for e in events], dtype=np.int64),
            np.array([e.channel for e in events], dtype=np.int64),
            np.array([e.amp_q8 / 256.0 for e in events], dtype=np.float64))


def _dedupe_cross_bank(sample: np.ndarray, channel: np.ndarray, score: np.ndarray, bank: np.ndarray,
                       xyz_um: np.ndarray, fs: float) -> np.ndarray:
    """Non-maximum suppression across banks only. Returns the indices to keep (ascending).

    Two detections from different banks are duplicates when they lie within 0.5 ms and 100 um. The larger
    score survives; ties break on sample then channel, so the result is deterministic.
    """
    n = sample.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    window = int(round(BANK_MERGE_MS * fs / 1000.0))
    by_time = np.argsort(sample, kind="stable")
    sorted_s = sample[by_time]
    lo = np.searchsorted(sorted_s, sample - window, side="left")
    hi = np.searchsorted(sorted_s, sample + window, side="right")
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for k in range(lo[i], hi[i]):
            j = int(by_time[k])
            if j == i or bank[j] == bank[i]:
                continue
            if np.linalg.norm(xyz_um[channel[i]] - xyz_um[channel[j]]) <= BANK_RADIUS_UM:
                neighbours[i].append(j)
    order = np.lexsort((channel, sample, -score))
    suppressed = np.zeros(n, dtype=bool)
    kept: list[int] = []
    for i in order:
        if suppressed[i]:
            continue
        kept.append(int(i))
        for j in neighbours[i]:
            suppressed[j] = True
    return np.array(sorted(kept), dtype=np.int64)


def detect(trace_uv: np.ndarray, xyz_um: np.ndarray, fs: float, detector: str = "real_v2") -> Detections:
    """Run one detector on a [samples, channels] microvolt trace.

    Traces with more than 32 channels are split into consecutive banks of 32. Each bank is run on its own
    (dead channels masked), channels are mapped back to the full array, and cross-bank duplicates are removed.
    """
    if detector not in DETECTORS:
        raise ValueError(f"unknown detector {detector!r}; choose from {DETECTORS}")
    x = np.asarray(trace_uv, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("trace_uv must be a finite [samples, channels] array")
    xyz = np.asarray(xyz_um, dtype=np.float64)[:, :3]
    n_ch = x.shape[1]
    if xyz.shape[0] != n_ch:
        raise ValueError("xyz_um needs one row per channel")
    if detector.startswith("real") and abs(float(fs) - REAL_RATE_HZ) > 1e-9:
        raise ValueError(f"{detector} is frozen at 30 kHz, got fs={fs}")

    note = "frozen contract 30 kHz, 32 ch banks"
    if detector == "mearec_golden":
        note = "no CAR, 300-6000 Hz, negative 6 sigma; frozen contract is 32 kHz"
        if abs(float(fs) - MEAREC_RATE_HZ) > 1e-9:
            note += f"; fs={fs:g} Hz is not 32 kHz, so this is off-contract"
    elif detector == "real_v2":
        note = "detector-v2.0: 200-4500 Hz, median CAR, negative 4 sigma"
    else:
        note = "fixed-v1.1 integer reference: 200-4500 Hz, median CAR, 4 sigma"

    banks = [np.arange(s, min(s + BANK_CHANNELS, n_ch)) for s in range(0, n_ch, BANK_CHANNELS)]
    samples, channels, scores, banks_of = [], [], [], []
    for b, cols in enumerate(banks):
        sub = x[:, cols]
        local = np.flatnonzero(_active_channels(sub))
        if local.size == 0:
            continue
        sub = sub[:, local]
        if detector == "mearec_golden":
            s_idx, c_idx, score = _run_mearec_golden(sub, fs)
        elif detector == "real_v2":
            s_idx, c_idx, score = _run_real_v2(sub)
        else:
            s_idx, c_idx, score = _run_real_v2_fixed(sub)
        samples.append(s_idx)
        channels.append(cols[local][c_idx] if c_idx.size else np.empty(0, dtype=np.int64))
        scores.append(score)
        banks_of.append(np.full(s_idx.size, b, dtype=np.int64))

    if samples:
        s_all = np.concatenate(samples)
        c_all = np.concatenate(channels).astype(np.int64)
        v_all = np.concatenate(scores)
        b_all = np.concatenate(banks_of)
    else:
        s_all = c_all = b_all = np.empty(0, dtype=np.int64)
        v_all = np.empty(0, dtype=np.float64)
    if len(banks) > 1 and s_all.size:
        keep = _dedupe_cross_bank(s_all, c_all, v_all, b_all, xyz, fs)
        s_all, c_all, v_all = s_all[keep], c_all[keep], v_all[keep]
    order = np.lexsort((c_all, s_all))
    return Detections(sample=s_all[order].astype(np.int64), channel=c_all[order].astype(np.int32),
                      score_sigma=v_all[order].astype(np.float64), detector=detector, note=note)


# ------------------------------------------------------------------ matching
@dataclass(frozen=True)
class Matching:
    det_to_truth: np.ndarray        # int64 [D]; -1 = false positive
    truth_to_det: np.ndarray        # int64 [T]; -1 = missed
    det_sample: np.ndarray
    det_channel: np.ndarray
    truth_sample: np.ndarray
    truth_channel: np.ndarray
    site_xyz_um: np.ndarray
    fs: float
    tolerance_ms: float
    radius_um: float
    n_samples: int


def _assign(det_sample: np.ndarray, det_channel: np.ndarray, truth_sample: np.ndarray, truth_channel: np.ndarray,
            site_xyz_um: np.ndarray, tol_samples: int, radius_um: float) -> tuple[np.ndarray, np.ndarray]:
    nd, nt = det_sample.size, truth_sample.size
    det_to_truth = np.full(nd, -1, dtype=np.int64)
    truth_to_det = np.full(nt, -1, dtype=np.int64)
    if nd == 0 or nt == 0:
        return det_to_truth, truth_to_det
    order = np.argsort(det_sample, kind="stable")
    sorted_s = det_sample[order]
    lo = np.searchsorted(sorted_s, truth_sample - tol_samples, side="left")
    hi = np.searchsorted(sorted_s, truth_sample + tol_samples, side="right")
    candidates: list[tuple[int, int, int]] = []
    for j in range(nt):
        for k in range(lo[j], hi[j]):
            i = int(order[k])
            dist = float(np.linalg.norm(site_xyz_um[det_channel[i]] - site_xyz_um[truth_channel[j]]))
            if dist <= radius_um + 1e-9:
                candidates.append((abs(int(det_sample[i]) - int(truth_sample[j])), i, j))
    candidates.sort()
    for _, i, j in candidates:
        if det_to_truth[i] < 0 and truth_to_det[j] < 0:
            det_to_truth[i] = j
            truth_to_det[j] = i
    return det_to_truth, truth_to_det


def match_detections(det: Detections, truth_sample: np.ndarray, truth_xyz_um: np.ndarray,
                     truth_closest_channel: np.ndarray | None, xyz_um: np.ndarray, fs: float,
                     tolerance_ms: float = 0.5, radius_um: float = 100.0,
                     n_samples: int | None = None) -> Matching:
    """One-to-one greedy matching. Pairs must agree in time (<= tolerance) and in space.

    Space: the detection channel's site must lie within ``radius_um`` of the true neuron's closest site. If
    ``truth_closest_channel`` is None it is derived from ``truth_xyz_um``. Candidates are taken in order of |dt|
    (ties by detection then truth index), so the assignment is deterministic.
    """
    xyz = np.asarray(xyz_um, dtype=np.float64)[:, :3]
    t_s = np.asarray(truth_sample, dtype=np.int64).ravel()
    t_xyz = np.asarray(truth_xyz_um, dtype=np.float64).reshape(-1, 3)
    if t_xyz.shape[0] != t_s.size:
        raise ValueError("truth_xyz_um needs one row per truth spike")
    if truth_closest_channel is None:
        closest = np.argmin(np.linalg.norm(t_xyz[:, None, :] - xyz[None, :, :], axis=2), axis=1).astype(np.int64)
    else:
        closest = np.asarray(truth_closest_channel, dtype=np.int64).ravel()
    d_s = det.sample.astype(np.int64)
    d_c = det.channel.astype(np.int64)
    if n_samples is None:
        n_samples = int(max(d_s.max(initial=0), t_s.max(initial=0)) + 1)
    tol = int(round(tolerance_ms * fs / 1000.0))
    d2t, t2d = _assign(d_s, d_c, t_s, closest, xyz, tol, float(radius_um))
    return Matching(det_to_truth=d2t, truth_to_det=t2d, det_sample=d_s, det_channel=d_c, truth_sample=t_s,
                    truth_channel=closest, site_xyz_um=xyz, fs=float(fs), tolerance_ms=float(tolerance_ms),
                    radius_um=float(radius_um), n_samples=int(n_samples))


def _prf(tp: int, n_det: int, n_truth: int) -> tuple[float, float, float]:
    precision = tp / n_det if n_det else float("nan")
    recall = tp / n_truth if n_truth else float("nan")
    if not (np.isfinite(precision) and np.isfinite(recall)) or precision + recall == 0:
        return precision, recall, float("nan")
    return precision, recall, 2 * precision * recall / (precision + recall)


def detection_metrics(matching: Matching, truth_snr: np.ndarray | None = None) -> dict[str, object]:
    """Precision, recall and F1 against simulator ground truth, with a circular-shift chance level.

    Chance: truth sample times are shifted circularly (modulo ``n_samples``) by three fixed offsets and the same
    matching is repeated, so the spatial rule still applies. ``truth_snr`` is amplitude / noise SD per truth spike.
    """
    fs = matching.fs
    tp = int(np.count_nonzero(matching.det_to_truth >= 0))
    n_det = int(matching.det_to_truth.size)
    n_truth = int(matching.truth_to_det.size)
    precision, recall, f1 = _prf(tp, n_det, n_truth)

    matched_t = matching.truth_to_det >= 0
    timing_ms = np.abs(matching.det_sample[matching.truth_to_det[matched_t]] - matching.truth_sample[matched_t]) / fs
    timing_ms = timing_ms * 1000.0
    by_snr: dict[str, object] = {}
    if truth_snr is not None:
        snr = np.asarray(truth_snr, dtype=np.float64).ravel()
        if snr.size != n_truth:
            raise ValueError("truth_snr needs one value per truth spike")
        for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:]):
            sel = (snr >= lo) & (snr < hi)
            label = f"[{lo:g},{hi:g})"
            by_snr[label] = {"n_truth": int(np.count_nonzero(sel)),
                             "recall": float(np.count_nonzero(sel & matched_t) / np.count_nonzero(sel))
                             if np.any(sel) else float("nan")}

    shifts = []
    for ms in CHANCE_SHIFTS_MS:
        shift = int(round(ms * fs / 1000.0))
        shifted = (matching.truth_sample + shift) % matching.n_samples
        d2t, _ = _assign(matching.det_sample, matching.det_channel, shifted, matching.truth_channel,
                         matching.site_xyz_um, int(round(matching.tolerance_ms * fs / 1000.0)), matching.radius_um)
        tp_s = int(np.count_nonzero(d2t >= 0))
        p_s, r_s, f_s = _prf(tp_s, n_det, n_truth)
        shifts.append({"shift_ms": ms, "precision": p_s, "recall": r_s, "f1": f_s})
    chance = {
        "shifts_ms": list(CHANCE_SHIFTS_MS),
        "precision_mean": float(np.nanmean([s["precision"] for s in shifts])) if shifts else float("nan"),
        "recall_mean": float(np.nanmean([s["recall"] for s in shifts])) if shifts else float("nan"),
        "f1_mean": float(np.nanmean([s["f1"] for s in shifts])) if shifts else float("nan"),
        "per_shift": shifts,
    }
    return {
        "reference": "simulator ground truth",
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "counts": {"n_detections": n_det, "n_truth": n_truth, "true_positive": tp,
                   "false_positive": n_det - tp, "missed": n_truth - tp},
        "median_abs_timing_error_ms": float(np.median(timing_ms)) if timing_ms.size else float("nan"),
        "recall_by_snr": by_snr,
        "chance": chance,
    }


# -------------------------------------------------------------- localisation
def _event_window(trace: np.ndarray, sample: int, cols: np.ndarray, n_pre: int, n_post: int) -> np.ndarray:
    out = np.zeros((n_pre + n_post, cols.size), dtype=np.float64)
    lo = sample - n_pre
    hi = sample + n_post
    src_lo, src_hi = max(lo, 0), min(hi, trace.shape[0])
    if src_hi > src_lo:
        out[src_lo - lo:src_hi - lo] = trace[src_lo:src_hi][:, cols]
    return out


def _block_engine(method: str, block_xyz: np.ndarray, block_ids: np.ndarray):
    array = ElectrodeArray(tuple(ElectrodeSite(int(c), tuple(float(v) for v in block_xyz[k]))
                                 for k, c in enumerate(block_ids)), description="local block")
    if method == "amplitude":
        return get_localizer("amplitude")
    shift = np.array([0.0, float(block_xyz[:, 1].min()), 0.0])
    n_local = block_xyz.shape[0]
    if method == "template":
        return get_localizer("template", array=array, training_xyz_um=default_training_xyz_um(n_local) + shift)
    return get_localizer(method, array=array, grid_xyz_um=default_scan_grid_um(n_local) + shift)


def localize_events(trace_uv: np.ndarray, samples: np.ndarray, channels: np.ndarray, xyz_um: np.ndarray, fs: float,
                    method: str = "amplitude", baseline: bool = True, n_local: int = 32,
                    engine_cache: dict | None = None) -> np.ndarray:
    """Estimate one position per event with an existing engine. [E, 3] in probe micrometres, NaN if unavailable.

    Each event uses the ``n_local`` contiguous sites (in depth order) that contain its channel. Block starts are
    aligned to multiples of n_local/4, so only a few engines are built. The baseline is the Phase 9 convention
    (edge/phase9/improved.py): per-channel median of the first max(5, n_pre - 12) window samples, i.e. roughly
    -1.0 to -0.6 ms before the trough, subtracted before localizing. ``baseline=False`` uses the raw window.
    """
    if method not in LOCALIZATION_METHODS + (PEAK_CHANNEL_METHOD,):
        raise ValueError(f"unknown method {method!r}")
    x = np.asarray(trace_uv, dtype=np.float64)
    xyz = np.asarray(xyz_um, dtype=np.float64)[:, :3]
    s_arr = np.asarray(samples, dtype=np.int64).ravel()
    c_arr = np.asarray(channels, dtype=np.int64).ravel()
    out = np.full((s_arr.size, 3), np.nan)
    if method == PEAK_CHANNEL_METHOD:
        out[:] = xyz[c_arr]
        return out
    n_ch = xyz.shape[0]
    n_local = min(int(n_local), n_ch)
    depth_order = np.argsort(xyz[:, 1], kind="stable")
    depth_pos = np.empty(n_ch, dtype=np.int64)
    depth_pos[depth_order] = np.arange(n_ch)
    step = max(1, n_local // 4)
    n_pre, n_post = snippet_sample_counts(fs)
    k_base = max(5, n_pre - 12)
    cache = {} if engine_cache is None else engine_cache

    for e in range(s_arr.size):
        ch = int(c_arr[e])
        start = int(np.clip(((depth_pos[ch] - n_local // 2) // step) * step, 0, n_ch - n_local))
        cols = depth_order[start:start + n_local]
        window = _event_window(x, int(s_arr[e]), cols, n_pre, n_post)
        if baseline:
            window = window - np.median(window[:k_base], axis=0, keepdims=True)
        key = (method, start, n_local)
        if key not in cache:
            cache[key] = _block_engine(method, xyz[cols], cols)
        snippet = Snippet(event_id=e, t_sample=int(s_arr[e]), t0_sample=int(s_arr[e]) - n_pre,
                          sample_rate_hz=float(fs), channel_ids=tuple(int(c) for c in cols), voltages_uv=window,
                          electrode_xyz_um=xyz[cols], peak_channel=ch)
        est = cache[key].estimate(snippet)
        if est.available and est.xyz_um is not None:
            out[e] = est.xyz_um
    return out


def _is_linear(xyz_um: np.ndarray) -> bool:
    return bool(np.ptp(xyz_um[:, 0]) < 1e-6 and np.ptp(xyz_um[:, 2]) < 1e-6)


def _fold_rows(truth: np.ndarray, xyz_um: np.ndarray, linear: bool) -> np.ndarray:
    if not linear:
        return truth.copy()
    return np.array([fold_linear_probe_ambiguity(tuple(row), xyz_um) for row in truth], dtype=np.float64)


def _error_stats(est: np.ndarray, truth_folded: np.ndarray) -> dict[str, object]:
    ok = np.all(np.isfinite(est), axis=1)
    err3 = np.linalg.norm(est[ok] - truth_folded[ok], axis=1)
    axial = np.abs(est[ok, 1] - truth_folded[ok, 1])
    return {
        "n_valid": int(ok.sum()),
        "n_unavailable": int(ok.size - ok.sum()),
        "median_error_um": float(np.median(err3)) if err3.size else float("nan"),
        "p90_error_um": float(np.percentile(err3, 90)) if err3.size else float("nan"),
        "median_axial_error_um": float(np.median(axial)) if axial.size else float("nan"),
    }


def _within_neuron_spread(est: np.ndarray, neuron_key: np.ndarray,
                          truth: np.ndarray | None = None) -> dict[str, object]:
    """Median distance of each estimate to its neuron's mean estimate (neurons with >= 5 valid events).

    With ``truth`` (the true position at each event) the drift-corrected spread is measured instead: each estimate
    becomes est - truth + (the neuron's mean truth), so that a neuron moving along the probe does not inflate the
    spread.
    """
    dists: list[np.ndarray] = []
    n_neurons = 0
    for key in np.unique(neuron_key):
        idx = np.flatnonzero((neuron_key == key) & np.all(np.isfinite(est), axis=1))
        if idx.size < MIN_EVENTS_PER_NEURON:
            continue
        n_neurons += 1
        values = est[idx]
        if truth is not None:
            values = values - truth[idx] + truth[idx].mean(axis=0)
        dists.append(np.linalg.norm(values - values.mean(axis=0), axis=1))
    pooled = np.concatenate(dists) if dists else np.empty(0)
    return {"median_um": float(np.median(pooled)) if pooled.size else float("nan"),
            "p90_um": float(np.percentile(pooled, 90)) if pooled.size else float("nan"),
            "n_points": int(pooled.size), "n_neurons": n_neurons}


def _subsample(n: int, max_events: int, seed: int) -> np.ndarray:
    if n <= max_events:
        return np.arange(n)
    rng = SeedTree(int(seed)).rng("spikes", "localization_report")
    return np.sort(rng.choice(n, size=max_events, replace=False))


def localization_report(trace_uv: np.ndarray, events: Detections, truth_xyz_at_event: np.ndarray, xyz_um: np.ndarray,
                        fs: float, methods: tuple[str, ...] | list[str], seed: int = 0, max_events: int = 400,
                        truth_sample: np.ndarray | None = None,
                        truth_xyz_all_um: np.ndarray | None = None,
                        neuron_ids: np.ndarray | None = None) -> dict[str, object]:
    """Accuracy of each localizer against simulator ground truth, with a spike-free null control.

    * Real events: the detection samples. Events without truth (false positives, NaN rows) are skipped.
    * Null control: the same events shifted by +20 ms. A shifted event is dropped when a true spike lies within
      1.5 ms of it and its neuron is within 150 um of the event's detection channel (this needs ``truth_sample``
      and ``truth_xyz_all_um``; without them nothing is dropped and the report says so).
    * Errors use the truth folded with fold_linear_probe_ambiguity when the array is a linear probe.
    * Within-neuron spread: median distance to each neuron's mean estimate, neurons with >= 5 events. Neurons are
      identified by their truth position.
    * baseline on and off are reported separately. peak_channel_position ignores the trace and is reported once.
    * Neuron grouping: ``neuron_ids`` ([events], -1 = no match) when given, otherwise identical truth positions
      (which fails under probe drift). The method used is reported as ``neuron_grouping``. Within-neuron spread is
      reported raw (``within_neuron_spread_um``) and drift-corrected (``within_neuron_spread_drift_corrected_um``).
    """
    x = np.asarray(trace_uv, dtype=np.float64)
    xyz = np.asarray(xyz_um, dtype=np.float64)[:, :3]
    truth = np.asarray(truth_xyz_at_event, dtype=np.float64).reshape(-1, 3)
    if truth.shape[0] != len(events):
        raise ValueError("truth_xyz_at_event needs one row per event")
    bad = [m for m in methods if m not in LOCALIZATION_METHODS + (PEAK_CHANNEL_METHOD,)]
    if bad:
        raise ValueError(f"unknown methods {bad}")
    valid = np.flatnonzero(np.all(np.isfinite(truth), axis=1))
    chosen = valid[_subsample(valid.size, max_events, seed)]
    samples = events.sample[chosen].astype(np.int64)
    channels = events.channel[chosen].astype(np.int64)
    truth_c = truth[chosen]
    linear = _is_linear(xyz)
    truth_folded = _fold_rows(truth_c, xyz, linear)
    if neuron_ids is not None:
        ids = np.asarray(neuron_ids, dtype=np.int64).ravel()
        if ids.size != len(events):
            raise ValueError("neuron_ids needs one value per event")
        ids_c = ids[chosen]
        neuron_key = np.where(ids_c >= 0, ids_c, -1 - np.arange(ids_c.size))  # unmatched events stay singletons
        grouping = "neuron_ids"
    else:
        _, inverse = np.unique(truth_c, axis=0, return_inverse=True)
        neuron_key = np.asarray(inverse).ravel()
        grouping = "truth_position"

    shift = int(round(NULL_SHIFT_MS * fs / 1000.0))
    null_s = samples + shift
    keep_null = (null_s >= 0) & (null_s < x.shape[0])
    dropped = 0
    if truth_sample is not None and truth_xyz_all_um is not None:
        t_order = np.argsort(np.asarray(truth_sample, dtype=np.int64), kind="stable")
        t_sorted = np.asarray(truth_sample, dtype=np.int64)[t_order]
        t_xyz = np.asarray(truth_xyz_all_um, dtype=np.float64).reshape(-1, 3)[t_order]
        win = int(round(NULL_DROP_MS * fs / 1000.0))
        for i in np.flatnonzero(keep_null):
            lo = np.searchsorted(t_sorted, null_s[i] - win, side="left")
            hi = np.searchsorted(t_sorted, null_s[i] + win, side="right")
            if hi > lo and np.any(np.linalg.norm(t_xyz[lo:hi] - xyz[channels[i]], axis=1) <= NULL_DROP_UM):
                keep_null[i] = False
                dropped += 1
        null_note = "true spikes within 1.5 ms and 150 um of the detection channel removed"
    else:
        null_note = "no truth spike times passed: null events were not screened"
    null_idx = np.flatnonzero(keep_null)
    n_null_candidates = int(keep_null.size)

    methods_out: dict[str, object] = {}
    for method in methods:
        if method == PEAK_CHANNEL_METHOD:
            real_est = localize_events(x, samples, channels, xyz, fs, method=method)
            null_est = localize_events(x, null_s[null_idx], channels[null_idx], xyz, fs, method=method)
            methods_out[method] = _method_block(real_est, null_est, truth_folded, null_idx, neuron_key)
            continue
        cache: dict = {}
        per_base = {}
        for baseline in (True, False):
            real_est = localize_events(x, samples, channels, xyz, fs, method=method, baseline=baseline,
                                       engine_cache=cache)
            null_est = localize_events(x, null_s[null_idx], channels[null_idx], xyz, fs, method=method,
                                       baseline=baseline, engine_cache=cache)
            per_base["baseline_on" if baseline else "baseline_off"] = _method_block(
                real_est, null_est, truth_folded, null_idx, neuron_key)
        methods_out[method] = per_base

    return {
        "claim": "accuracy against simulator ground truth only",
        "fold_linear_probe_ambiguity": linear,
        "baseline_convention": "per-channel median of first max(5, n_pre-12) window samples (Phase 9)",
        "n_events_used": int(samples.size),
        "max_events": int(max_events),
        "seed": int(seed),
        "null_shift_ms": NULL_SHIFT_MS,
        "neuron_grouping": grouping,
        "null_screening": null_note,
        "n_null_candidates": n_null_candidates,
        "n_null_dropped": int(dropped),
        "n_null_used": int(null_idx.size),
        "methods": methods_out,
    }


def _method_block(real_est: np.ndarray, null_est: np.ndarray, truth_folded: np.ndarray, null_idx: np.ndarray,
                  neuron_key: np.ndarray) -> dict[str, object]:
    null_truth = truth_folded[null_idx]
    return {
        "real": {**_error_stats(real_est, truth_folded),
                 "within_neuron_spread_um": _within_neuron_spread(real_est, neuron_key),
                 "within_neuron_spread_drift_corrected_um": _within_neuron_spread(real_est, neuron_key,
                                                                                  truth_folded)},
        "null": {**_error_stats(null_est, null_truth),
                 "within_neuron_spread_um": _within_neuron_spread(null_est, neuron_key[null_idx]),
                 "within_neuron_spread_drift_corrected_um": _within_neuron_spread(
                     null_est, neuron_key[null_idx], null_truth)},
    }


# ------------------------------------------------------------------ decoding
def _window_counts(times_sorted: np.ndarray, ids_sorted: np.ndarray, n_units: int, starts: np.ndarray,
                   stops: np.ndarray) -> np.ndarray:
    lo = np.searchsorted(times_sorted, starts, side="left")
    hi = np.searchsorted(times_sorted, stops, side="right")
    out = np.zeros((starts.size, n_units), dtype=np.float64)
    for k in range(starts.size):
        if hi[k] > lo[k]:
            out[k] = np.bincount(ids_sorted[lo[k]:hi[k]], minlength=n_units)[:n_units]
    return out


def _ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Ridge with the penalty chosen by generalised cross-validation on the training rows only.

    ``y_train`` may hold several targets [rows, targets]; each target gets its own penalty. One thin SVD serves
    every target and penalty.
    """
    single = y_train.ndim == 1
    y = y_train[:, None] if single else y_train
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    y_mean = y.mean(axis=0)
    u, s, vt = np.linalg.svd((x_train - mu) / sd, full_matrices=False)
    projected = u.T @ (y - y_mean)
    total = np.sum((y - y_mean) ** 2, axis=0)
    n = x_train.shape[0]
    best_score = np.full(y.shape[1], np.inf)
    best_shrunk = np.zeros_like(projected)
    for lam in RIDGE_LAMBDAS:
        keep = s**2 / (s**2 + lam)
        residual = total - np.sum((2 * keep - keep**2)[:, None] * projected**2, axis=0)
        score = residual / max(n - 1.0 - float(keep.sum()), 1e-9) ** 2
        better = score < best_score
        best_score = np.where(better, score, best_score)
        best_shrunk[:, better] = ((s / (s**2 + lam))[:, None] * projected)[:, better]
    pred = ((x_test - mu) / sd) @ (vt.T @ best_shrunk) + y_mean
    return pred[:, 0] if single else pred


def _block_folds(n: int) -> np.ndarray:
    return (np.arange(n) // CV_BLOCK_TRIALS) % CV_FOLDS


def _classify_cv(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Interleaved 5-fold CV of a ridge classifier on +-1 labels. Returns accuracy, majority and shuffle accuracy."""
    fold = _block_folds(y.size)

    def run(labels: np.ndarray) -> tuple[float, float]:
        correct = majority = n_test = 0
        for k in np.unique(fold):
            te = fold == k
            tr = ~te
            if not np.any(tr) or not np.any(te):
                continue
            pred = np.sign(_ridge_fit_predict(x[tr], labels[tr], x[te]))
            pred[pred == 0] = 1
            correct += int(np.sum(pred == labels[te]))
            maj = 1.0 if np.mean(labels[tr] > 0) >= 0.5 else -1.0
            majority += int(np.sum(labels[te] == maj))
            n_test += int(te.sum())
        return correct / max(n_test, 1), majority / max(n_test, 1)

    acc, maj = run(y)
    shuffle_acc, _ = run(rng.permutation(y))
    return {"accuracy": float(acc), "majority_baseline_accuracy": float(maj),
            "label_shuffle_accuracy": float(shuffle_acc)}


def _principal_counts(counts: np.ndarray, n_keep: int) -> np.ndarray:
    """Leading principal components of the z-scored counts. Uses no labels, so it is fitted on every bin."""
    if counts.shape[1] <= n_keep:
        return counts
    sd = counts.std(axis=0)
    z = (counts - counts.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    _, vectors = np.linalg.eigh(z.T @ z)
    return z @ vectors[:, -n_keep:]


def _movement_decode(counts_bins: np.ndarray, targets: dict[str, np.ndarray]) -> dict[str, object]:
    n_bins, n_units = counts_bins.shape
    counts_bins = _principal_counts(counts_bins, MOVE_COMPONENTS)
    lags = range(-MOVE_LAGS, MOVE_LAGS + 1)
    feats = []
    for lag in lags:
        shifted = np.zeros_like(counts_bins)
        if lag >= 0:
            shifted[: n_bins - lag] = counts_bins[lag:]
        else:
            shifted[-lag:] = counts_bins[: n_bins + lag]
        feats.append(shifted)
    x = np.concatenate(feats, axis=1)
    edges = np.linspace(0, n_bins, CV_FOLDS + 1).astype(int)
    gap = 2 * MOVE_LAGS

    def cv_r2(ys: np.ndarray) -> np.ndarray:
        pred = np.full(ys.shape, np.nan)
        for k in range(CV_FOLDS):
            te = np.zeros(n_bins, dtype=bool)
            te[edges[k]:edges[k + 1]] = True
            tr = np.ones(n_bins, dtype=bool)
            tr[max(0, edges[k] - gap):min(n_bins, edges[k + 1] + gap)] = False
            if tr.sum() < 10 or te.sum() == 0:
                continue
            pred[te] = _ridge_fit_predict(x[tr], ys[tr], x[te])
        ok = np.isfinite(pred[:, 0])
        ss_res = np.sum((ys[ok] - pred[ok]) ** 2, axis=0)
        ss_tot = np.sum((ys[ok] - ys[ok].mean(axis=0)) ** 2, axis=0)
        return np.where(ss_tot > 0, 1.0 - ss_res / np.maximum(ss_tot, 1e-300), np.nan)

    shifts = [n_bins // 4, n_bins // 2, (3 * n_bins) // 4]
    out: dict[str, object] = {"available": True, "bin_s": MOVE_BIN_S, "lags_bins": [-MOVE_LAGS, MOVE_LAGS],
                              "components": int(min(n_units, MOVE_COMPONENTS)), "n_bins": int(n_bins), "gap_bins": gap,
                              "n_units": int(n_units)}
    names = list(targets)
    stacked = np.column_stack([np.roll(targets[name], shift) for name in names for shift in (0, *shifts)])
    scores = cv_r2(stacked).reshape(len(names), 1 + len(shifts))
    for name, row in zip(names, scores):
        out[f"r2_{name}"] = float(row[0])
        out[f"null_r2_{name}_median"] = float(np.nanmedian(row[1:])) if np.any(np.isfinite(row[1:])) else float("nan")
    return out


def decode_report(times_s: np.ndarray, ids: np.ndarray, n_units: int, behavior: Behavior,
                  trials: dict[str, np.ndarray] | None = None, seed: int = 0) -> dict[str, object]:
    """Stimulus side and choice from per-trial counts, plus movement regression from 50 ms bins.

    Side: counts in [stim_on, stim_on + 0.3 s). Choice: counts in [first_move - 0.1 s, first_move). Ridge classifier,
    interleaved 5-fold CV over blocks of 10 consecutive trials, with majority and label-shuffle controls.
    Movement: ridge regression of movement_speed_norm and movement_velocity_norm on counts at lags -5..+5 bins,
    contiguous 5-block CV with a 10-bin gap, and a circular-shift null. Returns available False with a reason when
    there are fewer than 20 usable trials.
    """
    tr = behavior.trials if trials is None else trials
    for col in ("stim_on_s", "first_move_s", "side", "choice"):
        if col not in tr:
            raise KeyError(f"trials lacks {col}; expected columns from {TRIAL_COLUMNS}")
    t = np.asarray(times_s, dtype=np.float64).ravel()
    u = np.asarray(ids, dtype=np.int64).ravel()
    order = np.argsort(t, kind="stable")
    t_sorted, u_sorted = t[order], u[order]
    rng = SeedTree(int(seed)).rng("behavior", "decode", "label_shuffle")
    duration = float(behavior.series.n * behavior.series.dt_s)
    report: dict[str, object] = {"n_units": int(n_units), "duration_s": duration}

    def trial_part(valid: np.ndarray, starts: np.ndarray, label: np.ndarray, win_s: float) -> dict[str, object]:
        n_valid = int(valid.sum())
        if n_valid < MIN_TRIALS:
            return {"available": False, "reason": f"{n_valid} usable trials; need at least {MIN_TRIALS}"}
        counts = _window_counts(t_sorted, u_sorted, n_units, starts[valid], starts[valid] + win_s)
        feats = counts / win_s
        y = np.where(label[valid] > 0, 1.0, -1.0)
        res = _classify_cv(feats, y, rng)
        return {"available": True, "n_trials": n_valid, **res}

    stim_on = np.asarray(tr["stim_on_s"], dtype=np.float64)
    side = np.asarray(tr["side"], dtype=np.float64)
    first_move = np.asarray(tr["first_move_s"], dtype=np.float64)
    choice = np.asarray(tr["choice"], dtype=np.float64)
    n_tr = stim_on.size
    side_valid = np.isfinite(stim_on) & np.isfinite(side) & (side != 0)
    stim_starts = np.where(np.isfinite(stim_on), stim_on, 0.0)
    report["stimulus_side"] = trial_part(side_valid, stim_starts, side, DECODE_WINDOW_S) \
        if n_tr else {"available": False, "reason": "no trials"}
    move_valid = np.isfinite(first_move) & np.isfinite(choice) & (choice != 0)
    move_stops = np.where(np.isfinite(first_move), first_move, 0.0)
    report["choice"] = trial_part(move_valid, move_stops - MOVE_WINDOW_S, choice, MOVE_WINDOW_S) \
        if n_tr else {"available": False, "reason": "no trials"}

    series = behavior.series
    if series.n < 2 or "movement_speed_norm" not in series.values or "movement_velocity_norm" not in series.values:
        report["movement"] = {"available": False, "reason": "behaviour series lacks movement_speed/velocity_norm"}
    else:
        counts_bins = binned_counts(t, u, n_units, duration, MOVE_BIN_S).astype(np.float64)
        centers = (np.arange(counts_bins.shape[0]) + 0.5) * MOVE_BIN_S
        targets = {
            "speed": np.interp(centers, series.t_s, series.values["movement_speed_norm"]),
            "velocity": np.interp(centers, series.t_s, series.values["movement_velocity_norm"]),
        }
        report["movement"] = _movement_decode(counts_bins, targets)
    return report
