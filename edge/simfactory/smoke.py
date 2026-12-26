"""Detector and localizer smoke tests against simulator ground truth.

Synthetic localization error is accuracy only against the factory's own
ground-truth positions. Baseline subtraction and a spike-free null control
are mandatory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.coords import euclidean_um
from edge.localize import AmplitudeLocalizer
from edge.localize.common import fold_linear_probe_ambiguity
from edge.simfactory.session import GeneratedSession
from edge.snippets import extract_snippet
from edge.types import Snippet, snippet_sample_counts
from scripts.detect_spikes import match_events
from scripts.real_detector import detect_real, frozen_real_detector


def subtract_pre_event_baseline(snippet: Snippet) -> Snippet:
    """Pre-event median baseline subtraction, matching the Phase 9 rule."""
    voltages = np.asarray(snippet.voltages_uv, dtype=np.float64).copy()
    k = max(5, snippet.n_pre - 12)
    voltages -= np.median(voltages[:k], axis=0, keepdims=True)
    return Snippet(
        snippet.event_id,
        snippet.t_sample,
        snippet.t0_sample,
        snippet.sample_rate_hz,
        snippet.channel_ids,
        voltages,
        snippet.electrode_xyz_um,
        snippet.peak_channel,
        snippet.ground_truth_xyz_um,
    )


def _truth_xyz_at_spike(session: GeneratedSession, spike_index: int) -> tuple[float, float, float]:
    neuron_id = int(session.spikes.neuron_ids[spike_index])
    neuron = session.neurons[neuron_id]
    sample = int(session.spikes.samples[spike_index])
    xyz = (
        float(neuron.xyz_um[0]),
        float(neuron.xyz_um[1] + session.drift_um[sample]),
        float(neuron.xyz_um[2]),
    )
    return fold_linear_probe_ambiguity(xyz, session.electrode_xyz_um)


def run_detector_smoke(session: GeneratedSession) -> dict[str, Any]:
    """Run the existing real-AP detector. Do not mix with the MEArec/RTL detector."""
    config = frozen_real_detector(session.sample_rate_hz)
    result = detect_real(np.asarray(session.trace_uv, dtype=np.float64), config)
    resolvable = session.resolvable_mask()
    truth_resolvable_s = session.spikes.times_s[resolvable]
    truth_all_s = session.spikes.times_s
    _, metrics_resolvable = match_events(
        result["events"], truth_resolvable_s, config.detector_config()
    )
    _, metrics_all = match_events(result["events"], truth_all_s, config.detector_config())
    return {
        "detector": "scripts.real_detector.detect_real",
        "detector_config": "frozen_real_detector",
        "note": (
            "Metrics are against simulator ground truth. "
            "This is not an IBL sorter comparison and not the MEArec/RTL detector. "
            "Background units are in the all-spike table and flagged is_background."
        ),
        "n_detections": int(result["merged_detections"]),
        "n_resolvable_truth": int(truth_resolvable_s.size),
        "n_background_truth": int(np.count_nonzero(session.spikes.is_background)),
        "n_all_truth": int(truth_all_s.size),
        "artifact_rejected_candidates": int(result["artifact_rejected_candidates"]),
        "metrics_vs_resolvable_ground_truth": metrics_resolvable,
        "metrics_vs_all_ground_truth": metrics_all,
        "metrics_vs_synthetic_ground_truth": metrics_resolvable,
        "events": result["events"],
    }


def _localize_times(
    session: GeneratedSession,
    samples: list[int],
    truths: list[tuple[float, float, float] | None],
    *,
    baseline: bool,
) -> list[dict[str, Any]]:
    localizer = AmplitudeLocalizer()
    rows = []
    n_samples = session.trace_uv.shape[0]
    for event_id, (sample, truth) in enumerate(zip(samples, truths)):
        if sample < 0 or sample >= n_samples:
            continue
        snippet = extract_snippet(
            np.asarray(session.trace_uv, dtype=np.float64),
            int(sample),
            session.probe,
            event_id=event_id,
            sample_rate_hz=session.sample_rate_hz,
            ground_truth_xyz_um=truth,
        )
        if baseline:
            snippet = subtract_pre_event_baseline(snippet)
        estimate = localizer.estimate(snippet)
        error = None
        if estimate.available and estimate.xyz_um is not None and truth is not None:
            error = euclidean_um(estimate.xyz_um, truth)
        rows.append(
            {
                "event_id": event_id,
                "t_sample": int(sample),
                "available": bool(estimate.available),
                "xyz_um": None if estimate.xyz_um is None else list(estimate.xyz_um),
                "truth_xyz_um": None if truth is None else list(truth),
                "error_um": error,
            }
        )
    return rows


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


NULL_MIN_GAP_MS = 3.0


def snippet_window_contains_spike(
    spike_samples: np.ndarray,
    t_sample: int,
    *,
    sample_rate_hz: float,
) -> bool:
    """True when a ground-truth spike falls in ``[t - 1.0 ms, t + 1.5 ms)``."""
    n_pre, n_post = snippet_sample_counts(sample_rate_hz)
    start = int(t_sample) - int(n_pre)
    stop = int(t_sample) + int(n_post)
    samples = np.asarray(spike_samples)
    return bool(np.any((samples >= start) & (samples < stop)))


def choose_spike_free_null_samples(
    session: GeneratedSession,
    spike_samples: list[int],
    *,
    null_shift_ms: float = 20.0,
) -> list[int]:
    """Pick null times whose snippet window contains no ground-truth spike.

    A +``null_shift_ms`` shift is kept only when that window is spike-free and
    inside the recording. Otherwise the nearest replacement at least 3 ms from
    every ground-truth spike is used, with the full snippet window in bounds.
    """
    fs = float(session.sample_rate_hz)
    n_samples = int(session.trace_uv.shape[0])
    n_pre, n_post = snippet_sample_counts(fs)
    shift = int(round(null_shift_ms * fs / 1000.0))
    min_gap = int(round(NULL_MIN_GAP_MS * fs / 1000.0))
    truth = np.asarray(session.spikes.samples, dtype=np.int64)
    used: set[int] = set()

    def in_recording(t_sample: int) -> bool:
        return 0 <= t_sample < n_samples

    def full_window_in_bounds(t_sample: int) -> bool:
        return t_sample - n_pre >= 0 and t_sample + n_post <= n_samples

    def far_from_every_spike(t_sample: int) -> bool:
        if truth.size == 0:
            return True
        return int(np.min(np.abs(truth - t_sample))) >= min_gap

    def preferred_ok(t_sample: int) -> bool:
        return (
            t_sample not in used
            and in_recording(t_sample)
            and not snippet_window_contains_spike(truth, t_sample, sample_rate_hz=fs)
        )

    def replacement_ok(t_sample: int) -> bool:
        return (
            t_sample not in used
            and full_window_in_bounds(t_sample)
            and far_from_every_spike(t_sample)
            and not snippet_window_contains_spike(truth, t_sample, sample_rate_hz=fs)
        )

    chosen: list[int] = []
    for sample in spike_samples:
        preferred = int(sample) + shift
        pick: int | None = preferred if preferred_ok(preferred) else None
        if pick is None:
            origin = preferred if in_recording(preferred) else min(max(preferred, 0), n_samples - 1)
            for delta in range(0, n_samples):
                candidates = (origin,) if delta == 0 else (origin + delta, origin - delta)
                for cand in candidates:
                    if replacement_ok(int(cand)):
                        pick = int(cand)
                        break
                if pick is not None:
                    break
        if pick is None:
            continue
        used.add(pick)
        chosen.append(pick)
    return chosen


def run_localizer_smoke(
    session: GeneratedSession,
    *,
    max_events: int = 40,
    null_shift_ms: float = 20.0,
) -> dict[str, Any]:
    """Localize isolated resolvable spikes with baseline subtraction and a null."""
    resolvable_idx = np.flatnonzero(session.resolvable_mask())
    samples = session.spikes.samples
    isolated: list[int] = []
    isolation = int(round(0.0015 * session.sample_rate_hz))
    for idx in resolvable_idx:
        sample = int(samples[idx])
        others = samples[np.arange(samples.size) != idx]
        if others.size and np.min(np.abs(others - sample)) < isolation:
            continue
        isolated.append(int(idx))
        if len(isolated) >= max_events:
            break

    spike_samples = [int(samples[idx]) for idx in isolated]
    truths = [_truth_xyz_at_spike(session, idx) for idx in isolated]
    null_samples = choose_spike_free_null_samples(
        session, spike_samples, null_shift_ms=null_shift_ms
    )

    raw_rows = _localize_times(session, spike_samples, truths, baseline=False)
    bsub_rows = _localize_times(session, spike_samples, truths, baseline=True)
    null_raw = _localize_times(session, null_samples, [None] * len(null_samples), baseline=False)
    null_bsub = _localize_times(session, null_samples, [None] * len(null_samples), baseline=True)

    def errors(rows: list[dict[str, Any]]) -> list[float]:
        return [float(row["error_um"]) for row in rows if row["error_um"] is not None]

    def positions(rows: list[dict[str, Any]]) -> np.ndarray:
        pts = [row["xyz_um"] for row in rows if row["xyz_um"] is not None]
        return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3))

    null_pos = positions(null_bsub)
    null_spread = None
    if null_pos.shape[0] >= 2:
        center = np.median(null_pos, axis=0)
        null_spread = float(np.median(np.linalg.norm(null_pos - center, axis=1)))

    return {
        "method": "amplitude",
        "note": (
            "Localization error is against simulator ground truth only. "
            "Null times keep a +20 ms shift only when the snippet window "
            "(1.0 ms before to 1.5 ms after) contains no ground-truth spike; "
            "otherwise a replacement time at least 3 ms from every ground-truth "
            "spike is used. Baseline subtraction is applied on the reported path."
        ),
        "n_isolated_events": len(isolated),
        "baseline_subtraction": True,
        "null_shift_ms": null_shift_ms,
        "raw_median_error_um": _median(errors(raw_rows)),
        "baseline_subtracted_median_error_um": _median(errors(bsub_rows)),
        "null_raw_n": len(null_raw),
        "null_baseline_subtracted_n": len(null_bsub),
        "null_baseline_subtracted_spread_um": null_spread,
        "events_baseline_subtracted": bsub_rows,
        "null_events_baseline_subtracted": [
            {k: v for k, v in row.items() if k != "truth_xyz_um"} for row in null_bsub
        ],
    }
