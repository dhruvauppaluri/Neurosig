"""Unit, waveform, correlation, and behavior summaries from loaded recordings."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.calibration.regions import coarse_region


def isi_stats(times_s: np.ndarray) -> dict[str, float | None]:
    times = np.sort(np.asarray(times_s, dtype=np.float64))
    if times.size < 3:
        return {
            "n_isi": 0,
            "median_isi_s": None,
            "cv": None,
            "cv2": None,
            "burst_fraction": None,
            "refractory_violation_fraction": None,
            "refractory_ms_est": None,
        }
    isi = np.diff(times)
    isi = isi[isi > 0]
    if isi.size < 2:
        return {
            "n_isi": int(isi.size),
            "median_isi_s": None,
            "cv": None,
            "cv2": None,
            "burst_fraction": None,
            "refractory_violation_fraction": None,
            "refractory_ms_est": None,
        }
    mean = float(np.mean(isi))
    cv = float(np.std(isi) / mean) if mean > 0 else None
    cv2 = float(np.mean(2.0 * np.abs(np.diff(isi)) / (isi[1:] + isi[:-1] + 1e-12)))
    return {
        "n_isi": int(isi.size),
        "median_isi_s": float(np.median(isi)),
        "cv": cv,
        "cv2": cv2,
        "burst_fraction": float(np.mean(isi < 0.010)),
        "refractory_violation_fraction": float(np.mean(isi < 0.0015)),
        "refractory_ms_est": float(np.percentile(isi, 1.0) * 1000.0),
    }


def waveform_features(template: np.ndarray, sample_rate_hz: float = 30_000.0) -> dict[str, float | None]:
    wave = np.asarray(template, dtype=np.float64).reshape(-1)
    if wave.size < 8 or not np.isfinite(wave).any():
        return {
            "amplitude": None,
            "peak_to_trough_s": None,
            "half_width_s": None,
            "asymmetry": None,
        }
    trough = int(np.argmin(wave))
    after = wave[trough:]
    peak = trough + int(np.argmax(after)) if after.size else trough
    amplitude = float(wave[peak] - wave[trough]) if peak > trough else float(-wave[trough])
    half = wave[trough] + 0.5 * (wave[peak] - wave[trough]) if peak > trough else 0.5 * wave[trough]
    left = trough
    while left > 0 and wave[left] < half:
        left -= 1
    right = trough
    while right < wave.size - 1 and wave[right] < half:
        right += 1
    pre = float(np.max(wave[: trough + 1])) if trough > 0 else float(wave[0])
    post = float(np.max(wave[trough:]))
    denom = abs(pre) + abs(post) + 1e-12
    return {
        "amplitude": amplitude,
        "peak_to_trough_s": float((peak - trough) / sample_rate_hz),
        "half_width_s": float((right - left) / sample_rate_hz),
        "asymmetry": float((post - pre) / denom),
    }


def footprint_features(
    waveform: np.ndarray,
    channel_ids: np.ndarray,
    local_xy_um: np.ndarray,
) -> dict[str, float | None]:
    wave = np.asarray(waveform, dtype=np.float64)
    if wave.ndim != 2 or wave.shape[0] < 2:
        return {"n_channels_above_half": None, "decay_um": None, "peak_amp": None}
    ptp = np.max(wave, axis=0) - np.min(wave, axis=0)
    peak_idx = int(np.argmax(ptp))
    peak_amp = float(ptp[peak_idx])
    if peak_amp <= 0:
        return {"n_channels_above_half": None, "decay_um": None, "peak_amp": peak_amp}
    above = int(np.count_nonzero(ptp >= 0.5 * peak_amp))
    peak_ch = int(channel_ids[peak_idx]) if peak_idx < len(channel_ids) else peak_idx
    decay = None
    if 0 <= peak_ch < len(local_xy_um):
        peak_xy = local_xy_um[peak_ch]
        dist = []
        amps = []
        for i, channel in enumerate(channel_ids):
            channel = int(channel)
            if channel < 0 or channel >= len(local_xy_um):
                continue
            dist.append(float(np.linalg.norm(local_xy_um[channel] - peak_xy)))
            amps.append(float(ptp[i]))
        if len(dist) >= 3:
            dist_a = np.asarray(dist)
            amp_a = np.asarray(amps)
            mask = (dist_a > 1.0) & (amp_a > 0)
            if np.count_nonzero(mask) >= 2:
                # Amplitude ~ a / (d + d0); report median distance where amp falls to half.
                half = dist_a[amp_a <= 0.5 * peak_amp]
                decay = float(np.median(half)) if half.size else float(np.max(dist_a))
    return {
        "n_channels_above_half": float(above),
        "decay_um": decay,
        "peak_amp": peak_amp,
    }


def pairwise_correlation_summary(
    spike_times: list[np.ndarray],
    duration_s: float,
    *,
    bin_s: float = 0.05,
    max_units: int = 40,
    max_pairs: int = 400,
    rng: np.random.Generator | None = None,
) -> dict[str, float | None]:
    rng = rng or np.random.default_rng(0)
    units = [np.asarray(t, dtype=np.float64) for t in spike_times if len(t) >= 5]
    if len(units) < 2 or duration_s <= bin_s:
        return {"n_pairs": 0, "median_corr": None, "mean_abs_corr": None}
    if len(units) > max_units:
        pick = rng.choice(len(units), size=max_units, replace=False)
        units = [units[i] for i in pick]
    n_bins = max(2, int(np.floor(duration_s / bin_s)))
    rates = np.zeros((len(units), n_bins), dtype=np.float64)
    edges = np.linspace(0.0, n_bins * bin_s, n_bins + 1)
    for i, times in enumerate(units):
        rates[i] = np.histogram(times, bins=edges)[0]
    corr = np.corrcoef(rates)
    pairs = []
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            value = corr[i, j]
            if np.isfinite(value):
                pairs.append(float(value))
    if not pairs:
        return {"n_pairs": 0, "median_corr": None, "mean_abs_corr": None}
    if len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[i] for i in idx]
    arr = np.asarray(pairs)
    pop = np.mean(rates, axis=0)
    pop_cv = float(np.std(pop) / np.mean(pop)) if np.mean(pop) > 0 else None
    return {
        "n_pairs": int(arr.size),
        "median_corr": float(np.median(arr)),
        "mean_abs_corr": float(np.mean(np.abs(arr))),
        "population_rate_cv": pop_cv,
    }


def summarize_numeric(values: list[float | None]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "p10": None, "p90": None}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def region_unit_table(units: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        grouped.setdefault(str(unit["region"]), []).append(unit)
        grouped.setdefault(coarse_region(str(unit["region"])), [])
    return grouped
