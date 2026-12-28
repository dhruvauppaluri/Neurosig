"""Calibration statistics from the subject-split IBL data (calibration and validation splits only).

Two data levels:
- Table level (all non-locked insertions, clusters.pqt): firing rate, amplitude, unit density per Beryl region,
  and trajectories (unit positions against axial depth).
- Window level (the 12 calibration and 6 validation insertions fetched by fetch.py): waveform shape, footprint,
  propagation, spike-train statistics, drift, dead and noisy channels, wheel, licks, trial behaviour, and
  per-unit GLM-lite gains and population loadings.

Locked rows are dropped immediately after loading clusters.pqt and trials.pqt. Per-unit arrays are written to
data/simfactory/extract/*.npz; only aggregates go to reports/simfactory/calibration_extract.json.

Units: times in seconds, waveforms in microvolts after scaling, positions in micrometres unless the name says
otherwise. Sampling rate of the waveforms is 30 kHz.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FS_HZ = 30_000.0
FWHM_TO_SIGMA = 2.3548
NARROW_PTT_MS = 0.35
BURST_ISI_S = 0.010
BIN_S = 0.100
WINDOW_S = 300.0
MIDLINE_CCF_UM = 5739.75
MIN_SPAN_UM = 60.0
SITE_PITCH_UM = 20.0
DECAY_MODELS = ("offset_reciprocal", "line_source", "exponential")


# ---------------------------------------------------------------- spike trains
def isi_array(times_s: np.ndarray) -> np.ndarray:
    times_s = np.asarray(times_s, dtype=float)
    return np.diff(np.sort(times_s)) if times_s.size > 1 else np.zeros(0)


def isi_cv(times_s: np.ndarray) -> float:
    isi = isi_array(times_s)
    if isi.size < 2 or isi.mean() <= 0:
        return float("nan")
    return float(isi.std() / isi.mean())


def local_variation(times_s: np.ndarray) -> float:
    """Shinomoto LV: 3/(n-1) * sum(((a-b)/(a+b))^2) over consecutive ISI pairs."""
    isi = isi_array(times_s)
    if isi.size < 3:
        return float("nan")
    a, b = isi[:-1], isi[1:]
    denom = a + b
    keep = denom > 0
    if keep.sum() < 2:
        return float("nan")
    terms = ((a[keep] - b[keep]) / denom[keep]) ** 2
    return float(3.0 * terms.mean())


def burst_fraction(times_s: np.ndarray, burst_isi_s: float = BURST_ISI_S) -> float:
    """Fraction of ISIs shorter than burst_isi_s (spikes preceded by a short interval)."""
    isi = isi_array(times_s)
    if isi.size == 0:
        return float("nan")
    return float(np.mean(isi < burst_isi_s))


def refractory_estimate_ms(times_s: np.ndarray) -> float:
    """0.1th percentile of ISIs in ms (needs >= 1000 ISIs): the shortest interval that is not a rare violation.

    This is an empirical bound from the spike train, not a fit of a refractory model.
    """
    isi = isi_array(times_s)
    if isi.size < 1000:
        return float("nan")
    return float(np.percentile(isi, 0.1) * 1000.0)


def burst_gain_log(times_s: np.ndarray, window_s: float, burst_isi_s: float = BURST_ISI_S) -> float:
    """ln of (observed ISI fraction below burst_isi_s) / (Poisson expectation at the unit's mean rate)."""
    times_s = np.asarray(times_s, dtype=float)
    if times_s.size < 100 or window_s <= 0:
        return float("nan")
    rate = times_s.size / window_s
    observed = burst_fraction(times_s, burst_isi_s)
    expected = 1.0 - np.exp(-rate * burst_isi_s)
    return float(np.log(max(observed, 1e-4) / max(expected, 1e-6)))


def fano_factor(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    mean = counts.mean() if counts.size else 0.0
    if mean <= 0:
        return float("nan")
    return float(counts.var(ddof=1) / mean)


def bin_counts(times_s: np.ndarray, t0_s: float, t1_s: float, bin_s: float) -> np.ndarray:
    edges = np.arange(t0_s, t1_s + 0.5 * bin_s, bin_s)
    return np.histogram(np.asarray(times_s, dtype=float), bins=edges)[0].astype(float)


def pairwise_correlation(counts: np.ndarray) -> tuple[float, float]:
    """Mean and median Pearson correlation over unit pairs. counts is bins x units."""
    counts = np.asarray(counts, dtype=float)
    if counts.shape[1] < 2:
        return float("nan"), float("nan")
    std = counts.std(axis=0)
    ok = std > 0
    z = (counts[:, ok] - counts[:, ok].mean(axis=0)) / std[ok]
    corr = (z.T @ z) / counts.shape[0]
    upper = corr[np.triu_indices(corr.shape[0], k=1)]
    if upper.size == 0:
        return float("nan"), float("nan")
    return float(upper.mean()), float(np.median(upper))


def acf_tau_s(series: np.ndarray, bin_s: float, max_lag_s: float = 5.0) -> float:
    """Decay constant of the autocorrelation: weighted log-linear fit to lags where ACF > 0.1."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    denom = float(x @ x)
    max_lag = int(round(max_lag_s / bin_s))
    if denom <= 0 or x.size <= max_lag + 2:
        return float("nan")
    acf = np.array([float(x[:-lag] @ x[lag:]) / denom if lag else 1.0 for lag in range(max_lag + 1)])
    lags = np.arange(max_lag + 1) * bin_s
    use = (lags > 0) & (acf > 0.1)
    if use.sum() < 3:
        return float("nan")
    # Weighted by the ACF value so the noisy tail does not dominate. On an AR(1) check the estimate reads
    # about 10% low (sample-ACF bias at finite length), which the test tolerance allows for.
    slope = np.polyfit(lags[use], np.log(acf[use]), 1, w=acf[use])[0]
    return float(-1.0 / slope) if slope < 0 else float("nan")


# ---------------------------------------------------------------- waveforms
def _width_samples(g: np.ndarray, start: int, level: float) -> float:
    """Width in samples of the region where g > level around start, with linear interpolation at both edges."""
    n = g.size
    left = start
    while left > 0 and g[left - 1] > level:
        left -= 1
    right = start
    while right < n - 1 and g[right + 1] > level:
        right += 1
    x_left = float(left) if left == 0 else (left - 1) + (level - g[left - 1]) / (g[left] - g[left - 1])
    x_right = float(right) if right == n - 1 else right + (g[right] - level) / (g[right] - g[right + 1])
    return x_right - x_left


def waveform_features(wave_uv: np.ndarray, fs_hz: float = FS_HZ) -> dict[str, float] | None:
    """Shape of one unit's waveform on its peak channel. Trough is the minimum; values in microvolts.

    Widths are half-maximum widths with linear interpolation between samples.
    """
    w = np.asarray(wave_uv, dtype=float)
    n = w.size
    t = int(np.argmin(w))
    trough = w[t]
    if trough >= 0 or t >= n - 1:
        return None
    amp = -float(trough)
    fwhm_ms = _width_samples(-w, t, 0.5 * amp) * 1000.0 / fs_hz
    p = t + int(np.argmax(w[t:]))
    peak = float(w[p])
    ptt_ms = (p - t) * 1000.0 / fs_hz
    repol_ratio = max(peak, 0.0) / amp
    repol_ms = float("nan")
    if peak > 0:
        repol_ms = _width_samples(w, p, 0.5 * peak) * 1000.0 / fs_hz / FWHM_TO_SIGMA
    pre = float(np.max(w[:t])) if t > 0 else 0.0
    return {
        "trough_ms": fwhm_ms / FWHM_TO_SIGMA,
        "peak_to_trough_ms": ptt_ms,
        "repol_ratio": repol_ratio,
        "repol_ms": repol_ms,
        "prepeak_ratio": max(pre, 0.0) / amp,
        "amp_uv": amp,
        "trough_fwhm_ms": fwhm_ms,
    }


def decay_value(distance_um: np.ndarray, length_um: float, model: str) -> np.ndarray:
    r = np.asarray(distance_um, dtype=float)
    if model == "offset_reciprocal":
        return 1.0 / (r + length_um)
    if model == "line_source":
        return 1.0 / np.sqrt(r * r + length_um * length_um)
    if model == "exponential":
        return np.exp(-r / length_um)
    raise ValueError(f"unknown decay model {model!r}")


def fit_footprint(amp_uv: np.ndarray, xy_um: np.ndarray, model: str) -> dict[str, float]:
    """Fit amplitude(channel) = a * f(r) with a free source (x0, y0, z0) and decay length L.

    r is the 3-D distance from the source to each channel (channel coordinates in the probe plane, the source
    offset z0 perpendicular to it). The scale a is solved in closed form for each candidate geometry.
    Residual is the norm of the misfit divided by the norm of the amplitudes (dimensionless).
    """
    from scipy.optimize import least_squares

    amp = np.asarray(amp_uv, dtype=float)
    xy = np.asarray(xy_um, dtype=float)
    norm = float(np.linalg.norm(amp))
    if amp.size < 6 or norm <= 0:
        return {"length_um": float("nan"), "residual": float("nan"), "x_um": float("nan"),
                "y_um": float("nan"), "z_um": float("nan"), "scale": float("nan")}

    def residual(theta: np.ndarray) -> np.ndarray:
        x0, y0, z0, length = theta
        r = np.sqrt((xy[:, 0] - x0) ** 2 + (xy[:, 1] - y0) ** 2 + z0 * z0)
        f = decay_value(r, length, model)
        den = float(f @ f)
        a = max(float(f @ amp) / den, 0.0) if den > 0 else 0.0
        return (amp - a * f) / norm

    peak = xy[int(np.argmax(amp))]
    lo = [xy[:, 0].min() - 150.0, xy[:, 1].min() - 150.0, 1.0, 1.0]
    hi = [xy[:, 0].max() + 150.0, xy[:, 1].max() + 150.0, 300.0, 500.0]
    best = None
    for z_start in (20.0, 60.0):
        for l_start in (15.0, 60.0):
            start = np.array([peak[0], peak[1], z_start, l_start])
            fit = least_squares(residual, start, bounds=(lo, hi), method="trf", max_nfev=200)
            if best is None or fit.cost < best.cost:
                best = fit
    res = residual(best.x)
    x0, y0, z0, length = best.x
    r = np.sqrt((xy[:, 0] - x0) ** 2 + (xy[:, 1] - y0) ** 2 + z0 * z0)
    f = decay_value(r, length, model)
    scale = float(f @ amp / (f @ f))
    return {"length_um": float(length), "residual": float(np.linalg.norm(res)), "x_um": float(x0),
            "y_um": float(y0), "z_um": float(z0), "scale": scale}


def propagation_ms_per_mm(trough_ms_per_channel: np.ndarray, y_um: np.ndarray, amp_uv: np.ndarray) -> float:
    """|slope| of trough time against depth along the shank, over channels above 30% of the maximum."""
    amp = np.asarray(amp_uv, dtype=float)
    keep = amp >= 0.3 * np.max(amp) if amp.size else np.zeros(0, bool)
    if keep.sum() < 3 or np.ptp(np.asarray(y_um)[keep]) <= 0:
        return float("nan")
    slope_ms_per_um = np.polyfit(np.asarray(y_um, float)[keep], np.asarray(trough_ms_per_channel, float)[keep], 1)[0]
    return float(abs(slope_ms_per_um) * 1000.0)


# ---------------------------------------------------------------- probe, drift, wheel, licks
def drift_rms_um(drift_um: np.ndarray, times_s: np.ndarray, window_s: float = 10.0) -> float:
    """Median over 10 s windows of the RMS of drift after removing each depth's median over the session."""
    d = np.asarray(drift_um, dtype=float)
    if d.ndim == 1:
        d = d[:, None]
    t = np.asarray(times_s, dtype=float)
    d = d - np.median(d, axis=0)
    if t.size != d.shape[0] or t.size == 0:
        return float("nan")
    windows = np.floor((t - t[0]) / window_s).astype(int)
    rms = [float(np.sqrt(np.mean(d[windows == k] ** 2))) for k in np.unique(windows)
           if np.count_nonzero(windows == k) >= 2]
    return float(np.median(rms)) if rms else float("nan")


def wheel_speed(position_rad: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    return np.gradient(np.asarray(position_rad, float), np.asarray(times_s, float))


def wheel_bouts(speed: np.ndarray, times_s: np.ndarray, threshold: float = 0.5, min_dur_s: float = 0.1,
                merge_gap_s: float = 0.05) -> list[tuple[float, float, float]]:
    """(start_s, stop_s, peak_abs_speed) of movement bouts where |speed| exceeds threshold (rad/s)."""
    above = np.abs(np.asarray(speed, float)) > threshold
    if not above.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], above.astype(int), [0]])))
    starts, stops = edges[::2], edges[1::2]
    t = np.asarray(times_s, float)
    bouts: list[list[float]] = []
    for i0, i1 in zip(starts, stops):
        start, stop = t[i0], t[min(i1, t.size) - 1]
        if bouts and start - bouts[-1][1] < merge_gap_s:
            bouts[-1][1] = stop
            bouts[-1][2] = max(bouts[-1][2], float(np.max(np.abs(speed[i0:i1]))))
        else:
            bouts.append([start, stop, float(np.max(np.abs(speed[i0:i1])))])
    return [(a, b, c) for a, b, c in bouts if b - a >= min_dur_s]


def lick_bout_rates(licks_s: np.ndarray, gap_s: float = 0.5, min_licks: int = 3) -> np.ndarray:
    """Within-bout lick rate (Hz) per bout; bouts are runs of licks separated by less than gap_s."""
    t = np.sort(np.asarray(licks_s, float))
    if t.size < min_licks:
        return np.zeros(0)
    breaks = np.flatnonzero(np.diff(t) >= gap_s)
    groups = np.split(t, breaks + 1)
    rates = [(g.size - 1) / (g[-1] - g[0]) for g in groups if g.size >= min_licks and g[-1] > g[0]]
    return np.asarray(rates, dtype=float)


# ---------------------------------------------------------------- statistics for shrinkage
def anova_icc(values: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """One-way ANOVA ICC and mean cluster size. Returns (icc in [0, 1], m)."""
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    k = labels.size
    n = values.size
    if k < 2 or n <= k:
        return 0.0, float(n / max(k, 1))
    grand = values.mean()
    means = np.bincount(inverse, weights=values) / counts
    ssb = float(np.sum(counts * (means - grand) ** 2))
    ssw = float(np.sum((values - means[inverse]) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (n - k)
    n0 = (n - float(np.sum(counts ** 2)) / n) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1.0) * msw) if msb + (n0 - 1.0) * msw > 0 else 0.0
    return float(min(max(icc, 0.0), 1.0)), float(n / k)


def effective_n(n_units: float, mean_cluster_size: float, icc: float) -> float:
    """n_eff = n / (1 + (m - 1) * ICC): units counted as independent draws across insertions."""
    m = max(float(mean_cluster_size), 1.0)
    return float(n_units / (1.0 + (m - 1.0) * min(max(icc, 0.0), 1.0)))


def shrink_weight(n_eff: float, k: float) -> float:
    """Empirical-Bayes weight w = n_eff / (n_eff + k). k = within variance / between-region variance."""
    if n_eff <= 0:
        return 0.0
    if not np.isfinite(k) or k <= 0:
        return 1.0
    return float(n_eff / (n_eff + k))


def shrunk_value(own: float, n_eff: float, parent: float, k: float) -> tuple[float, float]:
    """Posterior-style mean: w * own + (1 - w) * parent. Returns (value, w)."""
    w = shrink_weight(n_eff, k)
    return float(w * own + (1.0 - w) * parent), w


def shrink_k(within_var: float, between_var_of_means: float, mean_sampling_var: float) -> float:
    """k = sigma^2_within / tau^2, with tau^2 = between-region variance minus average sampling variance."""
    tau2 = between_var_of_means - mean_sampling_var
    floor = 1e-3 * max(between_var_of_means, 1e-12)
    return float(within_var / max(tau2, floor))


# ---------------------------------------------------------------- GLM-lite
def glm_lite_gains(counts: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Least-squares fit of sqrt(counts) (bins x units) on a shared design (bins x params). Returns params x units."""
    y = np.sqrt(np.asarray(counts, float))
    x = np.asarray(design, float)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coef


# ---------------------------------------------------------------- atlas-based region labels
def region_labels(atlas_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Beryl acronym, Cosmos division) for each Allen id; unparcellated or void ids -> 'root'."""
    from simfactory.calibrate.atlas import load_atlas

    tree = load_atlas()
    unique, inverse = np.unique(np.asarray(atlas_ids, dtype=np.int64), return_inverse=True)
    beryl = np.array([tree.parcel_acronym(int(a), "beryl") for a in unique], dtype=object)
    division = np.array([tree.division_of_beryl(int(a)) for a in unique], dtype=object)
    return beryl[inverse], division[inverse]


def summarize(values: Any) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "median": None, "mean": None, "sd": None, "p10": None, "p90": None}
    return {"n": int(arr.size), "median": float(np.median(arr)), "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "p10": float(np.percentile(arr, 10)), "p90": float(np.percentile(arr, 90))}


# ================================================================ pipelines
import json as _json
from pathlib import Path as _Path

from simfactory.calibrate import splits as _splits

EXTRACT_DIR = _splits.REPO / "data" / "simfactory" / "extract"
REPORT_PATH = _splits.REPO / "reports" / "simfactory" / "calibration_extract.json"
TABLE_COLUMNS = ["pid", "eid", "cluster_id", "label", "firing_rate", "amp_median", "acronym", "atlas_id",
                 "axial_um", "x", "y", "z"]
TRAJECTORY_COUNT = 60
TRAJECTORY_MIN_GOOD = 60
MIN_UNITS_FOOTPRINT_UV = 20.0


def _ibl_file(pid: str, rel: str) -> _Path:
    return _splits.REPO / "data" / "simfactory" / "raw" / "ibl" / pid / rel.replace("/", "__")


def load_manifest() -> dict[str, Any]:
    return _json.loads(_splits.MANIFEST_PATH.read_text())


def load_clusters(manifest: dict[str, Any], pids: set[str] | None = None) -> Any:
    """clusters.pqt rows for non-locked calibration and validation insertions (locked dropped first)."""
    import pandas as pd

    frame = pd.read_parquet(_splits.RAW_DIR / "clusters.pqt", columns=TABLE_COLUMNS)
    frame = _splits.drop_locked_rows(frame)
    keep = {r["pid"]: r["split"] for r in manifest["insertions"]
            if r["split"] in (_splits.CALIBRATION, _splits.VALIDATION)}
    frame = frame[frame["pid"].isin(keep)].copy()
    frame["split"] = frame["pid"].map(keep)
    if pids is not None:
        frame = frame[frame["pid"].isin(pids)]
    beryl, division = region_labels(frame["atlas_id"].to_numpy())
    frame["region"] = beryl
    frame["division"] = division
    return frame


def table_units(frame: Any) -> dict[str, np.ndarray]:
    """Good units (label == 1) with log10 rate (Hz) and ln amplitude (uV) on the peak site."""
    good = frame[(frame["label"] == 1.0) & (frame["firing_rate"] > 0) & (frame["amp_median"] > 0)]
    return {
        "pid": good["pid"].to_numpy(dtype=str),
        "split": good["split"].to_numpy(dtype=str),
        "cluster_id": good["cluster_id"].to_numpy(dtype=np.int64),
        "region": good["region"].to_numpy(dtype=str),
        "division": good["division"].to_numpy(dtype=str),
        "log10_rate_hz": np.log10(good["firing_rate"].to_numpy(dtype=float)),
        "ln_amp_uv": np.log(good["amp_median"].to_numpy(dtype=float) * 1e6),
        "axial_um": good["axial_um"].to_numpy(dtype=float),
    }


def table_cells(frame: Any) -> dict[str, np.ndarray]:
    """One row per insertion and region: unit counts, span along the shank, and density (units per mm)."""
    rows: list[tuple[str, str, str, int, int, int, float, float]] = []
    for (pid, region), group in frame.groupby(["pid", "region"], sort=True):
        span = float(group["axial_um"].max() - group["axial_um"].min()) + SITE_PITCH_UM
        n_density = int((group["label"] >= 0.66).sum())
        density = n_density / (span / 1000.0) if span >= MIN_SPAN_UM else float("nan")
        rows.append((str(pid), str(region), str(group["division"].iloc[0]), len(group),
                     int((group["label"] == 1.0).sum()), n_density, span, density))
    arr = list(zip(*rows)) if rows else [[]] * 8
    return {
        "pid": np.array(arr[0], dtype=str), "region": np.array(arr[1], dtype=str),
        "division": np.array(arr[2], dtype=str), "n_units": np.array(arr[3], dtype=np.int64),
        "n_good": np.array(arr[4], dtype=np.int64), "n_density": np.array(arr[5], dtype=np.int64),
        "span_um": np.array(arr[6], dtype=float), "units_per_mm": np.array(arr[7], dtype=float),
    }


def fit_trajectory(frame: Any, pid: str) -> dict[str, Any] | None:
    """Tip (axial 0), unit axis, and contiguous Beryl segments for one insertion (units with label >= 0.66)."""
    sub = frame[(frame["pid"] == pid) & (frame["label"] >= 0.66)].sort_values("axial_um")
    if len(sub) < 10:
        return None
    ap = 5400.0 - sub["y"].to_numpy(float) * 1e6
    dv = 332.0 - sub["z"].to_numpy(float) * 1e6
    ml = 5739.0 + sub["x"].to_numpy(float) * 1e6
    pos = np.column_stack([ap, dv, ml])
    axial = sub["axial_um"].to_numpy(float)
    design = np.column_stack([np.ones_like(axial), axial])
    coef, *_ = np.linalg.lstsq(design, pos, rcond=None)
    tip = coef[0]
    axis = coef[1] / np.linalg.norm(coef[1])
    regions = sub["region"].to_numpy(dtype=object)
    # Contiguous runs of one region; boundaries at midpoints between neighbouring units.
    segments: list[dict[str, Any]] = []
    top = 0.0
    for i in range(len(axial)):
        if i == len(axial) - 1:
            bottom = float(axial[-1] + SITE_PITCH_UM)
        else:
            bottom = float(0.5 * (axial[i] + axial[i + 1]))
            if regions[i + 1] == regions[i]:
                continue
        if segments and segments[-1]["region"] == regions[i]:
            segments[-1]["y_hi_um"] = bottom
        else:
            segments.append({"region": str(regions[i]), "y_lo_um": top, "y_hi_um": bottom})
        top = bottom
    if segments:
        segments[0]["y_lo_um"] = 0.0
    segments = _merge_short_segments(segments)
    return {"pid": pid, "tip_ccf_um": [float(v) for v in tip], "axis_y_ccf": [float(v) for v in axis],
            "segments": segments, "n_units": int(len(axial))}


def _merge_short_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Absorb segments under MIN_SPAN_UM into the previous neighbour (the first into the next one)."""
    segs = [dict(s) for s in segments]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, seg in enumerate(segs):
            if seg["y_hi_um"] - seg["y_lo_um"] >= MIN_SPAN_UM:
                continue
            if i > 0:
                segs[i - 1]["y_hi_um"] = seg["y_hi_um"]
                del segs[i]
            else:
                segs[1]["y_lo_um"] = seg["y_lo_um"]
                del segs[0]
            changed = True
            break
    for i in range(1, len(segs)):
        segs[i]["y_lo_um"] = segs[i - 1]["y_hi_um"]
    if segs:
        segs[0]["y_lo_um"] = 0.0
    return segs


def load_trials(eids: set[str]) -> Any:
    import pandas as pd

    trials = pd.read_parquet(_splits.RAW_DIR / "trials.pqt")
    return trials[trials["eid"].isin(eids)]


def behaviour_summary(trials: Any) -> dict[str, Any]:
    """Reaction time (firstMovement - goCue), trial interval, and accuracy by contrast over bwm_include trials."""
    t = trials[trials["bwm_include"]]
    rt = (t["firstMovement_times"] - t["goCue_times"]).to_numpy(float)
    rt = rt[np.isfinite(rt) & (rt > 0.02) & (rt < 5.0)]
    contrast = np.nan_to_num(np.fmax(t["contrastLeft"].to_numpy(float), t["contrastRight"].to_numpy(float)))
    levels = [0.0, 0.0625, 0.125, 0.25, 1.0]
    accuracy = []
    counts = []
    for level in levels:
        sel = (np.isclose(contrast, level)) & np.isin(t["feedbackType"].to_numpy(float), [-1.0, 1.0])
        counts.append(int(sel.sum()))
        accuracy.append(float(np.mean(t["feedbackType"].to_numpy(float)[sel] == 1.0)) if sel.sum() else float("nan"))
    intervals = []
    for _, group in t.sort_values("stimOn_times").groupby("eid"):
        s = np.diff(group["stimOn_times"].to_numpy(float))
        intervals.append(float(np.median(s[np.isfinite(s) & (s > 0)])) if s.size else float("nan"))
    return {
        "n_trials": int(len(t)), "n_sessions": int(t["eid"].nunique()),
        "reaction_time_median_s": float(np.median(rt)) if rt.size else float("nan"),
        "reaction_time_ln_sd": float(np.std(np.log(rt), ddof=1)) if rt.size > 1 else float("nan"),
        "trial_interval_median_s": float(np.nanmedian(intervals)) if intervals else float("nan"),
        "contrasts": levels, "accuracy_by_contrast": accuracy, "trials_by_contrast": counts,
    }


def _trial_design(trials_session: Any, centres: np.ndarray, contra_side: str) -> np.ndarray:
    """Stimulus (contralateral contrast on in 0.5 s after stimOn) and choice (sign from firstMovement, 0.3 s)."""
    n = centres.size
    stim = np.zeros(n + 1)
    choice = np.zeros(n + 1)
    contra_col = "contrastLeft" if contra_side == "left" else "contrastRight"
    for _, tr in trials_session.iterrows():
        on = tr["stimOn_times"]
        contra = tr[contra_col]
        if np.isfinite(on) and np.isfinite(contra) and contra > 0:
            lo, hi = np.searchsorted(centres, [on, on + 0.5])
            stim[lo] += 1.0
            stim[hi] -= 1.0
        fm = tr["firstMovement_times"]
        if np.isfinite(fm) and tr["choice"] in (-1.0, 1.0):
            lo, hi = np.searchsorted(centres, [fm, fm + 0.3])
            choice[lo] += float(tr["choice"])
            choice[hi] -= float(tr["choice"])
    return np.column_stack([np.ones(n), np.cumsum(stim)[:-1] > 0, np.cumsum(choice)[:-1]]).astype(float)


def population_block(counts: np.ndarray, regions: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Correlation of each unit with PC1 and with its region (leave-one-out), and session scalars.

    ``counts`` is [bins, units] in BIN_S bins. Used for the IBL windows and, unchanged, for simulated sessions.
    """
    n_units = counts.shape[1]
    loading, region_loading = np.full(n_units, np.nan), np.full(n_units, np.nan)
    keep = counts.std(axis=0) > 0 if counts.size else np.zeros(n_units, bool)
    if keep.sum() < 3:
        return loading, region_loading, {"pc1_var_fraction": float("nan"), "tau_global_s": float("nan"),
                                         "tau_region_s": [], "pair_corr_mean": float("nan"),
                                         "pair_corr_median": float("nan")}
    y = np.sqrt(counts[:, keep])
    z = (y - y.mean(axis=0)) / y.std(axis=0)
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    pc1 = z @ vt[0]
    loading[keep] = [np.corrcoef(z[:, u], pc1)[0, 1] for u in range(z.shape[1])]
    labels = np.asarray(regions, dtype=object)[keep]
    reg_load = np.full(z.shape[1], np.nan)
    series: dict[str, np.ndarray] = {}
    for reg in np.unique(labels):
        idx = np.flatnonzero(labels == reg)
        if idx.size < 5:
            continue
        total = z[:, idx].sum(axis=1)
        series[str(reg)] = total / idx.size
        for u in idx:
            reg_load[u] = np.corrcoef(z[:, u], (total - z[:, u]) / (idx.size - 1))[0, 1]
    region_loading[keep] = reg_load
    mean_r, median_r = pairwise_correlation(counts[:, np.flatnonzero(keep)[:80]])
    return loading, region_loading, {
        "pc1_var_fraction": float(sv[0] ** 2 / np.sum(sv ** 2)), "tau_global_s": acf_tau_s(pc1, BIN_S),
        "tau_region_s": [acf_tau_s(v, BIN_S) for v in series.values()],
        "pair_corr_mean": mean_r, "pair_corr_median": median_r}


def window_insertion(row: dict[str, Any], clusters: Any, trials: Any, datasets: Any) -> dict[str, Any]:
    """All window-level statistics for one fetched insertion. Returns per-unit arrays and session scalars."""
    import pandas as pd  # noqa: F401  (datasets are pandas frames)

    pid, probe = row["pid"], row["probe"]
    wdir = _splits.REPO / "data" / "simfactory" / "raw" / "ibl" / pid
    waves = np.load(_ibl_file(pid, f"alf/{probe}/pykilosort/clusters.waveforms.npy"), mmap_mode="r")
    wchan = np.load(_ibl_file(pid, f"alf/{probe}/pykilosort/clusters.waveformsChannels.npy"))
    coords = np.load(_ibl_file(pid, f"alf/{probe}/pykilosort/channels.localCoordinates.npy"))
    labels = np.load(_ibl_file(pid, f"raw_ephys_data/{probe}/_iblqc_ephysChannels.labels.npy")) \
        if _ibl_file(pid, f"raw_ephys_data/{probe}/_iblqc_ephysChannels.labels.npy").exists() else None
    drift = np.load(_ibl_file(pid, f"alf/{probe}/pykilosort/drift.um.npy"))
    drift_t = np.load(_ibl_file(pid, f"alf/{probe}/pykilosort/drift.times.npy"))
    spk_t = np.load(wdir / "window_spikes_times.npy")
    spk_c = np.load(wdir / "window_spikes_clusters.npy").astype(np.int64)
    window = row["window"]
    t0, t1 = float(window["start_s"]), float(window["stop_s"])
    wheel_p_path = _ibl_file(pid, "alf/_ibl_wheel.position.npy")
    session = {"dead_fraction": float("nan"), "noisy_fraction": float("nan")}
    if labels is not None:
        session["dead_fraction"] = float(np.mean(labels == 1))
        session["noisy_fraction"] = float(np.mean(labels == 2))
    session["drift_rms_um"] = drift_rms_um(drift, drift_t)

    eid = row["eid"]
    eid_sessions = datasets[datasets["eid"] == eid]
    sess_path = _session_path_from_eid(eid_sessions)
    has_wheel = wheel_p_path.exists()
    if has_wheel:
        pos = np.load(wheel_p_path)
        wt = np.load(_ibl_file(pid, "alf/_ibl_wheel.timestamps.npy"))
        wt, first = np.unique(wt, return_index=True)  # duplicated timestamps would give infinite speed
        pos = pos[first]
        speed = wheel_speed(pos, wt)
        p99 = float(np.percentile(np.abs(speed), 99))
        bouts = wheel_bouts(speed, wt)
        peaks = [b[2] for b in bouts]
        dur = [b[1] - b[0] for b in bouts]
        tr_sess = trials[trials["eid"] == eid] if trials is not None else None
        spont = 0
        for start, stop, _ in bouts:
            in_trial = False
            if tr_sess is not None and len(tr_sess):
                in_trial = bool(((tr_sess["stimOn_times"] - 0.5 <= stop) & (tr_sess["feedback_times"] + 0.5 >= start)).any())
            spont += 0 if in_trial else 1
        session.update({
            "wheel_peak_speed_rad_s_median": float(np.median(peaks)) if peaks else float("nan"),
            "wheel_movement_duration_s_median": float(np.median(dur)) if dur else float("nan"),
            "spontaneous_move_rate_hz": float(spont / (wt[-1] - wt[0])) if wt.size > 1 else float("nan"),
            "wheel_p99_speed": p99,
        })
    else:
        speed, wt, p99 = None, None, float("nan")
    lick_path = _ibl_file(pid, "alf/licks.times.npy")
    if lick_path.exists():
        rates = lick_bout_rates(np.load(lick_path))
        session["lick_rate_hz_in_bouts_median"] = float(np.median(rates)) if rates.size else float("nan")
    else:
        session["lick_rate_hz_in_bouts_median"] = float("nan")

    # Units with good label, in cluster_id order, with their table rows.
    table = clusters[(clusters["pid"] == pid) & (clusters["label"] == 1.0)].sort_values("cluster_id")
    cids = table["cluster_id"].to_numpy(np.int64)
    cids = cids[cids < waves.shape[0]]
    table = table[table["cluster_id"].isin(cids)]
    order = np.argsort(spk_c, kind="stable")
    sc, st = spk_c[order], spk_t[order]
    n_bins = int(round((t1 - t0) / BIN_S))
    counts = np.zeros((n_bins, cids.size))
    units: dict[str, list[Any]] = {k: [] for k in (
        "cluster_id", "region", "division", "cls", "trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms",
        "prepeak_ratio", "amp_uv", "L_offset_um", "L_line_um", "L_exp_um", "res_offset", "res_line", "res_exp",
        "prop_ms_per_mm", "isi_cv", "lv", "burst_frac", "burst_gain", "refr_ms", "fano100", "fano1s", "rate_hz")}
    region_of = dict(zip(table["cluster_id"].to_numpy(np.int64), table["region"].to_numpy(object)))
    division_of = dict(zip(table["cluster_id"].to_numpy(np.int64), table["division"].to_numpy(object)))
    for j, cid in enumerate(cids):
        lo, hi = np.searchsorted(sc, [cid, cid + 1])
        spikes = np.sort(st[lo:hi])
        spikes = spikes[(spikes >= t0) & (spikes < t1)]
        counts[:, j] = bin_counts(spikes, t0, t1, BIN_S)[:n_bins]
        wave = np.asarray(waves[cid], dtype=float) * 1e6
        xy = coords[wchan[cid]] if wchan.ndim == 2 else coords[wchan[cid:cid + 1]]
        amps = -wave.min(axis=0)
        peak_ch = int(np.argmax(amps))
        feats = waveform_features(wave[:, peak_ch])
        units["cluster_id"].append(int(cid))
        units["region"].append(str(region_of[cid]))
        units["division"].append(str(division_of[cid]))
        units["rate_hz"].append(spikes.size / (t1 - t0))
        units["isi_cv"].append(isi_cv(spikes))
        units["lv"].append(local_variation(spikes))
        units["burst_frac"].append(burst_fraction(spikes))
        units["burst_gain"].append(burst_gain_log(spikes, t1 - t0))
        units["refr_ms"].append(refractory_estimate_ms(spikes))
        units["fano100"].append(fano_factor(counts[:, j]))
        units["fano1s"].append(fano_factor(counts[: n_bins // 10 * 10, j].reshape(-1, 10).sum(axis=1)))
        if feats is None:
            for key in ("cls", "trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio", "amp_uv",
                        "L_offset_um", "L_line_um", "L_exp_um", "res_offset", "res_line", "res_exp",
                        "prop_ms_per_mm"):
                units[key].append("none" if key == "cls" else float("nan"))
            continue
        units["cls"].append("narrow" if feats["peak_to_trough_ms"] < NARROW_PTT_MS else "broad")
        for key in ("trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio", "amp_uv"):
            units[key].append(feats[key])
        trough_ms = np.argmin(wave, axis=0) * 1000.0 / FS_HZ
        strong = amps >= MIN_UNITS_FOOTPRINT_UV
        xy_strong = xy[strong] if xy.shape[0] == amps.size else xy
        for model, name in (("offset_reciprocal", "offset"), ("line_source", "line"), ("exponential", "exp")):
            if amps.max() < MIN_UNITS_FOOTPRINT_UV or xy_strong.shape[0] < 6:
                units[f"L_{name}_um"].append(float("nan"))
                units[f"res_{name}"].append(float("nan"))
                continue
            fit = fit_footprint(amps, xy, model)
            units[f"L_{name}_um"].append(fit["length_um"])
            units[f"res_{name}"].append(fit["residual"])
        units["prop_ms_per_mm"].append(propagation_ms_per_mm(trough_ms, xy[:, 1], amps)
                                       if xy.shape[0] == amps.size else float("nan"))

    # Population: z-scored square-root counts, PC1 score, loadings (correlations), region factors.
    centres = t0 + (np.arange(n_bins) + 0.5) * BIN_S
    loading_full, region_full, scalars = population_block(counts, np.array(units["region"], dtype=object))
    session.update(scalars)
    units["loading_global"] = list(loading_full)
    units["loading_region"] = list(region_full)

    # GLM-lite gains (sqrt counts): normalised wheel speed, contralateral stimulus, choice.
    ml_mean_um = 5739.0 + float(table["x"].mean()) * 1e6
    contra_side = "left" if ml_mean_um > MIDLINE_CCF_UM else "right"  # right-hemisphere probe -> left stimulus
    trials_sess = trials[trials["eid"] == eid] if trials is not None else None
    if trials_sess is not None and len(trials_sess) and speed is not None:
        speed_norm = np.nan_to_num(np.interp(centres, wt, np.abs(speed) / max(p99, 1e-9)))
        design = np.column_stack([np.ones(n_bins), speed_norm, np.zeros(n_bins), np.zeros(n_bins)])
        td = _trial_design(trials_sess[trials_sess["bwm_include"]], centres, contra_side)
        design[:, 2:4] = td[:, 1:3]
        coef = glm_lite_gains(counts, design)
        for key, idx in (("glm_move", 1), ("glm_stim", 2), ("glm_choice", 3)):
            units[key] = list(coef[idx])
    else:
        for key in ("glm_move", "glm_stim", "glm_choice"):
            units[key] = [float("nan")] * cids.size
    return {"pid": pid, "eid": eid, "probe": probe, "split": row["split"], "units": units,
            "session": session, "n_good_units": int(cids.size), "contra_side_assumed": contra_side,
            "session_path": sess_path}


def _session_path_from_eid(eid_sessions: Any) -> str:
    return str(eid_sessions["session_path"].iloc[0]) if len(eid_sessions) else ""


def _window_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetched insertions with their window and eid, from the fetch results and the manifest."""
    results = _json.loads((_splits.REPO / "data" / "simfactory" / "fetch_results.json").read_text())
    by_pid = {r["pid"]: r for r in manifest["insertions"]}
    rows = []
    for session in results["sessions"]:
        base = dict(by_pid[session["pid"]])
        base["window"] = session["window"]
        rows.append(base)
    return rows


def _stack_units(per_insertion: list[dict[str, Any]], split: str) -> dict[str, np.ndarray]:
    keys = list(per_insertion[0]["units"].keys()) if per_insertion else []
    out: dict[str, np.ndarray] = {"pid": [], "split": []}
    for key in keys:
        out[key] = []
    for item in per_insertion:
        n = len(item["units"]["cluster_id"])
        out["pid"] += [item["pid"]] * n
        out["split"] += [split] * n
        for key in keys:
            out[key] += list(item["units"][key])
    arrays: dict[str, np.ndarray] = {}
    for key, values in out.items():
        if key in ("pid", "split", "region", "division", "cls"):
            arrays[key] = np.array(values, dtype=str)
        else:
            arrays[key] = np.array(values, dtype=float if key != "cluster_id" else np.int64)
    return arrays


def _group_summary(arrays: dict[str, np.ndarray], key: str, by: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    values = arrays[key]
    groups = arrays[by]
    for g in sorted(set(groups.tolist())):
        out[g] = summarize(values[groups == g])
    return out


def window_aggregates(arrays: dict[str, np.ndarray], sessions: list[dict[str, Any]]) -> dict[str, Any]:
    n = int(arrays["cluster_id"].size)
    narrow = arrays["cls"] == "narrow"
    by_division_narrow = {}
    for division in sorted(set(arrays["division"].tolist())):
        sel = arrays["division"] == division
        by_division_narrow[division] = {"n_units": int(sel.sum()),
                                        "narrow_fraction": float(np.mean(narrow[sel])) if sel.any() else None}
    footprint = {}
    for name in ("offset", "line", "exp"):
        footprint[name] = {"length_um": summarize(arrays[f"L_{name}_um"][narrow == narrow]),
                           "residual": summarize(arrays[f"res_{name}"])}
    per_class = {}
    for cls in ("broad", "narrow"):
        sel = arrays["cls"] == cls
        per_class[cls] = {k: summarize(arrays[k][sel]) for k in (
            "trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio", "amp_uv",
            "L_offset_um", "L_line_um", "L_exp_um", "prop_ms_per_mm")}
        per_class[cls]["n_units"] = int(sel.sum())
    spikes = {k: summarize(arrays[k]) for k in ("isi_cv", "lv", "burst_frac", "burst_gain", "refr_ms",
                                                "fano100", "fano1s", "rate_hz")}
    gains = {k: summarize(arrays[k]) for k in ("glm_move", "glm_stim", "glm_choice", "loading_global",
                                               "loading_region")}
    session_keys = ("dead_fraction", "noisy_fraction", "drift_rms_um", "wheel_peak_speed_rad_s_median",
                    "wheel_movement_duration_s_median", "spontaneous_move_rate_hz",
                    "lick_rate_hz_in_bouts_median", "pc1_var_fraction", "tau_global_s", "pair_corr_mean",
                    "pair_corr_median")
    session_summary = {k: summarize([s.get(k, np.nan) for s in sessions]) for k in session_keys}
    tau_regions = [t for s in sessions for t in s.get("tau_region_s", [])]
    session_summary["tau_region_s"] = summarize(tau_regions)
    return {"n_units": n, "by_division_narrow": by_division_narrow, "footprint_by_model": footprint,
            "by_class": per_class, "spike_train": spikes, "glm_and_loadings": gains,
            "session": session_summary}


def table_aggregates(units: dict[str, np.ndarray], cells: dict[str, np.ndarray]) -> dict[str, Any]:
    density_ok = np.isfinite(cells["units_per_mm"])
    by_region: dict[str, Any] = {}
    for region in sorted(set(units["region"].tolist())):
        sel = units["region"] == region
        cell_sel = (cells["region"] == region) & density_ok
        by_region[region] = {
            "n_units": int(sel.sum()), "n_insertions": int(len(set(units["pid"][sel].tolist()))),
            "log10_rate_hz": summarize(units["log10_rate_hz"][sel]),
            "ln_amp_uv": summarize(units["ln_amp_uv"][sel]),
            "units_per_mm": summarize(cells["units_per_mm"][cell_sel]),
        }
    return {"n_units": int(units["region"].size), "n_insertions": int(len(set(units["pid"].tolist()))),
            "log10_rate_hz": summarize(units["log10_rate_hz"]), "ln_amp_uv": summarize(units["ln_amp_uv"]),
            "units_per_mm": summarize(cells["units_per_mm"][density_ok]), "by_region": by_region}


def run(write: bool = True) -> dict[str, Any]:
    import pandas as pd  # noqa: F401  (ensures pandas is present before the table load)

    manifest = load_manifest()
    manifest_hash = _splits.manifest_sha256()
    frame = load_clusters(manifest)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    trajectories = []
    good_counts = frame[frame["label"] == 1.0].groupby("pid").size()
    cal_pids = sorted(p for p in good_counts.index if frame.loc[frame["pid"] == p, "split"].iloc[0] ==
                      _splits.CALIBRATION and good_counts[p] >= TRAJECTORY_MIN_GOOD)
    for pid in cal_pids[:TRAJECTORY_COUNT]:
        traj = fit_trajectory(frame, pid)
        if traj is not None:
            traj["source"] = f"IBL pid {pid}"
            trajectories.append(traj)
    _json.dump({"trajectories": trajectories, "n_candidates": len(cal_pids)},
               (EXTRACT_DIR / "trajectories.json").open("w"), indent=1)

    eids = {str(e) for e in frame["eid"].unique()}
    trials = load_trials(eids)
    result: dict[str, Any] = {"version": "calibration-extract-1", "manifest_sha256": manifest_hash,
                              "stats_source": "simfactory/calibrate/extract.py (local functions; "
                                              "simfactory/stats.py not present at extraction time)"
                              if not (_splits.REPO / "simfactory" / "stats.py").exists()
                              else "simfactory/calibrate/extract.py (local functions; simfactory/stats.py present "
                                   "but not used)",
                              "splits": {}}
    windows = _window_rows(manifest)
    datasets = _splits.dataset_table()
    for split in (_splits.CALIBRATION, _splits.VALIDATION):
        sub = frame[frame["split"] == split]
        units = table_units(sub)
        cells = table_cells(sub)
        split_pids = set(sub["pid"].unique())
        if write:
            np.savez(EXTRACT_DIR / f"table_units_{split}.npz", **{k: v for k, v in units.items()})
            np.savez(EXTRACT_DIR / f"table_cells_{split}.npz", **cells)
        split_eids = {str(e) for e in sub["eid"].unique()}
        beh = behaviour_summary(trials[trials["eid"].isin(split_eids)])
        win_rows = [w for w in windows if w["split"] == split]
        per_ins = [window_insertion(w, frame, trials, datasets) for w in win_rows]
        arrays = _stack_units(per_ins, split) if per_ins else {}
        if write and arrays:
            np.savez(EXTRACT_DIR / f"window_units_{split}.npz", **arrays)
        sessions = [item["session"] for item in per_ins]
        result["splits"][split] = {
            "n_insertions_table": int(len(split_pids)),
            "table": table_aggregates(units, cells),
            "behaviour": beh,
            "window": window_aggregates(arrays, sessions) if arrays else {},
            "window_insertions": [{"pid": item["pid"], "probe": item["probe"], "n_good_units": item["n_good_units"],
                                   "contra_side_assumed": item["contra_side_assumed"],
                                   "session": {k: v for k, v in item["session"].items()}} for item in per_ins],
        }
        if split == _splits.CALIBRATION:
            result["trajectory_count"] = len(trajectories)
    result["trajectory_summary"] = {"n": len(trajectories),
                                    "n_segments": summarize([len(t["segments"]) for t in trajectories])}
    if write:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(_json.dumps(result, indent=1, default=_json_default, sort_keys=True) + "\n")
    return result


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


if __name__ == "__main__":
    out = run(write=True)
    print(f"wrote {REPORT_PATH}: splits {sorted(out['splits'])}")
