"""Summary statistics shared by synthetic and real sessions.

Pure functions. No random numbers: every subsampling step is deterministic, so the same inputs always give the same
outputs. Spike times are in seconds, unit labels are integers, traces are [samples, channels] in microvolts.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy import stats as sps

MAD_NORMAL_SCALE = 0.6744897501960817
MIN_SPIKES_SHAPE_METRICS = 20
BURST_ISI_S = 0.010
REFRACTORY_ISI_S = 0.0015
MIN_RATE_FOR_PAIRS_HZ = 0.5
MAX_PAIRS = 20_000
MIN_COMPARE_VALUES = 5
HIGHPASS_HZ = 300.0
DEAD_ABS_UV = 2.0
DEAD_REL_MEDIAN = 0.3
DISTANCE_EDGES_UM = (0.0, 20.0, 40.0, 60.0, 100.0, 150.0, 200.0, 300.0, 500.0, np.inf)


def binned_counts(times: np.ndarray, ids: np.ndarray, n_units: int, duration: float, bin_s: float) -> np.ndarray:
    """Spike counts as an int64 array [bins, units]. Spikes outside [0, duration) are ignored."""
    if bin_s <= 0 or duration <= 0:
        raise ValueError("bin_s and duration must be positive")
    t = np.asarray(times, dtype=np.float64).ravel()
    u = np.asarray(ids, dtype=np.int64).ravel()
    if t.shape != u.shape:
        raise ValueError("times and ids must have the same length")
    n_bins = int(np.ceil(duration / bin_s - 1e-12))
    ok = np.isfinite(t) & (t >= 0.0) & (t < duration) & (u >= 0) & (u < n_units)
    bins = np.floor(t[ok] / bin_s).astype(np.int64)
    ok_bins = bins < n_bins
    flat = bins[ok_bins] * n_units + u[ok][ok_bins]
    return np.bincount(flat, minlength=n_bins * n_units).reshape(n_bins, n_units).astype(np.int64)


def _fano(counts: np.ndarray) -> np.ndarray:
    mean = counts.mean(axis=0)
    var = counts.var(axis=0, ddof=1) if counts.shape[0] > 1 else np.full(counts.shape[1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mean > 0, var / mean, np.nan)


def _unit_isi_metrics(isi: np.ndarray) -> tuple[float, float, float, float]:
    """(CV, local variation LV, burst fraction, refractory-violation fraction) of one unit's ISIs."""
    mean = float(np.mean(isi))
    cv = float(np.std(isi) / mean) if mean > 0 else np.nan
    a, b = isi[:-1], isi[1:]
    denom = a + b
    terms = np.zeros_like(a)
    np.divide(a - b, denom, out=terms, where=denom > 0)
    lv = float(3.0 / (isi.size - 1) * np.sum(terms ** 2)) if isi.size > 1 else np.nan
    burst = float(np.mean(isi < BURST_ISI_S))
    refractory = float(np.mean(isi < REFRACTORY_ISI_S))
    return cv, lv, burst, refractory


def unit_statistics(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int,
                    duration_s: float) -> dict[str, np.ndarray]:
    """Per-unit rate, ISI irregularity, burst and refractory fractions, and Fano factors.

    ``rate_hz`` is defined for every unit. All other metrics are NaN for units with fewer than 20 spikes.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    t = np.asarray(times_s, dtype=np.float64).ravel()
    u = np.asarray(unit_ids, dtype=np.int64).ravel()
    if t.shape != u.shape:
        raise ValueError("times_s and unit_ids must have the same length")
    keep = np.isfinite(t) & (u >= 0) & (u < n_units) & (t >= 0.0) & (t < duration_s)
    t, u = t[keep], u[keep]
    order = np.lexsort((t, u))
    t, u = t[order], u[order]
    spike_counts = np.bincount(u, minlength=n_units)

    out = {"rate_hz": spike_counts / float(duration_s)}
    for name in ("isi_cv", "isi_lv", "burst_fraction", "refractory_violation_fraction", "fano_100ms", "fano_1s"):
        out[name] = np.full(n_units, np.nan)
    fano_100 = _fano(binned_counts(t, u, n_units, duration_s, 0.1))
    fano_1000 = _fano(binned_counts(t, u, n_units, duration_s, 1.0))
    starts = np.concatenate([[0], np.cumsum(spike_counts)])
    for unit in np.flatnonzero(spike_counts >= MIN_SPIKES_SHAPE_METRICS):
        spikes = t[starts[unit]:starts[unit + 1]]
        cv, lv, burst, refractory = _unit_isi_metrics(np.diff(spikes))
        out["isi_cv"][unit] = cv
        out["isi_lv"][unit] = lv
        out["burst_fraction"][unit] = burst
        out["refractory_violation_fraction"][unit] = refractory
        out["fano_100ms"][unit] = fano_100[unit]
        out["fano_1s"][unit] = fano_1000[unit]
    return out


def _pairwise_capped(corr: np.ndarray) -> np.ndarray:
    m = corr.shape[0]
    iu_r, iu_c = np.triu_indices(m, k=1)
    vals = corr[iu_r, iu_c]
    vals = vals[np.isfinite(vals)]
    if vals.size > MAX_PAIRS:
        pick = np.linspace(0, vals.size - 1, MAX_PAIRS).round().astype(np.int64)
        vals = vals[pick]
    return vals


def _population_autocorr_time(pop: np.ndarray, bin_s: float) -> float:
    """Integrated autocorrelation time, bin_s * (1 + 2 * sum of positive lags before the first lag <= 0)."""
    centered = pop - pop.mean()
    var = float(np.dot(centered, centered))
    if centered.size < 2 or var <= 0:
        return float("nan")
    n_fft = 1 << int(np.ceil(np.log2(2 * centered.size)))
    spec = np.fft.rfft(centered, n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n_fft)[: centered.size] / var
    nonpos = np.flatnonzero(ac[1:] <= 0)
    last = int(nonpos[0]) + 1 if nonpos.size else centered.size
    return float(bin_s * (1.0 + 2.0 * np.sum(ac[1:last])))


def population_statistics(counts: np.ndarray, bin_s: float) -> dict[str, object]:
    """Population statistics from binned counts [bins, units].

    * pairwise_correlations: upper-triangle Pearson correlations among units with mean rate > 0.5 Hz (at most
      20000 pairs, taken at evenly spaced indices).
    * participation ratio of the z-scored count covariance, and that value divided by the number of units.
    * population-rate coefficient of variation and integrated autocorrelation time (seconds).
    """
    x = np.asarray(counts, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("counts must be [bins, units]")
    if bin_s <= 0:
        raise ValueError("bin_s must be positive")
    n_bins, n_units = x.shape
    rates = x.mean(axis=0) / bin_s if n_bins else np.zeros(n_units)
    active = np.flatnonzero(rates > MIN_RATE_FOR_PAIRS_HZ)

    pairs = np.empty(0)
    if active.size >= 2:
        sub = x[:, active]
        sd = sub.std(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(sub[:, sd > 0].T) if np.count_nonzero(sd > 0) >= 2 else np.empty((0, 0))
        if corr.size:
            pairs = _pairwise_capped(corr)

    z_pr = np.nan
    pr_frac = np.nan
    if n_bins > 1 and n_units > 0:
        sd_all = x.std(axis=0)
        z = np.zeros_like(x)
        good = sd_all > 0
        z[:, good] = (x[:, good] - x[:, good].mean(axis=0)) / sd_all[good]
        cov = z.T @ z / (n_bins - 1)
        eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
        denom = float(np.sum(eig ** 2))
        if denom > 0:
            z_pr = float(np.sum(eig) ** 2 / denom)
            pr_frac = z_pr / n_units

    pop = x.sum(axis=1)
    pop_mean = float(pop.mean()) if pop.size else 0.0
    pop_cv = float(pop.std() / pop_mean) if pop_mean > 0 else float("nan")
    return {
        "pairwise_correlations": pairs,
        "pairwise_correlation_median": float(np.median(pairs)) if pairs.size else float("nan"),
        "n_pairs_available": int(active.size * (active.size - 1) // 2),
        "n_active_units": int(active.size),
        "population_rate_cv": pop_cv,
        "participation_ratio": z_pr,
        "participation_ratio_fraction": pr_frac,
        "population_rate_autocorr_time_s": _population_autocorr_time(pop, bin_s) if n_bins > 1 else float("nan"),
    }


def wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """1-D Wasserstein distance between two samples, NaNs removed. NaN when either side is empty."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    return float(sps.wasserstein_distance(x, y))


def ks(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov (statistic, p-value), NaNs removed."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan"), float("nan")
    res = sps.ks_2samp(x, y)
    return float(res.statistic), float(res.pvalue)


def _clean_sample(values: np.ndarray, log: bool) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if log:
        x = np.log10(x[x > 0])
    return x


def compare_samples(synth: np.ndarray, real: np.ndarray, log: bool = False) -> dict[str, object]:
    """Compare one statistic between synthetic and real values. Same function for both sides.

    ``ks_p_descriptive`` is a descriptive p-value, not a calibrated test. Wasserstein is also reported in units of the
    real IQR so that it can be read across statistics.
    """
    a = _clean_sample(synth, log)
    b = _clean_sample(real, log)
    if a.size < MIN_COMPARE_VALUES or b.size < MIN_COMPARE_VALUES:
        return {
            "available": False,
            "reason": f"need at least {MIN_COMPARE_VALUES} finite values per side (synth {a.size}, real {b.size})",
        }
    qa = np.percentile(a, [25, 50, 75])
    qb = np.percentile(b, [25, 50, 75])
    stat, p_value = ks(a, b)
    w = wasserstein(a, b)
    iqr_real = float(qb[2] - qb[0])
    return {
        "available": True,
        "log10": bool(log),
        "n_synth": int(a.size),
        "n_real": int(b.size),
        "median_synth": float(qa[1]),
        "median_real": float(qb[1]),
        "iqr_synth": float(qa[2] - qa[0]),
        "iqr_real": iqr_real,
        "ks_statistic": stat,
        "ks_p_descriptive": p_value,
        "wasserstein": w,
        "wasserstein_over_real_iqr": float(w / iqr_real) if iqr_real > 0 else float("nan"),
    }


def _pearson_pairs(hp: np.ndarray, idx: np.ndarray, pos: np.ndarray) -> list[dict[str, float]]:
    corr = np.corrcoef(hp[:, idx].T)
    iu_r, iu_c = np.triu_indices(idx.size, k=1)
    r = corr[iu_r, iu_c]
    d = np.linalg.norm(pos[idx][iu_r] - pos[idx][iu_c], axis=1)
    rows = []
    for lo, hi in zip(DISTANCE_EDGES_UM[:-1], DISTANCE_EDGES_UM[1:]):
        sel = (d > lo - 1e-9) & (d <= hi) & np.isfinite(r)
        rows.append({
            "lo_um": float(lo),
            "hi_um": float(hi),
            "median_corr": float(np.median(r[sel])) if np.any(sel) else float("nan"),
            "n_pairs": int(np.count_nonzero(sel)),
        })
    return rows


def trace_statistics(trace_uv: np.ndarray, fs: float, xyz_um: np.ndarray | None = None) -> dict[str, object]:
    """Recording-level noise summary for a [samples, channels] trace.

    The trace is high-passed at 300 Hz (zero-phase) before measuring. Channels are dead when their MAD noise is
    below 2 uV or below 0.3 x the median channel noise. Noise PSD is the median over live channels, averaged in
    log-spaced bands. Channel correlation versus distance is only computed when ``xyz_um`` is given.
    """
    x = np.asarray(trace_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 16:
        raise ValueError("trace_uv must be [samples >= 16, channels]")
    if not np.isfinite(x).all():
        raise ValueError("trace_uv must be finite")
    if fs <= 2 * HIGHPASS_HZ:
        raise ValueError("fs must exceed twice the 300 Hz high-pass")
    sos = signal.butter(2, HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    hp = signal.sosfiltfilt(sos, x, axis=0)
    noise = np.median(np.abs(hp - np.median(hp, axis=0)), axis=0) / MAD_NORMAL_SCALE
    dead = (noise < DEAD_ABS_UV) | (noise < DEAD_REL_MEDIAN * np.median(noise))
    live = np.flatnonzero(~dead)

    nperseg = min(4096, x.shape[0])
    freqs, pxx = signal.welch(hp[:, live] if live.size else hp, fs=fs, nperseg=nperseg, axis=0)
    edges = np.geomspace(HIGHPASS_HZ, fs / 2.0, 9)
    band_psd = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (freqs >= lo) & (freqs < hi)
        band_psd.append(float(np.median(np.mean(pxx[sel], axis=0))) if np.any(sel) else float("nan"))

    out: dict[str, object] = {
        "noise_mad_uv": noise,
        "dead_mask": dead,
        "dead_fraction": float(np.mean(dead)),
        "psd_band_edges_hz": edges,
        "psd_band_uv2_per_hz": np.asarray(band_psd),
        "channel_correlation_by_distance": None,
    }
    if xyz_um is not None:
        pos = np.asarray(xyz_um, dtype=np.float64)[:, :3]
        if pos.shape[0] != x.shape[1]:
            raise ValueError("xyz_um must have one row per channel")
        if live.size >= 2:
            out["channel_correlation_by_distance"] = _pearson_pairs(hp, live, pos)
    return out


def _pearson_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    am = a - a.mean(axis=0)
    bm = b - b.mean()
    num = am.T @ bm
    den = np.sqrt(np.sum(am ** 2, axis=0) * np.sum(bm ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def modulation_index(counts: np.ndarray, signal_series: np.ndarray, max_lag_bins: int = 0) -> np.ndarray:
    """Correlation of each unit's binned counts with a behaviour series, [units].

    ``counts`` is [bins, units] and ``signal_series`` is [bins] on the same grid (the caller resamples). With
    ``max_lag_bins > 0`` the signed correlation at the lag of largest |r| in [-max_lag, max_lag] is returned. Lag k
    pairs counts[t] with signal[t + k]. NaN where a series is constant or too short.
    """
    x = np.asarray(counts, dtype=np.float64)
    s = np.asarray(signal_series, dtype=np.float64).ravel()
    if x.ndim != 2 or x.shape[0] != s.size:
        raise ValueError("counts must be [bins, units] with one row per signal sample")
    if max_lag_bins < 0:
        raise ValueError("max_lag_bins must be >= 0")
    n = s.size
    best = np.full(x.shape[1], np.nan)
    best_abs = np.full(x.shape[1], -1.0)
    for lag in range(-max_lag_bins, max_lag_bins + 1):
        if n - abs(lag) < 3:
            continue
        if lag >= 0:
            a, b = x[: n - lag], s[lag:]
        else:
            a, b = x[-lag:], s[: n + lag]
        r = _pearson_cols(a, b)
        better = np.isfinite(r) & (np.abs(r) > best_abs)
        best = np.where(better, r, best)
        best_abs = np.where(better, np.abs(r), best_abs)
    return best
