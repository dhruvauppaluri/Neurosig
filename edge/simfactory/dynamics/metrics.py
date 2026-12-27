"""Validation metrics for latent-dynamics comparison."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.calibration.extract import isi_stats


def poisson_loglik(counts: np.ndarray, rates_hz: np.ndarray, bin_s: float) -> dict[str, float]:
    lam = np.clip(np.asarray(rates_hz, dtype=np.float64) * bin_s, 1e-12, None)
    y = np.asarray(counts, dtype=np.float64)
    ll = float(np.sum(y * np.log(lam) - lam))
    n_spikes = float(np.sum(y))
    n_obs = float(y.size)
    return {
        "loglik": ll,
        "loglik_per_bin": ll / max(n_obs, 1.0),
        "loglik_per_spike": None if n_spikes <= 0 else ll / n_spikes,
        "n_spikes": n_spikes,
        "n_obs": n_obs,
    }


def bits_per_spike(model_ll: float, null_ll: float, n_spikes: float) -> float | None:
    if n_spikes <= 0:
        return None
    return float((model_ll - null_ll) / (n_spikes * np.log(2.0)))


def rate_calibration(real_rates: np.ndarray, model_rates: np.ndarray) -> dict[str, float | None]:
    real = np.asarray(real_rates, dtype=np.float64)
    model = np.asarray(model_rates, dtype=np.float64)
    if real.size == 0 or model.size == 0:
        return {"median_abs_rel_error": None, "wasserstein_hz": None}
    n = min(real.size, model.size)
    real = real[:n]
    model = model[:n]
    rel = np.abs(model - real) / np.clip(real, 1e-3, None)
    try:
        from scipy.stats import wasserstein_distance

        w = float(wasserstein_distance(real, model))
    except ImportError:
        w = float(abs(np.median(real) - np.median(model)))
    return {
        "median_abs_rel_error": float(np.median(rel)),
        "wasserstein_hz": w,
        "real_median_hz": float(np.median(real)),
        "model_median_hz": float(np.median(model)),
    }


def isi_summary(trains: list[np.ndarray]) -> dict[str, float | None]:
    cvs = []
    medians = []
    bursts = []
    for times in trains:
        stats = isi_stats(times)
        if stats["cv"] is not None:
            cvs.append(float(stats["cv"]))
        if stats["median_isi_s"] is not None:
            medians.append(float(stats["median_isi_s"]))
        if stats["burst_fraction"] is not None:
            bursts.append(float(stats["burst_fraction"]))
    return {
        "n_units": len(trains),
        "median_cv": None if not cvs else float(np.median(cvs)),
        "median_isi_s": None if not medians else float(np.median(medians)),
        "median_burst_fraction": None if not bursts else float(np.median(bursts)),
    }


def pairwise_corr_median(counts: np.ndarray, max_units: int = 40, max_pairs: int = 400) -> float | None:
    x = np.asarray(counts, dtype=np.float64)
    if x.shape[0] < 2 or x.shape[1] < 4:
        return None
    n = min(x.shape[0], max_units)
    x = x[:n]
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            if len(vals) >= max_pairs:
                break
            a = x[i] - np.mean(x[i])
            b = x[j] - np.mean(x[j])
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom <= 1e-12:
                continue
            vals.append(float(np.dot(a, b) / denom))
        if len(vals) >= max_pairs:
            break
    if not vals:
        return None
    return float(np.median(vals))


def participation_ratio(counts: np.ndarray) -> float | None:
    x = np.asarray(counts, dtype=np.float64)
    if x.shape[0] < 2 or x.shape[1] < 3:
        return None
    centered = x - np.mean(x, axis=1, keepdims=True)
    cov = centered @ centered.T / max(x.shape[1] - 1, 1)
    eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    denom = float(np.sum(eig * eig))
    if denom <= 0:
        return None
    return float((np.sum(eig) ** 2) / denom)


def ridge_decode(
    counts: np.ndarray,
    target: np.ndarray,
    train_end: int,
    *,
    ridge: float = 1.0,
) -> dict[str, float | None]:
    x = np.asarray(counts, dtype=np.float64).T
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    n = min(x.shape[0], y.size)
    x = x[:n]
    y = y[:n]
    if n < train_end + 4 or x.shape[1] < 1:
        return {"r2": None, "n_train": None, "n_test": None, "reason": "too few bins or units"}
    if float(np.std(y[train_end:])) < 1e-12:
        return {"r2": None, "n_train": int(train_end), "n_test": int(n - train_end), "reason": "held-out target has near-zero variance"}
    x_train = x[:train_end]
    y_train = y[:train_end]
    x_test = x[train_end:]
    y_test = y[train_end:]
    mean = np.mean(x_train, axis=0, keepdims=True)
    std = np.std(x_train, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    xt = (x_train - mean) / std
    xv = (x_test - mean) / std
    xt = np.column_stack([np.ones(xt.shape[0]), xt])
    xv = np.column_stack([np.ones(xv.shape[0]), xv])
    eye = np.eye(xt.shape[1], dtype=np.float64)
    eye[0, 0] = 0.0
    beta = np.linalg.solve(xt.T @ xt + ridge * eye, xt.T @ y_train)
    pred = xv @ beta
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = None if ss_tot <= 1e-12 else float(1.0 - ss_res / ss_tot)
    return {
        "r2": r2,
        "n_train": int(train_end),
        "n_test": int(n - train_end),
        "reason": None,
    }


def unit_rates_hz(counts: np.ndarray, bin_s: float) -> np.ndarray:
    duration = counts.shape[1] * bin_s
    return np.sum(counts, axis=1) / max(duration, 1e-9)


def summarize_metric_list(values: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return {"n": 0, "median": None, "mean": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
    }
