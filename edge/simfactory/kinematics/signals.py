"""Shared interpolation, event alignment, and lag helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


def interp_trace(src_t: np.ndarray, src_y: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    if src_t.size == 0 or src_y.size == 0:
        return np.full(query_t.shape[0], np.nan, dtype=np.float64)
    order = np.argsort(src_t)
    t = np.asarray(src_t, dtype=np.float64)[order]
    y = np.asarray(src_y, dtype=np.float64)[order]
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]
    if t.size == 0:
        return np.full(query_t.shape[0], np.nan, dtype=np.float64)
    return np.interp(query_t, t, y, left=np.nan, right=np.nan)


def finite_or_zero(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    out[~np.isfinite(out)] = 0.0
    return out


def velocity_from_position(position: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    pos = np.asarray(position, dtype=np.float64).reshape(-1)
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    vel = np.zeros_like(pos)
    if pos.size > 1 and ts.size == pos.size:
        vel[1:] = np.diff(pos) / np.clip(np.diff(ts), 1e-6, None)
    return vel


def speed_from_xy(
    x: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    likelihood: np.ndarray | None = None,
    *,
    min_likelihood: float = 0.9,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    speed = np.full(x.shape[0], np.nan, dtype=np.float64)
    if x.size < 2 or ts.size != x.size:
        return speed
    dt = np.clip(np.diff(ts), 1e-6, None)
    step = np.hypot(np.diff(x), np.diff(y)) / dt
    speed[1:] = step
    if likelihood is not None:
        like = np.asarray(likelihood, dtype=np.float64).reshape(-1)
        bad = like < min_likelihood
        speed[bad] = np.nan
        if like.size == speed.size:
            speed[1:][bad[:-1]] = np.nan
    return speed


def event_aligned_mean(
    t_s: np.ndarray,
    values: np.ndarray,
    events: np.ndarray,
    *,
    window_s: tuple[float, float] = (-0.4, 0.6),
    dt: float = 0.05,
) -> dict[str, Any]:
    t_s = np.asarray(t_s, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    events = np.asarray(events, dtype=np.float64)
    events = events[np.isfinite(events)]
    grid = np.arange(window_s[0], window_s[1] + 0.5 * dt, dt, dtype=np.float64)
    if events.size == 0 or t_s.size == 0:
        return {
            "t_s": grid.tolist(),
            "mean": None,
            "n_events": 0,
            "reason": "no finite events",
        }
    rows = []
    for event in events:
        query = event + grid
        if query[0] < t_s[0] or query[-1] > t_s[-1]:
            continue
        rows.append(np.interp(query, t_s, values))
    if not rows:
        return {
            "t_s": grid.tolist(),
            "mean": None,
            "n_events": 0,
            "reason": "no events with a full alignment window",
        }
    stacked = np.vstack(rows)
    return {
        "t_s": grid.tolist(),
        "mean": np.nanmean(stacked, axis=0).tolist(),
        "n_events": int(stacked.shape[0]),
        "reason": None,
    }


def phase_means(
    aligned: dict[str, Any],
    *,
    prep_window: tuple[float, float] = (-0.3, 0.0),
    move_window: tuple[float, float] = (0.0, 0.3),
) -> dict[str, float | None]:
    if aligned.get("mean") is None:
        return {"prep": None, "move": None, "prep_over_move": None}
    t = np.asarray(aligned["t_s"], dtype=np.float64)
    y = np.asarray(aligned["mean"], dtype=np.float64)
    prep = y[(t >= prep_window[0]) & (t < prep_window[1])]
    move = y[(t >= move_window[0]) & (t < move_window[1])]
    prep_m = None if prep.size == 0 else float(np.nanmean(prep))
    move_m = None if move.size == 0 else float(np.nanmean(move))
    ratio = None
    if prep_m is not None and move_m is not None and abs(move_m) > 1e-12:
        ratio = float(prep_m / move_m)
    return {"prep": prep_m, "move": move_m, "prep_over_move": ratio}


def lag_seconds(
    reference: np.ndarray,
    series: np.ndarray,
    dt: float,
    *,
    max_lag_s: float = 0.4,
) -> dict[str, float | None]:
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(series, dtype=np.float64)
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if a.size < 8 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return {"lag_s": None, "corr": None, "reason": "too few samples or near-zero variance"}
    a = a - np.mean(a)
    b = b - np.mean(b)
    max_lag = max(1, int(round(max_lag_s / dt)))
    best_lag = 0
    best_corr = -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            aa = a[-lag:]
            bb = b[: aa.size]
        elif lag > 0:
            aa = a[:-lag]
            bb = b[lag:]
        else:
            aa = a
            bb = b
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        if denom <= 1e-12:
            continue
        corr = float(np.dot(aa, bb) / denom)
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    # Positive lag means series follows reference.
    return {"lag_s": float(best_lag * dt), "corr": float(best_corr), "reason": None}


def curve_correlation(a: list[float] | None, b: list[float] | None) -> float | None:
    if a is None or b is None:
        return None
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    n = min(x.size, y.size)
    if n < 4:
        return None
    x = x[:n]
    y = y[:n]
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])
