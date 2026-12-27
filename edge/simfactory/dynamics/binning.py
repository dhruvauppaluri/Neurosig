"""Spike and covariate binning for latent-dynamics comparison."""

from __future__ import annotations

import numpy as np

from edge.simfactory.dynamics.load import BehaviorTrace, SpikeSession


def n_bins(duration_s: float, bin_s: float) -> int:
    return max(1, int(np.ceil(float(duration_s) / float(bin_s))))


def bin_trains(trains: list[np.ndarray], duration_s: float, bin_s: float) -> np.ndarray:
    bins = n_bins(duration_s, bin_s)
    counts = np.zeros((len(trains), bins), dtype=np.float64)
    for i, times in enumerate(trains):
        if times.size == 0:
            continue
        idx = np.floor(np.asarray(times, dtype=np.float64) / bin_s).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < bins)]
        np.add.at(counts[i], idx, 1.0)
    return counts


def resample_behavior(behavior: BehaviorTrace, duration_s: float, bin_s: float) -> dict[str, np.ndarray]:
    bins = n_bins(duration_s, bin_s)
    t = (np.arange(bins, dtype=np.float64) + 0.5) * bin_s
    src_t = np.asarray(behavior.t_s, dtype=np.float64)

    def _resample(values: np.ndarray) -> np.ndarray:
        y = np.asarray(values, dtype=np.float64)
        if y.size == 0:
            return np.zeros(bins, dtype=np.float64)
        same_grid = src_t.size > 1 and abs(float(src_t[1] - src_t[0]) - bin_s) < 1e-9
        if y.size == bins and same_grid:
            return y[:bins]
        return np.interp(t, src_t, y, left=y[0], right=y[-1])

    lick = _resample(behavior.lick)
    if behavior.t_s.size > 1:
        src_dt = float(np.median(np.diff(behavior.t_s)))
        if abs(src_dt - bin_s) > 1e-9:
            # Lick was stored as counts per source bin; convert to the new bin width.
            lick = lick * (bin_s / max(src_dt, 1e-9))
    return {
        "stim": _resample(behavior.stim),
        "choice": _resample(behavior.choice),
        "wheel_velocity": _resample(behavior.wheel_velocity),
        "lick": lick,
        "t_s": t,
    }


def session_matrices(
    session: SpikeSession,
    bin_s: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    counts = bin_trains(session.trains_s, session.duration_s, bin_s)
    cov = resample_behavior(session.behavior, session.duration_s, bin_s)
    n = counts.shape[1]
    for key, values in list(cov.items()):
        cov[key] = np.asarray(values, dtype=np.float64)[:n]
        if cov[key].size < n:
            pad = np.zeros(n, dtype=np.float64)
            pad[: cov[key].size] = cov[key]
            cov[key] = pad
    return counts, cov


def train_test_split(n_time: int, train_frac: float = 0.70) -> tuple[int, int]:
    train = max(4, int(round(n_time * train_frac)))
    train = min(train, n_time - 2)
    return train, n_time
