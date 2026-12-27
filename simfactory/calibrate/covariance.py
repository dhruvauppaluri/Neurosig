"""Shared rate fluctuations as a function of distance and time lag, free of spike-count noise.

For two units with counts n_i, n_j in small bins, mean(n_i(t) n_j(t + lag)) / (mean n_i mean n_j) - 1 is the covariance
of their relative rates. Poisson noise is independent between units and drops out, so no correction is needed. For one
unit with itself the same holds at lags longer than the spike history (60 ms and more).

Pairs are averaged in bins of distance along the probe, separately for pairs in the same and in different regions. The
same function is applied to real windows and to simulated sessions.
"""

from __future__ import annotations

import numpy as np

BIN_S = 0.02
LAG_BINS = (0, 1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 200)
DISTANCE_EDGES_UM = (0.0, 40.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 4000.0)
MIN_RATE_HZ = 0.5
SIGNAL_VARIANCE = 0.05                    # expected spread of the pair values; limits the weight of fast pairs


def covariance_sums(trains: list[np.ndarray], y_um: np.ndarray, region: np.ndarray, duration_s: float) -> dict[str, np.ndarray]:
    """Weighted sums over pairs. ``pair``: [same region?, distance bin, lag], ``weight``: [same region?, distance bin].

    ``auto``: [unit, lag] for the units at or above MIN_RATE_HZ, ``rate``: their rates.
    """
    rate = np.array([t.size for t in trains]) / duration_s
    keep = np.flatnonzero(rate >= MIN_RATE_HZ)
    n_bins, rate, y, label = int(round(duration_s / BIN_S)), rate[keep], np.asarray(y_um)[keep], np.asarray(region)[keep]
    counts = np.stack([np.bincount(np.minimum((trains[i] / BIN_S).astype(np.int64), n_bins - 1), minlength=n_bins)
                       for i in keep]).astype(np.float32) if keep.size else np.zeros((0, n_bins), np.float32)
    x = counts / (rate[:, None] * BIN_S).astype(np.float32) - 1.0
    n_dist, n_lag = len(DISTANCE_EDGES_UM) - 1, len(LAG_BINS)
    pair, weight, auto = np.zeros((2, n_dist, n_lag)), np.zeros((2, n_dist)), np.zeros((keep.size, n_lag))
    i, j = np.triu_indices(keep.size, 1)
    product = rate[i] * rate[j]
    w = product / (SIGNAL_VARIANCE * product + 1.0 / (BIN_S * duration_s))
    distance = np.digitize(np.abs(y[i] - y[j]), DISTANCE_EDGES_UM) - 1
    inside = distance < n_dist
    cell = ((label[i] == label[j]).astype(np.int64) * n_dist + distance)[inside]
    weight += np.bincount(cell, w[inside], 2 * n_dist).reshape(2, n_dist)
    for k, lag in enumerate(LAG_BINS):
        c = x[:, : n_bins - lag] @ x[:, lag:].T / (n_bins - lag)
        auto[:, k] = np.diag(c)
        value = 0.5 * (c[i, j] + c[j, i])
        pair[:, :, k] = np.bincount(cell, (w * value)[inside], 2 * n_dist).reshape(2, n_dist)
    return {"pair": pair, "weight": weight, "auto": auto, "rate": rate}


def signed_sharing(trains: list[np.ndarray], y_um: np.ndarray, duration_s: float, bin_s: float,
                   block_s: float = 50.0) -> np.ndarray:
    """Mean squared correlation of pairs nearer and farther than 200 um, free of sampling noise.

    Loadings of either sign cancel in a mean correlation, not in a mean square. The square is estimated as the product
    of the correlations in odd and in even blocks, so independent units give zero on average. Rates are centred
    within blocks. Returns weighted sums and weights: [near sum, far sum, near pairs, far pairs].
    """
    keep = [i for i, t in enumerate(trains) if t.size >= MIN_RATE_HZ * duration_s]
    per, blocks = int(round(block_s / bin_s)), int(duration_s // block_s)
    if len(keep) < 2 or blocks < 2:
        return np.zeros(4)
    x = np.stack([np.histogram(trains[i], per * blocks, (0.0, per * blocks * bin_s))[0] for i in keep]).astype(float)
    x = np.sqrt(x).reshape(len(keep), blocks, per)
    x -= x.mean(axis=2, keepdims=True)
    r = []
    for part in (x[:, ::2], x[:, 1::2]):
        flat = part.reshape(len(keep), -1)
        flat = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9)
        r.append(flat @ flat.T)
    i, j = np.triu_indices(len(keep), 1)
    y = np.asarray(y_um)[keep]
    near, value = np.abs(y[i] - y[j]) < 200.0, (r[0] * r[1])[i, j]
    return np.array([value[near].sum(), value[~near].sum(), near.sum(), (~near).sum()], float)


def pooled(parts: list[dict[str, np.ndarray]]) -> np.ndarray:
    """Mean covariance [same region?, distance bin, lag] over sessions."""
    total = np.sum([p["weight"] for p in parts], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum([p["pair"] for p in parts], axis=0) / total[:, :, None]


def jackknife_se(parts: list[dict[str, np.ndarray]]) -> np.ndarray:
    """Standard error of ``pooled`` over sessions (mice)."""
    n = len(parts)
    leave = np.stack([pooled(parts[:k] + parts[k + 1:]) for k in range(n)])
    return np.sqrt((n - 1) / n * np.nansum((leave - np.nanmean(leave, axis=0)) ** 2, axis=0))
