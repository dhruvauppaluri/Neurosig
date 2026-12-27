"""Movement-structure statistics that run on real and synthetic spike trains alike (pure numpy).

Conventions shared by every function:
- ``times_s`` / ``unit_ids`` are spike times (s, relative to the recording start) and integer unit indices.
- ``velocity`` is [T] (one-dimensional, e.g. wheel speed) or [T, D] (e.g. hand x/y) on the behaviour clock.
- A **positive lag means neural activity leads movement**: counts(t - lag) predicts velocity(t).
- Trial events are dicts of arrays in seconds: ``target_on_s``, ``go_cue_s``, ``move_onset_s`` and optionally
  ``direction_rad`` (movement direction, used for tuning vectors and conditions).
- Randomness (permutations, circular shifts) comes from ``SeedTree(seed).rng("behavior", "kinematics", ...)``.

These statistics describe structure only. They do not claim that a species, area or task matches the simulator;
that comparison is made by ``simfactory/calibrate/nlb.py`` and the report.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import solve as _spd_solve

from simfactory.seeds import SeedTree

RIDGE_LAMBDA = 10.0              # same ridge penalty on standardised features as simfactory.evaluate
CV_FOLDS = 5
MIN_SHIFTS = 20
DEFAULT_SHIFTS = 20
PERMUTATIONS = 1000
FDR_ALPHA = 0.05
BASELINE_S = 0.3                 # pre-target window: [target_on - BASELINE_S, target_on)
PREP_MIN_S = 0.1                 # trials with a shorter target_on -> go_cue interval are not used for prep
MOVE_WINDOW_S = (-0.1, 0.2)      # peri-movement window around move onset
N_DIRECTIONS = 8
MIN_TRIALS_PER_DIRECTION = 2
PEAK_QUANTILE = 0.95
SOFT_NORM_HZ = 5.0
PSTH_WINDOW_S = (-0.5, 0.5)      # peri-movement PSTH used for dimensionality
DEFAULT_BIN_S = 0.05
DEFAULT_MAX_LAG_S = 0.4
DECODE_LAGS_S = (-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2)


# ----------------------------------------------------------------------------- counts and windows

def bin_counts(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int, duration_s: float, bin_s: float) -> np.ndarray:
    """Spike counts [n_bins, n_units] (int64) on bins of width bin_s covering [0, duration_s)."""
    if bin_s <= 0 or duration_s <= 0:
        raise ValueError("bin_s and duration_s must be positive")
    t = np.asarray(times_s, dtype=np.float64).ravel()
    u = np.asarray(unit_ids, dtype=np.int64).ravel()
    n_bins = int(np.ceil(duration_s / bin_s - 1e-12))
    ok = np.isfinite(t) & (t >= 0.0) & (t < duration_s) & (u >= 0) & (u < n_units)
    bins = np.floor(t[ok] / bin_s).astype(np.int64)
    keep = bins < n_bins
    flat = bins[keep] * n_units + u[ok][keep]
    return np.bincount(flat, minlength=n_bins * n_units).reshape(n_bins, n_units).astype(np.int64)


def window_counts(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int, starts: np.ndarray,
                  stops: np.ndarray) -> np.ndarray:
    """Spike counts [n_windows, n_units] for windows [start, stop). Vectorised with a per-unit key offset."""
    t = np.asarray(times_s, dtype=np.float64).ravel()
    u = np.asarray(unit_ids, dtype=np.int64).ravel()
    s = np.asarray(starts, dtype=np.float64).ravel()
    e = np.asarray(stops, dtype=np.float64).ravel()
    if s.shape != e.shape:
        raise ValueError("starts and stops must have the same length")
    if s.size == 0:
        return np.zeros((0, n_units), dtype=np.int64)
    finite_t = t[np.isfinite(t)]
    lo_candidates = [s[np.isfinite(s)], e[np.isfinite(e)]] + ([finite_t] if finite_t.size else [])
    lo = min(float(x.min()) for x in lo_candidates if x.size)
    hi = max(float(x.max()) for x in lo_candidates if x.size)
    span = hi - lo + 2.0
    ok = np.isfinite(t) & (u >= 0) & (u < n_units)
    key = np.sort(u[ok] * span + (t[ok] - lo + 1.0))
    base = np.arange(n_units, dtype=np.float64)[None, :] * span
    s_key = base + (np.where(np.isfinite(s), s, lo) - lo + 1.0)[:, None]
    e_key = base + (np.where(np.isfinite(e), e, lo) - lo + 1.0)[:, None]
    counts = np.searchsorted(key, e_key, side="left") - np.searchsorted(key, s_key, side="left")
    counts[~(np.isfinite(s) & np.isfinite(e))] = 0
    return np.maximum(counts, 0).astype(np.float64)


def subsample_units(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int, n_keep: int,
                    seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Random subset of ``n_keep`` units (seeded), with spikes re-indexed to 0..n_keep-1."""
    if n_keep > n_units:
        raise ValueError(f"cannot keep {n_keep} of {n_units} units")
    rng = SeedTree(int(seed)).rng("behavior", "kinematics", "subsample")
    chosen = np.sort(rng.choice(n_units, size=n_keep, replace=False))
    remap = np.full(n_units, -1, dtype=np.int64)
    remap[chosen] = np.arange(n_keep)
    u = np.asarray(unit_ids, dtype=np.int64)
    new_ids = remap[u]
    keep = new_ids >= 0
    return np.asarray(times_s, dtype=np.float64)[keep], new_ids[keep], n_keep


def _as_2d(velocity: np.ndarray) -> np.ndarray:
    v = np.asarray(velocity, dtype=np.float64)
    return v[:, None] if v.ndim == 1 else v


def resample_velocity(behaviour_time_s: np.ndarray, velocity: np.ndarray, n_bins: int, bin_s: float) -> np.ndarray:
    """Velocity at bin centres [n_bins, D] by linear interpolation (edges clamped)."""
    centers = (np.arange(n_bins) + 0.5) * bin_s
    v = _as_2d(velocity)
    tb = np.asarray(behaviour_time_s, dtype=np.float64)
    return np.stack([np.interp(centers, tb, v[:, k]) for k in range(v.shape[1])], axis=1)


# ----------------------------------------------------------------------------- ridge and CV

def _block_edges(n: int, folds: int = CV_FOLDS) -> np.ndarray:
    return np.linspace(0, n, folds + 1).astype(np.int64)


def _ridge_cv_predict(x: np.ndarray, y: np.ndarray, gap: int, lam: float = RIDGE_LAMBDA) -> np.ndarray:
    """Contiguous-block CV prediction. ``x`` [T, F], ``y`` [T, K] -> prediction [T, K] (NaN where not predicted).

    Each fold's test block is removed from training together with ``gap`` rows on either side. One Gram
    factorisation per fold serves all K targets (the circular-shift nulls are extra columns of ``y``).
    """
    n = x.shape[0]
    edges = _block_edges(n)
    pred = np.full(y.shape, np.nan)
    for k in range(CV_FOLDS):
        a, b = edges[k], edges[k + 1]
        if b <= a:
            continue
        train = np.ones(n, dtype=bool)
        train[max(0, a - gap):min(n, b + gap)] = False
        if train.sum() < 10:
            continue
        xtr, xte = x[train], x[a:b]
        mu = xtr.mean(axis=0)
        sd = xtr.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        ztr = (xtr - mu) / sd
        zte = (xte - mu) / sd
        ym = y[train].mean(axis=0)
        gram = ztr.T @ ztr + lam * np.eye(ztr.shape[1])
        w = _spd_solve(gram, ztr.T @ (y[train] - ym), assume_a="pos", check_finite=False)
        pred[a:b] = zte @ w + ym
    return pred


def _r2_groups(y: np.ndarray, pred: np.ndarray, dims: int) -> np.ndarray:
    """Pooled R^2 per group. Columns of ``y`` are groups of ``dims`` targets each (1 - SSres / SStot)."""
    ok = np.all(np.isfinite(pred), axis=1)
    yy = y[ok].reshape(ok.sum(), -1, dims)
    pp = pred[ok].reshape(ok.sum(), -1, dims)
    ss_res = np.sum((yy - pp) ** 2, axis=(0, 2))
    ss_tot = np.sum((yy - yy.mean(axis=0, keepdims=True)) ** 2, axis=(0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)


def _lagged_features(counts: np.ndarray, lags_bins: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Features x[t] = [counts(t - d) for d in lags] on rows where every shifted index exists. Returns (x, rows)."""
    n_bins = counts.shape[0]
    lo = max(0, max(lags_bins))
    hi = n_bins + min(0, min(lags_bins))
    rows = np.arange(lo, hi)
    feats = [counts[rows - d] for d in lags_bins]
    return np.concatenate(feats, axis=1).astype(np.float64), rows


# ----------------------------------------------------------------------------- 1. lag profile

def movement_lag_profile(counts: np.ndarray, velocity: np.ndarray, bin_s: float,
                         max_lag_s: float = DEFAULT_MAX_LAG_S) -> dict[str, Any]:
    """Cross-validated R^2 of velocity decoded from counts at each lag in [-max_lag_s, +max_lag_s].

    A positive lag means neural activity leads movement (counts(t - lag) predicts velocity(t)). Returns the lag
    profile and ``best_lag_s``, the lag with the highest CV R^2 (ties go to the smaller |lag|).
    """
    counts = np.asarray(counts, dtype=np.float64)
    v = _as_2d(velocity)
    if counts.shape[0] != v.shape[0]:
        raise ValueError("counts and velocity must have the same number of bins")
    max_bins = int(round(max_lag_s / bin_s))
    lags = list(range(-max_bins, max_bins + 1))
    r2 = []
    for d in lags:
        x, rows = _lagged_features(counts, [d])
        y = v[rows]
        gap = 2 * max(abs(d), 1)
        pred = _ridge_cv_predict(x, y, gap)
        r2.append(float(_r2_groups(y, pred, y.shape[1])[0]))
    r2_arr = np.asarray(r2)
    finite = np.where(np.isfinite(r2_arr), r2_arr, -np.inf)
    order = sorted(range(len(lags)), key=lambda i: (-finite[i], abs(lags[i])))
    best = order[0]
    return {"lags_s": [lags[i] * bin_s for i in range(len(lags))], "r2": r2_arr.tolist(),
            "best_lag_s": float(lags[best] * bin_s), "best_r2": float(r2_arr[best]), "bin_s": float(bin_s),
            "n_units": int(counts.shape[1]), "n_rows_per_lag": int(v.shape[0] - max_bins * 2)}


# ----------------------------------------------------------------------------- 2. epoch modulation

def benjamini_hochberg(p: np.ndarray, alpha: float = FDR_ALPHA) -> np.ndarray:
    """Boolean mask of hypotheses rejected by the BH step-up procedure at FDR ``alpha``. NaN p-values are never
    rejected and are ignored in the count."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.shape, dtype=bool)
    valid = np.flatnonzero(np.isfinite(p))
    m = valid.size
    if m == 0:
        return out
    order = valid[np.argsort(p[valid], kind="stable")]
    thresh = alpha * np.arange(1, m + 1) / m
    passed = p[order] <= thresh
    if passed.any():
        last = int(np.flatnonzero(passed).max())
        out[order[: last + 1]] = True
    return out


def _sign_flip_p(diff: np.ndarray, rng: np.random.Generator, n_perm: int) -> np.ndarray:
    """Two-sided paired sign-flip test of mean(diff) = 0 over trials, for each column of diff [n_trials, n_units]."""
    n = diff.shape[0]
    obs = np.abs(diff.mean(axis=0))
    if n == 0:
        return np.full(diff.shape[1], np.nan)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    null = np.abs(signs @ diff / n)
    return (1.0 + np.sum(null >= obs[None, :] - 1e-12, axis=0)) / (n_perm + 1.0)


def _direction_sector(direction_rad: np.ndarray) -> np.ndarray:
    """Sector index 0..N_DIRECTIONS-1 of each direction; -1 where the direction is not finite."""
    raw = np.asarray(direction_rad, dtype=np.float64)
    finite = np.isfinite(raw)
    d = np.mod(np.where(finite, raw, 0.0), 2.0 * np.pi)
    sector = np.minimum((d / (2.0 * np.pi) * N_DIRECTIONS).astype(np.int64), N_DIRECTIONS - 1)
    return np.where(finite, sector, -1)


def _tuning_corr(rates_by_epoch: dict[str, np.ndarray], sector: np.ndarray, valid: dict[str, np.ndarray],
                 ) -> tuple[float, int]:
    """Pearson correlation of mean-centred (unit x direction) tuning, preparatory vs peri-movement."""
    tunings = []
    for name in ("prep", "move"):
        rates = rates_by_epoch[name]
        mask = valid[name] & (sector >= 0)
        table = np.full((rates.shape[1], N_DIRECTIONS), np.nan)
        for k in range(N_DIRECTIONS):
            sel = mask & (sector == k)
            if sel.sum() >= MIN_TRIALS_PER_DIRECTION:
                table[:, k] = rates[sel].mean(axis=0)
        tunings.append(table)
    a, b = tunings
    keep_sectors = np.all(np.isfinite(a), axis=0) & np.all(np.isfinite(b), axis=0)
    n_sectors = int(keep_sectors.sum())
    if n_sectors < 2:
        return float("nan"), n_sectors
    a = a[:, keep_sectors]
    b = b[:, keep_sectors]
    a = (a - a.mean(axis=1, keepdims=True)).ravel()
    b = (b - b.mean(axis=1, keepdims=True)).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan"), n_sectors
    return float(np.corrcoef(a, b)[0, 1]), n_sectors


def epoch_modulation(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int, trials: dict[str, np.ndarray],
                     seed: int = 0, permutations: int = PERMUTATIONS, fdr_alpha: float = FDR_ALPHA) -> dict[str, Any]:
    """Per-unit rates in baseline, preparatory (target_on -> go_cue) and peri-movement windows.

    Each epoch is tested against the baseline with a paired sign-flip permutation test over trials (two-sided on
    the mean per-trial rate difference). Benjamini-Hochberg at ``fdr_alpha`` across units gives the modulated
    fraction. The preparatory and movement tuning vectors (unit x movement direction, mean-centred over
    directions) are correlated when ``direction_rad`` is given; otherwise that entry is NaN.
    """
    on = np.asarray(trials.get("target_on_s", []), dtype=np.float64)
    go = np.asarray(trials.get("go_cue_s", []), dtype=np.float64)
    mv = np.asarray(trials.get("move_onset_s", []), dtype=np.float64)
    if not (on.size == go.size == mv.size) or on.size == 0:
        return {"available": False, "reason": "trials lack target_on_s, go_cue_s and move_onset_s"}
    rng = SeedTree(int(seed)).rng("behavior", "kinematics", "epoch_permutation")
    base_s = on - BASELINE_S
    base_valid = np.isfinite(on) & (base_s >= 0.0)
    prep_valid = np.isfinite(on) & np.isfinite(go) & (go - on >= PREP_MIN_S)
    move_valid = np.isfinite(mv) & (mv + MOVE_WINDOW_S[0] >= 0.0)
    windows = {
        "baseline": (base_s, on, base_valid),
        "prep": (on, go, prep_valid),
        "move": (mv + MOVE_WINDOW_S[0], mv + MOVE_WINDOW_S[1], move_valid),
    }
    rates: dict[str, np.ndarray] = {}
    valid: dict[str, np.ndarray] = {}
    for name, (a, b, ok) in windows.items():
        a_safe = np.where(ok, a, 0.0)
        b_safe = np.where(ok, b, 0.0)
        dur = np.where(ok, b - a, 1.0)[:, None]
        counts = window_counts(times_s, unit_ids, n_units, a_safe, b_safe)
        rates[name] = counts / dur
        valid[name] = ok

    out: dict[str, Any] = {"available": True, "n_units": int(n_units), "permutations": int(permutations),
                           "fdr_alpha": float(fdr_alpha), "baseline_s": BASELINE_S, "prep_min_s": PREP_MIN_S,
                           "move_window_s": list(MOVE_WINDOW_S), "n_trials": {}, "mean_rate_hz": {},
                           "reference_epoch": "baseline"}
    for name in windows:
        out["n_trials"][name] = int(valid[name].sum())
        out["mean_rate_hz"][name] = float(rates[name][valid[name]].mean()) if valid[name].any() else float("nan")

    base_ok = valid["baseline"]
    p_values: dict[str, np.ndarray] = {}
    for name in ("prep", "move"):
        both = base_ok & valid[name]
        if both.sum() < 2:
            out[f"frac_{name}_modulated"] = float("nan")
            out[f"n_{name}_modulated"] = 0
            p_values[name] = np.full(n_units, np.nan)
            continue
        diff = rates[name][both] - rates["baseline"][both]
        p = _sign_flip_p(diff, rng, permutations)
        p_values[name] = p
        mask = benjamini_hochberg(p, fdr_alpha)
        out[f"frac_{name}_modulated"] = float(mask.mean())
        out[f"n_{name}_modulated"] = int(mask.sum())
        out[f"min_p_{name}"] = float(np.nanmin(p))

    direction = trials.get("direction_rad")
    if direction is None:
        out["prep_move_tuning_corr"] = float("nan")
        out["tuning_sectors"] = 0
        out["tuning_reason"] = "no direction_rad in trials"
    else:
        sector = _direction_sector(direction)
        corr, n_sec = _tuning_corr(rates, sector, valid)
        out["prep_move_tuning_corr"] = corr
        out["tuning_sectors"] = n_sec
    return out


# ----------------------------------------------------------------------------- 3. velocity decoding

def decode_velocity(counts: np.ndarray, velocity: np.ndarray, bin_s: float, lags: np.ndarray | list[float],
                    n_shifts: int = DEFAULT_SHIFTS, seed: int = 0) -> dict[str, Any]:
    """Ridge decoding of velocity from counts stacked over ``lags`` (seconds, positive = neural leads).

    Contiguous-block 5-fold CV with a gap of twice the largest |lag|. The null repeats the CV with the velocity
    circularly shifted relative to the counts by random shifts of at least 1 s (>= ``MIN_SHIFTS``). Also returns
    the peak-velocity gain: mean predicted speed divided by mean actual speed over the samples whose speed is in
    the top 5 percent.
    """
    if n_shifts < MIN_SHIFTS:
        raise ValueError(f"n_shifts must be at least {MIN_SHIFTS}")
    counts = np.asarray(counts, dtype=np.float64)
    v = _as_2d(velocity)
    if counts.shape[0] != v.shape[0]:
        raise ValueError("counts and velocity must have the same number of bins")
    lags_bins = sorted({int(round(float(l) / bin_s)) for l in lags})
    x, rows = _lagged_features(counts, lags_bins)
    y = v[rows]
    span = max(abs(d) for d in lags_bins) if lags_bins else 0
    gap = 2 * max(span, 1)
    n_rows = rows.size
    if n_rows < 10 * CV_FOLDS or x.shape[1] == 0:
        return {"available": False, "reason": f"{n_rows} usable rows"}

    rng = SeedTree(int(seed)).rng("behavior", "kinematics", "decode_shift")
    min_shift = max(2 * span, int(np.ceil(1.0 / bin_s)))
    n_bins = v.shape[0]
    hi_shift = n_bins - min_shift
    shifts = rng.integers(min_shift, max(hi_shift, min_shift + 1), size=n_shifts)
    stacked = [y]
    for s in shifts:
        rolled = np.roll(v, int(s), axis=0)[rows]
        stacked.append(rolled)
    ystack = np.concatenate(stacked, axis=1)
    pred = _ridge_cv_predict(x, ystack, gap)
    r2_all = _r2_groups(ystack, pred, v.shape[1])
    real = float(r2_all[0])
    null = r2_all[1:]
    pred_real = pred[:, : v.shape[1]]
    speed = np.linalg.norm(y, axis=1) if v.shape[1] > 1 else np.abs(y[:, 0])
    pspeed = np.linalg.norm(pred_real, axis=1) if v.shape[1] > 1 else np.abs(pred_real[:, 0])
    ok = np.isfinite(pspeed)
    if ok.any():
        thresh = np.quantile(speed[ok], PEAK_QUANTILE)
        top = ok & (speed >= thresh)
        denom = float(speed[top].mean())
        gain = float(pspeed[top].mean() / denom) if denom > 0 else float("nan")
    else:
        gain = float("nan")
    p_value = float((1 + np.sum(null >= real)) / (null.size + 1))
    return {"available": True, "lags_s": [d * bin_s for d in lags_bins], "r2": real,
            "null_r2_median": float(np.nanmedian(null)), "null_r2_p95": float(np.nanquantile(null, 0.95)),
            "null_r2_max": float(np.nanmax(null)), "n_shifts": int(n_shifts), "p_value": p_value,
            "peak_velocity_gain": gain, "n_features": int(x.shape[1]), "n_rows": int(n_rows),
            "n_units": int(counts.shape[1]), "gap_bins": int(gap)}


# ----------------------------------------------------------------------------- 4. dimensionality

def condition_psth(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int, events_s: np.ndarray,
                   labels: np.ndarray, window_s: tuple[float, float], bin_s: float) -> np.ndarray:
    """Trial-averaged rates [n_labels, n_time, n_units] (Hz) aligned to ``events_s``. NaN where a label is empty."""
    ev = np.asarray(events_s, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int64)
    n_t = int(round((window_s[1] - window_s[0]) / bin_s))
    edges = window_s[0] + bin_s * np.arange(n_t + 1)
    n_labels = int(lab.max()) + 1 if lab.size else 0
    out = np.full((n_labels, n_t, n_units), np.nan)
    ok = np.isfinite(ev) & (lab >= 0)
    for k in range(n_labels):
        sel = ok & (lab == k)
        if not sel.any():
            continue
        starts = (ev[sel][:, None] + edges[None, :-1]).ravel()
        stops = (ev[sel][:, None] + edges[None, 1:]).ravel()
        counts = window_counts(times_s, unit_ids, n_units, starts, stops)
        per_trial = counts.reshape(int(sel.sum()), n_t, n_units) / bin_s
        out[k] = per_trial.mean(axis=0)
    return out


def population_dimensionality(psth: np.ndarray, soft_norm_hz: float = SOFT_NORM_HZ) -> dict[str, Any]:
    """Participation ratio (sum lambda)^2 / sum lambda^2 of the soft-normalised, centred trial-averaged responses.

    ``psth`` is [n_conditions, n_time, n_units]. Each unit is divided by (its range over conditions and time +
    ``soft_norm_hz``), then centred, as in Churchland et al. (2012). Returns the participation ratio and the
    fraction of variance in the first 10 components.
    """
    p = np.asarray(psth, dtype=np.float64)
    if p.ndim != 3:
        raise ValueError("psth must be [conditions, time, units]")
    flat = p.reshape(-1, p.shape[2])
    ok = np.all(np.isfinite(flat), axis=1)
    flat = flat[ok]
    if flat.shape[0] < 3 or flat.shape[1] < 2:
        return {"available": False, "reason": "need at least 3 finite samples and 2 units",
                "participation_ratio": float("nan"), "n_units": int(p.shape[2])}
    rng_range = flat.max(axis=0) - flat.min(axis=0)
    x = flat / (rng_range + soft_norm_hz)
    x = x - x.mean(axis=0, keepdims=True)
    eig = np.linalg.svd(x, compute_uv=False) ** 2
    total = float(eig.sum())
    if total <= 0:
        return {"available": True, "participation_ratio": float("nan"), "n_units": int(p.shape[2]),
                "top10_variance_fraction": float("nan"), "n_samples": int(flat.shape[0])}
    pr = float(total ** 2 / np.sum(eig ** 2))
    return {"available": True, "participation_ratio": pr, "n_units": int(p.shape[2]),
            "top10_variance_fraction": float(eig[:10].sum() / total), "n_samples": int(flat.shape[0])}


# ----------------------------------------------------------------------------- 5. summary

def structure_summary(times_s: np.ndarray, unit_ids: np.ndarray, n_units: int, duration_s: float,
                      behaviour_time_s: np.ndarray, velocity: np.ndarray, trials: dict[str, np.ndarray],
                      bin_s: float = DEFAULT_BIN_S, seed: int = 0, n_shifts: int = DEFAULT_SHIFTS,
                      permutations: int = PERMUTATIONS) -> dict[str, Any]:
    """All structure statistics for one recording, on the same bins and trials. Times must start at 0."""
    counts = bin_counts(times_s, unit_ids, n_units, duration_s, bin_s)
    n_bins = counts.shape[0]
    v = resample_velocity(behaviour_time_s, velocity, n_bins, bin_s)
    profile = movement_lag_profile(counts, v, bin_s, DEFAULT_MAX_LAG_S)
    epochs = epoch_modulation(times_s, unit_ids, n_units, trials, seed=seed, permutations=permutations)
    decode = decode_velocity(counts, v, bin_s, list(DECODE_LAGS_S), n_shifts=n_shifts, seed=seed)

    direction = trials.get("direction_rad")
    move = np.asarray(trials.get("move_onset_s", []), dtype=np.float64)
    if direction is not None and move.size:
        labels = np.where(np.isfinite(move), _direction_sector(direction), -1)
        psth = condition_psth(times_s, unit_ids, n_units, move, labels, PSTH_WINDOW_S, bin_s)
        dim = population_dimensionality(psth)
    else:
        dim = {"available": False, "reason": "no direction_rad in trials", "participation_ratio": float("nan"),
               "n_units": int(n_units)}
    return {"n_units": int(n_units), "n_bins": int(n_bins), "bin_s": float(bin_s), "duration_s": float(duration_s),
            "lag_profile": profile, "epochs": epochs, "decode_velocity": decode, "dimensionality": dim}
