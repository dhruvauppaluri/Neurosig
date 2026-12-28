"""Whole units instead of independent parameters: joint samples of waveform shape, amplitude and footprint length.

In real units wide troughs go with late peaks and slow repolarisation, and large amplitudes with narrow troughs and short
footprints. Drawing each parameter on its own loses that. The library holds one row per calibration unit. Shape values
are the template parameters whose measured features equal those of the unit, found by iteration with the estimator of
extract.py. Amplitude and footprint length are stored as z scores within waveform class, so that regional amplitude
levels still come from the region tables. The firing rate is stored as the distance from what the region tables predict,
with the level of the animal removed, so fast units keep their waveforms and the long tail towards silence stays. Units without a footprint fit are weaker than the rest, so they are kept and
their length score is drawn at random; leaving them out would bias amplitude and shape.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simfactory.calibrate import extract
from simfactory.population import NARROW_RATE_FACTOR, UNIT_LIBRARY_COLUMNS, broad_log10_shift
from simfactory.prior_set import PriorSet
from simfactory.waveforms import TemplateShape, template_kernel

SHAPE_KEYS = ("trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio")
FLOORS = {"trough_ms": 0.02, "peak_to_trough_ms": 0.1, "repol_ratio": 0.01, "repol_ms": 0.03, "prepeak_ratio": 0.0}
CEILINGS = {"trough_ms": 0.3, "peak_to_trough_ms": 1.2, "repol_ratio": 1.5, "repol_ms": 0.6, "prepeak_ratio": 0.9}
ITERATIONS = 12
MAX_ROWS = 1500
RATE_MIN_HZ = 1.0 / 300.0                 # one spike in the window
TOLERANCE = 0.1                           # largest accepted relative error of a reproduced feature (absolute for prepeak)


def features_of(parameters: dict[str, float]) -> dict[str, float] | None:
    try:
        kernel = template_kernel(TemplateShape(**parameters), np.zeros(1), extract.FS_HZ)
    except ValueError:                    # the lobes swallow the trough
        return None
    return extract.waveform_features(kernel[:, 0].astype(float) * 100.0)


def invert(measured: dict[str, float]) -> tuple[dict[str, float], float]:
    """Template parameters whose features equal ``measured``, and the largest remaining error."""
    p = {k: float(np.clip(measured[k], FLOORS[k], CEILINGS[k])) for k in SHAPE_KEYS}
    best, best_error = dict(p), np.inf
    for _ in range(ITERATIONS):
        got = features_of(p)
        if got is None or not all(np.isfinite(got[k]) for k in SHAPE_KEYS):
            break
        error = max(max(abs(got[k] / measured[k] - 1.0) for k in SHAPE_KEYS[:-1]),
                    abs(got["prepeak_ratio"] - measured["prepeak_ratio"]))
        if error < best_error:
            best, best_error = dict(p), error
        for k in SHAPE_KEYS[:-1]:
            p[k] = float(np.clip(p[k] * (measured[k] / max(got[k], 1e-6)) ** 0.7, FLOORS[k], CEILINGS[k]))
        p["prepeak_ratio"] = float(np.clip(p["prepeak_ratio"] + 0.7 * (measured["prepeak_ratio"] - got["prepeak_ratio"]),
                                           0.0, CEILINGS["prepeak_ratio"]))
    return best, best_error


def normal_scores(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Standard-normal quantile of each value within its group; NaN stays NaN."""
    from scipy.special import ndtri

    out = np.full(values.size, np.nan)
    for g in np.unique(groups):
        index = np.flatnonzero((groups == g) & np.isfinite(values))
        rank = np.argsort(np.argsort(values[index], kind="stable"), kind="stable")
        out[index] = ndtri((rank + 0.5) / index.size)
    return out


def rate_offsets(window: dict[str, np.ndarray], priors: PriorSet, narrow: np.ndarray) -> np.ndarray:
    """Log10 rate of every unit minus region level, class shift and the (shrunken) level of its animal."""
    region, pid = window["region"].astype(str), window["pid"].astype(str)
    expected = np.empty(region.size)
    for name in set(region.tolist()):
        inside, share = region == name, priors.region_value(name, "narrow_fraction")
        expected[inside] = priors.region_value(name, "log10_rate_mean") + np.where(
            narrow[inside], np.log10(NARROW_RATE_FACTOR), broad_log10_shift(share))
    rest = np.log10(np.maximum(np.asarray(window["rate_hz"], float), RATE_MIN_HZ)) - expected
    sd, overall = priors.history_spread("log10_rate_session_sd", 0.0), rest.mean()
    out = rest.copy()
    for p in set(pid.tolist()):
        inside = pid == p
        error = rest[inside].var() / inside.sum()
        out[inside] -= (rest[inside].mean() - overall) * sd ** 2 / max(sd ** 2 + error, 1e-12)
    return out


def build(window: dict[str, np.ndarray], priors: PriorSet, seed: int = 20) -> dict[str, Any]:
    """Library block for the priors from the calibration windows, with the share of units it could reproduce."""
    narrow = np.asarray(window["peak_to_trough_ms"], float) < extract.NARROW_PTT_MS
    amplitude = normal_scores(np.asarray(window["amp_uv"], float), window["pid"].astype(str))
    decay = normal_scores(np.asarray(window["L_exp_um"], float), narrow)
    unfitted = ~np.isfinite(decay)
    decay[unfitted] = np.random.default_rng([seed, 1]).standard_normal(int(unfitted.sum()))
    offset = rate_offsets(window, priors, narrow)
    propagation = np.clip(np.nan_to_num(np.asarray(window["prop_ms_per_mm"], float), nan=0.8), 0.0, 5.0)
    values = {k: np.asarray(window[k], float) for k in SHAPE_KEYS}
    usable = np.isfinite(amplitude) & np.all([np.isfinite(v) for v in values.values()], axis=0) \
        & np.all([values[k] > 0 for k in SHAPE_KEYS[:-1]], axis=0)
    order = np.random.default_rng(seed).permutation(np.flatnonzero(usable))
    rows, tried = [], 0
    for i in order:
        tried += 1
        p, error = invert({k: float(values[k][i]) for k in SHAPE_KEYS})
        if error > TOLERANCE:
            continue
        rows.append([int(narrow[i]), *(round(p[k], 5) for k in SHAPE_KEYS), round(float(propagation[i]), 4),
                     round(float(amplitude[i]), 3), round(float(decay[i]), 3), round(float(offset[i]), 3)])
        if len(rows) == MAX_ROWS:
            break
    return {"columns": list(UNIT_LIBRARY_COLUMNS), "rows": rows, "evidence": "measured",
            "detail": {"source": "calibration units, simfactory/calibrate/unit_library.py", "seed": seed, "tried": tried,
                       "kept": len(rows), "usable": int(usable.sum()), "units": int(narrow.size), "random_length": int(unfitted.sum()), "tolerance": TOLERANCE}}
