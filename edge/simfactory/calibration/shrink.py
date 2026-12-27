"""Hierarchical shrinkage of region means toward a global calibration mean."""

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_KAPPA = 8.0


def shrink_mean(
    region_values: list[float],
    global_values: list[float],
    *,
    kappa: float = DEFAULT_KAPPA,
) -> dict[str, Any]:
    region = np.asarray([v for v in region_values if v is not None and np.isfinite(v)], dtype=np.float64)
    glob = np.asarray([v for v in global_values if v is not None and np.isfinite(v)], dtype=np.float64)
    if glob.size == 0:
        return {
            "raw_mean": None,
            "shrunk_mean": None,
            "n": 0,
            "effective_n": 0.0,
            "kappa": kappa,
            "global_mean": None,
        }
    global_mean = float(np.mean(glob))
    n = int(region.size)
    raw = float(np.mean(region)) if n else None
    if n == 0:
        shrunk = global_mean
        effective = 0.0
    else:
        shrunk = float((n * raw + kappa * global_mean) / (n + kappa))
        effective = float(n)
    return {
        "raw_mean": raw,
        "shrunk_mean": shrunk,
        "n": n,
        "effective_n": effective,
        "kappa": kappa,
        "global_mean": global_mean,
        "shrinkage_weight_on_global": float(kappa / (n + kappa)),
    }


def shrink_std(
    region_values: list[float],
    global_values: list[float],
    *,
    kappa: float = DEFAULT_KAPPA,
) -> dict[str, Any]:
    region = np.asarray([v for v in region_values if v is not None and np.isfinite(v)], dtype=np.float64)
    glob = np.asarray([v for v in global_values if v is not None and np.isfinite(v)], dtype=np.float64)
    global_std = float(np.std(glob)) if glob.size else None
    n = int(region.size)
    raw = float(np.std(region)) if n >= 2 else None
    if global_std is None:
        shrunk = raw
    elif raw is None:
        shrunk = global_std
    else:
        shrunk = float((n * raw + kappa * global_std) / (n + kappa))
    return {
        "raw_std": raw,
        "shrunk_std": shrunk,
        "n": n,
        "effective_n": float(n),
        "kappa": kappa,
        "global_std": global_std,
    }
