"""Versioned factory priors: schema, loading, and region fallback.

A priors file is JSON. ``simfactory/priors/placeholder.json`` holds hand-chosen
values that were not fitted to any recording. Calibrated files are written by
``simfactory.calibrate.fit`` from the calibration split only.

Every scalar prior belongs to a group listed in ``evidence`` with one of the
labels in ``EVIDENCE``. Reports must use those labels and never call a
placeholder calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from simfactory.config import DECAY_MODELS, LATENT_MODES

PRIORS_DIR = Path(__file__).resolve().parent / "priors"
EVIDENCE = ("measured", "inferred", "assumed", "placeholder")

# Per-region keys (also required in "global"). A region entry may omit any of them.
REGION_KEYS = {
    "log10_rate_mean": "mean of log10 firing rate (Hz) over units",
    "log10_rate_sd": "SD of log10 firing rate over units",
    "ln_amplitude_mean": "mean of ln trough amplitude (uV) on the peak site",
    "ln_amplitude_sd": "SD of ln trough amplitude",
    "narrow_fraction": "fraction of narrow-waveform units",
    "units_per_mm": "resolvable units per mm of shank",
    "burst_gain_mean": "mean burst_gain (log-rate)",
    "adapt_gain_mean": "mean adapt_gain (log-rate per spike)",
    "global_loading_sd": "SD of loadings on the global factor",
    "region_loading_sd": "SD of loadings on the region factor",
    "stim_gain_sd": "SD of contralateral stimulus gain",
    "choice_gain_sd": "SD of choice gain",
    "movement_gain_mean": "mean gain on normalised movement speed",
    "movement_gain_sd": "SD of gain on normalised movement speed",
}
# [mean, sd] of each template shape column, by waveform class.
SHAPE_KEYS = ("trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio", "decay_um",
              "propagation_ms_per_mm")
SESSION_KEYS = ("ln_noise_uv_mean", "ln_noise_uv_sd", "dead_fraction_mean", "noisy_fraction_mean",
                "ln_drift_um_mean", "ln_drift_um_sd", "ln_density_scale_sd", "refractory_ms", "burst_tau_ms",
                "adapt_tau_ms", "hash_units_per_mm", "hash_amplitude_uv", "hash_rate_hz")
DYNAMICS_KEYS = ("global_tau_s", "region_tau_s", "arousal_tau_s", "osc_hz", "osc_bandwidth_hz", "osc_loading_sd",
                 "lick_gain_sd", "reward_gain_sd", "arousal_gain_sd", "movement_dir_gain_sd", "movement_lag_s_mean",
                 "movement_lag_s_sd")
# Optional blocks of "dynamics".
SHARED_KEYS = ("tau_s", "loading_sd", "loading_mean_ratio", "region_fraction")
TUNING_KEYS = ("tail", "rate_slope", "movement_rate_slope", "peak_rate_hz")
TUNING_SHAPE_KEYS = ("movement_tail", "movement_skew", "stim_tail", "choice_tail")   # optional; absent = "tail", no skew
MULTIUNIT_COLUMNS = ("log10_rate", "ln_amplitude")
LOCAL_KEYS = ("tau_s", "loading_mean", "loading_cv", "wide_fraction", "length_um")
PRIVATE_KEYS = ("scale", "ln_sd", "fast_fraction", "fast_tau_s", "slow_tau_s")
BEHAVIOR_KEYS = ("trial_interval_s", "reaction_time_median_s", "reaction_time_ln_sd", "wheel_speed_peak_rad_s",
                 "movement_duration_s", "lick_rate_hz", "accuracy_by_contrast", "contrasts", "spontaneous_move_rate_hz")


@dataclass(frozen=True)
class PriorSet:
    payload: dict[str, Any]
    source: str

    @property
    def name(self) -> str:
        return str(self.payload["name"])

    @property
    def status(self) -> str:
        """"placeholder" or "ibl-calibrated"."""
        return str(self.payload["status"])

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.payload, sort_keys=True).encode()).hexdigest()[:16]

    @property
    def regions(self) -> dict[str, dict[str, Any]]:
        return self.payload["regions"]

    @property
    def trajectories(self) -> list[dict[str, Any]]:
        return self.payload["trajectories"]

    def region_value(self, region: str, key: str) -> float:
        """Region value, else its parent division's, else the global value."""
        if key not in REGION_KEYS:
            raise KeyError(key)
        entry = self.regions.get(region, {})
        if entry.get(key) is not None:
            return float(entry[key])
        parent = self.payload["divisions"].get(entry.get("parent", ""), {})
        if parent.get(key) is not None:
            return float(parent[key])
        return float(self.payload["global"][key])

    def shape(self, cell_class: str, key: str) -> tuple[float, float]:
        mean, sd = self.payload["cell_classes"][cell_class][key]
        return float(mean), float(sd)

    def session(self, key: str) -> float:
        return float(self.payload["session"][key])

    def common_noise_ln(self) -> tuple[float, float] | None:
        """(mean, SD) of ln common-mode noise (uV), or None when the priors do not describe a common mode."""
        mean = self.payload["session"].get("ln_common_noise_uv_mean")
        return None if mean is None else (float(mean), float(self.payload["session"]["ln_common_noise_uv_sd"]))

    def noise_model(self) -> dict[str, Any]:
        """Recording fields that describe noise colour and spread; keys the priors do not describe are absent."""
        keys = ("noise_spatial_um", "noise_shared_fraction", "noise_band_db")
        return {k: self.payload["session"][k] for k in keys if k in self.payload["session"]}

    def dynamics(self, key: str) -> float:
        return float(self.payload["dynamics"][key])

    @property
    def region_loading_mean_ratio(self) -> float:
        """Mean of region loadings in units of their SD. Above 0, units of a region tend to co-fluctuate."""
        return float(self.payload["dynamics"].get("region_loading_mean_ratio", 0.0))

    @property
    def private_loading_sd(self) -> float:
        """Half-normal scale of neuron-private slow rate fluctuations; 0 when the priors do not describe them."""
        return float(self.payload["dynamics"].get("private_loading_sd", 0.0))

    @property
    def latent_mode(self) -> str:
        """Shared-variability model the loadings were fitted with."""
        return str(self.payload.get("latent_mode", "task_glm"))

    @property
    def shared(self) -> dict[str, list[float]] | None:
        """Two shared factors: tau_s, loading_sd, loading_mean_ratio and region_fraction, one value per factor."""
        return self.payload["dynamics"].get("shared")

    @property
    def local(self) -> dict[str, list[float]] | None:
        """Fast and slow field over depth: LOCAL_KEYS, two values each (fast, slow)."""
        return self.payload["dynamics"].get("local")

    @cached_property
    def unit_library(self) -> np.ndarray | None:
        """Rows of real units, columns as in population.UNIT_LIBRARY_COLUMNS, or None."""
        block = self.payload.get("unit_library")
        return None if block is None else np.asarray(block["rows"], dtype=np.float64)

    @cached_property
    def multiunit(self) -> np.ndarray | None:
        """Rows of real poorly isolated clusters, columns MULTIUNIT_COLUMNS, or None when the priors have none."""
        block = self.payload.get("multiunit")
        return None if block is None else np.asarray(block["rows"], dtype=np.float64)

    @property
    def private(self) -> dict[str, float] | None:
        """Neuron-private fluctuations with a lognormal spread over neurons and a fast and a slow part."""
        return self.payload["dynamics"].get("private")

    @property
    def tuning(self) -> dict[str, float] | None:
        """Shape of the task gains over neurons: TUNING_KEYS. None means normal and independent of the rate."""
        return self.payload["dynamics"].get("tuning")

    def history_spread(self, key: str, default: float) -> float:
        """Optional spread parameters of the spike-history columns (session block)."""
        return float(self.payload["session"].get(key, default))

    @property
    def decay_model(self) -> str:
        """Spatial decay that ``decay_um`` was defined with. A length constant means nothing without it."""
        return str(self.payload.get("decay_model", "offset_reciprocal"))

    @property
    def behavior(self) -> dict[str, Any]:
        return self.payload["behavior"]

    def summary(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "version": self.payload["version"], "digest": self.digest,
                "source": self.source, "provenance": self.payload["provenance"], "evidence": self.payload["evidence"],
                "n_regions": len(self.regions), "n_trajectories": len(self.trajectories)}


def validate_priors(payload: dict[str, Any]) -> None:
    for key in ("name", "status", "version", "provenance", "evidence", "regions", "divisions", "global",
                "cell_classes", "session", "dynamics", "behavior", "trajectories"):
        if key not in payload:
            raise ValueError(f"priors file lacks {key!r}")
    if payload["status"] not in ("placeholder", "ibl-calibrated"):
        raise ValueError("status must be placeholder or ibl-calibrated")
    bad = {k: v for k, v in payload["evidence"].items() if v not in EVIDENCE}
    if bad:
        raise ValueError(f"evidence labels must be one of {EVIDENCE}: {bad}")
    if payload["status"] == "placeholder" and set(payload["evidence"].values()) & {"measured", "inferred"}:
        raise ValueError("a placeholder priors file cannot claim measured or inferred values")
    for section, keys in (("global", REGION_KEYS), ("session", SESSION_KEYS), ("dynamics", DYNAMICS_KEYS),
                          ("behavior", BEHAVIOR_KEYS)):
        missing = [k for k in keys if payload[section].get(k) is None]
        if missing:
            raise ValueError(f"priors section {section!r} lacks {missing}")
    if payload.get("decay_model", "offset_reciprocal") not in DECAY_MODELS:
        raise ValueError(f"decay_model must be one of {DECAY_MODELS}")
    mode, shared, private = payload.get("latent_mode", "task_glm"), payload["dynamics"].get("shared"), \
        payload["dynamics"].get("private")
    if mode not in LATENT_MODES:
        raise ValueError(f"latent_mode must be one of {LATENT_MODES}")
    if mode == "task_shared2" and shared is None:
        raise ValueError("latent_mode task_shared2 needs dynamics.shared")
    local = payload["dynamics"].get("local")
    if mode == "task_local" and local is None:
        raise ValueError("latent_mode task_local needs dynamics.local")
    if local is not None and any(len(local.get(k, ())) != 2 for k in LOCAL_KEYS):
        raise ValueError(f"dynamics.local needs two values for each of {LOCAL_KEYS}")
    if shared is not None and any(len(shared.get(k, ())) != 2 for k in SHARED_KEYS):
        raise ValueError(f"dynamics.shared needs two values for each of {SHARED_KEYS}")
    tuning = payload["dynamics"].get("tuning")
    if tuning is not None and any(tuning.get(k) is None for k in TUNING_KEYS):
        raise ValueError(f"dynamics.tuning needs {TUNING_KEYS}")
    if tuning is not None and set(tuning) - set(TUNING_KEYS) - set(TUNING_SHAPE_KEYS):
        raise ValueError(f"unknown keys in dynamics.tuning: {sorted(set(tuning) - set(TUNING_KEYS) - set(TUNING_SHAPE_KEYS))}")
    multiunit = payload.get("multiunit")
    if multiunit is not None:
        rows = np.asarray(multiunit["rows"], dtype=float)
        if rows.ndim != 2 or rows.shape[1] != len(MULTIUNIT_COLUMNS) or not np.isfinite(rows).all():
            raise ValueError(f"multiunit.rows needs finite columns {MULTIUNIT_COLUMNS}")
    if private is not None and any(private.get(k) is None for k in PRIVATE_KEYS):
        raise ValueError(f"dynamics.private needs {PRIVATE_KEYS}")
    for name in ("broad", "narrow"):
        missing = [k for k in SHAPE_KEYS if k not in payload["cell_classes"].get(name, {})]
        if missing:
            raise ValueError(f"cell class {name} lacks {missing}")
    if not payload["trajectories"]:
        raise ValueError("at least one trajectory is required")
    for item in payload["trajectories"]:
        spans = item["segments"]
        if any(a["y_hi_um"] != b["y_lo_um"] for a, b in zip(spans, spans[1:])):
            raise ValueError(f"trajectory {item['name']} has gaps between segments")
        if any(s["y_hi_um"] <= s["y_lo_um"] for s in spans):
            raise ValueError(f"trajectory {item['name']} has an empty segment")
        axis = np.asarray(item["axis_y_ccf"], dtype=float)
        if axis.shape != (3,) or abs(np.linalg.norm(axis) - 1) > 1e-3:
            raise ValueError(f"trajectory {item['name']} axis_y_ccf must be a unit vector")


def load_priors(name_or_path: str) -> PriorSet:
    path = Path(name_or_path)
    if path.suffix != ".json":
        path = PRIORS_DIR / f"{name_or_path}.json"
    if not path.exists():
        known = sorted(p.stem for p in PRIORS_DIR.glob("*.json"))
        raise FileNotFoundError(f"no priors {name_or_path!r}; available: {known}")
    payload = json.loads(path.read_text())
    validate_priors(payload)
    return PriorSet(payload, source=path.name)
