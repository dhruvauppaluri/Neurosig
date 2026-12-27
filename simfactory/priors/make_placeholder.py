"""Write placeholder.json. Values are hand-chosen round numbers, not fitted to any data.

    .venv/bin/python -m simfactory.priors.make_placeholder
"""

from __future__ import annotations

import json
import math

import numpy as np

from simfactory.prior_set import PRIORS_DIR, validate_priors


def _region(parent: str, rate_hz: float, narrow: float) -> dict:
    return {"parent": parent, "log10_rate_mean": round(math.log10(rate_hz), 3), "narrow_fraction": narrow}


def _trajectory(name: str, tip: tuple[float, float, float], up: tuple[float, float, float], spans: list) -> dict:
    axis = np.asarray(up, float) / np.linalg.norm(up)
    segments, y = [], 0.0
    for region, length in spans:
        segments.append({"region": region, "y_lo_um": y, "y_hi_um": y + length})
        y += length
    return {"name": name, "tip_ccf_um": list(tip), "axis_y_ccf": [round(float(v), 6) for v in axis],
            "segments": segments, "source": "hand-drawn placeholder, not a registered insertion"}


PAYLOAD = {
    "name": "placeholder", "status": "placeholder", "version": "placeholder-1",
    "provenance": {"note": "Hand-chosen round numbers. Not calibrated on any recording."},
    "evidence": {k: "placeholder" for k in ("rates", "amplitudes", "waveform_shapes", "footprints", "density", "history",
                                            "loadings", "tuning", "noise", "channel_quality", "drift", "background",
                                            "latent_dynamics", "behavior", "trajectories")},
    "regions": {"VISp": _region("Isocortex", 3.0, 0.2), "VISa": _region("Isocortex", 3.0, 0.2),
                "MOs": _region("Isocortex", 3.0, 0.2), "CA1": _region("HPF", 2.0, 0.15), "DG": _region("HPF", 1.5, 0.2),
                "LP": _region("TH", 5.0, 0.1), "PO": _region("TH", 5.0, 0.1), "CP": _region("CNU", 2.0, 0.25),
                "SCm": _region("MB", 6.0, 0.35), "MRN": _region("MB", 8.0, 0.4)},
    "divisions": {"Isocortex": {}, "HPF": {}, "TH": {}, "CNU": {}, "MB": {}},
    "global": {"log10_rate_mean": 0.5, "log10_rate_sd": 0.5, "ln_amplitude_mean": round(math.log(90), 3),
               "ln_amplitude_sd": 0.45, "narrow_fraction": 0.2, "units_per_mm": 60.0, "burst_gain_mean": 0.8,
               "adapt_gain_mean": 0.1, "global_loading_sd": 0.2, "region_loading_sd": 0.3, "stim_gain_sd": 0.4,
               "choice_gain_sd": 0.15, "movement_gain_mean": 0.15, "movement_gain_sd": 0.3},
    "cell_classes": {
        "broad": {"trough_ms": [0.16, 0.03], "peak_to_trough_ms": [0.6, 0.1], "repol_ratio": [0.35, 0.1],
                  "repol_ms": [0.25, 0.05], "prepeak_ratio": [0.08, 0.05], "decay_um": [35.0, 8.0],
                  "propagation_ms_per_mm": [0.6, 0.3]},
        "narrow": {"trough_ms": [0.09, 0.015], "peak_to_trough_ms": [0.25, 0.05], "repol_ratio": [0.55, 0.12],
                   "repol_ms": [0.14, 0.03], "prepeak_ratio": [0.12, 0.06], "decay_um": [28.0, 6.0],
                   "propagation_ms_per_mm": [0.2, 0.15]}},
    "session": {"ln_noise_uv_mean": round(math.log(10), 3), "ln_noise_uv_sd": 0.2, "dead_fraction_mean": 0.01,
                "noisy_fraction_mean": 0.01, "ln_drift_um_mean": round(math.log(5), 3), "ln_drift_um_sd": 0.6,
                "ln_density_scale_sd": 0.3, "refractory_ms": 1.5, "burst_tau_ms": 4.0, "adapt_tau_ms": 80.0,
                "hash_units_per_mm": 200.0, "hash_amplitude_uv": 15.0, "hash_rate_hz": 3.0},
    "dynamics": {"global_tau_s": 2.0, "region_tau_s": 0.3, "arousal_tau_s": 10.0, "osc_hz": 7.0,
                 "osc_bandwidth_hz": 2.0, "osc_loading_sd": 0.1, "lick_gain_sd": 0.2, "reward_gain_sd": 0.2,
                 "arousal_gain_sd": 0.2, "movement_dir_gain_sd": 0.1, "movement_lag_s_mean": 0.05,
                 "movement_lag_s_sd": 0.05},
    "behavior": {"trial_interval_s": 3.0, "reaction_time_median_s": 0.25, "reaction_time_ln_sd": 0.6,
                 "wheel_speed_peak_rad_s": 4.0, "movement_duration_s": 0.4, "lick_rate_hz": 7.0,
                 "contrasts": [0.0, 0.0625, 0.125, 0.25, 1.0], "accuracy_by_contrast": [0.55, 0.7, 0.8, 0.9, 0.95],
                 "spontaneous_move_rate_hz": 0.1},
    "trajectories": [
        _trajectory("placeholder_visual", (7800.0, 3900.0, 3400.0), (0.2, -1.0, -0.15),
                    [("LP", 1100.0), ("DG", 700.0), ("CA1", 900.0), ("VISp", 1300.0)]),
        _trajectory("placeholder_motor", (4600.0, 5000.0, 3900.0), (0.0, -1.0, -0.1), [("CP", 2300.0), ("MOs", 1700.0)]),
        _trajectory("placeholder_midbrain", (9000.0, 4700.0, 4700.0), (0.1, -1.0, -0.1),
                    [("MRN", 1500.0), ("SCm", 1200.0), ("VISa", 1300.0)])],
}


def main() -> None:
    validate_priors(PAYLOAD)
    (PRIORS_DIR / "placeholder.json").write_text(json.dumps(PAYLOAD, indent=1) + "\n")


if __name__ == "__main__":
    main()
