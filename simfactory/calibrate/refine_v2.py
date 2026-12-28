"""Build the ``ibl_v2`` priors: two shared latent factors, fitted spike irregularity, real footprints and amplitudes.

Starts from ``ibl_v1`` (which stays as it is) and changes only what the realism report showed to be wrong:

- shared variability: two factors that every region loads on, instead of one global and one private factor per region
  (reports/simfactory/dynamics.md, shared_factors.json);
- spike history and neuron-private fluctuations from history_fit.json;
- waveform amplitude and footprint irregularity from match_footprint.py;
- the firing-rate level, matched to the same units as everything else.

Session-level quantities are then matched by fixed-point iteration on simulated sessions, with the estimators of
extract.py on both sides. Calibration mice only.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.refine_v2
writes simfactory/priors/ibl_v2.json and reports/simfactory/refine_v2.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from typing import Any

import numpy as np

from simfactory.calibrate import history_fit, refine as v1
from simfactory.calibrate.match_footprint import match_all
from simfactory.calibrate.simstats import simulate_statistics
from simfactory.dynamics.shared_study import OUT_PATH as SHARED_PATH
from simfactory.prior_set import load_priors, validate_priors

PRIORS_PATH = v1.PRIORS_PATH.with_name("ibl_v2.json")
REPORT_PATH = v1.REPORT_DIR / "refine_v2.json"
WORK_PATH = v1.EXTRACT_DIR / "ibl_v2_work.json"
ITERATIONS = 9
REGION_GAIN = 2.0                        # change of region_fraction per unit mismatch of the region correlation
# region_fraction stays inside the range of the direct estimates over insertions (0 to 0.25, shared_factors.json).
BOUNDS = {"loading_sd": (0.02, 1.5), "loading_mean_ratio": (0.0, 2.0), "region_fraction": (0.0, 0.25),
          "tau_s": (0.1, 3.0), "scale": (0.3, 2.0), "burst_factor": (0.5, 2.0), "log10_rate_lower_ratio": (0.5, 4.0)}
# statistics that count towards the loss (all are matched by an update below)
MATCHED = ("pc1_var_fraction_median", "pair_corr_mean", "loading_region_median", "tau_global_s_median",
           "ln_fano1s", "burst_frac_mean", "refr_ms_median", "log10_rate_median", "log10_rate_p10", "log10_rate_p90",
           "glm_move_spread", "glm_stim_spread", "glm_choice_spread")


def statistics(units: dict[str, np.ndarray], session: dict[str, np.ndarray], tau_region: np.ndarray) -> dict[str, float]:
    """v1.summary plus quantities that see the spread over units, because matching medians alone distorts the tails."""
    rate = np.log10(np.maximum(units["rate_hz"], 0.01))
    fano = np.log(np.maximum(units["fano1s"], 0.05))
    return {**v1.summary(units, session, tau_region),
            "log10_rate_p10": float(np.nanpercentile(rate, 10)), "log10_rate_p90": float(np.nanpercentile(rate, 90)),
            "ln_fano1s": float(np.mean(np.nanpercentile(fano, (25, 50, 75, 90)))),
            "burst_frac_mean": float(np.nanmean(units["burst_frac"]))}


def install(payload: dict[str, Any], history: dict[str, float], shared: list[dict[str, Any]]) -> None:
    """Put the fitted history parameters and the starting values of the two factors into the payload."""
    session, dynamics = payload["session"], payload["dynamics"]
    for key in ("refractory_ms", "refractory_ln_sd", "burst_tau_ms", "burst_gamma_shape", "adapt_tau_ms",
                "adapt_tau_ln_sd", "adapt_gamma_shape", "burst_offspring_max"):
        session[key] = float(history[key])
    for key in ("burst_gain_mean", "adapt_gain_mean"):
        v1._set_global_only(payload, key, history[key])
    dynamics["private"] = {key: float(history[key]) for key in ("scale", "ln_sd", "fast_fraction", "fast_tau_s",
                                                                "slow_tau_s")}
    sd = [f["sd_loading"]["median"] for f in shared]
    dynamics["shared"] = {
        "tau_s": [2.0, 1.6], "loading_sd": [0.42, 0.42 * sd[1] / sd[0]],
        "loading_mean_ratio": [f["mean_loading"]["median"] / f["sd_loading"]["median"] for f in shared],
        "region_fraction": [f["between_region_fraction"]["median"] for f in shared]}
    payload["latent_mode"] = "task_shared2"


def adjust(payload: dict[str, Any], target: dict[str, float], got: dict[str, float], fitted_burst: float) -> None:
    """One damped update.

    PC1 variance sets the level of factor 1. The correlation of a unit with its own region sets how alike a region
    loads and how strong factor 2 is, at most as strong as factor 1.
    """
    glob, dynamics = payload["global"], payload["dynamics"]
    shared, private = dynamics["shared"], dynamics["private"]

    def scale_pair(key: str, statistic: str, power: float) -> None:
        old = shared[key][0]
        new = v1._update_ratio(old, target[statistic], got[statistic], BOUNDS[key], power)
        shared[key] = [float(np.clip(v * new / old, *BOUNDS[key])) for v in shared[key]] if old > 0 else shared[key]

    first = v1._update_ratio(shared["loading_sd"][0], target["pc1_var_fraction_median"], got["pc1_var_fraction_median"],
                             BOUNDS["loading_sd"], 0.5)
    second = v1._update_ratio(shared["loading_sd"][1], target["loading_region_median"], got["loading_region_median"],
                              BOUNDS["loading_sd"], 0.5)
    shared["loading_sd"] = [first, min(first, second)]
    scale_pair("loading_mean_ratio", "pair_corr_mean", 0.5)
    scale_pair("tau_s", "tau_global_s_median", 1.0)
    step = REGION_GAIN * (target["loading_region_median"] - got["loading_region_median"])
    shared["region_fraction"] = [float(np.clip(v + step, *BOUNDS["region_fraction"])) for v in shared["region_fraction"]]
    # history_fit attributes all rate variance to private fluctuations; task and shared drive now supply part of it.
    private["scale"] = float(np.clip(private["scale"] * np.exp(v1.DAMPING * (target["ln_fano1s"] - got["ln_fano1s"])),
                                     *BOUNDS["scale"]))
    refractory = payload["session"]["refractory_ms"] + v1.DAMPING * (target["refr_ms_median"] - got["refr_ms_median"])
    payload["session"]["refractory_ms"] = float(np.clip(refractory, 1.0, 4.0))
    limits = [f * fitted_burst for f in BOUNDS["burst_factor"]]
    glob["burst_gain_mean"] = v1._update_ratio(glob["burst_gain_mean"], target["burst_frac_mean"], got["burst_frac_mean"],
                                               (limits[0], limits[1]))
    v1._shift_everywhere(payload, "log10_rate_mean",
                         v1.DAMPING * (target["log10_rate_median"] - got["log10_rate_median"]))
    width = lambda s, side: abs(s[f"log10_rate_{side}"] - s["log10_rate_median"])  # noqa: E731
    upper = (width(target, "p90") / width(got, "p90")) ** v1.DAMPING
    lower = (width(target, "p10") / width(got, "p10")) ** v1.DAMPING
    v1._scale_everywhere(payload, "log10_rate_sd", upper)
    payload["session"]["log10_rate_lower_ratio"] = float(np.clip(
        payload["session"].get("log10_rate_lower_ratio", 1.0) * lower / upper, *BOUNDS["log10_rate_lower_ratio"]))
    for key, statistic in (("movement_gain_sd", "glm_move_spread"), ("stim_gain_sd", "glm_stim_spread"),
                           ("choice_gain_sd", "glm_choice_spread")):
        new = v1._update_ratio(glob[key], target[statistic], got[statistic], v1.BOUNDS["gain_sd"])
        v1._scale_everywhere(payload, key, new / glob[key])
    payload["session"]["ln_drift_um_mean"] += v1.DAMPING * (target["ln_drift_um_mean"] - got["ln_drift_um_mean"])


def loss(target: dict[str, float], got: dict[str, float]) -> float:
    in_logs = lambda key, s: s[key] * np.log(10.0) if key.startswith("log10") else \
        s[key] if key.startswith("ln_") else np.log(max(s[key], 1e-3))  # noqa: E731
    return float(np.mean([abs(in_logs(k, got) - in_logs(k, target)) for k in MATCHED]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args()
    base_bytes = v1.PRIORS_PATH.read_bytes()
    payload = json.loads(base_bytes)
    window, session, tau, n_units = v1.real_arrays("calibration")
    history_report = json.loads(history_fit.OUT_PATH.read_text())
    shared_report = json.loads(SHARED_PATH.read_text())
    if {history_report["split"], shared_report["split"]} != {"calibration"}:
        raise ValueError("only calibration fits may enter the priors")
    payload["name"] = "ibl_v2"
    shapes = match_all(payload, window)
    print("shapes", {k: v["after"] for k, v in shapes.items() if k != "footprint"}, flush=True)
    install(payload, history_report["parameters"], shared_report["summary"])
    validate_priors(payload)

    target = statistics(window, session, tau)
    history: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any]] | None = None
    for step in range(args.iterations + 1):
        WORK_PATH.write_text(json.dumps(payload))
        sim = simulate_statistics(str(WORK_PATH), v1.SEEDS, n_units)
        got = statistics(sim["units"], sim["session"], sim["tau_region_s"])
        value = loss(target, got)
        history.append({"step": step, "loss": value, "achieved": got,
                        "shared": copy.deepcopy(payload["dynamics"]["shared"]),
                        "private_scale": payload["dynamics"]["private"]["scale"],
                        "burst_gain_mean": payload["global"]["burst_gain_mean"]})
        print(step, round(value, 4), {k: (round(got[k], 3), round(target[k], 3)) for k in target}, flush=True)
        if best is None or value < best[0]:
            best = (value, copy.deepcopy(payload))
        adjust(payload, target, got, history_report["parameters"]["burst_gain_mean"])
    payload = best[1]

    matched = "matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides"
    for key in ("shared.loading_sd", "shared.loading_mean_ratio", "shared.region_fraction", "shared.tau_s",
                "private.scale", "refractory_ms", "burst_gain_mean", "log10_rate_mean", "log10_rate_sd",
                "log10_rate_lower_ratio", "movement_gain_sd", "stim_gain_sd",
                "choice_gain_sd", "ln_drift_um_mean"):
        v1._note(payload, key, "inferred", matched)
    direct = [round(f["between_region_fraction"]["median"], 3) for f in shared_report["summary"]]
    v1._note(payload, "shared.region_fraction", "inferred", matched + f". The direct estimate from fitted loadings is {direct}; a "
             "larger value here stands in for correlation inside regions that two factors do not explain")
    for key in ("refractory_ln_sd", "burst_tau_ms", "burst_gamma_shape", "adapt_gain_mean",
                "adapt_tau_ms", "adapt_tau_ln_sd", "adapt_gamma_shape", "private.ln_sd", "private.fast_fraction",
                "private.fast_tau_s", "private.slow_tau_s"):
        v1._note(payload, key, "inferred", "searched so that simulated units give the quantiles of ISI and Fano "
                 "statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so "
                 "only the statistics are constrained, not each value")
    for key in ("ln_amplitude_mean", "ln_amplitude_sd", "narrow_fraction", "decay_um", "footprint_field",
                "peak_to_trough_ms"):
        v1._note(payload, key, "inferred", "matched on sampled neurons to calibration templates with the same estimator "
                 "(match_footprint.py)")
    for key in ("global_loading_sd", "region_loading_sd", "global_tau_s", "region_tau_s", "private_loading_sd",
                "region_loading_mean_ratio"):
        v1._note(payload, key, "inferred", "value of ibl_v1; unused in latent mode task_shared2 "
                 "(kept so that the older modes can still be run)")
    payload["evidence"].update({"history": "inferred", "loadings": "inferred"})
    payload["version"] = "ibl-v2.0"
    payload["provenance"]["refine_v2"] = {
        "script": "simfactory/calibrate/refine_v2.py", "seeds": v1.SEEDS, "report": "reports/simfactory/refine_v2.json",
        "base": "ibl_v1", "base_sha256": hashlib.sha256(base_bytes).hexdigest(),
        "history_fit_sha256": hashlib.sha256(history_fit.OUT_PATH.read_bytes()).hexdigest(),
        "shared_factors_sha256": hashlib.sha256(SHARED_PATH.read_bytes()).hexdigest()}
    payload["provenance"]["not_calibrated"] = [
        "hash background", "osc and arousal", "lick/reward/arousal gains", "movement lag and direction gains"]
    validate_priors(payload)
    PRIORS_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    REPORT_PATH.write_text(json.dumps(
        {"version": "refine-v2-1", "command": "python -m simfactory.calibrate.refine_v2", "split": "calibration",
         "target": target, "history": history, "chosen_loss": best[0], "shapes": shapes}, indent=1) + "\n")
    print("wrote", PRIORS_PATH, "loss", best[0], "digest", load_priors("ibl_v2").digest)


if __name__ == "__main__":
    main()
