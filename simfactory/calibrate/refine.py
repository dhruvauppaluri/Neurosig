"""Turn direct IBL estimates (fit.py) into simulator parameters by matching statistics of simulated sessions.

Only calibration mice are used. Two kinds of step:

1. Unit fixes that need no simulation: waveform-trough amplitude instead of the sorter's amplitude, robust shape
   spread, lick rate from de-duplicated licks, measured AP noise and common mode (raw_noise.json).
   Spike shape, wheel movement and noise colour are then matched against their own estimators.
2. Fixed-point matching. Parameters are nudged until the estimators of extract.py give the same value on simulated
   sessions as on the 12 calibration windows. The targets and what each iteration achieved go into the report.

    .venv/bin/python -m simfactory.calibrate.refine
reads reports/simfactory/ibl_v1_direct.json and writes simfactory/priors/ibl_v1.json and
reports/simfactory/refine.json. The validation split is never read here; see realism.py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from simfactory.calibrate import splits
from simfactory.behavior import sample_behavior
from simfactory.calibrate.extract import EXTRACT_DIR, waveform_features, wheel_bouts
from simfactory.calibrate.raw_noise import OUT_PATH as RAW_NOISE_PATH, measure
from simfactory.calibrate.simstats import simulate_statistics
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.population import _shape_columns
from simfactory.prior_set import load_priors, validate_priors
from simfactory.recording import Recorder
from simfactory.seeds import SeedTree
from simfactory.waveforms import neuron_shape, template_kernel

REPORT_DIR = splits.REPO / "reports" / "simfactory"
DIRECT_PATH = REPORT_DIR / "ibl_v1_direct.json"
PRIORS_PATH = splits.REPO / "simfactory" / "priors" / "ibl_v1.json"
REPORT_PATH = REPORT_DIR / "refine.json"
WORK_PATH = EXTRACT_DIR / "ibl_v1_work.json"
RAW_IBL = splits.REPO / "data" / "simfactory" / "raw" / "ibl"
SEEDS = list(range(101, 113))            # development seeds; realism.py uses others
NOISE_SEEDS = list(range(201, 213))
ITERATIONS = 8
DAMPING = 0.7
LICK_DEDUP_S = 0.05                      # tongue detections closer than this are one lick
LICK_BOUT_GAP_S = 0.5
NEAR_UM, FAR_UM = 30.0, 120.0            # inside the 20-40 and 100-150 um bins of raw_noise.measure
SHAPE_MATCHED = ("trough_ms", "peak_to_trough_ms", "repol_ratio")
SHAPE_DRAWS = 400
BOUNDS = {"burst_gain_mean": (0.0, 6.0), "refractory_ms": (0.5, 4.0), "loading": (0.02, 1.5), "gain_sd": (0.02, 3.0),
          "tau_s": (0.2, 60.0), "region_loading_mean_ratio": (0.0, 3.0)}


def robust_mean_sd(values: np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    p16, p50, p84 = np.percentile(v[np.isfinite(v)], [15.87, 50.0, 84.13])
    return float(p50), float(0.5 * (p84 - p16))


def lick_rate_hz(times_s: np.ndarray) -> float:
    """Median within-bout lick rate after merging detections closer than LICK_DEDUP_S."""
    t = np.sort(np.asarray(times_s, dtype=float))
    if t.size < 10:
        return float("nan")
    kept = [t[0]]
    for value in t[1:]:
        if value - kept[-1] >= LICK_DEDUP_S:
            kept.append(value)
    interval = np.diff(np.asarray(kept))
    interval = interval[interval < LICK_BOUT_GAP_S]
    return float(1.0 / np.median(interval)) if interval.size >= 10 else float("nan")


def _spread(values: np.ndarray) -> float:
    return robust_mean_sd(values)[1]


def _scale_everywhere(payload: dict[str, Any], key: str, factor: float) -> None:
    for block in (payload["global"], *payload["divisions"].values(), *payload["regions"].values()):
        if block.get(key) is not None:
            block[key] = float(block[key] * factor)


def _shift_everywhere(payload: dict[str, Any], key: str, shift: float) -> None:
    for block in (payload["global"], *payload["divisions"].values(), *payload["regions"].values()):
        if block.get(key) is not None:
            block[key] = float(block[key] + shift)


def _set_global_only(payload: dict[str, Any], key: str, value: float) -> None:
    for block in (*payload["divisions"].values(), *payload["regions"].values()):
        block.pop(key, None)
    payload["global"][key] = float(value)


def _note(payload: dict[str, Any], key: str, evidence: str, reason: str) -> None:
    payload["evidence_detail"][key] = {"evidence": evidence, "reason": reason}


def _insertions(split: str) -> list[dict[str, Any]]:
    return [r for r in json.loads(RAW_NOISE_PATH.read_text())["insertions"] if r["split"] == split]


def noise_targets(split: str) -> dict[str, np.ndarray]:
    stats = [r["stats"] for r in _insertions(split)]
    raw = np.array([s["raw"]["noise_median_uv"] for s in stats])
    car = np.array([s["car"]["noise_median_uv"] for s in stats])
    return {"raw_uv": raw, "car_uv": car, "common_uv": np.sqrt(np.maximum(raw ** 2 - car ** 2, 0.25))}


def apply_unit_fixes(payload: dict[str, Any], window: dict[str, np.ndarray], table: dict[str, np.ndarray]) -> dict:
    out: dict[str, Any] = {}
    lookup = {(p, int(c)): a for p, c, a in zip(table["pid"], table["cluster_id"], table["ln_amp_uv"])}
    ln_table = np.array([lookup.get((p, int(c)), np.nan) for p, c in zip(window["pid"], window["cluster_id"])])
    ln_wave = np.log(np.maximum(window["amp_uv"], 1.0))
    ratio = ln_wave - ln_table
    shift = float(np.nanmedian(ratio))
    _shift_everywhere(payload, "ln_amplitude_mean", shift)
    out["amplitude"] = {"n_units": int(np.isfinite(ratio).sum()), "ln_shift": shift,
                        "wave_over_table": float(np.exp(shift))}
    _note(payload, "ln_amplitude_mean", "measured",
          f"table mean of ln amplitude shifted by {shift:.3f}, the median ln ratio of the mean-waveform trough on the "
          f"peak site to the table amplitude over {out['amplitude']['n_units']} fetched units")

    columns = {"trough_ms": "trough_ms", "peak_to_trough_ms": "peak_to_trough_ms", "repol_ratio": "repol_ratio",
               "repol_ms": "repol_ms", "prepeak_ratio": "prepeak_ratio", "decay_um": "L_exp_um",
               "propagation_ms_per_mm": "prop_ms_per_mm"}
    for cls in ("broad", "narrow"):
        for key, column in columns.items():
            values = window[column][window["cls"] == cls]
            values = values[np.isfinite(values)]
            if values.size >= 20:
                payload["cell_classes"][cls][key] = [round(v, 6) for v in robust_mean_sd(values)]
                inferred = key in ("decay_um", "propagation_ms_per_mm")
                _note(payload, f"{cls}.{key}", "inferred" if inferred else "measured",
                      f"median and half the 16-84 % range over {values.size} {cls} units"
                      + (" (exponential footprint fit)" if key == "decay_um" else ""))
    payload["decay_model"] = "exponential"
    out["footprint_residual_median"] = {k: float(np.nanmedian(window[f"res_{k}"])) for k in ("offset", "line", "exp")}

    rates = {}
    for pid in sorted(set(window["pid"].tolist())):
        path = RAW_IBL / pid / "alf__licks.times.npy"
        if path.exists():
            rates[pid] = lick_rate_hz(np.load(path))
    payload["behavior"]["lick_rate_hz"] = round(float(np.nanmedian(list(rates.values()))), 4)
    out["lick_rate_hz"] = rates
    _note(payload, "lick_rate_hz", "measured", f"1 / median within-bout interval after merging detections closer than "
          f"{LICK_DEDUP_S * 1000:.0f} ms, median of {len(rates)} calibration sessions")

    targets = noise_targets("calibration")
    ln_common = np.log(targets["common_uv"])
    payload["session"]["ln_common_noise_uv_mean"] = float(ln_common.mean())
    payload["session"]["ln_common_noise_uv_sd"] = float(ln_common.std(ddof=1))
    ln_car = np.log(targets["car_uv"])
    payload["session"]["ln_noise_uv_mean"] = float(ln_car.mean())
    payload["session"]["ln_noise_uv_sd"] = float(ln_car.std(ddof=1))
    n = len(ln_car)
    for key in ("ln_common_noise_uv_mean", "ln_common_noise_uv_sd"):
        _note(payload, key, "measured", f"sqrt(raw^2 - CAR^2) of MAD noise in one raw 1 s chunk of {n} insertions")
    # Pool burst estimates: the direct per-region numbers are ratios to a Poisson rate, not simulator gains.
    _set_global_only(payload, "burst_gain_mean", 1.0)
    return out


def _update_ratio(value: float, target: float, achieved: float, bounds: tuple[float, float], power: float = 1.0) -> float:
    if not (np.isfinite(achieved) and np.isfinite(target)) or achieved <= 0 or target <= 0:
        return value
    return float(np.clip(value * (target / achieved) ** (DAMPING * power), *bounds))


def summary(units: dict[str, np.ndarray], session: dict[str, np.ndarray], tau_region: np.ndarray) -> dict[str, float]:
    """The matched quantities. Called with real arrays and with simulated arrays."""
    return {"burst_frac_median": float(np.nanmedian(units["burst_frac"])),
            "refr_ms_median": float(np.nanmedian(units["refr_ms"])),
            "log10_rate_median": float(np.nanmedian(np.log10(np.maximum(units["rate_hz"], 1e-3)))),
            "pair_corr_mean": float(np.nanmean(session["pair_corr_mean"])),
            "loading_region_median": float(np.nanmedian(units["loading_region"])),
            "fano1s_median": float(np.nanmedian(units["fano1s"])),
            "isi_cv_median": float(np.nanmedian(units["isi_cv"])),
            "lv_median": float(np.nanmedian(units["lv"])),
            "pc1_var_fraction_median": float(np.nanmedian(session["pc1_var_fraction"])),
            "tau_global_s_median": float(np.nanmedian(session["tau_global_s"])),
            "tau_region_s_median": float(np.nanmedian(tau_region)),
            "glm_move_mean": robust_mean_sd(units["glm_move"])[0], "glm_move_spread": _spread(units["glm_move"]),
            "glm_stim_spread": _spread(units["glm_stim"]), "glm_choice_spread": _spread(units["glm_choice"]),
            "ln_drift_um_mean": float(np.nanmean(np.log(session["drift_rms_um"])))}


def real_arrays(split: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, list[int]]:
    data = np.load(EXTRACT_DIR / f"window_units_{split}.npz", allow_pickle=True)
    units = {k: data[k] for k in data.files}
    report = json.loads((REPORT_DIR / "calibration_extract.json").read_text())["splits"][split]["window_insertions"]
    keys = ("pc1_var_fraction", "tau_global_s", "pair_corr_mean", "pair_corr_median", "drift_rms_um",
            "wheel_peak_speed_rad_s_median", "wheel_movement_duration_s_median")
    as_float = lambda v: float("nan") if v is None else float(v)  # noqa: E731
    session = {k: np.array([as_float(r["session"].get(k)) for r in report]) for k in keys}
    tau = np.array([as_float(t) for r in report for t in r["session"].get("tau_region_s", [])])
    return units, session, tau, [int(r["n_good_units"]) for r in report]


def adjust(payload: dict[str, Any], target: dict[str, float], got: dict[str, float]) -> None:
    """One damped fixed-point update of the parameters from the mismatch of the matched statistics."""
    session, dynamics, glob = payload["session"], payload["dynamics"], payload["global"]
    burst = glob["burst_gain_mean"] + DAMPING * np.log((target["burst_frac_median"] + 1e-3)
                                                      / (got["burst_frac_median"] + 1e-3))
    glob["burst_gain_mean"] = float(np.clip(burst, *BOUNDS["burst_gain_mean"]))
    session["refractory_ms"] = float(np.clip(session["refractory_ms"] + DAMPING * (
        target["refr_ms_median"] - got["refr_ms_median"]), *BOUNDS["refractory_ms"]))

    def scale(key: str, statistic: str, power: float) -> None:
        new = _update_ratio(glob[key], target[statistic], got[statistic],
                            BOUNDS["loading"] if "loading" in key else BOUNDS["gain_sd"], power)
        _scale_everywhere(payload, key, new / glob[key])

    scale("global_loading_sd", "pc1_var_fraction_median", 0.5)
    scale("region_loading_sd", "pair_corr_mean", 0.5)
    scale("movement_gain_sd", "glm_move_spread", 1.0)
    scale("stim_gain_sd", "glm_stim_spread", 1.0)
    scale("choice_gain_sd", "glm_choice_spread", 1.0)
    dynamics["private_loading_sd"] = _update_ratio(dynamics["private_loading_sd"], target["fano1s_median"] - 0.9,
                                                   got["fano1s_median"] - 0.9, BOUNDS["loading"], 0.5)
    dynamics["region_loading_mean_ratio"] = _update_ratio(
        dynamics["region_loading_mean_ratio"], target["loading_region_median"], got["loading_region_median"],
        BOUNDS["region_loading_mean_ratio"], 0.5)
    for key, statistic in (("global_tau_s", "tau_global_s_median"), ("region_tau_s", "tau_region_s_median")):
        dynamics[key] = _update_ratio(dynamics[key], target[statistic], got[statistic], BOUNDS["tau_s"])
    session["ln_drift_um_mean"] += DAMPING * (target["ln_drift_um_mean"] - got["ln_drift_um_mean"])


def _noise_one(args: tuple[str, int]) -> dict[str, Any]:
    path, seed = args
    session = generate_session(FactoryConfig(duration_s=1.0, priors=path), seed, priors=load_priors(path))
    trace = Recorder(session).render(0, session.n_samples).astype(np.float64)
    return measure(trace, session.sample_rate_hz, session.placement.array.xyz_um())


def simulated_noise(path: str, seeds: list[int], workers: int = 4) -> list[dict[str, Any]]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_noise_one, [(path, s) for s in seeds]))


def noise_shape(stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over recordings: noise level, spectrum relative to its mean (dB) and correlation at two distances."""
    def corr(lo: float) -> float:
        return float(np.nanmedian([next(c["median_corr"] for c in s["car"]["channel_correlation_by_distance"]
                                        if c["lo_um"] <= lo < c["hi_um"]) for s in stats]))
    db = np.array([10.0 * np.log10(s["car"]["psd_band_uv2_per_hz"]) for s in stats])
    return {"car_ln": float(np.mean(np.log([s["car"]["noise_median_uv"] for s in stats]))),
            "raw_median": float(np.median([s["raw"]["noise_median_uv"] for s in stats])),
            "band_db": np.median(db - db.mean(axis=1, keepdims=True), axis=0).tolist(),
            "corr_near": corr(NEAR_UM), "corr_far": corr(FAR_UM)}


def match_noise(payload: dict[str, Any], iterations: int = 6,
                stats: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Level, spectrum and spatial spread of the generator noise, given that hash and spikes add their own share.

    CAR noise is matched. The correlated part has covariance f exp(-d / L): the level at two distances fixes f and L.
    """
    target = noise_shape(stats or [r["stats"] for r in _insertions("calibration")])
    session = payload["session"]
    session.update({"noise_shared_fraction": 0.4, "noise_spatial_um": 60.0, "noise_band_db": target["band_db"]})
    history = []
    for step in range(iterations + 1):
        WORK_PATH.write_text(json.dumps(payload))
        got = noise_shape(simulated_noise(str(WORK_PATH), NOISE_SEEDS))
        history.append({**got, **{k: session[k] for k in ("ln_noise_uv_mean", "noise_shared_fraction",
                                                          "noise_spatial_um")}})
        if step == iterations:
            break
        own, want, have = (np.exp(2 * v) for v in (session["ln_noise_uv_mean"], target["car_ln"], got["car_ln"]))
        session["ln_noise_uv_mean"] = float(0.5 * np.log(max(own + want - have, 9.0)))
        db = np.asarray(session["noise_band_db"]) + DAMPING * (np.subtract(target["band_db"], got["band_db"]))
        session["noise_band_db"] = np.round(np.clip(db - db.max(), -40.0, 0.0), 3).tolist()
        fraction, length = session["noise_shared_fraction"], session["noise_spatial_um"]
        near = fraction * np.exp(-NEAR_UM / length) + DAMPING * (target["corr_near"] - got["corr_near"])
        far = fraction * np.exp(-FAR_UM / length) + DAMPING * (target["corr_far"] - got["corr_far"])
        near, far = float(np.clip(near, 0.05, 0.9)), float(np.clip(far, 0.01, 0.85))
        length = float(np.clip((FAR_UM - NEAR_UM) / np.log(max(near / far, 1.05)), 15.0, 400.0))
        session["noise_spatial_um"] = round(length, 3)
        session["noise_shared_fraction"] = round(float(np.clip(near * np.exp(NEAR_UM / length), 0.0, 0.95)), 4)
    return {"target": target, "history": history}


def match_wheel(payload: dict[str, Any], session: dict[str, np.ndarray], iterations: int = 5) -> list[dict[str, float]]:
    """A bout measured above a speed threshold is shorter than the movement that made it, so match the measurement."""
    target = {k: float(np.nanmedian(session[k])) for k in ("wheel_peak_speed_rad_s_median",
                                                           "wheel_movement_duration_s_median")}
    behavior, history = payload["behavior"], []
    for _ in range(iterations):
        WORK_PATH.write_text(json.dumps(payload))
        priors, config, bouts = load_priors(str(WORK_PATH)), FactoryConfig(duration_s=300.0), []
        for seed in SEEDS:
            series = sample_behavior(config, priors, SeedTree(seed, {})).series
            bouts.append(wheel_bouts(series.values["wheel_velocity_rad_s"], series.t_s))
        got = {"wheel_peak_speed_rad_s_median": float(np.median([np.median([b[2] for b in s]) for s in bouts])),
               "wheel_movement_duration_s_median": float(np.median([np.median([b[1] - b[0] for b in s]) for s in bouts]))}
        history.append({**got, "wheel_speed_peak_rad_s": behavior["wheel_speed_peak_rad_s"],
                        "movement_duration_s": behavior["movement_duration_s"]})
        for key, name in (("wheel_speed_peak_rad_s", "wheel_peak_speed_rad_s_median"),
                          ("movement_duration_s", "wheel_movement_duration_s_median")):
            behavior[key] = round(float(behavior[key] * target[name] / got[name]), 5)
    return [{"target": target}, *history]


def match_shapes(payload: dict[str, Any], window: dict[str, np.ndarray], iterations: int = 6) -> dict[str, Any]:
    """Shape priors such that waveform_features on generated templates returns the medians measured on real units."""
    out: dict[str, Any] = {}
    for narrow, cls in ((False, "broad"), (True, "narrow")):
        block = payload["cell_classes"][cls]
        target = {k: float(np.nanmedian(window[k][window["cls"] == cls])) for k in SHAPE_MATCHED}
        history = []
        for _ in range(iterations):
            WORK_PATH.write_text(json.dumps(payload))
            draws = _shape_columns(load_priors(str(WORK_PATH)), lambda key: np.random.default_rng([301, *key.encode()]),
                                   np.full(SHAPE_DRAWS, narrow))
            features = [waveform_features(template_kernel(neuron_shape(draws, i), np.zeros(1), 30_000.0)[:, 0], 30_000.0)
                        for i in range(SHAPE_DRAWS)]
            got = {k: float(np.nanmedian([f[k] for f in features])) for k in SHAPE_MATCHED}
            history.append(got)
            for key in SHAPE_MATCHED:
                block[key][0] = round(block[key][0] * (target[key] / got[key]) ** DAMPING, 6)
        out[cls] = {"target": target, "history": history}
        for key in SHAPE_MATCHED:
            _note(payload, f"{cls}.{key}", "inferred", "matched so that the feature estimator returns the calibration "
                  "median on generated templates; spread is the measured one")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args()
    payload = json.loads(DIRECT_PATH.read_text())
    window, session, tau, n_units = real_arrays("calibration")
    table_file = np.load(EXTRACT_DIR / "table_units_calibration.npz", allow_pickle=True)
    fixes = apply_unit_fixes(payload, window, {k: table_file[k] for k in table_file.files})
    fixes["shapes"] = match_shapes(payload, window)
    wheel_history = match_wheel(payload, session)
    print("wheel", wheel_history[0], wheel_history[-1], flush=True)
    noise_history = match_noise(payload)
    print("noise", noise_history["target"], noise_history["history"][-1], flush=True)
    payload["dynamics"].update({"private_loading_sd": 0.3, "region_loading_mean_ratio": 0.5})
    target = summary(window, session, tau)
    history: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any]] | None = None
    for step in range(args.iterations + 1):
        WORK_PATH.write_text(json.dumps(payload))
        sim = simulate_statistics(str(WORK_PATH), SEEDS, n_units)
        got = summary(sim["units"], sim["session"], sim["tau_region_s"])
        loss = float(np.mean([abs(np.log(max(got[k], 1e-3) / max(target[k], 1e-3))) for k in target
                              if k not in ("glm_move_mean", "ln_drift_um_mean", "log10_rate_median")]))
        history.append({"step": step, "loss": loss, "achieved": got})
        print(step, round(loss, 4), {k: (round(got[k], 3), round(target[k], 3)) for k in target}, flush=True)
        if best is None or loss < best[0]:
            best = (loss, copy.deepcopy(payload))
        adjust(payload, target, got)
    payload = best[1]

    matched = "matched by simulation to the calibration windows (refine.py), using the same estimator on both sides"
    for key in ("burst_gain_mean", "refractory_ms", "global_loading_sd", "region_loading_sd", "movement_gain_sd",
                "stim_gain_sd", "choice_gain_sd", "private_loading_sd", "region_loading_mean_ratio", "global_tau_s",
                "region_tau_s", "ln_drift_um_mean"):
        _note(payload, key, "inferred", matched)
    for key in ("ln_noise_uv_mean", "ln_noise_uv_sd"):
        _note(payload, key, "inferred", "raw AP chunks: generator noise such that total CAR noise (noise, hash and "
              "spikes) matches; the hash share itself is a placeholder")
    for key in ("noise_band_db", "noise_shared_fraction", "noise_spatial_um"):
        _note(payload, key, "inferred", "raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match")
    for key in ("wheel_speed_peak_rad_s", "movement_duration_s"):
        _note(payload, key, "inferred", "matched so that wheel_bouts returns the calibration medians")
    payload["evidence"].update({"noise": "inferred", "history": "placeholder", "loadings": "inferred"})
    payload["version"] = "ibl-v1.2"
    payload["provenance"]["refine"] = {
        "script": "simfactory/calibrate/refine.py", "direct_sha256": hashlib.sha256(DIRECT_PATH.read_bytes()).hexdigest(),
        "raw_noise_sha256": hashlib.sha256(RAW_NOISE_PATH.read_bytes()).hexdigest(), "seeds": SEEDS,
        "report": "reports/simfactory/refine.json"}
    payload["provenance"]["not_calibrated"] = [
        "hash background", "burst and adaptation time constants", "adapt_gain_mean", "osc and arousal",
        "lick/reward/arousal gains", "movement lag and direction gains"]
    validate_priors(payload)
    PRIORS_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    Path(REPORT_PATH).write_text(json.dumps(
        {"version": "refine-1", "command": "python -m simfactory.calibrate.refine", "split": "calibration",
         "target": target, "unit_fixes": fixes, "history": history, "chosen_loss": best[0],
         "noise_history": noise_history, "wheel_history": wheel_history}, indent=1) + "\n")
    print("wrote", PRIORS_PATH, "loss", best[0], "digest", load_priors("ibl_v1").digest)


if __name__ == "__main__":
    main()
