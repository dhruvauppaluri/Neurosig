"""Synthetic sessions against validation mice that no calibration step has seen.

Each statistic is the output of one estimator applied to both sides. Three distances are reported per statistic:
simulator with placeholder priors to validation, simulator with ibl_v1 to validation, and calibration mice to
validation mice. The last one is the floor: real recordings from other mice differ by that much.

    .venv/bin/python -m simfactory.calibrate.realism
writes reports/simfactory/realism.{json,md}. The locked split is not read.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from simfactory.calibrate import extract
from simfactory.calibrate.refine import (REPORT_DIR, _insertions, lick_rate_hz, RAW_IBL, real_arrays, simulated_noise)
from simfactory.calibrate.simstats import simulate_statistics
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors
from simfactory.stats import compare_samples
from simfactory.waveforms import decay_gain, neuron_shape, reference_gain, template_kernel

SEEDS = list(range(1001, 1013))
SHAPE_SEEDS = list(range(1101, 1113))
NOISE_SEEDS = list(range(1201, 1213))
FOOTPRINT_UNITS_PER_SESSION = 25
FOOTPRINT_RADIUS_UM = 120.0
PRIOR_SETS = ("placeholder", "ibl_v1")
# statistic -> (label, compare on log10 scale)
SPIKE_STATS = {
    "rate_hz": ("firing rate (Hz)", True), "isi_cv": ("ISI CV", True), "lv": ("local variation", False),
    "burst_frac": ("ISIs below 10 ms (fraction)", False), "refr_ms": ("0.1th percentile ISI (ms)", True),
    "fano100": ("Fano factor, 100 ms", True), "fano1s": ("Fano factor, 1 s", True),
    "loading_global": ("correlation with PC1", False), "loading_region": ("correlation with own region", False),
    "glm_move": ("wheel-speed coefficient", False), "glm_stim": ("contralateral-stimulus coefficient", False),
    "glm_choice": ("choice coefficient", False),
}
SHAPE_STATS = {
    "amp_uv": ("trough amplitude (uV)", True), "trough_ms": ("trough sigma (ms)", False),
    "peak_to_trough_ms": ("trough-to-peak (ms)", False), "repol_ratio": ("repolarisation ratio", False),
    "L_exp_um": ("footprint length, exponential fit (um)", True), "res_exp": ("exponential footprint residual", False),
}
SESSION_STATS = {
    "pc1_var_fraction": "PC1 variance fraction", "pair_corr_mean": "mean pairwise correlation, 100 ms",
    "tau_global_s": "PC1 autocorrelation time (s)", "drift_rms_um": "drift RMS (um)",
    "wheel_peak_speed_rad_s_median": "wheel peak speed (rad/s)",
    "wheel_movement_duration_s_median": "wheel movement duration (s)",
}


def _shapes_one(args: tuple[str, int]) -> dict[str, np.ndarray]:
    priors, seed = args
    session = generate_session(FactoryConfig(duration_s=0.5, priors=priors).with_updates(
        {"population.rate_scale": 0.05, "recording.hash_scale": 0.0}), seed, priors=load_priors(priors))
    neurons, sites = session.neurons, session.placement.array.xyz_um()
    fs = session.sample_rate_hz
    out: dict[str, list[float]] = {k: [] for k in SHAPE_STATS}
    picks = np.random.default_rng(seed).permutation(len(neurons))
    for rank, i in enumerate(picks):
        wave = template_kernel(neuron_shape(neurons, i), np.zeros(1), fs)[:, 0] * neurons["amplitude_uv"][i]
        features = extract.waveform_features(wave, fs)
        for key in ("amp_uv", "trough_ms", "peak_to_trough_ms", "repol_ratio"):
            out[key].append(features[key])
        if rank < FOOTPRINT_UNITS_PER_SESSION:
            xyz, decay = neurons.xyz_um[i][None], neurons["decay_um"][i][None]
            model = session.config.recording.decay_model
            amp = neurons["amplitude_uv"][i] * decay_gain(xyz, sites, decay, model)[0]
            amp = amp / reference_gain(xyz, sites, decay, model)[0]
            near = np.abs(sites[:, 1] - xyz[0, 1]) <= FOOTPRINT_RADIUS_UM
            fit = extract.fit_footprint(amp[near], sites[near, :2], "exponential")
            out["L_exp_um"].append(fit["length_um"])
            out["res_exp"].append(fit["residual"])
    return {k: np.asarray(v) for k, v in out.items()}


def simulated_shapes(priors: str) -> dict[str, np.ndarray]:
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(_shapes_one, [(priors, s) for s in SHAPE_SEEDS]))
    return {k: np.concatenate([p[k] for p in parts]) for k in SHAPE_STATS}


def _noise_arrays(stats: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    def corr(kind: str, lo: float) -> np.ndarray:
        return np.array([next(c["median_corr"] for c in s[kind]["channel_correlation_by_distance"]
                              if c["lo_um"] <= lo < c["hi_um"]) for s in stats])
    return {"MAD noise after CAR (uV)": np.array([s["car"]["noise_median_uv"] for s in stats]),
            "MAD noise, no CAR (uV)": np.array([s["raw"]["noise_median_uv"] for s in stats]),
            "channel correlation near 30 um, CAR": corr("car", 30.0),
            "channel correlation near 100 um, CAR": corr("car", 100.0),
            "channel correlation near 300 um, no CAR": corr("raw", 300.0),
            "noise PSD ratio, lowest to highest band": np.array(
                [s["car"]["psd_band_uv2_per_hz"][0] / s["car"]["psd_band_uv2_per_hz"][-1] for s in stats])}


def _triple(sims: dict[str, np.ndarray], cal: np.ndarray, val: np.ndarray, log: bool) -> dict[str, Any]:
    out = {name: compare_samples(values, val, log) for name, values in sims.items()}
    out["calibration_mice"] = compare_samples(cal, val, log)
    return out


def _medians(sims: dict[str, np.ndarray], cal: np.ndarray, val: np.ndarray) -> dict[str, Any]:
    describe = lambda x: {"median": float(np.nanmedian(x)), "min": float(np.nanmin(x)),  # noqa: E731
                          "max": float(np.nanmax(x)), "n": int(np.isfinite(x).sum())}
    return {**{k: describe(v) for k, v in sims.items()}, "calibration_mice": describe(cal), "validation_mice": describe(val)}


def build() -> dict[str, Any]:
    cal_units, cal_session, _, _ = real_arrays("calibration")
    val_units, val_session, _, n_units = real_arrays("validation")
    spikes = {p: simulate_statistics(p, SEEDS, n_units) for p in PRIOR_SETS}
    shapes = {p: simulated_shapes(p) for p in PRIOR_SETS}
    noise_real = {s: _noise_arrays([r["stats"] for r in _insertions(s)]) for s in ("calibration", "validation")}
    noise_sim = {p: _noise_arrays(simulated_noise(p, NOISE_SEEDS)) for p in PRIOR_SETS}
    unit_rows = {}
    for key, (label, log) in {**SPIKE_STATS, **SHAPE_STATS}.items():
        source = spikes if key in SPIKE_STATS else shapes
        sims = {p: (source[p]["units"][key] if key in SPIKE_STATS else source[p][key]) for p in PRIOR_SETS}
        unit_rows[key] = {"label": label, "log10": log, **_triple(sims, cal_units[key], val_units[key], log)}
    session_rows = {key: {"label": label, **_medians({p: spikes[p]["session"][key] for p in PRIOR_SETS},
                                                     cal_session[key], val_session[key])}
                    for key, label in SESSION_STATS.items()}
    noise_rows = {key: {"label": key, **_medians({p: noise_sim[p][key] for p in PRIOR_SETS},
                                                 noise_real["calibration"][key], noise_real["validation"][key])}
                  for key in noise_real["validation"]}
    selection = json.loads((REPORT_DIR / "split_manifest.json").read_text())["fetch_selection"]
    licks = {s: [lick_rate_hz(np.load(RAW_IBL / pid / "alf__licks.times.npy")) for pid in selection[s]
                 if (RAW_IBL / pid / "alf__licks.times.npy").exists()] for s in ("calibration", "validation")}
    return {"version": "realism-1", "command": "python -m simfactory.calibrate.realism",
            "seeds": {"spikes": SEEDS, "shapes": SHAPE_SEEDS, "noise": NOISE_SEEDS},
            "priors": {p: {"digest": load_priors(p).digest, "status": load_priors(p).status} for p in PRIOR_SETS},
            "n_validation_insertions": len(n_units), "n_validation_units": int(len(val_units["rate_hz"])),
            "locked_split_read": False, "unit_statistics": unit_rows, "session_statistics": session_rows,
            "noise_statistics": noise_rows, "lick_rate_hz": licks}


def _num(value: float) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.3g}"


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Synthetic sessions against validation mice", "",
        f"Command: `{report['command']}`. {report['n_validation_units']} good units from "
        f"{report['n_validation_insertions']} validation insertions, one per mouse. The locked split was not read.", "",
        "Priors v1.2 followed a first look at this table with v1.1. The changes (noise colour and spread, wheel movement,",
        "spike shape) were fitted to calibration mice, where the same gaps were visible; no target came from this table.",
        "The locked mice remain the only fully unseen check.", "",
        "Distance is the Wasserstein distance divided by the validation interquartile range, so 0 is identical and 1 is",
        "a shift of one interquartile range. The last distance column compares calibration mice with validation mice and",
        "is the floor a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,",
        "and their medians are shown back-transformed.", "",
        "## Per-unit statistics", "",
        "| statistic | validation median | placeholder median | ibl_v1 median | placeholder distance | ibl_v1 distance "
        "| other-mice floor | verdict |", "|---|---|---|---|---|---|---|---|"]
    for row in report["unit_statistics"].values():
        ph, ibl, floor = row["placeholder"], row["ibl_v1"], row["calibration_mice"]
        back = (lambda v: 10 ** v) if row["log10"] else (lambda v: v)
        d = [r.get("wasserstein_over_real_iqr", float("nan")) for r in (ph, ibl, floor)]
        lines.append(f"| {row['label']} | {_num(back(ibl.get('median_real', np.nan)))} | "
                     f"{_num(back(ph.get('median_synth', np.nan)))} | {_num(back(ibl.get('median_synth', np.nan)))} | "
                     f"{_num(d[0])} | {_num(d[1])} | {_num(d[2])} | {verdict(d[1], d[2])} |")
    for title, section in (("Per-session statistics", "session_statistics"), ("Raw AP noise", "noise_statistics")):
        lines += ["", f"## {title}", "", "Median [min, max] over sessions.", "",
                  "| statistic | validation mice | calibration mice | placeholder | ibl_v1 |", "|---|---|---|---|---|"]
        for row in report[section].values():
            cell = lambda r: f"{_num(r['median'])} [{_num(r['min'])}, {_num(r['max'])}]"  # noqa: E731
            lines.append(f"| {row['label']} | " + " | ".join(cell(row[k]) for k in (
                "validation_mice", "calibration_mice", "placeholder", "ibl_v1")) + " |")
    return "\n".join(lines) + "\n"


def verdict(distance: float, floor: float) -> str:
    """Fixed reading rule, set before looking at results."""
    if not np.isfinite(distance):
        return "not comparable"
    if distance <= max(1.5 * floor, 0.1):
        return "within mouse-to-mouse range"
    return "close" if distance <= 0.3 else "mismatch"


def main() -> None:
    report = build()
    (REPORT_DIR / "realism.json").write_text(json.dumps(report, indent=1) + "\n")
    text = markdown(report)
    (REPORT_DIR / "realism.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
