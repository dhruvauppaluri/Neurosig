"""Synthetic sessions against validation mice that no calibration step has seen.

Each statistic is the output of one estimator applied to both sides. The distance of every prior set to the held-out
mice is reported next to the distance of the calibration mice to them. The last one is the floor: real recordings from
other mice differ by that much.

    .venv/bin/python -m simfactory.calibrate.realism
writes reports/simfactory/realism.{json,md}. The locked split is not read.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from simfactory.calibrate import extract
from simfactory.calibrate.match_footprint import neuron_template
from simfactory.calibrate.refine import (REPORT_DIR, _insertions, lick_rate_hz, RAW_IBL, real_arrays, simulated_noise)
from simfactory.calibrate.simstats import simulate_statistics
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors
from simfactory.stats import compare_samples

SEEDS = list(range(1001, 1013))
SHAPE_SEEDS = list(range(1101, 1125))
NOISE_SEEDS = list(range(1201, 1213))
FOOTPRINT_UNITS_PER_SESSION = 25
PRIOR_SETS = ("placeholder", "ibl_v1", "ibl_v2")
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
    out: dict[str, list[float]] = {k: [] for k in SHAPE_STATS}
    picks = np.random.default_rng(seed).permutation(len(session.neurons))
    footprints = 0
    for i in picks:
        unit = neuron_template(session, i)
        if unit is None:
            continue
        trough = -unit["wave"].min(axis=0)                 # the same steps as extract.window_insertion on real templates
        features = extract.waveform_features(unit["wave"][:, int(np.argmax(trough))], session.sample_rate_hz)
        for key in ("amp_uv", "trough_ms", "peak_to_trough_ms", "repol_ratio"):
            out[key].append(features[key])
        if footprints < FOOTPRINT_UNITS_PER_SESSION:
            footprints += 1
            fit = extract.fit_footprint(trough, unit["xy"], "exponential")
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
    return {**{k: describe(v) for k, v in sims.items()}, "calibration_mice": describe(cal), "held_out_mice": describe(val)}


def held_out(split: str) -> dict[str, Any]:
    """Everything the comparison needs from one real split. final_check.py builds the same dictionary for locked mice."""
    units, session, _, n_units = real_arrays(split)
    selection = json.loads((REPORT_DIR / "split_manifest.json").read_text())["fetch_selection"][split]
    return {"units": units, "session": session, "n_units": n_units, "noise": [r["stats"] for r in _insertions(split)],
            "licks": [lick_rate_hz(np.load(RAW_IBL / pid / "alf__licks.times.npy")) for pid in selection
                      if (RAW_IBL / pid / "alf__licks.times.npy").exists()]}


def build(real: dict[str, Any] | None = None, label: str = "validation", calibration: dict[str, Any] | None = None,
          prior_sets: tuple[str, ...] = PRIOR_SETS, seeds: list[int] = SEEDS) -> dict[str, Any]:
    """``calibration`` is the other-mice side (default: the 12 calibration mice of ibl_v1 and ibl_v2)."""
    cal, val = calibration or held_out("calibration"), real or held_out("validation")
    n_units = val["n_units"]
    spikes = {p: simulate_statistics(p, seeds, n_units) for p in prior_sets}
    shapes = {p: simulated_shapes(p) for p in prior_sets}
    noise_real = {name: _noise_arrays(side["noise"]) for name, side in (("cal", cal), ("val", val))}
    noise_sim = {p: _noise_arrays(simulated_noise(p, NOISE_SEEDS)) for p in prior_sets}
    unit_rows = {}
    for key, (title, log) in {**SPIKE_STATS, **SHAPE_STATS}.items():
        sims = {p: (spikes[p]["units"][key] if key in SPIKE_STATS else shapes[p][key]) for p in prior_sets}
        unit_rows[key] = {"label": title, "log10": log, **_triple(sims, cal["units"][key], val["units"][key], log),
                          "percentiles_10_50_90": {name: np.nanpercentile(v, (10, 50, 90)).tolist() for name, v in
                                                   {**sims, "calibration_mice": cal["units"][key],
                                                    "held_out_mice": val["units"][key]}.items()}}
    session_rows = {key: {"label": title, **_medians({p: spikes[p]["session"][key] for p in prior_sets},
                                                     cal["session"][key], val["session"][key])}
                    for key, title in SESSION_STATS.items()}
    noise_rows = {key: {"label": key, **_medians({p: noise_sim[p][key] for p in prior_sets},
                                                 noise_real["cal"][key], noise_real["val"][key])}
                  for key in noise_real["val"]}
    return {"version": "realism-2", "command": "python -m simfactory.calibrate.realism", "split": label,
            "seeds": {"spikes": list(seeds), "shapes": SHAPE_SEEDS, "noise": NOISE_SEEDS},
            "priors": {p: {"digest": load_priors(p).digest, "status": load_priors(p).status} for p in prior_sets},
            "n_held_out_insertions": len(n_units), "n_held_out_units": int(len(val["units"]["rate_hz"])),
            "unit_statistics": unit_rows, "session_statistics": session_rows,
            "noise_statistics": noise_rows, "lick_rate_hz": {"calibration": cal["licks"], label: val["licks"]}}


def _num(value: float) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.3g}"


VALIDATION_NOTE = (
    "This table has been looked at before each new prior set: v1.2 followed a look at v1.1, and v2.0 a look at v1.2. All",
    "fitted values come from calibration mice, but which gaps to work on was chosen with this table in view, so it is no",
    "longer an unseen test. The locked mice are; see final_check.md once it exists.")


def markdown(report: dict[str, Any], title: str = "Synthetic sessions against validation mice",
             note: tuple[str, ...] = VALIDATION_NOTE) -> str:
    prior_sets = tuple(report["priors"])
    latest = prior_sets[-1]
    lines = [
        f"# {title}", "",
        f"Command: `{report['command']}`. {report['n_held_out_units']} good units from "
        f"{report['n_held_out_insertions']} {report['split']} insertions, one per mouse.", "", *note, "",
        "Distance is the Wasserstein distance divided by the interquartile range of the held-out units, so 0 is identical",
        "and 1 is a shift of one interquartile range. The floor column compares calibration mice with the held-out mice",
        "and is what a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,",
        f"and their medians are shown back-transformed. The verdict is for `{latest}`.", "",
        "## Per-unit statistics", "",
        "| statistic | held-out median | " + " | ".join(f"{p} median" for p in prior_sets) + " | "
        + " | ".join(f"{p} distance" for p in prior_sets) + " | other-mice floor | verdict |",
        "|---" * (4 + 2 * len(prior_sets)) + "|"]
    for row in report["unit_statistics"].values():
        back = (lambda v: 10 ** v) if row["log10"] else (lambda v: v)
        d = {k: row[k].get("wasserstein_over_real_iqr", float("nan")) for k in (*prior_sets, "calibration_mice")}
        cells = [row["label"], _num(back(row[latest].get("median_real", np.nan))),
                 *(_num(back(row[p].get("median_synth", np.nan))) for p in prior_sets),
                 *(_num(d[p]) for p in prior_sets), _num(d["calibration_mice"]),
                 verdict(d[latest], d["calibration_mice"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Spread over units", "", "10th / 50th / 90th percentile.", "",
              "| statistic | held-out mice | calibration mice | " + " | ".join(prior_sets) + " |",
              "|---" * (3 + len(prior_sets)) + "|"]
    for row in report["unit_statistics"].values():
        spread = row["percentiles_10_50_90"]
        lines.append(f"| {row['label']} | " + " | ".join(" / ".join(_num(v) for v in spread[k]) for k in (
            "held_out_mice", "calibration_mice", *prior_sets)) + " |")
    for heading, section in (("Per-session statistics", "session_statistics"), ("Raw AP noise", "noise_statistics")):
        lines += ["", f"## {heading}", "", "Median [min, max] over sessions.", "",
                  "| statistic | held-out mice | calibration mice | " + " | ".join(prior_sets) + " |",
                  "|---" * (3 + len(prior_sets)) + "|"]
        for row in report[section].values():
            cell = lambda r: f"{_num(r['median'])} [{_num(r['min'])}, {_num(r['max'])}]"  # noqa: E731
            lines.append(f"| {row['label']} | " + " | ".join(cell(row[k]) for k in (
                "held_out_mice", "calibration_mice", *prior_sets)) + " |")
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
