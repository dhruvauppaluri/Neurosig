"""Fit the optional footprint block and the trough-amplitude and class-mix priors to calibration mice.

Every simulated statistic is computed by the same code that the real one came from: ``footprint_study.unit_metrics`` on
a 32-channel template per neuron (the channels nearest the peak site, as pykilosort stores them), the trough amplitude
and the trough-to-peak threshold of ``extract.py``. Only calibration data is read; the validation and locked splits
are not touched.

    footprint_priors(units) -> block            initial values from the real templates
    match_footprints(payload, window) -> report  log-gain SD, length and width widening
    match_class_mix(payload, window) -> report   narrow fraction, so the threshold share matches the real share
    match_templates(payload, window) -> report   amplitude and length (median, spread), irregularity, widening, jointly
    main()                                       payload in, new payload out (never writes priors/)

Each function mutates ``payload`` in place and returns the report. Order used by main: class mix,
footprint field, then templates. Each step reads the simulated sessions again, so every number is measured on the payload it returns.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from simfactory.calibrate import extract, footprint_study as fs
from simfactory.config import FactoryConfig, ProbeConfig
from simfactory.footprint import site_amplitudes, width_scale
from simfactory.generate import generate_session
from simfactory.prior_set import PriorSet, validate_priors
from simfactory.waveforms import neuron_shape, site_delays_ms, template_kernel

SEEDS = list(range(401, 413))            # development seeds: simulations only, not used by realism or refine
SESSION_S = 0.5
N_CHANNELS = 32                          # channels per template, as stored by pykilosort
DAMPING = 0.7
LENGTH_GRID_UM = (10.0, 15.0, 20.0, 30.0, 45.0)
SD_ITERATIONS = 6
WIDTH_ITERATIONS = 5
MAX_SIM_UNITS = 1500
CLASS_ITERATIONS = 6
FS_HZ = extract.FS_HZ
NARROW_PTT_MS = extract.NARROW_PTT_MS


# ---------------------------------------------------------------- real side

def _real_metrics(units: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    units = fs.load_units() if units is None else units
    metrics = [m for m in (fs.unit_metrics(u) for u in units) if m is not None]
    return metrics, fs.summarise(metrics)


def footprint_priors(units: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Initial optional footprint block from the calibration templates.

    The log-gain SD and length are starting points that ``match_footprints`` tunes on simulations. The width is taken
    from the data directly: the median and robust SD of each unit's relative trough-sigma slope.
    """
    metrics, real = _real_metrics(units)
    rel = np.array([m["sigma_slope_ms_per_100um"] / m["sigma_median_ms"] for m in metrics
                    if "sigma_slope_ms_per_100um" in m and m.get("sigma_median_ms")])
    p16, p50, p84 = np.percentile(rel, [15.87, 50.0, 84.13])
    return {
        "log_gain_sd": 0.1,
        "length_um": 20.0,
        "width_per_100um_mean": float(p50),
        "width_per_100um_sd": float(0.5 * (p84 - p16)),
        "evidence": {"log_gain_sd": "inferred", "length_um": "inferred", "width_per_100um_mean": "measured",
                     "width_per_100um_sd": "measured"},
        "detail": {"source": "calibration templates, simfactory/calibrate/footprint_study.py",
                   "real_residual_median": real["residual_exponential"]["median"],
                   "n_units": real["n_units"]},
    }


# ---------------------------------------------------------------- simulated side

def sim_sessions(payload: dict[str, Any], seeds: list[int] = SEEDS) -> list[Any]:
    validate_priors(payload)
    priors = PriorSet(copy.deepcopy(payload), source="match")
    config = FactoryConfig(duration_s=SESSION_S, priors=priors.name, probe=ProbeConfig(kind="np1_384"))
    return [generate_session(config, seed, priors=priors) for seed in seeds]


def neuron_template(session: Any, i: int) -> dict[str, Any] | None:
    """Template of neuron i at rest on the 32 sites around its largest one, as in the data. Not rendered."""
    neurons, sites, fs_hz = session.neurons, session.placement.array.xyz_um(), session.sample_rate_hz
    rest = neurons.xyz_um[i]
    amplitude = site_amplitudes(neurons, session.seeds, sites, session.config.recording.decay_model, i)
    amplitude = amplitude * session.channels.gain
    peak = int(np.argmax(amplitude))
    d_plane = np.linalg.norm(sites[:, :2] - sites[peak, :2], axis=1)
    chans = np.argsort(d_plane, kind="stable")[:N_CHANNELS]
    if amplitude[chans].max() < extract.MIN_UNITS_FOOTPRINT_UV:
        return None
    width_k = float(neurons["footprint_width_per_100um"][i])
    delays = site_delays_ms(sites[chans, 1], float(rest[1]), float(neurons["propagation_ms_per_mm"][i]))
    ws = width_scale(np.linalg.norm(sites[chans, :2] - rest[:2], axis=1), width_k) if width_k != 0.0 else None
    kernel = template_kernel(neuron_shape(neurons, i), delays, fs_hz, width_scale=ws)
    return {"wave": kernel * amplitude[chans][None, :], "xy": sites[chans, :2]}


def sim_footprint_units(sessions: list[Any], max_units: int = MAX_SIM_UNITS) -> list[dict[str, Any]]:
    """Templates of the simulated neurons, every k-th one so that at most ``max_units`` are measured."""
    total = sum(len(s.neurons) for s in sessions)
    stride = max(1, int(np.ceil(total / max_units)))
    waves, k = [], 0
    for session in sessions:
        for i in range(len(session.neurons)):
            k += 1
            if k % stride:
                continue
            wave = neuron_template(session, i)
            if wave is not None:
                waves.append(wave)
    return waves


def sim_footprint_summary(sessions: list[Any]) -> dict[str, Any]:
    metrics = [m for m in (fs.unit_metrics(u, anisotropy=False) for u in sim_footprint_units(sessions))
               if m is not None]
    return fs.summarise(metrics)


def _footprint_error(sim: dict[str, Any], real: dict[str, Any]) -> float:
    """Distance between smoothness profiles (pair correlation by bin), the length criterion."""
    err = 0.0
    for key, value in real["smoothness"].items():
        a, b = value["pair_corr"]["median"], sim["smoothness"][key]["pair_corr"]["median"]
        if a is not None and b is not None:
            err += (a - b) ** 2
    return float(err)


# ---------------------------------------------------------------- footprint

def match_footprints(payload: dict[str, Any], window: dict[str, np.ndarray] | None = None,
                     units: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Tune log-gain SD, field length and width widening so that footprint_study gives the calibration values.

    ``window`` is accepted for the common signature; the footprint statistics need the templates, which are read from
    the calibration insertions (``units``, loaded when not given).
    """
    _, real = _real_metrics(units)
    if "footprint_field" not in payload:
        payload["footprint_field"] = footprint_priors(units)
    block = payload["footprint_field"]
    target_res = real["residual_exponential"]["median"]
    target_slope = real["sigma_relative_slope_per_100um"]["median"]
    history: list[dict[str, Any]] = []

    def evaluate() -> dict[str, Any]:
        summary = sim_footprint_summary(sim_sessions(payload))
        history.append({"log_gain_sd": block["log_gain_sd"], "length_um": block["length_um"],
                        "width_per_100um_mean": block["width_per_100um_mean"],
                        "residual_median": summary["residual_exponential"]["median"],
                        "sigma_relative_slope_median": summary["sigma_relative_slope_per_100um"]["median"],
                        "smoothness_error": _footprint_error(summary, real)})
        return summary

    # 1. field length: the grid point whose residual correlation best matches the real semivariogram.
    best_length, best_err = block["length_um"], np.inf
    for length in LENGTH_GRID_UM:
        block["length_um"] = float(length)
        err = _footprint_error(evaluate(), real)
        if err < best_err:
            best_length, best_err = float(length), err
    block["length_um"] = best_length

    # 2. log-gain SD: the residual is close to proportional to the SD for small fields, so use a damped ratio.
    summary = evaluate()
    for _ in range(SD_ITERATIONS):
        got = summary["residual_exponential"]["median"]
        if not (np.isfinite(got) and got > 0 and target_res > 0):
            break
        if abs(got / target_res - 1.0) < 0.02:
            break
        block["log_gain_sd"] = float(np.clip(block["log_gain_sd"] * (target_res / got) ** DAMPING, 1e-4, 1.0))
        summary = evaluate()

    # 3. width: the relative trough-sigma slope scales linearly with the mean widening.
    for _ in range(WIDTH_ITERATIONS):
        got = summary["sigma_relative_slope_per_100um"]["median"]
        if not (got and np.isfinite(got)):
            break
        if abs(got / target_slope - 1.0) < 0.03:
            break
        block["width_per_100um_mean"] = float(max(block["width_per_100um_mean"] * (target_slope / got) ** DAMPING, 0.0))
        summary = evaluate()

    rel = lambda s: {k: s[k]["median"] for k in ("residual_exponential", "sigma_slope_ms_per_100um")}  # noqa: E731
    return {"target": {"residual_exponential": target_res,
                       "sigma_relative_slope_per_100um": target_slope,
                       "sigma_slope_ms_per_100um": real["sigma_slope_ms_per_100um"]["median"],
                       "smoothness": {k: v["pair_corr"]["median"] for k, v in real["smoothness"].items()}},
            "after": {"residual_exponential": summary["residual_exponential"]["median"],
                      "sigma_relative_slope_per_100um": summary["sigma_relative_slope_per_100um"]["median"],
                      "sigma_slope_ms_per_100um": summary["sigma_slope_ms_per_100um"]["median"],
                      "smoothness": {k: v["pair_corr"]["median"] for k, v in summary["smoothness"].items()}},
            "block": {k: block[k] for k in ("log_gain_sd", "length_um", "width_per_100um_mean")},
            "history": history, "realised": rel(summary)}


# ---------------------------------------------------------------- amplitude

def _ln_spread(values: np.ndarray) -> tuple[float, float]:
    ln = np.log(values[np.isfinite(values) & (values > 0)])
    p16, p50, p84 = np.percentile(ln, [15.87, 50.0, 84.13])
    return float(p50), float(0.5 * (p84 - p16))


def _blocks(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [payload["global"], *payload["divisions"].values(), *payload["regions"].values()]


TEMPLATE_SEEDS = list(range(401, 425))
TEMPLATE_ITERATIONS = 8
FITS_PER_SESSION = 60


def _template_job(args: tuple[dict[str, Any], int]) -> dict[str, list[float]]:
    """Trough on the largest channel of every neuron; footprint fits for the first FITS_PER_SESSION of a random order."""
    payload, seed = args
    session = sim_sessions(payload, [seed])[0]
    out: dict[str, list[float]] = {"amp_uv": [], "length_um": [], "residual": [], "sigma_relative_slope": [],
                                   "ptt_ms": []}
    for i in np.random.default_rng([seed, 5]).permutation(len(session.neurons)):
        unit = neuron_template(session, i)
        if unit is None:
            continue
        wave = unit["wave"]
        out["amp_uv"].append(float(-wave.min()))
        shape = extract.waveform_features(wave[:, int(np.argmin(wave.min(axis=0)))])
        if shape is not None:
            out["ptt_ms"].append(shape["peak_to_trough_ms"])
        if len(out["length_um"]) < FITS_PER_SESSION:
            m = fs.unit_metrics(unit, anisotropy=False)
            out["length_um"].append(m["length_um"])
            out["residual"].append(m["residual"])
            if m.get("sigma_slope_ms_per_100um") is not None and m.get("trough_ms"):
                out["sigma_relative_slope"].append(m["sigma_slope_ms_per_100um"] / m["trough_ms"])
    return out


def match_templates(payload: dict[str, Any], window: dict[str, np.ndarray], workers: int = 4,
                    units: list[dict[str, Any]] | None = None, seeds: list[int] = TEMPLATE_SEEDS) -> dict[str, Any]:
    """Joint matching of amplitude, footprint length, irregularity and widening on the templates themselves.

    The irregular field makes a site other than the nearest one the largest in many units, so the measured trough and
    length differ from ``amplitude_uv`` and ``decay_um``. The parameters are therefore moved until the measured medians
    and log spreads agree. Regional amplitude differences and the class means keep their proportions.
    """
    real_units = [m for m in (fs.unit_metrics(u, anisotropy=False) for u in units or fs.load_units())
                  if m is not None]
    slope = [m["sigma_slope_ms_per_100um"] / m["trough_ms"] for m in real_units
             if m.get("sigma_slope_ms_per_100um") is not None and m.get("trough_ms")]
    length = np.asarray(window["L_exp_um"], dtype=float)

    def measure(amp: np.ndarray, lengths: np.ndarray, residual: np.ndarray, slopes: np.ndarray,
                ptt: np.ndarray) -> dict[str, float]:
        amp_ln, amp_sd = _ln_spread(amp)
        len_ln, len_sd = _ln_spread(lengths)
        return {"amp_uv": float(np.exp(amp_ln)), "amp_ln_sd": amp_sd, "length_um": float(np.exp(len_ln)),
                "length_ln_sd": len_sd, "residual": float(np.nanmedian(residual)),
                "sigma_relative_slope": float(np.nanmedian(slopes)),
                "broad_ptt_ms": float(np.nanmean(ptt[ptt >= NARROW_PTT_MS]))}

    target = measure(np.asarray(window["amp_uv"], dtype=float), length[np.isfinite(length)],
                     np.asarray(window["res_exp"], dtype=float), np.asarray(slope),
                     np.asarray(window["peak_to_trough_ms"], dtype=float))
    block, history = payload["footprint_field"], []
    with ProcessPoolExecutor(workers) as pool:
        for step in range(TEMPLATE_ITERATIONS + 1):
            parts = list(pool.map(_template_job, [(payload, seed) for seed in seeds]))
            got = measure(*(np.concatenate([p[k] for p in parts]) for k in
                            ("amp_uv", "length_um", "residual", "sigma_relative_slope", "ptt_ms")))
            history.append(got)
            if step == TEMPLATE_ITERATIONS:
                break
            ratio = {k: (target[k] / got[k]) ** DAMPING if got[k] > 0 else 1.0 for k in target}
            for part in _blocks(payload):
                if part.get("ln_amplitude_mean") is not None:
                    part["ln_amplitude_mean"] = float(part["ln_amplitude_mean"] + np.log(ratio["amp_uv"]))
                if part.get("ln_amplitude_sd") is not None:
                    part["ln_amplitude_sd"] = float(part["ln_amplitude_sd"] * ratio["amp_ln_sd"])
            for cls in payload["cell_classes"].values():
                mean, sd = cls["decay_um"]
                cls["decay_um"] = [float(mean * ratio["length_um"]),
                                   float(sd * ratio["length_um"] * ratio["length_ln_sd"])]
            broad = payload["cell_classes"]["broad"]["peak_to_trough_ms"]
            broad[0] = float(broad[0] * ratio["broad_ptt_ms"])
            block["log_gain_sd"] = float(np.clip(block["log_gain_sd"] * ratio["residual"], 1e-4, 1.0))
            block["width_per_100um_mean"] = float(block["width_per_100um_mean"] * ratio["sigma_relative_slope"])
    return {"target": target, "after": history[-1], "history": history,
            "block": {k: block[k] for k in ("log_gain_sd", "length_um", "width_per_100um_mean")},
            "decay_um": {k: v["decay_um"] for k, v in payload["cell_classes"].items()}}


# ---------------------------------------------------------------- class mix

def _sim_narrow_fraction(sessions: list[Any]) -> float:
    flags = []
    for session in sessions:
        for i in range(len(session.neurons)):
            features = extract.waveform_features(
                template_kernel(neuron_shape(session.neurons, i), np.zeros(1), FS_HZ)[:, 0]
                * session.neurons["amplitude_uv"][i], FS_HZ)
            if features is not None:
                flags.append(features["peak_to_trough_ms"] < NARROW_PTT_MS)
    return float(np.mean(flags))


def match_class_mix(payload: dict[str, Any], window: dict[str, np.ndarray]) -> dict[str, Any]:
    """Scale narrow_fraction so the share below the trough-to-peak threshold matches the windows.

    Measured with the same threshold on both sides. The broad and narrow shapes already agree per class, so the gap
    is the mix. The narrow fraction also sets the rate shift, which keeps the expected region rate unchanged.
    """
    ptt = np.asarray(window["peak_to_trough_ms"], dtype=float)
    ptt = ptt[np.isfinite(ptt)]
    target = float(np.mean(ptt < NARROW_PTT_MS))
    history: list[dict[str, Any]] = []
    got = _sim_narrow_fraction(sim_sessions(payload))
    before = got
    for _ in range(CLASS_ITERATIONS):
        if abs(got / target - 1.0) < 0.01 or got <= 0:
            break
        factor = (target / got) ** DAMPING
        for block in _blocks(payload):
            if block.get("narrow_fraction") is not None:
                block["narrow_fraction"] = float(np.clip(block["narrow_fraction"] * factor, 0.0, 1.0))
        got = _sim_narrow_fraction(sim_sessions(payload))
        history.append({"narrow_fraction_threshold": got})
    return {"target": target, "before": before, "after": got, "history": history}


# ---------------------------------------------------------------- orchestration

def match_all(payload: dict[str, Any], window: dict[str, np.ndarray],
              units: list[dict[str, Any]] | None = None, class_mix: bool = True,
              template_seeds: list[int] = TEMPLATE_SEEDS) -> dict[str, Any]:
    units = units or fs.load_units()
    report = {"class_mix": match_class_mix(payload, window)} if class_mix else {}
    report["footprint"] = match_footprints(payload, window, units=units)
    report["templates"] = match_templates(payload, window, units=units, seeds=template_seeds)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("payload", type=Path, help="input priors JSON, e.g. simfactory/priors/ibl_v1.json")
    parser.add_argument("output", type=Path, help="NEW priors JSON to write")
    parser.add_argument("--report", type=Path, default=None, help="report JSON (default: output with .report.json)")
    args = parser.parse_args(argv)
    if args.output.resolve() == Path(args.payload).resolve() or args.output.resolve().parent.name == "priors":
        raise SystemExit("refusing to write over an input or into simfactory/priors/; choose a new path elsewhere")
    payload = json.loads(args.payload.read_text())
    window = dict(np.load(fs.extract.EXTRACT_DIR / "window_units_calibration.npz", allow_pickle=True))
    report = match_all(payload, window)
    validate_priors(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1) + "\n")
    out_report = args.report or args.output.with_suffix(".report.json")
    out_report.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
