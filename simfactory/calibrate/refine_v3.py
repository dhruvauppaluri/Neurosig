"""Build the ``ibl_v3`` priors from 74 calibration mice.

What changes against ``ibl_v2``, which stays as it is:

- shared drive depends on distance along the probe and has a fast and a slow part (latent mode ``task_local``);
- waveform shape, amplitude, footprint length and firing rate come from whole real units (unit_library.py);
- the share of narrow units per region comes from all these mice;
- probe paths are those of these mice, with the density of units measured on each stretch;
- spike history, private fluctuations, shared drive, task gains and the rate level are fitted together on whole
  sessions, by Gauss-Newton steps on one vector of moments (joint.py) with common random numbers;
- task gains are heavy-tailed over neurons and limited by a peak rate, and task and shared gains grow with the firing rate;
- noise, wheel and drift are matched to 74 mice instead of 12.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.refine_v3 shapes   # about 10 min
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.refine_v3 fit      # about 1 h
writes simfactory/priors/ibl_v3.json and reports/simfactory/refine_v3.json. Calibration mice only.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
import sys
import time
from typing import Any

import numpy as np
from scipy.special import ndtri

from simfactory.calibrate import extended, extract, fit as direct, footprint_study, joint, refine as v1, splits, unit_library
from simfactory.calibrate.match_footprint import match_all
from simfactory.calibrate.simstats import DRIFT_REPORT_DT_S
from simfactory.config import FactoryConfig
from simfactory.prior_set import PriorSet, load_priors, validate_priors
from simfactory.probe import place_probe
from simfactory.recording import sample_drift
from simfactory.seeds import SeedTree

BASE = "ibl_v2"
PRIORS_PATH = v1.PRIORS_PATH.with_name("ibl_v3.json")
REPORT_PATH = v1.REPORT_DIR / "refine_v3.json"
UNITS_PATH = extended.EXTRACT_DIR / "window_units_calibration.npz"
SHAPES_PATH = extended.EXTRACT_DIR / "ibl_v3_shapes.json"
STATE_PATH = extended.EXTRACT_DIR / "ibl_v3_fit_state.json"
TEMPLATE_SEEDS = list(range(401, 473))    # animals for amplitude and length; a few would follow the regions they happen to cross
FOOTPRINT_UNITS = 2500                   # templates used for the footprint statistics, drawn at random
# candidates (from, to) and number used. A Jacobian needs fewer animals than the residual, whose noise is what gets fitted.
SEED_RANGES = {"jacobian": (5001, 5201, 12), "fit": (5201, 5601, 36), "check": (6001, 6401, 36)}
RATE_FLOOR_HZ = 0.003                    # ibl_v2 has 0.05; a tenth of the real units fire below 0.04 Hz in 300 s
MAX_UNITS = 250
ITERATIONS = 4
RIDGE = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
MAX_STEP = 3.0                           # in units of the parameter steps below
HUBER = 2.0
WEIGHT = {"cov": 1.5, "signed": 1.5}                    # weight of a family of moments, 1 if not listed

# name: (where, key, index, start or None for the value in the base, step, lower, upper, scale)
#   where "all" multiplies (or for the scale "linear" shifts) the key in the global, division and region tables.
PARAMETERS: dict[str, tuple[str, str, int | None, float | None, float, float, float, str]] = {
    "refractory_ms": ("session", "refractory_ms", None, None, 0.15, 1.0, 4.0, "log"),
    "refractory_ln_sd": ("session", "refractory_ln_sd", None, None, 0.3, 0.05, 1.0, "log"),
    "burst_tau_ms": ("session", "burst_tau_ms", None, None, 0.2, 1.5, 30.0, "log"),
    "burst_gamma_shape": ("session", "burst_gamma_shape", None, None, 0.3, 0.1, 5.0, "log"),
    "burst_gain_mean": ("global", "burst_gain_mean", None, None, 0.2, 0.05, 6.0, "log"),
    "adapt_tau_ms": ("session", "adapt_tau_ms", None, None, 0.2, 2.0, 300.0, "log"),
    "adapt_tau_ln_sd": ("session", "adapt_tau_ln_sd", None, None, 0.3, 0.05, 2.0, "log"),
    "adapt_gamma_shape": ("session", "adapt_gamma_shape", None, None, 0.3, 0.1, 5.0, "log"),
    "adapt_gain_mean": ("global", "adapt_gain_mean", None, None, 0.2, 0.05, 10.0, "log"),
    "adapt_suppression_max": ("session", "adapt_suppression_max", None, 1.5, 0.3, 0.2, 2.0, "log"),   # above 2, the fastest units miss their rate
    "private_scale": ("private", "scale", None, 0.8, 0.2, 0.05, 2.5, "log"),
    "private_ln_sd": ("private", "ln_sd", None, 0.7, 0.2, 0.05, 1.5, "log"),
    "private_fast_fraction": ("private", "fast_fraction", None, 0.8, 0.4, 0.02, 0.98, "logit"),
    "private_rate_slope": ("private", "rate_slope", None, 0.2, 0.1, 0.0, 1.0, "linear"),
    "private_fast_tau_s": ("private", "fast_tau_s", None, 0.08, 0.25, 0.01, 2.0, "log"),
    "private_slow_tau_s": ("private", "slow_tau_s", None, 2.0, 0.4, 0.3, 60.0, "log"),
    "fast_tau_s": ("local", "tau_s", 0, 0.025, 0.3, 0.008, 0.2, "log"),
    "slow_tau_s": ("local", "tau_s", 1, 0.4, 0.3, 0.1, 10.0, "log"),
    "fast_mean": ("local", "loading_mean", 0, 0.5, 0.2, 0.02, 2.0, "log"),
    "slow_mean": ("local", "loading_mean", 1, 0.35, 0.2, 0.02, 2.0, "log"),
    "fast_cv": ("local", "loading_cv", 0, 0.7, 0.3, 0.05, 4.0, "log"),
    "slow_cv": ("local", "loading_cv", 1, 0.8, 0.3, 0.05, 4.0, "log"),
    "fast_wide": ("local", "wide_fraction", 0, 0.15, 0.5, 0.005, 0.95, "logit"),
    "slow_wide": ("local", "wide_fraction", 1, 0.3, 0.5, 0.005, 0.95, "logit"),
    "fast_length_um": ("local", "length_um", 0, 120.0, 0.3, 20.0, 2000.0, "log"),
    "slow_length_um": ("local", "length_um", 1, 400.0, 0.3, 40.0, 4000.0, "log"),
    "state_tau_s": ("local", "state_tau_s", None, 4.0, 0.3, 0.5, 30.0, "log"),
    "state_loading_sd": ("local", "state_loading_sd", None, 0.25, 0.3, 0.01, 2.0, "log"),
    "loading_rate_slope": ("local", "loading_rate_slope", None, 0.1, 0.1, -0.5, 1.0, "linear"),
    "rate_shift": ("all", "log10_rate_mean", None, 0.0, 0.05, -1.0, 1.0, "linear"),
    "move_mean": ("all", "movement_gain_mean", None, 1.0, 1.0, -20.0, 40.0, "factor"),
    "move_sd": ("all", "movement_gain_sd", None, 1.0, 0.2, 0.05, 5.0, "log"),
    "stim_sd": ("all", "stim_gain_sd", None, 1.0, 0.2, 0.05, 5.0, "log"),
    "choice_sd": ("all", "choice_gain_sd", None, 1.0, 0.2, 0.05, 5.0, "log"),
    "gain_tail": ("tuning", "tail", None, 0.1, 0.07, 0.0, 0.5, "linear"),
    "move_rate_slope": ("tuning", "movement_rate_slope", None, 0.4, 0.1, -0.5, 1.0, "linear"),
    "peak_rate_hz": ("tuning", "peak_rate_hz", None, 300.0, 0.3, 100.0, 3000.0, "log"),
    "gain_rate_slope": ("tuning", "rate_slope", None, 0.15, 0.1, -0.5, 1.0, "linear"),
}
NAMES = tuple(PARAMETERS)


def _forward(value: float, scale: str) -> float:
    return math.log(value) if scale == "log" else math.log(value / (1.0 - value)) if scale == "logit" else value


def _inverse(value: float, scale: str) -> float:
    return math.exp(value) if scale == "log" else 1.0 / (1.0 + math.exp(-value)) if scale == "logit" else value


def _block(body: dict[str, Any], where: str) -> dict[str, Any]:
    return body["dynamics"][where] if where in ("private", "local", "tuning") else body[where]


def start_values(base: dict[str, Any]) -> np.ndarray:
    """Transformed start of every parameter, in units of its step."""
    out = []
    for where, key, _, start, step, lo, hi, scale in PARAMETERS.values():
        value = float(_block(base, where)[key]) if start is None else start
        out.append(_forward(float(np.clip(value, lo, hi)), scale) / step)
    return np.array(out)


def limits() -> tuple[np.ndarray, np.ndarray]:
    lo = [_forward(p[5], p[7]) / p[4] for p in PARAMETERS.values()]
    hi = [_forward(p[6], p[7]) / p[4] for p in PARAMETERS.values()]
    return np.array(lo), np.array(hi)


def values_of(x: np.ndarray) -> dict[str, float]:
    return {n: float(np.clip(_inverse(v * p[4], p[7]), p[5], p[6])) for v, (n, p) in zip(x, PARAMETERS.items())}


def install(base: dict[str, Any], x: np.ndarray) -> dict[str, Any]:
    """Priors payload with the parameter vector ``x`` put into a copy of ``base``."""
    body = copy.deepcopy(base)
    body["latent_mode"] = "task_local"
    body["dynamics"]["local"] = {k: [0.0, 0.0] for k in ("tau_s", "loading_mean", "loading_cv", "wide_fraction", "length_um")}
    body["dynamics"]["tuning"] = {}
    for name, value in values_of(x).items():
        where, key, index, *_, scale = PARAMETERS[name]
        if where == "all":
            (v1._shift_everywhere if scale == "linear" else v1._scale_everywhere)(body, key, value)
        elif index is None:
            _block(body, where)[key] = value
        else:
            _block(body, where)[key][index] = value
    return body


# ---------------------------------------------------------------- loss

def families() -> tuple[np.ndarray, np.ndarray]:
    """Family index of every moment, and the weight of every family."""
    label = [n.rsplit("|", 1)[0] if not n.startswith("session") else n for n in joint.names()]
    order = list(dict.fromkeys(label))
    return np.array([order.index(k) for k in label]), np.array([WEIGHT.get(k.split("|")[0], 1.0) for k in order])


def moment_weights(finite: np.ndarray) -> np.ndarray:
    index, weight = families()
    share = weight[index] * finite / np.maximum(np.bincount(index, finite, weight.size)[index], 1)
    return share / share.sum()


def huber(r: np.ndarray) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= HUBER, r * r, 2.0 * HUBER * a - HUBER * HUBER)


def loss(got: np.ndarray, target: np.ndarray, tol: np.ndarray) -> float:
    r = np.where(np.isfinite(got), (got - target) / tol, 5.0)
    known = np.isfinite(target)
    return float(np.sum(moment_weights(known) * huber(np.where(known, r, 0.0))))


def step_candidates(x: np.ndarray, r: np.ndarray, jac: np.ndarray, w: np.ndarray) -> list[np.ndarray]:
    """Damped Gauss-Newton steps, one per ridge value; parameters that hit a limit are held and the rest solved again."""
    lo, hi = limits()
    down = np.sqrt(w / np.maximum(1.0, np.abs(r) / HUBER))
    out = []
    for ridge in RIDGE:
        free, step = np.ones(x.size, bool), np.zeros(x.size)
        for _ in range(x.size):
            a, b = down[:, None] * jac[:, free], -down * (r + jac[:, ~free] @ step[~free])
            step[free] = np.linalg.solve(a.T @ a + ridge * 1e-2 * np.eye(int(free.sum())), a.T @ b)
            wanted = np.clip(np.clip(step, -MAX_STEP, MAX_STEP), lo - x, hi - x)
            outside = free & (np.abs(wanted - step) > 1e-9)
            step = wanted
            if not outside.any():
                break
            free &= ~outside
        out.append(x + step)
    return out


# ---------------------------------------------------------------- stages

def real_side() -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    data = np.load(UNITS_PATH, allow_pickle=True)
    report = json.loads(extended.REPORT_PATH.read_text())
    window = {k: data[k] for k in data.files}
    if report["split"] != "calibration" or set(window["split"].tolist()) != {"calibration"}:
        raise ValueError("only calibration mice may enter the priors")
    return window, report["window_insertions"], report


def session_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    value = lambda r, k: float("nan") if r["session"].get(k) is None else float(r["session"][k])  # noqa: E731
    return {k: np.array([value(r, k) for r in rows]) for k in
            ("wheel_peak_speed_rad_s_median", "wheel_movement_duration_s_median", "drift_rms_um")}


def match_drift(payload: dict[str, Any], rms_um: np.ndarray, iterations: int = 6) -> dict[str, Any]:
    """Drift size and its spread over recordings, with the estimator applied to both sides."""
    ln = np.log(rms_um[np.isfinite(rms_um) & (rms_um > 0)])
    target, session, got = (float(ln.mean()), float(ln.std(ddof=1))), payload["session"], (float("nan"),) * 2
    config = FactoryConfig(duration_s=joint.DURATION_S)
    for step in range(iterations + 1):
        priors, values = PriorSet(copy.deepcopy(payload), source="match"), []
        for seed in range(301, 401):
            seeds = SeedTree(seed, {})
            drift = sample_drift(config, priors, place_probe(config, priors, seeds), seeds)
            every = max(1, int(round(DRIFT_REPORT_DT_S / float(np.median(np.diff(drift.t_s))))))
            values.append(math.log(extract.drift_rms_um(drift.displacement_um[::every], drift.t_s[::every])))
        got = (float(np.mean(values)), float(np.std(values, ddof=1)))
        if step < iterations:
            session["ln_drift_um_mean"] += target[0] - got[0]
            session["ln_drift_um_sd"] *= target[1] / got[1]
    return {"target_ln_mean_sd": target, "after": got, "n": int(ln.size)}


def install_class_mix(payload: dict[str, Any], window: dict[str, np.ndarray]) -> dict[str, float]:
    """Share of narrow units per region, division and overall, shrunk like the other region tables (fit.py)."""
    ptt = np.asarray(window["peak_to_trough_ms"], float)
    narrow = np.where(np.isfinite(ptt), ptt < extract.NARROW_PTT_MS, np.nan)
    table = direct.hierarchical(narrow, window["region"].astype(str), window["division"].astype(str), window["pid"].astype(str))
    for blocks, got in ((payload["regions"], table["regions"]), (payload["divisions"], table["divisions"])):
        for name, block in blocks.items():
            block.pop("narrow_fraction", None)                      # no units here: the level above applies
            if name in got:
                block["narrow_fraction"] = round(float(np.clip(got[name]["value_shrunk"], 0.0, 0.95)), 6)
    payload["global"]["narrow_fraction"] = round(table["global"]["value"], 6)
    return {"global": payload["global"]["narrow_fraction"], "regions": sum(r in payload["regions"] for r in table["regions"])}


def install_trajectories(payload: dict[str, Any]) -> int:
    """Paths of the calibration mice. Their measured densities replace the random density factor of a session."""
    items = json.loads(extended.TRAJECTORIES_PATH.read_text())["trajectories"]
    payload["trajectories"] = [{
        "name": f"ibl_{t['pid'][:8]}", "source": t["source"], "tip_ccf_um": [round(v, 3) for v in t["tip_ccf_um"]],
        "axis_y_ccf": [round(v, 9) for v in t["axis_y_ccf"]],
        "segments": [{k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()} for s in t["segments"]]}
        for t in items]
    payload["session"]["ln_density_scale_sd"] = 0.0
    return len(items)


def shapes() -> None:
    """Everything that does not depend on spike trains."""
    window, rows, report = real_side()
    payload = copy.deepcopy(load_priors(BASE).payload)
    payload["name"] = "ibl_v3"
    payload["session"]["log10_rate_session_sd"] = round(between_mice_rate_sd(window), 4)
    payload["session"]["rate_floor_hz"] = RATE_FLOOR_HZ
    print("trajectories", install_trajectories(payload), flush=True)
    mix = install_class_mix(payload, window)
    payload["unit_library"] = unit_library.build(window, PriorSet(copy.deepcopy(payload), source="shapes"))
    print("library", payload["unit_library"]["detail"], flush=True)
    probe = {r["pid"]: r["probe"] for r in rows}
    units = footprint_study.units_of(window, sorted(probe), probe)
    pick = np.random.default_rng(8).permutation(len(units))[:FOOTPRINT_UNITS]
    out: dict[str, Any] = {"class_mix": mix, "templates": match_all(
        payload, window, [units[i] for i in sorted(pick)], class_mix=False, template_seeds=TEMPLATE_SEEDS)}
    print("templates", out["templates"]["templates"]["target"], out["templates"]["templates"]["after"], flush=True)
    del units
    arrays = session_arrays(rows)
    out["wheel"] = v1.match_wheel(payload, arrays)
    stats = [r["stats"] for r in report["noise"]]
    raw, car = (np.array([s[k]["noise_median_uv"] for s in stats]) for k in ("raw", "car"))
    session = payload["session"]
    common = np.log(np.sqrt(np.maximum(raw ** 2 - car ** 2, 0.25)))
    session["ln_common_noise_uv_mean"], session["ln_common_noise_uv_sd"] = float(common.mean()), float(common.std(ddof=1))
    session["ln_noise_uv_sd"] = float(np.log(car).std(ddof=1))
    out["noise"] = v1.match_noise(payload, stats=stats)
    print("noise", out["noise"]["target"], out["noise"]["history"][-1], flush=True)
    out["drift"] = match_drift(payload, arrays["drift_rms_um"])
    print("drift", out["drift"], flush=True)
    validate_priors(payload)
    SHAPES_PATH.write_text(json.dumps({"payload": payload, "report": out}, default=float) + "\n")
    print("wrote", SHAPES_PATH)


def balanced_seeds(first: int, last: int, n: int) -> list[int]:
    """Seeds whose firing levels (one normal draw per animal) sit at the n quantile midpoints of the normal law.

    Otherwise the mean level of a dozen simulated animals would be off by chance and the fit would follow it. The rule
    looks at nothing but the random numbers.
    """
    seeds = np.arange(first, last)
    draw = np.array([SeedTree(int(s), {}).rng("neurons", "session_rate").standard_normal() for s in seeds])
    out: list[int] = []
    for z in ndtri((np.arange(n) + 0.5) / n):
        free = np.flatnonzero(~np.isin(seeds, out))
        out.append(int(seeds[free[np.argmin(np.abs(draw[free] - z))]]))
    return out


def between_mice_rate_sd(window: dict[str, np.ndarray]) -> float:
    """SD over mice of the mean log10 rate after removing region means, less the part explained by sampling units."""
    rate, pid = np.log10(np.maximum(window["rate_hz"], 0.01)), window["pid"].astype(str)
    region, mice = window["region"].astype(str), sorted(set(window["pid"].tolist()))
    rest = rate - rate.mean()
    for name in set(region):
        inside = region == name
        if inside.sum() >= 8:
            rest[inside] = rate[inside] - rate[inside].mean()
    groups = [rest[pid == p] for p in mice]
    return float(np.sqrt(max(np.var([g.mean() for g in groups], ddof=1)
                             - np.mean([g.var(ddof=1) / g.size for g in groups]), 0.0)))


def unit_counts(rows: list[dict[str, Any]], n: int) -> list[int]:
    counts = np.array([r["n_good_units"] for r in rows], float)
    order = np.random.default_rng(3).permutation(n)                 # do not tie the count to the seed order
    return [int(min(v, MAX_UNITS)) for v in np.quantile(counts, (order + 0.5) / n)]


def fit(iterations: int = ITERATIONS) -> None:
    started = time.time()
    window, rows, _ = real_side()
    real = joint.real_sessions(UNITS_PATH, rows)
    target, se = joint.moments(real), joint.bootstrap_se(real)
    tol = joint.tolerance(target, se)
    known = np.isfinite(target)
    base = json.loads(SHAPES_PATH.read_text())["payload"] if SHAPES_PATH.exists() else copy.deepcopy(load_priors(BASE).payload)
    seeds = {k: balanced_seeds(*v) for k, v in SEED_RANGES.items()}
    x = start_values(base)
    history: list[dict[str, Any]] = []
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())
        old, history = dict(zip(state["names"], state["x"])), state["history"]
        x = np.array([old.get(name, start) for name, start in zip(NAMES, x)])
        print("resuming after", len(history), "steps; new parameters", [n for n in NAMES if n not in old], flush=True)
    units, w = {k: unit_counts(rows, len(v)) for k, v in seeds.items()}, moment_weights(known)
    lo, hi = limits()
    x = np.clip(x, lo, hi)
    now: np.ndarray | None = None
    with ProcessPoolExecutor(4) as pool:
        run = lambda points, kind: [joint.moments(s) for s in joint.simulate_all(  # noqa: E731
            [install(base, p) for p in points], seeds[kind], units[kind], pool)]
        for _ in range(iterations):
            began = time.time()
            sign = np.where(x + 1.0 > hi, -1.0, 1.0)
            points = [x, *(np.clip(x + sign[k] * np.eye(x.size)[k], lo, hi) for k in range(x.size))]
            in_tolerances = lambda g: np.where(known & np.isfinite(g), (g - target) / tol, 0.0)  # noqa: E731
            residual = [in_tolerances(g) for g in run(points, "jacobian")]
            now = run([x], "fit")[0] if now is None else now
            jac = np.stack([(residual[k + 1] - residual[0]) * sign[k] for k in range(x.size)], axis=1)
            candidates = step_candidates(x, in_tolerances(now), jac, w)
            tried = run(candidates, "fit")
            losses = [loss(g, target, tol) for g in (now, *tried)]
            best = int(np.argmin(losses))
            x, now = [x, *candidates][best], [now, *tried][best]
            history.append({"loss_before": losses[0], "loss_candidates": losses[1:], "chosen_ridge": None if best == 0 else
                            RIDGE[best - 1], "parameters": values_of(x), "seconds": round(time.time() - began)})
            STATE_PATH.write_text(json.dumps({"names": NAMES, "x": x.tolist(), "history": history}) + "\n")
            print(json.dumps(history[-1]), flush=True)
            if losses[0] - losses[best] < 0.02:
                break
        body = install(base, x)
        check = run([x], "check")[0]
    half = np.random.default_rng(4).permutation(len(real))
    floor = [loss(joint.moments([real[i] for i in h]), target, tol) for h in (half[::2], half[1::2])]
    REPORT_PATH.write_text(json.dumps({
        "version": "refine-v3-1", "command": "python -m simfactory.calibrate.refine_v3 fit", "split": "calibration",
        "n_mice": len(rows), "seeds": seeds, "history": history,
        "parameters": values_of(x), "at_limit": [n for n, v, a, b in zip(NAMES, x, lo, hi) if min(v - a, b - v) < 1e-6],
        "loss_fresh_seeds": loss(check, target, tol), "loss_half_of_the_real_mice": floor,
        "moments": {n: [float(v) if np.isfinite(v) else None for v in (t, e, g)] for n, t, e, g in zip(joint.names(), target, tol, check)},
        "moment_columns": ["target", "tolerance", "achieved with fresh seeds"]}, indent=1) + "\n")
    print("fresh", loss(check, target, tol), "real halves", floor, "at limit", json.loads(REPORT_PATH.read_text())["at_limit"])
    write(body)


def write(body: dict[str, Any]) -> None:
    fitted = "fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade " \
        "off, so the statistics are constrained and not each value"
    for where, key, *_ in PARAMETERS.values():
        v1._note(body, key if where in ("session", "global", "all") else f"{where}.{key}", "inferred", fitted)
    v1._note(body, "unit_library", "measured", "template parameters that reproduce the features of real calibration units")
    v1._note(body, "trajectories", "measured", "paths of 74 calibration insertions and the units found per stretch; tip and axis "
             "from a line fit of CCF position against axial depth")
    v1._note(body, "ln_density_scale_sd", "measured", "0: the density of every recording is part of its trajectory")
    v1._note(body, "narrow_fraction", "measured", "share of units with trough-to-peak below 0.35 ms per region, shrunk "
             "towards the division, 74 calibration mice")
    v1._note(body, "ln_drift_um_mean", "inferred", "drift RMS of 74 calibration mice, same estimator on both sides")
    v1._note(body, "rate_floor_hz", "assumed", "low enough not to shape the distribution; a tenth of the real units fire "
             "below 0.04 Hz in the 300 s window")
    v1._note(body, "log10_rate_session_sd", "measured", "SD over calibration mice of the mean log10 rate after removing "
             "region means, less unit sampling error")
    for key in ("shared.loading_sd", "shared.loading_mean_ratio", "shared.region_fraction", "shared.tau_s"):
        v1._note(body, key, "inferred", "value of ibl_v2; unused in latent mode task_local")
    body["name"], body["version"] = "ibl_v3", "ibl-v3.0"
    body["provenance"]["refine_v3"] = {
        "script": "simfactory/calibrate/refine_v3.py", "report": "reports/simfactory/refine_v3.json", "base": BASE,
        "base_digest": load_priors(BASE).digest,
        "extract_sha256": hashlib.sha256(extended.REPORT_PATH.read_bytes()).hexdigest(),
        "manifest_sha256": splits.manifest_sha256()}
    validate_priors(body)
    PRIORS_PATH.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print("wrote", PRIORS_PATH, load_priors("ibl_v3").digest)


if __name__ == "__main__":
    if sys.argv[1:] == ["shapes"]:
        shapes()
    elif sys.argv[1:] == ["fit"]:
        fit()
    else:
        raise SystemExit(__doc__)
