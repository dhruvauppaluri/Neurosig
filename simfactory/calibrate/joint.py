"""One moment vector for real windows and simulated sessions, and fast simulation of many parameter vectors.

``ibl_v2`` fitted spike history on isolated units and shared drive on whole sessions, in turn. The two trade off: shared
and task drive also change ISI and Fano statistics. Here every statistic comes from whole sessions, made by the generator's own
functions, and all parameters are judged together (refine_v3.py).

``simulate`` runs several parameter vectors for one seed. They share all random numbers and are stepped together,
because the cost of the point process is mostly per time step.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import math
from typing import Any

import numpy as np

from simfactory.behavior import sample_behavior
from simfactory.calibrate import covariance, extract, splits
from simfactory.calibrate.simstats import train_statistics
from simfactory.config import FactoryConfig
from simfactory.latent import sample_latent
from simfactory.population import recorded_span_um, sample_neurons
from simfactory.prior_set import PriorSet
from simfactory.probe import place_probe
from simfactory.seeds import SeedTree
from simfactory.spikes import _Population, _simulate, interpolate, prepare

RAW = splits.REPO / "data" / "simfactory" / "raw" / "ibl"
DURATION_S = 300.0
STACK = 16                                # parameter vectors stepped together; limits memory
RATE_EDGES_HZ = (0.5, 2.0, 8.0, 100.0)
QUANTILES = (10, 25, 50, 75, 90)
HISTORY = ("lv", "ln_cv", "burst_frac", "ln_fano100", "ln_fano1s", "ln_refr")
BY_RATE = (*HISTORY, "ln_move")
OVERALL = ("log10_rate", "loading_global", "loading_region", "glm_move", "glm_stim", "glm_choice")
SESSION = ("pc1_var_fraction", "pair_corr_mean", "ln_tau_global_s")
SIGNED_BINS_S = (0.1, 1.0, 3.0)
AUTO_LAGS = tuple(k for k, lag in enumerate(covariance.LAG_BINS) if lag * covariance.BIN_S >= 0.06)


# ---------------------------------------------------------------- per session

def bin_centres(duration_s: float) -> np.ndarray:
    return (np.arange(int(round(duration_s / extract.BIN_S))) + 0.5) * extract.BIN_S


def movement_log_ratio(trains: list[np.ndarray], speed: np.ndarray | None, duration_s: float) -> np.ndarray:
    """Log ratio of each unit's rate in the tenth of the bins with the fastest wheel to the rate in the slower half."""
    if speed is None or np.quantile(speed, 0.9) <= 0.0:
        return np.full(len(trains), np.nan)
    fast, still = speed > np.quantile(speed, 0.9), speed <= np.quantile(speed, 0.5)
    out = []
    for t in trains:
        x = np.histogram(t, speed.size, (0.0, duration_s))[0]
        mean = max(x.mean(), 1e-9)
        out.append(math.log(x[fast].mean() / mean + 0.05) - math.log(x[still].mean() / mean + 0.05))
    return np.array(out)


def wheel_speed(folder: Any, start_s: float) -> np.ndarray | None:
    try:
        position, t = (np.load(folder / f"alf___ibl_wheel.{k}.npy") for k in ("position", "timestamps"))
    except FileNotFoundError:
        return None
    edges = start_s + np.append(bin_centres(DURATION_S) - 0.5 * extract.BIN_S, DURATION_S)
    return np.abs(np.diff(np.interp(edges, t, position))) / extract.BIN_S


def reduce_session(units: dict[str, np.ndarray], scalars: dict[str, Any], trains: list[np.ndarray], y_um: np.ndarray,
                   regions: np.ndarray, duration_s: float, speed: np.ndarray | None) -> dict[str, Any]:
    """What the moment vector needs from one session."""
    ln = lambda x, lo: np.log(np.maximum(np.asarray(x, float), lo))  # noqa: E731
    table = {"rate_hz": units["rate_hz"], "log10_rate": ln(units["rate_hz"], 0.01) / math.log(10.0), "lv": units["lv"],
             "ln_cv": ln(units["isi_cv"], 1e-3), "burst_frac": units["burst_frac"],
             "ln_fano100": ln(units["fano100"], 0.05), "ln_fano1s": ln(units["fano1s"], 0.05),
             "ln_refr": ln(units["refr_ms"], 0.1), **{k: units[k] for k in OVERALL[1:]},
             "ln_move": movement_log_ratio(trains, speed, duration_s)}
    return {"units": {k: np.asarray(v, float) for k, v in table.items()}, "cov": covariance.covariance_sums(trains, y_um, regions, duration_s),
            "signed": np.stack([covariance.signed_sharing(trains, y_um, duration_s, b) for b in SIGNED_BINS_S]),
            "session": {"pc1_var_fraction": float(scalars["pc1_var_fraction"]),
                        "pair_corr_mean": float(scalars["pair_corr_mean"]),
                        "ln_tau_global_s": float(ln(scalars["tau_global_s"], 1e-2))}}


def real_session(args: tuple[dict[str, Any], dict[str, np.ndarray]]) -> dict[str, Any]:
    """``args``: row of window_insertions, and the arrays of window_units_*.npz for that insertion."""
    row, units = args
    base, folder = f"alf__{row['probe']}__pykilosort__", RAW / row["pid"]
    channels = np.load(folder / f"{base}clusters.waveformsChannels.npy")
    sites = np.load(folder / f"{base}channels.localCoordinates.npy")
    waves = np.load(folder / f"{base}clusters.waveforms.npy", mmap_mode="r")
    y = np.array([sites[channels[c][int(np.argmin(waves[c].min(axis=0)))]][1] for c in units["cluster_id"]])
    start = float(row["window_start_s"])
    t = np.load(folder / "window_spikes_times.npy") - start
    c = np.load(folder / "window_spikes_clusters.npy")
    inside = (t >= 0.0) & (t < DURATION_S)
    t, c = t[inside], c[inside]
    trains = [np.sort(t[c == k]) for k in units["cluster_id"]]
    return reduce_session(units, row["session"], trains, y, units["region"].astype(str), DURATION_S,
                          wheel_speed(folder, start))


def real_sessions(units: Any, rows: list[dict[str, Any]], workers: int = 4) -> list[dict[str, Any]]:
    """``units``: path of a window_units_*.npz file, or its arrays."""
    if not isinstance(units, dict):
        data = np.load(units, allow_pickle=True)
        units = {k: data[k] for k in data.files}
    jobs = [({**r, "window_start_s": r.get("window_start_s", 600.0)}, {k: v[units["pid"] == r["pid"]] for k, v in units.items()})
            for r in rows]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(real_session, jobs))


class _Tiled:
    """Generator whose uniform draws repeat over stacked copies of one population."""

    def __init__(self, rng: np.random.Generator, copies: int) -> None:
        self.rng, self.copies = rng, copies

    def random(self, shape: tuple[int, int]) -> np.ndarray:
        return np.tile(self.rng.random((shape[0], shape[1] // self.copies)), (1, self.copies))


def simulate(bodies: list[dict[str, Any]], seed: int, n_units: int, duration_s: float = DURATION_S) -> list[dict[str, Any]]:
    """Reduced sessions, one per priors payload. Spikes equal those of ``generate_session`` with the same config."""
    pops, drives, made, seeds = [], [], [], SeedTree(int(seed), {})
    for body in bodies:
        priors = PriorSet(body, source="fit")
        config = FactoryConfig(duration_s=duration_s).with_updates(
            {"population.max_neurons": n_units, "population.neurons_per_mm": 60.0, "recording.hash_scale": 0.0,
             "population.multiunit_scale": 0.0,
             "dynamics.mode": priors.latent_mode})
        placement = place_probe(config, priors, seeds)
        neurons = sample_neurons(config, priors, placement, seeds)
        behavior = sample_behavior(config, priors, seeds)
        latent = sample_latent(config, priors, sorted(set(neurons.region)), behavior, seeds, recorded_span_um(placement))
        pop, drive = prepare(config, neurons, latent, behavior, seeds)
        pops.append(pop)
        drives.append(drive.astype(np.float32))
        made.append((neurons, behavior))
    size = len(made[0][0])
    if any(len(n) != size for n, _ in made):
        raise ValueError("stacked parameter vectors must give the same number of neurons")
    names = [f.name for f in dataclasses.fields(_Population) if f.name not in ("coupling", "coupling_gain")]
    stack = _Population(**{k: np.concatenate([getattr(p, k) for p in pops]) for k in names}, coupling=None, coupling_gain=0.0)
    drive = np.concatenate(drives, axis=1)
    del drives
    h, dt = float(config.dynamics.spike_dt_s), float(config.dynamics.grid_dt_s)
    step, unit, jitter = _simulate(stack, h, int(math.ceil(round(duration_s / h, 9))),
                                   lambda b0, length: interpolate(drive, b0, length, h, dt),
                                   lambda k: _Tiled(seeds.rng("spikes", "block", k), len(bodies)))
    times = (step + jitter) * h
    order = np.lexsort((times, unit))
    trains = np.split(times[order], np.cumsum(np.bincount(unit, minlength=size * len(bodies)))[:-1])
    out = []
    for k, (neurons, behavior) in enumerate(made):
        own, regions = trains[k * size: (k + 1) * size], np.array(neurons.region, dtype=object)
        units, scalars = train_statistics(own, regions, neurons, behavior, duration_s)
        out.append(reduce_session(units, scalars, own, neurons.xyz_um[:, 1], regions.astype(str), duration_s,
                                  np.interp(bin_centres(duration_s), behavior.series.t_s,
                                            np.abs(behavior.series.values["wheel_velocity_rad_s"]))))
    return out


def _simulate_job(args: tuple) -> list[dict[str, Any]]:
    return simulate(*args)


def simulate_all(bodies: list[dict[str, Any]], seeds: list[int], n_units: list[int],
                 pool: ProcessPoolExecutor) -> list[list[dict[str, Any]]]:
    """[parameter vector][seed] reduced sessions."""
    chunks = [bodies[i: i + STACK] for i in range(0, len(bodies), STACK)]
    jobs = [(chunk, seed, n) for chunk in chunks for seed, n in zip(seeds, n_units)]
    parts = list(pool.map(_simulate_job, jobs))
    out = []
    for c, chunk in enumerate(chunks):
        block = parts[c * len(seeds): (c + 1) * len(seeds)]
        out += [[session[k] for session in block] for k in range(len(chunk))]
    return out


# ---------------------------------------------------------------- moment vector

def names() -> list[str]:
    out = [f"{f}|{lo:g}Hz|q{q}" for lo in RATE_EDGES_HZ[:-1] for f in BY_RATE for q in QUANTILES]
    out += [f"{f}|all|q{q}" for f in (*OVERALL, *HISTORY) for q in QUANTILES]
    out += [f"cov|{d:g}um|{lag}" for d in covariance.DISTANCE_EDGES_UM[:-1] for lag in covariance.LAG_BINS]
    out += [f"auto|{lo:g}Hz|{covariance.LAG_BINS[k]}" for lo in RATE_EDGES_HZ[:-1] for k in AUTO_LAGS]
    out += [f"signed|{where}|{b:g}s" for where in ("near", "far") for b in SIGNED_BINS_S]
    return out + [f"session|{k}" for k in SESSION]


def moments(sessions: list[dict[str, Any]]) -> np.ndarray:
    pool = {k: np.concatenate([s["units"][k] for s in sessions]) for k in sessions[0]["units"]}
    rate = pool["rate_hz"]
    pick = lambda x: np.nanpercentile(x, QUANTILES) if np.isfinite(x).sum() >= 5 else np.full(len(QUANTILES), np.nan)  # noqa: E731
    out = [pick(pool[f][(rate >= lo) & (rate < hi)]) for lo, hi in zip(RATE_EDGES_HZ, RATE_EDGES_HZ[1:]) for f in BY_RATE]
    out += [pick(pool[f]) for f in (*OVERALL, *HISTORY)]
    weight = np.sum([s["cov"]["weight"].sum(axis=0) for s in sessions], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out.append((np.sum([s["cov"]["pair"].sum(axis=0) for s in sessions], axis=0) / weight[:, None]).ravel())
    auto = np.concatenate([s["cov"]["auto"] for s in sessions])
    arate = np.concatenate([s["cov"]["rate"] for s in sessions])
    for lo, hi in zip(RATE_EDGES_HZ, RATE_EDGES_HZ[1:]):
        out.append(np.median(auto[(arate >= lo) & (arate < hi)][:, AUTO_LAGS], axis=0))
    signed = np.sum([s["signed"] for s in sessions], axis=0)
    root = lambda v: np.sign(v) * np.sqrt(np.abs(v))  # noqa: E731
    out += [root(signed[:, k] / np.maximum(signed[:, k + 2], 1.0)) for k in (0, 1)]
    out.append(np.array([np.nanmedian([s["session"][k] for s in sessions]) for k in SESSION]))
    return np.concatenate(out)


def bootstrap_se(sessions: list[dict[str, Any]], draws: int = 100, seed: int = 5) -> np.ndarray:
    """Standard error of every moment over mice."""
    rng, n = np.random.default_rng(seed), len(sessions)
    return np.nanstd([moments([sessions[i] for i in rng.integers(0, n, n)]) for _ in range(draws)], axis=0)


def tolerance(target: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Error that counts as one unit of loss: sampling error plus a floor on the scale of each statistic.

    The floor is 5 % of the 10-90 % range for quantiles, and a tenth of the largest value in its row for covariances.
    """
    label = names()
    floor = np.full(target.size, 0.05)
    for start in range(0, len(label)):
        family = label[start].rsplit("|", 1)[0]
        members = [k for k in range(len(label)) if label[k].rsplit("|", 1)[0] == family]
        if label[start].startswith(("cov", "auto", "signed")):
            floor[start] = max(0.1 * np.nanmax(np.abs(target[members])), 0.004)
        elif not label[start].startswith("session"):
            floor[start] = max(0.05 * (np.nanmax(target[members]) - np.nanmin(target[members])), 0.003)
        else:
            floor[start] = 0.1 * abs(target[start]) if "ln_" not in label[start] else 0.1
    return np.sqrt(se ** 2 + floor ** 2)


def load_rows(report_path: Any) -> list[dict[str, Any]]:
    return json.loads(report_path.read_text())["window_insertions"]
