"""Fit spike irregularity: refractoriness, bursts and neuron-private rate fluctuations, to calibration units.

Real units are regular at high rates (a relative refractory period of about 10 ms) and very unequal in how much their
rate wanders within a second. One parameter vector is searched so that simulated units, run through the generator's own
point process at the real units' rates, give the same quantiles of local variation, ISI CV, burst fraction, Fano
factors and short ISIs in three rate ranges. Both sides use 75 s of data per unit.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.history_fit
writes reports/simfactory/history_fit.json, which refine.py reads. Validation and locked mice are not read.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from typing import Any

import numpy as np
from scipy.signal import lfilter

from simfactory.calibrate import extract, splits
from simfactory.population import burst_gain_ceiling
from simfactory.spikes import _Population, _simulate, response_curve, solve_baseline

OUT_PATH = splits.REPO / "reports" / "simfactory" / "history_fit.json"
RAW = splits.REPO / "data" / "simfactory" / "raw" / "ibl"
WINDOW_S, STEP_S, GRID_S = 75.0, 0.001, 0.005
WINDOW_START_S = 700.0
N_UNITS = 360
RATE_EDGES_HZ = (0.7, 3.0, 9.0, 80.0)
QUANTILES = (10, 25, 50, 75, 90)
FEATURES = ("lv", "ln_cv", "burst_frac", "ln_fano100", "ln_fano1s", "ln_fano5s", "ln_isi_p02_ms")
BURST_OFFSPRING_MAX = 0.5               # further spikes that one spike triggers on average, see population.py
REFRACTORY_CLIP_MS, SCALE_MAX = (1.0, 4.0), 2.5
# name: (start, step, lower, upper); positive quantities are searched on a log scale
PARAMETERS = {     # starting values: optimum of an earlier search without the burst ceiling and with a cruder rate solver
    "refractory_ms": (2.3, 0.2, 1.0, 4.0), "refractory_ln_sd": (0.25, 0.3, 0.05, 1.0),
    "burst_gain_mean": (1.3, 0.3, 0.05, 5.0), "burst_gamma_shape": (0.5, 0.3, 0.15, 5.0),
    "burst_tau_ms": (9.0, 0.3, 1.5, 30.0),
    "adapt_gain_mean": (3.7, 0.3, 0.05, 8.0), "adapt_gamma_shape": (2.8, 0.3, 0.15, 5.0),
    "adapt_tau_ms": (12.5, 0.3, 2.0, 300.0), "adapt_tau_ln_sd": (0.58, 0.3, 0.05, 1.5),
    "scale": (1.2, 0.3, 0.05, 2.0), "ln_sd": (1.1, 0.2, 0.05, 1.5),
    "fast_fraction": (0.9, 0.1, 0.05, 0.98), "fast_tau_s": (0.13, 0.3, 0.03, 2.0), "slow_tau_s": (6.5, 0.4, 2.0, 60.0),
}
NAMES = tuple(PARAMETERS)


def decode(x: np.ndarray) -> dict[str, float]:
    out = {}
    for value, name in zip(x, NAMES):
        start, step, lo, hi = PARAMETERS[name]
        out[name] = float(np.clip(start * math.exp(step * value), lo, hi))
    return out


def unit_features(times: np.ndarray, duration: float) -> list[float]:
    isi = np.diff(times)
    count = lambda w: np.histogram(times, bins=int(duration / w), range=(0.0, duration))[0]  # noqa: E731
    fano = [extract.fano_factor(count(w)) for w in (0.1, 1.0, 5.0)]
    return [extract.local_variation(times), math.log(max(extract.isi_cv(times), 1e-3)), extract.burst_fraction(times),
            *(math.log(max(f, 1e-2)) for f in fano), math.log(1000.0 * max(np.percentile(isi, 2.0), 5e-4))]


def table(trains: list[np.ndarray], duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(rates, features) of units with enough spikes."""
    keep = [t for t in trains if t.size >= RATE_EDGES_HZ[0] * duration]
    return np.array([t.size / duration for t in keep]), np.array([unit_features(t, duration) for t in keep])


def quantile_table(rates: np.ndarray, features: np.ndarray) -> np.ndarray:
    """[rate range, feature, quantile]"""
    return np.stack([np.nanpercentile(features[(rates >= lo) & (rates < hi)], QUANTILES, axis=0).T
                     if np.sum((rates >= lo) & (rates < hi)) >= 5 else np.full((len(FEATURES), len(QUANTILES)), np.nan)
                     for lo, hi in zip(RATE_EDGES_HZ, RATE_EDGES_HZ[1:])])


def real_trains() -> list[np.ndarray]:
    units = np.load(extract.EXTRACT_DIR / "window_units_calibration.npz", allow_pickle=True)
    if set(units["split"].tolist()) != {"calibration"}:
        raise ValueError("only calibration units may be used")
    out = []
    for pid in sorted(set(units["pid"].tolist())):
        t, c = np.load(RAW / pid / "window_spikes_times.npy"), np.load(RAW / pid / "window_spikes_clusters.npy")
        inside = (t >= WINDOW_START_S) & (t < WINDOW_START_S + WINDOW_S)
        t, c = t[inside] - WINDOW_START_S, c[inside]
        out += [np.sort(t[c == k]) for k in units["cluster_id"][units["pid"] == pid]]
    return out


def _ou(rng: np.random.Generator, n: int, m: int, tau_s: float) -> np.ndarray:
    phi = math.exp(-GRID_S / tau_s)
    noise = rng.standard_normal((n, m)) * math.sqrt(1.0 - phi * phi)
    noise[0] /= math.sqrt(1.0 - phi * phi)
    return lfilter([1.0], [1.0, -phi], noise, axis=0)


def _draw(p: dict[str, float], rates_hz: np.ndarray, narrow: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Per-unit history columns and private drive for one parameter vector."""
    m, rng = narrow.size, np.random.default_rng([seed, 0])
    halve = np.where(narrow, 0.5, 1.0)                              # population.NARROW_GAIN_FACTOR
    refractory = np.clip(p["refractory_ms"] * np.exp(p["refractory_ln_sd"] * rng.standard_normal(m)), *REFRACTORY_CLIP_MS)
    burst = halve * rng.gamma(p["burst_gamma_shape"], p["burst_gain_mean"] / p["burst_gamma_shape"], m)
    adapt = halve * rng.gamma(p["adapt_gamma_shape"], p["adapt_gain_mean"] / p["adapt_gamma_shape"], m)
    burst_tau = p["burst_tau_ms"] * np.exp(0.2 * rng.standard_normal(m))
    burst = np.minimum(burst, burst_gain_ceiling(rates_hz, burst_tau, BURST_OFFSPRING_MAX))
    adapt_tau = p["adapt_tau_ms"] * np.exp(p["adapt_tau_ln_sd"] * rng.standard_normal(m))
    scale = np.minimum(p["scale"] * np.exp(p["ln_sd"] * rng.standard_normal(m)), SCALE_MAX)
    n_grid = int(round(WINDOW_S / GRID_S)) + 1
    drive = scale * (math.sqrt(p["fast_fraction"]) * _ou(rng, n_grid, m, p["fast_tau_s"])
                     + math.sqrt(1.0 - p["fast_fraction"]) * _ou(rng, n_grid, m, p["slow_tau_s"]))
    return {"refractory": refractory, "burst": burst, "adapt": adapt, "burst_tau": burst_tau, "adapt_tau": adapt_tau,
            "drive": drive - np.log(np.mean(np.exp(drive), axis=0))}


def simulate(params: list[dict[str, float]], rates_hz: np.ndarray, narrow: np.ndarray,
             seed: int) -> list[list[np.ndarray]]:
    """Spike trains of independent units with the generator's point process and the given target rates.

    One list of trains per parameter vector. Vectors are stepped together because the cost is per time step.
    """
    draws = [_draw(p, rates_hz, narrow, seed) for p in params]
    unit_columns = {k: np.concatenate([d[k] for d in draws], axis=-1) for k in draws[0]}
    drive, rates = unit_columns["drive"], np.tile(rates_hz, len(params))
    m, ratio = rates.size, int(round(GRID_S / STEP_S))

    def run(log_mu: np.ndarray, start_grid: int, seconds: float, stream: int) -> tuple[np.ndarray, np.ndarray]:
        pop = _Population(log_mu, unit_columns["burst"], np.exp(-STEP_S / (unit_columns["burst_tau"] / 1e3)),
                          unit_columns["adapt"], np.exp(-STEP_S / (unit_columns["adapt_tau"] / 1e3)),
                          (np.ceil(unit_columns["refractory"] / 1e3 / STEP_S - 1e-9) + 1).astype(np.int64), None, 0.0)
        block = lambda b0, length: np.repeat(  # noqa: E731
            drive[start_grid + b0 // ratio: start_grid + (b0 + length) // ratio + 1], ratio, axis=0)[:length]
        step, unit, jitter = _simulate(pop, STEP_S, int(round(seconds / STEP_S)), block,
                                       lambda k: np.random.default_rng([seed, stream, k]))
        return (step + jitter) * STEP_S, unit

    table_like = {"burst_gain": unit_columns["burst"], "burst_tau_ms": unit_columns["burst_tau"],
                  "adapt_gain": unit_columns["adapt"], "adapt_tau_ms": unit_columns["adapt_tau"],
                  "refractory_ms": unit_columns["refractory"]}
    curve = response_curve(table_like, STEP_S, lambda k: np.random.default_rng([seed, 1, k]))
    log_mu = solve_baseline(rates, drive, curve)
    times, unit = run(log_mu, 0, WINDOW_S, 2)
    order = np.lexsort((times, unit))
    trains = np.split(times[order], np.cumsum(np.bincount(unit, minlength=m))[:-1])
    size = rates_hz.size
    return [trains[k * size: (k + 1) * size] for k in range(len(params))]


def losses(points: np.ndarray, target: np.ndarray, spread: np.ndarray, rates: np.ndarray, narrow: np.ndarray,
           seed: int) -> list[tuple[float, np.ndarray]]:
    out = []
    for x, trains in zip(points, simulate([decode(x) for x in points], rates, narrow, seed)):
        got = quantile_table(*table(trains, WINDOW_S))
        error = np.abs(got - target) / spread[:, :, None]
        penalty = 0.002 * np.sum(np.maximum(np.abs(x) - 3.0, 0.0) ** 2)
        out.append((float(np.nanmean(np.minimum(error, 3.0)) + penalty), got))
    return out


def _loss_job(args: tuple) -> list[float]:
    return [value for value, _ in losses(*args)]


def search(target: np.ndarray, spread: np.ndarray, rates: np.ndarray, narrow: np.ndarray, generations: int,
           population: int, workers: int, seed: int) -> tuple[np.ndarray, list[float]]:
    """Covariance-adapting evolution strategy (rank-mu update). Same random numbers for all members of a generation."""
    rng = np.random.default_rng(seed)
    d = len(NAMES)
    mean, cov, sigma = np.zeros(d), np.eye(d), 0.8
    n_best = population // 2
    weight = np.log(n_best + 0.5) - np.log(np.arange(1, n_best + 1))
    weight /= weight.sum()
    history = []
    with ProcessPoolExecutor(workers) as pool:
        for g in range(generations):
            root = np.linalg.cholesky(cov + 1e-9 * np.eye(d))
            step = rng.standard_normal((population, d)) @ root.T
            points = mean + sigma * step
            jobs = [(part, target, spread, rates, narrow, 1000 + g) for part in np.array_split(points, workers)]
            values = np.concatenate(list(pool.map(_loss_job, jobs)))
            best = np.argsort(values)[:n_best]
            mean = mean + sigma * weight @ step[best]
            cov = 0.8 * cov + 0.2 * (step[best].T * weight) @ step[best]
            sigma *= 0.95
            history.append(float(np.median(values[best])))
            if g % 5 == 0:
                print(g, round(history[-1], 4), {k: round(v, 3) for k, v in decode(mean).items()}, flush=True)
    return mean, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=16)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.time()
    rates, features = table(real_trains(), WINDOW_S)
    target = quantile_table(rates, features)
    spread = target[:, :, 4] - target[:, :, 0]
    spread = np.maximum(spread, 0.05)
    rng = np.random.default_rng(7)
    chosen = np.concatenate([rng.choice(np.flatnonzero((rates >= lo) & (rates < hi)), N_UNITS // 3)
                             for lo, hi in zip(RATE_EDGES_HZ, RATE_EDGES_HZ[1:])])
    unit_rates = rates[chosen]
    narrow = rng.random(chosen.size) < 0.25
    x, history = search(target, spread, unit_rates, narrow, args.generations, args.population, args.workers, 11)
    checks = [losses(x[None], target, spread, unit_rates, narrow, s)[0] for s in (1, 2, 3)]
    half = rng.permutation(rates.size)
    floor = [np.nanmean(np.minimum(np.abs(quantile_table(rates[h], features[h]) - target) / spread[:, :, None], 3.0))
             for h in (half[::2], half[1::2])]
    out: dict[str, Any] = {
        "version": "history-fit-1", "command": "python -m simfactory.calibrate.history_fit", "split": "calibration",
        "n_real_units": int(rates.size), "window_s": WINDOW_S, "rate_edges_hz": RATE_EDGES_HZ, "quantiles": QUANTILES,
        "features": FEATURES, "parameters": {**decode(x), "burst_offspring_max": BURST_OFFSPRING_MAX}, "search_seed": 11, "loss_history": history,
        "loss_fresh_seeds": [c[0] for c in checks], "loss_start": losses(np.zeros((1, len(NAMES))), target, spread,
                                                                        unit_rates, narrow, 1)[0][0],
        "loss_real_half_vs_all": [float(f) for f in floor], "target": target.tolist(),
        "achieved": np.nanmean([c[1] for c in checks], axis=0).tolist(), "runtime_s": round(time.time() - started, 1)}
    OUT_PATH.write_text(json.dumps(out, indent=1) + "\n")
    print({k: out[k] for k in ("parameters", "loss_start", "loss_fresh_seeds", "loss_real_half_vs_all", "runtime_s")})
    for r in range(3):
        for f, name in enumerate(FEATURES):
            print(RATE_EDGES_HZ[r], name, np.round(target[r, f], 2), np.round(out["achieved"][r][f], 2))


if __name__ == "__main__":
    main()
