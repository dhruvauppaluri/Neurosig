"""Summary statistics of simulated sessions, computed with the estimators that were applied to the IBL windows.

A direct estimate (for example "correlation of a unit with PC1") is not a simulator parameter ("log-rate loading").
``refine.py`` therefore compares like with like: the same estimator, window length and unit count on both sides.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from simfactory.calibrate import extract
from simfactory.config import FactoryConfig
from simfactory.contracts import Behavior, NeuronTable, VirtualSession
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors

DRIFT_REPORT_DT_S = 2.2           # pykilosort batch length: real drift is sampled about this often
CHOICE_WINDOW_S, STIM_WINDOW_S = 0.3, 0.5
UNIT_KEYS = ("rate_hz", "isi_cv", "lv", "burst_frac", "burst_gain", "refr_ms", "fano100", "fano1s",
             "loading_global", "loading_region", "glm_move", "glm_stim", "glm_choice")
SESSION_KEYS = ("pc1_var_fraction", "tau_global_s", "pair_corr_mean", "pair_corr_median", "drift_rms_um",
                "wheel_peak_speed_rad_s_median", "wheel_movement_duration_s_median")


def _boxcar(centres: np.ndarray, starts: np.ndarray, width_s: float, weights: np.ndarray) -> np.ndarray:
    out = np.zeros(centres.size)
    for start, weight in zip(starts, weights):
        lo, hi = np.searchsorted(centres, [start, start + width_s])
        out[lo:hi] += weight
    return out


def _design(behavior: Behavior, neurons: NeuronTable, centres: np.ndarray) -> np.ndarray:
    """The GLM-lite design of extract.py, built from simulated behaviour."""
    trials = behavior.trials
    wheel_t, wheel_speed = behavior.series.t_s, behavior.series.values["wheel_velocity_rad_s"]
    contra_sign = -1.0 if neurons.ccf_um[:, 2].mean() > extract.MIDLINE_CCF_UM else 1.0
    on, first = trials["stim_on_s"], trials["first_move_s"]
    contra = np.isfinite(on) & (trials["side"] == contra_sign) & (trials["contrast"] > 0)
    moved = np.isfinite(first) & np.isin(trials["choice"], (-1.0, 1.0))
    p99 = max(float(np.percentile(np.abs(wheel_speed), 99)), 1e-9)
    speed = np.interp(centres, wheel_t, np.abs(wheel_speed) / p99)
    stim = _boxcar(centres, on[contra], STIM_WINDOW_S, np.ones(int(contra.sum()))) > 0
    choice = _boxcar(centres, first[moved], CHOICE_WINDOW_S, trials["choice"][moved])
    return np.column_stack([np.ones(centres.size), speed, stim, choice]).astype(float)


def session_statistics(session: VirtualSession, n_units: int, rng: np.random.Generator) -> dict[str, Any]:
    """Unit arrays and session scalars for ``n_units`` randomly chosen neurons."""
    duration = float(session.config.duration_s)
    chosen = np.sort(rng.permutation(len(session.neurons))[:n_units])
    order = np.argsort(session.spikes.neuron_id, kind="stable")
    ids, times = session.spikes.neuron_id[order], session.spikes.times_s[order]
    trains = [np.sort(times[slice(*np.searchsorted(ids, [i, i + 1]))]) for i in chosen]
    regions = np.array([session.neurons.region[i] for i in chosen], dtype=object)
    units, scalars = train_statistics(trains, regions, session.neurons, session.behavior, duration)
    series = session.behavior.series
    bouts = extract.wheel_bouts(series.values["wheel_velocity_rad_s"], series.t_s)
    step = max(1, int(round(DRIFT_REPORT_DT_S / float(np.median(np.diff(session.drift.t_s))))))
    scalars["drift_rms_um"] = extract.drift_rms_um(session.drift.displacement_um[::step], session.drift.t_s[::step])
    scalars["wheel_peak_speed_rad_s_median"] = float(np.median([b[2] for b in bouts])) if bouts else float("nan")
    scalars["wheel_movement_duration_s_median"] = \
        float(np.median([b[1] - b[0] for b in bouts])) if bouts else float("nan")
    return {"units": units, "session": scalars, "regions": regions}


def train_statistics(trains: list[np.ndarray], regions: np.ndarray, neurons: NeuronTable, behavior: Behavior,
                     duration: float) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Everything that needs only spike trains and behaviour: per-unit arrays and population scalars."""
    n_bins = int(round(duration / extract.BIN_S))
    counts = np.column_stack([extract.bin_counts(t, 0.0, duration, extract.BIN_S)[:n_bins] for t in trains])
    units: dict[str, np.ndarray] = {
        "rate_hz": np.array([t.size / duration for t in trains]),
        "isi_cv": np.array([extract.isi_cv(t) for t in trains]),
        "lv": np.array([extract.local_variation(t) for t in trains]),
        "burst_frac": np.array([extract.burst_fraction(t) for t in trains]),
        "burst_gain": np.array([extract.burst_gain_log(t, duration) for t in trains]),
        "refr_ms": np.array([extract.refractory_estimate_ms(t) for t in trains]),
        "fano100": np.array([extract.fano_factor(c) for c in counts.T]),
        "fano1s": np.array([extract.fano_factor(c) for c in
                            counts[: n_bins // 10 * 10].reshape(-1, 10, len(trains)).sum(axis=1).T]),
    }
    loading_global, loading_region, scalars = extract.population_block(counts, regions)
    units["loading_global"], units["loading_region"] = loading_global, loading_region

    centres = (np.arange(n_bins) + 0.5) * extract.BIN_S
    coef = extract.glm_lite_gains(counts, _design(behavior, neurons, centres))
    units["glm_move"], units["glm_stim"], units["glm_choice"] = coef[1], coef[2], coef[3]
    return units, scalars


def _one(args: tuple[str, int, float, int]) -> dict[str, Any]:
    priors_path, seed, duration_s, n_units = args
    config = FactoryConfig(duration_s=duration_s, priors=priors_path).with_updates(
        {"population.max_neurons": n_units, "population.neurons_per_mm": 60.0, "recording.hash_scale": 0.0,
             "population.multiunit_scale": 0.0})
    session = generate_session(config, seed, priors=load_priors(priors_path))
    return session_statistics(session, n_units, np.random.default_rng(seed))


def simulate_statistics(priors_path: str, seeds: list[int], n_units: list[int], duration_s: float = 300.0,
                        workers: int = 4) -> dict[str, Any]:
    """Pooled unit arrays and per-session scalars. ``n_units`` follows the real insertions, cycled over seeds.

    ``neurons_per_mm`` is fixed because unit count is matched by subsampling; density is compared separately.
    """
    jobs = [(priors_path, seed, duration_s, int(n_units[k % len(n_units)])) for k, seed in enumerate(seeds)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_one, jobs))
    return {"units": {k: np.concatenate([p["units"][k] for p in parts]) for k in UNIT_KEYS},
            "session": {k: np.array([p["session"][k] for p in parts], dtype=float) for k in SESSION_KEYS},
            "tau_region_s": np.array([t for p in parts for t in p["session"]["tau_region_s"]], dtype=float),
            "seeds": list(seeds)}
