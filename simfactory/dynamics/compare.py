"""Run and compare the latent-dynamics models on real IBL insertions; write the report and the simulator priors.

Stages (each cached per insertion under data/simfactory/dynamics/results/):

* ``select``  calibration insertions only: task ridge (M4) and latent ridge (M3, M5_k5) grids, by co-smoothing bits.
* ``models``  every insertion: M1-M5 (history-free, co-smoothing), M4/M4b with own history (one-step), dense
              k in {2, 5, 10}. Validation insertions also get generative checks. Calibration insertions also get
              split-half priors. The M5 rank k is chosen on calibration after this stage.
* ``report``  aggregate, write reports/simfactory/dynamics.json, dynamics.md and dynamics_priors.json.

Usage (main venv, 2 workers): ``python -m simfactory.dynamics.compare run``  then  ``... compare report``.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from simfactory import stats as S
from simfactory.dynamics import data as D
from simfactory.dynamics import models as M
from simfactory.kinematics import decode_velocity
from simfactory.seeds import SeedTree

REPO = D.REPO
RESULTS_DIR = D.CACHE_DIR / "results"
REPORT_JSON = REPO / "reports" / "simfactory" / "dynamics.json"
REPORT_MD = REPO / "reports" / "simfactory" / "dynamics.md"
PRIORS_JSON = REPO / "reports" / "simfactory" / "dynamics_priors.json"
SEED = 20261227
TASK_GRID = (0.1, 1.0, 10.0, 100.0)
LATENT_GRID = (10.0, 30.0, 100.0, 300.0, 1000.0)
K_VALUES = (2, 5, 10)
NOHIST_ORDER = ["M1", "M2", "M3", "M4", "M4b", "M5_k2", "M5_k5", "M5_k10"]
HIST_ORDER = ["M4_hist", "M4b_hist"]
DECODE_LAGS_S = (0.0, 0.1, 0.2)
DECODE_SHIFTS = 20
SIM_SCALAR_KEYS = ("participation_ratio", "population_rate_autocorr_time_s", "wheel_decode_r2")


def _tree() -> SeedTree:
    return SeedTree(SEED)


def _hyper_path() -> Path:
    return RESULTS_DIR / "hyper.json"


def _result_path(pid: str) -> Path:
    return RESULTS_DIR / f"{pid}.json"


def _fit_pack(fit: M.FitResult) -> dict[str, Any]:
    eta_max = float(np.max(np.abs(fit.loadings @ fit.latent_train.T))) if fit.loadings.shape[1] else 0.0
    return {"runtime_s": round(fit.runtime_s, 3), "params_per_unit": fit.params_per_unit,
            "n_fit_bins": fit.n_fit_bins, "outer_iterations": fit.converged_outer,
            "phi": [float(v) for v in fit.phi], "factor_names": list(fit.factor_names),
            "latent_sd": [float(v) for v in fit.latent_train.std(axis=0)] if fit.latent_train.shape[1] else [],
            "loading_max_abs": float(np.max(np.abs(fit.loadings))) if fit.loadings.size else 0.0,
            "max_abs_latent_loading_product": eta_max}


# ------------------------------------------------------------------ stage: selection (calibration)


def select_one(pid: str) -> dict[str, Any]:
    ins = D.load_insertion(pid)
    ho = np.arange(ins.n_units) % 2 == 1
    out: dict[str, Any] = {"pid": pid, "task": {}, "latent": {}}
    sp = M.specs(K_VALUES)
    for r in TASK_GRID:
        fit = M.fit_model(ins.cov, ins.counts, ins.train, ins.region, ins.cov_names, ins.cov_group, sp["M4"], r)
        out["task"][str(r)] = M.cosmooth(ins.cov, ins.counts, ins.train, ins.test, fit, ins.cov_names, ho)["bits_per_spike"]
    for rl in LATENT_GRID:
        for name in ("M3", "M5_k5"):
            fit = M.fit_model(ins.cov, ins.counts, ins.train, ins.region, ins.cov_names, ins.cov_group, sp[name],
                              1.0, ridge_latent=rl)
            out["latent"][f"{name}|{rl}"] = M.cosmooth(ins.cov, ins.counts, ins.train, ins.test, fit, ins.cov_names,
                                                       ho)["bits_per_spike"]
    return out


def choose_hyper(selections: list[dict[str, Any]]) -> dict[str, float]:
    task = {r: float(np.mean([s["task"][str(r)] for s in selections])) for r in TASK_GRID}
    lat = {rl: float(np.mean([s["latent"][f"{n}|{rl}"] for s in selections for n in ("M3", "M5_k5")]))
           for rl in LATENT_GRID}
    best_task = max(task, key=lambda k: task[k])
    best_lat = max(lat, key=lambda k: lat[k])
    return {"ridge_task": float(best_task), "ridge_latent": float(best_lat),
            "task_grid_mean_bits": {str(k): v for k, v in task.items()},
            "latent_grid_mean_bits": {str(k): v for k, v in lat.items()},
            "rule": "argmax of mean co-smoothing bits/spike over the calibration insertions"}


# ------------------------------------------------------------------ stage: models


def _spike_times_from_counts(counts: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Spread each count uniformly inside its 20 ms bin (same rule for synthetic and binned real spikes)."""
    t_idx, u_idx = np.nonzero(counts)
    reps = counts[t_idx, u_idx]
    bins = np.repeat(t_idx, reps)
    units = np.repeat(u_idx, reps)
    times = (bins + rng.random(bins.size)) * D.BIN_S
    return times, units


def gen_metrics(counts: np.ndarray, times: np.ndarray, ids: np.ndarray, wheel_speed: np.ndarray) -> dict[str, Any]:
    duration = counts.shape[0] * D.BIN_S
    ustat = S.unit_statistics(times, ids, counts.shape[1], duration)
    pop = S.population_statistics(counts, D.BIN_S)
    dec = decode_velocity(counts.astype(np.float64), wheel_speed, D.BIN_S, list(DECODE_LAGS_S),
                          n_shifts=DECODE_SHIFTS, seed=0)
    return {"unit": {k: np.asarray(v, dtype=np.float64) for k, v in ustat.items()},
            "pairwise": np.asarray(pop["pairwise_correlations"], dtype=np.float64),
            "participation_ratio": float(pop["participation_ratio"]),
            "population_rate_autocorr_time_s": float(pop["population_rate_autocorr_time_s"]),
            "wheel_decode_r2": float(dec.get("r2", float("nan")))}


UNIT_METRICS = (("rate_hz", True), ("isi_cv", False), ("isi_lv", False), ("burst_fraction", False),
                ("fano_100ms", False), ("fano_1s", False))


def compare_to_real(synth: dict[str, Any], real: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"per_metric": {}}
    for key, log in UNIT_METRICS:
        out["per_metric"][key] = S.compare_samples(synth["unit"][key], real["unit"][key], log=log)
    out["per_metric"]["pairwise_correlation"] = S.compare_samples(synth["pairwise"], real["pairwise"])
    for key in SIM_SCALAR_KEYS:
        s_val = synth[key]
        r_val = real[key]
        out["per_metric"][key] = {"synth": s_val, "real": r_val,
                                  "abs_diff": float(abs(s_val - r_val)) if np.isfinite(s_val - r_val) else None}
    return out


def _generative(ins: D.Insertion, fits: dict[str, tuple[M.FitResult, M.ModelSpec]], seed_tag: str) -> dict[str, Any]:
    tree = _tree()
    ids_real, times_real = ins.spike_u, ins.spike_t_s
    t_j, u_j = _spike_times_from_counts(ins.counts, tree.rng("spikes", ins.pid, "real_jitter"))
    real_unbinned = gen_metrics(ins.counts, times_real, ids_real, ins.wheel_speed)
    real_jitter = gen_metrics(ins.counts, t_j, u_j, ins.wheel_speed)
    out: dict[str, Any] = {"real_reference": {
        "unbinned_spikes_isi_burst": {k: float(np.nanmedian(v)) for k, v in real_unbinned["unit"].items()
                                      if k in ("isi_cv", "burst_fraction")},
        "binned_jittered_isi_burst": {k: float(np.nanmedian(v)) for k, v in real_jitter["unit"].items()
                                      if k in ("isi_cv", "burst_fraction")},
        "participation_ratio": real_jitter["participation_ratio"],
        "population_rate_autocorr_time_s": real_jitter["population_rate_autocorr_time_s"],
        "wheel_decode_r2": real_jitter["wheel_decode_r2"]}, "models": {}}
    for name, (fit, spec) in fits.items():
        rng = tree.rng("latent", seed_tag, name)
        synth_counts, capped_fraction = M.simulate(fit, ins.cov, ins.cov_names, rng)
        t_s, u_s = _spike_times_from_counts(synth_counts, tree.rng("spikes", seed_tag, name))
        synth = gen_metrics(synth_counts, t_s, u_s, ins.wheel_speed)
        cmp_ = compare_to_real(synth, real_jitter)
        cmp_["capped_rate_fraction"] = float(capped_fraction)
        cmp_["synth_rate_hz_median"] = float(np.nanmedian(synth["unit"]["rate_hz"]))
        cmp_["real_rate_hz_median"] = float(np.nanmedian(real_jitter["unit"]["rate_hz"]))
        out["models"][name] = cmp_
    return out


def run_insertion(pid: str, split: str, hyper: dict[str, float]) -> dict[str, Any]:
    t_start = time.perf_counter()
    ins = D.load_insertion(pid)
    ho = np.arange(ins.n_units) % 2 == 1
    sp = M.specs(K_VALUES)
    res: dict[str, Any] = {"pid": pid, "split": split, "n_units": ins.n_units, "n_bins": ins.n_bins,
                           "n_test_bins": int(ins.test.sum()), "n_train_bins": int(ins.train.sum()),
                           "n_heldout_units": int(ho.sum()), "n_good_units_total": ins.n_good_units_total,
                           "window_s": list(ins.window_s), "models": {}, "onestep": {}, "fits": {}}
    fits: dict[str, tuple[M.FitResult, M.ModelSpec]] = {}
    for name in NOHIST_ORDER:
        spec = sp[name]
        fit = M.fit_model(ins.cov, ins.counts, ins.train, ins.region, ins.cov_names, ins.cov_group, spec,
                          hyper["ridge_task"], ridge_latent=hyper["ridge_latent"])
        cs = M.cosmooth(ins.cov, ins.counts, ins.train, ins.test, fit, ins.cov_names, ho)
        res["models"][name] = {**cs, **_fit_pack(fit), "params_total_per_unit": fit.params_per_unit}
        fits[name] = (fit, spec)
    hist_all = M.history_for_units(ins.counts)
    hist_fits: dict[str, tuple[M.FitResult, M.ModelSpec]] = {}
    for base in ("M4", "M4b"):
        spec_h = M.with_history(sp[base])
        fit = M.fit_model(ins.cov, ins.counts, ins.train, ins.region, ins.cov_names, ins.cov_group, spec_h,
                          hyper["ridge_task"], hist_all=hist_all, ridge_latent=hyper["ridge_latent"])
        os_ = M.onestep_history(ins.cov, ins.counts, ins.train, ins.test, fit, ins.cov_names, ho, hist_all)
        res["onestep"][spec_h.name] = {**os_, **_fit_pack(fit)}
        hist_fits[spec_h.name] = (fit, spec_h)
    if split == "calibration":
        res["priors"] = _priors_pieces(ins, fits, hist_fits, hyper)
    else:
        res["generative"] = _generative(ins, {**fits, **{k: (f, s) for k, (f, s) in hist_fits.items()}}, pid)
    res["runtime_s"] = round(time.perf_counter() - t_start, 2)
    return res


# ------------------------------------------------------------------ priors (calibration only)


def _half_bins(ins: D.Insertion, fit: M.FitResult) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Time halves of the fitting bins (even vs odd blocks), with the matching rows of the latent path."""
    rows = {}
    blocks = ins.block[fit.fit_bins]
    for name, parity in (("A", 0), ("B", 1)):
        sel = np.flatnonzero(blocks % 2 == parity)
        rows[name] = (fit.fit_bins[sel], sel)
    return rows


def _split_half_sd(a: np.ndarray, b: np.ndarray) -> float:
    """SD of the true loadings from two independent time-half estimates: sqrt(cov across units), centred."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    a0, b0 = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    cov = float(np.sum(a0 * b0) / (ok.sum() - 1))
    return math.sqrt(max(cov, 0.0))


def _priors_pieces(ins: D.Insertion, fits: dict[str, tuple[M.FitResult, M.ModelSpec]],
                   hist_fits: dict[str, tuple[M.FitResult, M.ModelSpec]], hyper: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lat = float(hyper["ridge_latent"])
    task = float(hyper["ridge_task"])
    # global factor: time constant and loading SD (M2), region factors (M3)
    fit2, spec2 = fits["M2"]
    out["global_tau_s"] = float(-D.BIN_S / math.log(fit2.phi[0]))
    fit3, spec3 = fits["M3"]
    region_taus = [float(-D.BIN_S / math.log(p)) for p, n in zip(fit3.phi, fit3.factor_names) if n.startswith("region")]
    out["region_tau_s"] = float(np.mean(region_taus)) if region_taus else float("nan")
    out["region_tau_per_factor_s"] = region_taus
    for key, fit, spec, factor_col in (("global_loading_sd", fit2, spec2, 0),
                                        ("region_loading_sd", fit3, spec3, None)):
        halves = _half_bins(ins, fit)
        est = {}
        for h, (bins, rows) in halves.items():
            est[h] = M.refit_fixed_latent(ins.cov, ins.counts, bins, spec, fit.shared_names, ins.cov_names, task,
                                          fit.latent_train[rows], fit.factor_mask, ridge_latent=lat)["loadings"]
        if factor_col is not None:
            a, b = est["A"][:, factor_col], est["B"][:, factor_col]
            out[key] = _split_half_sd(a, b)
        else:
            sds = []
            for j, name in enumerate(fit.factor_names):
                if not name.startswith("region"):
                    continue
                mem = fit.factor_mask[:, j]
                sds.append(_split_half_sd(est["A"][mem, j], est["B"][mem, j]))
            out[key] = float(np.nanmean(sds)) if sds else float("nan")
            out["region_loading_sd_per_factor"] = sds
    # M4 covariate gains (no latent): split-half SD of unit gains, summed over kernel bases
    spec4 = M.specs()["M4"]
    fit4 = M.fit_model(ins.cov, ins.counts, ins.train, ins.region, ins.cov_names, ins.cov_group, spec4, task,
                       ridge_latent=lat)
    halves4 = _half_bins(ins, fit4)
    sums: dict[str, dict[str, np.ndarray]] = {}
    for h, (bins, _) in halves4.items():
        coef = M.refit_fixed_latent(ins.cov, ins.counts, bins, spec4, fit4.shared_names, ins.cov_names, task,
                                    None, None)["shared"]
        names = list(fit4.shared_names)
        contra = "stim_left" if ins.contra_left else "stim_right"
        groups = {
            "stim_contra": [n for n in names if n.startswith(contra + "_k")],
            "choice": [n for n in names if n.startswith("choice_k")],
            "movement_speed": [n for n in names if n.startswith("wheel_speed_lag")],
            "movement_signed": [n for n in names if n.startswith("wheel_vel_lag")],
            "reward": [n for n in names if n.startswith("feedback_k")],
        }
        sums[h] = {g: coef[:, [names.index(n) for n in cols]].sum(axis=1) for g, cols in groups.items() if cols}
    out["gains"] = {}
    for g in sums["A"]:
        out["gains"][g] = {"mean": float(np.mean(0.5 * (sums["A"][g] + sums["B"][g]))),
                           "sd_split_half": _split_half_sd(sums["A"][g], sums["B"][g])}
    # spike history (M4 with history, calibration only): mean coefficient per basis bump
    fh, _ = hist_fits["M4_hist"]
    out["history_coef_mean"] = [float(v) for v in fh.b_hist.mean(axis=0)]
    out["history_centres_s"] = list(D.HISTORY_CENTRES_S)
    return out


def summarise_priors(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    def stat(values: list[float]) -> dict[str, Any]:
        arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
        return {"value": float(arr.mean()) if arr.size else None,
                "sd_over_insertions": float(arr.std(ddof=1)) if arr.size > 1 else None,
                "n_insertions": int(arr.size), "per_insertion": [float(v) for v in arr]}

    dyn = {
        "global_tau_s": stat([p["global_tau_s"] for p in pieces]),
        "region_tau_s": stat([p["region_tau_s"] for p in pieces]),
        "movement_dir_gain_sd": stat([p["gains"]["movement_signed"]["sd_split_half"] for p in pieces
                                      if "movement_signed" in p["gains"]]),
        "reward_gain_sd": stat([p["gains"]["reward"]["sd_split_half"] for p in pieces if "reward" in p["gains"]]),
    }
    glob = {
        "global_loading_sd": stat([p["global_loading_sd"] for p in pieces]),
        "region_loading_sd": stat([p["region_loading_sd"] for p in pieces]),
        "stim_gain_sd": stat([p["gains"]["stim_contra"]["sd_split_half"] for p in pieces if "stim_contra" in p["gains"]]),
        "choice_gain_sd": stat([p["gains"]["choice"]["sd_split_half"] for p in pieces if "choice" in p["gains"]]),
        "movement_gain_mean": stat([p["gains"]["movement_speed"]["mean"] for p in pieces if "movement_speed" in p["gains"]]),
        "movement_gain_sd": stat([p["gains"]["movement_speed"]["sd_split_half"] for p in pieces
                                  if "movement_speed" in p["gains"]]),
        "burst_gain_mean": stat([p["history_coef_mean"][0] for p in pieces]),
        "adapt_gain_mean": stat([-float(np.mean(p["history_coef_mean"][2:])) for p in pieces]),
    }
    return {"dynamics": dyn, "global": glob}


# ------------------------------------------------------------------ run driver


def _worker(args: tuple[str, str, dict[str, float]]) -> str:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    pid, split, hyper = args
    path = _result_path(pid)
    if path.exists():
        return pid
    res = run_insertion(pid, split, hyper)
    path.write_text(json.dumps(res, default=float, indent=1))
    return pid


def _select_worker(pid: str) -> dict[str, Any]:
    return select_one(pid)


def run_all(workers: int = 2) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pairs = D.analysis_pids()
    cal = [p for p, s in pairs if s == "calibration"]
    if not _hyper_path().exists():
        with Pool(workers) as pool:
            selections = pool.map(_select_worker, cal)
        hyper = choose_hyper(selections)
        hyper["selection_by_insertion"] = {s["pid"]: s for s in selections}
        _hyper_path().write_text(json.dumps(hyper, indent=1, default=float))
    hyper_all = json.loads(_hyper_path().read_text())
    hyper = {"ridge_task": hyper_all["ridge_task"], "ridge_latent": hyper_all["ridge_latent"]}
    with Pool(workers) as pool:
        pool.map(_worker, [(p, s, hyper) for p, s in pairs])


def load_results(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [json.loads(_result_path(p).read_text()) for p, _ in pairs]


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "run"
    if cmd == "run":
        run_all()
        print("done")
    elif cmd == "report":
        from simfactory.dynamics import report as R

        R.write_all()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)
