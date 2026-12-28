"""Aggregate the per-insertion results into reports/simfactory/dynamics.json, dynamics.md and dynamics_priors.json."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from simfactory.dynamics import compare as C
from simfactory.dynamics import data as D

LADDER = ("M1", "M2", "M3", "M4", "M4b")
HIST_MODELS = ("M4_hist", "M4b_hist")
NOT_ESTIMATED = (
    "arousal_tau_s", "osc_hz", "osc_bandwidth_hz", "osc_loading_sd", "lick_gain_sd", "arousal_gain_sd",
    "movement_lag_s_mean", "movement_lag_s_sd", "stim_ipsi_gain (not in REGION_KEYS)",
    "per-region rate, amplitude, narrow_fraction and units_per_mm keys (not dynamics)",
)
# Recommendation text is written from the numbers in dynamics.json; see RECOMMENDATION below.
RECOMMENDATION: list[str] = [
    "**Which model should drive `dynamics.mode`.** The evidence does not support `region_ar1` (M3) or a region-specific "
    "latent. M3 is below M2 on 4 of 6 validation insertions, and its region time constant sits at the prior bound. "
    "The simulator's `task_glm` (M4b) improves on M4 on only 4 of 6 insertions (+0.011 bits/spike), so it is weak "
    "evidence, not a clear win. The most consistent gain is a shared 2-factor latent on the M4 covariates "
    "(M5_k2): it beats M4 on 6 of 6 and M4b on 5 of 6, and k = 5 and 10 do not help on average. Recommendation: "
    "keep `task_glm` as the mode that carries covariates plus a latent, but replace its region factors with a shared "
    "two-factor AR(1) latent. Until that is implemented, `task_glm` should be read as M4b, which the data only weakly "
    "support.",
    "",
    "**What is still wrong.** (1) Spike-history models (M4_hist, M4b_hist) are good one-step predictors but unstable "
    "generators: about 18-21% of simulated unit-bins hit the rate cap, so they must not drive the factory until the "
    "history gain is constrained. (2) At 20 ms the sub-bin structure is absent: synthetic ISI CV and 100 ms Fano factor are the "
    "worst-matched statistics for every model (Wasserstein/IQR 0.4-0.8), and burst fraction is only partly matched. "
    "(3) The latent models have population-rate autocorrelation times of 2-5 s (M2-M5_k10) against 0.27 s in the real "
    "data; M1 and M4 without a latent give 0.4-0.6 s. The fitted global time constant (about 11 s) suggests the factor "
    "timescale is too slow. (4) The region time constant (about 17 s, at the 20 s prior bound in all insertions) is not "
    "identified, so the region-factor prior should not be copied into the simulator as a measured value. "
    "(5) Arousal, oscillation, lick and movement-lag structure are not modelled.",
    "",
    "**Is a more complex model justified?** Not on these data. k = 2 is the only rank that helps on average, and the gain "
    "over M4 is 0.026 bits/spike (paired SD of the difference 0.015; 6 of 6 insertions). Going from k = 2 to 5 or 10 "
    "does not help (k = 10 is lower than k = 2 on the validation mean). A switching LDS or an LFADS/RNN sequence model "
    "is worth testing only because the population-timescale requirement (item 3 above) is unmet; it is **NOT EVALUATED** "
    "here (no PyTorch, and the simpler latent has not been fixed yet).",
]


def _pairs() -> list[tuple[str, str]]:
    return [("M1", "M2"), ("M2", "M3"), ("M3", "M4"), ("M4", "M4b"), ("M4b", "M5sel")]


def _val(results: list[dict[str, Any]], name: str) -> np.ndarray:
    return np.array([r["models"][name]["bits_per_spike"] for r in results if name in r["models"]], dtype=float)


def _oneval(results: list[dict[str, Any]], name: str) -> np.ndarray:
    return np.array([r["onestep"][name]["bits_per_spike"] for r in results if name in r["onestep"]], dtype=float)


def _summ(x: np.ndarray) -> dict[str, Any]:
    if x.size == 0:
        return {"n": 0}
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if x.size > 1 else None,
            "min": float(np.min(x)), "max": float(np.max(x)), "n": int(x.size),
            "per_insertion": [float(v) for v in x]}


def _k_selection(cal: list[dict[str, Any]]) -> dict[str, Any]:
    means = {f"M5_k{k}": float(np.mean(_val(cal, f"M5_k{k}"))) for k in C.K_VALUES}
    best = max(means, key=lambda n: means[n])
    return {"cal_mean_bits": means, "selected": best, "rule": "argmax of mean calibration co-smoothing bits"}


def build() -> dict[str, Any]:
    hyper = json.loads(C._hyper_path().read_text())
    pairs = D.analysis_pids()
    cal_pairs = [p for p, s in pairs if s == "calibration"]
    val_pairs = [p for p, s in pairs if s == "validation"]
    cal = [json.loads(C._result_path(p).read_text()) for p in cal_pairs]
    val = [json.loads(C._result_path(p).read_text()) for p in val_pairs]
    ksel = _k_selection(cal)
    sel = ksel["selected"]
    names = [*LADDER[:3], "M4", "M4b", sel]
    table: dict[str, Any] = {}
    for n in [*LADDER, "M5_k2", "M5_k5", "M5_k10"]:
        table[n] = {"validation": _summ(_val(val, n)), "calibration": _summ(_val(cal, n))}
    ladder_diffs = []
    seq = ["M1", "M2", "M3", "M4", "M4b", sel]
    extra = [("M4", sel), ("M3", "M4b")]
    for a, b in list(zip(seq, seq[1:])) + extra:
        d = _val(val, b) - _val(val, a)
        ladder_diffs.append({"from": a, "to": b, "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                             "n_improved": int(np.sum(d > 0)), "n": int(d.size),
                             "per_insertion": [float(v) for v in d]})
    hist = {}
    for n in HIST_MODELS:
        hist[n] = {"validation": _summ(_oneval(val, n)), "calibration": _summ(_oneval(cal, n))}
    onestep_vs_nohist = []
    for h, base in (("M4_hist", "M4"), ("M4b_hist", "M4b")):
        d = _oneval(val, h) - _val(val, base)
        onestep_vs_nohist.append({"pair": f"{h} vs {base} (different scoring: one-step vs co-smoothing)",
                                  "mean_diff": float(d.mean()), "n_improved": int(np.sum(d > 0))})
    runtimes: dict[str, list[float]] = {}
    params: dict[str, float] = {}
    for r in cal + val:
        for n, m in r["models"].items():
            runtimes.setdefault(n, []).append(m["runtime_s"])
            params[n] = m["params_per_unit"]
        for n, m in r["onestep"].items():
            runtimes.setdefault(n, []).append(m["runtime_s"])
            params[n] = m["params_per_unit"]
    gen_summary = _generative_summary(val)
    priors_pieces = [r["priors"] for r in cal]
    priors = C.summarise_priors(priors_pieces)
    failure = _failure_modes(cal + val)
    return {
        "version": "dynamics-v1",
        "data": {
            "calibration_insertions": cal_pairs, "validation_insertions": val_pairs,
            "bin_s": D.BIN_S, "block_s": D.BLOCK_S, "test_block_rule": f"block index % {D.TEST_MODULO} == "
                                                                       f"{D.TEST_MODULO - 1}",
            "gap_s": D.GAP_S, "max_units": D.MAX_UNITS, "min_rate_hz": D.MIN_RATE_HZ,
            "window_s": [600.0, 900.0],
            "analysed_time_s": {r["pid"]: r["n_bins"] * D.BIN_S for r in cal + val},
            "units": {r["pid"]: r["n_units"] for r in cal + val},
            "heldout_units": {r["pid"]: r["n_heldout_units"] for r in cal + val},
            "test_bins": {r["pid"]: r["n_test_bins"] for r in cal + val},
        },
        "hyperparameters": {k: hyper[k] for k in ("ridge_task", "ridge_latent", "task_grid_mean_bits",
                                                  "latent_grid_mean_bits", "rule")},
        "k_selection": ksel,
        "cosmoothing_bits_per_spike": table,
        "ladder_paired_differences_validation": ladder_diffs,
        "history_one_step": hist,
        "history_one_step_vs_nohistory": onestep_vs_nohist,
        "generative_checks_validation": gen_summary,
        "compute": {"runtime_s_mean_per_model": {k: float(np.mean(v)) for k, v in runtimes.items()},
                    "runtime_s_total_per_insertion": {r["pid"]: r["runtime_s"] for r in cal + val},
                    "params_per_unit": params,
                    "latent_params_per_insertion": "T x K MAP latent values (not counted per unit)"},
        "failure_modes": failure,
        "priors": priors,
        "not_estimated": list(NOT_ESTIMATED),
        "selected_models": names,
    }


def _generative_summary(val: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"real_reference": {r["pid"]: r["generative"]["real_reference"] for r in val}}
    models = sorted({m for r in val for m in r["generative"]["models"]})
    for m in models:
        per = [r["generative"]["models"][m] for r in val if m in r["generative"]["models"]]
        entry: dict[str, Any] = {"capped_rate_fraction_mean": float(np.mean([p["capped_rate_fraction"] for p in per])),
                                 "rate_hz_median_synth_mean": float(np.mean([p["synth_rate_hz_median"] for p in per])),
                                 "rate_hz_median_real_mean": float(np.mean([p["real_rate_hz_median"] for p in per])),
                                 "metrics": {}}
        for key in ("rate_hz", "isi_cv", "isi_lv", "burst_fraction", "fano_100ms", "fano_1s", "pairwise_correlation"):
            w = [p["per_metric"][key].get("wasserstein_over_real_iqr") for p in per
                 if p["per_metric"][key].get("available")]
            ks = [p["per_metric"][key].get("ks_statistic") for p in per if p["per_metric"][key].get("available")]
            entry["metrics"][key] = {"wasserstein_over_iqr_median": _nan_median(w),
                                     "ks_statistic_median": _nan_median(ks)}
        for key in ("participation_ratio", "population_rate_autocorr_time_s", "wheel_decode_r2"):
            vals = [(p["per_metric"][key]["synth"], p["per_metric"][key]["real"]) for p in per]
            entry["metrics"][key] = {"synth_mean": float(np.mean([v[0] for v in vals])),
                                     "real_mean": float(np.mean([v[1] for v in vals])),
                                     "abs_diff_mean": float(np.mean([abs(v[0] - v[1]) for v in vals]))}
        out[m] = entry
    return out


def _nan_median(x: list[Any]) -> float | None:
    arr = np.array([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return float(np.median(arr)) if arr.size else None


def _failure_modes(results: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("M2", "M3", "M4b", "M5_k2", "M5_k5", "M5_k10"):
        vals = [(r["pid"], r["models"][name]) for r in results if name in r["models"]]
        out[name] = {
            "insertions_negative_bits": [p for p, m in vals if m["bits_per_spike"] < 0],
            "max_abs_latent_loading_product": float(max(m["max_abs_latent_loading_product"] for _, m in vals)),
            "max_phi": float(max(max(m["phi"]) if m["phi"] else 0.0 for _, m in vals)),
            "phi_at_upper_bound_insertions": [p for p, m in vals if m["phi"] and max(m["phi"]) >= 0.9989],
        }
    return out


def _md_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _f(x: float | None, nd: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}"


def render(rep: dict[str, Any]) -> str:
    t = rep["cosmoothing_bits_per_spike"]
    sel = rep["selected_models"][-1]
    lines = ["# Latent-dynamics comparison (Brain Factory, real IBL held-out sessions)", ""]
    lines += ["Status: software analysis. Numbers come from `reports/simfactory/dynamics.json`, written by "
              "`simfactory/dynamics/compare.py` and `report.py`. Validation = 6 insertions, never used for any choice."
              " Calibration = 12 insertions, used for hyperparameters and priors.", ""]
    lines += ["## Scope and deviations", ""]
    lines += [
        "* Windows are 300 s (600-900 s session clock) for all 18 insertions, not 900 s. Each analysed span is the "
        "trial-containing part of the window (about 250 s), so no subsampling was needed.",
        "* Good units: label == 1 and rate >= 0.5 Hz (metrics table, session rate). All fits use every such unit "
        f"(cap {D.MAX_UNITS}, not reached in this selection). One insertion (f142d2c6) has no metrics file; its "
        "label and rate come from `clusters.pqt` (same source as the calibration extractor). Unit ids beyond the "
        "per-cluster arrays are dropped, as the extractor does (one insertion, 00c425fd).",
        "* 20 ms bins. Spike history is therefore a discrete-time Poisson approximation: refractoriness and bursts "
        "shorter than one bin are not represented. Synthetic spike times are jittered uniformly inside each bin; "
        "ISI and burst statistics are compared against real spikes binned and jittered the same way.",
        "* Disclosure: during code development one validation insertion (8ac7e5d5) was run once as a smoke test and its "
        "scores were printed before the calibration selection. The only changes it prompted were generic: the "
        "rate cap in simulation and the line search. No hyperparameter or model choice was made from it.",
        "* Contralateral stimulus side follows the same midline rule as the calibration extractor (reproduced, not "
        "re-derived).",
        "* Held-out design: every 4th 10 s block is held out, with 1 s gaps. Held-out units are the odd-indexed "
        "units of each insertion; the others are held-in.",
        "",
    ]
    lines += ["## Models", ""]
    lines += [
        "All models are Poisson on 20 ms counts with a log link. Shared covariates: drift (intercept + 60 s "
        "Gaussian bumps); task (stimulus L/R, choice, movement onset, feedback kernels on 0-400 ms with 3 "
        "raised-cosine bases each; wheel speed and signed velocity at 0, 100, 200 ms neural lead).",
        "",
        "* **M1** drift only, independent units.",
        "* **M2** M1 + one global AR(1) factor (every unit loads on it).",
        "* **M3** M1 + global + one AR(1) factor per region with >= 3 units (units load on their own region only).",
        "* **M4** task covariates + drift, no latent; with own-spike history (4 log-spaced bumps, 20-500 ms) for "
        "the one-step score only.",
        "* **M4b** M4 + the M3 factors.",
        f"* **M5_k** M4 covariates + k dense AR(1) factors shared by all units (linear dynamical system); k in "
        f"{{2, 5, 10}}; selected k = {rep['k_selection']['selected']}.",
        "",
        "Latent fitting is alternating maximisation of the penalised Poisson likelihood (not EM): (i) per-unit "
        "Newton fits given the latent, (ii) MAP latent path given the coefficients under independent stationary "
        "AR(1) priors (block-tridiagonal Newton, `solve_banded`), (iii) AR coefficient refreshed from the MAP "
        "lag-1 autocorrelation. Three outer iterations. A line search guards every Newton step.",
        "",
    ]
    hp = rep["hyperparameters"]
    lines += ["## Hyperparameters (chosen on calibration only)", ""]
    lines += [f"* Task ridge (M4 co-smoothing, mean bits over 12 calibration insertions): "
              + ", ".join(f"{k}: {_f(v, 4)}" for k, v in hp["task_grid_mean_bits"].items())
              + f". Chosen **{hp['ridge_task']}**.",
              "* Latent loading ridge (M3 and M5_k5 co-smoothing, calibration): "
              + ", ".join(f"{k}: {_f(v, 4)}" for k, v in hp["latent_grid_mean_bits"].items())
              + f". Chosen **{hp['ridge_latent']}**. Smaller ridge produced loadings of 5-8 and held-out "
              "predictions far below the constant rate (see failure modes).",
              f"* History ridge fixed at 10 after one check on a calibration insertion (0.1 gave loadings up to 3.3).",
              f"* M5 rank k: calibration means "
              + ", ".join(f"{k}: {_f(v, 4)}" for k, v in rep["k_selection"]["cal_mean_bits"].items())
              + f". Selected {rep['k_selection']['selected']}.",
              "* The grids were widened once: the first selection put the optimum on the edge of both grids (task 10 of "
              "{0.1, 1, 10}; latent 100 of {10, 30, 100}). The widened grids selected interior values (task 10 of "
              "{0.1, 1, 10, 100}; latent 300 of {10, ..., 1000}), and the results here use those.",
              "* AR time constants are fitted per insertion, not tuned (the fitted values are in the priors).",
              "", ]
    lines += ["## Co-smoothing on the 6 validation insertions", ""]
    lines += ["Bits per held-out spike relative to a constant rate on the same held-out units and bins. Latent "
              "inferred from held-in units only; no held-out spikes used. Mean, SD over insertions, and the "
              "number of insertions where the model is above the constant (negative means worse than constant).", ""]
    rows = []
    for n in ["M1", "M2", "M3", "M4", "M4b", "M5_k2", "M5_k5", "M5_k10"]:
        v = t[n]["validation"]
        neg = sum(1 for x in v["per_insertion"] if x < 0) if v.get("n") else 0
        rows.append([n + (" (selected)" if n == sel else ""), _f(v.get("mean")), _f(v.get("sd")),
                     _f(v.get("min")), _f(v.get("max")), f"{neg}/6"])
    lines += [_md_table(rows, ["model", "mean", "SD", "min", "max", "insertions < 0"]), ""]
    lines += ["Successive ladder differences (validation, paired by insertion):", ""]
    rows = [[f"{d['from']} -> {d['to']}", _f(d["mean_diff"]), _f(d["sd_diff"]), f"{d['n_improved']}/{d['n']}"]
            for d in rep["ladder_paired_differences_validation"]]
    lines += [_md_table(rows, ["step", "mean diff (bits/spike)", "SD diff", "improved"]), ""]
    lines += ["## Spike-history one-step prediction (separate scoring, own past spikes allowed)", ""]
    lines += ["This is a one-step prediction of the held-out units with their own past counts as inputs. It is not "
              "comparable to co-smoothing. The latent is the co-smoothing latent (non-causal over the held-out block).",
              ""]
    rows = []
    for n in ["M4_hist", "M4b_hist"]:
        v = rep["history_one_step"][n]["validation"]
        rows.append([n, _f(v.get("mean")), _f(v.get("sd")), _f(v.get("min")), _f(v.get("max"))])
    lines += [_md_table(rows, ["model", "mean", "SD", "min", "max"]), ""]
    lines += ["## Generative checks (validation, synthetic from each fitted model, same duration and covariates)", ""]
    lines += ["Per metric: median over insertions of Wasserstein / real IQR (lower is better) and median KS statistic. "
              "Real reference for ISI and burst is real spikes binned and jittered the same way as synthetic.", ""]
    g = rep["generative_checks_validation"]
    keys = ["rate_hz", "isi_cv", "burst_fraction", "fano_100ms", "fano_1s", "pairwise_correlation"]
    rows = []
    for n in [m for m in g if m != "real_reference"]:
        ent = g[n]
        row = [n, _f(ent["capped_rate_fraction_mean"], 4)]
        row += [_f(ent["metrics"][k]["wasserstein_over_iqr_median"], 2) for k in keys]
        rows.append(row)
    lines += [_md_table(rows, ["model", "capped-rate frac"] + [f"W/IQR {k}" for k in keys]), ""]
    rows = []
    for n in [m for m in g if m != "real_reference"]:
        m = g[n]["metrics"]
        rows.append([n, _f(m["participation_ratio"]["synth_mean"], 1), _f(m["participation_ratio"]["real_mean"], 1),
                     _f(m["population_rate_autocorr_time_s"]["synth_mean"], 3),
                     _f(m["population_rate_autocorr_time_s"]["real_mean"], 3),
                     _f(m["wheel_decode_r2"]["synth_mean"], 3), _f(m["wheel_decode_r2"]["real_mean"], 3)])
    lines += [_md_table(rows, ["model", "PR synth", "PR real", "pop-rate tau synth (s)", "pop-rate tau real (s)",
                               "wheel R2 synth", "wheel R2 real"]), ""]
    lines += ["Capped-rate fraction: share of unit-bins where the simulated expected count exceeded 4 per bin "
              "(80 spikes/s); a large value means the generator is unstable (runaway), not that the model is right.",
              ""]
    lines += ["## Priors for the simulator (calibration only)", ""]
    pr = rep["priors"]
    rows = []
    for group in ("dynamics", "global"):
        for k, v in pr[group].items():
            rows.append([group, k, _f(v["value"], 4), _f(v["sd_over_insertions"], 4), str(v["n_insertions"])])
    lines += [_md_table(rows, ["section", "key", "mean over calibration insertions", "SD over insertions", "n"]), ""]
    lines += ["Caveats for the simulator: the AR time constants are fitted, and the region one sits at the 20 s bound "
              "in every insertion (the factor is acting as slow drift). Loading and gain SDs are fitted under the "
              "selected ridge penalties; the latent-loading ridge (300) shrinks loadings, most for low-rate units, so "
              "the SDs are biased low by that shrinkage. The split-half covariance removes noise but not shrinkage.", ""]
    lines += ["Gain SDs use split-half covariance (fit on even vs odd 10 s blocks, latent fixed): SD^2 = cov across "
              "units of the two halves, which removes the noise variance of a single split. Mapping to the simulator "
              "is approximate: stimulus gain is the sum of the contralateral kernel bases, and movement gain the sum of "
              "the speed lags. Spike-history gains come from the calibration M4 history fit on 20 ms bins. "
              "Not estimated: " + ", ".join(rep["not_estimated"]) + ".", ""]
    lines += ["## Compute", ""]
    rt = rep["compute"]["runtime_s_mean_per_model"]
    rows = [[k, _f(v, 2)] for k, v in rt.items()]
    lines += [_md_table(rows, ["model (mean fit or hist fit seconds, per insertion)", "s"]), ""]
    tot = rep["compute"]["runtime_s_total_per_insertion"]
    lines += [f"Per-insertion wall time (one worker): mean {_f(float(np.mean(list(tot.values()))), 1)} s, "
              f"max {_f(float(np.max(list(tot.values()))), 1)} s. Parameters per unit: "
              + ", ".join(f"{k} {v:.0f}" for k, v in rep["compute"]["params_per_unit"].items())
              + " (latent MAP values are per insertion, T x K).", ""]
    lines += ["## Failure modes", ""]
    for n, fm in rep["failure_modes"].items():
        lines += [f"* {n}: negative-vs-constant insertions {len(fm['insertions_negative_bits'])}/18; "
                  f"max |loading x latent| {_f(fm['max_abs_latent_loading_product'], 1)}; "
                  f"AR coefficient at the upper bound in {len(fm['phi_at_upper_bound_insertions'])} insertions."]
    lines += [""]
    lines += ["## Uncertainty and reading", ""]
    lines += ["Spread is over the 6 validation insertions. Paired differences are reported with the count of "
              "insertions improved. No p-values are given: 6 insertions cannot support one.", ""]
    lines += ["Paired comparison M4 -> M5_k2 (6 of 6 improved) is the most consistent step in the table; see the ladder "
              "table.", ""]
    if RECOMMENDATION:
        lines += ["## Recommendation", ""] + RECOMMENDATION + [""]
    return "\n".join(lines)


def write_all() -> None:
    rep = build()
    C.REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    C.REPORT_JSON.write_text(json.dumps(rep, indent=1, default=float))
    C.REPORT_MD.write_text(render(rep))
    C.PRIORS_JSON.write_text(json.dumps(_priors_file(rep["priors"]), indent=1, default=float))


def _priors_file(pr: dict[str, Any]) -> dict[str, Any]:
    keep = lambda d: {k: {kk: v[kk] for kk in ("value", "sd_over_insertions", "n_insertions")} for k, v in d.items()}
    return {
        "name": "dynamics-calibration-estimates",
        "status": "estimated from calibration insertions (not a complete priors file: load_priors would reject it)",
        "splits": "calibration only (12 insertions); validation insertions were not used",
        "method": ("alternating penalised Poisson fits (see reports/simfactory/dynamics.md); gain SDs from split-half "
                   "covariance across units; time constants from fitted AR(1) coefficients"),
        "evidence": "inferred",
        "mapping_note": (
            "REGION_KEYS (global block): global_loading_sd, region_loading_sd (SD of loadings on the global and "
            "region factors, log-rate per unit latent), stim_gain_sd, choice_gain_sd, movement_gain_mean/sd (log-rate "
            "per unit normalised speed; the simulator's movement series is not kernel-filtered), burst_gain_mean and "
            "adapt_gain_mean (history coefficients on 20 ms bins, not per-spike log-rate). DYNAMICS_KEYS: "
            "global_tau_s, region_tau_s (fitted AR time constants, seconds), movement_dir_gain_sd (signed speed "
            "gain), reward_gain_sd (feedback gain, correct minus error). Values are in the simulator's log-rate units "
            "only where the mapping is direct; see the approximations above."),
        "global": keep(pr["global"]),
        "dynamics": keep(pr["dynamics"]),
        "not_estimated": list(NOT_ESTIMATED),
    }


if __name__ == "__main__":
    write_all()
