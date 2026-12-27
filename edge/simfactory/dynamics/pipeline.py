"""Fit latent dynamics on calibration sessions and score validation sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time
import traceback
from typing import Any

import numpy as np

from edge.simfactory.config import FactoryConfig
from edge.simfactory.dynamics import DYNAMICS_VERSION, MODEL_ORDER
from edge.simfactory.dynamics.binning import session_matrices, train_test_split
from edge.simfactory.dynamics.cache import (
    ROOT,
    assert_not_locked,
    iter_split_records,
    load_split_manifest,
    resolve_cache_root,
)
from edge.simfactory.dynamics.load import WINDOW_S, load_spike_session
from edge.simfactory.dynamics.metrics import (
    bits_per_spike,
    isi_summary,
    pairwise_corr_median,
    participation_ratio,
    poisson_loglik,
    rate_calibration,
    ridge_decode,
    summarize_metric_list,
    unit_rates_hz,
)
from edge.simfactory.dynamics.models import (
    counts_to_trains,
    fit_calibration_models,
    predict_model,
    simulate_model_counts,
)
from edge.simfactory.generate import generate_session
from edge.simfactory.smoke import run_detector_smoke, run_localizer_smoke


BIN_S = 0.05
TRAIN_FRAC = 0.70
GEN_NEURON_CAP = 48
PRIORS_PATH = str(ROOT / "edge" / "simfactory" / "fixtures" / "fitted_priors_bf2.json")


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def _phi_to_tau(phi: float, bin_s: float) -> float:
    phi = float(np.clip(phi, 1e-3, 0.999))
    return float(np.clip(-bin_s / np.log(phi), bin_s, 5.0))


def fit_to_generator_dict(fit) -> dict[str, Any]:
    return {
        "independent_tau_s": fit.independent_tau_s,
        "independent_mod_scale": fit.independent_mod_scale,
        "global_tau_s": _phi_to_tau(fit.global_phi, fit.bin_s),
        "region_tau_s": _phi_to_tau(fit.region_phi, fit.bin_s),
        "glm_beta_median": fit.glm_beta_median,
        "gpfa_dim": fit.gpfa_dim,
        "gpfa_phi": fit.gpfa_phi,
    }


def _load_split_sessions(
    manifest: dict[str, Any],
    split: str,
    cache_root: Path,
    *,
    window_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    loaded = []
    failures = []
    for record in iter_split_records(manifest, split, loaded_only=True):
        assert_not_locked(record, manifest)
        t0 = time.perf_counter()
        try:
            session = load_spike_session(
                record,
                manifest,
                cache_root,
                window_s=window_s,
                behavior_dt=BIN_S,
            )
        except Exception as exc:  # noqa: BLE001 - record and continue
            failures.append(
                {
                    "insertion_id": record.get("insertion_id"),
                    "split": split,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        if not session.trains_s:
            failures.append(
                {
                    "insertion_id": session.insertion_id,
                    "split": split,
                    "error": "no kept units in the analysis window",
                }
            )
            continue
        counts, cov = session_matrices(session, BIN_S)
        loaded.append(
            {
                "session": session,
                "counts": counts,
                "covariates": cov,
                "regions": list(session.regions),
                "load_s": time.perf_counter() - t0,
            }
        )
    return loaded, failures


def _null_rates(counts: np.ndarray, train_end: int) -> np.ndarray:
    rates = np.mean(counts[:, :train_end], axis=1) / BIN_S
    out = np.repeat(rates[:, None], counts.shape[1], axis=1)
    return np.clip(out, 1e-6, None)


def _score_session_predictive(
    item: dict[str, Any],
    fit,
    model_names: list[str],
) -> dict[str, Any]:
    counts = item["counts"]
    cov = item["covariates"]
    regions = item["regions"]
    session = item["session"]
    train_end, n_time = train_test_split(counts.shape[1], TRAIN_FRAC)
    held = slice(train_end, n_time)
    null_rates = _null_rates(counts, train_end)
    null_ll = poisson_loglik(counts[:, held], null_rates[:, held], BIN_S)
    real_held_rates = unit_rates_hz(counts[:, held], BIN_S)
    real_corr = pairwise_corr_median(counts[:, held])
    real_dim = participation_ratio(counts[:, held])
    real_isi = isi_summary(session.trains_s)
    wheel = np.asarray(cov["wheel_velocity"], dtype=np.float64)
    real_decode = ridge_decode(counts, wheel, train_end)
    models = {}
    rng = np.random.default_rng(20261226)
    baseline = unit_rates_hz(counts[:, :train_end], BIN_S)
    n_gen = min(GEN_NEURON_CAP, counts.shape[0])
    gen_regions = regions[:n_gen]
    gen_base = baseline[:n_gen]
    cov_gen = {key: np.asarray(values)[:n_time] for key, values in cov.items()}
    for name in model_names:
        t0 = time.perf_counter()
        pred = predict_model(name, counts, regions, cov, train_end, fit)
        ll = poisson_loglik(counts[:, held], pred[:, held], BIN_S)
        pred_rates = np.mean(pred[:, held], axis=1)
        sim_counts = simulate_model_counts(
            name,
            baseline_rates_hz=np.clip(gen_base, 0.05, None),
            regions=gen_regions,
            n_time=n_time,
            fit=fit,
            rng=rng,
            cov=cov_gen,
        )
        sim_trains = counts_to_trains(sim_counts, BIN_S, rng)
        sim_decode = ridge_decode(sim_counts[:n_gen], wheel, train_end)
        models[name] = {
            "heldout_loglik_per_spike": ll["loglik_per_spike"],
            "heldout_loglik_per_bin": ll["loglik_per_bin"],
            "bits_per_spike_vs_homogeneous": bits_per_spike(
                ll["loglik"], null_ll["loglik"], ll["n_spikes"]
            ),
            "n_heldout_spikes": ll["n_spikes"],
            "rate_calibration_heldout_pred": rate_calibration(real_held_rates, pred_rates),
            "generated_rate_calibration": rate_calibration(
                unit_rates_hz(counts[:n_gen], BIN_S),
                unit_rates_hz(sim_counts, BIN_S),
            ),
            "generated_isi": isi_summary(sim_trains),
            "generated_pairwise_corr_median": pairwise_corr_median(sim_counts),
            "generated_participation_ratio": participation_ratio(sim_counts),
            "generated_wheel_decode": sim_decode,
            "predict_and_simulate_s": time.perf_counter() - t0,
        }
    return {
        "source": session.source,
        "subject_id": session.subject_id,
        "insertion_id": session.insertion_id,
        "session_id": session.session_id,
        "n_units": int(counts.shape[0]),
        "n_bins": int(n_time),
        "train_bins": int(train_end),
        "duration_s": session.duration_s,
        "window_t0_s": session.t0_s,
        "behavior_available": session.behavior.available,
        "null_homogeneous": null_ll,
        "real_heldout_pairwise_corr_median": real_corr,
        "real_heldout_participation_ratio": real_dim,
        "real_isi": real_isi,
        "real_wheel_decode": real_decode,
        "models": models,
    }


def _aggregate(rows: list[dict[str, Any]], model_names: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in model_names:
        summary[name] = {
            "heldout_loglik_per_spike": summarize_metric_list(
                [row["models"][name]["heldout_loglik_per_spike"] for row in rows]
            ),
            "bits_per_spike_vs_homogeneous": summarize_metric_list(
                [row["models"][name]["bits_per_spike_vs_homogeneous"] for row in rows]
            ),
            "generated_rate_wasserstein_hz": summarize_metric_list(
                [row["models"][name]["generated_rate_calibration"]["wasserstein_hz"] for row in rows]
            ),
            "generated_median_cv": summarize_metric_list(
                [row["models"][name]["generated_isi"]["median_cv"] for row in rows]
            ),
            "generated_pairwise_corr_median": summarize_metric_list(
                [row["models"][name]["generated_pairwise_corr_median"] for row in rows]
            ),
            "generated_participation_ratio": summarize_metric_list(
                [row["models"][name]["generated_participation_ratio"] for row in rows]
            ),
            "generated_wheel_decode_r2": summarize_metric_list(
                [row["models"][name]["generated_wheel_decode"]["r2"] for row in rows]
            ),
            "predict_and_simulate_s": summarize_metric_list(
                [row["models"][name]["predict_and_simulate_s"] for row in rows]
            ),
        }
    summary["real_validation"] = {
        "pairwise_corr_median": summarize_metric_list(
            [row["real_heldout_pairwise_corr_median"] for row in rows]
        ),
        "participation_ratio": summarize_metric_list(
            [row["real_heldout_participation_ratio"] for row in rows]
        ),
        "median_cv": summarize_metric_list([row["real_isi"]["median_cv"] for row in rows]),
        "wheel_decode_r2": summarize_metric_list([row["real_wheel_decode"]["r2"] for row in rows]),
        "homogeneous_loglik_per_spike": summarize_metric_list(
            [row["null_homogeneous"]["loglik_per_spike"] for row in rows]
        ),
    }
    return summary


def _gpfa_justified(aggregate: dict[str, Any]) -> dict[str, Any]:
    real_corr = aggregate["real_validation"]["pairwise_corr_median"]["median"]
    glm_corr = aggregate["task_movement_glm"]["generated_pairwise_corr_median"]["median"]
    region_corr = aggregate["global_region_ar1"]["generated_pairwise_corr_median"]["median"]
    glm_ll = aggregate["task_movement_glm"]["heldout_loglik_per_spike"]["median"]
    region_ll = aggregate["global_region_ar1"]["heldout_loglik_per_spike"]["median"]
    independent_ll = aggregate["independent_inhomogeneous_poisson"]["heldout_loglik_per_spike"]["median"]
    reasons = []
    justified = False
    if real_corr is not None and glm_corr is not None and abs(real_corr - glm_corr) > 0.02:
        justified = True
        reasons.append(
            "GLM generated pairwise correlations differ from validation correlations by more than 0.02."
        )
    if real_corr is not None and region_corr is not None and abs(real_corr - region_corr) > 0.02:
        justified = True
        reasons.append(
            "Global+region AR(1) generated pairwise correlations differ from validation correlations by more than 0.02."
        )
    if (
        glm_ll is not None
        and independent_ll is not None
        and glm_ll < independent_ll
        and region_ll is not None
        and region_ll < independent_ll
    ):
        justified = True
        reasons.append(
            "Neither the GLM nor the global+region AR(1) beat independent inhomogeneous Poisson on median held-out log-likelihood per spike."
        )
    if not reasons:
        reasons.append(
            "The four required baselines already tracked validation correlation or likelihood well enough that a GPFA-style model was not required."
        )
    return {"justified": justified, "reasons": reasons}


def _downstream_smoke(fit, model_names: list[str]) -> dict[str, Any]:
    results = {}
    gen_fit = fit_to_generator_dict(fit)
    names = ["existing_generator", *model_names]
    for name in names:
        extra = {}
        if name != "existing_generator":
            extra = {"dynamics_model": name, "dynamics_fit": gen_fit}
        config = FactoryConfig(
            duration_s=1.0,
            n_channels=32,
            n_neurons=8,
            n_background_units=2,
            chunk_samples=1024,
            priors_path=PRIORS_PATH,
            extra=extra,
        )
        t0 = time.perf_counter()
        try:
            session = generate_session(config, seed=11)
            detector = run_detector_smoke(session)
            localizer = run_localizer_smoke(session)
            results[name] = {
                "runtime_s": time.perf_counter() - t0,
                "n_spikes": int(session.spikes.times_s.size),
                "n_neurons": len(session.neurons),
                "ground_truth_checksum": session.ground_truth_checksum(),
                "detector": {
                    "n_detections": detector["n_detections"],
                    "metrics_vs_resolvable_ground_truth": detector[
                        "metrics_vs_resolvable_ground_truth"
                    ],
                },
                "localizer": {
                    k: v
                    for k, v in localizer.items()
                    if k
                    not in {
                        "events_baseline_subtracted",
                        "null_events_baseline_subtracted",
                    }
                },
                "note": (
                    "Detector and localizer metrics are against simulator ground truth. "
                    "Localization used the existing AmplitudeLocalizer with baseline subtraction and a spike-free null control."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            results[name] = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    return results


def _learned_model_status() -> dict[str, Any]:
    missing = []
    for name in ("torch", "sklearn"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    return {
        "evaluated": False,
        "reason": (
            "No learned sequence model was evaluated. The calibration environment "
            "has numpy, scipy, h5py, and pyarrow, and does not have torch or "
            "scikit-learn. LFADS, a recurrent state-space model, and a modern "
            "state-space network were not installed."
        ),
        "missing_modules": missing,
    }


def run_dynamics_comparison(
    *,
    cache_root: Path | None = None,
    output_dir: Path | None = None,
    window_s: float = WINDOW_S,
    include_downstream: bool = True,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    cache = resolve_cache_root(cache_root)
    manifest = load_split_manifest()
    output_dir = Path(output_dir or (ROOT / ".neurosig-bf-3"))
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    calibration, cal_fail = _load_split_sessions(
        manifest, "calibration", cache, window_s=window_s
    )
    load_cal_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    fit = fit_calibration_models(calibration, bin_s=BIN_S)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    validation, val_fail = _load_split_sessions(
        manifest, "validation", cache, window_s=window_s
    )
    load_val_s = time.perf_counter() - t0

    model_names = list(MODEL_ORDER)
    t0 = time.perf_counter()
    scored = [_score_session_predictive(item, fit, model_names) for item in validation]
    score_s = time.perf_counter() - t0
    aggregate = _aggregate(scored, model_names)
    gpfa_decision = _gpfa_justified(aggregate)
    gpfa_rows = None
    gpfa_aggregate = None
    gpfa_s = 0.0
    if gpfa_decision["justified"]:
        t0 = time.perf_counter()
        gpfa_rows = [_score_session_predictive(item, fit, ["gpfa_ar1"]) for item in validation]
        gpfa_s = time.perf_counter() - t0
        gpfa_aggregate = _aggregate(
            [
                {
                    **row,
                    "models": {"gpfa_ar1": gpfa_rows[i]["models"]["gpfa_ar1"]},
                }
                for i, row in enumerate(scored)
            ],
            ["gpfa_ar1"],
        )

    downstream = None
    down_s = 0.0
    if include_downstream:
        t0 = time.perf_counter()
        names = list(model_names)
        if gpfa_decision["justified"]:
            names.append("gpfa_ar1")
        downstream = _downstream_smoke(fit, names)
        down_s = time.perf_counter() - t0

    locked_loaded = False
    payload = {
        "dynamics_version": DYNAMICS_VERSION,
        "cache_root": str(cache),
        "window_s": window_s,
        "bin_s": BIN_S,
        "train_frac": TRAIN_FRAC,
        "locked_test_loaded": locked_loaded,
        "n_calibration_sessions_loaded": len(calibration),
        "n_validation_sessions_loaded": len(validation),
        "calibration_failures": cal_fail,
        "validation_failures": val_fail,
        "fit": fit.to_dict(),
        "validation_sessions": scored,
        "aggregate": aggregate,
        "gpfa": {
            "decision": gpfa_decision,
            "aggregate": gpfa_aggregate,
            "sessions": gpfa_rows,
        },
        "learned_sequence_model": _learned_model_status(),
        "downstream": downstream,
        "compute": {
            "load_calibration_s": load_cal_s,
            "fit_s": fit_s,
            "load_validation_s": load_val_s,
            "score_validation_s": score_s,
            "gpfa_s": gpfa_s,
            "downstream_s": down_s,
            "total_s": time.perf_counter() - t_all,
            "peak_rss_mb": _peak_rss_mb(),
        },
        "honesty": {
            "fit_split": "calibration",
            "compare_split": "validation",
            "locked_test": "not loaded",
            "existing_generator": "slice-1 global and region AR(1) generator; not a new result",
            "synthetic_localization": "error against simulator ground truth only",
        },
    }
    out_path = output_dir / "dynamics_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    payload["output_path"] = str(out_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BF-3 latent-dynamics comparison")
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / ".neurosig-bf-3")
    parser.add_argument("--window-s", type=float, default=WINDOW_S)
    parser.add_argument("--skip-downstream", action="store_true")
    args = parser.parse_args(argv)
    payload = run_dynamics_comparison(
        cache_root=args.cache_root,
        output_dir=args.out,
        window_s=args.window_s,
        include_downstream=not args.skip_downstream,
    )
    summary = {
        "output_path": payload["output_path"],
        "n_calibration_sessions_loaded": payload["n_calibration_sessions_loaded"],
        "n_validation_sessions_loaded": payload["n_validation_sessions_loaded"],
        "fit": payload["fit"],
        "aggregate": payload["aggregate"],
        "gpfa": payload["gpfa"]["decision"],
        "learned_sequence_model": payload["learned_sequence_model"],
        "compute": payload["compute"],
        "locked_test_loaded": payload["locked_test_loaded"],
        "calibration_failures": payload["calibration_failures"],
        "validation_failures": payload["validation_failures"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0
