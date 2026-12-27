"""Fit kinematics on calibration sessions and compare validation structure."""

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
from edge.simfactory.dynamics.binning import bin_trains, train_test_split
from edge.simfactory.dynamics.metrics import ridge_decode, summarize_metric_list
from edge.simfactory.generate import generate_session
from edge.simfactory.geometry import factory_probe
from edge.simfactory.kinematics import KINEMATICS_VERSION
from edge.simfactory.kinematics.cache import (
    ROOT,
    assert_not_locked,
    iter_split_records,
    load_split_manifest,
    resolve_cache_root,
    resolve_pose_cache,
)
from edge.simfactory.kinematics.fit import fit_mouse_kinematics, summarize_session_kinematics
from edge.simfactory.kinematics.load_mouse import MouseKinematics, load_mouse_kinematics
from edge.simfactory.kinematics.load_nlb import load_area2_bump, load_mc_maze
from edge.simfactory.kinematics.signals import (
    curve_correlation,
    event_aligned_mean,
    lag_seconds,
    phase_means,
)
from edge.simfactory.kinematics.simulate import kinematics_drive, simulate_kinematics
from edge.simfactory.population import sample_neurons
from edge.simfactory.priors import load_priors
from edge.simfactory.seeds import rng_for
from edge.simfactory.spikes import generate_spikes


BIN_S = 0.05
TRAIN_FRAC = 0.70
WINDOW_S = 180.0
PRIORS_PATH = str(ROOT / "edge" / "simfactory" / "fixtures" / "fitted_priors_bf2.json")
GEN_DURATION_S = 24.0
GEN_NEURONS = 24
GEN_SEEDS = (11, 12, 13)


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def _population_rate(trains: list[np.ndarray], duration_s: float, bin_s: float) -> np.ndarray:
    counts = bin_trains(trains, duration_s, bin_s)
    if counts.size == 0:
        return np.zeros(1, dtype=np.float64)
    return np.mean(counts, axis=0) / bin_s


def _structure(
    t_s: np.ndarray,
    pop: np.ndarray,
    velocity: np.ndarray,
    events: np.ndarray,
    *,
    bin_s: float,
) -> dict[str, Any]:
    n = min(t_s.size, pop.size, velocity.size)
    t_s = t_s[:n]
    pop = pop[:n]
    velocity = velocity[:n]
    aligned_vel = event_aligned_mean(t_s, np.abs(velocity), events)
    aligned_pop = event_aligned_mean(t_s, pop, events)
    return {
        "velocity_aligned": aligned_vel,
        "population_aligned": aligned_pop,
        "velocity_phase": phase_means(aligned_vel),
        "population_phase": phase_means(aligned_pop),
        "lag_velocity_to_population": lag_seconds(np.abs(velocity), pop, bin_s),
        "n_events": int(np.asarray(events).size),
    }


def _decode_pair(counts: np.ndarray, target: np.ndarray, train_end: int) -> dict[str, Any]:
    return ridge_decode(counts, target, train_end)


def score_mouse_session(session: MouseKinematics, *, bin_s: float = BIN_S) -> dict[str, Any]:
    counts = bin_trains(session.trains_s, session.duration_s, bin_s)
    n_time = counts.shape[1]
    train_end, _ = train_test_split(n_time, TRAIN_FRAC)
    t_s = session.t_s[:n_time]
    pop = _population_rate(session.trains_s, session.duration_s, bin_s)[:n_time]
    wheel = session.wheel_velocity[:n_time]
    events = session.first_movement_s
    row: dict[str, Any] = {
        "source": session.source,
        "split": session.split,
        "subject_id": session.subject_id,
        "session_id": session.session_id,
        "insertion_id": session.insertion_id,
        "n_units": int(counts.shape[0]),
        "n_bins": int(n_time),
        "available": dict(session.available),
        "units": dict(session.units),
        "notes": session.notes,
        "summary": summarize_session_kinematics(session, bin_s),
        "wheel_decode": _decode_pair(counts, wheel, train_end)
        if session.available.get("wheel")
        else {"r2": None, "reason": "wheel not available"},
        "structure_wheel": _structure(t_s, pop, wheel, events, bin_s=bin_s)
        if session.available.get("wheel") and events.size
        else {"reason": "wheel or movement events missing"},
    }
    if session.paw_speed is not None and session.available.get("paw"):
        paw = session.paw_speed[:n_time]
        row["paw_decode"] = _decode_pair(counts, paw, train_end)
        row["structure_paw"] = _structure(t_s, pop, paw, events, bin_s=bin_s)
    else:
        row["paw_decode"] = {
            "r2": None,
            "reason": session.notes.get("paw", "paw pose not loaded"),
        }
        row["structure_paw"] = {"reason": session.notes.get("paw", "paw pose not loaded")}
    if session.pupil is not None and session.available.get("pupil"):
        row["pupil_decode"] = _decode_pair(counts, session.pupil[:n_time], train_end)
    else:
        row["pupil_decode"] = {
            "r2": None,
            "reason": session.notes.get("pupil", "pupil not loaded"),
        }
    return row


def _load_split(
    manifest: dict[str, Any],
    split: str,
    cache_root: Path,
    pose_root: Path,
) -> tuple[list[MouseKinematics], list[dict[str, Any]]]:
    loaded = []
    failures = []
    for record in iter_split_records(manifest, split, loaded_only=True):
        assert_not_locked(record, manifest)
        try:
            session = load_mouse_kinematics(
                record,
                manifest,
                cache_root,
                pose_root,
                window_s=WINDOW_S,
                behavior_dt=BIN_S,
            )
        except Exception as exc:  # noqa: BLE001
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
        loaded.append(session)
    return loaded, failures


def _generate_kinematics_spikes(fit: dict[str, Any], seed: int) -> dict[str, Any]:
    priors = load_priors(PRIORS_PATH)
    probe = factory_probe(32, "linear32")
    neurons = sample_neurons(
        rng_for(seed + 17),
        probe,
        priors,
        n_neurons=GEN_NEURONS,
        n_background_units=2,
    )
    latent = simulate_kinematics(
        rng_for(seed + 23),
        duration_s=GEN_DURATION_S,
        latent_hz=200.0,
        neurons=neurons,
        table=priors,
        fit=fit,
    )
    spikes = generate_spikes(
        rng_for(seed + 29),
        neurons,
        latent,
        duration_s=GEN_DURATION_S,
        sample_rate_hz=30_000.0,
        drive_fn=kinematics_drive,
    )
    trains = []
    for neuron in neurons:
        mask = spikes.neuron_ids == neuron.neuron_id
        trains.append(np.asarray(spikes.times_s[mask], dtype=np.float64))
    t_s = latent.t_s
    # Resample latent traces onto the 50 ms comparison grid.
    n = max(1, int(np.ceil(GEN_DURATION_S / BIN_S)))
    grid = (np.arange(n, dtype=np.float64) + 0.5) * BIN_S
    wheel = np.interp(grid, t_s, latent.behavior["wheel_velocity"])
    paw = np.interp(grid, t_s, latent.behavior["paw_speed"])
    pop = _population_rate(trains, GEN_DURATION_S, BIN_S)
    counts = bin_trains(trains, GEN_DURATION_S, BIN_S)
    train_end, n_time = train_test_split(counts.shape[1], TRAIN_FRAC)
    trial_duration = float(fit.get("trial_duration_s", 2.0))
    stim_onset = float(fit.get("stimulus_onset_s", 0.4))
    prep = float(fit.get("prep_duration_s", 0.25))
    move_onset = stim_onset + prep
    n_trials = int(np.floor(GEN_DURATION_S / trial_duration))
    events = np.asarray(
        [i * trial_duration + move_onset for i in range(n_trials)],
        dtype=np.float64,
    )
    pop_n = pop[:n_time]
    return {
        "seed": seed,
        "n_spikes": int(spikes.times_s.size),
        "n_neurons": len(neurons),
        "neuron_ids": [neuron.neuron_id for neuron in neurons],
        "xyz_um": [list(neuron.xyz_um) for neuron in neurons],
        "waveform_classes": [neuron.waveform_class for neuron in neurons],
        "wheel_decode": _decode_pair(counts, wheel[: counts.shape[1]], train_end),
        "paw_decode": _decode_pair(counts, paw[: counts.shape[1]], train_end),
        "structure_wheel": _structure(grid[:n_time], pop_n, wheel[:n_time], events, bin_s=BIN_S),
        "structure_paw": _structure(grid[:n_time], pop_n, paw[:n_time], events, bin_s=BIN_S),
        "behavior_keys": sorted(latent.behavior),
        "trace_label": "synthetic kinematics traces; not measured IBL or Steinmetz recordings",
    }


def _gt_contract(fit: dict[str, Any]) -> dict[str, Any]:
    default_short = generate_session(
        FactoryConfig(duration_s=0.25, n_channels=32, n_neurons=6, n_background_units=2, chunk_samples=512),
        seed=21,
    )
    default_long = generate_session(
        FactoryConfig(duration_s=2.5, n_channels=32, n_neurons=6, n_background_units=2, chunk_samples=512),
        seed=21,
    )
    kin = generate_session(
        FactoryConfig(
            duration_s=2.5,
            n_channels=32,
            n_neurons=6,
            n_background_units=2,
            chunk_samples=512,
            extra={"behavior_model": "kinematics", "kinematics_fit": fit},
        ),
        seed=21,
    )
    return {
        "default_short_ground_truth_checksum": default_short.ground_truth_checksum(),
        "default_short_trace_checksum": default_short.trace_checksum(),
        "default_behavior_model": default_short.provenance.get("behavior_model"),
        "default_behavior_keys": sorted(default_short.latent.behavior),
        "default_long_ground_truth_checksum": default_long.ground_truth_checksum(),
        "kinematics_ground_truth_checksum": kin.ground_truth_checksum(),
        "kinematics_trace_checksum": kin.trace_checksum(),
        "kinematics_behavior_model": kin.provenance.get("behavior_model"),
        "kinematics_behavior_keys": sorted(kin.latent.behavior),
        "same_neuron_ids": [n.neuron_id for n in default_long.neurons] == [n.neuron_id for n in kin.neurons],
        "same_neuron_xyz": [n.xyz_um for n in default_long.neurons] == [n.xyz_um for n in kin.neurons],
        "same_waveforms": [n.waveform_class for n in default_long.neurons]
        == [n.waveform_class for n in kin.neurons],
        "spike_checksum_changed": default_long.ground_truth_checksum() != kin.ground_truth_checksum(),
        "kinematics_has_prep_and_movement": (
            "latent_prep" in kin.latent.behavior and "latent_movement" in kin.latent.behavior
        ),
        "note": (
            "Default checksums are measured on the 0.25 s seed-21 session used against c5a9b7f. "
            "Kinematics spike comparison uses 2.5 s so preparatory and movement phases occur. "
            "Neuron identity, position, and waveform class are sampled before behavior."
        ),
    }


def _compare_structure(real_rows: list[dict[str, Any]], synth_rows: list[dict[str, Any]]) -> dict[str, Any]:
    real_vel = []
    real_pop = []
    synth_vel = []
    synth_pop = []
    real_lag = []
    synth_lag = []
    real_prep = []
    synth_prep = []
    for row in real_rows:
        structure = row.get("structure_wheel") or {}
        if structure.get("velocity_aligned", {}).get("mean") is not None:
            real_vel.append(structure["velocity_aligned"]["mean"])
            real_pop.append(structure["population_aligned"]["mean"])
            real_lag.append(structure["lag_velocity_to_population"]["lag_s"])
            real_prep.append(structure["population_phase"]["prep_over_move"])
    for row in synth_rows:
        structure = row.get("structure_wheel") or {}
        if structure.get("velocity_aligned", {}).get("mean") is not None:
            synth_vel.append(structure["velocity_aligned"]["mean"])
            synth_pop.append(structure["population_aligned"]["mean"])
            synth_lag.append(structure["lag_velocity_to_population"]["lag_s"])
            synth_prep.append(structure["population_phase"]["prep_over_move"])

    def _mean_curve(curves: list[list[float]]) -> list[float] | None:
        if not curves:
            return None
        n = min(len(curve) for curve in curves)
        stacked = np.vstack([np.asarray(curve[:n], dtype=np.float64) for curve in curves])
        return np.nanmean(stacked, axis=0).tolist()

    real_vel_mean = _mean_curve(real_vel)
    synth_vel_mean = _mean_curve(synth_vel)
    real_pop_mean = _mean_curve(real_pop)
    synth_pop_mean = _mean_curve(synth_pop)
    return {
        "real_wheel_velocity_aligned_mean": real_vel_mean,
        "synthetic_wheel_velocity_aligned_mean": synth_vel_mean,
        "real_population_aligned_mean": real_pop_mean,
        "synthetic_population_aligned_mean": synth_pop_mean,
        "velocity_curve_correlation": curve_correlation(real_vel_mean, synth_vel_mean),
        "population_curve_correlation": curve_correlation(real_pop_mean, synth_pop_mean),
        "real_lag_s": summarize_metric_list(real_lag),
        "synthetic_lag_s": summarize_metric_list(synth_lag),
        "real_population_prep_over_move": summarize_metric_list(real_prep),
        "synthetic_population_prep_over_move": summarize_metric_list(synth_prep),
        "note": (
            "Structure comparison uses event-aligned means, preparatory versus "
            "movement phase, and lag. Headline decode R^2 is reported separately."
        ),
    }


def _score_nlb(session, *, bin_s: float = 0.02) -> dict[str, Any]:
    split = session.trials["split"]
    move = session.trials["move_onset_time"]
    target_on = session.trials.get("target_on_time")
    train_mask = split == "train"
    val_mask = split == "val"
    counts = bin_trains(session.trains_s, float(session.t_s[-1] + 0.5 * bin_s), bin_s)
    n_time = min(counts.shape[1], session.hand_speed.size, session.t_s.size)
    counts = counts[:, :n_time]
    speed = session.hand_speed[:n_time]
    t_s = session.t_s[:n_time]
    pop = np.mean(counts, axis=0) / bin_s
    # Fit decode on train-trial bins, score val-trial bins.
    train_bins = np.zeros(n_time, dtype=bool)
    val_bins = np.zeros(n_time, dtype=bool)
    starts = session.trials["start_time"]
    stops = session.trials["stop_time"]
    for i, label in enumerate(split):
        if label not in {"train", "val"}:
            continue
        lo = int(np.searchsorted(t_s, starts[i]))
        hi = int(np.searchsorted(t_s, stops[i]))
        if label == "train":
            train_bins[lo:hi] = True
        else:
            val_bins[lo:hi] = True
    train_end = int(np.count_nonzero(train_bins))
    if train_end < 8 or int(np.count_nonzero(val_bins)) < 8:
        decode = {"r2": None, "reason": "too few train or val bins"}
        decode_acc = {"r2": None, "reason": "too few train or val bins"}
    else:
        x = np.concatenate([counts[:, train_bins], counts[:, val_bins]], axis=1)
        y = np.concatenate([speed[train_bins], speed[val_bins]])
        decode = ridge_decode(x, y, train_end)
        if session.hand_acc is not None:
            y_acc = np.concatenate([session.hand_acc[:n_time][train_bins], session.hand_acc[:n_time][val_bins]])
            decode_acc = ridge_decode(x, y_acc, train_end)
        else:
            decode_acc = {"r2": None, "reason": "hand acceleration not available"}
    val_events = move[val_mask & np.isfinite(move)]
    structure = _structure(t_s, pop, speed, val_events, bin_s=bin_s)
    prep = None
    if target_on is not None:
        delta = move[val_mask] - target_on[val_mask]
        finite = delta[np.isfinite(delta) & (delta > 0)]
        prep = None if finite.size == 0 else float(np.median(finite))
    extra = {}
    if session.force is not None:
        extra["force_decode"] = ridge_decode(
            np.concatenate([counts[:, train_bins], counts[:, val_bins]], axis=1),
            np.concatenate([session.force[:n_time][train_bins], session.force[:n_time][val_bins]]),
            train_end,
        ) if train_end >= 8 else {"r2": None, "reason": "too few bins"}
    if session.joint_vel is not None:
        extra["joint_vel_decode"] = ridge_decode(
            np.concatenate([counts[:, train_bins], counts[:, val_bins]], axis=1),
            np.concatenate(
                [session.joint_vel[:n_time][train_bins], session.joint_vel[:n_time][val_bins]]
            ),
            train_end,
        ) if train_end >= 8 else {"r2": None, "reason": "too few bins"}
    if session.muscle_vel is not None:
        extra["muscle_vel_decode"] = ridge_decode(
            np.concatenate([counts[:, train_bins], counts[:, val_bins]], axis=1),
            np.concatenate(
                [session.muscle_vel[:n_time][train_bins], session.muscle_vel[:n_time][val_bins]]
            ),
            train_end,
        ) if train_end >= 8 else {"r2": None, "reason": "too few bins"}
    return {
        "dataset": session.dataset,
        "path": session.path,
        "species": session.species,
        "subject_id": session.subject_id,
        "modality": session.modality,
        "brain_areas": session.brain_areas,
        "task": session.task,
        "n_units": session.n_units,
        "units": session.units,
        "available": session.available,
        "notes": session.notes,
        "n_train_trials": int(np.sum(train_mask)),
        "n_val_trials": int(np.sum(val_mask)),
        "hand_speed_decode": decode,
        "hand_acc_decode": decode_acc,
        "structure_hand_speed": structure,
        "median_target_on_to_move_s": prep,
        "extra_decodes": extra,
        "mouse_prior_merge": False,
    }


def run_kinematics_comparison(
    *,
    cache_root: Path | None = None,
    pose_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    cache = resolve_cache_root(cache_root)
    pose = resolve_pose_cache(pose_root)
    manifest = load_split_manifest()
    output_dir = Path(output_dir or (ROOT / ".neurosig-bf-4"))
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    calibration, cal_fail = _load_split(manifest, "calibration", cache, pose)
    load_cal_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    fit_payload = fit_mouse_kinematics(calibration, bin_s=BIN_S)
    fit_s = time.perf_counter() - t0
    fit = fit_payload["generator_fit"]

    t0 = time.perf_counter()
    validation, val_fail = _load_split(manifest, "validation", cache, pose)
    load_val_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    val_rows = [score_mouse_session(session) for session in validation]
    score_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    synth_rows = [_generate_kinematics_spikes(fit, seed) for seed in GEN_SEEDS]
    gen_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    gt = _gt_contract(fit)
    gt_s = time.perf_counter() - t0

    ibl_val = [row for row in val_rows if row["source"] == "ibl"]
    stein_val = [row for row in val_rows if row["source"] == "steinmetz"]
    structure = _compare_structure(ibl_val, synth_rows)

    nlb = {}
    nlb_s = 0.0
    t0 = time.perf_counter()
    for name, loader in (("mc_maze", load_mc_maze), ("area2_bump", load_area2_bump)):
        try:
            session = loader()
            nlb[name] = _score_nlb(session)
        except Exception as exc:  # noqa: BLE001
            nlb[name] = {
                "status": "not_run",
                "reason": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    nlb_s = time.perf_counter() - t0

    not_run = []
    for session in [*calibration, *validation]:
        if session.source == "steinmetz" or not session.available.get("paw"):
            not_run.append(
                {
                    "signal": "paw",
                    "split": session.split,
                    "session_id": session.session_id,
                    "reason": session.notes.get("paw", "paw pose not loaded"),
                }
            )
        if not session.available.get("pupil"):
            not_run.append(
                {
                    "signal": "pupil",
                    "split": session.split,
                    "session_id": session.session_id,
                    "reason": session.notes.get("pupil", "pupil not loaded"),
                }
            )

    payload = {
        "kinematics_version": KINEMATICS_VERSION,
        "cache_root": str(cache),
        "pose_root": str(pose),
        "window_s": WINDOW_S,
        "bin_s": BIN_S,
        "locked_test_loaded": False,
        "default_generator_changed": False,
        "n_calibration_sessions_loaded": len(calibration),
        "n_validation_sessions_loaded": len(validation),
        "calibration_failures": cal_fail,
        "validation_failures": val_fail,
        "fit": fit_payload,
        "validation_sessions": val_rows,
        "synthetic_sessions": synth_rows,
        "ground_truth_contract": gt,
        "structure_comparison_ibl_vs_synthetic": structure,
        "aggregate": {
            "ibl_validation_wheel_decode_r2": summarize_metric_list(
                [row["wheel_decode"].get("r2") for row in ibl_val]
            ),
            "ibl_validation_paw_decode_r2": summarize_metric_list(
                [row["paw_decode"].get("r2") for row in ibl_val]
            ),
            "steinmetz_validation_wheel_decode_r2": summarize_metric_list(
                [row["wheel_decode"].get("r2") for row in stein_val]
            ),
            "synthetic_wheel_decode_r2": summarize_metric_list(
                [row["wheel_decode"].get("r2") for row in synth_rows]
            ),
            "synthetic_paw_decode_r2": summarize_metric_list(
                [row["paw_decode"].get("r2") for row in synth_rows]
            ),
        },
        "nlb": nlb,
        "signals_not_run": not_run,
        "compute": {
            "load_calibration_s": load_cal_s,
            "fit_s": fit_s,
            "load_validation_s": load_val_s,
            "score_validation_s": score_s,
            "synthetic_generate_s": gen_s,
            "ground_truth_contract_s": gt_s,
            "nlb_s": nlb_s,
            "total_s": time.perf_counter() - t_all,
            "peak_rss_mb": _peak_rss_mb(),
        },
        "honesty": {
            "fit_split": "calibration",
            "compare_split": "validation",
            "locked_test": "not loaded",
            "default_generator": "unchanged slice-1 placeholder behavior",
            "synthetic_behavior": "generated traces, not measured recordings",
            "monkey": "kept separate from mouse waveform and noise priors",
        },
    }
    out_path = output_dir / "kinematics_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    payload["output_path"] = str(out_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BF-4 kinematics comparison")
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--pose-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / ".neurosig-bf-4")
    args = parser.parse_args(argv)
    payload = run_kinematics_comparison(
        cache_root=args.cache_root,
        pose_root=args.pose_root,
        output_dir=args.out,
    )
    summary = {
        "output_path": payload["output_path"],
        "n_calibration_sessions_loaded": payload["n_calibration_sessions_loaded"],
        "n_validation_sessions_loaded": payload["n_validation_sessions_loaded"],
        "fit": payload["fit"]["generator_fit"],
        "aggregate": payload["aggregate"],
        "structure": {
            key: payload["structure_comparison_ibl_vs_synthetic"][key]
            for key in (
                "velocity_curve_correlation",
                "population_curve_correlation",
                "real_lag_s",
                "synthetic_lag_s",
            )
        },
        "nlb": {
            name: {
                "status": body.get("status", "ran"),
                "hand_speed_decode": body.get("hand_speed_decode"),
                "reason": body.get("reason"),
            }
            for name, body in payload["nlb"].items()
        },
        "compute": payload["compute"],
        "locked_test_loaded": payload["locked_test_loaded"],
        "default_generator_changed": payload["default_generator_changed"],
        "ground_truth_contract": payload["ground_truth_contract"],
        "signals_not_run": payload["signals_not_run"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0
