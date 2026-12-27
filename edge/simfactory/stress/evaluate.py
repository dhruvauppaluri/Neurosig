"""Score one generated session with the frozen detector, localizer, and ridge decoder."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.dynamics.binning import bin_trains, train_test_split
from edge.simfactory.dynamics.metrics import ridge_decode
from edge.simfactory.session import GeneratedSession
from edge.simfactory.smoke import (
    choose_spike_free_null_samples,
    run_detector_smoke,
    run_localizer_smoke,
    snippet_window_contains_spike,
)
from edge.simfactory.stress.controls import overlap_fraction_1ms
from edge.simfactory.stress.sweeps import BIN_S, DECODE_TARGET, TRAIN_FRAC


def _decode_target(session: GeneratedSession, target_name: str) -> np.ndarray | None:
    series = session.latent.behavior.get(target_name)
    if series is None:
        return None
    return np.asarray(series, dtype=np.float64)


def run_ridge_decode(session: GeneratedSession, target_name: str = DECODE_TARGET) -> dict[str, Any]:
    """Factory ridge decode of synthetic spikes onto a generated behavior target."""
    trains = [
        np.asarray(session.spikes.times_s[session.spikes.neuron_ids == neuron.neuron_id], dtype=np.float64)
        for neuron in session.neurons
    ]
    duration_s = float(session.config.duration_s)
    counts = bin_trains(trains, duration_s, BIN_S)
    train_end, n_time = train_test_split(counts.shape[1], TRAIN_FRAC)
    target_series = _decode_target(session, target_name)
    if target_series is None:
        return {
            "decoder": "edge.simfactory.dynamics.metrics.ridge_decode",
            "target": target_name,
            "r2": None,
            "reason": f"generated behavior has no {target_name}",
        }
    grid = (np.arange(counts.shape[1], dtype=np.float64) + 0.5) * BIN_S
    target = np.interp(grid, session.latent.t_s, target_series)
    result = ridge_decode(counts, target[: counts.shape[1]], train_end)
    result.update(
        {
            "decoder": "edge.simfactory.dynamics.metrics.ridge_decode",
            "target": target_name,
            "bin_s": BIN_S,
            "train_frac": TRAIN_FRAC,
            "n_units": int(counts.shape[0]),
            "n_bins": int(n_time),
            "note": (
                "Decode uses synthetic spikes and the generated behavior target. "
                "This is simulator-dependent and is not a real-data decode score."
            ),
        }
    )
    return result


def _null_windows_are_spike_free(session: GeneratedSession, localizer: dict[str, Any]) -> dict[str, Any]:
    truth = np.asarray(session.spikes.samples, dtype=np.int64)
    rows = localizer.get("null_events_baseline_subtracted") or []
    contaminated = []
    for row in rows:
        t_sample = int(row["t_sample"])
        if snippet_window_contains_spike(truth, t_sample, sample_rate_hz=session.sample_rate_hz):
            contaminated.append(t_sample)
    isolated_samples = [int(row["t_sample"]) for row in localizer.get("events_baseline_subtracted") or []]
    recomputed = choose_spike_free_null_samples(session, isolated_samples)
    return {
        "n_null_windows": len(rows),
        "n_null_windows_with_ground_truth_spike": len(contaminated),
        "contaminated_null_samples": contaminated,
        "null_windows_spike_free": len(contaminated) == 0,
        "recomputed_null_count": len(recomputed),
        "snippet_window": "[t - 1.0 ms, t + 1.5 ms)",
    }


def _failure_examples(
    detector: dict[str, Any],
    localizer: dict[str, Any],
    decoder: dict[str, Any],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    resolvable = detector["metrics_vs_resolvable_ground_truth"]
    if float(resolvable["f1"]) < 0.40:
        examples.append(
            {
                "subsystem": "detector",
                "kind": "low_f1_vs_resolvable_ground_truth",
                "f1": float(resolvable["f1"]),
                "false_positives": int(resolvable["false_positives"]),
                "false_negatives": int(resolvable["false_negatives"]),
            }
        )
    loc_err = localizer.get("baseline_subtracted_median_error_um")
    if loc_err is not None and float(loc_err) > 40.0:
        examples.append(
            {
                "subsystem": "localization",
                "kind": "high_median_error_vs_simulator_ground_truth",
                "baseline_subtracted_median_error_um": float(loc_err),
            }
        )
    unavailable = [
        row
        for row in localizer.get("events_baseline_subtracted") or []
        if not row.get("available")
    ]
    if unavailable:
        examples.append(
            {
                "subsystem": "localization",
                "kind": "unavailable_estimates",
                "n_unavailable": len(unavailable),
                "first_t_sample": int(unavailable[0]["t_sample"]),
            }
        )
    if decoder.get("r2") is None:
        examples.append(
            {
                "subsystem": "decoder",
                "kind": "decode_unavailable",
                "reason": decoder.get("reason"),
                "target": decoder.get("target"),
            }
        )
    elif float(decoder["r2"]) < 0.0:
        examples.append(
            {
                "subsystem": "decoder",
                "kind": "negative_held_out_r2",
                "r2": float(decoder["r2"]),
                "target": decoder.get("target"),
            }
        )
    return examples


def score_session(session: GeneratedSession) -> dict[str, Any]:
    detector = run_detector_smoke(session)
    localizer = run_localizer_smoke(session)
    decoder = run_ridge_decode(session, DECODE_TARGET)
    paw = None
    if "paw_speed" in session.latent.behavior:
        paw = run_ridge_decode(session, "paw_speed")
    null_check = _null_windows_are_spike_free(session, localizer)
    resolvable = detector["metrics_vs_resolvable_ground_truth"]
    all_spikes = detector["metrics_vs_all_ground_truth"]
    return {
        "n_spikes": int(session.spikes.times_s.size),
        "n_resolvable_spikes": int(np.count_nonzero(session.resolvable_mask())),
        "n_neurons": len(session.neurons),
        "n_background_units": int(sum(neuron.is_background for neuron in session.neurons)),
        "overlap_fraction_1ms": overlap_fraction_1ms(session.spikes, session.sample_rate_hz),
        "n_dead_channels": int(np.count_nonzero(session.channels.dead)),
        "n_noisy_channels": int(np.count_nonzero(session.channels.noisy)),
        "drift_min_um": float(np.min(session.drift_um)),
        "drift_max_um": float(np.max(session.drift_um)),
        "ground_truth_checksum": session.ground_truth_checksum(),
        "trace_checksum": session.trace_checksum(),
        "neuron_ids": [int(neuron.neuron_id) for neuron in session.neurons],
        "neuron_xyz_um": [list(neuron.xyz_um) for neuron in session.neurons],
        "waveform_classes": [neuron.waveform_class for neuron in session.neurons],
        "detector": {
            "name": detector["detector"],
            "config": detector["detector_config"],
            "f1_vs_resolvable_ground_truth": float(resolvable["f1"]),
            "precision_vs_resolvable_ground_truth": float(resolvable["precision"]),
            "recall_vs_resolvable_ground_truth": float(resolvable["recall"]),
            "f1_vs_all_ground_truth": float(all_spikes["f1"]),
            "n_detections": int(detector["n_detections"]),
            "n_resolvable_truth": int(detector["n_resolvable_truth"]),
            "n_all_truth": int(detector["n_all_truth"]),
            "score_used_for_breaking_point": "f1_vs_resolvable_ground_truth",
            "note": detector["note"],
        },
        "localization": {
            "method": localizer["method"],
            "n_isolated_events": int(localizer["n_isolated_events"]),
            "raw_median_error_um": localizer["raw_median_error_um"],
            "baseline_subtracted_median_error_um": localizer["baseline_subtracted_median_error_um"],
            "baseline_subtraction": True,
            "null_raw_n": int(localizer["null_raw_n"]),
            "null_baseline_subtracted_n": int(localizer["null_baseline_subtracted_n"]),
            "null_baseline_subtracted_spread_um": localizer["null_baseline_subtracted_spread_um"],
            "null_check": null_check,
            "note": (
                "Localization error is against simulator ground truth only. "
                "This is not real-data localization accuracy."
            ),
        },
        "decoder": decoder,
        "decoder_paw_speed": paw,
        "failure_examples": _failure_examples(detector, localizer, decoder),
        "honesty": {
            "synthetic_results": "simulator-dependent",
            "localization": "error against simulator ground truth only",
        },
    }
