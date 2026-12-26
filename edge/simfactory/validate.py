"""Synthetic-fixture validation. Not a real-data calibration report."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.generate import generate_session
from edge.simfactory.config import FactoryConfig
from edge.simfactory.priors import list_placeholder_priors, placeholder_priors
from edge.simfactory.session import GeneratedSession
from edge.simfactory.smoke import run_detector_smoke, run_localizer_smoke
from edge.simfactory.waveforms import neuron_template


def _isi_stats(times_s: np.ndarray, neuron_ids: np.ndarray) -> dict[str, Any]:
    cvs = []
    isis = []
    for neuron_id in np.unique(neuron_ids):
        train = np.sort(times_s[neuron_ids == neuron_id])
        if train.size < 3:
            continue
        delta = np.diff(train)
        isis.extend(delta.tolist())
        mean = float(np.mean(delta))
        if mean > 0:
            cvs.append(float(np.std(delta) / mean))
    return {
        "n_isi": len(isis),
        "median_isi_s": None if not isis else float(np.median(isis)),
        "median_cv": None if not cvs else float(np.median(cvs)),
    }


def session_fixture_stats(session: GeneratedSession) -> dict[str, Any]:
    rates = []
    duration = session.config.duration_s
    resolvable = [neuron for neuron in session.neurons if not neuron.is_background]
    for neuron in resolvable:
        count = int(np.count_nonzero(session.spikes.neuron_ids == neuron.neuron_id))
        rates.append(count / duration)
    widths = []
    amps = []
    for neuron in resolvable:
        kernel, _ = neuron_template(neuron, session.sample_rate_hz)
        trough = int(np.argmin(kernel))
        half = np.flatnonzero(kernel <= -0.5)
        width_s = (half[-1] - half[0]) / session.sample_rate_hz if half.size else None
        if width_s is not None:
            widths.append(width_s)
        amps.append(neuron.amplitude_uv)
        _ = trough
    noise_std = float(np.std(session.trace_uv))
    spectrum = np.abs(np.fft.rfft(session.trace_uv[: min(4096, session.trace_uv.shape[0]), 0]))
    return {
        "n_resolvable_neurons": len(resolvable),
        "firing_rate_hz": {
            "median": None if not rates else float(np.median(rates)),
            "mean": None if not rates else float(np.mean(rates)),
        },
        "isi": _isi_stats(
            session.spikes.times_s[session.resolvable_mask()],
            session.spikes.neuron_ids[session.resolvable_mask()],
        ),
        "waveform_half_width_s": {
            "median": None if not widths else float(np.median(widths)),
        },
        "amplitude_uv": {
            "median": None if not amps else float(np.median(amps)),
        },
        "trace_std_uv": noise_std,
        "channel0_spectrum_peak_bin": int(np.argmax(spectrum[1:]) + 1) if spectrum.size > 1 else 0,
        "dead_channel_fraction": float(np.mean(session.channels.dead)),
        "drift_span_um": float(np.max(session.drift_um) - np.min(session.drift_um)),
    }


def validate_synthetic_fixtures(
    *,
    seed_a: int = 11,
    seed_b: int = 29,
    duration_s: float = 0.4,
) -> dict[str, Any]:
    """Compare two placeholder sessions. This is not real-data validation."""
    config = FactoryConfig(duration_s=duration_s, n_channels=32, n_neurons=8)
    session_a = generate_session(config, seed_a)
    session_b = generate_session(config, seed_b)
    replay = generate_session(config, seed_a)
    noise_only = generate_session(config, seed_a, seed_overrides={"noise": session_a.seeds.noise + 17})

    detector = run_detector_smoke(session_a)
    detector_public = {k: v for k, v in detector.items() if k != "events"}
    localizer = run_localizer_smoke(session_a)
    localizer_public = {
        k: v
        for k, v in localizer.items()
        if k not in {"events_baseline_subtracted", "null_events_baseline_subtracted"}
    }
    return {
        "label": "synthetic fixtures only; not real-data calibrated",
        "calibration_status": "placeholder",
        "priors_version": placeholder_priors().version,
        "placeholder_prior_count": len(list_placeholder_priors()),
        "seed_a": seed_a,
        "seed_b": seed_b,
        "same_seed_ground_truth_match": session_a.ground_truth_checksum()
        == replay.ground_truth_checksum(),
        "same_seed_trace_match": session_a.trace_checksum() == replay.trace_checksum(),
        "different_seed_trace_differs": session_a.trace_checksum() != session_b.trace_checksum(),
        "noise_override_ground_truth_unchanged": session_a.ground_truth_checksum()
        == noise_only.ground_truth_checksum(),
        "noise_override_trace_changed": session_a.trace_checksum() != noise_only.trace_checksum(),
        "session_a": session_fixture_stats(session_a),
        "session_b": session_fixture_stats(session_b),
        "detector_smoke": detector_public,
        "localizer_smoke": localizer_public,
        "limitations": [
            "Placeholder priors are not fit to IBL or Steinmetz.",
            "Forward model is the existing quasi-static gain family, not biophysics.",
            "Sparse synaptic coupling is omitted.",
            "Behavior trajectories are explicit placeholders, not real trials.",
        ],
    }
