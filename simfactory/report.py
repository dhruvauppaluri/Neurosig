"""Run the existing Neurosig detectors, localizers and decoders on one virtual session.

Everything here is measured against simulator ground truth. The detector and the
localizers see only the trace (ADC codes converted to microvolts) and the site map.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import time
from typing import Any

import numpy as np

from simfactory.contracts import CHANNEL_DEAD, VirtualSession
from simfactory.evaluate import (
    PEAK_CHANNEL_METHOD,
    Detections,
    Matching,
    decode_report,
    detect,
    detection_metrics,
    localization_report,
    match_detections,
)
from simfactory.footprint import site_amplitudes
from simfactory.recording import Recorder, drift_at


def closest_channel(xyz_um: np.ndarray, site_xyz_um: np.ndarray) -> np.ndarray:
    """Index of the site nearest to each position."""
    gaps = np.linalg.norm(np.asarray(xyz_um)[:, None, :] - np.asarray(site_xyz_um)[None, :, :], axis=2)
    return np.argmin(gaps, axis=1)


def spike_positions_um(session: VirtualSession) -> np.ndarray:
    """True position of the firing neuron at each spike, including drift. [S, 3] in the probe frame."""
    spikes = session.spikes
    xyz = session.neurons.xyz_um[spikes.neuron_id].copy()
    if len(spikes):
        xyz[:, 1] += drift_at(session.drift, spikes.times_s, xyz[:, 1])
    return xyz


def spike_channels(session: VirtualSession, positions_um: np.ndarray) -> np.ndarray:
    """Site with the largest trough for each spike; evaluated on 1 um drift steps so that long sessions stay cheap."""
    sites = session.placement.array.xyz_um()
    if not len(positions_um):
        return np.zeros(0, dtype=np.int64)
    rounded = np.column_stack([session.spikes.neuron_id, np.rint(positions_um[:, 1])]).astype(np.int64)
    _, first, inverse = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    neurons = session.neurons
    if not np.any(neurons["footprint_field_sd"]):          # monotone footprints: the closest site is the largest
        return closest_channel(positions_um[first], sites)[np.asarray(inverse).ravel()]
    model = session.config.recording.decay_model
    largest = [int(np.argmax(site_amplitudes(neurons, session.seeds, sites, model, int(i), y - neurons.xyz_um[i, 1])))
               for i, y in rounded[first]]
    return np.asarray(largest, dtype=np.int64)[np.asarray(inverse).ravel()]


def neuron_snr(session: VirtualSession) -> np.ndarray:
    """Largest trough magnitude over noise SD across live sites, at zero drift.

    Dead sites are skipped: their noise is near zero, which would make a neuron next to one look easy when it is
    in fact hard to see. The noise SD excludes background units, so the effective SNR is lower than this.
    """
    neurons, sites = session.neurons, session.placement.array.xyz_um()
    model = session.config.recording.decay_model
    if not len(neurons):
        return np.zeros(0)
    amplitude = np.stack([site_amplitudes(neurons, session.seeds, sites, model, i) for i in range(len(neurons))])
    live = session.channels.status != CHANNEL_DEAD
    return np.max(amplitude[:, live] / session.channels.noise_uv[None, live], axis=1)


def observed_trace(session: VirtualSession, start: int = 0, stop: int | None = None,
                   recorder: Recorder | None = None) -> np.ndarray:
    """The voltage an algorithm is allowed to see, in microvolts as float32."""
    recorder = recorder or Recorder(session)
    stop = session.n_samples if stop is None else stop
    if session.config.recording.adc:
        return recorder.render_adc(start, stop).astype(np.float32) * np.float32(session.config.recording.adc_lsb_uv)
    return recorder.render(start, stop)


def run_detection(session: VirtualSession, trace_uv: np.ndarray, detector: str,
                  positions_um: np.ndarray) -> tuple[Detections, Matching, dict[str, Any]]:
    sites = session.placement.array.xyz_um()
    found = detect(trace_uv, sites, session.sample_rate_hz, detector)
    matching = match_detections(found, session.spikes.sample, positions_um, spike_channels(session, positions_um),
                                sites, session.sample_rate_hz, n_samples=session.n_samples)
    snr = neuron_snr(session)[session.spikes.neuron_id] * session.spikes.amplitude_scale
    return found, matching, {"note": found.note, **detection_metrics(matching, snr)}


def evaluate_session(session: VirtualSession, detectors: Sequence[str] = ("real_v2",),
                     localizers: Sequence[str] = ("amplitude",), max_events: int = 400,
                     decode: bool = True) -> dict[str, Any]:
    """Detection, localization with null control, and decoding. The first detector feeds the localizers."""
    started = time.perf_counter()
    trace = observed_trace(session)
    rendered = time.perf_counter()
    positions = spike_positions_um(session)
    out: dict[str, Any] = {"reference": "simulator ground truth", "detection": {}}
    primary: tuple[Detections, Matching] | None = None
    for name in detectors:
        found, matching, metrics = run_detection(session, trace, name, positions)
        out["detection"][name] = metrics
        primary = primary or (found, matching)
    detected = time.perf_counter()
    if primary is not None and localizers:
        found, matching = primary
        matched = matching.det_to_truth
        truth = np.full((len(found), 3), np.nan)
        neuron = np.full(len(found), -1, dtype=np.int64)
        hit = matched >= 0
        truth[hit] = positions[matched[hit]]
        neuron[hit] = session.spikes.neuron_id[matched[hit]]
        out["localization"] = localization_report(
            trace, found, truth, session.placement.array.xyz_um(), session.sample_rate_hz,
            (*localizers, PEAK_CHANNEL_METHOD), max_events=max_events, truth_sample=session.spikes.sample,
            truth_xyz_all_um=positions, neuron_ids=neuron)
    localized = time.perf_counter()
    if decode:
        out["decoding"] = decode_report(session.spikes.times_s, session.spikes.neuron_id, len(session.neurons),
                                        session.behavior)
        out["decoding"]["input"] = "ground-truth spike trains (upper bound), not detector output"
    out["seconds"] = {"render": round(rendered - started, 2), "detect": round(detected - rendered, 2),
                      "localize": round(localized - detected, 2), "decode": round(time.perf_counter() - localized, 2)}
    return out


def quick_evaluation(session: VirtualSession) -> dict[str, Any]:
    """Small, readable subset of ``evaluate_session`` for the command-line demo."""
    full = evaluate_session(session, decode=False)
    found = full["detection"]["real_v2"]
    amplitude = full["localization"]["methods"]["amplitude"]
    peak = full["localization"]["methods"][PEAK_CHANNEL_METHOD]
    return jsonable({
        "reference": full["reference"],
        "detector_real_v2": {"precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
                             "f1_chance": found["chance"]["f1_mean"]},
        "localizer_amplitude_um": {
            "median_error_baseline_subtracted": amplitude["baseline_on"]["real"]["median_error_um"],
            "median_error_spike_free_null": amplitude["baseline_on"]["null"]["median_error_um"],
            "median_error_without_baseline": amplitude["baseline_off"]["real"]["median_error_um"],
            "median_error_peak_channel_only": peak["real"]["median_error_um"]},
    })


def jsonable(value: Any, digits: int = 5) -> Any:
    """Plain JSON types; NaN and infinities become null; floats rounded to significant digits."""
    if isinstance(value, dict):
        return {str(k): jsonable(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist(), digits)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{digits}g}") if math.isfinite(value) else None
    return value
