"""One Brain Factory session: sampled ground truth, chunked processing and per-event results.

Ground truth is sampled once per session. The trace is never held in full: 1 s chunks, each with 100 ms of
margin on both sides, are rendered, detected, matched to truth and localized, and only the per-event columns
are kept. Every metric and every frame is computed from those stored columns, never from playback state.

Detector note: detection thresholds are estimated per chunk by the detector, so they can differ between chunks.
The 100 ms margins keep filter warm-up out of the kept interval.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from simfactory import FACTORY_VERSION
from simfactory import evaluate
from simfactory.config import FactoryConfig
from simfactory.contracts import CHANNEL_STATUS_NAMES, VirtualSession, NEURON_COLUMNS
from simfactory.generate import generate_session
from simfactory.prior_set import PRIORS_DIR, PriorSet, load_priors
from simfactory.recording import Recorder, drift_at
from simfactory.report import neuron_snr, observed_trace, spike_channels, spike_positions_um
from simfactory.store import truth_digest

MAX_DURATION_S = 60.0
MAX_HELD_SESSIONS = 3
CHUNK_S = 1.0
MARGIN_S = 0.1
LOC_CAP_PER_CHUNK = 150
NULL_SHIFT_S = 0.020
SAFE_LAG_S = 0.002          # matches of a sample are final only once later chunks cannot change them
MAX_SPIKES_PER_FRAME = 400
MAX_FRAME_EVENTS = 400
AMPLITUDE_HALF_WINDOW = 15  # 0.5 ms at 30 kHz
SNIPPET_HALF_MS = 3.0
SNIPPET_CHANNELS = 9
REGION_PALETTE = ("#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
                  "#9c755f", "#bab0ac", "#1f77b4", "#8c564b")
CCF_MODEL_JSON = Path(__file__).resolve().parents[1] / "web" / "public" / "models" / "mouse-ccf.json"
DETECTOR_NOTE_SUFFIX = "thresholds estimated per 1 s chunk with 100 ms margins"
DEFAULT_CONTROLS: dict[str, Any] = {
    "seed": 7, "duration_s": 10.0, "priors": "ibl_v1", "probe": "np1_32", "trajectory": None,
    "density_scale": 1.0, "rate_scale": 1.0, "amplitude_scale": 1.0, "noise_scale": 1.0, "hash_scale": 1.0,
    "shared_gain": 1.0, "movement_gain": 1.0, "drift_um": None, "drift_speed_um_per_s": 0.0,
    "dead_fraction": None, "behavior_mode": "ibl_wheel", "decay_model": None,
    "detector": "real_v2", "localizer": "amplitude",
}
# Control name -> dotted FactoryConfig key. seed, detector and localizer are not config fields.
CONFIG_KEYS: dict[str, str] = {
    "duration_s": "duration_s", "priors": "priors", "probe": "probe.kind", "trajectory": "probe.trajectory",
    "density_scale": "population.density_scale", "rate_scale": "population.rate_scale",
    "amplitude_scale": "population.amplitude_scale", "noise_scale": "recording.noise_scale",
    "hash_scale": "recording.hash_scale", "shared_gain": "dynamics.shared_gain",
    "movement_gain": "behavior.movement_gain", "drift_um": "recording.drift_um",
    "drift_speed_um_per_s": "recording.drift_speed_um_per_s", "dead_fraction": "recording.dead_fraction",
    "behavior_mode": "behavior.mode", "decay_model": "recording.decay_model",
}
LOCALIZERS = tuple(evaluate.LOCALIZATION_METHODS) + (evaluate.PEAK_CHANNEL_METHOD,)


class ControlError(ValueError):
    """Controls that cannot be turned into a valid factory configuration (HTTP 422)."""


class NotReady(RuntimeError):
    """The requested data exists only after ground truth or processing has reached it (HTTP 409)."""


class CapacityError(RuntimeError):
    """Every held session is still running (HTTP 429)."""


def resolve_controls(given: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults for omitted (None) controls and reject unknown names."""
    unknown = set(given) - set(DEFAULT_CONTROLS)
    if unknown:
        raise ControlError(f"unknown controls {sorted(unknown)}")
    resolved = dict(DEFAULT_CONTROLS)
    resolved.update({k: v for k, v in given.items() if v is not None})
    return resolved


def controls_to_config(controls: dict[str, Any]) -> FactoryConfig:
    """Map every config-backed control to its dotted key and validate the result."""
    if controls["detector"] not in evaluate.DETECTORS:
        raise ControlError(f"detector must be one of {evaluate.DETECTORS}")
    if controls["localizer"] not in LOCALIZERS:
        raise ControlError(f"localizer must be one of {LOCALIZERS}")
    if not 0 < float(controls["duration_s"]) <= MAX_DURATION_S:
        raise ControlError(f"duration_s must be in (0, {MAX_DURATION_S:g}]")
    updates = {CONFIG_KEYS[name]: controls[name] for name in CONFIG_KEYS}
    try:
        config = FactoryConfig().with_updates(updates)
        priors = load_priors(config.priors)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise ControlError(str(exc)) from exc
    trajectory = config.probe.trajectory
    if trajectory is not None and trajectory not in {t["name"] for t in priors.trajectories}:
        raise ControlError(f"trajectory {trajectory!r} is not in priors {priors.name!r}")
    return config


def list_priors() -> list[PriorSet]:
    return [load_priors(p.stem) for p in sorted(PRIORS_DIR.glob("*.json"))]


def ccf_to_viewer_mm(ccf_um: np.ndarray) -> np.ndarray:
    """Allen (ap, dv, ml) micrometres to viewer millimetres (x right, y dorsal up, z posterior)."""
    ccf = np.asarray(ccf_um, dtype=np.float64)
    return np.stack([(ccf[..., 2] - 5739.0) / 1000.0, -(ccf[..., 1] - 3800.0) / 1000.0,
                     (ccf[..., 0] - 6600.0) / 1000.0], axis=-1)


def ccf_direction_to_viewer(direction: np.ndarray) -> np.ndarray:
    d = np.asarray(direction, dtype=np.float64)
    return np.stack([d[..., 2], -d[..., 1], d[..., 0]], axis=-1)


def _even_positions(count: int, cap: int) -> np.ndarray:
    if count <= cap:
        return np.arange(count, dtype=np.int64)
    return np.unique(np.linspace(0, count - 1, cap).round().astype(np.int64))


def _take(values: np.ndarray, index: np.ndarray, fill: float) -> np.ndarray:
    """values[index] where index >= 0, else fill. Safe when values is empty."""
    out = np.full(index.shape, fill, dtype=np.float64)
    keep = index >= 0
    if np.any(keep):
        out[keep] = np.asarray(values)[index[keep]]
    return out


def _finite_or_none(values: np.ndarray) -> list[Any]:
    arr = np.asarray(values, dtype=np.float64)
    out = arr.astype(object)
    out[~np.isfinite(arr)] = None
    return out.tolist()


def _median_or_none(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def _percentile_or_none(values: np.ndarray, q: float) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if values.size else None


def _spread_um(points: np.ndarray, keys: np.ndarray) -> float | None:
    """Median distance of each estimate from its neuron's median estimate, neurons with >= 2 estimates only."""
    if points.shape[0] == 0:
        return None
    dists: list[np.ndarray] = []
    for key in np.unique(keys):
        group = points[keys == key]
        if group.shape[0] >= 2:
            dists.append(np.linalg.norm(group - np.median(group, axis=0), axis=1))
    if not dists:
        return None
    return float(np.median(np.concatenate(dists)))


class _Table:
    """Append-only per-event columns. Rows arrive in chunk order, so the sample column stays sorted."""

    def __init__(self, columns: dict[str, tuple[type, int]]) -> None:
        self._columns = columns
        self._parts: dict[str, list[np.ndarray]] = {name: [] for name in columns}
        self._frozen: dict[str, np.ndarray] | None = None
        self.size = 0

    def append(self, rows: dict[str, np.ndarray]) -> None:
        count = len(rows["sample"])
        if count == 0:
            return
        for name, (dtype, width) in self._columns.items():
            shape = (count, width) if width > 1 else (count,)
            self._parts[name].append(np.asarray(rows[name], dtype=dtype).reshape(shape))
        self.size += count
        self._frozen = None

    def arrays(self) -> dict[str, np.ndarray]:
        if self._frozen is None:
            frozen = {}
            for name, (dtype, width) in self._columns.items():
                parts = self._parts[name]
                empty = np.zeros((0, width) if width > 1 else (0,), dtype=dtype)
                frozen[name] = np.concatenate(parts) if parts else empty
                self._parts[name] = [frozen[name]] if frozen[name].size else []
            self._frozen = frozen
        return self._frozen


DET_COLUMNS: dict[str, tuple[type, int]] = {
    "sample": (np.int64, 1), "channel": (np.int64, 1), "score": (np.float64, 1), "tp": (np.bool_, 1),
    "truth": (np.int64, 1), "neuron": (np.int64, 1), "amp_uv": (np.float64, 1), "snr": (np.float64, 1),
    "localized": (np.bool_, 1), "est": (np.float64, 3), "null": (np.float64, 3), "noball": (np.float64, 3),
    "peak": (np.float64, 3), "truth_xyz": (np.float64, 3), "est_mm": (np.float64, 3),
}


class FactorySession:
    """Owns one generated session and its worker thread. Thread-safe for concurrent readers."""

    def __init__(self, session_id: str, controls: dict[str, Any], config: FactoryConfig, seed: int) -> None:
        self.session_id = session_id
        self.controls = controls
        self.config = config
        self.seed = int(seed)
        self.duration_s = float(config.duration_s)
        self.fs = float(config.probe.sample_rate_hz)
        self.n_samples = int(config.n_samples)
        self.state = "sampling"
        self.message = "sampling ground truth"
        self.error: str | None = None
        self.processed_until_s = 0.0
        self.created_s = time.monotonic()
        self.stop_event = threading.Event()
        self._lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name=f"factory-{session_id[:8]}", daemon=True)
        self.session: VirtualSession | None = None
        self.manifest_record: dict[str, Any] | None = None
        self.decoder_report: dict[str, Any] | None = None
        self._detector_note = ""
        self._dets = _Table(DET_COLUMNS)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    @property
    def finished(self) -> bool:
        return self.state in ("ready", "failed")

    def status(self) -> dict[str, Any]:
        with self._lock:
            final = self.duration_s if self.state == "ready" else max(0.0, self.processed_until_s - SAFE_LAG_S)
            return {"session_id": self.session_id, "final_until_s": final, "state": self.state, "message": self.message,
                    "processed_until_s": self.processed_until_s, "duration_s": self.duration_s,
                    "error": self.error}

    def progress(self) -> tuple[float, bool]:
        """(processed_until_s, complete)."""
        with self._lock:
            return self.processed_until_s, self.state == "ready"

    def final_until_s(self) -> float:
        """Time up to which every match is final. Equals the duration once the session is ready."""
        processed, complete = self.progress()
        if complete:
            return self.duration_s
        return max(0.0, processed - SAFE_LAG_S)

    def _set(self, **fields: Any) -> None:
        with self._lock:
            for name, value in fields.items():
                setattr(self, name, value)

    def _run(self) -> None:
        try:
            self._sample_truth()
            if self.stop_event.is_set():
                return
            self._set(state="processing", message="processing the trace in 1 s chunks")
            self._process_all()
            if self.stop_event.is_set():
                return
            self.decoder_report = self._compute_decoder()
            self._set(state="ready", message="ready")
        except Exception as exc:  # the worker must never leave a session without a terminal state
            self._set(state="failed", message="failed", error=f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ ground truth

    def _sample_truth(self) -> None:
        session = generate_session(self.config, self.seed)
        self.config = session.config  # the decay model is now resolved from the priors
        neurons, placement, channels = session.neurons, session.placement, session.channels
        self.session = session
        self.site_xyz = placement.array.xyz_um()
        self.n_channels = self.site_xyz.shape[0]
        self.channel_ids = np.asarray(placement.array.channel_ids(), dtype=np.int64)
        self.recorder = Recorder(session)
        spikes = session.spikes
        self._spike_sample = spikes.sample.astype(np.int64)
        self._spike_time = spikes.times_s.astype(np.float64)
        self._spike_neuron = spikes.neuron_id.astype(np.int64)
        self._spike_xyz = spike_positions_um(session)
        self._spike_chan = spike_channels(session, self._spike_xyz)
        self._matched = np.zeros(len(self._spike_sample), dtype=bool)
        self._truth_channel = np.zeros(len(self._spike_sample), dtype=np.int64)
        self.region_names = sorted({str(r) for r in neurons.region})
        region_index = {name: i for i, name in enumerate(self.region_names)}
        self._neuron_region = np.asarray([region_index[str(r)] for r in neurons.region], dtype=np.int64)
        self._spike_region = self._neuron_region[self._spike_neuron] if len(self._spike_neuron) else \
            np.zeros(0, dtype=np.int64)
        # Neuron SNR is the report's definition (live sites only, zero drift). Per spike it is scaled by the jitter.
        self.neuron_snr = neuron_snr(session)
        self._spike_snr = self.neuron_snr[self._spike_neuron] * spikes.amplitude_scale \
            if len(self._spike_neuron) else np.zeros(0)
        self.region_colors = _region_colors(self.region_names)
        self.manifest_record = self._build_manifest(session)
        self._set(message="ground truth ready")

    def _build_manifest(self, session: VirtualSession) -> dict[str, Any]:
        placement, neurons, channels = session.placement, session.neurons, session.channels
        priors = load_priors(self.config.priors)
        sites_ccf = placement.to_ccf(self.site_xyz)
        sites_mm = ccf_to_viewer_mm(sites_ccf)
        status = channels.status
        sites = [{"ch": int(self.channel_ids[i]), "xyz_um": self.site_xyz[i].tolist(),
                  "pos_mm": sites_mm[i].tolist(), "region": placement.region_at(float(self.site_xyz[i, 1])),
                  "status": CHANNEL_STATUS_NAMES[int(status[i])]} for i in range(self.n_channels)]
        top_um = np.array([0.0, float(placement.segments[-1].y_hi_um), 0.0])
        axis_y = placement.axes_ccf[1]
        up = ccf_direction_to_viewer(axis_y)
        counts = {name: 0 for name in self.region_names}
        for name in neurons.region:
            counts[str(name)] += 1
        regions = [{"name": name, "n_neurons": counts[name], "color": self.region_colors[name]}
                   for name in self.region_names]
        mid = float(np.mean(session.drift.depths_um[[0, -1]]))
        drift_mid = drift_at(session.drift, session.drift.t_s, np.full(len(session.drift.t_s), mid))
        self._drift_t_s = session.drift.t_s
        self._drift_mid_um = drift_mid
        neuron_mm = ccf_to_viewer_mm(neurons.ccf_um)
        return {
            "schema_version": 1,
            "session_id": self.session_id,
            "seed": self.seed,
            "duration_s": self.duration_s,
            "sample_rate_hz": self.fs,
            "controls": self.controls,
            "factory_version": FACTORY_VERSION,
            "config_digest": self.config.digest(),
            "truth_sha256": truth_digest(session),
            "priors": {"name": priors.name, "status": priors.status, "version": priors.payload["version"],
                       "digest": priors.digest, "evidence": priors.payload["evidence"]},
            "probe": {"kind": self.config.probe.kind, "trajectory": placement.trajectory,
                      "provenance": placement.provenance, "sites": sites,
                      "segments": [{"region": s.region, "y_lo_um": s.y_lo_um, "y_hi_um": s.y_hi_um}
                                   for s in placement.segments],
                      "tip_mm": ccf_to_viewer_mm(placement.tip_ccf_um).tolist(),
                      "top_mm": ccf_to_viewer_mm(placement.to_ccf(top_um[None])[0]).tolist(),
                      "up_mm": (up / np.linalg.norm(up)).tolist()},
            "neurons": {"id": neurons.neuron_id.tolist(), "region": [str(r) for r in neurons.region],
                        "cls": [str(c) for c in neurons.cell_class], "xyz_um": neurons.xyz_um.tolist(),
                        "pos_mm": neuron_mm.tolist(), "base_rate_hz": neurons["base_rate_hz"].tolist(),
                        "amplitude_uv": neurons["amplitude_uv"].tolist(), "snr": self.neuron_snr.tolist()},
            "regions": regions,
            "drift": {"t_s": session.drift.t_s.tolist(), "mid_um": drift_mid.tolist()},
            "labels": _labels(priors),
            "trace": {"sha256": None, "sample_rate_hz": self.fs, "adc": self.config.recording.adc,
                      "unit": "uV (ADC codes times lsb when adc is on)"},
        }

    # ------------------------------------------------------------------ processing

    def _process_all(self) -> None:
        n_chunks = int(np.ceil(self.duration_s / CHUNK_S - 1e-9))
        for k in range(n_chunks):
            if self.stop_event.is_set():
                return
            core_start_s = k * CHUNK_S
            core_stop_s = min(self.duration_s, (k + 1) * CHUNK_S)
            self._process_chunk(int(round(core_start_s * self.fs)), int(round(core_stop_s * self.fs)))
            self._set(processed_until_s=core_stop_s)

    def _trace_uv(self, start: int, stop: int) -> np.ndarray:
        """Microvolts the detector sees, rendered under the render lock. With the ADC on: codes times the LSB."""
        with self._render_lock:
            return self._trace_uv_locked(start, stop)

    def _trace_uv_locked(self, start: int, stop: int) -> np.ndarray:
        """As _trace_uv; the caller must already hold ``_render_lock`` (Recorder caches blocks)."""
        return observed_trace(self.session, start, stop, self.recorder)

    def _spike_free(self, samples: np.ndarray, channels: np.ndarray) -> np.ndarray:
        """No true spike near the channel at that time: the screen evaluate.evaluate_localization uses."""
        guard = int(round(evaluate.NULL_DROP_MS * self.fs / 1000.0))
        lo = np.searchsorted(self._spike_sample, samples - guard, side="left")
        hi = np.searchsorted(self._spike_sample, samples + guard, side="right")
        sites = self.site_xyz[channels]
        return np.array([not np.any(np.linalg.norm(self._spike_xyz[a:b] - site, axis=1) <= evaluate.NULL_DROP_UM)
                         for a, b, site in zip(lo, hi, sites)], dtype=bool)

    def _truth_xyz(self, a: int, b: int) -> np.ndarray:
        """Probe-frame position of spikes [a, b) at their spike times, including drift (report.py)."""
        return self._spike_xyz[a:b]

    def _process_chunk(self, i0: int, i1: int) -> None:
        fs = self.fs
        margin = int(round(MARGIN_S * fs))
        w0, w1 = max(0, i0 - margin), min(self.n_samples, i1 + margin)
        trace = self._trace_uv(w0, w1)
        det = evaluate.detect(trace, self.site_xyz, fs, self.controls["detector"])
        self._detector_note = f"{det.note}; {DETECTOR_NOTE_SUFFIX}"
        a = int(np.searchsorted(self._spike_sample, w0, side="left"))
        b = int(np.searchsorted(self._spike_sample, w1, side="left"))
        ca = int(np.searchsorted(self._spike_sample, i0, side="left"))
        cb = int(np.searchsorted(self._spike_sample, i1, side="left"))
        t_local = self._spike_sample[a:b] - w0
        t_xyz = self._truth_xyz(a, b)
        t_chan = self._spike_chan[a:b]
        matching = evaluate.match_detections(det, t_local, t_xyz, t_chan, self.site_xyz, fs)
        d_global = np.asarray(det.sample, dtype=np.int64) + w0
        core = np.flatnonzero((d_global >= i0) & (d_global < i1))
        core = core[np.argsort(d_global[core], kind="stable")]
        d2t = np.asarray(matching.det_to_truth, dtype=np.int64)[core]
        truth = np.where(d2t >= 0, a + d2t, -1)
        with self._lock:
            # A truth claimed by an earlier chunk keeps that claim; the later detection becomes a false positive.
            if self._matched.size:
                claimed = (truth >= 0) & self._matched[np.clip(truth, 0, None)]
                truth[claimed] = -1
            tp = truth >= 0
            self._matched[truth[tp]] = True
            self._truth_channel[ca:cb] = t_chan[ca - a:cb - a]
        ch = np.asarray(det.channel, dtype=np.int64)[core]
        score = np.asarray(det.score_sigma, dtype=np.float64)[core]
        d_loc = d_global[core] - w0
        n = len(core)
        neuron = _take(self._spike_neuron, truth, -1).astype(np.int64)
        amp = self._amplitude(trace, d_loc, ch)
        # Neurons have an SNR; a false positive has no neuron, so its SNR is null rather than a noise ratio.
        snr = _take(self._spike_snr, truth, np.nan)
        truth_xyz = np.full((n, 3), np.nan)
        if np.any(tp):
            truth_xyz[tp] = t_xyz[truth[tp] - a]
        est = np.full((n, 3), np.nan)
        null = np.full((n, 3), np.nan)
        noball = np.full((n, 3), np.nan)
        pos = _even_positions(n, LOC_CAP_PER_CHUNK)
        if pos.size:
            method = self.controls["localizer"]
            est[pos] = evaluate.localize_events(trace, d_loc[pos], ch[pos], self.site_xyz, fs, method)
            tpos = pos[tp[pos]]
            if tpos.size:
                noball[tpos] = evaluate.localize_events(trace, d_loc[tpos], ch[tpos], self.site_xyz, fs, method,
                                                        baseline=False)
            null_local = d_loc[pos] + int(round(NULL_SHIFT_S * fs))
            usable = null_local < trace.shape[0]
            free = usable & self._spike_free(null_local + w0, ch[pos])
            npos = pos[free]
            if npos.size:
                null[npos] = evaluate.localize_events(trace, null_local[free], ch[npos], self.site_xyz, fs, method)
        localized = np.zeros(n, dtype=bool)
        localized[pos] = True
        rows = {
            "sample": d_global[core], "channel": ch, "score": score, "tp": tp,
            "truth": truth, "neuron": neuron, "amp_uv": amp, "snr": snr, "localized": localized,
            "est": est, "null": null, "noball": noball, "peak": self.site_xyz[ch],
            "truth_xyz": truth_xyz,
            "est_mm": ccf_to_viewer_mm(self.session.placement.to_ccf(est)),
        }
        with self._lock:
            self._dets.append(rows)

    def _amplitude(self, trace: np.ndarray, samples: np.ndarray, channels: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return np.zeros(0)
        offsets = np.arange(-AMPLITUDE_HALF_WINDOW, AMPLITUDE_HALF_WINDOW + 1)
        idx = np.clip(samples[:, None] + offsets[None, :], 0, trace.shape[0] - 1)
        return -trace[idx, channels[:, None]].min(axis=1).astype(np.float64)

    def _compute_decoder(self) -> dict[str, Any]:
        session = self.session
        with self._lock:
            tables = self._dets.arrays()
        mask = tables["tp"]
        times = tables["sample"][mask] / self.fs
        ids = tables["neuron"][mask]
        try:
            report = evaluate.decode_report(times, ids, len(session.neurons), session.behavior)
        except Exception as exc:  # a decoder failure is reported, it never fails the session
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "claim": _DECODER_CLAIM,
                    "results": {}}
        return _decoder_summary(report)

    # ------------------------------------------------------------------ read-side helpers

    def _tables(self) -> dict[str, np.ndarray]:
        """Per-event columns as they stand after the last completed chunk."""
        with self._lock:
            return self._dets.arrays()

    def _require_truth(self) -> VirtualSession:
        if self.session is None:
            raise NotReady("ground truth is not ready")
        return self.session

    def manifest(self) -> dict[str, Any]:
        """Ground-truth manifest. The trace checksum is not computed for live sessions (trace.sha256 is null)."""
        self._require_truth()
        return dict(self.manifest_record or {})

    def frame(self, t0: float, t1: float) -> dict[str, Any]:
        """Spikes, detections and missed spikes in [t0, t1). The caller guarantees t1 <= final_until_s()."""
        session = self._require_truth()
        s0, s1 = int(round(t0 * self.fs)), int(round(t1 * self.fs))
        a = int(np.searchsorted(self._spike_sample, s0, side="left"))
        b = int(np.searchsorted(self._spike_sample, s1, side="left"))
        total = b - a
        idx = a + _even_positions(total, MAX_SPIKES_PER_FRAME)
        spikes = {"i": idx, "n": self._spike_neuron[idx], "t": self._spike_time[idx]}
        rates = np.bincount(self._spike_region[a:b], minlength=len(self.region_names)) / max(t1 - t0, 1e-9)
        dets = self._tables()
        da = int(np.searchsorted(dets["sample"], s0, side="left"))
        db = int(np.searchsorted(dets["sample"], s1, side="left"))
        d_total = db - da
        dsel = da + _even_positions(d_total, MAX_FRAME_EVENTS)
        est_mm = dets["est_mm"][dsel]
        with self._lock:
            unmatched = ~self._matched[a:b]
        missed_all = np.flatnonzero(unmatched) + a
        miss_idx = missed_all[_even_positions(len(missed_all), MAX_FRAME_EVENTS)] if missed_all.size else missed_all
        return {
            "spikes": {"i": spikes["i"].tolist(), "n": spikes["n"].tolist(), "t": spikes["t"].tolist()},
            "detections": {"k": dsel.tolist(), "t": (dets["sample"][dsel] / self.fs).tolist(),
                           "ch": dets["channel"][dsel].tolist(),
                           "cls": ["tp" if v else "fp" for v in dets["tp"][dsel]],
                           "n": dets["neuron"][dsel].tolist(), "est_mm": [None if not np.isfinite(r).all()
                                                                         else r.tolist() for r in est_mm]},
            "missed": {"s": miss_idx.tolist(), "n": self._spike_neuron[miss_idx].tolist(),
                       "t": self._spike_time[miss_idx].tolist()},
            "spikes_total": int(total),
            "spikes_dropped": int(total - len(idx)),
            "detections_total": int(d_total),
            "detections_dropped": int(d_total - len(dsel)),
            "missed_total": int(len(missed_all)),
            "missed_dropped": int(len(missed_all) - len(miss_idx)),
            "region_rates_hz": {name: float(rates[i]) for i, name in enumerate(self.region_names)},
            "rate_window_s": float(t1 - t0),
            "latent": self._series_at(session.latent, t1),
            "behavior": self._series_at(session.behavior.series, t1),
            "drift_um": float(np.interp(t1, self._drift_t_s, self._drift_mid_um)),
        }

    @staticmethod
    def _series_at(series: Any, t_s: float) -> dict[str, float]:
        if series.n == 0:
            return {}
        index = min(int(max(t_s, 0.0) / series.dt_s), series.n - 1)
        return {name: float(values[index]) for name, values in series.values.items()}

    def timeline(self, bins: int) -> dict[str, Any]:
        session = self._require_truth()
        edges = np.linspace(0.0, self.duration_s, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = np.diff(edges)
        counts = np.zeros((len(self.region_names), bins))
        if self._spike_time.size:
            bin_of = np.clip(np.searchsorted(edges, self._spike_time, side="right") - 1, 0, bins - 1)
            keep = (self._spike_time >= 0) & (self._spike_time < self.duration_s)
            np.add.at(counts, (self._spike_region[keep], bin_of[keep]), 1.0)
        rates = counts / width[None, :]
        units: dict[str, str] = {}
        latent = {}
        for name, values in session.latent.values.items():
            latent[name] = _finite_or_none(np.interp(centers, session.latent.t_s, values))
            units[name] = str(session.latent.units.get(name, ""))
        behavior = {}
        for name, values in session.behavior.series.values.items():
            behavior[name] = _finite_or_none(np.interp(centers, session.behavior.series.t_s, values))
            units[name] = str(session.behavior.series.units.get(name, ""))
        trials = session.behavior.trials
        trial_rows = []
        for i in range(len(trials["start_s"])):
            trial_rows.append({k: _scalar(trials[k][i]) for k in trials})
        return {"t": centers.tolist(),
                "region_rates_hz": {name: rates[i].tolist() for i, name in enumerate(self.region_names)},
                "latent": latent, "behavior": behavior, "units": units, "trials": trial_rows,
                "licks": session.behavior.lick_times_s.tolist()}

    def raster(self, t0: float, t1: float, max_spikes: int) -> dict[str, Any]:
        self._require_truth()
        s0, s1 = int(round(t0 * self.fs)), int(round(t1 * self.fs))
        a = int(np.searchsorted(self._spike_sample, s0, side="left"))
        b = int(np.searchsorted(self._spike_sample, s1, side="left"))
        sel = a + _even_positions(b - a, max_spikes)
        dets = self._tables()
        da = int(np.searchsorted(dets["sample"], s0, side="left"))
        db = int(np.searchsorted(dets["sample"], s1, side="left"))
        dsel = da + _even_positions(db - da, max_spikes)
        final = int(np.searchsorted(self._spike_sample, round(self.final_until_s() * self.fs), side="left"))
        with self._lock:
            missed = a + np.flatnonzero(~self._matched[a:max(a, min(b, final))])
        msel = missed[_even_positions(len(missed), max_spikes)]
        return {"t0": t0, "t1": t1,
                "spikes": {"t": self._spike_time[sel].tolist(), "n": self._spike_neuron[sel].tolist()},
                "detections": {"t": (dets["sample"][dsel] / self.fs).tolist(), "ch": dets["channel"][dsel].tolist(),
                               "cls": ["tp" if v else "fp" for v in dets["tp"][dsel]], "k": dsel.tolist(),
                               "n": dets["neuron"][dsel].tolist(),
                               "est_um": [row if np.isfinite(row).all() else None for row in dets["est"][dsel]]},
                "missed": {"s": msel.tolist(), "n": self._spike_neuron[msel].tolist(),
                           "t": self._spike_time[msel].tolist()},
                "missed_total": int(len(missed)),
                "total_spikes": int(b - a), "shown_spikes": int(len(sel)),
                "detections_total": int(db - da), "detections_shown": int(len(dsel))}

    def neuron_detail(self, neuron: int, t_s: float) -> dict[str, Any]:
        session = self._require_truth()
        if not 0 <= neuron < len(session.neurons):
            raise LookupError("no such neuron")
        spikes_of = np.flatnonzero(self._spike_neuron == neuron)
        times = self._spike_time[spikes_of]
        window = 1.0
        lo_idx = np.searchsorted(times, t_s - 2.0, side="left")
        hi_idx = np.searchsorted(times, t_s, side="right")
        rate_now = float(np.count_nonzero((times > t_s - window) & (times <= t_s)) / window)
        recent = times[lo_idx:hi_idx][-200:]
        dets = self._tables()
        final_s = min(t_s, self.final_until_s())
        n_det = int(np.count_nonzero(dets["tp"] & (dets["neuron"] == neuron)
                                     & (dets["sample"] < round(final_s * self.fs))))
        columns = {name: _scalar(session.neurons[name][neuron]) for name in NEURON_COLUMNS}
        return {"id": neuron, "region": str(session.neurons.region[neuron]),
                "cls": str(session.neurons.cell_class[neuron]),
                "xyz_um": session.neurons.xyz_um[neuron].tolist(),
                "ccf_um": session.neurons.ccf_um[neuron].tolist(),
                "base_rate_hz": _scalar(session.neurons["base_rate_hz"][neuron]),
                "amplitude_uv": _scalar(session.neurons["amplitude_uv"][neuron]),
                "snr": _scalar(self.neuron_snr[neuron]), "rate_now_hz": rate_now, "rate_window_s": window,
                "recent_spikes_s": recent.tolist(), "n_spikes": int(len(spikes_of)), "n_detected": n_det,
                "columns": columns}

    def _snippet(self, sample: int, channel: int) -> dict[str, Any]:
        half = int(round(SNIPPET_HALF_MS * self.fs / 1000.0))
        lo = max(0, sample - half)
        hi = min(self.n_samples, sample + half + 1)
        with self._render_lock:
            trace = self._trace_uv_locked(lo, hi)
        half_ch = SNIPPET_CHANNELS // 2
        c0 = int(np.clip(channel - half_ch, 0, self.n_channels - SNIPPET_CHANNELS))
        cols = np.arange(c0, min(self.n_channels, c0 + SNIPPET_CHANNELS))
        window = trace[:, cols].astype(np.float64)
        window = window - np.median(window, axis=0, keepdims=True)
        return {"fs": self.fs, "t0_ms": (lo - sample) * 1000.0 / self.fs,
                "channels": [int(self.channel_ids[c]) for c in cols], "y_um": self.site_xyz[cols, 1].tolist(),
                "uv": _finite_or_none(window), "baseline_subtracted": True}

    def _footprint(self, sample: int) -> list[Any]:
        half = int(round(0.001 * self.fs))
        lo, hi = max(0, sample - half), min(self.n_samples, sample + half + 1)
        with self._render_lock:
            trace = self._trace_uv_locked(lo, hi)
        return _finite_or_none(trace.min(axis=0).astype(np.float64))

    def _region_of_site(self, channel: int) -> str:
        return self.session.placement.region_at(float(self.site_xyz[channel, 1]))

    def event_detail(self, k: int) -> dict[str, Any]:
        self._require_truth()
        dets = self._tables()
        if not 0 <= k < len(dets["sample"]) or dets["sample"][k] >= round(self.final_until_s() * self.fs):
            raise LookupError("no such event")
        tp = bool(dets["tp"][k])
        channel = int(dets["channel"][k])
        sample = int(dets["sample"][k])
        est = dets["est"][k]
        est_ok = bool(np.isfinite(est).all())
        truth = dets["truth_xyz"][k]
        truth_ok = bool(np.isfinite(truth).all())
        null = dets["null"][k]
        neuron = int(dets["neuron"][k]) if tp else None
        error = float(np.linalg.norm(est - truth)) if (tp and est_ok and truth_ok) else None
        snr = _scalar(dets["snr"][k])
        reason = ("matched to simulated neuron %d within the matching tolerance and radius" % neuron) if tp else \
            "no simulated spike matched in time and space: detector crossing without a truth spike"
        return {"index": k, "cls": "tp" if tp else "fp", "t_s": sample / self.fs, "sample": sample,
                "peak_channel": int(self.channel_ids[channel]), "score_sigma": _scalar(dets["score"][k]),
                "neuron_id": neuron,
                "region": str(self.session.neurons.region[neuron]) if tp else self._region_of_site(channel),
                "truth_xyz_um": truth.tolist() if tp and truth_ok else None,
                "estimate_xyz_um": est.tolist() if est_ok else None,
                "error_um": error,
                "null_estimate_xyz_um": null.tolist() if np.isfinite(null).all() else None,
                "amplitude_uv": _scalar(dets["amp_uv"][k]), "snr": snr,
                "snippet": self._snippet(sample, channel), "footprint_uv": self._footprint(sample),
                "reason": reason}

    def missed_detail(self, s: int) -> dict[str, Any]:
        session = self._require_truth()
        if not 0 <= s < len(self._spike_sample):
            raise LookupError("no such spike")
        if self._spike_sample[s] >= round(self.final_until_s() * self.fs):
            raise NotReady("spike is not final yet; processing has not reached it")
        with self._lock:
            matched = bool(self._matched[s])
            channel = int(self._truth_channel[s])
        if matched:
            raise LookupError("spike was detected")
        sample = int(self._spike_sample[s])
        xyz = self._truth_xyz(s, s + 1)[0]
        return {"index": s, "cls": "fn", "t_s": sample / self.fs, "sample": sample,
                "peak_channel": int(self.channel_ids[channel]), "score_sigma": None,
                "neuron_id": int(self._spike_neuron[s]),
                "region": str(session.neurons.region[int(self._spike_neuron[s])]),
                "truth_xyz_um": xyz.tolist(), "estimate_xyz_um": None, "error_um": None,
                "null_estimate_xyz_um": None,
                "amplitude_uv": float(session.neurons["amplitude_uv"][int(self._spike_neuron[s])]),
                "snr": _scalar(self._spike_snr[s]), "snippet": self._snippet(sample, channel),
                "footprint_uv": self._footprint(sample),
                "reason": "simulated spike with no detection matched in time and space"}

    def heatmap(self, t0: float, t1: float, bins: int, view: str) -> dict[str, Any]:
        self._require_truth()
        edges = np.linspace(t0, t1, bins + 1)
        s_edges = np.round(edges * self.fs).astype(np.int64)
        margin = int(round(0.1 * self.fs))
        sos = signal.butter(2, [300.0, 6000.0], btype="bandpass", fs=self.fs, output="sos")
        values = np.zeros((self.n_channels, bins))
        # Contiguous blocks of about half a second: each block is rendered and filtered once, not once per bin.
        block_samples = max(1, int(round(0.5 * self.fs)))
        b0 = 0
        while b0 < bins:
            b1 = max(b0 + 1, int(np.searchsorted(s_edges, s_edges[b0] + block_samples, side="right")) - 1)
            b1 = min(b1, bins)
            lo, hi = int(s_edges[b0]), min(int(s_edges[b1]), self.n_samples)
            if hi > lo:
                w0 = max(0, lo - margin) if view == "filtered" else lo
                with self._render_lock:
                    block = self._trace_uv_locked(w0, hi).astype(np.float64)
                if view == "filtered":
                    block = signal.sosfilt(sos, block, axis=0)
                block = block[lo - w0:]
                for b in range(b0, b1):
                    part = block[int(s_edges[b]) - lo:int(s_edges[b + 1]) - lo]
                    if len(part):
                        values[:, b] = np.take_along_axis(part, np.argmax(np.abs(part), axis=0)[None, :], axis=0)[0]
            b0 = b1
        return {"t0": t0, "t1": t1, "channels": self.channel_ids.tolist(),
                "y_um": self.site_xyz[:, 1].tolist(), "bins": bins, "view": view,
                "values_uv": _finite_or_none(values),
                "kind": "signed extreme per bin",
                "filter": "butterworth 2nd order 300-6000 Hz, causal, with 100 ms context before each block"
                if view == "filtered" else "none"}

    def metrics(self, t1: float | None) -> dict[str, Any]:
        self._require_truth()
        final = self.final_until_s()
        t_end = final if t1 is None else min(max(float(t1), 0.0), final)
        s1 = int(round(t_end * self.fs))
        dets = self._tables()
        nd = int(np.searchsorted(dets["sample"], s1, side="left"))
        ns = int(np.searchsorted(self._spike_sample, s1, side="left"))
        det_to_truth = np.where(dets["truth"][:nd] < ns, dets["truth"][:nd], -1).astype(np.int64)
        truth_to_det = np.full(ns, -1, dtype=np.int64)
        hits = np.flatnonzero(det_to_truth >= 0)
        truth_to_det[det_to_truth[hits]] = hits
        matching = evaluate.Matching(
            det_to_truth=det_to_truth, truth_to_det=truth_to_det, det_sample=dets["sample"][:nd],
            det_channel=dets["channel"][:nd], truth_sample=self._spike_sample[:ns],
            truth_channel=self._truth_channel[:ns], site_xyz_um=self.site_xyz, fs=self.fs,
            tolerance_ms=0.5, radius_um=100.0, n_samples=self.n_samples)
        det_metrics = evaluate.detection_metrics(matching, self._spike_snr[:ns])
        detector = _detector_block(self.controls["detector"], self._detector_note, det_metrics, nd, ns)
        loc = self._localization_block(dets, nd, s1, t_end)
        with self._lock:
            decoder = self.decoder_report
        if decoder is None:
            decoder = {"available": False, "reason": "decoder runs once the whole session is processed",
                       "claim": _DECODER_CLAIM, "results": {}}
        return {"t0": 0.0, "t1": t_end, "reference": "simulator ground truth", "detector": detector,
                "localization": loc, "decoder": decoder}

    def _localization_block(self, dets: dict[str, np.ndarray], nd: int, s1: int, t_end: float) -> dict[str, Any]:
        method = self.controls["localizer"]
        sample = dets["sample"][:nd]
        base = dets["tp"][:nd] & dets["localized"][:nd] & np.isfinite(dets["est"][:nd]).all(axis=1)
        truth = dets["truth_xyz"][:nd]
        est = dets["est"][:nd]
        ok = base & np.isfinite(truth).all(axis=1)
        err = np.linalg.norm(est - truth, axis=1)
        noball = dets["noball"][:nd]
        ok_nb = ok & np.isfinite(noball).all(axis=1)
        err_nb = np.linalg.norm(noball - truth, axis=1)
        err_peak = np.linalg.norm(dets["peak"][:nd] - truth, axis=1)
        null = dets["null"][:nd]
        # Same yardstick as the headline error: distance to truth, on true detections, from a spike-free window.
        null_ok = ok & np.isfinite(null).all(axis=1)
        err_null = np.linalg.norm(null - truth, axis=1)
        null_spread = null[null_ok]
        null_centre = np.median(null_spread, axis=0) if null_spread.shape[0] else None
        null_scatter = np.linalg.norm(null_spread - null_centre, axis=1) if null_centre is not None else np.zeros(0)
        loc_mask = ok & (sample < s1)
        claim = (f"Accuracy against simulator ground truth on {int(loc_mask.sum())} localized true detections "
                 f"({method}, baseline-subtracted, probe micrometres). Not a recording measurement.")
        return {
            "method": method, "baseline_subtracted": True,
            "n": int(loc_mask.sum()), "per_chunk_cap": LOC_CAP_PER_CHUNK,
            "median_um": _median_or_none(err[loc_mask]), "p90_um": _percentile_or_none(err[loc_mask], 90),
            "null_control": {"n": int(null_ok.sum()),
                             "median_um": _median_or_none(err_null[null_ok]),
                             "spread_um": _median_or_none(null_scatter)},
            "spread_um": _spread_um(est[loc_mask], dets["neuron"][:nd][loc_mask]),
            "without_baseline": {"median_um": _median_or_none(err_nb[ok_nb & (sample < s1)])},
            "peak_channel_baseline": {"median_um": _median_or_none(err_peak[loc_mask])},
            "claim": claim, "t1": t_end,
        }


_DECODER_CLAIM = ("Decoding is run on detections matched to simulator units (oracle sorting). It measures what "
                  "the simulated population carries, not a recording result.")


def _detector_block(name: str, note: str, det: dict[str, Any], nd: int, ns: int) -> dict[str, Any]:
    counts = det["counts"]
    chance = det["chance"]
    by_snr = []
    edges = evaluate.SNR_EDGES
    for lo, hi in zip(edges[:-1], edges[1:]):
        label = f"[{lo:g},{hi:g})"
        entry = det["recall_by_snr"].get(label, {"n_truth": 0, "recall": float("nan")})
        by_snr.append({"lo": float(lo), "hi": None if not np.isfinite(hi) else float(hi),
                       "n": int(entry["n_truth"]), "recall": _nan_to_none(entry["recall"])})
    return {"name": name, "note": note, "n_true": ns, "n_detected": nd,
            "tp": int(counts["true_positive"]), "fp": int(counts["false_positive"]),
            "fn": int(counts["missed"]), "precision": _nan_to_none(det["precision"]),
            "recall": _nan_to_none(det["recall"]), "f1": _nan_to_none(det["f1"]),
            "chance_f1": _nan_to_none(chance["f1_mean"]), "recall_by_snr": by_snr,
            "median_abs_timing_error_ms": _nan_to_none(det["median_abs_timing_error_ms"])}


def _decoder_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Map evaluate.decode_report onto the contract: results[name] = {score, chance, unit}."""
    results: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []
    for key, label in (("stimulus_side", "stimulus side"), ("choice", "choice")):
        part = report.get(key, {})
        if part.get("available"):
            results[label] = {"score": _nan_to_none(part["accuracy"]),
                              "chance": _nan_to_none(part["majority_baseline_accuracy"]), "unit": "accuracy"}
        else:
            reasons.append(f"{label}: {part.get('reason', 'not run')}")
    movement = report.get("movement", {})
    if movement.get("available"):
        for name in ("speed", "velocity"):
            results[f"movement {name}"] = {"score": _nan_to_none(movement.get(f"r2_{name}")),
                                           "chance": _nan_to_none(movement.get(f"null_r2_{name}_median")),
                                           "unit": "R^2"}
    else:
        reasons.append(f"movement: {movement.get('reason', 'not run')}")
    available = bool(results)
    return {"available": available, "reason": None if available else "; ".join(reasons),
            "claim": _DECODER_CLAIM, "results": results}


def _labels(priors: PriorSet) -> dict[str, str]:
    if priors.status == "ibl-calibrated":
        priors_text = ("Priors are the ibl-calibrated set, fitted only to the calibration split; "
                       "they are not a validation against any recording.")
    else:
        priors_text = ("Priors are the placeholder set: hand-chosen values that were not fitted to any recording, "
                       "so every number that depends on them is a placeholder.")
    return {
        "anatomy": "Region surfaces are Allen CCFv3 meshes. The probe and neurons are simulated and placed by a "
                   "sampled trajectory; no histology registration was performed.",
        "priors": priors_text,
        "metrics": "Metrics are against simulator ground truth.",
        "flashes": "Flash decay is a display choice, not signal propagation.",
    }


def _region_colors(names: list[str]) -> dict[str, str]:
    """Allen colours from the viewer model file when present; otherwise a fixed palette by sorted name."""
    lookup: dict[str, str] = {}
    if CCF_MODEL_JSON.exists():
        try:
            payload = json.loads(CCF_MODEL_JSON.read_text())
            entries = payload.get("regions", payload) if isinstance(payload, dict) else payload
            if isinstance(entries, list):
                for item in entries:
                    if isinstance(item, dict) and "acronym" in item and "color_hex" in item:
                        lookup[str(item["acronym"])] = str(item["color_hex"])
        except (OSError, ValueError):
            lookup = {}
    return {name: lookup.get(name, REGION_PALETTE[i % len(REGION_PALETTE)]) for i, name in enumerate(names)}


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _nan_to_none(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


class SessionStore:
    """At most ``MAX_HELD_SESSIONS`` sessions. The least recently used finished session is evicted first."""

    def __init__(self, max_held: int = MAX_HELD_SESSIONS) -> None:
        self.max_held = max_held
        self._sessions: OrderedDict[str, FactorySession] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, given: dict[str, Any]) -> FactorySession:
        controls = resolve_controls(given)
        config = controls_to_config(controls)
        session_id = uuid.uuid4().hex
        session = FactorySession(session_id, controls, config, int(controls["seed"]))
        with self._lock:
            while len(self._sessions) >= self.max_held:
                victim = next((sid for sid, s in self._sessions.items() if s.finished), None)
                if victim is None:
                    raise CapacityError("all held sessions are still running; try again when one finishes")
                self._sessions.pop(victim).stop()
            self._sessions[session_id] = session
        session.start()
        return session

    def get(self, session_id: str) -> FactorySession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._sessions.move_to_end(session_id)
            return session

    def clear(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.stop()
            self._sessions.clear()

