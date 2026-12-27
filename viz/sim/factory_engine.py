"""Brain Factory dashboard engine.

The Python factory remains the source of truth. This module calls
``generate_session``, the frozen detector/localizer smoke paths, and factory
``ridge_decode``. It does not simulate spikes or rewrite those algorithms.
Playback, slow motion, and flash decay are view state only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from edge.coords import euclidean_um
from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.session import GeneratedSession
from viz.sim.factory_schema import (
    COORDINATE_FRAME,
    COORDINATE_UNITS,
    SCHEMA_VERSION,
    make_message,
)

ROOT = Path(__file__).resolve().parents[2]
FITTED_PRIORS = ROOT / "edge" / "simfactory" / "fixtures" / "fitted_priors_bf2.json"

DEFAULT_GENERATOR_GT_CHECKSUM = (
    "4b323723bd3f46bb3da02ac8058ac44c4ec0abf221d99b13239aee227e5e420f"
)
DEFAULT_GENERATOR_TRACE_CHECKSUM = (
    "5d68accea1cd55c45c6b8851b521f4cd82c45f1e4b72d580425cb9d7ac2f2a12"
)

DASHBOARD_DURATION_S = 2.0
DISPLAY_HZ = 30.0
MAX_FLASH_EVENTS = 240
MAX_BATCH_EVENTS = 400
MAX_WINDOW_EVENTS = 4000
MAX_SNIPPETS = 64
RATE_WINDOW_S = 0.050
CHANNEL_PREVIEW_SAMPLES = 240
HEATMAP_BINS = 48
NEURON_BUDGET = 256
EVENT_BUDGET = 4000

REGION_COLORS = {
    "VISp": "#4cc9f0",
    "CA1": "#f72585",
    "MOs": "#ffd166",
    "TH": "#80ffdb",
}

BEHAVIOR_MODES = {
    "passive": {
        "id": "passive",
        "label": "Passive / placeholder behavior",
        "available": True,
        "behavior_model": "placeholder",
        "reason": (
            "Mapped to the default factory placeholder behavior: stimulus side "
            "and contrast, choice, wheel position and velocity, lick, and pupil."
        ),
    },
    "ibl_wheel": {
        "id": "ibl_wheel",
        "label": "IBL wheel decision",
        "available": True,
        "behavior_model": "kinematics",
        "reason": (
            "Mapped to the existing kinematics path, which produces stimulus, "
            "choice, wheel position, and wheel velocity. These traces are "
            "synthetic factory output, not recorded IBL trials."
        ),
    },
    "paw_movement": {
        "id": "paw_movement",
        "label": "Paw movement",
        "available": True,
        "behavior_model": "kinematics",
        "reason": (
            "Mapped to the existing kinematics path, which produces paw_speed "
            "in camera pixels per second. There is no separate paw-trajectory "
            "generator."
        ),
    },
    "reaching_latent": {
        "id": "reaching_latent",
        "label": "Reaching-latent",
        "available": False,
        "behavior_model": None,
        "reason": (
            "Unavailable: the existing mouse generator does not produce a "
            "reaching-latent trajectory. Monkey reaching files are not mixed "
            "with mouse priors, and no reaching trace is invented."
        ),
    },
}

UNAVAILABLE_MODES = {
    "synthetic_vs_real_validation": {
        "available": False,
        "reason": (
            "Marked later in the brief. The locked real test split is not loaded."
        ),
    },
    "reaching_latent": BEHAVIOR_MODES["reaching_latent"],
}

ANATOMY_NOTE = (
    "Simplified mouse-brain surface and region volumes in a display layout "
    "around probe_um coordinates. These volumes are not Allen CCF registered "
    "meshes. Region acronyms are labels from the factory priors, not atlas "
    "registration. The existing brain.glb is a stylized human-looking mesh "
    "and is not used as a mouse brain."
)

HONESTY = {
    "simulator": (
        "The Brain Factory is a hierarchical synthetic Neuropixels-style "
        "session generator. It is not a whole brain and not a human model."
    ),
    "anatomy": ANATOMY_NOTE,
    "priors": (
        "Placeholder priors are not calibrated on real data. Fitted priors, "
        "when selected, use the calibration split only; unfitted fields remain "
        "placeholders."
    ),
    "localization": (
        "Localization error is against simulator ground truth only. It is not "
        "real-data localization accuracy. Baseline subtraction and a spike-free "
        "null control are reported with the comparison."
    ),
    "detector": (
        "Detector metrics are against simulator ground truth using "
        "scripts.real_detector.detect_real and frozen_real_detector. They are "
        "not IBL sorter scores and not the MEArec/RTL detector."
    ),
    "decoder": (
        "Decoder scores use factory ridge_decode on synthetic spikes and the "
        "generated behavior target. They are simulator-dependent."
    ),
    "flash": (
        "Spike flashes use a short visualization decay. They are not axonal "
        "propagation and not biological travel pulses."
    ),
    "glow": (
        "Region glow is the population firing rate in a stated 50 ms window, "
        "not an unstated activity field."
    ),
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return value
    return value


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def default_generator_checksums(seed: int = 1) -> dict[str, str]:
    """Reproduce the 1df0d8a default generator. Dashboard settings are unused."""
    session = generate_session(FactoryConfig(), seed=seed)
    return {
        "ground_truth_checksum": session.ground_truth_checksum(),
        "trace_checksum": session.trace_checksum(),
        "factory_version": session.factory_version,
        "calibration_status": session.calibration_status,
        "duration_s": session.config.duration_s,
        "n_spikes": int(session.spikes.times_s.size),
    }


@dataclass
class DashboardControls:
    seed: int = 1
    duration_s: float = DASHBOARD_DURATION_S
    n_neurons: int | None = None
    rate_scale: float = 1.0
    snr_scale: float = 1.0
    noise_uv: float | None = None
    overlap_pair_fraction: float = 0.0
    drift_speed_um_per_s: float | None = None
    dead_channel_fraction: float | None = None
    region_weights: dict[str, float] | None = None
    behavior_mode: str = "passive"
    calibration_choice: str = "placeholder"
    selected_channel: int = 0
    view: str = "compare"
    speed: float = 1.0
    live_generation: bool = True
    show_drift_trail: bool = True
    isolate_region: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "duration_s": self.duration_s,
            "n_neurons": self.n_neurons,
            "rate_scale": self.rate_scale,
            "snr_scale": self.snr_scale,
            "noise_uv": self.noise_uv,
            "overlap_pair_fraction": self.overlap_pair_fraction,
            "drift_speed_um_per_s": self.drift_speed_um_per_s,
            "dead_channel_fraction": self.dead_channel_fraction,
            "region_weights": None if self.region_weights is None else dict(self.region_weights),
            "behavior_mode": self.behavior_mode,
            "calibration_choice": self.calibration_choice,
            "selected_channel": self.selected_channel,
            "view": self.view,
            "speed": self.speed,
            "live_generation": self.live_generation,
            "show_drift_trail": self.show_drift_trail,
            "isolate_region": self.isolate_region,
        }


@dataclass
class PlaybackState:
    running: bool = False
    t_s: float = 0.0
    seq: int = 0
    dropped_frames: int = 0
    late_frames: int = 0
    last_latency_ms: float | None = None
    session_id: str | None = None


class FactoryDashboardEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.controls = DashboardControls()
        self.playback = PlaybackState()
        self.session: GeneratedSession | None = None
        self.score: dict[str, Any] | None = None
        self.detector_events: list[dict[str, Any]] = []
        self.truth_events: list[dict[str, Any]] = []
        self.localizer_by_sample: dict[int, dict[str, Any]] = {}
        self.snippets: dict[str, dict[str, Any]] = {}
        self._last_wall = time.monotonic()
        self._client_queues: dict[int, deque] = {}
        self._next_client = 1
        self.score_error: str | None = None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self._snapshot_locked()

    def manifest(self) -> dict[str, Any]:
        with self.lock:
            self.playback.seq += 1
            return make_message(
                "manifest",
                seq=self.playback.seq,
                t_s=self.playback.t_s,
                session_id=self.playback.session_id,
                payload=self._manifest_payload_locked(),
            )

    def control(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            generate = bool(payload.get("generate"))
            if "seed" in payload:
                self.controls.seed = int(payload["seed"])
            if "duration_s" in payload:
                self.controls.duration_s = float(np.clip(float(payload["duration_s"]), 0.2, 8.0))
            if "n_neurons" in payload:
                value = payload["n_neurons"]
                self.controls.n_neurons = None if value in (None, "", 0) else int(value)
            if "rate_scale" in payload:
                self.controls.rate_scale = float(np.clip(float(payload["rate_scale"]), 0.1, 8.0))
            if "snr_scale" in payload:
                self.controls.snr_scale = float(np.clip(float(payload["snr_scale"]), 0.1, 8.0))
            if "noise_uv" in payload:
                value = payload["noise_uv"]
                self.controls.noise_uv = None if value in (None, "") else float(value)
            if "overlap_pair_fraction" in payload:
                self.controls.overlap_pair_fraction = float(
                    np.clip(float(payload["overlap_pair_fraction"]), 0.0, 1.0)
                )
            if "drift_speed_um_per_s" in payload:
                value = payload["drift_speed_um_per_s"]
                self.controls.drift_speed_um_per_s = None if value in (None, "") else float(value)
            if "dead_channel_fraction" in payload:
                value = payload["dead_channel_fraction"]
                self.controls.dead_channel_fraction = (
                    None if value in (None, "") else float(np.clip(float(value), 0.0, 0.8))
                )
            if "region_weights" in payload:
                weights = payload["region_weights"]
                self.controls.region_weights = None if not weights else {
                    str(key): float(val) for key, val in dict(weights).items()
                }
            if "behavior_mode" in payload:
                mode = str(payload["behavior_mode"])
                if mode not in BEHAVIOR_MODES:
                    raise ValueError(f"unknown behavior mode {mode}")
                if not BEHAVIOR_MODES[mode]["available"]:
                    raise ValueError(BEHAVIOR_MODES[mode]["reason"])
                self.controls.behavior_mode = mode
            if "calibration_choice" in payload:
                choice = str(payload["calibration_choice"])
                if choice not in {"placeholder", "fitted"}:
                    raise ValueError(
                        "calibration_choice must be placeholder or fitted; "
                        "validation mode is not implemented"
                    )
                self.controls.calibration_choice = choice
            if "selected_channel" in payload:
                self.controls.selected_channel = int(payload["selected_channel"])
            if "view" in payload:
                view = str(payload["view"])
                if view not in {"truth", "detector", "compare"}:
                    raise ValueError(f"unknown view {view}")
                self.controls.view = view
            if "speed" in payload:
                self.controls.speed = float(np.clip(float(payload["speed"]), 0.05, 8.0))
            if "live_generation" in payload:
                self.controls.live_generation = bool(payload["live_generation"])
            if "show_drift_trail" in payload:
                self.controls.show_drift_trail = bool(payload["show_drift_trail"])
            if "isolate_region" in payload:
                self.controls.isolate_region = payload["isolate_region"] or None
            if generate or payload.get("reset"):
                self._generate_locked()
            if "running" in payload:
                self.playback.running = bool(payload["running"])
                self._last_wall = time.monotonic()
            if payload.get("pause"):
                self.playback.running = False
            if payload.get("play"):
                if self.session is None:
                    self._generate_locked()
                self.playback.running = True
                self._last_wall = time.monotonic()
            if "seek_s" in payload:
                self._seek_locked(float(payload["seek_s"]))
            if payload.get("step"):
                if self.session is None:
                    self._generate_locked()
                step_s = float(payload.get("step_s") or (1.0 / DISPLAY_HZ))
                self._seek_locked(self.playback.t_s + max(step_s, 0.0))
                self.playback.running = False
            return self._snapshot_locked()

    def step_wall(self, dt_wall_s: float | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        with self.lock:
            now = time.monotonic()
            if dt_wall_s is None:
                dt_wall_s = now - self._last_wall
            self._last_wall = now
            if self.session is None or not self.playback.running:
                self.playback.seq += 1
                latency_ms = (time.perf_counter() - started) * 1000.0
                self.playback.last_latency_ms = latency_ms
                return make_message(
                    "state",
                    seq=self.playback.seq,
                    t_s=self.playback.t_s,
                    session_id=self.playback.session_id,
                    payload=self._state_payload_locked(),
                )
            dt = max(0.0, min(dt_wall_s * self.controls.speed, 0.25))
            t0 = self.playback.t_s
            duration = float(self.session.config.duration_s)
            t1 = min(duration, t0 + dt)
            if t1 >= duration - 1e-12:
                self.playback.running = False
                t1 = duration
            batch = self._window_locked(t0, t1)
            self.playback.t_s = t1
            latency_ms = (time.perf_counter() - started) * 1000.0
            self.playback.last_latency_ms = latency_ms
            if latency_ms > (1000.0 / DISPLAY_HZ) * 1.5:
                self.playback.late_frames += 1
            self.playback.seq += 1
            batch["metrics"] = self._metrics_locked()
            batch["latency_ms"] = latency_ms
            return make_message(
                "batch",
                seq=self.playback.seq,
                t_s=self.playback.t_s,
                session_id=self.playback.session_id,
                payload=batch,
            )

    def window(self, t0: float, t1: float) -> dict[str, Any]:
        with self.lock:
            if self.session is None:
                raise ValueError("no session generated")
            return self._window_locked(float(t0), float(t1))

    def inspect_neuron(self, neuron_id: int) -> dict[str, Any]:
        with self.lock:
            if self.session is None:
                raise ValueError("no session generated")
            neuron = next((item for item in self.session.neurons if item.neuron_id == int(neuron_id)), None)
            if neuron is None:
                raise KeyError(f"unknown neuron {neuron_id}")
            t_s = self.playback.t_s
            spikes = self.session.spikes
            mask = spikes.neuron_ids == neuron.neuron_id
            times = spikes.times_s[mask]
            recent = [float(value) for value in times[times <= t_s][-8:]]
            window = times[(times >= t_s - RATE_WINDOW_S) & (times <= t_s)]
            current_rate = float(window.size / RATE_WINDOW_S)
            drift = self._drift_at_locked(t_s)
            xyz = [
                float(neuron.xyz_um[0]),
                float(neuron.xyz_um[1] + drift),
                float(neuron.xyz_um[2]),
            ]
            return {
                "neuron_id": int(neuron.neuron_id),
                "region": neuron.region,
                "cell_class": neuron.cell_class,
                "waveform_class": neuron.waveform_class,
                "xyz_um": [float(v) for v in neuron.xyz_um],
                "xyz_um_with_drift": xyz,
                "coordinate_frame": COORDINATE_FRAME,
                "units": COORDINATE_UNITS,
                "baseline_rate_hz": float(neuron.baseline_rate_hz),
                "current_rate_hz": current_rate,
                "rate_window_s": RATE_WINDOW_S,
                "recent_spike_times_s": recent,
                "is_background": bool(neuron.is_background),
                "prior_status": neuron.prior_status,
                "t_s": t_s,
            }

    def inspect_event(self, event_id: str) -> dict[str, Any]:
        with self.lock:
            if self.session is None:
                raise ValueError("no session generated")
            event = self._find_event_locked(event_id)
            if event is None:
                raise KeyError(f"unknown event {event_id}")
            snippet = self._snippet_locked(event)
            localization = self._localize_event_locked(event)
            decoder = None if self.score is None else {
                "wheel_velocity": self.score.get("decoder"),
                "paw_speed": self.score.get("decoder_paw_speed"),
            }
            return {
                "event": event,
                "snippet": snippet,
                "localization": localization,
                "detector_classification": event.get("classification"),
                "decoder": decoder,
                "honesty": HONESTY,
            }

    def get_snippet(self, event_id: str) -> dict[str, Any] | None:
        with self.lock:
            cached = self.snippets.get(event_id)
            if cached is not None:
                return dict(cached)
            event = self._find_event_locked(event_id)
            if event is None:
                return None
            return self._snippet_locked(event)

    def register_client(self) -> int:
        with self.lock:
            client_id = self._next_client
            self._next_client += 1
            self._client_queues[client_id] = deque(maxlen=8)
            return client_id

    def unregister_client(self, client_id: int) -> None:
        with self.lock:
            self._client_queues.pop(client_id, None)

    def enqueue_for_clients(self, message: dict[str, Any]) -> None:
        with self.lock:
            for queue in self._client_queues.values():
                if len(queue) == queue.maxlen:
                    self.playback.dropped_frames += 1
                queue.append(message)

    def client_queue_size(self, client_id: int) -> int:
        with self.lock:
            queue = self._client_queues.get(client_id)
            return 0 if queue is None else len(queue)

    def _generate_locked(self) -> None:
        config = self._config_locked()
        session = generate_session(config, seed=self.controls.seed)
        self.session = session
        self.playback.t_s = 0.0
        self.playback.running = bool(self.controls.live_generation)
        self.playback.dropped_frames = 0
        self.playback.late_frames = 0
        self.playback.session_id = (
            f"seed{self.controls.seed}-{session.ground_truth_checksum()[:12]}"
        )
        self.snippets.clear()
        self._index_truth_locked()
        self._score_locked()
        self._last_wall = time.monotonic()
        n_channels = len(session.channel_ids)
        self.controls.selected_channel = int(
            np.clip(self.controls.selected_channel, 0, max(n_channels - 1, 0))
        )

    def _config_locked(self) -> FactoryConfig:
        extra: dict[str, Any] = {}
        mode = BEHAVIOR_MODES[self.controls.behavior_mode]
        extra["behavior_model"] = mode["behavior_model"]
        if self.controls.region_weights:
            extra["region_weights"] = dict(self.controls.region_weights)
        stress_needed = (
            self.controls.rate_scale != 1.0
            or self.controls.overlap_pair_fraction > 0.0
            or self.controls.drift_speed_um_per_s is not None
            or self.controls.dead_channel_fraction is not None
        )
        if stress_needed:
            stress: dict[str, Any] = {"enabled": True, "rate_scale": self.controls.rate_scale}
            if self.controls.overlap_pair_fraction > 0.0:
                stress["overlap_pair_fraction"] = self.controls.overlap_pair_fraction
            if self.controls.drift_speed_um_per_s is not None:
                stress["drift_speed_um_per_s"] = self.controls.drift_speed_um_per_s
            if self.controls.dead_channel_fraction is not None:
                stress["dead_channel_fraction"] = self.controls.dead_channel_fraction
            extra["stress"] = stress
        noise_uv = self.controls.noise_uv
        if self.controls.snr_scale != 1.0:
            # Apply SNR even when the page also sends noise_uv. The placeholder
            # recording prior is 7.5 µV when noise_uv is omitted.
            base_noise = 7.5 if noise_uv is None else float(noise_uv)
            noise_uv = base_noise / self.controls.snr_scale
        priors_path = None
        if self.controls.calibration_choice == "fitted":
            priors_path = str(FITTED_PRIORS)
        return FactoryConfig(
            duration_s=self.controls.duration_s,
            n_neurons=self.controls.n_neurons,
            noise_uv=noise_uv,
            priors_path=priors_path,
            extra=extra,
        )

    def _score_locked(self) -> None:
        self.score = None
        self.score_error = None
        self.detector_events = []
        self.localizer_by_sample = {}
        if self.session is None:
            return
        try:
            from edge.simfactory.smoke import run_detector_smoke, run_localizer_smoke
            from scripts.detect_spikes import match_events
            from scripts.real_detector import frozen_real_detector
        except ImportError as exc:
            self.score_error = (
                f"Frozen detector/localizer scoring did not run: {exc}. "
                "Generation still uses the factory source of truth."
            )
            return
        try:
            detector = run_detector_smoke(self.session)
            localizer = run_localizer_smoke(self.session)
            scored = self._score_payload_locked(detector, localizer)
        except Exception as exc:  # scoring must not invent metrics
            self.score_error = f"Frozen pipeline scoring failed: {exc}"
            return
        self.score = scored
        config = frozen_real_detector(self.session.sample_rate_hz)
        resolvable = np.flatnonzero(self.session.resolvable_mask())
        truth_times = self.session.spikes.times_s[resolvable]
        matches, _metrics = match_events(detector["events"], truth_times, config.detector_config())
        matched_det = {int(row["detection_index"]): int(row["truth_index"]) for row in matches}
        matched_truth = {int(row["truth_index"]): int(row["detection_index"]) for row in matches}
        for index, event in enumerate(detector["events"]):
            sample = int(event.sample)
            t_s = sample / float(self.session.sample_rate_hz)
            classification = "false_positive"
            truth_event_id = None
            neuron_id = None
            xyz = None
            region = "unknown"
            if index in matched_det:
                classification = "true_positive"
                truth_idx = int(resolvable[matched_det[index]])
                truth_event_id = f"gt:{truth_idx}"
                neuron_id = int(self.session.spikes.neuron_ids[truth_idx])
                neuron = self.session.neurons[neuron_id]
                drift = float(self.session.drift_um[min(sample, self.session.drift_um.size - 1)])
                xyz = [
                    float(neuron.xyz_um[0]),
                    float(neuron.xyz_um[1] + drift),
                    float(neuron.xyz_um[2]),
                ]
                region = neuron.region
            site = self.session.electrode_xyz_um[int(event.channel)]
            self.detector_events.append(
                {
                    "event_id": f"det:{index}",
                    "kind": "detected_spike",
                    "t_s": float(t_s),
                    "sample": sample,
                    "channel_id": int(event.channel),
                    "amplitude_uv": float(event.voltage_uv),
                    "normalized_amplitude": float(event.normalized_amplitude),
                    "classification": classification,
                    "ground_truth_event_id": truth_event_id,
                    "neuron_id": neuron_id,
                    "xyz_um": [float(site[0]), float(site[1]), float(site[2])] if xyz is None else xyz,
                    "electrode_xyz_um": [float(site[0]), float(site[1]), float(site[2])],
                    "region_id": region,
                    "coordinate_frame": COORDINATE_FRAME,
                    "units": COORDINATE_UNITS,
                }
            )
        for truth_order, spike_index in enumerate(resolvable):
            if int(truth_order) not in matched_truth:
                event = self.truth_events[int(spike_index)]
                event["classification"] = "false_negative"
            else:
                self.truth_events[int(spike_index)]["classification"] = "true_positive"
                self.truth_events[int(spike_index)]["matched_detection_id"] = (
                    f"det:{matched_truth[int(truth_order)]}"
                )
        for row in localizer.get("events_baseline_subtracted") or []:
            self.localizer_by_sample[int(row["t_sample"])] = dict(row)
        self.score["localization_events"] = localizer.get("events_baseline_subtracted")
        self.score["null_events"] = localizer.get("null_events_baseline_subtracted")
        errors = [
            float(row["error_um"])
            for row in (localizer.get("events_baseline_subtracted") or [])
            if row.get("error_um") is not None
        ]
        self.score["localization_tail_p90_um"] = _percentile(errors, 90.0)
        self.score["localization_errors_um"] = errors

    def _score_payload_locked(self, detector: dict[str, Any], localizer: dict[str, Any]) -> dict[str, Any]:
        resolvable = detector["metrics_vs_resolvable_ground_truth"]
        decoder: dict[str, Any]
        paw = None
        try:
            from edge.simfactory.stress.evaluate import run_ridge_decode

            decoder = run_ridge_decode(self.session, "wheel_velocity")
            if self.session is not None and "paw_speed" in self.session.latent.behavior:
                paw = run_ridge_decode(self.session, "paw_speed")
        except ImportError as exc:
            decoder = {
                "decoder": "edge.simfactory.dynamics.metrics.ridge_decode",
                "target": "wheel_velocity",
                "r2": None,
                "reason": f"factory ridge decoder did not run: {exc}",
            }
        return {
            "detector": {
                "name": detector["detector"],
                "config": detector["detector_config"],
                "f1_vs_resolvable_ground_truth": float(resolvable["f1"]),
                "precision_vs_resolvable_ground_truth": float(resolvable["precision"]),
                "recall_vs_resolvable_ground_truth": float(resolvable["recall"]),
                "n_detections": int(detector["n_detections"]),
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
                "note": localizer["note"],
            },
            "decoder": decoder,
            "decoder_paw_speed": paw,
        }

    def _index_truth_locked(self) -> None:
        self.truth_events = []
        if self.session is None:
            return
        spikes = self.session.spikes
        for index in range(int(spikes.times_s.size)):
            neuron_id = int(spikes.neuron_ids[index])
            neuron = self.session.neurons[neuron_id]
            sample = int(spikes.samples[index])
            drift = float(self.session.drift_um[min(sample, self.session.drift_um.size - 1)])
            self.truth_events.append(
                {
                    "event_id": f"gt:{index}",
                    "kind": "ground_truth_spike",
                    "t_s": float(spikes.times_s[index]),
                    "sample": sample,
                    "neuron_id": neuron_id,
                    "region_id": neuron.region,
                    "xyz_um": [
                        float(neuron.xyz_um[0]),
                        float(neuron.xyz_um[1] + drift),
                        float(neuron.xyz_um[2]),
                    ],
                    "is_background": bool(spikes.is_background[index]),
                    "classification": "unmatched",
                    "coordinate_frame": COORDINATE_FRAME,
                    "units": COORDINATE_UNITS,
                    "amplitude_uv": float(neuron.amplitude_uv),
                }
            )

    def _seek_locked(self, t_s: float) -> None:
        if self.session is None:
            self.playback.t_s = 0.0
            return
        duration = float(self.session.config.duration_s)
        self.playback.t_s = float(np.clip(t_s, 0.0, duration))
        self.playback.running = False

    def _snapshot_locked(self) -> dict[str, Any]:
        payload = self._manifest_payload_locked()
        payload["playback"] = {
            "running": self.playback.running,
            "t_s": self.playback.t_s,
            "seq": self.playback.seq,
            "speed": self.controls.speed,
        }
        payload["metrics"] = self._metrics_locked()
        payload["controls"] = self.controls.to_dict()
        return payload

    def _manifest_payload_locked(self) -> dict[str, Any]:
        session = self.session
        neurons = []
        regions = []
        electrodes = []
        summary = None
        checksums = None
        drift = None
        if session is not None:
            summary = session.summary()
            checksums = {
                "ground_truth_checksum": session.ground_truth_checksum(),
                "trace_checksum": session.trace_checksum(),
            }
            for neuron in session.neurons[:NEURON_BUDGET]:
                neurons.append(
                    {
                        "neuron_id": int(neuron.neuron_id),
                        "region": neuron.region,
                        "xyz_um": [float(v) for v in neuron.xyz_um],
                        "cell_class": neuron.cell_class,
                        "waveform_class": neuron.waveform_class,
                        "baseline_rate_hz": float(neuron.baseline_rate_hz),
                        "amplitude_uv": float(neuron.amplitude_uv),
                        "is_background": bool(neuron.is_background),
                        "prior_status": neuron.prior_status,
                        "coordinate_frame": COORDINATE_FRAME,
                        "units": COORDINATE_UNITS,
                    }
                )
            regions = self._region_volumes_locked()
            electrodes = [
                {
                    "channel_id": int(site.channel_id),
                    "xyz_um": [float(v) for v in site.xyz_um],
                    "label": site.label,
                    "dead": bool(session.channels.dead[site.channel_id]),
                    "coordinate_frame": COORDINATE_FRAME,
                    "units": COORDINATE_UNITS,
                }
                for site in session.probe.sites
            ]
            step = max(1, int(session.drift_um.size // 200))
            drift = {
                "t_s": [
                    float(i / session.sample_rate_hz)
                    for i in range(0, int(session.drift_um.size), step)
                ],
                "drift_um": [float(session.drift_um[i]) for i in range(0, int(session.drift_um.size), step)],
                "note": "Probe-relative drift of neuron y, downsampled for display.",
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "factory_version": None if session is None else session.factory_version,
            "calibration_status": None if session is None else session.calibration_status,
            "priors_version": None if session is None else session.priors_version,
            "session_id": self.playback.session_id,
            "summary": summary,
            "checksums": checksums,
            "neurons": neurons,
            "n_neurons": len(neurons),
            "neuron_budget": NEURON_BUDGET,
            "event_budget": EVENT_BUDGET,
            "regions": regions,
            "electrodes": electrodes,
            "probe": None if session is None else session.probe.to_dict(),
            "drift": drift,
            "behavior_modes": BEHAVIOR_MODES,
            "unavailable_modes": UNAVAILABLE_MODES,
            "honesty": HONESTY,
            "anatomy": {
                "kind": "simplified_mouse_region_volumes",
                "registered_allen_meshes": False,
                "human_mesh_used": False,
                "coordinate_frame": COORDINATE_FRAME,
                "units": COORDINATE_UNITS,
                "note": ANATOMY_NOTE,
            },
            "score_error": self.score_error,
            "controls": self.controls.to_dict(),
        }

    def _region_volumes_locked(self) -> list[dict[str, Any]]:
        if self.session is None:
            return []
        grouped: dict[str, list[np.ndarray]] = {}
        for neuron in self.session.neurons:
            grouped.setdefault(neuron.region, []).append(np.asarray(neuron.xyz_um, dtype=np.float64))
        volumes = []
        for region, points in grouped.items():
            arr = np.vstack(points)
            center = np.mean(arr, axis=0)
            radii = np.maximum(np.std(arr, axis=0) * 2.4, np.array([18.0, 28.0, 18.0]))
            volumes.append(
                {
                    "region_id": region,
                    "label": f"{region} simplified volume",
                    "center_um": [float(v) for v in center],
                    "radii_um": [float(v) for v in radii],
                    "color": REGION_COLORS.get(region, "#c9d6df"),
                    "n_neurons": int(arr.shape[0]),
                    "registered": False,
                    "note": "Envelope of sampled factory neurons; not an Allen mesh.",
                    "coordinate_frame": COORDINATE_FRAME,
                    "units": COORDINATE_UNITS,
                }
            )
        return volumes

    def _metrics_locked(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            "generated_spikes": 0 if self.session is None else int(self.session.spikes.times_s.size),
            "detected_events": len(self.detector_events),
            "precision": None,
            "recall": None,
            "f1": None,
            "metric_reference": "simulator_ground_truth",
            "localization_median_um": None,
            "localization_tail_p90_um": None,
            "localization_baseline_subtraction": True,
            "localization_null_spread_um": None,
            "decoder_r2": None,
            "decoder_target": None,
            "t_s": self.playback.t_s,
            "speed": self.controls.speed,
            "dropped_frames": self.playback.dropped_frames,
            "late_frames": self.playback.late_frames,
            "backend_latency_ms": self.playback.last_latency_ms,
            "score_error": self.score_error,
            "honesty": HONESTY,
        }
        if self.score is None:
            return metrics
        detector = self.score.get("detector") or {}
        localization = self.score.get("localization") or {}
        decoder = self.score.get("decoder") or {}
        metrics.update(
            {
                "precision": detector.get("precision_vs_resolvable_ground_truth"),
                "recall": detector.get("recall_vs_resolvable_ground_truth"),
                "f1": detector.get("f1_vs_resolvable_ground_truth"),
                "detected_events": detector.get("n_detections", len(self.detector_events)),
                "localization_median_um": localization.get("baseline_subtracted_median_error_um"),
                "localization_raw_median_um": localization.get("raw_median_error_um"),
                "localization_tail_p90_um": self.score.get("localization_tail_p90_um"),
                "localization_null_spread_um": localization.get("null_baseline_subtracted_spread_um"),
                "localization_null_n": localization.get("null_baseline_subtracted_n"),
                "decoder_r2": decoder.get("r2"),
                "decoder_target": decoder.get("target"),
                "decoder_paw_r2": None
                if not self.score.get("decoder_paw_speed")
                else self.score["decoder_paw_speed"].get("r2"),
            }
        )
        return metrics

    def _state_payload_locked(self) -> dict[str, Any]:
        return {
            "playback": {
                "running": self.playback.running,
                "t_s": self.playback.t_s,
                "speed": self.controls.speed,
            },
            "metrics": self._metrics_locked(),
            "controls": self.controls.to_dict(),
            "frames": self._frames_locked(self.playback.t_s),
        }

    def _window_locked(self, t0: float, t1: float) -> dict[str, Any]:
        view = self.controls.view
        truth = [
            event
            for event in self.truth_events
            if t0 < event["t_s"] <= t1 or (t0 == 0.0 and event["t_s"] == 0.0)
        ]
        detected = [event for event in self.detector_events if t0 < event["t_s"] <= t1]
        if view == "truth":
            detected = []
        elif view == "detector":
            truth = []
        events = (truth + detected)[:MAX_WINDOW_EVENTS]
        flashes = events[:MAX_FLASH_EVENTS]
        aggregated = len(events) > MAX_FLASH_EVENTS
        return {
            "t0_s": float(t0),
            "t1_s": float(t1),
            "view": view,
            "truth_events": truth[:MAX_BATCH_EVENTS],
            "detector_events": detected[:MAX_BATCH_EVENTS],
            "flash_events": flashes,
            "flash_count_capped": aggregated,
            "flash_cap": MAX_FLASH_EVENTS,
            "flash_note": HONESTY["flash"],
            "region_rates": self._region_rates_locked(t1),
            "frames": self._frames_locked(t1),
            "n_truth_in_window": len(truth),
            "n_detector_in_window": len(detected),
        }

    def _region_rates_locked(self, t_s: float) -> dict[str, Any]:
        rates: dict[str, float] = {}
        counts: dict[str, int] = {}
        n_by_region: dict[str, int] = {}
        if self.session is None:
            return {"window_s": RATE_WINDOW_S, "rates_hz": rates, "note": HONESTY["glow"]}
        for neuron in self.session.neurons:
            if neuron.is_background:
                continue
            n_by_region[neuron.region] = n_by_region.get(neuron.region, 0) + 1
        t0 = max(0.0, t_s - RATE_WINDOW_S)
        for event in self.truth_events:
            if event["is_background"]:
                continue
            if t0 <= event["t_s"] <= t_s:
                counts[event["region_id"]] = counts.get(event["region_id"], 0) + 1
        for region, n_neurons in n_by_region.items():
            rates[region] = float(counts.get(region, 0) / max(RATE_WINDOW_S * n_neurons, 1e-9))
        return {
            "window_s": RATE_WINDOW_S,
            "rates_hz": rates,
            "note": HONESTY["glow"],
        }

    def _frames_locked(self, t_s: float) -> dict[str, Any]:
        if self.session is None:
            return {}
        latent = self.session.latent
        idx = int(np.clip(np.searchsorted(latent.t_s, t_s, side="right") - 1, 0, len(latent.t_s) - 1))
        # Downsample latent/behavior to ~100 Hz equivalent by striding the 1 kHz grid.
        stride = max(1, int(round(latent.t_s.size / max(self.session.config.duration_s * 100.0, 1.0))))
        sl = slice(0, idx + 1, stride)
        behavior = {
            name: [float(v) for v in np.asarray(series)[sl]]
            for name, series in latent.behavior.items()
        }
        frames = {
            "t_s": [float(v) for v in latent.t_s[sl]],
            "latent_index": idx,
            "global_factors": {
                name: [float(v) for v in np.asarray(series)[sl]]
                for name, series in latent.global_factors.items()
            },
            "region_factors": {
                name: [float(v) for v in np.asarray(series)[sl]]
                for name, series in latent.region_factors.items()
            },
            "behavior": behavior,
            "behavior_units": self._behavior_units_locked(),
            "channel_preview": self._channel_preview_locked(t_s),
            "heatmap": self._heatmap_locked(t_s),
            "downsample_note": (
                "Latent and behavior frames are downsampled for display. "
                "The browser does not receive every 30 kHz sample for every channel."
            ),
        }
        return frames

    def _behavior_units_locked(self) -> dict[str, str]:
        units = {
            "stimulus_side": "signed side",
            "stimulus_contrast": "contrast",
            "choice": "signed choice",
            "wheel_position": "integrated factory units",
            "wheel_velocity": "factory units",
            "lick": "event",
            "pupil": "placeholder proxy",
        }
        if self.controls.behavior_mode in {"ibl_wheel", "paw_movement"}:
            units.update(
                {
                    "wheel_velocity": "rad/s",
                    "paw_speed": "pixel/s",
                    "pupil": "pixel",
                    "latent_prep": "latent",
                    "latent_movement": "latent",
                }
            )
        return units

    def _channel_preview_locked(self, t_s: float) -> dict[str, Any]:
        session = self.session
        assert session is not None
        channel = int(np.clip(self.controls.selected_channel, 0, session.trace_uv.shape[1] - 1))
        sample = int(np.clip(round(t_s * session.sample_rate_hz), 0, session.trace_uv.shape[0] - 1))
        half = CHANNEL_PREVIEW_SAMPLES // 2
        start = max(0, sample - half)
        stop = min(session.trace_uv.shape[0], start + CHANNEL_PREVIEW_SAMPLES)
        values = np.asarray(session.trace_uv[start:stop, channel], dtype=np.float64)
        return {
            "channel_id": channel,
            "t0_sample": start,
            "sample_rate_hz": float(session.sample_rate_hz),
            "voltages_uv": [float(v) for v in values],
            "note": "Selected-channel preview, not a full 30 kHz multichannel stream.",
        }

    def _heatmap_locked(self, t_s: float) -> dict[str, Any]:
        session = self.session
        assert session is not None
        sample = int(np.clip(round(t_s * session.sample_rate_hz), 0, session.trace_uv.shape[0] - 1))
        span = int(round(0.080 * session.sample_rate_hz))
        start = max(0, sample - span)
        stop = min(session.trace_uv.shape[0], sample + 1)
        chunk = np.asarray(session.trace_uv[start:stop], dtype=np.float64)
        if chunk.size == 0:
            return {"bins": [], "note": "empty heatmap"}
        bins = min(HEATMAP_BINS, chunk.shape[0])
        edges = np.linspace(0, chunk.shape[0], bins + 1, dtype=int)
        heat = []
        for i in range(bins):
            sl = chunk[edges[i] : max(edges[i] + 1, edges[i + 1])]
            heat.append([float(v) for v in np.max(np.abs(sl), axis=0)])
        return {
            "t0_s": start / session.sample_rate_hz,
            "t1_s": stop / session.sample_rate_hz,
            "n_channels": int(chunk.shape[1]),
            "abs_peak_uv": heat,
            "note": "Channel-by-time heatmap of absolute peak voltage in 80 ms, downsampled.",
        }

    def _drift_at_locked(self, t_s: float) -> float:
        if self.session is None:
            return 0.0
        sample = int(np.clip(round(t_s * self.session.sample_rate_hz), 0, self.session.drift_um.size - 1))
        return float(self.session.drift_um[sample])

    def _find_event_locked(self, event_id: str) -> dict[str, Any] | None:
        for event in self.truth_events:
            if event["event_id"] == event_id:
                return event
        for event in self.detector_events:
            if event["event_id"] == event_id:
                return event
        return None

    def _snippet_locked(self, event: dict[str, Any]) -> dict[str, Any]:
        event_id = str(event["event_id"])
        cached = self.snippets.get(event_id)
        if cached is not None:
            return dict(cached)
        from edge.snippets import extract_snippet

        session = self.session
        assert session is not None
        snippet = extract_snippet(
            np.asarray(session.trace_uv, dtype=np.float64),
            int(event["sample"]),
            session.probe,
            event_id=0,
            sample_rate_hz=session.sample_rate_hz,
        )
        voltages = np.asarray(snippet.voltages_uv, dtype=np.float64)
        peak_channel = int(np.argmax(np.max(np.abs(voltages), axis=0)))
        footprint = [float(v) for v in np.max(np.abs(voltages), axis=0)]
        pre = voltages[: max(5, snippet.n_pre - 12)]
        noise = float(np.median(np.abs(pre - np.median(pre))) / 0.6744897501960817) if pre.size else None
        amplitude = float(voltages[snippet.n_pre, peak_channel])
        snr = None if not noise else abs(amplitude) / max(noise, 1e-9)
        payload = {
            "event_id": event_id,
            "sample_rate_hz": float(snippet.sample_rate_hz),
            "channel_ids": [int(v) for v in snippet.channel_ids],
            "t0_sample": int(snippet.t0_sample),
            "t_sample": int(snippet.t_sample),
            "voltages_uv": voltages.tolist(),
            "peak_channel": peak_channel,
            "amplitude_uv": amplitude,
            "snr": snr,
            "footprint_abs_uv": footprint,
            "units": "microvolt",
        }
        self.snippets[event_id] = payload
        if len(self.snippets) > MAX_SNIPPETS:
            extra = list(self.snippets)[:-MAX_SNIPPETS]
            for key in extra:
                self.snippets.pop(key, None)
        return dict(payload)

    def _localize_event_locked(self, event: dict[str, Any]) -> dict[str, Any]:
        sample = int(event["sample"])
        cached = self.localizer_by_sample.get(sample)
        truth = event.get("xyz_um") if event.get("kind") == "ground_truth_spike" else None
        if event.get("ground_truth_event_id"):
            gt = self._find_event_locked(str(event["ground_truth_event_id"]))
            if gt is not None:
                truth = gt.get("xyz_um")
        result = {
            "available": False,
            "baseline_subtraction": True,
            "truth_xyz_um": truth,
            "estimate_xyz_um": None,
            "error_um": None,
            "null_control": None if self.score is None else {
                "null_baseline_subtracted_spread_um": (self.score.get("localization") or {}).get(
                    "null_baseline_subtracted_spread_um"
                ),
                "null_n": (self.score.get("localization") or {}).get("null_baseline_subtracted_n"),
                "note": "Spike-free null control from the factory localizer smoke path.",
            },
            "note": HONESTY["localization"],
            "coordinate_frame": COORDINATE_FRAME,
            "units": COORDINATE_UNITS,
        }
        if cached is not None:
            result.update(
                {
                    "available": bool(cached.get("available")),
                    "estimate_xyz_um": cached.get("xyz_um"),
                    "truth_xyz_um": cached.get("truth_xyz_um") or truth,
                    "error_um": cached.get("error_um"),
                    "source": "run_localizer_smoke isolated-event table",
                }
            )
            return result
        try:
            from edge.localize import AmplitudeLocalizer
            from edge.simfactory.smoke import subtract_pre_event_baseline
            from edge.snippets import extract_snippet
        except ImportError as exc:
            result["reason"] = f"localizer unavailable: {exc}"
            return result
        session = self.session
        assert session is not None
        snippet = extract_snippet(
            np.asarray(session.trace_uv, dtype=np.float64),
            sample,
            session.probe,
            event_id=0,
            sample_rate_hz=session.sample_rate_hz,
            ground_truth_xyz_um=None if truth is None else tuple(truth),
        )
        snippet = subtract_pre_event_baseline(snippet)
        estimate = AmplitudeLocalizer().estimate(snippet)
        error = None
        if estimate.available and estimate.xyz_um is not None and truth is not None:
            error = float(euclidean_um(estimate.xyz_um, tuple(truth)))
        result.update(
            {
                "available": bool(estimate.available),
                "estimate_xyz_um": None if estimate.xyz_um is None else [float(v) for v in estimate.xyz_um],
                "error_um": error,
                "source": "AmplitudeLocalizer on demand with baseline subtraction",
            }
        )
        return result


ENGINE = FactoryDashboardEngine()
