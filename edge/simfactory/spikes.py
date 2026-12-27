"""Point-process spike generation with refractory and burst history.

Sparse neuron-to-neuron coupling is omitted in slice 1. The intensity function
accepts an optional coupling term so a later phase can add it without changing
the spike table contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edge.simfactory.latent import LatentTrajectory
from edge.simfactory.population import NeuronRecord


COUPLING_IMPLEMENTED = False
COUPLING_NOTE = (
    "Sparse neuron-to-neuron coupling is not implemented in slice 1. "
    "Population correlation comes from shared global and region latent factors."
)


@dataclass
class SpikeTable:
    times_s: np.ndarray
    samples: np.ndarray
    neuron_ids: np.ndarray
    is_background: np.ndarray

    def checksum_bytes(self) -> bytes:
        parts = [
            np.ascontiguousarray(self.times_s, dtype=np.float64).tobytes(),
            np.ascontiguousarray(self.samples, dtype=np.int64).tobytes(),
            np.ascontiguousarray(self.neuron_ids, dtype=np.int32).tobytes(),
        ]
        return b"".join(parts)


def _latent_index(latent: LatentTrajectory, t_s: float) -> int:
    idx = int(np.clip(np.searchsorted(latent.t_s, t_s, side="right") - 1, 0, len(latent.t_s) - 1))
    return idx


def default_latent_drive(
    neuron: NeuronRecord,
    latent: LatentTrajectory,
    t_s: float,
) -> float:
    idx = _latent_index(latent, t_s)
    region_series = latent.region_factors.get(neuron.region)
    region_term = 0.0 if region_series is None else float(region_series[idx])
    shared = latent.global_factors.get("shared_rate")
    global_term = 0.0 if shared is None else float(shared[idx])
    stim_side = latent.behavior.get("stimulus_side")
    stim_contrast = latent.behavior.get("stimulus_contrast")
    wheel = latent.behavior.get("wheel_velocity")
    stim_term = 0.0
    if stim_side is not None and stim_contrast is not None:
        stim_term = float(stim_side[idx]) * float(stim_contrast[idx])
    move_term = 0.0 if wheel is None else float(wheel[idx])
    return (
        neuron.global_weight * global_term
        + neuron.region_weight * region_term
        + neuron.stim_weight * stim_term
        + neuron.move_weight * move_term
    )


def instantaneous_rate_hz(
    neuron: NeuronRecord,
    latent: LatentTrajectory,
    t_s: float,
    *,
    time_since_spike_s: float,
    coupling_hz: float = 0.0,
    drive: float | None = None,
) -> float:
    """Conditional intensity. ``coupling_hz`` is reserved for a later phase."""
    if drive is None:
        drive = default_latent_drive(neuron, latent, t_s)
    rate = neuron.baseline_rate_hz * float(np.exp(np.clip(drive, -3.0, 3.0)))
    refractory_s = neuron.refractory_ms / 1000.0
    if time_since_spike_s < refractory_s:
        return 0.0
    recovery = 1.0 - np.exp(
        -(time_since_spike_s - refractory_s) / max(neuron.recovery_tau_ms / 1000.0, 1e-6)
    )
    rate *= float(recovery)
    if 0.0 < time_since_spike_s <= neuron.burst_window_ms / 1000.0:
        rate *= neuron.burst_gain
    rate += float(coupling_hz)
    return float(max(rate, 0.0))


def generate_spikes(
    rng: np.random.Generator,
    neurons: list[NeuronRecord],
    latent: LatentTrajectory,
    *,
    duration_s: float,
    sample_rate_hz: float,
    bin_s: float = 0.001,
    drive_fn=None,
) -> SpikeTable:
    """Generate exact spike times from a binned inhomogeneous point process."""
    n_bins = max(1, int(np.ceil(duration_s / bin_s)))
    times: list[float] = []
    neuron_ids: list[int] = []
    background: list[bool] = []

    for neuron in neurons:
        last_spike = -1e9
        for bin_index in range(n_bins):
            t0 = bin_index * bin_s
            if t0 >= duration_s:
                break
            t_mid = min(duration_s, t0 + 0.5 * bin_s)
            drive = None if drive_fn is None else float(drive_fn(neuron, latent, t_mid))
            rate = instantaneous_rate_hz(
                neuron,
                latent,
                t_mid,
                time_since_spike_s=t_mid - last_spike,
                drive=drive,
            )
            width = min(bin_s, duration_s - t0)
            probability = 1.0 - np.exp(-rate * width)
            if rng.random() < probability:
                t_spike = t0 + float(rng.random()) * width
                times.append(t_spike)
                neuron_ids.append(neuron.neuron_id)
                background.append(neuron.is_background)
                last_spike = t_spike

    if not times:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int64)
        empty_n = np.zeros(0, dtype=np.int32)
        empty_b = np.zeros(0, dtype=bool)
        return SpikeTable(empty_f, empty_i, empty_n, empty_b)

    order = np.argsort(np.asarray(times), kind="mergesort")
    times_s = np.asarray(times, dtype=np.float64)[order]
    samples = np.clip(
        np.rint(times_s * sample_rate_hz).astype(np.int64),
        0,
        max(0, int(round(duration_s * sample_rate_hz)) - 1),
    )
    ids = np.asarray(neuron_ids, dtype=np.int32)[order]
    is_bg = np.asarray(background, dtype=bool)[order]
    return SpikeTable(times_s, samples, ids, is_bg)
