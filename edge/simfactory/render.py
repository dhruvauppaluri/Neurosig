"""Chunked waveform rendering through edge.forward amplitude-decay models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edge.forward import predicted_amplitude_patterns
from edge.simfactory.config import FactoryConfig
from edge.simfactory.population import NeuronRecord
from edge.simfactory.priors import CalibrationTable, RecordingPrior
from edge.simfactory.spikes import SpikeTable
from edge.simfactory.waveforms import neuron_template
from edge.types import ElectrodeArray


@dataclass
class ChannelState:
    dead: np.ndarray
    noisy: np.ndarray
    gain: np.ndarray
    offset_uv: np.ndarray

    def to_dict(self) -> dict[str, list]:
        return {
            "dead": self.dead.astype(int).tolist(),
            "noisy": self.noisy.astype(int).tolist(),
            "gain": self.gain.astype(float).tolist(),
            "offset_uv": self.offset_uv.astype(float).tolist(),
        }


@dataclass
class ArtifactEvent:
    t_sample: int
    amplitude_uv: float
    width_samples: int


def sample_channel_state(
    rng: np.random.Generator,
    n_channels: int,
    prior: RecordingPrior,
    enabled: bool,
    *,
    dead_channel_fraction: float | None = None,
    noisy_channel_fraction: float | None = None,
    gain_std: float | None = None,
    offset_uv_std: float | None = None,
) -> ChannelState:
    dead = np.zeros(n_channels, dtype=bool)
    noisy = np.zeros(n_channels, dtype=bool)
    gain = np.ones(n_channels, dtype=np.float64)
    offset = np.zeros(n_channels, dtype=np.float64)
    if not enabled:
        return ChannelState(dead, noisy, gain, offset)
    dead_fraction = (
        prior.dead_channel_fraction if dead_channel_fraction is None else float(dead_channel_fraction)
    )
    noisy_fraction = (
        prior.noisy_channel_fraction
        if noisy_channel_fraction is None
        else float(noisy_channel_fraction)
    )
    gain_scale = prior.gain_std if gain_std is None else float(gain_std)
    offset_scale = prior.offset_uv_std if offset_uv_std is None else float(offset_uv_std)
    n_dead = int(round(dead_fraction * n_channels))
    n_noisy = int(round(noisy_fraction * n_channels))
    if n_dead:
        dead[rng.choice(n_channels, size=min(n_dead, n_channels), replace=False)] = True
    live = np.flatnonzero(~dead)
    if n_noisy and live.size:
        pick = rng.choice(live, size=min(n_noisy, live.size), replace=False)
        noisy[pick] = True
    gain = 1.0 + rng.normal(0.0, gain_scale, size=n_channels)
    offset = rng.normal(0.0, offset_scale, size=n_channels)
    gain[dead] = 0.0
    return ChannelState(dead, noisy, gain, offset)


def sample_artifacts(
    rng: np.random.Generator,
    *,
    n_samples: int,
    sample_rate_hz: float,
    prior: RecordingPrior,
    enabled: bool,
) -> list[ArtifactEvent]:
    if not enabled:
        return []
    n_events = int(rng.poisson(prior.artifact_rate_hz * (n_samples / sample_rate_hz)))
    events = []
    width = max(4, int(round(0.0015 * sample_rate_hz)))
    for _ in range(n_events):
        events.append(
            ArtifactEvent(
                t_sample=int(rng.integers(0, n_samples)),
                amplitude_uv=float(prior.artifact_amplitude_uv * rng.uniform(0.6, 1.4)),
                width_samples=width,
            )
        )
    return events


def drift_trajectory_um(
    rng: np.random.Generator,
    *,
    n_samples: int,
    sample_rate_hz: float,
    prior: RecordingPrior,
    enabled: bool,
    speed_um_per_s: float | None = None,
    direction: float | None = None,
    wobble_um: float | None = None,
) -> np.ndarray:
    """Axial neuron-versus-probe drift in micrometers, one value per sample."""
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    if not enabled:
        return np.zeros(n_samples, dtype=np.float64)
    sampled_direction = 1.0 if rng.random() < 0.5 else -1.0
    sampled_speed = sampled_direction * prior.drift_um_per_s * float(rng.uniform(0.5, 1.5))
    wobble_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    if direction is None and speed_um_per_s is None:
        speed = sampled_speed
    else:
        sign = sampled_direction if direction is None else (1.0 if float(direction) >= 0 else -1.0)
        magnitude = (
            abs(sampled_speed) if speed_um_per_s is None else abs(float(speed_um_per_s))
        )
        speed = sign * magnitude
    wobble_amp = prior.drift_wobble_um if wobble_um is None else float(wobble_um)
    wobble = wobble_amp * np.sin(2.0 * np.pi * 0.7 * t + wobble_phase)
    return speed * t + wobble


def _round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    return np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5))


def quantize_adc(
    voltages_uv: np.ndarray,
    *,
    bits: int,
    full_scale_uv: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional 16-bit ADC using the project's ±full-scale convention."""
    code_min = -(1 << (bits - 1))
    code_max = (1 << (bits - 1)) - 1
    lsb = (2.0 * full_scale_uv) / (1 << bits)
    rounded = _round_half_away_from_zero(voltages_uv / lsb)
    saturated = (rounded < code_min) | (rounded > code_max)
    codes = np.clip(rounded, code_min, code_max)
    reconstructed = codes.astype(np.float64) * lsb
    return reconstructed, saturated


def _add_kernel(
    chunk: np.ndarray,
    chunk_start: int,
    sample: int,
    peak_index: int,
    kernel: np.ndarray,
    scaled_channels: np.ndarray,
) -> None:
    n_kernel = kernel.shape[0]
    start = int(sample) - int(peak_index)
    stop = start + n_kernel
    src_start = 0
    dst_start = start - chunk_start
    if dst_start < 0:
        src_start = -dst_start
        dst_start = 0
    src_stop = n_kernel
    dst_stop = stop - chunk_start
    if dst_stop > chunk.shape[0]:
        src_stop -= dst_stop - chunk.shape[0]
        dst_stop = chunk.shape[0]
    if dst_stop <= dst_start or src_stop <= src_start:
        return
    chunk[dst_start:dst_stop, :] += (
        scaled_channels[:, None] * kernel[src_start:src_stop][None, :]
    ).T


NOISE_TILE_SAMPLES = 1024


def _tile_rng(noise_seed: int, tile_index: int) -> np.random.Generator:
    sequence = np.random.SeedSequence([int(noise_seed), int(tile_index), 0xC0FFEE])
    return np.random.default_rng(sequence)


def render_trace_chunked(
    *,
    config: FactoryConfig,
    array: ElectrodeArray,
    neurons: list[NeuronRecord],
    spikes: SpikeTable,
    drift_um: np.ndarray,
    channels: ChannelState,
    artifacts: list[ArtifactEvent],
    noise_seed: int,
    recording_prior: RecordingPrior,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Render spikes, drift, defects, correlated noise, artifacts, optional ADC."""
    n_samples = config.n_samples
    n_channels = array.n_channels
    dtype = np.float32 if config.output_dtype == "float32" else np.float64
    if out is None:
        trace = np.zeros((n_samples, n_channels), dtype=np.float64)
    else:
        trace = out
        if trace.shape != (n_samples, n_channels):
            raise ValueError("output buffer shape does not match session")
        trace[:] = 0.0

    electrodes = array.xyz_um()
    templates = {neuron.neuron_id: neuron_template(neuron, config.sample_rate_hz) for neuron in neurons}
    neuron_by_id = {neuron.neuron_id: neuron for neuron in neurons}
    noise_uv = float(config.noise_uv if config.noise_uv is not None else recording_prior.noise_uv)

    # Precompute per-spike spatial gains at the drifted position.
    spike_gains: list[np.ndarray] = []
    spike_kernels: list[tuple[np.ndarray, int]] = []
    for sample, neuron_id in zip(spikes.samples, spikes.neuron_ids):
        neuron = neuron_by_id[int(neuron_id)]
        xyz = np.array(neuron.xyz_um, dtype=np.float64)
        xyz[1] += float(drift_um[int(sample)])
        gains = predicted_amplitude_patterns(
            xyz[None, :],
            electrodes,
            lambda_um=config.lambda_um,
            model=config.amplitude_model,
        )[0]
        peak = float(np.max(gains))
        if peak <= 0:
            scaled = np.zeros(n_channels, dtype=np.float64)
        else:
            scaled = neuron.amplitude_uv * gains / peak
        spike_gains.append(scaled)
        spike_kernels.append(templates[int(neuron_id)])

    kernel_span = max((kernel.shape[0] for kernel, _ in templates.values()), default=8)

    chunk = int(config.chunk_samples)
    for chunk_start in range(0, n_samples, chunk):
        chunk_stop = min(n_samples, chunk_start + chunk)
        view = trace[chunk_start:chunk_stop]
        for index, sample in enumerate(spikes.samples):
            kernel, peak_index = spike_kernels[index]
            if int(sample) + (kernel.shape[0] - peak_index) < chunk_start:
                continue
            if int(sample) - peak_index >= chunk_stop:
                continue
            _add_kernel(
                view,
                chunk_start,
                int(sample),
                peak_index,
                kernel,
                spike_gains[index],
            )

        n_chunk = chunk_stop - chunk_start
        white = np.empty((n_chunk, n_channels), dtype=np.float64)
        # Fixed-size noise tiles keep the trace independent of render chunk size.
        sample = chunk_start
        while sample < chunk_stop:
            tile_index = sample // NOISE_TILE_SAMPLES
            tile_start = tile_index * NOISE_TILE_SAMPLES
            tile_stop = min(n_samples, tile_start + NOISE_TILE_SAMPLES)
            rng = _tile_rng(noise_seed, tile_index)
            tile_len = tile_stop - tile_start
            tile = rng.normal(0.0, noise_uv, size=(tile_len, n_channels))
            if config.correlated_noise:
                common = rng.normal(0.0, recording_prior.common_mode_uv, size=tile_len)
                tile += common[:, None]
                mix = float(recording_prior.neighbor_corr)
                if n_channels > 1 and mix > 0:
                    neighbor = np.zeros_like(tile)
                    neighbor[:, 1:] += tile[:, :-1]
                    neighbor[:, :-1] += tile[:, 1:]
                    tile = (1.0 - mix) * tile + 0.5 * mix * neighbor
            if np.any(channels.noisy):
                tile[:, channels.noisy] *= 2.5
            take_start = sample - tile_start
            take_stop = min(tile_len, chunk_stop - tile_start)
            dest_start = sample - chunk_start
            dest_stop = dest_start + (take_stop - take_start)
            white[dest_start:dest_stop] = tile[take_start:take_stop]
            sample = tile_start + take_stop
        view += white

        if artifacts:
            t = np.arange(chunk_start, chunk_stop)
            for event in artifacts:
                envelope = np.exp(
                    -0.5 * ((t - event.t_sample) / max(event.width_samples / 3.0, 1.0)) ** 2
                )
                view += event.amplitude_uv * envelope[:, None]

        view *= channels.gain[None, :]
        view += channels.offset_uv[None, :]
        if np.any(channels.dead):
            # Keep a tiny residual so later MAD noise estimates stay positive.
            residual = white[:, channels.dead] * 0.01
            view[:, channels.dead] = channels.offset_uv[channels.dead] + residual

        if config.enable_adc:
            reconstructed, _ = quantize_adc(
                view, bits=config.adc_bits, full_scale_uv=config.adc_full_scale_uv
            )
            view[:] = reconstructed

        if not np.isfinite(view).all():
            raise ValueError("factory renderer produced non-finite samples")

    _ = kernel_span
    return np.asarray(trace, dtype=dtype)
