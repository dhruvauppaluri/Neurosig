"""Generated-session output contract and checksums."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

import numpy as np

from edge.simfactory.config import FactoryConfig, SeedHierarchy
from edge.simfactory.latent import LatentTrajectory
from edge.simfactory.population import NeuronRecord
from edge.simfactory.render import ArtifactEvent, ChannelState
from edge.simfactory.spikes import SpikeTable
from edge.types import ElectrodeArray


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def array_checksum(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    header = f"{contiguous.dtype.str}|{contiguous.shape}".encode("utf-8")
    return sha256_bytes(header + contiguous.tobytes())


@dataclass
class GeneratedSession:
    trace_uv: np.ndarray
    units: str
    sample_rate_hz: float
    channel_ids: tuple[int, ...]
    electrode_xyz_um: np.ndarray
    spikes: SpikeTable
    neurons: list[NeuronRecord]
    latent: LatentTrajectory
    drift_um: np.ndarray
    probe: ElectrodeArray
    channels: ChannelState
    artifacts: list[ArtifactEvent]
    config: FactoryConfig
    factory_version: str
    calibration_status: str
    seeds: SeedHierarchy
    priors_version: str
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def spike_times_s(self) -> np.ndarray:
        return self.spikes.times_s

    @property
    def spike_samples(self) -> np.ndarray:
        return self.spikes.samples

    @property
    def spike_neuron_ids(self) -> np.ndarray:
        return self.spikes.neuron_ids

    def resolvable_mask(self) -> np.ndarray:
        return ~self.spikes.is_background

    def neuron_xyz(self) -> np.ndarray:
        return np.asarray([neuron.xyz_um for neuron in self.neurons], dtype=np.float64)

    def ground_truth_checksum(self) -> str:
        payload = b"".join(
            [
                self.spikes.checksum_bytes(),
                np.ascontiguousarray(self.neuron_xyz(), dtype=np.float64).tobytes(),
                np.ascontiguousarray(
                    [neuron.neuron_id for neuron in self.neurons], dtype=np.int32
                ).tobytes(),
            ]
        )
        return sha256_bytes(payload)

    def trace_checksum(self) -> str:
        return array_checksum(self.trace_uv)

    def summary(self) -> dict[str, Any]:
        resolvable = int(np.count_nonzero(self.resolvable_mask()))
        return {
            "factory_version": self.factory_version,
            "calibration_status": self.calibration_status,
            "priors_version": self.priors_version,
            "duration_s": self.config.duration_s,
            "sample_rate_hz": self.sample_rate_hz,
            "n_channels": len(self.channel_ids),
            "n_samples": int(self.trace_uv.shape[0]),
            "trace_shape": list(self.trace_uv.shape),
            "trace_dtype": str(self.trace_uv.dtype),
            "units": self.units,
            "n_neurons": len(self.neurons),
            "n_background_units": int(sum(neuron.is_background for neuron in self.neurons)),
            "n_spikes": int(self.spikes.times_s.size),
            "n_resolvable_spikes": resolvable,
            "amplitude_model": self.config.amplitude_model,
            "adc_enabled": self.config.enable_adc,
            "seeds": self.seeds.to_dict(),
            "ground_truth_checksum": self.ground_truth_checksum(),
            "trace_checksum": self.trace_checksum(),
            "regions": sorted({neuron.region for neuron in self.neurons}),
            "placeholder_warning": (
                "Priors are placeholders and are not calibrated on real data."
                if self.calibration_status == "placeholder"
                else "Priors are fitted on the calibration split; unfitted fields remain placeholders."
            ),
        }
