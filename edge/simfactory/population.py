"""Sample a region-conditioned neuron population from PLACEHOLDER priors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from edge.simfactory.priors import CalibrationTable
from edge.types import ElectrodeArray


CELL_CLASSES = ("excitatory", "inhibitory")


@dataclass(frozen=True)
class NeuronRecord:
    neuron_id: int
    region: str
    xyz_um: tuple[float, float, float]
    cell_class: str
    waveform_class: str
    baseline_rate_hz: float
    refractory_ms: float
    recovery_tau_ms: float
    burst_gain: float
    burst_window_ms: float
    amplitude_uv: float
    width_scale: float
    asymmetry: float
    repolarization: float
    jitter_samples: int
    stim_weight: float
    move_weight: float
    global_weight: float
    region_weight: float
    is_background: bool
    prior_status: str = "placeholder"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["xyz_um"] = list(self.xyz_um)
        payload["prior_status"] = self.prior_status
        return payload


def _choose_region(
    rng: np.random.Generator,
    table: CalibrationTable,
    region_weights: dict[str, float] | None = None,
) -> str:
    names = [name for name in table.regions if name != table.global_fallback_region]
    if region_weights:
        mapped = []
        mapped_weights = []
        for name, weight in region_weights.items():
            if weight <= 0:
                continue
            mapped.append(name if name in table.regions else table.global_fallback_region)
            mapped_weights.append(float(weight))
        if mapped_weights:
            weights = np.array(mapped_weights, dtype=float)
            weights = weights / weights.sum()
            return str(rng.choice(mapped, p=weights))
    weights = np.array([table.regions[name].composition_weight for name in names], dtype=float)
    weights = weights / weights.sum()
    return str(rng.choice(names, p=weights))


def sample_neurons(
    rng: np.random.Generator,
    array: ElectrodeArray,
    table: CalibrationTable,
    *,
    n_neurons: int | None,
    n_background_units: int,
    region_weights: dict[str, float] | None = None,
) -> list[NeuronRecord]:
    """Place resolvable neurons near the probe plus weaker background units."""
    electrodes = array.xyz_um()
    y_min = float(np.min(electrodes[:, 1]))
    y_max = float(np.max(electrodes[:, 1]))
    x_max = float(np.max(electrodes[:, 0]))
    n_default = 10 if array.n_channels <= 32 else 48
    n_main = int(n_neurons if n_neurons is not None else n_default)
    neurons: list[NeuronRecord] = []
    next_id = 0

    def _one(background: bool) -> NeuronRecord:
        nonlocal next_id
        region = _choose_region(rng, table, region_weights)
        prior = table.region(region)
        cell = "excitatory" if rng.random() < prior.excitatory_fraction else "inhibitory"
        waveform_name = "narrow" if cell == "inhibitory" else str(
            rng.choice(["broad", "triphasic"])
        )
        wave = table.waveform_classes[waveform_name]
        y = float(rng.uniform(y_min + 20.0, max(y_min + 21.0, y_max - 20.0)))
        if background:
            x = float(rng.uniform(x_max + 70.0, x_max + 140.0))
            amp = float(max(8.0, rng.normal(prior.amplitude_uv_mean * 0.25, 4.0)))
            rate = float(max(0.4, rng.normal(prior.baseline_rate_hz_mean * 0.5, 0.8)))
        else:
            # Keep z=0 and x>=0 so linear-probe localization stays on the
            # identifiable half-plane used by edge.localize.common.
            x = float(rng.uniform(x_max + 12.0, x_max + 45.0))
            amp = float(max(25.0, rng.normal(prior.amplitude_uv_mean, prior.amplitude_uv_std)))
            rate = float(max(0.5, rng.normal(prior.baseline_rate_hz_mean, prior.baseline_rate_hz_std)))
        record = NeuronRecord(
            neuron_id=next_id,
            region=region,
            xyz_um=(x, y, 0.0),
            cell_class=cell,
            waveform_class=waveform_name,
            baseline_rate_hz=rate,
            refractory_ms=float(prior.refractory_ms),
            recovery_tau_ms=float(prior.refractory_ms * 1.5),
            burst_gain=float(prior.burst_gain),
            burst_window_ms=8.0,
            amplitude_uv=amp,
            width_scale=float(wave.width_scale * rng.uniform(0.92, 1.08)),
            asymmetry=float(wave.asymmetry * rng.uniform(0.92, 1.08)),
            repolarization=float(wave.repolarization * rng.uniform(0.92, 1.08)),
            jitter_samples=int(wave.jitter_samples),
            stim_weight=float(rng.normal(0.35 if region in {"VISp", "MOs"} else 0.10, 0.08)),
            move_weight=float(rng.normal(0.25 if region in {"MOs", "TH"} else 0.08, 0.06)),
            global_weight=float(rng.normal(0.30, 0.08)),
            region_weight=float(rng.normal(0.40, 0.08)),
            is_background=background,
            prior_status=str(prior.status),
        )
        next_id += 1
        return record

    for _ in range(n_main):
        neurons.append(_one(False))
    for _ in range(int(n_background_units)):
        neurons.append(_one(True))
    return neurons
