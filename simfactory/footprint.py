"""Spatial irregularity of spike footprints: a smooth log-gain field and a width that grows with distance.

Optional. Only priors with a ``footprint_field`` block use it; without the block nothing here runs and the
generator output is unchanged.

The log-gain field is a sum of ``FIELD_FEATURES`` random Fourier features in the lateral-axial plane, defined relative
to the neuron's current position, so drift moves the neuron smoothly through it. The gain at the reference site (the
site nearest the neuron at rest) is exactly 1, so ``amplitude_uv`` keeps its meaning: the trough on that site at zero
drift.

    log_gain(u) = fade(|u|) * field_sd * sqrt(2 / K) * sum_k cos(w_k . u + phi_k),   w_k ~ N(0, I) / length_um

Width: the trough sigma of a site at in-plane distance d (lateral and axial, from the neuron's current position) is
multiplied by 1 + width_per_100um * d / 100. In-plane, because the calibration measure uses the distance from the peak
channel along the probe, not the depth of the neuron.

Per-neuron draws use their own named streams: ``seeds.rng("neurons", "footprint_field", neuron_id)`` for the
coefficients and ``seeds.rng("neurons", index, "footprint_width_per_100um")`` for the width (from population).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simfactory.waveforms import closest_site_index, decay_gain, reference_gain

FIELD_FEATURES = 4
FADE_UM = (120.0, 200.0)                 # the field fades out before the recorder's 200 um limit, so no site jumps in
WIDTH_SCALE_MAX = 2.0                    # widening was measured within about 60 um; do not extrapolate it without end
FIELD_BLOCK_DEFAULTS: dict[str, float] = {
    "log_gain_sd": 0.0,
    "length_um": 20.0,
    "width_per_100um_mean": 0.0,
    "width_per_100um_sd": 0.0,
}


def field_columns(block: dict[str, Any], draw_width: Any, n: int) -> dict[str, np.ndarray]:
    """Per-neuron optional columns for one segment. ``draw_width(key)`` returns that column's rng stream."""
    values = {**FIELD_BLOCK_DEFAULTS, **{k: v for k, v in block.items() if k in FIELD_BLOCK_DEFAULTS}}
    width = values["width_per_100um_mean"] + values["width_per_100um_sd"] * draw_width(
        "footprint_width_per_100um").standard_normal(n)
    return {
        "footprint_field_sd": np.full(n, float(values["log_gain_sd"])),
        "footprint_length_um": np.full(n, float(values["length_um"])),
        "footprint_width_per_100um": np.maximum(width, 0.0),
    }


def field_coefficients(seeds: Any, neuron_id: int, length_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies [K, 2] (1/um) and phases [K] of one neuron's field. Deterministic in (seed, neuron_id)."""
    gen = seeds.rng("neurons", "footprint_field", int(neuron_id))
    freq = gen.standard_normal((FIELD_FEATURES, 2)) / float(length_um)
    phase = gen.uniform(0.0, 2.0 * np.pi, FIELD_FEATURES)
    return freq, phase


def field_log_gain(offset_xy_um: np.ndarray, freq: np.ndarray, phase: np.ndarray, field_sd: float) -> np.ndarray:
    """Log-gain at offsets [..., 2] (site minus neuron, lateral and axial) -> [...]."""
    offsets = np.asarray(offset_xy_um, dtype=np.float64)
    arg = offsets @ freq.T + phase
    distance = np.hypot(offsets[..., 0], offsets[..., 1])
    fade = np.clip((FADE_UM[1] - distance) / (FADE_UM[1] - FADE_UM[0]), 0.0, 1.0)
    return fade * float(field_sd) * np.sqrt(2.0 / FIELD_FEATURES) * np.cos(arg).sum(axis=-1)


def field_ratio(sites_xyz_um: np.ndarray, current_xyz_um: np.ndarray, reference_index: int,
                rest_xyz_um: np.ndarray, freq: np.ndarray, phase: np.ndarray, field_sd: float) -> np.ndarray:
    """exp(log_gain(site - current) - log_gain(reference - rest)) for every site -> [S].

    Equal to 1 at the reference site when the neuron is at rest (current = rest).
    """
    sites = np.asarray(sites_xyz_um, dtype=np.float64)
    offset = sites[:, :2] - np.asarray(current_xyz_um, dtype=np.float64)[:2]
    reference_offset = sites[reference_index, :2] - np.asarray(rest_xyz_um, dtype=np.float64)[:2]
    return np.exp(field_log_gain(offset, freq, phase, field_sd)
                  - field_log_gain(reference_offset, freq, phase, field_sd))


def width_scale(distance_um: np.ndarray, width_per_100um: float) -> np.ndarray:
    """Multiplier on trough sigma per site; 1 at the neuron's own position."""
    return np.minimum(1.0 + float(width_per_100um) * np.asarray(distance_um, dtype=np.float64) / 100.0, WIDTH_SCALE_MAX)


def site_amplitudes(neurons: Any, seeds: Any, sites_xyz_um: np.ndarray, decay_model: str, i: int,
                    displacement_um: float = 0.0) -> np.ndarray:
    """Trough magnitude (uV) of neuron ``i`` on every site as rendered, before channel gain. [S]"""
    rest = neurons.xyz_um[i]
    current = rest + np.array([0.0, float(displacement_um), 0.0])
    decay = np.array([neurons["decay_um"][i]])
    gain = decay_gain(current[None], sites_xyz_um, decay, decay_model)[0]
    gain = gain / reference_gain(rest[None], sites_xyz_um, decay, decay_model)[0]
    field_sd = float(neurons["footprint_field_sd"][i])
    if field_sd != 0.0:
        freq, phase = field_coefficients(seeds, i, float(neurons["footprint_length_um"][i]))
        reference = int(closest_site_index(rest[None], sites_xyz_um)[0])
        gain = gain * field_ratio(sites_xyz_um, current, reference, rest, freq, phase, field_sd)
    return float(neurons["amplitude_uv"][i]) * gain
