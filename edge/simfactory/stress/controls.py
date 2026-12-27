"""Optional stress controls. Unused unless extra['stress']['enabled'] is true."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from edge.simfactory.population import NeuronRecord
from edge.simfactory.priors import RecordingPrior
from edge.simfactory.spikes import SpikeTable

STRESS_KEY = "stress"
OVERLAP_RNG_SALT = 9173


def stress_settings(extra: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the stress dict only when the explicit enable flag is set."""
    if not extra:
        return None
    payload = extra.get(STRESS_KEY)
    if not isinstance(payload, dict):
        return None
    if payload.get("enabled") is not True:
        return None
    return payload


def apply_population_stress(
    neurons: list[NeuronRecord],
    stress: dict[str, Any],
) -> list[NeuronRecord]:
    """Scale firing rates and blend waveform shape. Identity and xyz stay put."""
    rate_scale = float(stress.get("rate_scale", 1.0))
    similarity = float(stress.get("waveform_similarity", 0.0))
    if rate_scale == 1.0 and similarity == 0.0:
        return neurons
    if similarity < 0.0 or similarity > 1.0:
        raise ValueError("waveform_similarity must be in [0, 1]")
    if rate_scale <= 0.0:
        raise ValueError("rate_scale must be positive")

    mean_width = float(np.mean([neuron.width_scale for neuron in neurons]))
    mean_asym = float(np.mean([neuron.asymmetry for neuron in neurons]))
    mean_repo = float(np.mean([neuron.repolarization for neuron in neurons]))
    updated: list[NeuronRecord] = []
    for neuron in neurons:
        width = (1.0 - similarity) * neuron.width_scale + similarity * mean_width
        asym = (1.0 - similarity) * neuron.asymmetry + similarity * mean_asym
        repo = (1.0 - similarity) * neuron.repolarization + similarity * mean_repo
        updated.append(
            replace(
                neuron,
                baseline_rate_hz=float(neuron.baseline_rate_hz * rate_scale),
                width_scale=float(width),
                asymmetry=float(asym),
                repolarization=float(repo),
            )
        )
    return updated


def apply_overlap_stress(
    spikes: SpikeTable,
    stress: dict[str, Any],
    *,
    duration_s: float,
    sample_rate_hz: float,
    spike_seed: int,
) -> SpikeTable:
    """Shift a declared fraction of resolvable spikes next to another spike.

    Ground-truth times change and remain exact. Neuron identity is preserved.
    """
    fraction = float(stress.get("overlap_pair_fraction", 0.0))
    if fraction <= 0.0 or spikes.times_s.size < 2:
        return spikes
    if fraction > 1.0:
        raise ValueError("overlap_pair_fraction must be in [0, 1]")
    window_s = float(stress.get("overlap_window_ms", 0.4)) / 1000.0
    rng = np.random.default_rng(int(spike_seed) + OVERLAP_RNG_SALT)
    times = np.asarray(spikes.times_s, dtype=np.float64).copy()
    resolvable = np.flatnonzero(~np.asarray(spikes.is_background, dtype=bool))
    n_move = int(round(fraction * resolvable.size))
    if n_move <= 0 or resolvable.size < 2:
        return spikes
    chosen = rng.choice(resolvable, size=min(n_move, resolvable.size), replace=False)
    for idx in chosen:
        others = resolvable[resolvable != idx]
        partner = int(rng.choice(others))
        delta = float(rng.uniform(-window_s, window_s))
        times[int(idx)] = float(np.clip(times[partner] + delta, 0.0, max(duration_s - 1e-9, 0.0)))
    order = np.argsort(times, kind="mergesort")
    times_s = times[order]
    samples = np.clip(
        np.rint(times_s * sample_rate_hz).astype(np.int64),
        0,
        max(0, int(round(duration_s * sample_rate_hz)) - 1),
    )
    return SpikeTable(
        times_s,
        samples,
        np.asarray(spikes.neuron_ids, dtype=np.int32)[order],
        np.asarray(spikes.is_background, dtype=bool)[order],
    )


def recording_prior_for_stress(prior: RecordingPrior, stress: dict[str, Any]) -> RecordingPrior:
    """Scale correlated-noise terms. Unused fields keep the prior values."""
    common_scale = stress.get("common_mode_scale")
    neighbor = stress.get("neighbor_corr")
    if common_scale is None and neighbor is None:
        return prior
    common = prior.common_mode_uv if common_scale is None else prior.common_mode_uv * float(common_scale)
    mix = prior.neighbor_corr if neighbor is None else float(neighbor)
    return replace(prior, common_mode_uv=float(common), neighbor_corr=float(mix))


def channel_overrides(stress: dict[str, Any] | None) -> dict[str, float]:
    if stress is None:
        return {}
    out: dict[str, float] = {}
    for key in (
        "dead_channel_fraction",
        "noisy_channel_fraction",
        "gain_std",
        "offset_uv_std",
    ):
        if stress.get(key) is not None:
            out[key] = float(stress[key])
    return out


def drift_overrides(stress: dict[str, Any] | None) -> dict[str, float]:
    if stress is None:
        return {}
    out: dict[str, float] = {}
    if stress.get("drift_speed_um_per_s") is not None:
        out["speed_um_per_s"] = float(stress["drift_speed_um_per_s"])
    if stress.get("drift_direction") is not None:
        out["direction"] = float(stress["drift_direction"])
    if stress.get("drift_wobble_um") is not None:
        out["wobble_um"] = float(stress["drift_wobble_um"])
    return out


def overlap_fraction_1ms(spikes: SpikeTable, sample_rate_hz: float) -> float | None:
    """Fraction of resolvable spikes with another spike within 1.0 ms."""
    mask = ~np.asarray(spikes.is_background, dtype=bool)
    samples = np.asarray(spikes.samples, dtype=np.int64)[mask]
    if samples.size == 0:
        return None
    window = max(1, int(round(0.001 * sample_rate_hz)))
    hits = 0
    for index, sample in enumerate(samples):
        others = samples[np.arange(samples.size) != index]
        if others.size and int(np.min(np.abs(others - sample))) <= window:
            hits += 1
    return float(hits / samples.size)
