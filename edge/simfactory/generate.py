"""Session sampler: seed hierarchy through chunked rendering."""

from __future__ import annotations

from datetime import datetime, timezone
import platform
import sys
from typing import Any

import numpy as np

from edge.simfactory import FACTORY_VERSION
from edge.simfactory.config import FactoryConfig, SeedHierarchy
from edge.simfactory.geometry import factory_probe
from edge.simfactory.kinematics.simulate import kinematics_drive, simulate_kinematics
from edge.simfactory.latent import simulate_latent, simulate_latent_model
from edge.simfactory.population import sample_neurons
from edge.simfactory.priors import PLACEHOLDER_WARNING, load_priors
from edge.simfactory.render import (
    drift_trajectory_um,
    render_trace_chunked,
    sample_artifacts,
    sample_channel_state,
)
from edge.simfactory.seeds import derive_seeds, rng_for
from edge.simfactory.session import GeneratedSession
from edge.simfactory.spikes import COUPLING_NOTE, default_latent_drive, generate_spikes
from edge.simfactory.stress.controls import (
    apply_overlap_stress,
    apply_population_stress,
    channel_overrides,
    drift_overrides,
    recording_prior_for_stress,
    stress_settings,
)


def _drive_for_model(model: str):
    def drive(neuron, latent, t_s: float) -> float:
        idx = int(np.clip(np.searchsorted(latent.t_s, t_s, side="right") - 1, 0, len(latent.t_s) - 1))
        if model == "independent_inhomogeneous_poisson":
            series = latent.neuron_factors.get(str(neuron.neuron_id))
            return 0.0 if series is None else float(series[idx])
        if model == "shared_global_ar1":
            return float(neuron.global_weight * latent.global_factors["shared_rate"][idx])
        if model == "global_region_ar1":
            region = latent.region_factors.get(neuron.region)
            region_term = 0.0 if region is None else float(region[idx])
            return float(
                neuron.global_weight * latent.global_factors["shared_rate"][idx]
                + neuron.region_weight * region_term
            )
        if model == "task_movement_glm":
            series = latent.behavior.get("glm_drive")
            return 0.0 if series is None else float(series[idx])
        if model == "gpfa_ar1":
            return float(neuron.global_weight * latent.global_factors["shared_rate"][idx])
        return default_latent_drive(neuron, latent, t_s)

    return drive


def resolve_seeds(
    seed: int | SeedHierarchy,
    overrides: dict[str, int] | None = None,
) -> SeedHierarchy:
    if isinstance(seed, SeedHierarchy):
        hierarchy = seed
        if overrides:
            hierarchy = hierarchy.with_overrides(**overrides)
        return hierarchy
    return derive_seeds(int(seed), overrides)


def generate_session(
    config: FactoryConfig | None = None,
    seed: int | SeedHierarchy = 1,
    *,
    seed_overrides: dict[str, int] | None = None,
    trace_out: np.ndarray | None = None,
) -> GeneratedSession:
    """Sample one virtual session. Same seeds reproduce ground truth and trace."""
    config = config or FactoryConfig()
    seeds = resolve_seeds(seed, seed_overrides)
    priors = load_priors(config.priors_path)
    if priors.status not in {"placeholder", "fitted"}:
        raise RuntimeError("priors must be labeled placeholder or fitted")

    probe_kind = config.probe_kind
    if config.n_channels > 32 and probe_kind == "linear32":
        probe_kind = "neuropixels_like"
    array = factory_probe(config.n_channels, probe_kind)

    animal_rng = rng_for(seeds.animal)
    animal = {
        "virtual_animal_id": f"virt-{seeds.animal:08x}",
        "n_regions_available": int(animal_rng.integers(2, 5)),
        "note": "Virtual animal metadata only; not a real mouse.",
    }

    probe_rng = rng_for(seeds.probe)
    probe_meta = {
        "insertion_depth_um": float(probe_rng.uniform(0.0, 40.0)),
        "insertion_angle_deg": float(probe_rng.normal(0.0, 3.0)),
        "kind": probe_kind,
        "n_channels": array.n_channels,
    }

    neurons = sample_neurons(
        rng_for(seeds.neurons),
        array,
        priors,
        n_neurons=config.n_neurons,
        n_background_units=config.n_background_units,
        region_weights=config.extra.get("region_weights"),
    )
    stress = stress_settings(config.extra)
    if stress is not None:
        neurons = apply_population_stress(neurons, stress)
    dynamics_model = str(config.extra.get("dynamics_model") or "existing_generator")
    dynamics_fit = config.extra.get("dynamics_fit")
    behavior_model = str(config.extra.get("behavior_model") or "placeholder")
    kinematics_fit = config.extra.get("kinematics_fit")
    latent_rng = rng_for(seeds.latent)
    if behavior_model == "kinematics":
        latent = simulate_kinematics(
            latent_rng,
            duration_s=config.duration_s,
            latent_hz=config.latent_hz,
            neurons=neurons,
            table=priors,
            fit=kinematics_fit if isinstance(kinematics_fit, dict) else None,
        )
        drive_fn = kinematics_drive
    elif dynamics_model == "existing_generator":
        latent = simulate_latent(
            latent_rng,
            duration_s=config.duration_s,
            latent_hz=config.latent_hz,
            neurons=neurons,
            table=priors,
        )
        drive_fn = None
    else:
        latent = simulate_latent_model(
            latent_rng,
            duration_s=config.duration_s,
            latent_hz=config.latent_hz,
            neurons=neurons,
            table=priors,
            model=dynamics_model,
            fit=dynamics_fit if isinstance(dynamics_fit, dict) else None,
        )
        drive_fn = _drive_for_model(dynamics_model)
    spikes = generate_spikes(
        rng_for(seeds.spikes),
        neurons,
        latent,
        duration_s=config.duration_s,
        sample_rate_hz=config.sample_rate_hz,
        drive_fn=drive_fn,
    )
    if stress is not None:
        spikes = apply_overlap_stress(
            spikes,
            stress,
            duration_s=config.duration_s,
            sample_rate_hz=config.sample_rate_hz,
            spike_seed=seeds.spikes,
        )
    recording_prior = priors.recording
    if stress is not None:
        recording_prior = recording_prior_for_stress(recording_prior, stress)
    artifact_rng = rng_for(seeds.artifacts)
    channels = sample_channel_state(
        artifact_rng,
        array.n_channels,
        recording_prior,
        config.channel_defects,
        **channel_overrides(stress),
    )
    artifacts = sample_artifacts(
        artifact_rng,
        n_samples=config.n_samples,
        sample_rate_hz=config.sample_rate_hz,
        prior=recording_prior,
        enabled=config.common_mode_artifacts,
    )
    drift = drift_trajectory_um(
        rng_for(seeds.probe),
        n_samples=config.n_samples,
        sample_rate_hz=config.sample_rate_hz,
        prior=recording_prior,
        enabled=config.drift,
        **drift_overrides(stress),
    )
    # Probe seed is reused for drift after geometry metadata so a probe-only
    # override changes insertion metadata and drift together.
    trace = render_trace_chunked(
        config=config,
        array=array,
        neurons=neurons,
        spikes=spikes,
        drift_um=drift,
        channels=channels,
        artifacts=artifacts,
        noise_seed=seeds.noise,
        recording_prior=recording_prior,
        out=trace_out,
    )

    provenance: dict[str, Any] = {
        "factory_version": FACTORY_VERSION,
        "calibration_status": priors.status,
        "placeholder_warning": PLACEHOLDER_WARNING if priors.status == "placeholder" else priors.warning,
        "priors": priors.to_dict(),
        "animal": animal,
        "probe": probe_meta,
        "coupling": COUPLING_NOTE,
        "dynamics_model": dynamics_model,
        "behavior_model": behavior_model,
        "stress": None if stress is None else dict(stress),
        "amplitude_model": config.amplitude_model,
        "forward_model": (
            "Quasi-static gains from edge.forward.predicted_amplitude_patterns; "
            "not a biophysical simulator."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "config": config.to_dict(),
        "seeds": seeds.to_dict(),
        "honesty": {
            "synthetic_localization": "error against simulator ground truth only",
            "real_data_localization": "not evaluated in this slice",
            "priors": priors.status,
        },
    }
    return GeneratedSession(
        trace_uv=trace,
        units="microvolts",
        sample_rate_hz=config.sample_rate_hz,
        channel_ids=array.channel_ids(),
        electrode_xyz_um=array.xyz_um(),
        spikes=spikes,
        neurons=neurons,
        latent=latent,
        drift_um=drift,
        probe=array,
        channels=channels,
        artifacts=artifacts,
        config=config,
        factory_version=FACTORY_VERSION,
        calibration_status=priors.status,
        seeds=seeds,
        priors_version=priors.version,
        provenance=provenance,
    )
