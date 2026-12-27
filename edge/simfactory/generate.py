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
from edge.simfactory.latent import simulate_latent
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
from edge.simfactory.spikes import COUPLING_NOTE, generate_spikes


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
    latent = simulate_latent(
        rng_for(seeds.latent),
        duration_s=config.duration_s,
        latent_hz=config.latent_hz,
        neurons=neurons,
        table=priors,
    )
    spikes = generate_spikes(
        rng_for(seeds.spikes),
        neurons,
        latent,
        duration_s=config.duration_s,
        sample_rate_hz=config.sample_rate_hz,
    )
    artifact_rng = rng_for(seeds.artifacts)
    channels = sample_channel_state(
        artifact_rng, array.n_channels, priors.recording, config.channel_defects
    )
    artifacts = sample_artifacts(
        artifact_rng,
        n_samples=config.n_samples,
        sample_rate_hz=config.sample_rate_hz,
        prior=priors.recording,
        enabled=config.common_mode_artifacts,
    )
    drift = drift_trajectory_um(
        rng_for(seeds.probe),
        n_samples=config.n_samples,
        sample_rate_hz=config.sample_rate_hz,
        prior=priors.recording,
        enabled=config.drift,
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
        recording_prior=priors.recording,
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
