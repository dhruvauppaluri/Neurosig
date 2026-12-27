"""Assemble one virtual session from a frozen config and a seed."""

from __future__ import annotations

from collections.abc import Mapping

from simfactory import FACTORY_VERSION
from simfactory.behavior import sample_behavior
from simfactory.config import FactoryConfig
from simfactory.contracts import VirtualSession
from simfactory.latent import sample_latent
from simfactory.population import recorded_span_um, sample_hash_units, sample_neurons
from simfactory.prior_set import PriorSet, load_priors
from simfactory.probe import place_probe
from simfactory.recording import sample_artifacts, sample_channels, sample_drift
from simfactory.seeds import SeedTree
from simfactory.spikes import generate_spikes


def generate_session(
    config: FactoryConfig,
    seed: int,
    seed_overrides: Mapping[str, int] | None = None,
    priors: PriorSet | None = None,
) -> VirtualSession:
    """Sample every ground-truth object. The session keeps the resolved config. No voltage is rendered here; see ``Recorder``."""
    priors = priors or load_priors(config.priors)
    if config.recording.decay_model is None:
        config = config.with_updates({"recording.decay_model": priors.decay_model})
    if config.dynamics.mode is None:
        config = config.with_updates({"dynamics.mode": priors.latent_mode})
    config = config.with_updates({f"recording.{key}": value for key, value in priors.noise_model().items()
                                  if getattr(config.recording, key) is None})
    seeds = SeedTree(int(seed), dict(seed_overrides or {}))
    placement = place_probe(config, priors, seeds)
    neurons = sample_neurons(config, priors, placement, seeds)
    behavior = sample_behavior(config, priors, seeds)
    latent = sample_latent(config, priors, sorted(set(neurons.region)), behavior, seeds, recorded_span_um(placement))
    return VirtualSession(
        config=config,
        seeds=seeds,
        placement=placement,
        neurons=neurons,
        latent=latent,
        behavior=behavior,
        spikes=generate_spikes(config, neurons, latent, behavior, seeds),
        drift=sample_drift(config, priors, placement, seeds),
        channels=sample_channels(config, priors, placement, seeds),
        hash_units=sample_hash_units(config, priors, placement, seeds, config.n_samples),
        artifacts=sample_artifacts(config, placement, seeds),
        provenance={"factory_version": FACTORY_VERSION, "priors": priors.summary()},
    )
