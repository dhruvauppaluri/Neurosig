"""Deterministic seed hierarchy derived from one master integer."""

from __future__ import annotations

import numpy as np

from edge.simfactory.config import SEED_STREAMS, SeedHierarchy


def derive_seeds(master: int, overrides: dict[str, int] | None = None) -> SeedHierarchy:
    """Spawn independent child seeds from ``master`` with NumPy SeedSequence.

    Stream order is fixed: animal, probe, neurons, latent, spikes, noise,
    artifacts. Overrides replace a child seed without changing the others.
    """
    master = int(master)
    spawned = np.random.SeedSequence(master).spawn(len(SEED_STREAMS))
    values = {
        name: int(seq.generate_state(1, dtype=np.uint32)[0])
        for name, seq in zip(SEED_STREAMS, spawned)
    }
    hierarchy = SeedHierarchy(master=master, **values)
    if overrides:
        hierarchy = hierarchy.with_overrides(**overrides)
    return hierarchy


def rng_for(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))
