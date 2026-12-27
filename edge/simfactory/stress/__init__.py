"""Adversarial stress-test suite for the Brain Factory.

Stress controls are selected only through ``FactoryConfig.extra["stress"]``
with ``enabled`` true. The default generator path does not read those controls.
Synthetic scores are simulator-dependent.
"""

from __future__ import annotations

from edge.simfactory.stress.controls import STRESS_KEY, stress_settings
from edge.simfactory.stress.sweeps import (
    BREAKING_POINT_RULES,
    COMBINATIONS,
    FACTORS,
    SEEDS,
)

__all__ = [
    "BREAKING_POINT_RULES",
    "COMBINATIONS",
    "FACTORS",
    "SEEDS",
    "STRESS_KEY",
    "stress_settings",
]
