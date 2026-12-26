"""NeuroSig Brain Factory: seeded hierarchical synthetic Neuropixels-style sessions.

This package is a first working slice. Priors shipped here are placeholders, not
calibrated on IBL, Steinmetz, or any other real recording. The factory is not a
whole-brain model and not a trained raw-voltage network.
"""

from __future__ import annotations

FACTORY_VERSION = "0.1.0-slice1"
CALIBRATION_STATUS = "placeholder"

from edge.simfactory.config import FactoryConfig, SeedHierarchy
from edge.simfactory.generate import generate_session
from edge.simfactory.session import GeneratedSession

__all__ = [
    "CALIBRATION_STATUS",
    "FACTORY_VERSION",
    "FactoryConfig",
    "GeneratedSession",
    "SeedHierarchy",
    "generate_session",
]
