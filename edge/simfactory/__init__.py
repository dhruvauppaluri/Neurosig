"""NeuroSig Brain Factory: seeded hierarchical synthetic Neuropixels-style sessions.

This package started as a first working slice with placeholder priors. Follow-up
calibration can load fitted IBL/Steinmetz priors. Unfitted fields stay labeled
placeholders. The factory is not a whole-brain model and not a trained
raw-voltage network.
"""

from __future__ import annotations

FACTORY_VERSION = "0.2.0-calibration"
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
