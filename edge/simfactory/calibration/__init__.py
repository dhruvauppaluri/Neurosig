"""Real-data calibration for the NeuroSig Brain Factory.

Fits versioned priors from the calibration split only. Locked test insertions
are listed in the manifest and are not loaded.
"""

from edge.simfactory.calibration.pipeline import run_calibration

__all__ = ["run_calibration"]
