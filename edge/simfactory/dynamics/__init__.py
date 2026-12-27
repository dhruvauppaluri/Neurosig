"""Latent-dynamics comparison for the Brain Factory.

Fits interpretable spike-dynamics models on the calibration split and scores
them on validation sessions. Locked test recordings are never loaded.
"""

from __future__ import annotations

DYNAMICS_VERSION = "bf3-latent-dynamics-v1"
MODEL_ORDER = (
    "independent_inhomogeneous_poisson",
    "shared_global_ar1",
    "global_region_ar1",
    "task_movement_glm",
)

__all__ = ["DYNAMICS_VERSION", "MODEL_ORDER"]
