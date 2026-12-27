"""Movement-kinematics extension for the Brain Factory.

The default generator stays the slice-1 placeholder behavior path. Kinematics
behavior is selected with ``FactoryConfig.extra["behavior_model"] = "kinematics"``.
Monkey reaching data, when loaded, is kept separate from mouse waveform and
noise priors.
"""

from __future__ import annotations

KINEMATICS_VERSION = "bf4-kinematics-v1"

__all__ = ["KINEMATICS_VERSION"]
