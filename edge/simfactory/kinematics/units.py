"""Wheel, paw, and pupil units. Scale conversions are recorded, never hidden."""

from __future__ import annotations

from typing import Any

import numpy as np

# IBL ALF documentation: wheel position is radians. The cached .npy files
# themselves carry no unit attribute.
IBL_WHEEL_POSITION_UNIT = "rad"
IBL_WHEEL_VELOCITY_UNIT = "rad/s"
IBL_WHEEL_UNIT_SOURCE = (
    "IBL ALF convention for _ibl_wheel.position; cached npy files have no unit attribute"
)

# Documented IBL rotary encoder wheel radius used only when a millimetre
# comparison is requested. Conversion is recorded separately from native units.
IBL_WHEEL_RADIUS_MM = 31.0
IBL_WHEEL_RADIUS_SOURCE = (
    "IBL task documentation: 31 mm wheel radius. Used only for an explicit "
    "rad-to-mm conversion; native IBL fits stay in rad/s."
)

STEINMETZ_CONVERSION_NOTE = (
    "Steinmetz NWB wheel_position/data is stored in encoder counts. The dataset "
    "conversion attribute maps counts to millimetres when present. BF-3 computed "
    "diff(position) * sample_rate without that conversion."
)


def steinmetz_sample_rate_hz(rate_attr: Any) -> float:
    """Return wheel sample rate. Values below 1 Hz are sample periods."""
    if rate_attr is None:
        return 2500.0
    sample_rate_hz = float(rate_attr)
    if sample_rate_hz < 1.0:
        sample_rate_hz = 1.0 / sample_rate_hz
    return sample_rate_hz


def apply_steinmetz_conversion(
    raw: np.ndarray,
    conversion: Any,
    unit: Any,
) -> dict[str, Any]:
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    unit_text = None if unit is None else (unit.decode() if isinstance(unit, bytes) else str(unit))
    conversion_value = None if conversion is None else float(conversion)
    applied = conversion_value is not None and np.isfinite(conversion_value) and conversion_value != 0.0
    if applied:
        position = raw * float(conversion_value)
        position_unit = unit_text or "mm"
        note = (
            f"Applied conversion={conversion_value} so wheel position is in {position_unit}."
        )
    else:
        position = raw
        position_unit = "encoder_counts"
        note = (
            "conversion attribute missing or unused; wheel position remains in encoder counts. "
            "Scale is not comparable to IBL rad or converted millimetres."
        )
    return {
        "position": position,
        "raw": raw,
        "conversion": conversion_value,
        "conversion_applied": bool(applied),
        "position_unit": position_unit,
        "velocity_unit": f"{position_unit}/s",
        "note": note,
        "scale_mismatch_vs_ibl": True,
        "scale_mismatch_note": (
            "IBL wheel velocity is in rad/s. Steinmetz velocity is in "
            f"{position_unit}/s after the conversion handling above. "
            "The two scales are not mixed in one fit."
        ),
    }


def ibl_rad_to_mm(position_rad: np.ndarray, radius_mm: float = IBL_WHEEL_RADIUS_MM) -> np.ndarray:
    return np.asarray(position_rad, dtype=np.float64) * float(radius_mm)
