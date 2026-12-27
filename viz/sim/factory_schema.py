"""Versioned Brain Factory dashboard messages.

This schema is separate from neural_event.v1 so the existing synthetic,
neuropixels, and hybrid viewer modes keep their original contract.
Factory coordinates are probe micrometers, not the stylized viewer millimetre
transform and not an Allen CCF registration.
"""

from __future__ import annotations

from typing import Any, Mapping

SCHEMA_VERSION = "factory_dashboard.v1"
COORDINATE_FRAME = "probe_um"
COORDINATE_UNITS = "micrometer"
MESSAGE_TYPES = frozenset({"manifest", "batch", "state", "error"})
REQUIRED_FIELDS = ("schema_version", "type", "seq", "t_s")


def validate_message(payload: Mapping[str, Any]) -> dict[str, Any]:
    missing = [name for name in REQUIRED_FIELDS if name not in payload]
    if missing:
        raise ValueError(f"factory message missing fields: {missing}")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {payload['schema_version']}")
    if payload["type"] not in MESSAGE_TYPES:
        raise ValueError(f"unknown factory message type {payload['type']}")
    if int(payload["seq"]) < 0:
        raise ValueError("seq cannot be negative")
    frame = payload.get("coordinate_frame", COORDINATE_FRAME)
    if frame != COORDINATE_FRAME:
        raise ValueError(f"factory coordinates must use {COORDINATE_FRAME}, got {frame}")
    units = payload.get("units", COORDINATE_UNITS)
    if units != COORDINATE_UNITS:
        raise ValueError(f"factory coordinates must use {COORDINATE_UNITS}, got {units}")
    return dict(payload)


def make_message(
    message_type: str,
    *,
    seq: int,
    t_s: float,
    session_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message = {
        "schema_version": SCHEMA_VERSION,
        "type": message_type,
        "seq": int(seq),
        "t_s": float(t_s),
        "coordinate_frame": COORDINATE_FRAME,
        "units": COORDINATE_UNITS,
        "session_id": session_id,
        "payload": payload or {},
    }
    return validate_message(message)
