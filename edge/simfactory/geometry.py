"""Probe geometries for the factory. Reuses the existing 32-site linear probe."""

from __future__ import annotations

from edge.geometry import linear_probe_um
from edge.types import ElectrodeArray, ElectrodeSite


def factory_probe(n_channels: int, probe_kind: str) -> ElectrodeArray:
    """Return a stylized probe. These are not fabricated Neuropixels devices."""
    if probe_kind == "linear32" or n_channels <= 32:
        return linear_probe_um(
            n_channels=n_channels,
            description=(
                f"Stylized {n_channels}-site linear probe, 20 µm pitch "
                "(Brain Factory; not a fabricated device)"
            ),
        )
    if probe_kind != "neuropixels_like":
        raise ValueError(f"unknown probe_kind {probe_kind}")
    return neuropixels_like_probe_um(n_channels=n_channels)


def neuropixels_like_probe_um(n_channels: int = 384) -> ElectrodeArray:
    """Stylized four-column Neuropixels-like layout in probe micrometers.

    Column x positions and 20 µm vertical pitch are a cartoon of NP1 geometry.
    This is not a calibrated device model and not an Allen CCF registration.
    """
    if n_channels < 1:
        raise ValueError("n_channels must be at least 1")
    columns_x = (0.0, 32.0, 0.0, 32.0)
    columns_y0 = (0.0, 0.0, 10.0, 10.0)
    sites = []
    for channel in range(n_channels):
        column = channel % 4
        row = channel // 4
        x = columns_x[column]
        y = columns_y0[column] + row * 20.0
        sites.append(
            ElectrodeSite(
                channel_id=channel,
                xyz_um=(x, y, 0.0),
                label=f"ch{channel:03d}",
            )
        )
    return ElectrodeArray(
        sites=tuple(sites),
        description=(
            f"Stylized {n_channels}-site Neuropixels-like probe, 4 columns, "
            "20 µm pitch (Brain Factory; not a fabricated device)"
        ),
        frame="probe_um",
    )
