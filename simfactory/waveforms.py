"""Spike footprints, propagation delays and unit templates for the virtual recorder.

Units: micrometres for distance, milliseconds for time, microvolts for amplitude.
The decay models are the quasi-static point forms in ``edge.forward``; the
template is a phenomenological triphasic shape, not a biophysical waveform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edge.forward import predicted_amplitude_patterns

KERNEL_PRE_MS = 1.0
KERNEL_POST_MS = 2.0
TAPER_MS = 0.3
MAX_FOOTPRINT_RADIUS_UM = 200.0
ALWAYS_INCLUDE_RADIUS_UM = 150.0
MIN_SPIKE_UV = 1.0
HASH_RADIUS_UM = 100.0
HASH_REPOL_RATIO = 0.3
HASH_PEAK_TO_TROUGH_FACTOR = 1.5   # assumption: hash units carry no shape prior of their own
_NORM_GRID_POINTS = 20_001
WIDTH_NORM_GRID_POINTS = 241        # per-column normalisation grid for width-scaled kernels, over +-WIDTH_NORM_HALF_MS
WIDTH_NORM_HALF_MS = 0.3             # the trough of a widened template lies within this of t = 0


@dataclass(frozen=True)
class TemplateShape:
    """Shape parameters of one unit (Gaussian sigmas in ms, ratios relative to the trough)."""

    trough_ms: float
    peak_to_trough_ms: float
    repol_ratio: float
    repol_ms: float
    prepeak_ratio: float


def kernel_trough_index(fs: float) -> int:
    """Index of the zero-delay trough inside a kernel column (equal to the pre-trough sample count)."""
    return int(round(KERNEL_PRE_MS * fs / 1000.0))


def kernel_length(fs: float, max_delay_ms: float = 0.0) -> int:
    return int(round((KERNEL_PRE_MS + KERNEL_POST_MS + max(max_delay_ms, 0.0)) * fs / 1000.0)) + 1


def decay_gain(
    source_xyz_um: np.ndarray,
    electrode_xyz_um: np.ndarray,
    decay_um: np.ndarray,
    model: str,
) -> np.ndarray:
    """Return [S, C] gains; ``decay_um`` [S] is the per-source length constant (L).

    ``offset_reciprocal`` and ``line_source`` follow ``edge.forward`` exactly
    (tests check this with a common L); ``exponential`` is exp(-r / L).
    """
    sources = np.asarray(source_xyz_um, dtype=np.float64).reshape(-1, 3)
    electrodes = np.asarray(electrode_xyz_um, dtype=np.float64).reshape(-1, 3)
    lengths = np.asarray(decay_um, dtype=np.float64).reshape(-1)
    if lengths.shape[0] != sources.shape[0]:
        raise ValueError("decay_um must have one entry per source")
    r_um = np.linalg.norm(sources[:, None, :] - electrodes[None, :, :], axis=2)
    lengths_2d = lengths[:, None]
    if model == "offset_reciprocal":
        return 1.0 / (r_um / 1000.0 + lengths_2d / 1000.0)
    if model == "line_source":
        return 1.0 / np.sqrt(np.square(r_um) + np.square(lengths_2d))
    if model == "exponential":
        return np.exp(-r_um / lengths_2d)
    raise ValueError(f"unknown decay model {model!r}")


def edge_forward_decay_gain(source_xyz_um: np.ndarray, electrode_xyz_um: np.ndarray, decay_um: float,
                            model: str) -> np.ndarray:
    """Same quantity through ``edge.forward`` (scalar L only). Used as the oracle in tests."""
    return predicted_amplitude_patterns(source_xyz_um, electrode_xyz_um, lambda_um=float(decay_um), model=model)


def closest_site_index(xyz_um: np.ndarray, electrode_xyz_um: np.ndarray) -> np.ndarray:
    """Index of the nearest electrode for each source position [S, 3] -> [S]."""
    sources = np.asarray(xyz_um, dtype=np.float64).reshape(-1, 3)
    electrodes = np.asarray(electrode_xyz_um, dtype=np.float64).reshape(-1, 3)
    distance = np.linalg.norm(sources[:, None, :] - electrodes[None, :, :], axis=2)
    return np.argmin(distance, axis=1)


def reference_gain(
    source_xyz_um: np.ndarray,
    electrode_xyz_um: np.ndarray,
    decay_um: np.ndarray,
    model: str,
) -> np.ndarray:
    """Gain at the site nearest to each source at its rest (zero-drift) position -> [S]."""
    gains = decay_gain(source_xyz_um, electrode_xyz_um, decay_um, model)
    nearest = closest_site_index(source_xyz_um, electrode_xyz_um)
    return gains[np.arange(gains.shape[0]), nearest]


def site_delays_ms(
    site_y_um: np.ndarray,
    neuron_y_um: float,
    propagation_ms_per_mm: float,
) -> np.ndarray:
    """Trough delay per site: propagation_ms_per_mm * |y_site - y_neuron| / 1000."""
    return float(propagation_ms_per_mm) * np.abs(np.asarray(site_y_um, dtype=np.float64) - neuron_y_um) / 1000.0


def _raw_shape(t_ms: np.ndarray, shape: TemplateShape) -> np.ndarray:
    tau = shape.trough_ms
    repol = shape.repol_ms
    return (
        -np.exp(-(t_ms**2) / (2.0 * tau**2))
        + shape.repol_ratio * np.exp(-((t_ms - shape.peak_to_trough_ms) ** 2) / (2.0 * repol**2))
        + shape.prepeak_ratio * np.exp(-((t_ms + 2.2 * tau) ** 2) / (2.0 * (1.3 * tau) ** 2))
    )


def _unit_scale(shape: TemplateShape) -> float:
    """1 / |minimum| of the untapered zero-delay template on a fine grid over the kernel window."""
    fine = np.linspace(-KERNEL_PRE_MS, KERNEL_POST_MS, _NORM_GRID_POINTS)
    minimum = float(np.min(_raw_shape(fine, shape)))
    if not minimum < 0:
        raise ValueError("template has no negative trough")
    return 1.0 / abs(minimum)


def _raw_shape_width(t_ms: np.ndarray, shape: TemplateShape, scale: np.ndarray) -> np.ndarray:
    """``_raw_shape`` with the trough and prepeak widths multiplied per column by ``scale`` (broadcast over columns)."""
    tau = shape.trough_ms * scale
    repol = shape.repol_ms
    return (
        -np.exp(-(t_ms**2) / (2.0 * tau**2))
        + shape.repol_ratio * np.exp(-((t_ms - shape.peak_to_trough_ms) ** 2) / (2.0 * repol**2))
        + shape.prepeak_ratio * np.exp(-((t_ms + 2.2 * tau) ** 2) / (2.0 * (1.3 * tau) ** 2))
    )


def template_kernel(shape: TemplateShape, delays_ms: np.ndarray, fs: float,
                    width_scale: np.ndarray | None = None) -> np.ndarray:
    """Return float32 [n_kernel, C'] kernels with the trough of column c at time delays_ms[c].

    Row 0 is t = -KERNEL_PRE_MS relative to the spike sample. Column c is tapered to zero over the last
    TAPER_MS of its own window, which ends at KERNEL_POST_MS + delay. The shared length covers the largest delay.

    ``width_scale`` [C'] (optional) widens column c by that factor; each column is then normalised so that its own
    trough equals the unit scale. Without it the function is exactly the uniform-width kernel.
    """
    delays = np.atleast_1d(np.asarray(delays_ms, dtype=np.float64))
    if np.any(delays < 0):
        raise ValueError("delays must be non-negative")
    n_kernel = kernel_length(fs, float(delays.max()) if delays.size else 0.0)
    t_ms = -KERNEL_PRE_MS + np.arange(n_kernel) * (1000.0 / fs)
    rel = t_ms[:, None] - delays[None, :]
    end_ms = KERNEL_POST_MS + delays[None, :]
    ramp = np.clip((t_ms[:, None] - (end_ms - TAPER_MS)) / TAPER_MS, 0.0, 1.0)
    taper = 0.5 * (1.0 + np.cos(np.pi * ramp))
    if width_scale is None:
        kernel = _unit_scale(shape) * _raw_shape(rel, shape) * taper
        return kernel.astype(np.float32)
    scale = np.broadcast_to(np.asarray(width_scale, dtype=np.float64), delays.shape)
    fine = np.linspace(-WIDTH_NORM_HALF_MS, WIDTH_NORM_HALF_MS, WIDTH_NORM_GRID_POINTS)
    minimum = np.min(_raw_shape_width(fine[:, None], shape, scale[None, :]), axis=0)
    if not np.all(minimum < 0):
        raise ValueError("template has no negative trough")
    kernel = (1.0 / np.abs(minimum))[None, :] * _raw_shape_width(rel, shape, scale[None, :]) * taper
    return kernel.astype(np.float32)


def hash_shape(trough_ms: float) -> TemplateShape:
    """Simple unresolved-unit kernel: repolarisation ratio 0.3, no prepeak lobe."""
    return TemplateShape(trough_ms=float(trough_ms), peak_to_trough_ms=HASH_PEAK_TO_TROUGH_FACTOR * trough_ms,
                         repol_ratio=HASH_REPOL_RATIO, repol_ms=float(trough_ms), prepeak_ratio=0.0)


def neuron_shape(neurons: object, index: int) -> TemplateShape:
    """Template parameters of neuron ``index`` from a NeuronTable."""
    return TemplateShape(
        trough_ms=float(neurons["trough_ms"][index]),
        peak_to_trough_ms=float(neurons["peak_to_trough_ms"][index]),
        repol_ratio=float(neurons["repol_ratio"][index]),
        repol_ms=float(neurons["repol_ms"][index]),
        prepeak_ratio=float(neurons["prepeak_ratio"][index]),
    )
