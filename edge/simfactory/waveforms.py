"""Parameterized extracellular template family. Not one identical template."""

from __future__ import annotations

import numpy as np

from edge.forward import TEMPLATE_DURATION_MS
from edge.simfactory.population import NeuronRecord


def kernel_length(sample_rate_hz: float, duration_ms: float = TEMPLATE_DURATION_MS) -> int:
    return max(8, int(round(duration_ms * sample_rate_hz / 1000.0)))


def parameterized_template(
    n_samples: int,
    *,
    width_scale: float,
    asymmetry: float,
    repolarization: float,
) -> np.ndarray:
    """Unit-peak negative triphasic kernel with neuron-specific shape.

    The three-Gaussian form follows ``edge.forward.triphasic_template``, with
    width, asymmetry, and repolarization as free parameters. This is still not
    a biophysical waveform.
    """
    t = np.linspace(-1.2, 1.3, n_samples, dtype=np.float64)
    width = max(0.08, 0.18 * float(width_scale))
    asym = max(0.4, float(asymmetry))
    repo = max(0.4, float(repolarization))
    waveform = (
        -1.6 * np.exp(-((t) ** 2) / (2 * width**2))
        + 0.55 * asym * np.exp(-((t - 0.45 * repo) ** 2) / (2 * (0.22 * width_scale) ** 2))
        + 0.25 * np.exp(-((t + 0.55 * asym) ** 2) / (2 * (0.25 * width_scale) ** 2))
    )
    peak = float(np.min(waveform))
    if peak >= 0:
        raise RuntimeError("parameterized template must have a negative peak")
    return waveform / np.abs(peak)


def neuron_template(neuron: NeuronRecord, sample_rate_hz: float) -> tuple[np.ndarray, int]:
    n_kernel = kernel_length(sample_rate_hz)
    kernel = parameterized_template(
        n_kernel,
        width_scale=neuron.width_scale,
        asymmetry=neuron.asymmetry,
        repolarization=neuron.repolarization,
    )
    return kernel, int(np.argmin(kernel))
