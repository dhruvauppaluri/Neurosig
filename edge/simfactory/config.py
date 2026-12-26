"""Typed configuration and seed-hierarchy contracts for the Brain Factory."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

AmplitudeModel = Literal["offset_reciprocal", "line_source"]
ProbeKind = Literal["linear32", "neuropixels_like"]


SEED_STREAMS = (
    "animal",
    "probe",
    "neurons",
    "latent",
    "spikes",
    "noise",
    "artifacts",
)


@dataclass(frozen=True)
class SeedHierarchy:
    """Independent integer seeds for each generative stream.

    ``master`` is the user-facing seed. Child seeds are derived from it unless
    a stream is overridden. Changing only ``noise`` must leave neurons and
    ground-truth spikes unchanged.
    """

    master: int
    animal: int
    probe: int
    neurons: int
    latent: int
    spikes: int
    noise: int
    artifacts: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def with_overrides(self, **overrides: int) -> SeedHierarchy:
        unknown = set(overrides) - set(SEED_STREAMS) - {"master"}
        if unknown:
            raise ValueError(f"unknown seed streams: {sorted(unknown)}")
        return replace(self, **{key: int(value) for key, value in overrides.items()})


@dataclass(frozen=True)
class FactoryConfig:
    """Frozen factory configuration for one generation call.

    Defaults are a short 32-channel Neuropixels-style session. ``n_channels``
    may be 384; generation then uses a stylized four-column probe and chunks.
    """

    duration_s: float = 0.5
    sample_rate_hz: float = 30_000.0
    n_channels: int = 32
    probe_kind: ProbeKind = "linear32"
    amplitude_model: AmplitudeModel = "offset_reciprocal"
    lambda_um: float = 80.0
    chunk_samples: int = 4096
    n_neurons: int | None = None
    n_background_units: int = 4
    latent_hz: float = 1000.0
    enable_adc: bool = False
    adc_bits: int = 16
    adc_full_scale_uv: float = 135.0
    noise_uv: float | None = None
    drift: bool = True
    channel_defects: bool = True
    correlated_noise: bool = True
    common_mode_artifacts: bool = True
    priors_path: str | None = None
    output_dtype: str = "float32"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if self.n_channels < 1:
            raise ValueError("n_channels must be at least 1")
        if self.chunk_samples < 32:
            raise ValueError("chunk_samples must be at least 32")
        if self.amplitude_model not in {"offset_reciprocal", "line_source"}:
            raise ValueError("amplitude_model must be offset_reciprocal or line_source")
        if self.probe_kind not in {"linear32", "neuropixels_like"}:
            raise ValueError("probe_kind must be linear32 or neuropixels_like")
        if self.n_neurons is not None and self.n_neurons < 1:
            raise ValueError("n_neurons must be positive when set")
        if self.latent_hz <= 0:
            raise ValueError("latent_hz must be positive")
        if self.output_dtype not in {"float32", "float64"}:
            raise ValueError("output_dtype must be float32 or float64")

    @property
    def n_samples(self) -> int:
        return int(round(self.duration_s * self.sample_rate_hz))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["n_samples"] = self.n_samples
        return payload
