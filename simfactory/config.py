"""Frozen, JSON-serialisable factory configuration.

Units are in the field names. A config plus a seed fully determines a session.
``None`` for a prior-driven field means "use the value sampled from the priors".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
import hashlib
import json
from typing import Any

PROBES = ("linear32", "np1_32", "np1_384")
DECAY_MODELS = ("offset_reciprocal", "line_source", "exponential")
BEHAVIOR_MODES = ("passive", "ibl_wheel", "paw", "reach")
LATENT_MODES = ("independent", "global_ar1", "region_ar1", "task_glm", "task_shared2", "task_local")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class ProbeConfig:
    kind: str = "np1_384"            # linear32: edge.geometry (20 um pitch); np1_*: Neuropixels 1.0 staggered map
    sample_rate_hz: float = 30_000.0
    trajectory: str | None = None    # name of a prior trajectory; None samples one
    first_channel: int | None = None  # np1_32 only: bank start on the 384-site map; None samples one

    def __post_init__(self) -> None:
        _require(self.kind in PROBES, f"probe kind must be one of {PROBES}")
        _require(self.sample_rate_hz >= 10_000, "sample rate too low for spike waveforms")

    @property
    def n_channels(self) -> int:
        return 384 if self.kind == "np1_384" else 32


@dataclass(frozen=True)
class PopulationConfig:
    neurons_per_mm: float | None = None   # resolvable units per mm of recorded shank
    density_scale: float = 1.0
    multiunit_scale: float = 1.0          # density of poorly isolated clusters, for priors that describe them
    rate_scale: float = 1.0
    amplitude_scale: float = 1.0          # scales resolved-unit amplitudes (the SNR knob)
    amplitude_jitter_cv: float = 0.08     # per-spike amplitude variability
    template_similarity: float = 0.0      # 0 = independent shapes, 1 = all neurons share one shape
    max_neurons: int = 1500

    def __post_init__(self) -> None:
        _require(self.density_scale > 0 and self.rate_scale > 0 and self.amplitude_scale > 0,
                 "population scales must be positive")
        _require(self.multiunit_scale >= 0, "multiunit_scale cannot be negative")
        _require(0 <= self.template_similarity <= 1, "template_similarity must be in [0, 1]")


@dataclass(frozen=True)
class DynamicsConfig:
    mode: str | None = None           # one of LATENT_MODES; None: the mode the priors were fitted with
    grid_dt_s: float = 0.005          # latent and behaviour time grid
    spike_dt_s: float = 0.001         # point-process step
    shared_gain: float = 1.0          # scales the loadings on all shared factors; arousal is not one of them
    coupling_probability: float = 0.0  # sparse neuron-to-neuron coupling; 0 disables it
    coupling_gain: float = 0.3        # log-rate jump right after a presynaptic spike

    def __post_init__(self) -> None:
        _require(self.mode is None or self.mode in LATENT_MODES, f"dynamics mode must be one of {LATENT_MODES}")
        _require(0 < self.spike_dt_s <= self.grid_dt_s, "need 0 < spike_dt_s <= grid_dt_s")
        _require(0 <= self.coupling_probability < 1, "coupling_probability must be in [0, 1)")


@dataclass(frozen=True)
class BehaviorConfig:
    mode: str = "ibl_wheel"
    movement_gain: float = 1.0        # scales movement tuning

    def __post_init__(self) -> None:
        _require(self.mode in BEHAVIOR_MODES, f"behavior mode must be one of {BEHAVIOR_MODES}")


@dataclass(frozen=True)
class RecordingConfig:
    decay_model: str | None = None        # None: the model the priors' decay_um belongs to
    noise_scale: float = 1.0
    noise_uv: float | None = None         # per-channel AP-band noise SD; None samples from priors
    common_noise_uv: float | None = None  # probe-wide common-mode noise SD; None samples from priors
    noise_spatial_um: float | None = None       # exponential spatial correlation length; None: the priors' value
    noise_shared_fraction: float | None = None  # variance fraction that is spatially correlated; None: the priors' value
    noise_band_db: tuple[float, ...] | None = None  # noise power per band of recording.NOISE_BAND_EDGES_HZ; None: priors
    hash_scale: float = 1.0               # density of unresolved background units
    gain_sd: float = 0.03
    offset_sd_uv: float = 15.0
    dead_fraction: float | None = None
    noisy_fraction: float | None = None
    artifact_rate_hz: float = 0.05
    artifact_uv: float = 120.0
    drift_um: float | None = None         # RMS of slow probe motion; None samples from priors
    drift_speed_um_per_s: float = 0.0     # deterministic ramp added to the slow motion
    adc: bool = True
    adc_lsb_uv: float = 2.34375           # Neuropixels 1.0 AP at gain 500, 10 bit
    adc_bits: int = 10
    chunk_s: float = 1.0

    def __post_init__(self) -> None:
        _require(self.decay_model is None or self.decay_model in DECAY_MODELS,
                 f"decay_model must be one of {DECAY_MODELS}")
        _require(self.noise_shared_fraction is None or 0 <= self.noise_shared_fraction <= 1,
                 "noise_shared_fraction must be in [0, 1]")
        _require(self.noise_spatial_um is None or self.noise_spatial_um > 0, "noise_spatial_um must be positive")
        if self.noise_band_db is not None:
            object.__setattr__(self, "noise_band_db", tuple(float(v) for v in self.noise_band_db))
        for name in ("noise_scale", "hash_scale", "gain_sd", "offset_sd_uv", "artifact_rate_hz", "artifact_uv"):
            _require(getattr(self, name) >= 0, f"{name} cannot be negative")
        for name in ("dead_fraction", "noisy_fraction"):
            value = getattr(self, name)
            _require(value is None or 0 <= value < 1, f"{name} must be in [0, 1)")
        _require(2 <= self.adc_bits <= 16 and self.adc_lsb_uv > 0 and self.chunk_s > 0, "bad ADC or chunk settings")


@dataclass(frozen=True)
class FactoryConfig:
    duration_s: float = 10.0
    priors: str = "placeholder"        # name under simfactory/priors/, or a path to a priors JSON
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)

    def __post_init__(self) -> None:
        _require(self.duration_s > 0, "duration must be positive")

    @property
    def n_samples(self) -> int:
        return int(round(self.duration_s * self.probe.sample_rate_hz))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FactoryConfig":
        return _build(cls, payload)

    def with_updates(self, updates: dict[str, Any]) -> "FactoryConfig":
        """Return a copy with dotted-key updates, e.g. ``{"recording.drift_um": 20.0}``."""
        out = self
        for key, value in updates.items():
            head, _, tail = key.partition(".")
            if head not in {f.name for f in fields(out)}:
                raise ValueError(f"unknown config field {key!r}")
            if tail:
                section = getattr(out, head)
                if not is_dataclass(section) or tail not in {f.name for f in fields(section)}:
                    raise ValueError(f"unknown config field {key!r}")
                value = replace(section, **{tail: value})
            out = replace(out, **{head: value})
        return out


def _build(cls: type, payload: dict[str, Any]) -> Any:
    sections = {"probe": ProbeConfig, "population": PopulationConfig, "dynamics": DynamicsConfig,
                "behavior": BehaviorConfig, "recording": RecordingConfig}
    known = {f.name for f in fields(cls)}
    unknown = set(payload) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields {sorted(unknown)}")
    kwargs = {k: (_build(sections[k], v) if cls is FactoryConfig and k in sections else v) for k, v in payload.items()}
    return cls(**kwargs)


def small_config(duration_s: float = 2.0, **updates: Any) -> FactoryConfig:
    """32-channel configuration used by tests and the quick demo."""
    base = FactoryConfig(duration_s=duration_s, probe=ProbeConfig(kind="np1_32"))
    return base.with_updates(updates) if updates else base
