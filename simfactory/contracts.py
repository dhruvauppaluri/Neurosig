"""Data contracts passed between simulator stages. No algorithms here.

Units: micrometres, microvolts, seconds, hertz. Frames:

* ``probe_um``: x lateral across the shank face, y axial (0 at the lowest site,
  increasing toward the brain surface), z perpendicular to the face. Electrodes
  have z = 0; neurons have z >= 0. Same convention as ``edge.geometry``.
* ``ccf_um``: Allen CCFv3 (ap, dv, ml) micrometres; ap increases posteriorly, dv
  increases ventrally, the midline is ml = 5739.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from edge.types import ElectrodeArray

# Per-neuron float columns. Every NeuronTable must provide all of them.
NEURON_COLUMNS: dict[str, str] = {
    "base_rate_hz": "mean rate target before rate_scale",
    "refractory_ms": "absolute refractory period",
    "burst_gain": "log-rate boost right after the refractory period (>= 0)",
    "burst_tau_ms": "decay time of the burst boost",
    "adapt_gain": "log-rate reduction per recent spike (>= 0)",
    "adapt_tau_ms": "decay time of adaptation",
    "amplitude_uv": "trough magnitude on the closest site at zero drift (> 0)",
    "amplitude_cv": "per-spike multiplicative amplitude jitter",
    "trough_ms": "trough half-width (Gaussian sigma)",
    "peak_to_trough_ms": "delay from trough to the repolarisation peak",
    "repol_ratio": "repolarisation peak over trough magnitude",
    "repol_ms": "repolarisation half-width (Gaussian sigma)",
    "prepeak_ratio": "leading positive bump over trough magnitude",
    "decay_um": "length constant of the amplitude decay model",
    "propagation_ms_per_mm": "trough delay per mm of distance along the shank",
    "global_loading": "log-rate per unit of the global factor",
    "region_loading": "log-rate per unit of its own region factor",
    "osc_loading": "log-rate per unit of the oscillation",
    "private_loading": "log-rate SD of a slow fluctuation private to the neuron (>= 0)",
    "stim_gain": "log-rate per unit contralateral contrast drive",
    "stim_ipsi_gain": "log-rate per unit ipsilateral contrast drive",
    "choice_gain": "log-rate per unit signed choice drive",
    "movement_gain": "log-rate per unit normalised movement speed",
    "movement_dir_gain": "log-rate per unit normalised signed velocity",
    "movement_lag_s": "how far neural activity leads (+) movement",
    "lick_gain": "log-rate per unit lick drive",
    "reward_gain": "log-rate per unit reward drive",
    "arousal_gain": "log-rate per unit arousal",
}

# Columns that only some priors or modes use. A table stores them only when used; reading an absent one gives zeros,
# so sessions of older priors keep their columns and checksums.
OPTIONAL_COLUMNS: dict[str, str] = {
    "shared1_loading": "log-rate per unit of shared factor 1",
    "shared2_loading": "log-rate per unit of shared factor 2",
    "fast_loading": "log-rate per unit of the fast field at the neuron's depth (mode task_local)",
    "slow_loading": "log-rate per unit of the slow field at the neuron's depth (mode task_local)",
    "state_loading": "log-rate per unit of the slow probe-wide state, either sign (mode task_local)",
    "multiunit": "1 for a poorly isolated cluster, 0 for a well isolated neuron",
    "private_fast_loading": "log-rate SD of a fast fluctuation private to the neuron (>= 0)",
    "private_fast_tau_s": "time constant of the fast private fluctuation",
    "private_slow_tau_s": "time constant of the slow private fluctuation",
    # spatial irregularity of footprints (simfactory/footprint.py). Present only when priors carry footprint_field.
    "footprint_field_sd": "SD of the log-gain field that multiplies the exponential footprint (0 = none)",
    "footprint_length_um": "correlation length of the log-gain field, um",
    "footprint_width_per_100um": "fractional widening of trough sigma per 100 um from the peak (0 = none)",
    # reach / paw motor tuning (simfactory/motor.py). Already multiplied by movement_gain; zero outside those modes.
    "move_vx": "log-rate per unit normalised hand velocity, x (already scaled by movement_gain)",
    "move_vy": "log-rate per unit normalised hand velocity, y (already scaled by movement_gain)",
    "prep_x": "log-rate per unit of the x component of the preparatory signal (already scaled by movement_gain)",
    "prep_y": "log-rate per unit of the y component of the preparatory signal (already scaled by movement_gain)",
    "prep_untuned_gain": "log-rate per unit of the untuned preparatory ramp (already scaled by movement_gain)",
}

CHANNEL_GOOD, CHANNEL_DEAD, CHANNEL_NOISY = 0, 1, 2
CHANNEL_STATUS_NAMES = ("good", "dead", "noisy")


@dataclass(frozen=True)
class RegionSegment:
    """Axial span of the shank inside one brain region. ``y_lo_um < y_hi_um``."""

    region: str
    y_lo_um: float
    y_hi_um: float
    units_per_mm: float | None = None     # measured on this stretch; None = the density of the region
    multiunit_per_mm: float = 0.0         # poorly isolated clusters measured on this stretch


@dataclass(frozen=True)
class ProbePlacement:
    array: ElectrodeArray                 # recorded channels; channel_id = 0..n-1
    segments: tuple[RegionSegment, ...]   # contiguous, sorted by y, covering all sites
    tip_ccf_um: np.ndarray                # [3], CCF position of probe-frame origin
    axes_ccf: np.ndarray                  # [3, 3] rows = CCF directions of probe x, y, z (unit, orthogonal)
    trajectory: str
    provenance: str                       # "placeholder" or the source insertion / calibration split

    def to_ccf(self, xyz_um: np.ndarray) -> np.ndarray:
        return self.tip_ccf_um + np.asarray(xyz_um, dtype=np.float64) @ self.axes_ccf

    def region_at(self, y_um: float) -> str:
        for segment in self.segments:
            if y_um < segment.y_hi_um:
                return segment.region
        return self.segments[-1].region


@dataclass(frozen=True)
class NeuronTable:
    neuron_id: np.ndarray                 # int32 [N] = arange(N)
    region: tuple[str, ...]               # [N]
    cell_class: tuple[str, ...]           # [N] "broad" | "narrow" (waveform class, not a verified cell type)
    xyz_um: np.ndarray                    # float64 [N, 3] probe frame at zero drift
    ccf_um: np.ndarray                    # float64 [N, 3]
    columns: dict[str, np.ndarray]        # each float64 [N]; NEURON_COLUMNS plus any OPTIONAL_COLUMNS in use

    def __post_init__(self) -> None:
        n = len(self.neuron_id)
        missing = set(NEURON_COLUMNS) - set(self.columns)
        extra = set(self.columns) - set(NEURON_COLUMNS) - set(OPTIONAL_COLUMNS)
        if missing or extra:
            raise ValueError(f"neuron columns differ from the contract: missing {missing}, extra {extra}")
        if not (len(self.region) == len(self.cell_class) == n and self.xyz_um.shape == self.ccf_um.shape == (n, 3)):
            raise ValueError("neuron table lengths differ")
        for name, values in self.columns.items():
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError(f"neuron column {name} must be a finite [N] array")

    def __len__(self) -> int:
        return len(self.neuron_id)

    def __getitem__(self, name: str) -> np.ndarray:
        if name in OPTIONAL_COLUMNS and name not in self.columns:
            return np.zeros(len(self))
        return self.columns[name]


@dataclass(frozen=True)
class StateSeries:
    """Regularly sampled state. ``values[name]`` is float64 [T]; t = index * dt_s."""

    dt_s: float
    values: dict[str, np.ndarray]
    units: dict[str, str]
    fields: dict[str, np.ndarray] = field(default_factory=dict)   # float32 [T, K] at depths field_depth_um [K]
    field_depth_um: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(next(iter(self.values.values())))

    @property
    def t_s(self) -> np.ndarray:
        return np.arange(self.n) * self.dt_s


# Trial columns, float64 [n_trials]; NaN where undefined. Side/choice: +1 right, -1 left, 0 none.
TRIAL_COLUMNS = ("start_s", "stim_on_s", "go_cue_s", "first_move_s", "response_s", "feedback_s", "end_s",
                 "side", "contrast", "choice", "correct", "prob_left")
# Behaviour series that must always exist (zeros when the mode does not use them).
BEHAVIOR_SERIES = ("wheel_position_rad", "wheel_velocity_rad_s", "paw_x_mm", "paw_y_mm", "paw_speed_mm_s",
                   "lick_rate_hz", "pupil", "stim_left", "stim_right", "choice_drive", "reward_drive",
                   "movement_speed_norm", "movement_velocity_norm")


@dataclass(frozen=True)
class Behavior:
    mode: str
    series: StateSeries
    trials: dict[str, np.ndarray]
    lick_times_s: np.ndarray


@dataclass(frozen=True)
class SpikeTrains:
    """All resolved spikes, sorted by sample then neuron_id. ``sample`` is the trough sample."""

    times_s: np.ndarray                   # float64 [S]
    sample: np.ndarray                    # int64 [S] = rint(times_s * fs)
    neuron_id: np.ndarray                 # int32 [S]
    amplitude_scale: np.ndarray           # float64 [S] per-spike multiplicative jitter

    def __len__(self) -> int:
        return len(self.sample)


@dataclass(frozen=True)
class DriftTrace:
    """Motion of tissue relative to the probe along y. A neuron at y0 sits at y0 + displacement(t, y0)."""

    t_s: np.ndarray                       # [T] increasing
    depths_um: np.ndarray                 # [D] increasing
    displacement_um: np.ndarray           # [T, D]


@dataclass(frozen=True)
class ChannelState:
    gain: np.ndarray                      # [C] multiplicative, mean 1
    offset_uv: np.ndarray                 # [C] static offset
    noise_uv: np.ndarray                  # [C] AP-band noise SD
    status: np.ndarray                    # int8 [C] CHANNEL_GOOD / DEAD / NOISY
    common_noise_uv: float = 0.0          # SD of noise that is identical on every live channel (removed by CAR)


@dataclass(frozen=True)
class HashUnits:
    """Unresolved background units. Rendered in the trace, never counted as ground-truth targets."""

    xyz_um: np.ndarray                    # [H, 3]
    amplitude_uv: np.ndarray              # [H] trough magnitude on the closest site
    decay_um: np.ndarray                  # [H]
    trough_ms: np.ndarray                 # [H]
    sample: np.ndarray                    # int64 [K] event samples, sorted
    unit: np.ndarray                      # int32 [K] index into the unit arrays


@dataclass(frozen=True)
class Artifacts:
    sample: np.ndarray                    # int64 [A] onset
    amplitude_uv: np.ndarray              # [A] signed peak
    duration_ms: np.ndarray               # [A]
    channel_gain: np.ndarray              # [A, C] near 1 on every channel (common mode)


@dataclass(frozen=True)
class VirtualSession:
    """Complete ground truth. The voltage trace is a pure function of this object."""

    config: "object"                      # simfactory.config.FactoryConfig
    seeds: "object"                       # simfactory.seeds.SeedTree
    placement: ProbePlacement
    neurons: NeuronTable
    latent: StateSeries                   # "global", "osc", "arousal", "region:<acronym>" (z-scored units)
    behavior: Behavior
    spikes: SpikeTrains
    drift: DriftTrace
    channels: ChannelState
    hash_units: HashUnits
    artifacts: Artifacts
    provenance: dict[str, object] = field(default_factory=dict)

    @property
    def sample_rate_hz(self) -> float:
        return self.config.probe.sample_rate_hz

    @property
    def n_samples(self) -> int:
        return self.config.n_samples
