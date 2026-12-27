"""Latent state processes and their projection onto neuron log-rates.

Series (all unit variance, z units): ``global`` (OU), ``arousal`` (0.8 OU + 0.6 z(pupil)), ``osc`` (noise-driven
damped rotation) and ``region:<acronym>`` (OU, sharing a common factor so that regions never co-recorded still have
a correlation of ``REGION_SHARED_CORRELATION``). That shared factor is a modelling assumption that bridges regions
which were never recorded together; it is not measured.

With priors that describe two shared factors (mode ``task_shared2``) the series ``shared1`` and ``shared2`` replace
``global`` and the region factors: held-out IBL neurons are predicted better that way (reports/simfactory/dynamics.md),
and regions differ only in how strongly their neurons load.

With mode ``task_local`` shared drive is a fast and a slow field over depth and time. Each is a sum of a part that is the
same along the whole probe (series ``fast`` and ``slow``) and a part whose correlation falls off exponentially with
distance. An optional third factor, ``state``, is slow and probe-wide with loadings of either sign: it leaves the mean
correlation at zero but gives units a common slow component. In real recordings correlation depends on distance and not on region membership
(reports/simfactory/covariance.json).

Each series draws from its own rng path keyed by name, so adding a region leaves the other series unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.signal import lfilter

from simfactory.config import FactoryConfig
from simfactory.contracts import Behavior, NeuronTable, StateSeries
from simfactory.motor import motor_drive
from simfactory.prior_set import PriorSet
from simfactory.seeds import SeedTree

REGION_SHARED_CORRELATION = 0.3
FIELDS = ("fast", "slow")
KNOT_UM = 40.0                   # depth grid of the fields; a neuron takes the nearest knot
AROUSAL_OU_WEIGHT = 0.8
AROUSAL_PUPIL_WEIGHT = 0.6
MIDLINE_CCF_ML = 5739.0          # CCF ml > midline is the right hemisphere (AGENTS / contracts)
LICK_NORM_HZ = 7.0               # lick drive is lick_rate_hz / 7 so that lick_gain is per 7 Hz of licking
MODE_SHARED = {                  # shared factors that each dynamics mode keeps (nested ladder)
    "independent": (),
    "global_ar1": ("global",),
    "region_ar1": ("global", "region"),
    "task_glm": ("global", "region", "osc", "arousal"),
    "task_shared2": ("shared", "osc", "arousal"),
    "task_local": ("local", "osc", "arousal"),
}


def grid_times(config: FactoryConfig) -> tuple[float, int, np.ndarray]:
    """Grid step, sample count ``ceil(duration/dt) + 1`` and times ``k * dt``."""
    dt = float(config.dynamics.grid_dt_s)
    n = int(math.ceil(round(config.duration_s / dt, 9))) + 1
    return dt, n, np.arange(n) * dt


def ou_process(n: int, dt: float, tau_s: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary unit-variance OU process, exact discretisation, started from its stationary law."""
    phi = math.exp(-dt / tau_s)
    scale = math.sqrt(1.0 - phi * phi)
    innovations = rng.standard_normal(n)
    y0 = rng.standard_normal()
    out, _ = lfilter([scale], [1.0, -phi], innovations, zi=[phi * y0])
    return out


def field_process(n: int, dt: float, tau_s: float, knots: int, length_um: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance Gaussian field [n, knots] with correlation exp(-|lag| / tau) exp(-|distance| / length)."""
    space, time_ = math.exp(-KNOT_UM / length_um), math.exp(-dt / tau_s)
    x = rng.standard_normal((n, knots), dtype=np.float32)
    x[:, 1:] *= math.sqrt(1.0 - space * space)
    x = lfilter([1.0], [1.0, -space], x, axis=1)
    x[1:] *= math.sqrt(1.0 - time_ * time_)
    return lfilter([1.0], [1.0, -time_], x, axis=0).astype(np.float32)


def nearest_knot(y_um: np.ndarray, depth_um: np.ndarray) -> np.ndarray:
    return np.clip(np.rint((np.asarray(y_um) - depth_um[0]) / KNOT_UM), 0, depth_um.size - 1).astype(np.int64)


def osc_process(n: int, dt: float, freq_hz: float, bandwidth_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance stochastic damped rotation: AR(2) with poles at radius exp(-pi*bw*dt), angle 2*pi*f*dt."""
    radius = math.exp(-math.pi * bandwidth_hz * dt)
    phi1 = 2.0 * radius * math.cos(2.0 * math.pi * freq_hz * dt)
    phi2 = -radius * radius
    # Innovation SD giving stationary variance 1 for an AR(2):
    # gamma0 = s2 (1 - phi2) / ((1 + phi2) ((1 - phi2)^2 - phi1^2)).
    sigma = math.sqrt((1.0 + phi2) * ((1.0 - phi2) ** 2 - phi1 * phi1) / (1.0 - phi2))
    burn = min(int(math.ceil(8.0 / (math.pi * bandwidth_hz * dt))), 50 * n + 1000)
    innovations = rng.standard_normal(n + burn) * sigma
    y = lfilter([1.0], [1.0, -phi1, -phi2], innovations)
    return y[burn:]


def lowpass(x: np.ndarray, dt: float, tau_s: float) -> np.ndarray:
    """Causal first-order low-pass (exponential smoothing) with time constant tau_s, zero initial state."""
    alpha = 1.0 - math.exp(-dt / tau_s)
    return lfilter([alpha], [1.0, -(1.0 - alpha)], np.asarray(x, dtype=np.float64))


def zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    if sd <= 0:
        return np.zeros_like(x, dtype=np.float64)
    return (np.asarray(x, dtype=np.float64) - float(np.mean(x))) / sd


def sample_latent(config: FactoryConfig, priors: PriorSet, regions: Sequence[str], behavior: Behavior,
                  seeds: SeedTree, span_um: tuple[float, float] = (0.0, 3840.0)) -> StateSeries:
    dt, n, _ = grid_times(config)
    if behavior.series.n != n:
        raise ValueError(f"behaviour has {behavior.series.n} samples, latent grid needs {n}")
    tau = priors.dynamics
    mode = config.dynamics.mode or priors.latent_mode
    two_factors, local = mode == "task_shared2", mode == "task_local"
    values: dict[str, np.ndarray] = {}
    fields: dict[str, np.ndarray] = {}
    depth = None
    if local:
        p = priors.local
        if p is None:
            raise ValueError(f"priors {priors.name!r} do not describe local fields; use another dynamics.mode")
        depth = np.arange(math.floor(span_um[0] / KNOT_UM), math.ceil(span_um[1] / KNOT_UM) + 1) * KNOT_UM
        for k, name in enumerate(FIELDS):
            wide, tau_s = p["wide_fraction"][k], p["tau_s"][k]
            values[name] = field_process(n, dt, tau_s, 1, KNOT_UM, seeds.rng("latent", name))[:, 0].astype(np.float64)
            own = field_process(n, dt, tau_s, depth.size, p["length_um"][k], seeds.rng("latent", "field", name))
            fields[name] = (math.sqrt(wide) * values[name][:, None] + math.sqrt(1.0 - wide) * own).astype(np.float32)
        if p.get("state_loading_sd"):
            values["state"] = ou_process(n, dt, p["state_tau_s"], seeds.rng("latent", "state"))
    elif two_factors:
        for k, tau_s in enumerate(priors.shared["tau_s"], start=1):
            values[f"shared{k}"] = ou_process(n, dt, tau_s, seeds.rng("latent", f"shared{k}"))
    else:
        values["global"] = ou_process(n, dt, tau("global_tau_s"), seeds.rng("latent", "global"))
    values |= {
        "osc": osc_process(n, dt, tau("osc_hz"), tau("osc_bandwidth_hz"), seeds.rng("latent", "osc")),
    }
    arousal_ou = ou_process(n, dt, tau("arousal_tau_s"), seeds.rng("latent", "arousal"))
    values["arousal"] = (AROUSAL_OU_WEIGHT * arousal_ou
                         + AROUSAL_PUPIL_WEIGHT * zscore(behavior.series.values["pupil"]))
    regional = not (two_factors or local)
    common = None if not regional else ou_process(n, dt, tau("region_tau_s"), seeds.rng("latent", "region_common"))
    rho = REGION_SHARED_CORRELATION
    for acronym in sorted(set(regions)) if regional else ():
        own = ou_process(n, dt, tau("region_tau_s"), seeds.rng("latent", "region", acronym))
        values[f"region:{acronym}"] = math.sqrt(rho) * common + math.sqrt(1.0 - rho) * own
    units = {name: "z (unit variance)" for name in values}
    return StateSeries(dt_s=dt, values=values, units=units, fields=fields, field_depth_um=depth)


def contralateral_is_left(ccf_ml: np.ndarray | float) -> np.ndarray:
    """True where the contralateral visual stimulus is the left one (right-hemisphere neurons, CCF ml > midline)."""
    return np.asarray(ccf_ml, dtype=np.float64) > MIDLINE_CCF_ML


def _shift_per_neuron(x: np.ndarray, lag_s: np.ndarray, dt: float) -> np.ndarray:
    """out[t, i] = x(t + lag_i), linear interpolation, edges clamped. Positive lag = neural activity leads."""
    n = x.shape[0]
    pos = np.arange(n)[:, None] + lag_s[None, :] / dt
    pos = np.clip(pos, 0.0, n - 1.0)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    frac = pos - i0
    return x[i0] * (1.0 - frac) + x[i1] * frac


def log_rate_drive(config: FactoryConfig, neurons: NeuronTable, latent: StateSeries, behavior: Behavior,
                   ids: np.ndarray | None = None) -> np.ndarray:
    """Sum of loading * series for each neuron, float32 [T, N]. Excludes the rate baseline and the normaliser.

    The knobs ``shared_gain`` and ``movement_gain`` are already inside the neuron table's loadings.
    """
    dt = latent.dt_s
    sel = np.arange(len(neurons)) if ids is None else np.asarray(ids, dtype=np.int64)
    t_len, n_sel = latent.n, sel.size
    mode = config.dynamics.mode or ("task_shared2" if "shared1" in latent.values else
                                    "task_local" if latent.fields else "task_glm")
    keep = MODE_SHARED[mode]
    col = {name: neurons[name][sel] for name in ("shared1_loading", "shared2_loading", "global_loading",
                                                  "region_loading", "osc_loading", "stim_gain",
                                                  "stim_ipsi_gain", "choice_gain", "movement_gain",
                                                  "movement_dir_gain", "movement_lag_s", "lick_gain", "reward_gain",
                                                  "arousal_gain")}
    series = behavior.series.values
    drive = np.zeros((t_len, n_sel))

    if "global" in keep:
        drive += np.outer(latent.values["global"], col["global_loading"])
    if "shared" in keep:
        for name in ("shared1", "shared2"):
            drive += np.outer(latent.values[name], col[f"{name}_loading"])
    if "local" in keep:
        knot = nearest_knot(neurons.xyz_um[sel, 1], latent.field_depth_um)
        for name in FIELDS:
            drive += latent.fields[name][:, knot] * neurons[f"{name}_loading"][sel][None, :]
        if "state" in latent.values:
            drive += np.outer(latent.values["state"], neurons["state_loading"][sel])
    if "region" in keep:
        names = sorted({neurons.region[i] for i in sel})
        region_series = np.stack([latent.values[f"region:{name}"] for name in names], axis=1)
        index = np.array([names.index(neurons.region[i]) for i in sel], dtype=np.int64)
        drive += region_series[:, index] * col["region_loading"][None, :]
    if "osc" in keep:
        drive += np.outer(latent.values["osc"], col["osc_loading"])
    if "arousal" in keep:
        drive += np.outer(latent.values["arousal"], col["arousal_gain"])

    contra_left = contralateral_is_left(neurons.ccf_um[sel, 2])
    stim_left = series["stim_left"][:, None]
    stim_right = series["stim_right"][:, None]
    contra = np.where(contra_left[None, :], stim_left, stim_right)
    ipsi = np.where(contra_left[None, :], stim_right, stim_left)
    drive += col["stim_gain"][None, :] * contra + col["stim_ipsi_gain"][None, :] * ipsi

    drive += col["choice_gain"][None, :] * series["choice_drive"][:, None]
    lag = col["movement_lag_s"]
    speed = _shift_per_neuron(series["movement_speed_norm"], lag, dt)
    velocity = _shift_per_neuron(series["movement_velocity_norm"], lag, dt)
    drive += col["movement_gain"][None, :] * speed + col["movement_dir_gain"][None, :] * velocity
    drive += col["lick_gain"][None, :] * (series["lick_rate_hz"] / LICK_NORM_HZ)[:, None]
    drive += col["reward_gain"][None, :] * series["reward_drive"][:, None]
    drive += motor_drive(neurons, behavior.series, ids)     # reach / paw only; exactly zero in other modes
    return drive.astype(np.float32)
