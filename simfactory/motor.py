"""Motor tuning for the reach and paw modes: 2-D hand-velocity tuning and a preparatory ramp.

ASSUMPTION-BASED SKETCH. Every constant below is labelled ASSUMED. Nothing here is calibrated on mice, and the
reach and paw modes are not evidence about mice. They exist so that the decoders and structure statistics in
``simfactory.kinematics`` have a movement signal with a known answer.

Reference data: the Neural Latents Benchmark MC_Maze recording (rhesus macaque) was used only to check the ORDER OF
MAGNITUDE of the structure this sketch produces (fraction of units modulated in the preparatory epoch, preparatory
and movement tuning correlation, decoding above the shift null). Monkey data never enters the mouse priors
(``simfactory/priors/*.json`` are untouched by this module), and no constant here was fitted to a monkey number
that is then reported as validation. The tuning-correlation target in particular was chosen from "nearly
uncorrelated", not from a fit.

Model. For neuron n with preferred movement direction theta_m and preparatory preferred direction theta_p:

    log-rate drive(t) = gain * [ move_vx_n * vx(t + lag_n) + move_vy_n * vy(t + lag_n)
                               + prep_x_n * px(t) + prep_y_n * py(t) + prep_untuned_gain_n * r(t) ]

* vx, vy: hand velocity normalised to a peak of 1 (``behavior.py``), delayed by the neuron's existing
  ``movement_lag_s``. The preparatory series are not delayed: they are already before movement.
* (px, py) = r(t) * u, where u is the unit vector of the target direction and r(t) is a smooth ramp-and-hold
  from target_on to movement onset. r collapses to 0 at movement onset, so the signal exists only in
  [target_on, movement onset).
* ``gain`` is ``config.behavior.movement_gain``. It is applied ONCE, inside ``motor_columns``. ``motor_drive``
  multiplies nothing, so a gain of 0 gives exactly zero columns and exactly zero drive.

Dynamics mode: like the other task gains, the motor columns are zero unless the dynamics mode keeps task gains.
Wheel and passive sessions: the motor columns are optional and absent, and the motor series are absent, so their
drive is exactly zero and their truth arrays are unchanged (see the identity test in
``simfactory/tests/test_motor.py``).

Heavy-tailed gains. Tuning amplitudes are drawn from a two-component mixture (a strongly tuned minority and a
weakly tuned majority, each lognormal) rather than a Gaussian. This is an ASSUMPTION: a Gaussian with the same mean
has many units with the wrong sign and too few strong units, and the untuned preparatory gain uses a Laplace
(heavy-tailed) distribution for the same reason.
"""

from __future__ import annotations

import math

import numpy as np

from simfactory.config import FactoryConfig
from simfactory.contracts import StateSeries

MOTOR_MODES = ("reach", "paw")
MOTOR_SERIES = ("hand_vx_norm", "hand_vy_norm", "prep_x", "prep_y")
MOTOR_COLUMNS = ("move_vx", "move_vy", "prep_x", "prep_y", "prep_untuned_gain")

# ASSUMED constants. Each is a sketch choice; none is measured.
STRONG_FRACTION = 0.25                      # ASSUMED: share of strongly tuned units in each tuned population
MOVE_GAIN_STRONG = (0.8, 0.3)               # ASSUMED: (median, lognormal sd) of strong movement tuning
MOVE_GAIN_WEAK = (0.15, 0.6)                # ASSUMED: (median, lognormal sd) of weak movement tuning
PREP_GAIN_STRONG = (0.6, 0.3)               # ASSUMED: (median, lognormal sd) of strong preparatory tuning
PREP_GAIN_WEAK = (0.12, 0.6)                # ASSUMED: (median, lognormal sd) of weak preparatory tuning
PREP_UNTUNED_LAPLACE_SCALE = 0.3            # ASSUMED: Laplace scale of the signed, direction-free preparatory gain
PREP_MOVE_CORR = 0.1                        # ASSUMED: target mean cosine between preparatory and movement tuning
PREP_MOVE_JITTER_RAD = 0.3                  # ASSUMED: per-unit spread of the preparatory-movement angle
PREP_RAMP_S = 0.2                           # ASSUMED: time for the preparatory ramp to reach its hold level


def prep_ramp(elapsed_s: np.ndarray) -> np.ndarray:
    """Smoothstep ramp from 0 at target_on to 1 after PREP_RAMP_S, then held. Input is time since target_on."""
    s = np.clip(np.asarray(elapsed_s, dtype=np.float64) / PREP_RAMP_S, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _mixture_gain(rng: np.random.Generator, n: int, strong: tuple[float, float],
                  weak: tuple[float, float]) -> np.ndarray:
    """Non-negative two-component lognormal mixture: a strong minority and a weak majority."""
    is_strong = rng.uniform(size=n) < STRONG_FRACTION
    strong_draw = rng.lognormal(math.log(strong[0]), strong[1], size=n)
    weak_draw = rng.lognormal(math.log(weak[0]), weak[1], size=n)
    return np.where(is_strong, strong_draw, weak_draw)


def prep_move_offset(rng_offset_sign: np.random.Generator, rng_jitter: np.random.Generator, n: int,
                     corr: float = PREP_MOVE_CORR) -> np.ndarray:
    """Angle (rad) from the movement to the preparatory preferred direction, one per unit.

    Each unit's offset is +-arccos(c) plus a Gaussian jitter of SD PREP_MOVE_JITTER_RAD, with a random sign.
    For a unit with cosine tuning, the correlation of its preparatory and movement tuning over directions equals
    cos(offset). The constant c is chosen so that E[cos(offset)] = ``corr`` exactly:
    E[cos(a + j)] = cos(a) exp(-sd^2 / 2), so cos(a) = corr * exp(sd^2 / 2).
    """
    if not -1.0 < corr < 1.0:
        raise ValueError("corr must lie strictly between -1 and 1")
    sd = PREP_MOVE_JITTER_RAD
    cos_a = min(corr * math.exp(sd * sd / 2.0), 1.0 - 1e-12)
    a = math.acos(cos_a)
    sign = rng_offset_sign.choice(np.array([-1.0, 1.0]), size=n)
    return sign * a + rng_jitter.normal(0.0, sd, n)


def motor_columns(config: FactoryConfig, rng, n: int) -> dict[str, np.ndarray]:
    """Per-neuron motor loadings, each float64 [n]. ``rng(name)`` is the per-segment named-stream callable.

    Returns NO columns unless the behaviour mode is reach or paw and the dynamics mode keeps task gains: they are
    optional columns, so a table without them stores nothing new and keeps its checksums. The movement gain is
    multiplied in here, once.
    """
    if config.behavior.mode not in MOTOR_MODES or not str(config.dynamics.mode).startswith("task"):
        return {}
    gain = float(config.behavior.movement_gain)
    theta_m = rng("move_direction").uniform(0.0, 2.0 * math.pi, n)
    g_move = _mixture_gain(rng("move_gain"), n, MOVE_GAIN_STRONG, MOVE_GAIN_WEAK)
    offset = prep_move_offset(rng("prep_move_sign"), rng("prep_move_jitter"), n)
    theta_p = theta_m + offset
    g_prep = _mixture_gain(rng("prep_gain"), n, PREP_GAIN_STRONG, PREP_GAIN_WEAK)
    untuned = rng("prep_untuned_gain").laplace(0.0, PREP_UNTUNED_LAPLACE_SCALE, n)
    return {
        "move_vx": gain * g_move * np.cos(theta_m),
        "move_vy": gain * g_move * np.sin(theta_m),
        "prep_x": gain * g_prep * np.cos(theta_p),
        "prep_y": gain * g_prep * np.sin(theta_p),
        "prep_untuned_gain": gain * untuned,
    }


def _shift_per_neuron(x: np.ndarray, lag_s: np.ndarray, dt: float) -> np.ndarray:
    """out[t, i] = x(t + lag_i), linear interpolation, edges clamped. Same as ``latent._shift_per_neuron``.

    Copied rather than imported because ``latent`` imports this module.
    """
    n = x.shape[0]
    pos = np.arange(n)[:, None] + lag_s[None, :] / dt
    pos = np.clip(pos, 0.0, n - 1.0)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    frac = pos - i0
    return x[i0] * (1.0 - frac) + x[i1] * frac


def motor_drive(neurons, series: StateSeries, ids: np.ndarray | None = None) -> np.ndarray:
    """Motor part of the log-rate, float32 [T, N] (N = len(ids) or all neurons). Adds to ``log_rate_drive``.

    Returns zeros when the behaviour has no motor series (wheel, passive) or when the columns are zero, which is
    what a movement gain of 0 gives. Reads absent optional columns as zeros.
    """
    values = series.values
    sel = np.arange(len(neurons)) if ids is None else np.asarray(ids, dtype=np.int64)
    out = np.zeros((series.n, sel.size))
    if not all(name in values for name in MOTOR_SERIES):
        return out.astype(np.float32)
    dt = series.dt_s
    lag = neurons["movement_lag_s"][sel]
    vx = _shift_per_neuron(values["hand_vx_norm"], lag, dt)
    vy = _shift_per_neuron(values["hand_vy_norm"], lag, dt)
    out += neurons["move_vx"][sel][None, :] * vx + neurons["move_vy"][sel][None, :] * vy
    px = values["prep_x"][:, None]
    py = values["prep_y"][:, None]
    ramp = np.hypot(px, py)
    out += (neurons["prep_x"][sel][None, :] * px + neurons["prep_y"][sel][None, :] * py
            + neurons["prep_untuned_gain"][sel][None, :] * ramp)
    return out.astype(np.float32)
