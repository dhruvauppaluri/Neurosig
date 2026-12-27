"""Kinematics behavior generator. Default factory path does not call this."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.latent import LatentTrajectory, _ar1, simulate_latent
from edge.simfactory.population import NeuronRecord
from edge.simfactory.priors import CalibrationTable
from edge.simfactory.spikes import default_latent_drive


DEFAULT_FIT = {
    "trial_duration_s": 2.0,
    "stimulus_onset_s": 0.4,
    "prep_duration_s": 0.25,
    "movement_duration_s": 0.45,
    "wheel_peak_abs": 4.0,
    "paw_peak_abs": 40.0,
    "lick_rate_hz": 1.5,
    "pupil_median": 12.0,
    "population_lag_s": 0.05,
    "wheel_unit": "rad/s",
    "paw_unit": "pixel/s",
    "pupil_unit": "pixel",
    "status": "unfitted_defaults",
}


def _fit_value(fit: dict[str, Any] | None, key: str) -> Any:
    source = fit or {}
    if key in source and source[key] is not None:
        return source[key]
    return DEFAULT_FIT[key]


def simulate_kinematics(
    rng: np.random.Generator,
    *,
    duration_s: float,
    latent_hz: float,
    neurons: list[NeuronRecord],
    table: CalibrationTable,
    fit: dict[str, Any] | None = None,
) -> LatentTrajectory:
    """Generate preparatory and movement phases driven by a latent movement state.

    Behavior traces here are synthetic. They are not measured IBL or Steinmetz
    recordings. Fitted scalars come from the calibration split when provided.
    """
    base = simulate_latent(
        rng,
        duration_s=duration_s,
        latent_hz=latent_hz,
        neurons=neurons,
        table=table,
    )
    n = int(base.t_s.size)
    dt = 1.0 / float(latent_hz)
    t_s = base.t_s
    trial_duration = float(_fit_value(fit, "trial_duration_s"))
    stim_onset = float(_fit_value(fit, "stimulus_onset_s"))
    prep_duration = float(_fit_value(fit, "prep_duration_s"))
    move_duration = float(_fit_value(fit, "movement_duration_s"))
    wheel_peak = float(_fit_value(fit, "wheel_peak_abs"))
    paw_peak = float(_fit_value(fit, "paw_peak_abs"))
    lick_rate = float(_fit_value(fit, "lick_rate_hz"))
    pupil_median = float(_fit_value(fit, "pupil_median"))
    lag_s = float(_fit_value(fit, "population_lag_s"))

    trial_index = np.floor(t_s / max(trial_duration, dt)).astype(int)
    n_trials = int(trial_index[-1]) + 1
    stim_side_trial = rng.choice([-1.0, 1.0], size=n_trials)
    contrast_trial = rng.choice([0.0, 0.25, 0.5, 1.0], size=n_trials)
    choice_trial = np.empty(n_trials, dtype=np.float64)
    for i in range(n_trials):
        p_right = 0.5 + 0.4 * stim_side_trial[i] * contrast_trial[i]
        choice_trial[i] = 1.0 if rng.random() < p_right else -1.0

    phase = np.mod(t_s, trial_duration)
    move_onset = stim_onset + prep_duration
    stim_on = (phase >= stim_onset).astype(np.float64)
    stim_side = stim_side_trial[trial_index] * stim_on
    contrast = contrast_trial[trial_index] * stim_on
    in_prep = (phase >= stim_onset) & (phase < move_onset)
    in_move = (phase >= move_onset) & (phase < move_onset + move_duration)
    choice = np.where(phase >= move_onset, choice_trial[trial_index], 0.0)

    prep_u = np.clip((phase - stim_onset) / max(prep_duration, dt), 0.0, 1.0)
    latent_prep = np.where(in_prep | in_move, np.sin(0.5 * np.pi * prep_u), 0.0)
    move_u = np.clip((phase - move_onset) / max(move_duration, dt), 0.0, 1.0)
    latent_movement = np.where(in_move, np.sin(np.pi * move_u), 0.0)
    # Wheel follows the latent movement state after the fitted lag.
    lag_bins = int(round(max(lag_s, 0.0) / dt))
    delayed = np.zeros(n, dtype=np.float64)
    if lag_bins <= 0:
        delayed = latent_movement.copy()
    elif lag_bins < n:
        delayed[lag_bins:] = latent_movement[:-lag_bins]
    wheel_vel = choice_trial[trial_index] * wheel_peak * delayed
    wheel_vel += 0.03 * wheel_peak * _ar1(rng, n, float(np.exp(-dt / 0.05)), 1.0)
    wheel_pos = np.cumsum(wheel_vel) * dt
    paw_speed = paw_peak * delayed * (choice != 0.0)
    paw_speed += 0.05 * paw_peak * np.abs(_ar1(rng, n, float(np.exp(-dt / 0.04)), 1.0))
    lick = np.zeros(n, dtype=np.float64)
    lick_prob = lick_rate * dt * (phase >= move_onset)
    lick[rng.random(n) < lick_prob] = 1.0
    pupil = pupil_median * (0.85 + 0.15 / (1.0 + np.exp(-base.global_factors["arousal"])))
    phase_code = np.zeros(n, dtype=np.float64)
    phase_code[in_prep] = 1.0
    phase_code[in_move] = 2.0

    behavior = {
        "trial_index": trial_index.astype(np.float64),
        "stimulus_side": stim_side,
        "stimulus_contrast": contrast,
        "choice": choice,
        "wheel_position": wheel_pos,
        "wheel_velocity": wheel_vel,
        "lick": lick,
        "pupil": pupil,
        "phase_s": phase,
        "latent_prep": latent_prep,
        "latent_movement": latent_movement,
        "paw_speed": paw_speed,
        "movement_phase": phase_code,
        "movement_onset_s": np.full(n, move_onset, dtype=np.float64),
    }
    base.behavior = behavior
    base.dynamics_model = "kinematics"
    return base


def kinematics_drive(neuron: NeuronRecord, latent: LatentTrajectory, t_s: float) -> float:
    """Drive spikes from latent prep/movement, which precede wheel velocity."""
    idx = int(np.clip(np.searchsorted(latent.t_s, t_s, side="right") - 1, 0, len(latent.t_s) - 1))
    drive = default_latent_drive(neuron, latent, t_s)
    wheel = latent.behavior.get("wheel_velocity")
    if wheel is not None:
        drive -= neuron.move_weight * float(wheel[idx])
    prep = latent.behavior.get("latent_prep")
    move = latent.behavior.get("latent_movement")
    prep_term = 0.0 if prep is None else float(prep[idx])
    move_term = 0.0 if move is None else float(move[idx])
    drive += neuron.move_weight * (0.55 * prep_term + 1.0 * move_term)
    return float(drive)
