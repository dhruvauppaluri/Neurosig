"""Latent global/region AR(1) state and an explicit behavior trajectory."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from edge.simfactory.population import NeuronRecord
from edge.simfactory.priors import CalibrationTable


@dataclass
class LatentTrajectory:
    t_s: np.ndarray
    global_factors: dict[str, np.ndarray]
    region_factors: dict[str, np.ndarray]
    behavior: dict[str, np.ndarray]
    neuron_factors: dict[str, np.ndarray] = field(default_factory=dict)
    dynamics_model: str = "existing_generator"

    def to_arrays(self) -> dict[str, np.ndarray]:
        arrays = {"t_s": np.asarray(self.t_s, dtype=np.float64)}
        for name, values in self.global_factors.items():
            arrays[f"global_{name}"] = np.asarray(values, dtype=np.float64)
        for name, values in self.region_factors.items():
            arrays[f"region_{name}"] = np.asarray(values, dtype=np.float64)
        for name, values in self.behavior.items():
            arrays[f"behavior_{name}"] = np.asarray(values, dtype=np.float64)
        for name, values in self.neuron_factors.items():
            arrays[f"neuron_{name}"] = np.asarray(values, dtype=np.float64)
        return arrays


def _ar1(rng: np.random.Generator, n: int, phi: float, scale: float = 1.0) -> np.ndarray:
    noise = rng.normal(0.0, scale * np.sqrt(max(1e-12, 1.0 - phi * phi)), size=n)
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, scale)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + noise[i]
    return out


def simulate_latent(
    rng: np.random.Generator,
    *,
    duration_s: float,
    latent_hz: float,
    neurons: list[NeuronRecord],
    table: CalibrationTable,
) -> LatentTrajectory:
    """Evolve global and region AR(1) factors and a simple IBL-like behavior path.

    The behavior variables are explicit placeholders for stimulus, choice, wheel,
    lick, and pupil. They are not fit to real IBL trials.
    """
    n = max(2, int(round(duration_s * latent_hz)))
    t_s = np.arange(n, dtype=np.float64) / float(latent_hz)
    dt = 1.0 / float(latent_hz)
    phi_slow = float(np.exp(-dt / 0.25))
    phi_fast = float(np.exp(-dt / 0.05))

    arousal = _ar1(rng, n, phi_slow, 1.0)
    oscillation = np.sin(2.0 * np.pi * 8.0 * t_s + float(rng.uniform(0, 2 * np.pi)))
    oscillation += 0.25 * _ar1(rng, n, phi_fast, 1.0)
    globals_ = {
        "arousal": arousal,
        "oscillation": oscillation,
        "shared_rate": 0.6 * arousal + 0.4 * oscillation,
    }

    regions = sorted({neuron.region for neuron in neurons})
    region_factors = {name: _ar1(rng, n, phi_slow, 1.0) for name in regions}

    prior = table.behavior
    trial_index = np.floor(t_s / prior.trial_duration_s).astype(int)
    n_trials = int(trial_index[-1]) + 1
    stim_side_trial = rng.choice([-1.0, 1.0], size=n_trials)
    contrast_trial = rng.choice([0.0, 0.25, 0.5, 1.0], size=n_trials)
    choice_trial = np.empty(n_trials, dtype=np.float64)
    for i in range(n_trials):
        p_right = 0.5 + 0.4 * stim_side_trial[i] * contrast_trial[i]
        choice_trial[i] = 1.0 if rng.random() < p_right else -1.0

    phase = np.mod(t_s, prior.trial_duration_s)
    stim_on = (phase >= prior.stimulus_onset_s).astype(np.float64)
    stim_side = stim_side_trial[trial_index] * stim_on
    contrast = contrast_trial[trial_index] * stim_on
    choice = np.where(phase >= prior.choice_delay_s, choice_trial[trial_index], 0.0)
    wheel_vel = prior.wheel_gain * choice * np.clip(
        (phase - prior.choice_delay_s) / 0.20, 0.0, 1.0
    )
    wheel_vel += 0.05 * _ar1(rng, n, phi_fast, 1.0)
    wheel_pos = np.cumsum(wheel_vel) * dt
    lick = np.zeros(n, dtype=np.float64)
    lick_prob = prior.lick_rate_hz * dt * (choice != 0.0)
    lick[rng.random(n) < lick_prob] = 1.0
    pupil = 1.0 / (1.0 + np.exp(-arousal))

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
    }
    return LatentTrajectory(
        t_s=t_s,
        global_factors=globals_,
        region_factors=region_factors,
        behavior=behavior,
        dynamics_model="existing_generator",
    )


def simulate_latent_model(
    rng: np.random.Generator,
    *,
    duration_s: float,
    latent_hz: float,
    neurons: list[NeuronRecord],
    table: CalibrationTable,
    model: str,
    fit: dict | None = None,
) -> LatentTrajectory:
    """Simulate one of the BF-3 comparison models, keeping the behavior path."""
    base = simulate_latent(
        rng,
        duration_s=duration_s,
        latent_hz=latent_hz,
        neurons=neurons,
        table=table,
    )
    n = int(base.t_s.size)
    dt = 1.0 / float(latent_hz)
    fit = fit or {}
    if model in {"existing_generator", "global_region_ar1"}:
        if model == "global_region_ar1":
            tau_g = float(fit.get("global_tau_s", 0.25))
            tau_r = float(fit.get("region_tau_s", 0.25))
            phi_g = float(np.exp(-dt / max(tau_g, dt)))
            phi_r = float(np.exp(-dt / max(tau_r, dt)))
            arousal = _ar1(rng, n, phi_g, 1.0)
            oscillation = np.sin(2.0 * np.pi * 8.0 * base.t_s + float(rng.uniform(0, 2 * np.pi)))
            regions = {
                name: _ar1(rng, n, phi_r, 1.0) for name in sorted(base.region_factors)
            }
            base.global_factors = {
                "arousal": arousal,
                "oscillation": oscillation,
                "shared_rate": 0.6 * arousal + 0.4 * oscillation,
            }
            base.region_factors = regions
        base.dynamics_model = model
        return base

    zeros = np.zeros(n, dtype=np.float64)
    if model == "independent_inhomogeneous_poisson":
        tau = float(fit.get("independent_tau_s", 0.25))
        scale = float(fit.get("independent_mod_scale", 0.4))
        phi = float(np.exp(-dt / max(tau, dt)))
        neuron_factors = {
            str(neuron.neuron_id): scale * _ar1(rng, n, phi, 1.0) for neuron in neurons
        }
        base.global_factors = {"arousal": zeros, "oscillation": zeros, "shared_rate": zeros}
        base.region_factors = {name: zeros.copy() for name in base.region_factors}
        base.neuron_factors = neuron_factors
        base.dynamics_model = model
        return base

    if model == "shared_global_ar1":
        tau = float(fit.get("global_tau_s", 0.25))
        phi = float(np.exp(-dt / max(tau, dt)))
        shared = _ar1(rng, n, phi, 1.0)
        base.global_factors = {"arousal": shared, "oscillation": zeros, "shared_rate": shared}
        base.region_factors = {name: zeros.copy() for name in base.region_factors}
        base.dynamics_model = model
        return base

    if model == "task_movement_glm":
        base.global_factors = {"arousal": zeros, "oscillation": zeros, "shared_rate": zeros}
        base.region_factors = {name: zeros.copy() for name in base.region_factors}
        beta = fit.get("glm_beta_median", [0.0, 0.0, 0.0, 0.0, 0.0])
        stim = base.behavior["stimulus_side"] * base.behavior["stimulus_contrast"]
        choice = base.behavior["choice"]
        wheel = np.abs(base.behavior["wheel_velocity"])
        lick = base.behavior["lick"]
        drive = (
            float(beta[1]) * stim
            + float(beta[2]) * choice
            + float(beta[3]) * wheel
            + float(beta[4]) * lick
        )
        drive = drive - float(np.mean(drive))
        base.behavior["glm_drive"] = drive
        base.dynamics_model = model
        return base

    if model == "gpfa_ar1":
        dim = int(fit.get("gpfa_dim", 3))
        phis = fit.get("gpfa_phi", [0.8] * dim)
        factors = []
        for j in range(dim):
            tau = float(fit.get("global_tau_s", 0.25))
            phi = float(phis[j]) if j < len(phis) else float(np.exp(-dt / tau))
            # Convert a 50 ms phi to the latent grid when the stored phi is coarse.
            if abs(phi) <= 0.99:
                factors.append(_ar1(rng, n, float(np.clip(phi, -0.99, 0.99)), 1.0))
        stacked = np.stack(factors, axis=0) if factors else zeros[None, :]
        shared = np.mean(stacked, axis=0)
        base.global_factors = {
            "arousal": shared,
            "oscillation": zeros,
            "shared_rate": shared,
        }
        for j, series in enumerate(stacked):
            base.global_factors[f"gpfa_{j}"] = series
        base.region_factors = {name: zeros.copy() for name in base.region_factors}
        base.dynamics_model = model
        return base

    raise ValueError(f"unknown dynamics model: {model}")


def interpolate_latent(latent: LatentTrajectory, t_s: float, series: np.ndarray) -> float:
    if t_s <= latent.t_s[0]:
        return float(series[0])
    if t_s >= latent.t_s[-1]:
        return float(series[-1])
    return float(np.interp(t_s, latent.t_s, series))
