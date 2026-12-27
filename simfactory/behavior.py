"""Behaviour generator: trials, wheel and paw kinematics, licks, pupil and task drives.

Every series is on the latent grid (``dynamics.grid_dt_s``). Trial structure follows the IBL task in outline only.
Amplitudes, durations and the paw geometry are placeholders from the priors or hand-set constants below, not fitted.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import cumulative_trapezoid

from simfactory.config import FactoryConfig
from simfactory.contracts import BEHAVIOR_SERIES, TRIAL_COLUMNS, Behavior, StateSeries
from simfactory.latent import grid_times, lowpass, ou_process, zscore
from simfactory.motor import MOTOR_MODES, MOTOR_SERIES, prep_ramp
from simfactory.prior_set import PriorSet
from simfactory.seeds import SeedTree

MINJERK_PEAK = 1.875             # peak of 30 s^2 (1 - s)^2, so minimum-jerk peak speed = 1.875 * amplitude / duration
REACH_TARGET_MM = 10.0
N_REACH_TARGETS = 8
PAW_RADIUS_MM = 31.0
PAW_ANGLE_GAIN = 0.3             # wheel angle (rad) -> paw angle; keeps paw excursions a few mm
PAW_LOWPASS_TAU_S = 0.05
PAW_REACH_MM = 8.0
PAW_WHEEL_SCALE = 0.3            # paw mode: the wheel is a minor component
REACH_RETURN_DELAY_S = 0.3
GROOM_RATE_HZ = 0.1
GROOM_DURATION_S = (1.0, 3.0)
GROOM_FREQ_HZ = (5.0, 8.0)
GROOM_AMP_MM = 2.0
WHEEL_JITTER_RAD_S = 0.005
REACTION_TIME_S = (0.08, 5.0)
QUIESCENCE_S = (0.4, 0.7)
BLOCK_LENGTH = (20, 100)         # inclusive, trials
CORRECT_END_S = 1.0
ERROR_END_S = 2.0
MIN_TRIAL_GAP_S = 0.1
SPONTANEOUS_WINDOW_PAD_S = 0.2
LICK_BOUT_S = 1.0
LICK_MIN_ISI_S = 0.08
LICK_ISI_LN_SD = 0.1
REWARD_TAU_S = 0.5
STIM_DELAY_S = 0.04
STIM_PEAK_S = 0.03               # gamma-like transient peaks STIM_DELAY_S + STIM_PEAK_S = 70 ms after onset
STIM_SUSTAINED = 0.3
STIM_DECAY_S = 0.1
PASSIVE_PULSE_S = 0.5
PASSIVE_MIN_GAP_S = 0.5
PASSIVE_MEAN_GAP_S = 2.0
CHOICE_RAMP_S = 0.1
CHOICE_DECAY_S = 0.1
PUPIL_TAU_S = 5.0
PUPIL_MOVE_WEIGHT = 0.5
PUPIL_MOVE_TAU_S = 0.5
WHEEL_MODES = ("ibl_wheel", "passive")
TRIAL_MODES = ("ibl_wheel", "paw", "reach")

Trial = dict  # internal record; TRIAL_COLUMNS are exported, extra keys stay private


def _reaction_time(rng: np.random.Generator, median_s: float, ln_sd: float) -> float:
    return float(np.clip(rng.lognormal(math.log(median_s), ln_sd), *REACTION_TIME_S))


def _ibl_trials(duration: float, beh: dict, rng: np.random.Generator) -> list[Trial]:
    contrasts = np.asarray(beh["contrasts"], dtype=np.float64)
    accuracy = np.asarray(beh["accuracy_by_contrast"], dtype=np.float64)
    interval = float(beh["trial_interval_s"])
    move_s = float(beh["movement_duration_s"])
    alternate = (0.2, 0.8) if rng.random() < 0.5 else (0.8, 0.2)
    trials: list[Trial] = []
    start = float(rng.uniform(0.5, 1.5))
    block_p, remaining, n_blocks = 0.5, 0, 0
    while True:
        if remaining == 0:
            block_p = 0.5 if n_blocks == 0 else alternate[(n_blocks - 1) % 2]
            n_blocks += 1
            remaining = int(rng.integers(BLOCK_LENGTH[0], BLOCK_LENGTH[1] + 1))
        remaining -= 1
        stim_on = start + float(rng.uniform(*QUIESCENCE_S))
        side = -1 if rng.random() < block_p else 1                  # -1 = stimulus on the left
        index = int(rng.integers(len(contrasts)))
        contrast = float(contrasts[index])
        if contrast > 0:
            choice = side if rng.random() < accuracy[index] else -side
        else:
            choice = -1 if rng.random() < block_p else 1            # no stimulus: follow the block prior
        first_move = stim_on + _reaction_time(rng, float(beh["reaction_time_median_s"]),
                                              float(beh["reaction_time_ln_sd"]))
        response = first_move + move_s * float(rng.uniform(0.8, 1.2))
        correct = 1.0 if choice == side else 0.0
        end = response + (CORRECT_END_S if correct else ERROR_END_S)
        if end > duration:
            break
        trials.append({"start_s": start, "stim_on_s": stim_on, "go_cue_s": stim_on, "first_move_s": first_move,
                       "response_s": response, "feedback_s": response, "end_s": end, "side": float(side),
                       "contrast": contrast, "choice": float(choice), "correct": correct, "prob_left": block_p})
        start = max(end + MIN_TRIAL_GAP_S, start + interval * float(rng.lognormal(0.0, 0.2)))
    return trials


def _reach_trials(duration: float, beh: dict, rng: np.random.Generator) -> list[Trial]:
    interval = float(beh["trial_interval_s"])
    move_s = float(beh["movement_duration_s"])
    trials: list[Trial] = []
    start = float(rng.uniform(0.5, 1.5))
    while True:
        stim_on = start + float(rng.uniform(*QUIESCENCE_S))
        go_cue = stim_on + float(rng.uniform(0.5, 1.0))            # preparatory period
        first_move = go_cue + _reaction_time(rng, float(beh["reaction_time_median_s"]),
                                             float(beh["reaction_time_ln_sd"]))
        response = first_move + move_s
        end = response + CORRECT_END_S
        if end > duration:
            break
        target = int(rng.integers(N_REACH_TARGETS))
        angle = 2.0 * math.pi * target / N_REACH_TARGETS
        dx, dy = REACH_TARGET_MM * math.cos(angle), REACH_TARGET_MM * math.sin(angle)
        side = 0.0 if abs(dx) < 1e-9 else math.copysign(1.0, dx)
        trials.append({"start_s": start, "stim_on_s": stim_on, "go_cue_s": go_cue, "first_move_s": first_move,
                       "response_s": response, "feedback_s": response, "end_s": end, "side": side,
                       "contrast": 1.0, "choice": 0.0, "correct": math.nan, "prob_left": math.nan,   # a reach has no choice (0 = none)
                       "target_xy": (dx, dy)})
        start = max(end + MIN_TRIAL_GAP_S, start + interval * float(rng.lognormal(0.0, 0.2)))
    return trials


def _passive_pulses(duration: float, beh: dict, rng: np.random.Generator) -> list[tuple[float, float, float, float]]:
    contrasts = [float(c) for c in beh["contrasts"] if float(c) > 0]
    pulses = []
    onset = PASSIVE_MIN_GAP_S + float(rng.exponential(PASSIVE_MEAN_GAP_S - PASSIVE_MIN_GAP_S))
    while onset < duration:
        side = -1.0 if rng.random() < 0.5 else 1.0
        contrast = contrasts[int(rng.integers(len(contrasts)))]
        pulses.append((onset, onset + PASSIVE_PULSE_S, contrast, side))
        onset += PASSIVE_MIN_GAP_S + float(rng.exponential(PASSIVE_MEAN_GAP_S - PASSIVE_MIN_GAP_S))
    return pulses


def _window(t: np.ndarray, t0: float, t1: float) -> slice:
    """Index slice of the grid covering [t0, t1]. Kernels are evaluated only there, so cost scales with events."""
    lo = int(np.clip(np.searchsorted(t, t0, side="left") - 1, 0, t.size))
    hi = int(np.clip(np.searchsorted(t, t1, side="right") + 1, 0, t.size))
    return slice(lo, hi)


def _add_bell(out: np.ndarray, t: np.ndarray, onset: float, duration: float, amplitude: float) -> None:
    """Add a minimum-jerk velocity pulse: peak = amplitude, integral = amplitude * duration / MINJERK_PEAK."""
    sl = _window(t, onset, onset + duration)
    s = (t[sl] - onset) / duration
    inside = (s >= 0.0) & (s < 1.0)
    si = s[inside]
    out[sl][inside] += amplitude * 30.0 * si * si * (1.0 - si) * (1.0 - si) / MINJERK_PEAK


def _minjerk_position(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _add_reach(paw_x: np.ndarray, paw_y: np.ndarray, t: np.ndarray, onset: float, duration: float,
               target: tuple[float, float], return_onset: float) -> None:
    """Out-and-back minimum-jerk reach to ``target``: home at 0, target while held, home again after the return."""
    sl = _window(t, onset, return_onset + duration)
    scale = _minjerk_position((t[sl] - onset) / duration) - _minjerk_position((t[sl] - return_onset) / duration)
    paw_x[sl] += target[0] * scale
    paw_y[sl] += target[1] * scale


def _add_stim(out: np.ndarray, t: np.ndarray, onset: float, end: float, contrast: float) -> None:
    """Contrast^0.5 drive: causal gamma-like transient, sustained level until ``end``, then exponential decay."""
    amp = math.sqrt(max(contrast, 0.0))
    if amp <= 0.0:
        return
    start = onset + STIM_DELAY_S
    end = max(end, start)
    sl = _window(t, start, end + 10.0 * STIM_DECAY_S)
    local = t[sl]

    def plateau(x: np.ndarray) -> np.ndarray:
        u = np.clip(x - start, 0.0, None) / STIM_PEAK_S
        return amp * (STIM_SUSTAINED + (1.0 - STIM_SUSTAINED) * u * u * np.exp(-2.0 * (u - 1.0)))

    values = np.zeros(local.size)
    during = (local >= start) & (local < end)
    values[during] = plateau(local[during])
    after = local >= end
    values[after] = float(plateau(np.array([end]))[0]) * np.exp(-(local[after] - end) / STIM_DECAY_S)
    out[sl] += values


def _add_choice(out: np.ndarray, t: np.ndarray, first_move: float, response: float, sign: float) -> None:
    """Signed ramp from 100 ms before first movement to the response, then exponential decay."""
    a = first_move - CHOICE_RAMP_S
    sl = _window(t, a, response + 10.0 * CHOICE_DECAY_S)
    local = t[sl]
    values = np.zeros(local.size)
    ramp = (local >= a) & (local < response)
    values[ramp] = (local[ramp] - a) / (response - a)
    after = local >= response
    values[after] = np.exp(-(local[after] - response) / CHOICE_DECAY_S)
    out[sl] += sign * values


def _add_reward(out: np.ndarray, t: np.ndarray, feedback: float) -> None:
    sl = _window(t, feedback, feedback + 10.0 * REWARD_TAU_S)
    local = t[sl]
    out[sl] += np.where(local >= feedback, np.exp(-(local - feedback) / REWARD_TAU_S), 0.0)


def _licks(t: np.ndarray, onsets: list[float], rate_hz: float,
           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Lick bouts of LICK_BOUT_S at rate_hz after each onset. Inter-lick intervals are lognormal around 1/rate."""
    rate_series = np.zeros_like(t)
    times = []
    n_draw = int(LICK_BOUT_S / LICK_MIN_ISI_S) + int(2.0 * rate_hz) + 5
    for onset in onsets:
        lo, hi = np.searchsorted(t, [onset, onset + LICK_BOUT_S])
        rate_series[lo:hi] = rate_hz
        isi = np.maximum(rng.lognormal(math.log(1.0 / rate_hz), LICK_ISI_LN_SD, n_draw), LICK_MIN_ISI_S)
        phase = float(rng.uniform(0.0, 1.0 / rate_hz))
        bout = onset + phase + np.concatenate([[0.0], np.cumsum(isi)[:-1]])
        times.append(bout[bout < onset + LICK_BOUT_S])
    lick_times = np.sort(np.concatenate(times)) if times else np.zeros(0)
    return rate_series, lick_times


def _target_unit(mode: str, tr: Trial) -> tuple[float, float]:
    """Unit vector of the movement target: reach target direction, or the paw's side (x) in paw mode."""
    if mode == "reach":
        dx, dy = tr["target_xy"]
        return dx / REACH_TARGET_MM, dy / REACH_TARGET_MM
    return float(tr["choice"]), 0.0


def _motor_series(mode: str, trials: list[Trial], t: np.ndarray, vx_norm: np.ndarray,
                  vy_norm: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Reach/paw-only series: normalised hand velocity and the preparatory signal (unit target x ramp).

    The preparatory signal is non-zero only in [stim_on, first movement): ``prep_ramp`` from ``simfactory.motor``
    rises from 0 at target_on and holds, and it collapses to 0 at movement onset. No random draws are used here.
    """
    n = t.size
    px, py = np.zeros(n), np.zeros(n)
    for tr in trials:
        ux, uy = _target_unit(mode, tr)
        on, mv = float(tr["stim_on_s"]), float(tr["first_move_s"])
        sl = _window(t, on, mv)
        local = t[sl]
        idx = np.arange(n)[sl]
        inside = (local >= on) & (local < mv)
        ramp = prep_ramp(local[inside] - on)
        px[idx[inside]] += ux * ramp
        py[idx[inside]] += uy * ramp
    values = {"hand_vx_norm": vx_norm, "hand_vy_norm": vy_norm, "prep_x": px, "prep_y": py}
    units = {"hand_vx_norm": "peak = 1, signed", "hand_vy_norm": "peak = 1, signed",
             "prep_x": "unit target x times ramp (0 to 1)", "prep_y": "unit target y times ramp (0 to 1)"}
    assert set(values) == set(MOTOR_SERIES) == set(units)
    return values, units


def sample_behavior(config: FactoryConfig, priors: PriorSet, seeds: SeedTree) -> Behavior:
    mode = config.behavior.mode
    dt, n, t = grid_times(config)
    duration = float(config.duration_s)
    beh = priors.behavior
    move_s = float(beh["movement_duration_s"])
    peak = float(beh["wheel_speed_peak_rad_s"])
    wheel_scale = {"ibl_wheel": 1.0, "paw": PAW_WHEEL_SCALE, "passive": 1.0, "reach": 0.0}[mode]

    rng_trials = seeds.rng("behavior", "trials")
    if mode in ("ibl_wheel", "paw"):
        trials = _ibl_trials(duration, beh, rng_trials)
    elif mode == "reach":
        trials = _reach_trials(duration, beh, rng_trials)
    else:
        trials = []
    pulses = _passive_pulses(duration, beh, seeds.rng("behavior", "passive")) if mode == "passive" else []

    wheel_pulses: list[tuple[float, float, float]] = []      # (onset, duration, peak velocity)
    reaches: list[tuple[float, float, tuple[float, float], float]] = []  # (onset, duration, target_mm, return_onset)
    grooms: list[tuple[float, float, float, float]] = []      # (onset, duration, freq, amplitude)
    rng_move = seeds.rng("behavior", "movement")
    for tr in trials:
        first, response = tr["first_move_s"], tr["response_s"]
        if mode in ("ibl_wheel", "paw"):
            amp = tr["choice"] * peak * wheel_scale * float(rng_move.lognormal(0.0, 0.3))
            wheel_pulses.append((first, response - first, amp))
        if mode == "paw":
            reach_mm = PAW_REACH_MM * float(rng_move.lognormal(0.0, 0.2))
            reaches.append((first, response - first, (tr["choice"] * reach_mm, 0.0),
                            tr["feedback_s"] + REACH_RETURN_DELAY_S))
        if mode == "reach":
            reaches.append((first, response - first, tr["target_xy"], tr["feedback_s"] + REACH_RETURN_DELAY_S))

    if mode != "reach":
        rng_spont = seeds.rng("behavior", "spontaneous")
        count = int(rng_spont.poisson(float(beh["spontaneous_move_rate_hz"]) * duration))
        onsets = rng_spont.uniform(0.0, duration, count)
        signs = rng_spont.choice(np.array([-1.0, 1.0]), count)
        amps = 0.5 * peak * wheel_scale * rng_spont.lognormal(0.0, 0.3, count) * signs
        # A spontaneous pulse must not overlap a trial movement, so keep its onset clear of [first - duration, end].
        windows = [(tr["first_move_s"] - move_s, tr["response_s"] + SPONTANEOUS_WINDOW_PAD_S) for tr in trials]
        for onset, amp in zip(onsets, amps):
            if any(lo <= onset <= hi for lo, hi in windows):
                continue
            wheel_pulses.append((float(onset), move_s, float(amp)))
    if mode == "paw":
        rng_groom = seeds.rng("behavior", "grooming")
        count = int(rng_groom.poisson(GROOM_RATE_HZ * duration))
        for onset in rng_groom.uniform(0.0, duration, count):
            grooms.append((float(onset), float(rng_groom.uniform(*GROOM_DURATION_S)),
                           float(rng_groom.uniform(*GROOM_FREQ_HZ)), GROOM_AMP_MM))

    velocity = np.zeros(n)
    for onset, dur, amp in wheel_pulses:
        _add_bell(velocity, t, onset, dur, amp)
    if mode != "reach":
        velocity += seeds.rng("behavior", "wheel_jitter").normal(0.0, WHEEL_JITTER_RAD_S, n)
    wheel_position = cumulative_trapezoid(velocity, dx=dt, initial=0.0)

    angle = PAW_ANGLE_GAIN * lowpass(wheel_position, dt, PAW_LOWPASS_TAU_S)
    paw_x = PAW_RADIUS_MM * np.sin(angle)
    paw_y = PAW_RADIUS_MM * (np.cos(angle) - 1.0)
    for onset, dur, target, return_onset in reaches:
        _add_reach(paw_x, paw_y, t, onset, dur, target, return_onset)
    # Hand velocity without grooming: the motor command and the decoding target in reach and paw mode.
    # Grooming stays in the paw trajectory and in the unsigned speed series, which is its only neural correlate.
    task_vx, task_vy = np.gradient(paw_x, dt), np.gradient(paw_y, dt)
    for onset, dur, freq, amp in grooms:
        sl = _window(t, onset, onset + dur)
        local = t[sl]
        inside = (local >= onset) & (local < onset + dur)
        env = np.sin(math.pi * (local[inside] - onset) / dur) ** 2
        paw_y[sl][inside] += amp * env * np.sin(2.0 * math.pi * freq * (local[inside] - onset))

    paw_speed = np.hypot(np.gradient(paw_x, dt), np.gradient(paw_y, dt))
    motor_values: dict[str, np.ndarray] = {}      # reach and paw only; absent (not zero) in wheel and passive
    motor_units: dict[str, str] = {}
    if mode in WHEEL_MODES:
        speed_norm = np.abs(velocity) / peak
        velocity_norm = velocity / peak
    else:
        reach_mm = REACH_TARGET_MM if mode == "reach" else PAW_REACH_MM
        nominal = MINJERK_PEAK * reach_mm / move_s
        speed_norm = paw_speed / nominal
        velocity_norm = np.gradient(paw_x, dt) / nominal
        if mode in MOTOR_MODES:
            motor_values, motor_units = _motor_series(mode, trials, t, task_vx / nominal, task_vy / nominal)

    pupil_raw = (ou_process(n, dt, PUPIL_TAU_S, seeds.rng("behavior", "pupil"))
                 + PUPIL_MOVE_WEIGHT * lowpass(speed_norm, dt, PUPIL_MOVE_TAU_S))
    pupil = zscore(pupil_raw)

    rewarded = [tr for tr in trials if tr["correct"] == 1.0]
    lick_onsets = [tr["feedback_s"] for tr in (trials if mode == "paw" else rewarded)]
    lick_rate, lick_times = _licks(t, lick_onsets, float(beh["lick_rate_hz"]), seeds.rng("behavior", "licks"))
    reward = np.zeros(n)
    for tr in rewarded:
        _add_reward(reward, t, tr["feedback_s"])

    stim_left, stim_right = np.zeros(n), np.zeros(n)
    events = [(tr["stim_on_s"], tr["response_s"], tr["contrast"], tr["side"]) for tr in trials]
    events += pulses
    for onset, end, contrast, side in events:
        if side < 0:
            _add_stim(stim_left, t, onset, end, contrast)
        elif side > 0:
            _add_stim(stim_right, t, onset, end, contrast)

    choice_drive = np.zeros(n)
    for tr in trials:
        if tr["choice"] != 0.0:
            _add_choice(choice_drive, t, tr["first_move_s"], tr["response_s"], tr["choice"])

    values = {
        "wheel_position_rad": wheel_position,
        "wheel_velocity_rad_s": velocity,
        "paw_x_mm": paw_x,
        "paw_y_mm": paw_y,
        "paw_speed_mm_s": paw_speed,
        "lick_rate_hz": lick_rate,
        "pupil": pupil,
        "stim_left": stim_left,
        "stim_right": stim_right,
        "choice_drive": choice_drive,
        "reward_drive": reward,
        "movement_speed_norm": speed_norm,
        "movement_velocity_norm": velocity_norm,
    }
    units = {"wheel_position_rad": "rad", "wheel_velocity_rad_s": "rad/s", "paw_x_mm": "mm", "paw_y_mm": "mm",
             "paw_speed_mm_s": "mm/s", "lick_rate_hz": "Hz", "pupil": "z", "stim_left": "a.u.",
             "stim_right": "a.u.", "choice_drive": "a.u.", "reward_drive": "a.u.",
             "movement_speed_norm": "peak = 1", "movement_velocity_norm": "peak = 1, signed"}
    values.update(motor_values)
    units.update(motor_units)
    expected = set(BEHAVIOR_SERIES) | (set(MOTOR_SERIES) if mode in MOTOR_MODES else set())
    assert set(values) == expected == set(units)
    series = StateSeries(dt_s=dt, values=values, units=units)

    columns = {key: np.array([tr[key] for tr in trials], dtype=np.float64) for key in TRIAL_COLUMNS}
    return Behavior(mode=mode, series=series, trials=columns, lick_times_s=lick_times)
