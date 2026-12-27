"""Fit kinematics generator scalars from the calibration split only."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.dynamics.binning import bin_trains
from edge.simfactory.kinematics.load_mouse import MouseKinematics
from edge.simfactory.kinematics.signals import lag_seconds
from edge.simfactory.kinematics.simulate import DEFAULT_FIT


def _median(values: list[float]) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return float(np.median(np.asarray(clean, dtype=np.float64)))


def _population_rate(session: MouseKinematics, bin_s: float) -> np.ndarray:
    counts = bin_trains(session.trains_s, session.duration_s, bin_s)
    if counts.size == 0:
        return np.zeros(session.t_s.shape[0], dtype=np.float64)
    rate = np.mean(counts, axis=0) / bin_s
    n = min(rate.size, session.t_s.size)
    return rate[:n]


def _trial_timing(session: MouseKinematics) -> dict[str, list[float]]:
    prep = []
    move = []
    if session.stim_on_s.size and session.first_movement_s.size:
        n = min(session.stim_on_s.size, session.first_movement_s.size)
        delta = session.first_movement_s[:n] - session.stim_on_s[:n]
        prep.extend(delta[np.isfinite(delta) & (delta > 0.02) & (delta < 1.5)].tolist())
    speed = np.abs(session.wheel_velocity)
    if session.first_movement_s.size and speed.size:
        dt = float(np.median(np.diff(session.t_s))) if session.t_s.size > 1 else 0.05
        thresh_frac = 0.2
        for onset in session.first_movement_s:
            if not np.isfinite(onset):
                continue
            start = int(np.searchsorted(session.t_s, onset))
            if start >= speed.size - 2:
                continue
            window = speed[start : min(speed.size, start + int(round(1.0 / dt)))]
            if window.size < 3:
                continue
            peak = float(np.max(window))
            if peak <= 1e-9:
                continue
            below = np.where(window < thresh_frac * peak)[0]
            if below.size and below[0] > 0:
                move.append(float(below[0] * dt))
            else:
                move.append(float(window.size * dt))
    return {"prep": prep, "move": move}


def summarize_session_kinematics(session: MouseKinematics, bin_s: float = 0.05) -> dict[str, Any]:
    timing = _trial_timing(session)
    pop = _population_rate(session, bin_s)
    n = min(pop.size, session.wheel_velocity.size)
    lag = lag_seconds(np.abs(session.wheel_velocity[:n]), pop[:n], bin_s)
    paw_lag = None
    if session.paw_speed is not None:
        paw_lag = lag_seconds(session.paw_speed[:n], pop[:n], bin_s)
    lick_rate = float(np.mean(session.lick) / bin_s) if session.lick.size else None
    return {
        "source": session.source,
        "split": session.split,
        "subject_id": session.subject_id,
        "session_id": session.session_id,
        "insertion_id": session.insertion_id,
        "available": dict(session.available),
        "units": dict(session.units),
        "n_units": len(session.trains_s),
        "wheel_peak_abs": float(np.nanpercentile(np.abs(session.wheel_velocity), 95))
        if session.available.get("wheel")
        else None,
        "paw_peak_abs": None
        if session.paw_speed is None
        else float(np.nanpercentile(session.paw_speed, 95)),
        "pupil_median": None if session.pupil is None else float(np.nanmedian(session.pupil)),
        "lick_rate_hz": lick_rate,
        "prep_duration_s": _median(timing["prep"]),
        "movement_duration_s": _median(timing["move"]),
        "stim_onset_s": None
        if session.stim_on_s.size == 0
        else float(np.median(session.stim_on_s[: min(8, session.stim_on_s.size)])),
        "wheel_pop_lag": lag,
        "paw_pop_lag": paw_lag,
        "notes": session.notes,
    }


def fit_mouse_kinematics(
    sessions: list[MouseKinematics],
    *,
    bin_s: float = 0.05,
) -> dict[str, Any]:
    """Fit generator scalars from calibration sessions. Validation is not used."""
    for session in sessions:
        if session.split != "calibration":
            raise RuntimeError("kinematics fit may use calibration sessions only")
    ibl = [session for session in sessions if session.source == "ibl" and session.trains_s]
    steinmetz = [session for session in sessions if session.source == "steinmetz" and session.trains_s]
    ibl_rows = [summarize_session_kinematics(session, bin_s) for session in ibl]
    stein_rows = [summarize_session_kinematics(session, bin_s) for session in steinmetz]
    fit = dict(DEFAULT_FIT)
    mapping = {
        "wheel_peak_abs": _median([row["wheel_peak_abs"] for row in ibl_rows]),
        "paw_peak_abs": _median([row["paw_peak_abs"] for row in ibl_rows]),
        "pupil_median": _median([row["pupil_median"] for row in ibl_rows]),
        "lick_rate_hz": _median([row["lick_rate_hz"] for row in ibl_rows]),
        "prep_duration_s": _median([row["prep_duration_s"] for row in ibl_rows]),
        "movement_duration_s": _median([row["movement_duration_s"] for row in ibl_rows]),
        "population_lag_s": _median(
            [
                None if row["wheel_pop_lag"] is None else row["wheel_pop_lag"]["lag_s"]
                for row in ibl_rows
            ]
        ),
    }
    for key, value in mapping.items():
        if value is not None:
            fit[key] = float(value)
    if fit.get("population_lag_s") is not None:
        # Generator delays wheel after the latent movement state. A negative
        # measured lag means population leads wheel; keep the delay non-negative.
        fit["population_lag_s"] = float(max(0.0, fit["population_lag_s"]))
    fit["status"] = "fitted_from_ibl_calibration"
    fit["fit_split"] = "calibration"
    fit["wheel_unit"] = "rad/s"
    fit["paw_unit"] = "pixel/s"
    fit["pupil_unit"] = "pixel"
    fit["n_ibl_calibration_sessions"] = len(ibl_rows)
    fit["n_steinmetz_calibration_sessions"] = len(stein_rows)
    fit["steinmetz_not_mixed"] = (
        "Steinmetz wheel velocity is in mm/s after conversion=0.135. "
        "Those sessions are summarized separately and are not mixed into the IBL rad/s fit."
    )
    return {
        "generator_fit": fit,
        "ibl_calibration": ibl_rows,
        "steinmetz_calibration": stein_rows,
        "steinmetz_wheel_peak_abs_mm_s": _median([row["wheel_peak_abs"] for row in stein_rows]),
        "steinmetz_units": None if not stein_rows else stein_rows[0]["units"],
    }
