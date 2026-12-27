"""Load mouse wheel, lick, paw, and pupil traces. Never loads locked test."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pyarrow.parquet as pq

from edge.simfactory.dynamics.load import (
    WINDOW_S,
    _bin_events,
    _cut_train,
    _window_bounds,
    load_ibl_spikes,
    load_steinmetz_spikes,
)
from edge.simfactory.kinematics.cache import (
    assert_not_locked,
    resolve_cache_root,
    resolve_pose_cache,
)
from edge.simfactory.kinematics.signals import (
    finite_or_zero,
    interp_trace,
    speed_from_xy,
    velocity_from_position,
)
from edge.simfactory.kinematics.units import (
    IBL_WHEEL_POSITION_UNIT,
    IBL_WHEEL_UNIT_SOURCE,
    IBL_WHEEL_VELOCITY_UNIT,
    STEINMETZ_CONVERSION_NOTE,
    apply_steinmetz_conversion,
    steinmetz_sample_rate_hz,
)


@dataclass
class MouseKinematics:
    source: str
    split: str
    subject_id: str
    session_id: str
    insertion_id: str
    t0_s: float
    duration_s: float
    t_s: np.ndarray
    unit_ids: list[int]
    regions: list[str]
    trains_s: list[np.ndarray]
    wheel_position: np.ndarray
    wheel_velocity: np.ndarray
    lick: np.ndarray
    first_movement_s: np.ndarray
    stim_on_s: np.ndarray
    paw_speed: np.ndarray | None
    pupil: np.ndarray | None
    units: dict[str, str]
    available: dict[str, bool]
    notes: dict[str, Any] = field(default_factory=dict)
    record: dict[str, Any] = field(default_factory=dict)


def _as_float(values: Any) -> np.ndarray:
    raw = np.asarray(values, dtype=object).reshape(-1)
    out = np.full(raw.shape[0], np.nan, dtype=np.float64)
    for i, value in enumerate(raw):
        if value is None:
            continue
        try:
            out[i] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _pose_dir(pose_root: Path, session_id: str, insertion_id: str | None = None) -> Path:
    session_dir = pose_root / "ibl" / session_id
    if session_dir.is_dir():
        return session_dir
    if insertion_id:
        insertion_dir = pose_root / "ibl" / insertion_id
        if insertion_dir.is_dir():
            return insertion_dir
    return session_dir


def _camera_paths(dest: Path, camera: str) -> dict[str, Path]:
    return {
        "times": dest / f"_ibl_{camera}Camera.times.npy",
        "dlc": dest / f"_ibl_{camera}Camera.dlc.pqt",
        "features": dest / f"_ibl_{camera}Camera.features.pqt",
    }


def _usable_fraction(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(values)))


def load_ibl_pose_pupil(
    session_id: str,
    pose_root: Path,
    t0: float,
    duration_s: float,
    t_s: np.ndarray,
    insertion_id: str | None = None,
) -> dict[str, Any]:
    dest = _pose_dir(pose_root, session_id, insertion_id)
    payload: dict[str, Any] = {
        "paw_speed": None,
        "pupil": None,
        "available": {"paw": False, "pupil": False},
        "notes": {},
        "units": {},
        "camera": None,
    }
    abs_t = t_s + t0
    cameras = []
    for camera in ("left", "right"):
        paths = _camera_paths(dest, camera)
        if paths["times"].exists():
            cameras.append(camera)
    if not cameras:
        payload["notes"]["paw"] = (
            f"IBL leftCamera and rightCamera times not found under {dest}; paw pose not loaded"
        )
        payload["notes"]["pupil"] = (
            f"IBL leftCamera and rightCamera times not found under {dest}; pupil not loaded"
        )
        return payload

    paw_notes = []
    pupil_notes = []
    for camera in cameras:
        paths = _camera_paths(dest, camera)
        times = np.asarray(np.load(paths["times"]), dtype=np.float64).reshape(-1)
        if not payload["available"]["paw"] and paths["dlc"].exists():
            table = pq.read_table(paths["dlc"]).to_pydict()
            n = min(times.size, len(table.get("paw_l_x", [])))
            if n >= 2 and "paw_l_x" in table and "paw_r_x" in table:
                paw_l = speed_from_xy(
                    _as_float(table["paw_l_x"][:n]),
                    _as_float(table["paw_l_y"][:n]),
                    times[:n],
                    _as_float(table.get("paw_l_likelihood", [1.0] * n)[:n]),
                )
                paw_r = speed_from_xy(
                    _as_float(table["paw_r_x"][:n]),
                    _as_float(table["paw_r_y"][:n]),
                    times[:n],
                    _as_float(table.get("paw_r_likelihood", [1.0] * n)[:n]),
                )
                stacked = np.vstack([paw_l, paw_r])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    paw = np.nanmean(stacked, axis=0)
                if _usable_fraction(paw) >= 0.05 and float(np.nanstd(paw)) > 0:
                    paw_window = interp_trace(times[:n], paw, abs_t)
                    if _usable_fraction(paw_window) >= 0.05 and float(np.nanstd(paw_window)) > 0:
                        payload["paw_speed"] = finite_or_zero(paw_window)
                        payload["available"]["paw"] = True
                        payload["units"]["paw_speed"] = "pixel/s"
                        payload["camera"] = camera
                        paw_notes.append(
                            f"IBL {camera}Camera DLC paw_l and paw_r, likelihood >= 0.9, "
                            "mean of available paws. Coordinates are camera pixels, not millimetres."
                        )
                    else:
                        paw_notes.append(
                            f"IBL {camera}Camera paw trace does not overlap the analysis window "
                            f"{float(abs_t[0]):.3f}-{float(abs_t[-1]):.3f} s"
                        )
                else:
                    paw_notes.append(
                        f"IBL {camera}Camera DLC paw traces were too sparse or constant"
                    )
            else:
                paw_notes.append(f"IBL {camera}Camera DLC lacked paw columns or enough frames")
        elif not paths["dlc"].exists():
            paw_notes.append(f"IBL {camera}Camera DLC not found at {paths['dlc']}")

        if not payload["available"]["pupil"] and paths["features"].exists():
            table = pq.read_table(paths["features"]).to_pydict()
            key = "pupilDiameter_smooth" if "pupilDiameter_smooth" in table else "pupilDiameter_raw"
            if key not in table and "pupilDiameter_raw" in table:
                key = "pupilDiameter_raw"
            if key in table:
                diam = _as_float(table[key])
                n = min(times.size, diam.size)
                finite_frac = _usable_fraction(diam[:n])
                if finite_frac >= 0.05 and float(np.nanstd(diam[:n])) > 0:
                    pupil_window = interp_trace(times[:n], diam[:n], abs_t)
                    if _usable_fraction(pupil_window) >= 0.05 and float(np.nanstd(pupil_window)) > 0:
                        payload["pupil"] = finite_or_zero(pupil_window)
                        payload["available"]["pupil"] = True
                        payload["units"]["pupil"] = "pixel"
                        pupil_notes.append(
                            f"IBL {camera}Camera features {key}; diameter is in camera pixels. "
                            f"Finite fraction {finite_frac:.3f}."
                        )
                    else:
                        pupil_notes.append(
                            f"IBL {camera}Camera pupil trace does not overlap the analysis window "
                            f"{float(abs_t[0]):.3f}-{float(abs_t[-1]):.3f} s"
                        )
                        continue
                else:
                    if key == "pupilDiameter_smooth" and "pupilDiameter_raw" in table:
                        raw = _as_float(table["pupilDiameter_raw"])
                        n_raw = min(times.size, raw.size)
                        raw_frac = _usable_fraction(raw[:n_raw])
                        if raw_frac >= 0.05 and float(np.nanstd(raw[:n_raw])) > 0:
                            raw_window = interp_trace(times[:n_raw], raw[:n_raw], abs_t)
                            if _usable_fraction(raw_window) >= 0.05 and float(np.nanstd(raw_window)) > 0:
                                payload["pupil"] = finite_or_zero(raw_window)
                                payload["available"]["pupil"] = True
                                payload["units"]["pupil"] = "pixel"
                                pupil_notes.append(
                                    f"IBL {camera}Camera features pupilDiameter_raw after smooth was unusable; "
                                    f"diameter is in camera pixels. Finite fraction {raw_frac:.3f}."
                                )
                                continue
                            pupil_notes.append(
                                f"IBL {camera}Camera pupilDiameter_raw does not overlap the analysis window "
                                f"{float(abs_t[0]):.3f}-{float(abs_t[-1]):.3f} s"
                            )
                            continue
                    pupil_notes.append(
                        f"IBL {camera}Camera features {key} finite fraction {finite_frac:.4f}; "
                        "pupil not treated as a measured usable trace"
                    )
            else:
                pupil_notes.append(f"IBL {camera}Camera features lacked pupilDiameter columns")
        elif not paths["features"].exists():
            pupil_notes.append(f"IBL {camera}Camera features not found at {paths['features']}")

    payload["notes"]["paw"] = "; ".join(paw_notes) if paw_notes else "paw pose not loaded"
    payload["notes"]["pupil"] = "; ".join(pupil_notes) if pupil_notes else "pupil not loaded"
    payload["notes"]["cameras_present"] = cameras
    payload["notes"]["pose_dir"] = str(dest)
    return payload


def load_ibl_kinematics(
    record: dict[str, Any],
    cache_root: Path,
    pose_root: Path,
    *,
    window_s: float = WINDOW_S,
    behavior_dt: float = 0.05,
) -> MouseKinematics:
    spikes = load_ibl_spikes(record, cache_root, window_s=window_s, behavior_dt=behavior_dt)
    dest = cache_root / "ibl" / record["insertion_id"]
    n = max(1, int(np.ceil(spikes.duration_s / behavior_dt)))
    t_s = (np.arange(n, dtype=np.float64) + 0.5) * behavior_dt
    abs_t = t_s + spikes.t0_s
    wheel_position = np.zeros(n, dtype=np.float64)
    wheel_velocity = np.zeros(n, dtype=np.float64)
    available = {
        "wheel": False,
        "lick": bool(spikes.behavior.available.get("lick")),
        "paw": False,
        "pupil": False,
        "first_movement": False,
    }
    notes: dict[str, Any] = {
        "wheel_unit_source": IBL_WHEEL_UNIT_SOURCE,
        "lick": "IBL licks.times from the BF-2 cache" if available["lick"] else "lick times missing",
    }
    wheel_pos = dest / "_ibl_wheel.position.npy"
    wheel_t = dest / "_ibl_wheel.timestamps.npy"
    if wheel_pos.exists() and wheel_t.exists():
        pos = np.asarray(np.load(wheel_pos), dtype=np.float64).reshape(-1)
        ts = np.asarray(np.load(wheel_t), dtype=np.float64).reshape(-1)
        if pos.size > 2 and ts.size == pos.size:
            vel = velocity_from_position(pos, ts)
            wheel_position = finite_or_zero(interp_trace(ts, pos, abs_t))
            wheel_velocity = finite_or_zero(interp_trace(ts, vel, abs_t))
            available["wheel"] = True
    first_movement = np.zeros(0, dtype=np.float64)
    stim_on = np.zeros(0, dtype=np.float64)
    trials_path = dest / "_ibl_trials.table.pqt"
    if trials_path.exists():
        trials = pq.read_table(trials_path).to_pydict()
        stim = np.asarray(trials.get("stimOn_times", []), dtype=np.float64)
        move = np.asarray(trials.get("firstMovement_times", []), dtype=np.float64)
        t1 = spikes.t0_s + spikes.duration_s
        stim_on = stim[np.isfinite(stim) & (stim >= spikes.t0_s) & (stim < t1)] - spikes.t0_s
        first_movement = move[np.isfinite(move) & (move >= spikes.t0_s) & (move < t1)] - spikes.t0_s
        available["first_movement"] = first_movement.size > 0
    pose = load_ibl_pose_pupil(
        record["session_id"],
        pose_root,
        spikes.t0_s,
        spikes.duration_s,
        t_s,
        insertion_id=str(record.get("insertion_id") or ""),
    )
    available["paw"] = bool(pose["available"]["paw"])
    available["pupil"] = bool(pose["available"]["pupil"])
    notes.update(pose["notes"])
    units = {
        "wheel_position": IBL_WHEEL_POSITION_UNIT,
        "wheel_velocity": IBL_WHEEL_VELOCITY_UNIT,
        "lick": "count/bin",
        **pose["units"],
    }
    lick = spikes.behavior.lick
    if lick.size != n:
        lick = np.resize(lick, n)
    return MouseKinematics(
        source="ibl",
        split=str(record["split"]),
        subject_id=str(record["subject_id"]),
        session_id=str(record["session_id"]),
        insertion_id=str(record["insertion_id"]),
        t0_s=spikes.t0_s,
        duration_s=spikes.duration_s,
        t_s=t_s,
        unit_ids=list(spikes.unit_ids),
        regions=list(spikes.regions),
        trains_s=list(spikes.trains_s),
        wheel_position=wheel_position,
        wheel_velocity=wheel_velocity,
        lick=np.asarray(lick, dtype=np.float64),
        first_movement_s=first_movement,
        stim_on_s=stim_on,
        paw_speed=pose["paw_speed"],
        pupil=pose["pupil"],
        units=units,
        available=available,
        notes=notes,
        record=record,
    )


def load_steinmetz_kinematics(
    record: dict[str, Any],
    cache_root: Path,
    *,
    window_s: float = WINDOW_S,
    behavior_dt: float = 0.05,
) -> MouseKinematics:
    import h5py

    spikes = load_steinmetz_spikes(record, cache_root, window_s=window_s, behavior_dt=behavior_dt)
    path = cache_root / "steinmetz" / f"{record['session_id']}.nwb"
    n = max(1, int(np.ceil(spikes.duration_s / behavior_dt)))
    t_s = (np.arange(n, dtype=np.float64) + 0.5) * behavior_dt
    abs_t = t_s + spikes.t0_s
    available = {
        "wheel": False,
        "lick": bool(spikes.behavior.available.get("lick")),
        "paw": False,
        "pupil": False,
        "first_movement": False,
    }
    notes: dict[str, Any] = {
        "paw": "Steinmetz NWB files used here have no paw-pose table",
        "conversion_policy": STEINMETZ_CONVERSION_NOTE,
    }
    units = {"lick": "count/bin"}
    wheel_position = np.zeros(n, dtype=np.float64)
    wheel_velocity = np.zeros(n, dtype=np.float64)
    pupil = None
    first_movement = np.zeros(0, dtype=np.float64)
    stim_on = np.zeros(0, dtype=np.float64)
    with h5py.File(path, "r") as handle:
        groups = []
        handle.visit(groups.append)
        notes["nwb_behavior_groups"] = [
            name
            for name in groups
            if any(token in name.lower() for token in ("wheel", "lick", "pupil", "eye"))
        ]
        if "acquisition/wheel_position/data" in handle:
            raw = np.asarray(handle["acquisition/wheel_position/data"], dtype=np.float64)
            data_node = handle["acquisition/wheel_position/data"]
            converted = apply_steinmetz_conversion(
                raw,
                data_node.attrs.get("conversion"),
                data_node.attrs.get("unit"),
            )
            wheel_t0 = float(np.asarray(handle["acquisition/wheel_position/starting_time"]))
            rate_attr = handle["acquisition/wheel_position/starting_time"].attrs.get("rate")
            sample_rate_hz = steinmetz_sample_rate_hz(rate_attr)
            wheel_t = wheel_t0 + np.arange(raw.size, dtype=np.float64) / sample_rate_hz
            vel = velocity_from_position(converted["position"], wheel_t)
            raw_vel = velocity_from_position(converted["raw"], wheel_t)
            wheel_position = finite_or_zero(interp_trace(wheel_t, converted["position"], abs_t))
            wheel_velocity = finite_or_zero(interp_trace(wheel_t, vel, abs_t))
            available["wheel"] = True
            units["wheel_position"] = converted["position_unit"]
            units["wheel_velocity"] = converted["velocity_unit"]
            notes["wheel"] = {
                key: value
                for key, value in converted.items()
                if key not in {"position", "raw"}
            }
            notes["wheel_unconverted_speed_median"] = float(np.median(np.abs(raw_vel)))
            notes["wheel_converted_speed_median"] = float(np.median(np.abs(vel)))
            notes["wheel_sample_rate_hz"] = sample_rate_hz
            notes["wheel_rate_attr"] = None if rate_attr is None else float(rate_attr)
        else:
            notes["wheel"] = "acquisition/wheel_position/data missing"
        if "processing/behavior/PupilTracking/eye_area/data" in handle:
            area = np.asarray(handle["processing/behavior/PupilTracking/eye_area/data"], dtype=np.float64)
            if "processing/behavior/PupilTracking/eye_area/timestamps" in handle:
                pupil_t = np.asarray(
                    handle["processing/behavior/PupilTracking/eye_area/timestamps"],
                    dtype=np.float64,
                )
            else:
                pupil_t = np.linspace(spikes.t0_s, spikes.t0_s + spikes.duration_s, area.size)
            n_p = min(area.size, pupil_t.size)
            pupil = finite_or_zero(interp_trace(pupil_t[:n_p], area[:n_p], abs_t))
            available["pupil"] = bool(np.nanstd(area[:n_p]) > 0)
            units["pupil"] = "eye_area"
            notes["pupil"] = "Steinmetz PupilTracking/eye_area; units are NWB eye area, not IBL pixels"
        else:
            notes["pupil"] = "PupilTracking/eye_area missing in this NWB file"
        start = np.asarray(handle["intervals/trials/start_time"], dtype=np.float64)
        stim = np.asarray(handle["intervals/trials/visual_stimulus_time"], dtype=np.float64)
        response = np.asarray(handle["intervals/trials/response_time"], dtype=np.float64)
        t1 = spikes.t0_s + spikes.duration_s
        stim_on = stim[np.isfinite(stim) & (stim >= spikes.t0_s) & (stim < t1)] - spikes.t0_s
        first_movement = response[np.isfinite(response) & (response >= spikes.t0_s) & (response < t1)] - spikes.t0_s
        available["first_movement"] = first_movement.size > 0
        notes["trial_start_used"] = bool(start.size)
    lick = spikes.behavior.lick
    if lick.size != n:
        lick = np.resize(lick, n)
    return MouseKinematics(
        source="steinmetz",
        split=str(record["split"]),
        subject_id=str(record["subject_id"]),
        session_id=str(record["session_id"]),
        insertion_id=str(record["insertion_id"]),
        t0_s=spikes.t0_s,
        duration_s=spikes.duration_s,
        t_s=t_s,
        unit_ids=list(spikes.unit_ids),
        regions=list(spikes.regions),
        trains_s=list(spikes.trains_s),
        wheel_position=wheel_position,
        wheel_velocity=wheel_velocity,
        lick=np.asarray(lick, dtype=np.float64),
        first_movement_s=first_movement,
        stim_on_s=stim_on,
        paw_speed=None,
        pupil=pupil,
        units=units,
        available=available,
        notes=notes,
        record=record,
    )


def load_mouse_kinematics(
    record: dict[str, Any],
    manifest: dict[str, Any],
    cache_root: Path | None = None,
    pose_root: Path | None = None,
    **kwargs: Any,
) -> MouseKinematics:
    assert_not_locked(record, manifest)
    root = resolve_cache_root(cache_root)
    pose = resolve_pose_cache(pose_root)
    if record["source"] == "ibl":
        return load_ibl_kinematics(record, root, pose, **kwargs)
    if record["source"] == "steinmetz":
        return load_steinmetz_kinematics(record, root, **kwargs)
    raise ValueError(f"unknown source: {record['source']}")
