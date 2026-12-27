"""Load Neural Latents Benchmark reaching files. Kept separate from mouse priors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from edge.simfactory.kinematics.cache import NLB_CACHE
from edge.simfactory.kinematics.signals import interp_trace


MC_MAZE_TRAIN = NLB_CACHE / "mc_maze" / "sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
AREA2_TRAIN = NLB_CACHE / "area2_bump" / "sub-Han_desc-train_behavior+ecephys.nwb"
NLB_TEST_NAME_MARKERS = ("desc-test", "_test_", "heldout", "held-out")


@dataclass
class MonkeyReachSession:
    dataset: str
    path: str
    species: str
    subject_id: str
    modality: str
    brain_areas: str
    task: str
    n_units: int
    trains_s: list[np.ndarray]
    t_s: np.ndarray
    hand_speed: np.ndarray
    hand_vel_xy: np.ndarray
    hand_acc: np.ndarray | None
    force: np.ndarray | None
    joint_vel: np.ndarray | None
    muscle_vel: np.ndarray | None
    trials: dict[str, np.ndarray]
    units: dict[str, str]
    available: dict[str, bool]
    notes: dict[str, Any] = field(default_factory=dict)


def _refuse_test_file(path: Path) -> None:
    name = path.name.lower()
    if any(marker in name for marker in NLB_TEST_NAME_MARKERS):
        raise RuntimeError(f"NLB held-out test file must not be loaded: {path}")


def _decode_split(values: np.ndarray) -> np.ndarray:
    out = []
    for value in values:
        if isinstance(value, bytes):
            out.append(value.decode())
        else:
            out.append(str(value))
    return np.asarray(out)


def _ragged_trains(handle) -> list[np.ndarray]:
    times = np.asarray(handle["units/spike_times"], dtype=np.float64)
    index = np.asarray(handle["units/spike_times_index"], dtype=np.int64)
    trains = []
    start = 0
    for end in index:
        trains.append(times[start:int(end)])
        start = int(end)
    return trains


def _converted(handle, path: str) -> tuple[np.ndarray, dict[str, Any]]:
    node = handle[path]
    raw = np.asarray(node, dtype=np.float64)
    conversion = node.attrs.get("conversion")
    unit = node.attrs.get("unit")
    unit_text = None if unit is None else (unit.decode() if isinstance(unit, bytes) else str(unit))
    conversion_value = None if conversion is None else float(conversion)
    applied = conversion_value is not None and np.isfinite(conversion_value)
    data = raw * conversion_value if applied else raw
    return data, {
        "conversion": conversion_value,
        "conversion_applied": bool(applied),
        "unit": unit_text,
        "note": (
            f"Applied conversion={conversion_value} so values are in {unit_text}."
            if applied
            else "conversion attribute missing; values left in stored units."
        ),
    }


def _series_time(handle, group: str, n: int) -> np.ndarray:
    ts_path = f"{group}/timestamps"
    start_path = f"{group}/starting_time"
    if ts_path in handle:
        return np.asarray(handle[ts_path], dtype=np.float64).reshape(-1)
    if start_path in handle:
        start = float(np.asarray(handle[start_path]))
        rate = handle[start_path].attrs.get("rate")
        rate_hz = 1000.0 if rate is None else float(rate)
        if rate_hz < 1.0:
            rate_hz = 1.0 / rate_hz
        return start + np.arange(n, dtype=np.float64) / rate_hz
    return np.arange(n, dtype=np.float64) / 1000.0


def _subject_meta(handle) -> dict[str, str]:
    meta = {"species": "unknown", "subject_id": "unknown"}
    if "general/subject/species" in handle:
        value = handle["general/subject/species"][()]
        meta["species"] = value.decode() if isinstance(value, bytes) else str(value)
    if "general/subject/subject_id" in handle:
        value = handle["general/subject/subject_id"][()]
        meta["subject_id"] = value.decode() if isinstance(value, bytes) else str(value)
    return meta


def load_nlb_session(
    path: Path,
    *,
    dataset: str,
    bin_s: float = 0.02,
    max_duration_s: float | None = None,
) -> MonkeyReachSession:
    import h5py

    path = Path(path)
    _refuse_test_file(path)
    if not path.is_file():
        raise FileNotFoundError(f"NLB file not found: {path}")
    with h5py.File(path, "r") as handle:
        names: list[str] = []
        handle.visit(names.append)
        meta = _subject_meta(handle)
        trains = _ragged_trains(handle)
        vel, vel_meta = _converted(handle, "processing/behavior/hand_vel/data")
        vel_t = _series_time(handle, "processing/behavior/hand_vel", vel.shape[0])
        pos_meta = None
        if "processing/behavior/hand_pos/data" in handle:
            _, pos_meta = _converted(handle, "processing/behavior/hand_pos/data")
        t0 = float(vel_t[0])
        t1 = float(vel_t[-1])
        if max_duration_s is not None:
            t1 = min(t1, t0 + float(max_duration_s))
        n = max(1, int(np.ceil((t1 - t0) / bin_s)))
        t_s = (np.arange(n, dtype=np.float64) + 0.5) * bin_s
        abs_t = t_s + t0
        vx = interp_trace(vel_t, vel[:, 0], abs_t)
        vy = interp_trace(vel_t, vel[:, 1], abs_t)
        hand_vel_xy = np.column_stack([vx, vy])
        hand_speed = np.hypot(vx, vy)
        acc = None
        acc_note = "hand acceleration field was not present"
        if "processing/behavior/hand_acc/data" in handle:
            acc_xy, acc_meta = _converted(handle, "processing/behavior/hand_acc/data")
            acc_t = _series_time(handle, "processing/behavior/hand_acc", acc_xy.shape[0])
            acc = np.hypot(
                interp_trace(acc_t, acc_xy[:, 0], abs_t),
                interp_trace(acc_t, acc_xy[:, 1], abs_t),
            )
            acc_note = f"measured hand_acc; {acc_meta['note']}"
        else:
            dt = np.clip(np.diff(abs_t, prepend=abs_t[0] - bin_s), 1e-6, None)
            acc = np.gradient(hand_speed, abs_t)
            acc_note = (
                "hand acceleration field was not present; acceleration is the "
                "time derivative of measured hand speed and is labeled derived"
            )
        force = None
        force_meta = None
        if "processing/behavior/force/data" in handle:
            force_raw, force_meta = _converted(handle, "processing/behavior/force/data")
            force_t = _series_time(handle, "processing/behavior/force", force_raw.shape[0])
            force = interp_trace(force_t, np.linalg.norm(force_raw, axis=1), abs_t)
        joint_vel = None
        joint_meta = None
        if "processing/behavior/joint_vel/data" in handle:
            joint_raw, joint_meta = _converted(handle, "processing/behavior/joint_vel/data")
            joint_t = _series_time(handle, "processing/behavior/joint_vel", joint_raw.shape[0])
            joint_vel = interp_trace(joint_t, np.linalg.norm(joint_raw, axis=1), abs_t)
        muscle_vel = None
        muscle_meta = None
        if "processing/behavior/muscle_vel/data" in handle:
            muscle_raw, muscle_meta = _converted(handle, "processing/behavior/muscle_vel/data")
            muscle_t = _series_time(handle, "processing/behavior/muscle_vel", muscle_raw.shape[0])
            muscle_vel = interp_trace(muscle_t, np.linalg.norm(muscle_raw, axis=1), abs_t)
        split = _decode_split(np.asarray(handle["intervals/trials/split"]))
        trials = {
            "split": split,
            "start_time": np.asarray(handle["intervals/trials/start_time"], dtype=np.float64) - t0,
            "stop_time": np.asarray(handle["intervals/trials/stop_time"], dtype=np.float64) - t0,
            "move_onset_time": np.asarray(handle["intervals/trials/move_onset_time"], dtype=np.float64)
            - t0,
            "go_cue_time": np.asarray(handle["intervals/trials/go_cue_time"], dtype=np.float64) - t0,
        }
        if "intervals/trials/target_on_time" in handle:
            trials["target_on_time"] = (
                np.asarray(handle["intervals/trials/target_on_time"], dtype=np.float64) - t0
            )
        cut_trains = []
        for train in trains:
            mask = (train >= t0) & (train < t1)
            cut_trains.append(np.asarray(train[mask] - t0, dtype=np.float64))
        if dataset == "mc_maze":
            brain_areas = "M1 and PMd Utah arrays"
            task = "delayed reaching with a maze of barriers"
        else:
            brain_areas = "somatosensory area 2 Utah array"
            task = "active reaching and passive bump perturbation"
        notes = {
            "hand_vel": vel_meta,
            "hand_pos": pos_meta,
            "hand_acc": acc_note,
            "force": force_meta,
            "joint_vel": joint_meta,
            "muscle_vel": muscle_meta,
            "trial_split_counts": {
                key: int(np.sum(split == key)) for key in sorted(set(split.tolist()))
            },
            "heldout_test_file_loaded": False,
            "nwb_groups_with_hand_or_force": [
                name
                for name in names
                if any(token in name.lower() for token in ("hand", "force", "joint", "muscle", "acc"))
            ],
            "separation": (
                "Monkey Utah-array reaching data are used only for latent motor "
                "dynamics and movement-decoding structure. They are not merged "
                "into mouse Neuropixels waveform or noise priors."
            ),
        }
        units = {
            "hand_vel": vel_meta.get("unit") or "unknown",
            "hand_speed": vel_meta.get("unit") or "unknown",
            "hand_acc": "derived_from_hand_speed" if "derived" in acc_note else (vel_meta.get("unit") or "unknown"),
        }
        if force_meta:
            units["force"] = force_meta.get("unit") or "unknown"
        if joint_meta:
            units["joint_vel"] = joint_meta.get("unit") or "unknown"
        if muscle_meta:
            units["muscle_vel"] = muscle_meta.get("unit") or "unknown"
        available = {
            "hand_vel": True,
            "hand_acc_measured": "processing/behavior/hand_acc/data" in handle,
            "hand_acc_derived": "derived" in acc_note,
            "force": force is not None,
            "joint_vel": joint_vel is not None,
            "muscle_vel": muscle_vel is not None,
        }
        return MonkeyReachSession(
            dataset=dataset,
            path=str(path),
            species=meta["species"],
            subject_id=meta["subject_id"],
            modality="Utah array extracellular spikes",
            brain_areas=brain_areas,
            task=task,
            n_units=len(cut_trains),
            trains_s=cut_trains,
            t_s=t_s,
            hand_speed=hand_speed,
            hand_vel_xy=hand_vel_xy,
            hand_acc=acc,
            force=force,
            joint_vel=joint_vel,
            muscle_vel=muscle_vel,
            trials=trials,
            units=units,
            available=available,
            notes=notes,
        )


def load_mc_maze(path: Path | None = None, **kwargs: Any) -> MonkeyReachSession:
    return load_nlb_session(path or MC_MAZE_TRAIN, dataset="mc_maze", **kwargs)


def load_area2_bump(path: Path | None = None, **kwargs: Any) -> MonkeyReachSession:
    return load_nlb_session(path or AREA2_TRAIN, dataset="area2_bump", **kwargs)
