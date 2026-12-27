"""Load calibration or validation spikes and behavior. Never loads locked test."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from edge.simfactory.calibration.load_steinmetz import _decode, _peak_channel_index, _ragged
from edge.simfactory.calibration.regions import id_to_acronym, load_allen_maps
from edge.simfactory.dynamics.cache import (
    assert_not_locked,
    resolve_cache_root,
)


WINDOW_S = 180.0
MIN_SPIKES = 20


@dataclass
class BehaviorTrace:
    t_s: np.ndarray
    stim: np.ndarray
    choice: np.ndarray
    wheel_velocity: np.ndarray
    lick: np.ndarray
    source_note: str
    available: dict[str, bool] = field(default_factory=dict)


@dataclass
class SpikeSession:
    source: str
    split: str
    subject_id: str
    session_id: str
    insertion_id: str
    t0_s: float
    duration_s: float
    unit_ids: list[int]
    regions: list[str]
    trains_s: list[np.ndarray]
    behavior: BehaviorTrace
    n_kept_full: int
    record: dict[str, Any]


def _window_bounds(times: np.ndarray, window_s: float) -> tuple[float, float]:
    if times.size == 0:
        return 0.0, window_s
    t0 = float(times[0])
    t1 = min(float(times[-1]), t0 + float(window_s))
    if t1 <= t0:
        t1 = t0 + float(window_s)
    return t0, t1


def _cut_train(times: np.ndarray, t0: float, t1: float) -> np.ndarray:
    mask = (times >= t0) & (times < t1)
    return np.asarray(times[mask] - t0, dtype=np.float64)


def _interp_trace(src_t: np.ndarray, src_y: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    if src_t.size == 0 or src_y.size == 0:
        return np.zeros(query_t.shape[0], dtype=np.float64)
    order = np.argsort(src_t)
    t = np.asarray(src_t, dtype=np.float64)[order]
    y = np.asarray(src_y, dtype=np.float64)[order]
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]
    if t.size == 0:
        return np.zeros(query_t.shape[0], dtype=np.float64)
    return np.interp(query_t, t, y, left=y[0], right=y[-1])


def _bin_events(event_t: np.ndarray, t0: float, duration_s: float, dt: float) -> np.ndarray:
    n = max(1, int(np.ceil(duration_s / dt)))
    counts = np.zeros(n, dtype=np.float64)
    if event_t.size == 0:
        return counts
    rel = np.asarray(event_t, dtype=np.float64) - t0
    idx = np.floor(rel / dt).astype(np.int64)
    valid = (idx >= 0) & (idx < n)
    np.add.at(counts, idx[valid], 1.0)
    return counts


def _ibl_behavior(
    dest: Path,
    t0: float,
    duration_s: float,
    dt: float,
) -> BehaviorTrace:
    n = max(1, int(np.ceil(duration_s / dt)))
    t_s = (np.arange(n, dtype=np.float64) + 0.5) * dt
    abs_t = t_s + t0
    stim = np.zeros(n, dtype=np.float64)
    choice = np.zeros(n, dtype=np.float64)
    wheel_velocity = np.zeros(n, dtype=np.float64)
    lick = np.zeros(n, dtype=np.float64)
    available = {"stim": False, "choice": False, "wheel": False, "lick": False}

    trials_path = dest / "_ibl_trials.table.pqt"
    if trials_path.exists():
        trials = pq.read_table(trials_path).to_pydict()
        n_trials = len(next(iter(trials.values()))) if trials else 0
        stim_on = np.asarray(trials.get("stimOn_times", []), dtype=np.float64)
        feedback = np.asarray(trials.get("feedback_times", []), dtype=np.float64)
        move = np.asarray(trials.get("firstMovement_times", []), dtype=np.float64)
        choice_v = np.asarray(trials.get("choice", []), dtype=np.float64)
        contrast_l = trials.get("contrastLeft", [None] * n_trials)
        contrast_r = trials.get("contrastRight", [None] * n_trials)
        intervals_1 = np.asarray(trials.get("intervals_1", []), dtype=np.float64)
        for i in range(n_trials):
            onset = float(stim_on[i]) if i < stim_on.size and np.isfinite(stim_on[i]) else np.nan
            if not np.isfinite(onset):
                continue
            end = onset + 1.0
            if i < feedback.size and np.isfinite(feedback[i]):
                end = float(feedback[i])
            elif i < intervals_1.size and np.isfinite(intervals_1[i]):
                end = float(intervals_1[i])
            left = 0.0 if contrast_l[i] is None else float(contrast_l[i])
            right = 0.0 if contrast_r[i] is None else float(contrast_r[i])
            drive = right - left
            stim_mask = (abs_t >= onset) & (abs_t < end)
            stim[stim_mask] = drive
            ch = float(choice_v[i]) if i < choice_v.size and np.isfinite(choice_v[i]) else 0.0
            move_t = float(move[i]) if i < move.size and np.isfinite(move[i]) else onset
            choice_mask = (abs_t >= move_t) & (abs_t < end)
            choice[choice_mask] = ch
        available["stim"] = True
        available["choice"] = True

    wheel_pos = dest / "_ibl_wheel.position.npy"
    wheel_t = dest / "_ibl_wheel.timestamps.npy"
    if wheel_pos.exists() and wheel_t.exists():
        pos = np.asarray(np.load(wheel_pos), dtype=np.float64).reshape(-1)
        ts = np.asarray(np.load(wheel_t), dtype=np.float64).reshape(-1)
        if pos.size > 2 and ts.size == pos.size:
            vel = np.zeros_like(pos)
            vel[1:] = np.diff(pos) / np.clip(np.diff(ts), 1e-6, None)
            wheel_velocity = _interp_trace(ts, vel, abs_t)
            available["wheel"] = True

    lick_path = dest / "licks.times.npy"
    if lick_path.exists():
        lick_times = np.asarray(np.load(lick_path), dtype=np.float64).reshape(-1)
        lick = _bin_events(lick_times, t0, duration_s, dt)
        available["lick"] = True

    return BehaviorTrace(
        t_s=t_s,
        stim=stim,
        choice=choice,
        wheel_velocity=wheel_velocity,
        lick=lick,
        source_note="IBL trials table, wheel timestamps, and lick times",
        available=available,
    )


def load_ibl_spikes(
    record: dict[str, Any],
    cache_root: Path,
    *,
    window_s: float = WINDOW_S,
    behavior_dt: float = 0.05,
) -> SpikeSession:
    dest = cache_root / "ibl" / record["insertion_id"]
    times_path = dest / "spikes.times.npy"
    if not times_path.exists():
        raise FileNotFoundError(f"IBL insertion not in cache: {record['insertion_id']}")
    spike_times = np.asarray(np.load(times_path), dtype=np.float64).reshape(-1)
    spike_clusters = np.asarray(np.load(dest / "spikes.clusters.npy"), dtype=np.int64).reshape(-1)
    cluster_channels = np.asarray(np.load(dest / "clusters.channels.npy"), dtype=np.int64).reshape(-1)
    metrics: dict[int, dict[str, Any]] = {}
    metrics_path = dest / "clusters.metrics.pqt"
    if metrics_path.exists():
        for row in pq.read_table(metrics_path).to_pylist():
            metrics[int(row["cluster_id"])] = row
    atlas_map, id_map = load_allen_maps(cache_root / "meta")
    brain_ids = None
    brain_path = dest / "channels.brainLocationIds_ccf_2017.npy"
    if brain_path.exists():
        brain_ids = np.load(brain_path, allow_pickle=False)

    t0, t1 = _window_bounds(spike_times, window_s)
    duration = float(t1 - t0)
    unit_ids: list[int] = []
    regions: list[str] = []
    trains: list[np.ndarray] = []
    n_kept = 0
    for cluster_id in range(int(cluster_channels.size)):
        label = float(metrics.get(cluster_id, {}).get("label", 0.0) or 0.0)
        if label < 1.0:
            continue
        full = spike_times[spike_clusters == cluster_id]
        if full.size < MIN_SPIKES:
            continue
        n_kept += 1
        cut = _cut_train(full, t0, t1)
        channel = int(cluster_channels[cluster_id])
        region = "unknown"
        if brain_ids is not None and 0 <= channel < len(brain_ids):
            region = id_to_acronym(int(brain_ids[channel]), atlas_map, id_map)
        unit_ids.append(int(cluster_id))
        regions.append(region)
        trains.append(cut)

    behavior = _ibl_behavior(dest, t0, duration, behavior_dt)
    return SpikeSession(
        source="ibl",
        split=str(record["split"]),
        subject_id=str(record["subject_id"]),
        session_id=str(record["session_id"]),
        insertion_id=str(record["insertion_id"]),
        t0_s=t0,
        duration_s=duration,
        unit_ids=unit_ids,
        regions=regions,
        trains_s=trains,
        behavior=behavior,
        n_kept_full=n_kept,
        record=record,
    )


def _steinmetz_behavior(handle: Any, t0: float, duration_s: float, dt: float) -> BehaviorTrace:
    n = max(1, int(np.ceil(duration_s / dt)))
    t_s = (np.arange(n, dtype=np.float64) + 0.5) * dt
    abs_t = t_s + t0
    stim = np.zeros(n, dtype=np.float64)
    choice = np.zeros(n, dtype=np.float64)
    wheel_velocity = np.zeros(n, dtype=np.float64)
    lick = np.zeros(n, dtype=np.float64)
    available = {"stim": False, "choice": False, "wheel": False, "lick": False}

    start = np.asarray(handle["intervals/trials/start_time"], dtype=np.float64)
    stim_t = np.asarray(handle["intervals/trials/visual_stimulus_time"], dtype=np.float64)
    choice_v = np.asarray(handle["intervals/trials/response_choice"], dtype=np.float64)
    response_t = np.asarray(handle["intervals/trials/response_time"], dtype=np.float64)
    left = np.asarray(handle["intervals/trials/visual_stimulus_left_contrast"], dtype=np.float64)
    right = np.asarray(handle["intervals/trials/visual_stimulus_right_contrast"], dtype=np.float64)
    stop = np.asarray(handle["intervals/trials/stop_time"], dtype=np.float64)
    for i in range(start.size):
        onset = float(stim_t[i]) if i < stim_t.size else float(start[i])
        end = float(stop[i]) if i < stop.size else onset + 1.0
        drive = float(right[i] - left[i]) if i < right.size else 0.0
        stim[(abs_t >= onset) & (abs_t < end)] = drive
        ch = float(choice_v[i]) if i < choice_v.size else 0.0
        move_t = float(response_t[i]) if i < response_t.size and np.isfinite(response_t[i]) else onset
        choice[(abs_t >= move_t) & (abs_t < end)] = ch
    available["stim"] = True
    available["choice"] = True

    wheel = np.asarray(handle["acquisition/wheel_position/data"], dtype=np.float64)
    wheel_t0 = float(np.asarray(handle["acquisition/wheel_position/starting_time"]))
    rate_attr = handle["acquisition/wheel_position/starting_time"].attrs.get("rate")
    # These NWB files store the sample period in the starting_time "rate" attribute.
    if rate_attr is None:
        sample_rate_hz = 2500.0
    else:
        sample_rate_hz = float(rate_attr)
        if sample_rate_hz < 1.0:
            sample_rate_hz = 1.0 / sample_rate_hz
    wheel_t = wheel_t0 + np.arange(wheel.size, dtype=np.float64) / sample_rate_hz
    if wheel.size > 2:
        vel = np.zeros_like(wheel)
        vel[1:] = np.diff(wheel) * sample_rate_hz
        wheel_velocity = _interp_trace(wheel_t, vel, abs_t)
        available["wheel"] = bool(np.std(wheel_velocity) > 0.0)

    if "processing/behavior/BehavioralEvents/lick_times/timestamps" in handle:
        lick_times = np.asarray(
            handle["processing/behavior/BehavioralEvents/lick_times/timestamps"],
            dtype=np.float64,
        )
        lick = _bin_events(lick_times, t0, duration_s, dt)
        available["lick"] = True

    return BehaviorTrace(
        t_s=t_s,
        stim=stim,
        choice=choice,
        wheel_velocity=wheel_velocity,
        lick=lick,
        source_note="Steinmetz NWB trials, wheel position, and lick times",
        available=available,
    )


def load_steinmetz_spikes(
    record: dict[str, Any],
    cache_root: Path,
    *,
    window_s: float = WINDOW_S,
    behavior_dt: float = 0.05,
) -> SpikeSession:
    import h5py

    path = cache_root / "steinmetz" / f"{record['session_id']}.nwb"
    if not path.exists():
        raise FileNotFoundError(f"Steinmetz session not in cache: {record['session_id']}")
    with h5py.File(path, "r") as handle:
        spike_times = np.asarray(handle["units/spike_times"], dtype=np.float64)
        spike_index = np.asarray(handle["units/spike_times_index"], dtype=np.int64)
        trains_all = _ragged(spike_times, spike_index)
        peak_channel = np.asarray(handle["units/peak_channel"], dtype=np.int64).reshape(-1)
        phy = np.asarray(handle["units/phy_annotations"], dtype=np.int64).reshape(-1)
        locations = [_decode(v) for v in handle["general/extracellular_ephys/electrodes/location"]]
        t0, t1 = _window_bounds(spike_times, window_s)
        duration = float(t1 - t0)
        unit_ids: list[int] = []
        regions: list[str] = []
        trains: list[np.ndarray] = []
        n_kept = 0
        for unit_id, times in enumerate(trains_all):
            annotation = int(phy[unit_id]) if unit_id < len(phy) else 0
            if annotation < 2:
                continue
            if times.size < MIN_SPIKES:
                continue
            n_kept += 1
            channel = _peak_channel_index(
                int(peak_channel[unit_id]) if unit_id < len(peak_channel) else -1,
                len(locations),
            )
            region = locations[channel] if 0 <= channel < len(locations) else "unknown"
            unit_ids.append(int(unit_id))
            regions.append(str(region))
            trains.append(_cut_train(np.asarray(times, dtype=np.float64), t0, t1))
        behavior = _steinmetz_behavior(handle, t0, duration, behavior_dt)

    return SpikeSession(
        source="steinmetz",
        split=str(record["split"]),
        subject_id=str(record["subject_id"]),
        session_id=str(record["session_id"]),
        insertion_id=str(record["insertion_id"]),
        t0_s=t0,
        duration_s=duration,
        unit_ids=unit_ids,
        regions=regions,
        trains_s=trains,
        behavior=behavior,
        n_kept_full=n_kept,
        record=record,
    )


def load_spike_session(
    record: dict[str, Any],
    manifest: dict[str, Any],
    cache_root: Path | None = None,
    **kwargs: Any,
) -> SpikeSession:
    assert_not_locked(record, manifest)
    root = resolve_cache_root(cache_root)
    if record["source"] == "ibl":
        return load_ibl_spikes(record, root, **kwargs)
    if record["source"] == "steinmetz":
        return load_steinmetz_spikes(record, root, **kwargs)
    raise ValueError(f"unknown source: {record['source']}")
