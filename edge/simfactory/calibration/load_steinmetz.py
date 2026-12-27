"""Load Steinmetz 2019 NWB sessions from DANDI 000017."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from edge.simfactory.calibration.extract import (
    footprint_features,
    isi_stats,
    pairwise_correlation_summary,
    waveform_features,
)
from edge.simfactory.calibration.io_util import DATA_ROOT, download_url


def download_steinmetz_session(record: dict[str, Any], dest_root: Path | None = None) -> Path:
    dest_root = dest_root or (DATA_ROOT / "steinmetz")
    dest = dest_root / f"{record['session_id']}.nwb"
    url = f"https://api.dandiarchive.org/api/assets/{record['dandi_asset_id']}/download/"
    return download_url(url, dest, timeout=300)


def _peak_channel_index(channel: int, n_channels: int) -> int:
    """peak_channel is 1-based in these NWB files; electrodes are 0-based."""
    if channel >= 1:
        return channel - 1
    return channel


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _ragged(values: np.ndarray, index: np.ndarray) -> list[np.ndarray]:
    starts = np.concatenate([[0], np.asarray(index[:-1], dtype=np.int64)])
    stops = np.asarray(index, dtype=np.int64)
    return [np.asarray(values[start:stop]) for start, stop in zip(starts, stops)]


def load_steinmetz_session(record: dict[str, Any], dest_root: Path | None = None) -> dict[str, Any]:
    dest_root = dest_root or (DATA_ROOT / "steinmetz")
    path = dest_root / f"{record['session_id']}.nwb"
    if not path.exists():
        raise FileNotFoundError(f"Steinmetz session not downloaded: {record['session_id']}")

    with h5py.File(path, "r") as handle:
        spike_times = np.asarray(handle["units/spike_times"], dtype=np.float64)
        spike_index = np.asarray(handle["units/spike_times_index"], dtype=np.int64)
        trains = _ragged(spike_times, spike_index)
        peak_channel = np.asarray(handle["units/peak_channel"], dtype=np.int64).reshape(-1)
        phy = np.asarray(handle["units/phy_annotations"], dtype=np.int64).reshape(-1)
        locations = [_decode(v) for v in handle["general/extracellular_ephys/electrodes/location"]]
        site_xy = np.asarray(handle["general/extracellular_ephys/electrodes/site_position"], dtype=np.float64)
        waveforms = np.asarray(handle["units/waveform_mean"], dtype=np.float64)
        unit_electrodes = None
        if "units/electrodes" in handle and "units/electrodes_index" in handle:
            unit_electrodes = _ragged(
                np.asarray(handle["units/electrodes"], dtype=np.int64),
                np.asarray(handle["units/electrodes_index"], dtype=np.int64),
            )
        duration_samp = np.asarray(handle["units/waveform_duration"], dtype=np.float64).reshape(-1)
        sample_rate = float(np.asarray(handle["units/sampling_rate"]).reshape(-1)[0])
        amps = None
        if "units/spike_amps" in handle:
            amp_values = np.asarray(handle["units/spike_amps"], dtype=np.float64).reshape(-1)
            amp_index = np.asarray(handle["units/spike_amps_index"], dtype=np.int64)
            amps = _ragged(amp_values, amp_index)
        trials = {
            "start": np.asarray(handle["intervals/trials/start_time"], dtype=np.float64),
            "stim": np.asarray(handle["intervals/trials/visual_stimulus_time"], dtype=np.float64),
            "choice": np.asarray(handle["intervals/trials/response_choice"], dtype=np.float64),
            "response_time": np.asarray(handle["intervals/trials/response_time"], dtype=np.float64),
            "contrast_left": np.asarray(handle["intervals/trials/visual_stimulus_left_contrast"], dtype=np.float64),
            "contrast_right": np.asarray(handle["intervals/trials/visual_stimulus_right_contrast"], dtype=np.float64),
        }
        lick_times = np.asarray(
            handle["processing/behavior/BehavioralEvents/lick_times/timestamps"], dtype=np.float64
        )
        wheel = np.asarray(handle["acquisition/wheel_position/data"], dtype=np.float64)
        wheel_t0 = float(np.asarray(handle["acquisition/wheel_position/starting_time"]))
        pupil = None
        if "processing/behavior/PupilTracking/eye_area/data" in handle:
            pupil = np.asarray(handle["processing/behavior/PupilTracking/eye_area/data"], dtype=np.float64)
        subject = _decode(np.asarray(handle["general/subject/subject_id"]))

    duration_s = float(spike_times[-1] - spike_times[0]) if spike_times.size else 0.0
    units = []
    kept_trains = []
    exclusion = {"not_good_or_unsorted": 0, "too_few_spikes": 0, "kept": 0}
    for unit_id, times in enumerate(trains):
        annotation = int(phy[unit_id]) if unit_id < len(phy) else 0
        # Steinmetz: 1=MUA, 2=Good, 3=Unsorted. Paper analyses used annotation>=2.
        if annotation < 2:
            exclusion["not_good_or_unsorted"] += 1
            continue
        if times.size < 20:
            exclusion["too_few_spikes"] += 1
            continue
        channel = _peak_channel_index(
            int(peak_channel[unit_id]) if unit_id < len(peak_channel) else -1,
            len(locations),
        )
        region = locations[channel] if 0 <= channel < len(locations) else "unknown"
        stats = isi_stats(times)
        template = np.asarray(waveforms[unit_id])
        ptp = np.max(template, axis=0) - np.min(template, axis=0)
        best_ch = int(np.argmax(ptp)) if ptp.size else 0
        wave_stats = waveform_features(template[:, best_ch], sample_rate_hz=sample_rate)
        if duration_samp[unit_id] > 0:
            # waveform_duration is the template window in samples, not peak-to-trough.
            wave_stats["template_window_s"] = float(duration_samp[unit_id] / sample_rate)
        if unit_electrodes is not None and unit_id < len(unit_electrodes):
            wave_channels = np.asarray(unit_electrodes[unit_id], dtype=np.int64)
        else:
            wave_channels = np.arange(template.shape[1], dtype=np.int64)
        foot = footprint_features(template.T, wave_channels, site_xy)
        amp_uv = None
        if amps is not None and unit_id < len(amps) and amps[unit_id].size:
            # DANDI 000017 does not declare spike_amps units. Magnitudes match
            # extracellular peak-to-trough amplitudes in microvolts.
            amp_uv = float(np.median(np.abs(amps[unit_id])))
        units.append(
            {
                "source": "steinmetz",
                "insertion_id": record["insertion_id"],
                "session_id": record["session_id"],
                "subject_id": record["subject_id"],
                "cluster_id": unit_id,
                "region": region,
                "firing_rate_hz": float(times.size / duration_s) if duration_s > 0 else None,
                "amplitude_uv": amp_uv,
                "snr": None,
                "label": annotation,
                **stats,
                **{f"wave_{k}": v for k, v in wave_stats.items()},
                **{f"foot_{k}": v for k, v in foot.items()},
            }
        )
        kept_trains.append(times)
        exclusion["kept"] += 1

    corr = pairwise_correlation_summary(kept_trains, duration_s)
    behavior = _steinmetz_behavior(trials, lick_times, wheel, wheel_t0, pupil, spike_times, trains, units, duration_s)
    return {
        "record": record,
        "duration_s": duration_s,
        "n_clusters": len(trains),
        "units": units,
        "exclusion": exclusion,
        "regions": sorted({unit["region"] for unit in units}),
        "correlation": corr,
        "noise": {
            "noise_uv": None,
            "dead_channel_fraction": None,
            "noisy_channel_fraction": None,
            "covariance": None,
            "source": None,
            "note": "Steinmetz NWB files used here do not include raw AP traces.",
        },
        "drift": {
            "drift_um_per_s": None,
            "drift_span_um": None,
            "source": None,
            "note": "No drift trajectory is present in the loaded Steinmetz NWB.",
        },
        "behavior": behavior,
        "n_channels": int(len(locations)),
        "probe_geometry": "Steinmetz Neuropixels site_position",
        "subject_nwb": subject,
    }


def _steinmetz_behavior(
    trials: dict[str, np.ndarray],
    lick_times: np.ndarray,
    wheel: np.ndarray,
    wheel_t0: float,
    pupil: np.ndarray | None,
    spike_times: np.ndarray,
    trains: list[np.ndarray],
    units: list[dict[str, Any]],
    duration_s: float,
) -> dict[str, Any]:
    stim = trials["stim"]
    start = trials["start"]
    payload: dict[str, Any] = {
        "n_trials": int(stim.size),
        "trial_duration_s": float(np.nanmedian(np.diff(start))) if start.size >= 2 else None,
        "stimulus_onset_s": float(np.nanmedian(stim - start)) if stim.size else None,
        "choice_delay_s": float(np.nanmedian(trials["response_time"] - stim)) if stim.size else None,
        "lick_rate_hz": float(lick_times.size / duration_s) if duration_s > 0 else None,
        "wheel_speed_median": None,
        "pupil_median": None if pupil is None or pupil.size == 0 else float(np.nanmedian(pupil)),
        "pose": None,
        "stim_rate_delta_hz": None,
        "choice_rate_delta_hz": None,
        "pupil_rate_corr": None,
        "pose_note": "Face motion energy is present, but limb pose was not extracted.",
    }
    if wheel.size > 2:
        # Wheel is sampled densely; use sample index as a relative speed proxy only if dt unknown.
        payload["wheel_speed_median"] = float(np.median(np.abs(np.diff(wheel))))
        payload["wheel_t0"] = wheel_t0
    kept_ids = [int(unit["cluster_id"]) for unit in units]
    if kept_ids and stim.size:
        times = np.concatenate([trains[i] for i in kept_ids]) if kept_ids else np.array([])
        times.sort()
        pre = []
        post = []
        left = []
        right = []
        choice = trials["choice"]
        for i, t0 in enumerate(stim):
            pre.append(np.count_nonzero((times >= t0 - 0.2) & (times < t0)))
            post.append(np.count_nonzero((times >= t0) & (times < t0 + 0.2)))
            if choice[i] > 0:
                left.append(post[-1])
            elif choice[i] < 0:
                right.append(post[-1])
        n_units = max(1, len(units))
        payload["stim_rate_delta_hz"] = float((np.mean(post) - np.mean(pre)) / (0.2 * n_units))
        if left and right:
            payload["choice_rate_delta_hz"] = float((np.mean(left) - np.mean(right)) / (0.2 * n_units))
    if pupil is not None and pupil.size > 10 and spike_times.size:
        payload["pupil_note"] = "Pupil area loaded from Steinmetz NWB; factory pupil prior remains a placeholder mapping."
    return payload
