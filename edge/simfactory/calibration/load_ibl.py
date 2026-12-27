"""Load one IBL insertion from public S3 ALF files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from edge.simfactory.calibration.extract import (
    footprint_features,
    isi_stats,
    pairwise_correlation_summary,
    waveform_features,
)
from edge.simfactory.calibration.io_util import DATA_ROOT, download_url, find_s3_object, s3_url
from edge.simfactory.calibration.regions import id_to_acronym, load_allen_maps


SORTING_FILES = (
    "spikes.times.npy",
    "spikes.clusters.npy",
    "clusters.channels.npy",
    "clusters.amps.npy",
    "clusters.peakToTrough.npy",
    "clusters.metrics.pqt",
    "clusters.waveforms.npy",
    "clusters.waveformsChannels.npy",
    "channels.localCoordinates.npy",
    "channels.brainLocationIds_ccf_2017.npy",
    "channels.labels.npy",
    "drift.times.npy",
    "drift.um.npy",
)
SESSION_FILES = (
    "alf/_ibl_trials.table.pqt",
    "alf/_ibl_wheel.position.npy",
    "alf/_ibl_wheel.timestamps.npy",
    "alf/licks.times.npy",
)


def _download_named(directory_prefix: str, filename: str, dest_dir: Path) -> Path | None:
    found = find_s3_object(directory_prefix, filename)
    if found is None:
        return None
    key, _size = found
    dest = dest_dir / filename
    return download_url(s3_url(key), dest)


def download_ibl_insertion(record: dict[str, Any], dest_root: Path | None = None) -> Path:
    dest_root = dest_root or (DATA_ROOT / "ibl")
    dest = dest_root / record["insertion_id"]
    dest.mkdir(parents=True, exist_ok=True)
    sorting_prefix = (
        record["session_root"] + f"alf/{record['probe']}/pykilosort/#2024-05-06#/"
    )
    missing = []
    for name in SORTING_FILES:
        path = _download_named(sorting_prefix, name, dest)
        if path is None and name in {"spikes.times.npy", "spikes.clusters.npy", "clusters.channels.npy"}:
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            f"IBL insertion {record['insertion_id']} missing required files: {missing}"
        )
    session_prefix = record["session_root"]
    for rel in SESSION_FILES:
        directory = session_prefix + str(Path(rel).parent).replace("\\", "/")
        if not directory.endswith("/"):
            directory += "/"
        _download_named(directory, Path(rel).name, dest)
    qc_prefix = record["session_root"] + f"raw_ephys_data/{record['probe']}/"
    _download_named(qc_prefix, "_iblqc_ephysChannels.apRMS.npy", dest)
    _download_named(qc_prefix, "_iblqc_ephysSpectralDensityAP.power.npy", dest)
    _download_named(qc_prefix, "_iblqc_ephysSpectralDensityAP.freqs.npy", dest)
    return dest


def _maybe_npy(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.load(path, allow_pickle=False)


def load_ibl_insertion(record: dict[str, Any], dest_root: Path | None = None) -> dict[str, Any]:
    dest_root = dest_root or (DATA_ROOT / "ibl")
    dest = dest_root / record["insertion_id"]
    required = dest / "spikes.times.npy"
    if not required.exists():
        raise FileNotFoundError(f"IBL insertion not downloaded: {record['insertion_id']}")

    spike_times = np.asarray(np.load(dest / "spikes.times.npy"), dtype=np.float64).reshape(-1)
    spike_clusters = np.asarray(np.load(dest / "spikes.clusters.npy"), dtype=np.int64).reshape(-1)
    cluster_channels = np.asarray(np.load(dest / "clusters.channels.npy"), dtype=np.int64).reshape(-1)
    n_clusters = int(cluster_channels.size)
    duration_s = float(spike_times[-1] - spike_times[0]) if spike_times.size else 0.0
    if duration_s <= 0 and spike_times.size:
        duration_s = float(spike_times[-1])

    metrics = {}
    metrics_path = dest / "clusters.metrics.pqt"
    if metrics_path.exists():
        table = pq.read_table(metrics_path).to_pylist()
        for row in table:
            metrics[int(row["cluster_id"])] = row

    atlas_map, id_map = load_allen_maps()
    brain_ids = _maybe_npy(dest / "channels.brainLocationIds_ccf_2017.npy")
    local_xy = _maybe_npy(dest / "channels.localCoordinates.npy")
    labels = _maybe_npy(dest / "channels.labels.npy")
    amps = _maybe_npy(dest / "clusters.amps.npy")
    ptt = _maybe_npy(dest / "clusters.peakToTrough.npy")
    waveforms = _maybe_npy(dest / "clusters.waveforms.npy")
    wf_channels = _maybe_npy(dest / "clusters.waveformsChannels.npy")
    drift_um = _maybe_npy(dest / "drift.um.npy")
    drift_times = _maybe_npy(dest / "drift.times.npy")
    ap_rms = _maybe_npy(dest / "_iblqc_ephysChannels.apRMS.npy")

    units = []
    exclusion = {"mua_or_unlabeled": 0, "too_few_spikes": 0, "kept": 0}
    spike_trains: list[np.ndarray] = []
    for cluster_id in range(n_clusters):
        row = metrics.get(cluster_id, {})
        label = float(row.get("label", 0.0) or 0.0)
        if label < 1.0:
            exclusion["mua_or_unlabeled"] += 1
            continue
        mask = spike_clusters == cluster_id
        times = spike_times[mask]
        if times.size < 20:
            exclusion["too_few_spikes"] += 1
            continue
        channel = int(cluster_channels[cluster_id])
        region = "unknown"
        if brain_ids is not None and 0 <= channel < len(brain_ids):
            region = id_to_acronym(int(brain_ids[channel]), atlas_map, id_map)
        stats = isi_stats(times)
        amp_uv = None
        if amps is not None and cluster_id < len(amps):
            amp_uv = float(amps[cluster_id]) * 1e6
        elif row.get("amp_median") is not None:
            amp_uv = float(row["amp_median"]) * 1e6
        wave_stats = {
            "amplitude": None,
            "peak_to_trough_s": None if ptt is None else float(ptt[cluster_id]),
            "half_width_s": None,
            "asymmetry": None,
        }
        foot = {"n_channels_above_half": None, "decay_um": None, "peak_amp": None}
        if waveforms is not None and cluster_id < len(waveforms):
            template = np.asarray(waveforms[cluster_id])
            peak_trace = template[:, 0] if template.ndim == 2 else template
            measured = waveform_features(peak_trace)
            wave_stats.update({k: v for k, v in measured.items() if v is not None})
            if wf_channels is not None and local_xy is not None:
                # IBL clusters.waveforms are (n_clusters, n_samples, n_channels).
                wave_ch = template.T if template.ndim == 2 and template.shape[0] < template.shape[1] else template
                foot = footprint_features(wave_ch, wf_channels[cluster_id], local_xy)
        units.append(
            {
                "source": "ibl",
                "insertion_id": record["insertion_id"],
                "session_id": record["session_id"],
                "subject_id": record["subject_id"],
                "cluster_id": cluster_id,
                "region": region,
                "firing_rate_hz": float(times.size / duration_s) if duration_s > 0 else None,
                "amplitude_uv": amp_uv,
                "snr": None,
                "label": label,
                **stats,
                **{f"wave_{k}": v for k, v in wave_stats.items()},
                **{f"foot_{k}": v for k, v in foot.items()},
            }
        )
        spike_trains.append(times)
        exclusion["kept"] += 1

    corr = pairwise_correlation_summary(spike_trains, duration_s)
    noise = _ibl_noise(ap_rms, labels)
    drift = _ibl_drift(drift_um, drift_times)
    behavior = _ibl_behavior(dest, spike_times, spike_clusters, units)
    regions = sorted({unit["region"] for unit in units})
    return {
        "record": record,
        "duration_s": duration_s,
        "n_clusters": n_clusters,
        "units": units,
        "exclusion": exclusion,
        "regions": regions,
        "correlation": corr,
        "noise": noise,
        "drift": drift,
        "behavior": behavior,
        "n_channels": 384 if local_xy is None else int(local_xy.shape[0]),
        "probe_geometry": "IBL Neuropixels localCoordinates",
    }


def _ibl_noise(ap_rms: np.ndarray | None, labels: np.ndarray | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "noise_uv": None,
        "dead_channel_fraction": None,
        "noisy_channel_fraction": None,
        "covariance": None,
        "source": None,
    }
    if ap_rms is not None:
        rms = np.asarray(ap_rms, dtype=np.float64)
        if rms.ndim == 2:
            # IBL stores [raw AP RMS, destriped AP RMS] in volts. Use destriped.
            rms = rms[1] if rms.shape[0] >= 2 else rms[0]
        rms_uv = rms * 1e6
        finite = rms_uv[np.isfinite(rms_uv)]
        if finite.size:
            payload["noise_uv"] = float(np.median(finite))
            payload["dead_channel_fraction"] = float(np.mean(finite < 1.0))
            payload["noisy_channel_fraction"] = float(np.mean(finite > 3.0 * np.median(finite)))
            payload["source"] = (
                "IBL _iblqc_ephysChannels.apRMS row 1 (destriped) converted from V to uV"
            )
    if labels is not None:
        lab = np.asarray(labels).reshape(-1)
        # IBL channel labels: 0 = bad/dead in some releases; keep RMS-based fractions primary.
        payload["channel_label_nonzero_fraction"] = float(np.mean(lab != 0))
    return payload


def _ibl_drift(drift_um: np.ndarray | None, drift_times: np.ndarray | None) -> dict[str, Any]:
    if drift_um is None:
        return {"drift_um_per_s": None, "drift_span_um": None, "source": None}
    arr = np.asarray(drift_um, dtype=np.float64)
    span = float(np.nanmax(arr) - np.nanmin(arr))
    rate = None
    if drift_times is not None and len(drift_times) >= 2:
        dt = float(np.asarray(drift_times)[-1] - np.asarray(drift_times)[0])
        if dt > 0:
            median_trace = np.nanmedian(arr, axis=1) if arr.ndim == 2 else arr
            rate = float(np.median(np.abs(np.diff(median_trace))) / np.median(np.diff(drift_times)))
    return {
        "drift_um_per_s": rate,
        "drift_span_um": span,
        "source": "IBL drift.um",
    }


def _ibl_behavior(
    dest: Path,
    spike_times: np.ndarray,
    spike_clusters: np.ndarray,
    units: list[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trial_duration_s": None,
        "stimulus_onset_s": None,
        "choice_delay_s": None,
        "lick_rate_hz": None,
        "wheel_speed_median": None,
        "pupil": None,
        "pose": None,
        "n_trials": 0,
        "stim_rate_delta_hz": None,
        "choice_rate_delta_hz": None,
    }
    trials_path = dest / "_ibl_trials.table.pqt"
    if trials_path.exists():
        trials = pq.read_table(trials_path).to_pydict()
        n = len(next(iter(trials.values()))) if trials else 0
        payload["n_trials"] = n
        if n >= 2 and "stimOn_times" in trials:
            stim = np.asarray(trials["stimOn_times"], dtype=np.float64)
            payload["trial_duration_s"] = float(np.nanmedian(np.diff(stim)))
            if "intervals_0" in trials:
                start = np.asarray(trials["intervals_0"], dtype=np.float64)
                payload["stimulus_onset_s"] = float(np.nanmedian(stim - start))
            if "firstMovement_times" in trials:
                move = np.asarray(trials["firstMovement_times"], dtype=np.float64)
                payload["choice_delay_s"] = float(np.nanmedian(move - stim))
            payload.update(_event_rate_deltas(spike_times, spike_clusters, units, trials, stim))
    licks = dest / "licks.times.npy"
    if licks.exists() and spike_times.size:
        lick_times = np.asarray(np.load(licks), dtype=np.float64).reshape(-1)
        duration = float(spike_times[-1] - spike_times[0])
        if duration > 0:
            payload["lick_rate_hz"] = float(lick_times.size / duration)
    wheel_pos = dest / "_ibl_wheel.position.npy"
    wheel_t = dest / "_ibl_wheel.timestamps.npy"
    if wheel_pos.exists() and wheel_t.exists():
        pos = np.asarray(np.load(wheel_pos), dtype=np.float64).reshape(-1)
        ts = np.asarray(np.load(wheel_t), dtype=np.float64).reshape(-1)
        if pos.size > 2 and ts.size == pos.size:
            vel = np.diff(pos) / np.clip(np.diff(ts), 1e-6, None)
            payload["wheel_speed_median"] = float(np.median(np.abs(vel)))
    payload["pupil_note"] = "IBL pupil/pose camera tables were not loaded; those files are large parquet tracks."
    payload["pose_note"] = "Pose remains a placeholder because lightningPose/DLC tracks were not loaded."
    return payload


def _event_rate_deltas(
    spike_times: np.ndarray,
    spike_clusters: np.ndarray,
    units: list[dict[str, Any]],
    trials: dict[str, Any],
    stim: np.ndarray,
) -> dict[str, Any]:
    if not units or "choice" not in trials:
        return {}
    kept = {int(unit["cluster_id"]) for unit in units}
    mask = np.isin(spike_clusters, list(kept))
    times = spike_times[mask]
    choice = np.asarray(trials["choice"], dtype=np.float64)
    pre = []
    post = []
    left = []
    right = []
    for i, t0 in enumerate(stim):
        if not np.isfinite(t0):
            continue
        pre.append(np.count_nonzero((times >= t0 - 0.2) & (times < t0)))
        post.append(np.count_nonzero((times >= t0) & (times < t0 + 0.2)))
        if i < len(choice) and choice[i] < 0:
            left.append(post[-1])
        elif i < len(choice) and choice[i] > 0:
            right.append(post[-1])
    n_units = max(1, len(units))
    stim_delta = None
    if pre and post:
        stim_delta = float((np.mean(post) - np.mean(pre)) / (0.2 * n_units))
    choice_delta = None
    if left and right:
        choice_delta = float((np.mean(right) - np.mean(left)) / (0.2 * n_units))
    return {"stim_rate_delta_hz": stim_delta, "choice_rate_delta_hz": choice_delta}
