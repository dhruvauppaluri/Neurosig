"""Adversarial stress sweep for the frozen detector, localizers and decoder (simulator ground truth only).

One factor at a time around a documented baseline (np1_32, 6 s, priors from ``--priors``). The decoder runs on
240 s sessions. Every run is cached as JSON under ``data/simfactory/stress/<priors digest>/<code digest>/`` so a
rerun resumes; the code digest covers every evaluation source, so stale results cannot be reused.

    .venv/bin/python -m simfactory.stress.sweep --priors placeholder
    .venv/bin/python -m simfactory.stress.sweep --priors placeholder --factors density,rate --phase A
    .venv/bin/python -m simfactory.stress.sweep --priors placeholder --repro density:4:12
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import dataclass  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from scripts.phase5.detectors import run_detector  # noqa: E402
from scripts.quantize_adc import round_half_away_from_zero  # noqa: E402
from simfactory.config import FactoryConfig, ProbeConfig  # noqa: E402
from simfactory.contracts import CHANNEL_DEAD  # noqa: E402
from simfactory.evaluate import (PEAK_CHANNEL_METHOD, Detections, _active_channels, _dedupe_cross_bank,  # noqa: E402
                                 _subsample, decode_report, detect, detection_metrics, load_frozen_v2,
                                 localize_events, localization_report, match_detections)
from simfactory.generate import generate_session  # noqa: E402
from simfactory.prior_set import PriorSet, load_priors  # noqa: E402
from simfactory.recording import Recorder, drift_at  # noqa: E402
from simfactory.report import (neuron_snr, observed_trace, run_detection, spike_channels,  # noqa: E402
                               spike_positions_um, jsonable)
from simfactory.seeds import SeedTree  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CACHE_ROOT = REPO / "data" / "simfactory" / "stress"
SEEDS = (11, 12, 13, 14)
PROBE = "np1_32"
BASE_DURATION_S = 6.0
DECODE_DURATION_S = 120.0
MAX_EVENTS = 400
WORKERS = 3
OVERLAP_WINDOW_MS = 0.5
OVERLAP_RADIUS_UM = 100.0
MERGE_NMS_RADIUS_UM = 100.0
HIGH_SNR = 7.0
MID_SNR = 5.0
SPIKE_FREE = ("hash", "noise", "artifacts", "offset")
SPIKE_FREE_FACTORS = ("noise", "hash")
# Every file whose code decides a result. Changing any of them changes the cache directory.
CODE_FILES = (
    "simfactory/report.py", "simfactory/evaluate.py", "simfactory/recording.py", "simfactory/waveforms.py",
    "simfactory/spikes.py", "simfactory/population.py", "simfactory/behavior.py", "simfactory/latent.py",
    "simfactory/probe.py", "simfactory/generate.py", "simfactory/prior_set.py", "simfactory/seeds.py",
    "simfactory/config.py", "simfactory/stress/sweep.py", "scripts/phase5/detectors.py",
    "scripts/detect_spikes.py", "scripts/quantize_adc.py", "scripts/phase5/fixed_detector.py",
    "edge/localize/amplitude.py", "edge/localize/weighted.py", "edge/localize/beamform.py",
    "edge/localize/common.py",
)

Factors = dict[str, list[tuple[str, dict[str, Any]]]]


def code_digest() -> str:
    """sha256 over the bytes of every evaluation source file (paths relative to the repo root)."""
    total = hashlib.sha256()
    for rel in CODE_FILES:
        total.update(rel.encode() + b"\0" + (REPO / rel).read_bytes() + b"\0")
    return total.hexdigest()[:16]


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _trajectory_levels(priors: PriorSet) -> list[tuple[str, dict[str, Any]]]:
    """Placeholder: every trajectory. Calibrated: up to five trajectories whose main region (longest span) differs."""
    items = list(priors.trajectories)
    if priors.status != "placeholder":
        chosen, seen = [], set()
        for item in items:
            main = max(item["segments"], key=lambda s: s["y_hi_um"] - s["y_lo_um"])["region"]
            if main not in seen:
                seen.add(main)
                chosen.append(item)
        items = chosen[:5]
    return [(f"trajectory {item['name']}", {"probe.trajectory": item["name"]}) for item in items]


def factors(priors: PriorSet) -> Factors:
    """Ordered levels per factor. Baseline levels have empty updates and the word baseline in the label."""
    return {
        "density": [("0.25", {"population.density_scale": 0.25}), ("0.5", {"population.density_scale": 0.5}),
                    ("1 baseline", {}), ("2", {"population.density_scale": 2.0}),
                    ("4", {"population.density_scale": 4.0})],
        "rate": [("0.25", {"population.rate_scale": 0.25}), ("1 baseline", {}),
                 ("2", {"population.rate_scale": 2.0}), ("4", {"population.rate_scale": 4.0})],
        "similarity": [("0 baseline", {}), ("0.5", {"population.template_similarity": 0.5}),
                       ("1", {"population.template_similarity": 1.0})],
        "snr": [("0.25", {"population.amplitude_scale": 0.25}), ("0.5", {"population.amplitude_scale": 0.5}),
                ("1 baseline", {}), ("2", {"population.amplitude_scale": 2.0})],
        "noise": [("1 baseline", {}),
                  ("2", {"recording.noise_scale": 2.0}), ("4", {"recording.noise_scale": 4.0})],
        "noise_shared": [("0", {"recording.noise_shared_fraction": 0.0}), ("priors baseline", {}),
                                                  ("0.9", {"recording.noise_shared_fraction": 0.9})],
        "decay": [("offset_reciprocal", {"recording.decay_model": "offset_reciprocal"}),
                  ("line_source", {"recording.decay_model": "line_source"}),
                  ("exponential", {"recording.decay_model": "exponential"}),
                  ("priors model baseline", {})],
        "common_noise": [("0", {"recording.common_noise_uv": 0.0}), ("priors baseline", {}),
                         ("10", {"recording.common_noise_uv": 10.0}), ("20", {"recording.common_noise_uv": 20.0}),
                         ("40", {"recording.common_noise_uv": 40.0})],
        "drift": [("0", {"recording.drift_um": 0.0}), ("priors baseline", {}),
                  ("10", {"recording.drift_um": 10.0}), ("20", {"recording.drift_um": 20.0}),
                  ("40", {"recording.drift_um": 40.0}), ("60", {"recording.drift_um": 60.0})],
        "drift_speed": [("-10", {"recording.drift_speed_um_per_s": -10.0}),
                        ("0 baseline", {}),
                        ("10", {"recording.drift_speed_um_per_s": 10.0})],
        "dead": [("0", {"recording.dead_fraction": 0.0}), ("priors baseline", {}),
                 ("0.1", {"recording.dead_fraction": 0.1}),
                 ("0.2", {"recording.dead_fraction": 0.2}), ("0.3", {"recording.dead_fraction": 0.3})],
        "noisy": [("0", {"recording.noisy_fraction": 0.0}), ("priors baseline", {}),
                  ("0.1", {"recording.noisy_fraction": 0.1}),
                  ("0.2", {"recording.noisy_fraction": 0.2}), ("0.3", {"recording.noisy_fraction": 0.3})],
        "gain": [("0", {"recording.gain_sd": 0.0}), ("0.03 baseline", {}),
                 ("0.2", {"recording.gain_sd": 0.2})],
        "offset": [("0", {"recording.offset_sd_uv": 0.0}), ("15 baseline", {}),
                   ("100", {"recording.offset_sd_uv": 100.0})],
        "hash": [("0", {"recording.hash_scale": 0.0}), ("1 baseline", {}),
                 ("2", {"recording.hash_scale": 2.0}), ("4", {"recording.hash_scale": 4.0})],
        "composition": _trajectory_levels(priors),
        "movement": [("0", {"behavior.movement_gain": 0.0}), ("1 baseline", {}), ("2", {"behavior.movement_gain": 2.0}),
                     ("4", {"behavior.movement_gain": 4.0})],
        "adc_lsb": [("1", {"recording.adc_lsb_uv": 1.0}), ("2.34 baseline", {}),
                    ("4", {"recording.adc_lsb_uv": 4.0}), ("8", {"recording.adc_lsb_uv": 8.0}),
                    ("16", {"recording.adc_lsb_uv": 16.0})],
        "adc_bits": [("6", {"recording.adc_bits": 6}), ("10 baseline", {}), ("12", {"recording.adc_bits": 12})],
    }


COMBINATIONS: dict[str, dict[str, Any]] = {
    "low SNR + high hash": {"population.amplitude_scale": 0.25, "recording.hash_scale": 4.0},
    "high density + high rate (overlap)": {"population.density_scale": 4.0, "population.rate_scale": 4.0},
    "drift 40 um + 20% dead": {"recording.drift_um": 40.0, "recording.dead_fraction": 0.2},
    "coarse ADC 16 uV + low SNR": {"recording.adc_lsb_uv": 16.0, "population.amplitude_scale": 0.5},
    "line_source decay + drift 20 um": {"recording.decay_model": "line_source", "recording.drift_um": 20.0},
    "exponential decay + drift 20 um": {"recording.decay_model": "exponential", "recording.drift_um": 20.0},
}
SHARED_GAIN_LEVELS: list[tuple[str, dict[str, Any]]] = [
    ("0", {"dynamics.shared_gain": 0.0}), ("1 baseline", {}),
    ("4", {"dynamics.shared_gain": 4.0})]


@dataclass(frozen=True)
class Job:
    kind: str                 # full | detect | spikefree | decode
    factor: str
    label: str
    updates: dict[str, Any]
    seed: int
    duration_s: float
    priors: str

    @property
    def key(self) -> str:
        return f"{self.factor}:{slug(self.label)}:{self.seed}:{self.kind}"

    def config(self) -> FactoryConfig:
        base = FactoryConfig(duration_s=self.duration_s, priors=self.priors, probe=ProbeConfig(kind=PROBE))
        return base.with_updates(dict(self.updates))


def plan(priors: PriorSet, only: set[str] | None = None) -> list[Job]:
    """All jobs. ``only`` restricts the factors (baseline and combinations are always kept)."""
    name = priors.name
    levels = factors(priors)
    jobs: list[Job] = []

    def keep(factor: str) -> bool:
        return only is None or factor in only or factor == "baseline"

    for seed in SEEDS:
        jobs.append(Job("full", "baseline", "baseline", {}, seed, BASE_DURATION_S, name))
        for factor, items in levels.items():
            if not keep(factor):
                continue
            for label, updates in items:
                jobs.append(Job("full", factor, label, updates, seed, BASE_DURATION_S, name))
        for label, updates in COMBINATIONS.items():
            if keep("combination"):
                jobs.append(Job("full", "combination", label, updates, seed, BASE_DURATION_S, name))
        for label, updates in SHARED_GAIN_LEVELS:
            if keep("shared_gain"):
                jobs.append(Job("detect", "shared_gain", label, updates, seed, BASE_DURATION_S, name))
                jobs.append(Job("decode", "shared_gain", label, updates, seed, DECODE_DURATION_S, name))
        for factor in SPIKE_FREE_FACTORS:
            for label, updates in levels[factor]:
                if keep(factor):
                    jobs.append(Job("spikefree", factor, label, updates, seed, BASE_DURATION_S, name))
        for factor in ("movement", "density", "rate"):
            for label, updates in levels[factor]:
                if keep(factor):
                    jobs.append(Job("decode", factor, label, updates, seed, DECODE_DURATION_S, name))
    return jobs


# ------------------------------------------------------------------------------------------ pure helpers
def overlap_mask(sample: np.ndarray, positions_um: np.ndarray, fs: float,
                 window_ms: float = OVERLAP_WINDOW_MS, radius_um: float = OVERLAP_RADIUS_UM) -> np.ndarray:
    """True where another spike lies within window_ms AND radius_um of this one (time and position both)."""
    s = np.asarray(sample, dtype=np.int64).ravel()
    pos = np.asarray(positions_um, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(s.size, dtype=bool)
    if s.size < 2:
        return out
    order = np.argsort(s, kind="stable")
    ss, pp = s[order], pos[order]
    w = int(round(window_ms * fs / 1000.0))
    lo = np.searchsorted(ss, ss - w, side="left")
    hi = np.searchsorted(ss, ss + w, side="right")
    flags = np.zeros(s.size, dtype=bool)
    for i in np.flatnonzero(hi - lo > 1):
        others = np.arange(lo[i], hi[i])
        others = others[others != i]
        flags[i] = bool(np.any(np.linalg.norm(pp[others] - pp[i], axis=1) <= radius_um))
    out[order] = flags
    return out


def degrade_spikes(times_s: np.ndarray, ids: np.ndarray, n_units: int, duration_s: float, recall: float,
                   precision: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Keep each true spike with probability ``recall``; add false positives so that kept / (kept + fp) = precision.

    False positives get uniform times over the session and uniform unit ids (an unrealistically unstructured
    error model; it is the conservative choice for a decoder that uses ids).
    """
    keep = rng.random(times_s.size) < recall
    kept_t, kept_i = times_s[keep], ids[keep]
    n_fp = int(round(kept_t.size * (1.0 - precision) / precision)) if precision > 0 and np.isfinite(precision) else 0
    fp_t = rng.uniform(0.0, duration_s, n_fp)
    fp_i = rng.integers(0, n_units, n_fp)
    t = np.concatenate([kept_t, fp_t])
    i = np.concatenate([kept_i.astype(np.int64), fp_i.astype(np.int64)])
    order = np.argsort(t, kind="stable")
    info = {"n_true": int(times_s.size), "n_kept": int(kept_t.size), "n_false_positive": n_fp,
            "recall_applied": float(recall), "precision_applied": float(precision)}
    return t[order], i[order], info


def _recall(detected: np.ndarray, sel: np.ndarray) -> float:
    return float(np.count_nonzero(sel & detected) / np.count_nonzero(sel)) if np.any(sel) else float("nan")


# ------------------------------------------------------------------------------------- alternative merge
def detect_nms(trace_uv: np.ndarray, xyz_um: np.ndarray, fs: float) -> Detections:
    """Experiment only: the frozen real_v2 pipeline with merge='nms', suppressing only within 0.5 ms AND 100 um.

    The frozen detector is not modified; this reuses its stages with one config field replaced.
    """
    cfg = load_frozen_v2().replace(merge="nms", merge_radius_um=MERGE_NMS_RADIUS_UM)
    x = np.asarray(trace_uv, dtype=np.float64)
    xyz = np.asarray(xyz_um, dtype=np.float64)[:, :3]
    n_ch = x.shape[1]
    samples, channels, scores, banks_of = [], [], [], []
    banks = [np.arange(s, min(s + 32, n_ch)) for s in range(0, n_ch, 32)]
    for b, cols in enumerate(banks):
        sub = x[:, cols]
        local = np.flatnonzero(_active_channels(sub))
        if local.size == 0:
            continue
        events = run_detector(sub[:, local], cfg, coordinates_um=xyz[cols][local])["events"]
        if not events:
            continue
        c_idx = np.array([e.channel for e in events], dtype=np.int64)
        samples.append(np.array([e.sample for e in events], dtype=np.int64))
        channels.append(cols[local][c_idx])
        scores.append(np.array([e.normalized_amplitude for e in events], dtype=np.float64))
        banks_of.append(np.full(len(events), b, dtype=np.int64))
    if samples:
        s_all, c_all = np.concatenate(samples), np.concatenate(channels).astype(np.int64)
        v_all, b_all = np.concatenate(scores), np.concatenate(banks_of)
        if len(banks) > 1:
            keep = _dedupe_cross_bank(s_all, c_all, v_all, b_all, xyz, fs)
            s_all, c_all, v_all = s_all[keep], c_all[keep], v_all[keep]
    else:
        s_all = c_all = np.empty(0, dtype=np.int64)
        v_all = np.empty(0, dtype=np.float64)
    order = np.lexsort((c_all, s_all))
    return Detections(sample=s_all[order], channel=c_all[order].astype(np.int32), score_sigma=v_all[order],
                      detector="real_v2_nms_experiment",
                      note="experiment: frozen real_v2 with merge=nms, radius 100 um; not the frozen detector")


# ------------------------------------------------------------------------------------------ run kinds
def _missed_analysis(session: Any, found: Detections, matching: Any, truth_snr: np.ndarray,
                     overlapped: np.ndarray, fs: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    detected = matching.truth_to_det >= 0
    sites = session.placement.array.xyz_um()
    win = int(round(OVERLAP_WINDOW_MS * fs / 1000.0))
    high = truth_snr >= HIGH_SNR
    missed = np.flatnonzero(high & ~detected)
    in_window, matched_other, near = [], [], []
    rows: list[dict[str, Any]] = []
    for j in missed:
        t = int(matching.truth_sample[j])
        lo = int(np.searchsorted(found.sample, t - win, side="left"))
        hi = int(np.searchsorted(found.sample, t + win, side="right"))
        has = hi > lo
        other = bool(np.any(matching.det_to_truth[lo:hi] >= 0)) if has else False
        close = bool(has and np.any(np.linalg.norm(sites[found.channel[lo:hi]] - sites[matching.truth_channel[j]],
                                                   axis=1) <= OVERLAP_RADIUS_UM))
        in_window.append(has)
        matched_other.append(other)
        near.append(close)
        rows.append({"time_s": float(matching.truth_sample[j] / fs),
                     "neuron": int(session.spikes.neuron_id[j]),
                     "snr": float(truth_snr[j]), "overlapped": bool(overlapped[j]),
                     "detection_in_merge_window": has, "window_detection_matched_to_other_truth": other,
                     "detection_in_window_within_100um": close,
                     "closest_site_status": int(session.channels.status[matching.truth_channel[j]])})
    n_high = int(np.count_nonzero(high))
    n_missed = int(missed.size)
    summary = {
        "n_truth_snr_ge_7": n_high, "n_missed_snr_ge_7": n_missed,
        "share_missed_with_detection_in_merge_window": float(np.mean(in_window)) if n_missed else float("nan"),
        "share_missed_with_window_detection_matched_to_other": float(np.mean(matched_other)) if n_missed
        else float("nan"),
        "share_missed_with_window_detection_within_100um": float(np.mean(near)) if n_missed else float("nan"),
        "share_missed_overlapped": float(np.mean(overlapped[missed])) if n_missed else float("nan"),
        "recall_snr_ge_7_overlapped": _recall(detected, high & overlapped),
        "recall_snr_ge_7_isolated": _recall(detected, high & ~overlapped),
    }
    return summary, rows[:30]


def run_full(job: Job) -> dict[str, Any]:
    cfg = job.config()
    session = generate_session(cfg, job.seed)
    fs = session.sample_rate_hz
    n_ch = session.placement.array.n_channels
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    trace = observed_trace(session)
    positions = spike_positions_um(session)
    found, matching, metrics = run_detection(session, trace, "real_v2", positions)
    timings["detect"] = time.perf_counter() - t0

    truth_snr = neuron_snr(session)[session.spikes.neuron_id] * session.spikes.amplitude_scale
    detected = matching.truth_to_det >= 0
    overlapped = overlap_mask(session.spikes.sample, positions, fs)
    duration = cfg.duration_s
    det_block = dict(metrics)
    det_block.update({
        "chance_f1": metrics["chance"]["f1_mean"],
        "recall_snr_ge_5": _recall(detected, truth_snr >= MID_SNR),
        "recall_snr_ge_7": _recall(detected, truth_snr >= HIGH_SNR),
        "recall_overlapped": _recall(detected, overlapped),
        "recall_isolated": _recall(detected, ~overlapped),
        "overlap_fraction": float(np.mean(overlapped)) if overlapped.size else float("nan"),
        "fp_per_s_per_channel": metrics["counts"]["false_positive"] / (duration * n_ch),
    })
    merge_summary, missed_rows = _missed_analysis(session, found, matching, truth_snr, overlapped, fs)

    t1 = time.perf_counter()
    nms = detect_nms(trace, session.placement.array.xyz_um(), fs)
    closest = matching.truth_channel
    nms_match = match_detections(nms, session.spikes.sample, positions, closest, session.placement.array.xyz_um(),
                                 fs, n_samples=session.n_samples)
    nms_metrics = detection_metrics(nms_match, truth_snr)
    merge_experiment = {"rule": "merge=nms, suppress within 0.5 ms and 100 um (experiment)",
                        "precision": nms_metrics["precision"], "recall": nms_metrics["recall"],
                        "f1": nms_metrics["f1"], "n_detections": nms_metrics["counts"]["n_detections"],
                        "recall_snr_ge_5": _recall(nms_match.truth_to_det >= 0, truth_snr >= MID_SNR),
                        "recall_snr_ge_7": _recall(nms_match.truth_to_det >= 0, truth_snr >= HIGH_SNR),
                        "seconds": time.perf_counter() - t1}

    result: dict[str, Any] = {
        "kind": "full", "key": job.key, "factor": job.factor, "label": job.label, "seed": job.seed,
        "updates": job.updates, "duration_s": duration, "priors": session.provenance["priors"]["name"],
        "priors_status": session.provenance["priors"]["status"],
        "config_digest": cfg.digest(), "trajectory": session.placement.trajectory,
        "detection": det_block, "missed_analysis": merge_summary, "missed_snr_ge_7": missed_rows,
        "merge_experiment": merge_experiment,
        "spikes": {"n_spikes": int(len(session.spikes)), "n_neurons": int(len(session.neurons)),
                   "rate_hz_per_neuron": float(len(session.spikes) / (len(session.neurons) * duration))
                   if len(session.neurons) else float("nan")},
    }
    if job.kind == "full":
        t2 = time.perf_counter()
        result["localization"] = _localize(session, trace, found, matching, positions)
        timings["localize"] = time.perf_counter() - t2
    result["seconds"] = {k: round(v, 3) for k, v in timings.items()}
    return jsonable(result)


def _localize(session: Any, trace: np.ndarray, found: Detections, matching: Any, positions: np.ndarray) -> dict:
    """Same construction as evaluate_session, reusing the detection already made."""
    truth = np.full((len(found), 3), np.nan)
    neuron = np.full(len(found), -1, dtype=np.int64)
    hit = matching.det_to_truth >= 0
    truth[hit] = positions[matching.det_to_truth[hit]]
    neuron[hit] = session.spikes.neuron_id[matching.det_to_truth[hit]]
    return localization_report(trace, found, truth, session.placement.array.xyz_um(), session.sample_rate_hz,
                               ("amplitude", "weighted_scan", PEAK_CHANNEL_METHOD), max_events=MAX_EVENTS,
                               truth_sample=session.spikes.sample, truth_xyz_all_um=positions, neuron_ids=neuron)


def run_spikefree(job: Job) -> dict[str, Any]:
    cfg = job.config()
    session = generate_session(cfg, job.seed)
    rec = Recorder(session)
    n = session.n_samples
    t0 = time.perf_counter()
    volts = rec.render(0, n, components=SPIKE_FREE, dtype=np.float64)
    if cfg.recording.adc:
        lsb = cfg.recording.adc_lsb_uv
        lo_code, hi_code = -(1 << (cfg.recording.adc_bits - 1)), (1 << (cfg.recording.adc_bits - 1)) - 1
        volts = np.clip(round_half_away_from_zero(volts / lsb), lo_code, hi_code) * lsb
    found = detect(volts, session.placement.array.xyz_um(), session.sample_rate_hz, "real_v2")
    n_ch = session.placement.array.n_channels
    status = session.channels.status
    result = {
        "kind": "spikefree", "key": job.key, "factor": job.factor, "label": job.label, "seed": job.seed,
        "updates": job.updates, "n_detections": len(found),
        "fp_per_s_per_channel": len(found) / (cfg.duration_s * n_ch),
        "on_dead_channels": int(np.count_nonzero(status[found.channel] == CHANNEL_DEAD)) if len(found) else 0,
        "n_hash_units": int(len(session.hash_units.sample)),
        "noise_uv_median": float(np.median(session.channels.noise_uv)),
        "seconds": round(time.perf_counter() - t0, 3),
    }
    return jsonable(result)


def run_decode(job: Job, precision: float, recall: float) -> dict[str, Any]:
    cfg = job.config()
    session = generate_session(cfg, job.seed)
    times = session.spikes.times_s
    ids = session.spikes.neuron_id
    n_units = len(session.neurons)
    t0 = time.perf_counter()
    true_report = decode_report(times, ids, n_units, session.behavior)
    rng = SeedTree(job.seed).rng("spikes", "stress", "degrade", job.factor, slug(job.label))
    d_times, d_ids, info = degrade_spikes(times, ids, n_units, cfg.duration_s, recall, precision, rng)
    degraded_report = decode_report(d_times, d_ids, n_units, session.behavior)
    result = {
        "kind": "decode", "key": job.key, "factor": job.factor, "label": job.label, "seed": job.seed,
        "updates": job.updates, "duration_s": cfg.duration_s, "n_units": n_units,
        "n_spikes": int(times.size), "true": true_report, "degraded": degraded_report, "degrade": info,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    return jsonable(result)


# ------------------------------------------------------------------------------------------- cache
def cache_dir(priors: str) -> Path:
    return CACHE_ROOT / load_priors(priors).digest / code_digest()


def cache_file(job: Job) -> Path:
    return cache_dir(job.priors) / f"{job.kind}_{job.config().digest()}_s{job.seed}.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True))
    os.replace(tmp, path)


def load_cached(job: Job) -> dict[str, Any] | None:
    path = cache_file(job)
    return json.loads(path.read_text()) if path.exists() else None


def detection_pr(job: Job) -> tuple[float, float]:
    """Precision and recall of the 6 s detector run for the same condition and seed (used by degraded decoding)."""
    base = Job("full", job.factor, job.label, job.updates, job.seed, BASE_DURATION_S, job.priors)
    hit = load_cached(base) or load_cached(Job("detect", job.factor, job.label, job.updates, job.seed,
                                               BASE_DURATION_S, job.priors))
    if hit is None:
        raise RuntimeError(f"no detection run for {job.key}; run phase A first")
    det = hit["detection"]
    return float(det["precision"]), float(det["recall"])


def run_job(job: Job) -> dict[str, Any]:
    if job.kind in ("full", "detect"):
        return run_full(Job("full", job.factor, job.label, job.updates, job.seed, job.duration_s, job.priors)) \
            if job.kind == "full" else _detect_only(job)
    if job.kind == "spikefree":
        return run_spikefree(job)
    if job.kind == "decode":
        precision, recall = detection_pr(job)
        return run_decode(job, precision, recall)
    raise ValueError(f"unknown kind {job.kind}")


def _detect_only(job: Job) -> dict[str, Any]:
    """Detection metrics without localization (used where only the detector is needed)."""
    full = run_full(Job("full", job.factor, job.label, job.updates, job.seed, job.duration_s, job.priors))
    full.pop("localization", None)
    full["kind"] = "detect"
    full["key"] = job.key
    return full


def _run_job_worker(job: Job) -> tuple[Job, dict[str, Any]]:
    return job, run_job(job)


def execute(jobs: list[Job], workers: int = WORKERS, log=print) -> int:
    """Run every job whose cache file is missing. Returns the number of runs computed."""
    seen: set[str] = set()
    pending: list[Job] = []
    for job in jobs:
        path = cache_file(job)
        if path.name in seen or path.exists():
            continue
        seen.add(path.name)
        pending.append(job)
    log(f"{len(jobs)} jobs, {len(pending)} to compute, {len(jobs) - len(pending)} cached")
    if not pending:
        return 0
    done = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_run_job_worker, job) for job in pending]
        for fut in as_completed(futures):
            job, result = fut.result()
            _write_json(cache_file(job), result)
            done += 1
            if done % 20 == 0 or done == len(pending):
                log(f"  {done}/{len(pending)} computed ({job.kind} {job.factor}/{slug(job.label)} s{job.seed})")
    return done


# --------------------------------------------------------------------------------------- failure harvest
def _event_facts(session: Any, matching: Any, positions: np.ndarray, truth_snr: np.ndarray,
                 overlapped: np.ndarray, idx: int) -> dict[str, Any]:
    j = int(matching.det_to_truth[idx])
    return {"truth_index": j, "snr": float(truth_snr[j]), "overlapped": bool(overlapped[j]),
            "closest_site_status": int(session.channels.status[matching.truth_channel[j]]),
            "drift_um_at_spike": float(drift_at(session.drift, matching.truth_sample[j] / session.sample_rate_hz,
                                                positions[j, 1]))}


def _localizer_events(job: Job, method: str, top: int = 3) -> list[dict[str, Any]]:
    """Per-event errors of one localizer (baseline subtracted) on the same events localization_report uses."""
    cfg = job.config()
    session = generate_session(cfg, job.seed)
    fs = session.sample_rate_hz
    trace = observed_trace(session)
    positions = spike_positions_um(session)
    found, matching, _ = run_detection(session, trace, "real_v2", positions)
    truth_snr = neuron_snr(session)[session.spikes.neuron_id] * session.spikes.amplitude_scale
    overlapped = overlap_mask(session.spikes.sample, positions, fs)
    valid = np.flatnonzero(matching.det_to_truth >= 0)
    chosen = valid[_subsample(valid.size, MAX_EVENTS, 0)]
    sites = session.placement.array.xyz_um()
    est = localize_events(trace, found.sample[chosen], found.channel[chosen].astype(np.int64), sites, fs,
                          method=method, baseline=True)
    truth = positions[matching.det_to_truth[chosen]]
    err = np.linalg.norm(est - truth, axis=1)
    err[~np.all(np.isfinite(est), axis=1)] = -1.0
    rows = []
    for k in np.argsort(-err, kind="stable")[:top]:
        if err[k] < 0:
            break
        i = int(chosen[k])
        facts = _event_facts(session, matching, positions, truth_snr, overlapped, i)
        rows.append({"time_s": float(found.sample[i] / fs),
                     "neuron": int(session.spikes.neuron_id[matching.det_to_truth[i]]),
                     "error_um": float(err[k]), "estimate_xyz_um": est[k].tolist(),
                     "truth_xyz_um": truth[k].tolist(), **facts})
    return rows


def harvest_failures(priors: str, log=print) -> dict[str, Any]:
    """Three concrete failing events per subsystem, from the most-affected condition in the cache."""
    ps = load_priors(priors)
    jobs = plan(ps)
    full = [(j, load_cached(j)) for j in jobs if j.kind == "full"]
    full = [(j, r) for j, r in full if r is not None]
    out: dict[str, Any] = {"priors": ps.name, "priors_status": ps.status, "code_digest": code_digest(),
                           "failures": []}
    rows = out["failures"]

    # Detector: lowest recall at SNR >= 7 among non-baseline conditions with at least one such miss.
    cond = [(r["detection"]["recall_snr_ge_7"], j) for j, r in full
            if j.factor != "baseline" and r["missed_analysis"]["n_missed_snr_ge_7"] > 0
            and np.isfinite(r["detection"]["recall_snr_ge_7"])]
    if cond:
        _, worst = min(cond, key=lambda c: (c[0], c[1].key))
        misses = []
        for j, r in full:
            if j.factor == worst.factor and j.label == worst.label:
                misses += [dict(m, seed=j.seed, job=j) for m in r["missed_snr_ge_7"]]
        misses.sort(key=lambda m: (-(m["overlapped"] or m["detection_in_merge_window"]), m["seed"], m["time_s"]))
        for m in misses[:3]:
            rows.append(_detector_failure(m, worst))
    # Localizers: the condition with the largest median axial-error ratio to the baseline of the same seed.
    base = {r["seed"]: r for j, r in full if j.factor == "baseline"}
    for method in ("amplitude", "weighted_scan"):
        ratios: dict[str, list[tuple[float, Job]]] = {}
        for j, r in full:
            if j.factor == "baseline" or j.seed not in base:
                continue
            a = r["localization"]["methods"][method]["baseline_on"]["real"]["median_axial_error_um"]
            b = base[j.seed]["localization"]["methods"][method]["baseline_on"]["real"]["median_axial_error_um"]
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                ratios.setdefault(f"{j.factor}:{slug(j.label)}", []).append((a / b, j))
        if not ratios:
            continue
        worst_key = max(ratios, key=lambda k: (np.median([v for v, _ in ratios[k]]), k))
        seed_ratio, worst_job = max(ratios[worst_key], key=lambda v: (v[0], v[1].seed))
        log(f"harvest localizer {method}: worst {worst_key} seed {worst_job.seed} ratio {seed_ratio:.2f}")
        for ev in _localizer_events(worst_job, method):
            rows.append({"subsystem": f"localizer:{method}", "seed": worst_job.seed, "factor": worst_job.factor,
                         "label": worst_job.label, "updates": worst_job.updates, "time_s": ev["time_s"],
                         "neuron": ev["neuron"], "error": f"3-D error {ev['error_um']:.1f} um",
                         "facts": {k: ev[k] for k in ("snr", "overlapped", "closest_site_status",
                                                      "drift_um_at_spike")},
                         "cause": _localizer_cause(ev), "repro": _repro_cmd(priors, worst_job, "full")})
    # Decoder: largest paired drop of speed R^2 from the seed's baseline (true spike trains).
    dec = []
    dec_base = {}
    for j in jobs:
        if j.kind != "decode":
            continue
        r = load_cached(j)
        if r is None:
            continue
        if not j.updates:  # every factor's baseline level is the same configuration
            dec_base.setdefault(j.seed, _speed_r2(r["true"]))
        dec.append((j, r))
    for j, r in dec:
        if j.seed not in dec_base or dec_base[j.seed] is None:
            continue
        level = _speed_r2(r["true"])
        if level is None or not np.isfinite(level):
            continue
        r["_drop"] = float(dec_base[j.seed] - level)
    ranked = sorted((r for _, r in dec if "_drop" in r), key=lambda r: (-r["_drop"], r["key"]))
    for r in ranked[:3]:
        rows.append({"subsystem": "decoder:movement_speed", "seed": r["seed"], "factor": r["factor"],
                     "label": r["label"], "updates": r["updates"], "time_s": None, "neuron": None,
                     "error": f"speed R2 {_speed_r2(r['true']):.3f} (drop {r['_drop']:.3f})",
                     "facts": {"n_units": r["n_units"], "n_spikes": r["n_spikes"],
                               "degraded_speed_r2": _speed_r2(r["degraded"]),
                               "degrade": r["degrade"]},
                     "cause": ("session-level metric: time and neuron not applicable; fewer units or weaker "
                               "movement tuning lower the count-based regression"),
                     "repro": _repro_cmd(priors, Job("decode", r["factor"], r["label"], r["updates"], r["seed"],
                                                     DECODE_DURATION_S, priors), "decode")})
    path = cache_dir(priors) / "failures.json"
    _write_json(path, out)
    log(f"wrote {path}")
    return out


def _speed_r2(decode_section: dict[str, Any]) -> float | None:
    movement = decode_section.get("movement", {})
    value = movement.get("r2_speed") if movement.get("available", True) else None
    return None if value is None else float(value)


def _detector_failure(m: dict[str, Any], job: Job) -> dict[str, Any]:
    if m["window_detection_matched_to_other_truth"]:
        cause = "suppressed by the 0.5 ms global merge: a detection in the window is matched to another true spike"
    elif m["detection_in_merge_window"]:
        cause = "a detection lies within 0.5 ms on another channel and the global merge kept only that one"
    elif m["overlapped"]:
        cause = "true spike within 0.5 ms and 100 um of another spike; no detection in the window"
    elif m["closest_site_status"] != 0:
        cause = "closest site is dead or noisy"
    else:
        cause = "no overlap or merge evidence in the measured facts; cause not identified"
    return {"subsystem": "detector:real_v2", "seed": m["seed"], "factor": job.factor, "label": job.label,
            "updates": job.updates, "time_s": m["time_s"], "neuron": m["neuron"],
            "error": f"missed truth spike at SNR {m['snr']:.1f}",
            "facts": {k: m[k] for k in ("snr", "overlapped", "detection_in_merge_window",
                                        "window_detection_matched_to_other_truth", "closest_site_status")},
            "cause": cause, "repro": _repro_cmd(job.priors, Job("full", job.factor, job.label, job.updates,
                                                                m["seed"], BASE_DURATION_S, job.priors), "full")}


def _localizer_cause(ev: dict[str, Any]) -> str:
    if ev["overlapped"]:
        return "overlap: another true spike within 0.5 ms and 100 um shares the window"
    if ev["snr"] < 5:
        return "low SNR (< 5 sigma): trough barely above noise on the peak channels"
    if ev["closest_site_status"] != 0:
        return "closest site is dead or noisy"
    return f"no overlap or low-SNR evidence; drift at spike {ev['drift_um_at_spike']:.1f} um"


def _repro_cmd(priors: str, job: Job, kind: str) -> str:
    return (f".venv/bin/python -m simfactory.stress.sweep --priors {priors} --kind {kind} "
            f"--repro {job.factor}:{slug(job.label)} --seed {job.seed}")


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priors", default="placeholder")
    parser.add_argument("--factors", default="", help="comma list; empty = all factors")
    parser.add_argument("--phase", choices=("A", "B", "all"), default="all",
                        help="A: full/detect/spikefree; B: decoder (needs A)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--harvest", action="store_true", help="only write failures.json from the cache")
    parser.add_argument("--repro", default="", help="factor:slug of one condition; runs it uncached and prints it")
    parser.add_argument("--kind", default="full", choices=("full", "decode"))
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    args = parser.parse_args(argv)
    priors = load_priors(args.priors)
    only = {f for f in args.factors.split(",") if f} or None

    if args.repro:
        matches = [j for j in plan(priors) if f"{j.factor}:{slug(j.label)}" == args.repro and j.seed == args.seed
                   and j.kind == args.kind]
        if not matches:
            print(f"no job {args.repro} seed {args.seed} kind {args.kind}", file=sys.stderr)
            return 2
        job = matches[0]
        result = run_job(job)
        print(json.dumps(result, indent=1))
        return 0

    jobs = plan(priors, only)
    if args.plan_only:
        print(f"{len(jobs)} jobs; code digest {code_digest()}; cache {cache_dir(priors.name)}")
        return 0
    if args.harvest:
        harvest_failures(args.priors)
        return 0
    started = time.perf_counter()
    if args.phase in ("A", "all"):
        execute([j for j in jobs if j.kind != "decode"], args.workers)
    if args.phase in ("B", "all"):
        execute([j for j in jobs if j.kind == "decode"], args.workers)
    if args.phase == "all" and only is None:
        harvest_failures(args.priors)
    print(f"done in {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
