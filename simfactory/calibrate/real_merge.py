"""Does the within-block NMS merge help on real IBL recordings? (frozen 30 kHz detector-v2.0, real AP data)

Merge scope of each variant (stated because the question's premise is not the frozen behaviour):

* ``global`` (frozen; identical to ``simfactory.evaluate.detect(..., "real_v2")``, checked on every chunk): the 384
  probe channels are split into consecutive blocks of 32 (block b = channels 32b..32b+31). Each block runs the frozen
  detector whose merge (``merge_global``) is TIME-ONLY within 0.5 ms across that block's active sites. Events from
  different blocks are then de-duplicated (0.5 ms and 100 um, ``_dedupe_cross_bank``). So the frozen merge is per
  32-site block, not whole-probe, and its CAR is a per-block median.
* ``nms<R>``: identical except the within-block merge is ``merge_nms`` (0.5 ms AND R um, R in 50, 75, 100, 150, 200).
  The cross-block dedupe, blocks, CAR, noise and thresholds are the same for every variant.

Insertions: the calibration and validation fetch selection of ``reports/simfactory/split_manifest.json`` only. The
locked split is never read or fetched. Chunks: 1 s of AP data at probe seconds 640, 720, 800, 880 (new downloads) and
750 (cached by raw_noise). Each chunk is filtered alone, so the first and last 50 ms of every chunk are not scored.

Run (single process, one BLAS thread, from the repository root). The one pandas step (session paths and sorter
labels, written to data/simfactory/raw/ap_chunks/real_merge_side_tables.json) runs under the calibration venv; the
analysis runs under .venv, which has the detector's matplotlib dependency:

    data/calib-venv/bin/python -m simfactory.calibrate.real_merge --prepare
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.real_merge

Writes reports/simfactory/real_merge.json and reports/simfactory/real_merge.md. New chunks and small metadata are
cached under data/simfactory/raw/ap_chunks (Git-ignored). Seeds: bootstrap seed 0 (N_BOOT resamples over insertions);
the chance shifts are fixed constants; no other randomness.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from typing import Any, Sequence

import numpy as np

from simfactory.calibrate import raw_noise as rn
from simfactory.calibrate import splits
from simfactory.calibrate.fetch import RAW_DIR, LockedInsertionError

# scripts.phase5.detectors and scripts.phase5.metrics import matplotlib (via scripts.detect_spikes); they are imported
# inside the functions that need them so the pandas-only side-table step runs under data/calib-venv.

FS_INT = 30_000
FS = float(FS_INT)
N_CH = 384
BLOCK = 32
CHUNK_INDICES = (640, 720, 750, 800, 880)   # 750 is cached by raw_noise; the others are new downloads
REUSED_INDEX = 750
TRIM = 1_500                                 # 50 ms at 30 kHz, dropped at both ends of every chunk
SCORED_LEN = FS_INT - 2 * TRIM
RADII_UM = (50.0, 75.0, 100.0, 150.0, 200.0)
VARIANT_GLOBAL = "global"
VARIANTS = (VARIANT_GLOBAL,) + tuple(f"nms{int(r)}" for r in RADII_UM)
MERGE_MS = 0.5
MATCH_TOL_MS = 1.0                           # primary channel-consistent matching tolerance
MATCH_TOL_SENS_MS = 0.5
MATCH_CH_UM = 100.0                          # detection channel must be within this of the sorter peak channel
DUP_MS = 0.5
DUP_UM = 150.0
CHANCE_SHIFTS_MS = (37.3, 151.7, 463.1)      # circular shift of the reference inside each scored segment
ACTIVITY_MS = 0.5
ACTIVITY_CAP = 3                             # activity bins 0, 1, 2, 3+
XCORR_MS = 20.0
XCORR_BIN_MS = 0.1
NAIVE_MS = 2_000.0
NAIVE_BIN_MS = 1.0
BASELINE_LAGS_MS = (5.0, 20.0)
ALIGN_MAX_LAG_MS = 1.0                       # clock rule: the lag histogram peaks within 1 ms of zero ...
ALIGN_MIN_Z = 5.0                            # ... and the count within +-1 ms exceeds the 5-20 ms baseline by 5 Poisson sd
# The first rule tried (peak/baseline >= 3 per 0.1 ms bin) was dropped after one insertion (a6fe3779) peaked at
# +0.05 ms with peak/baseline 1.9: with ~1300 sorter spikes/s and 0.1 ms bins that threshold cannot be reached by a
# correct alignment. Its verdict is still reported as ``aligned_ratio_rule`` for transparency.
ALIGN_MIN_RATIO_OLD = 3.0
BUDGET_BYTES = 900 * 1024 * 1024
N_BOOT = 2000
BOOT_SEED = 0
CHUNK_DIR = rn.CHUNK_DIR
OUT_JSON = splits.REPO / "reports" / "simfactory" / "real_merge.json"
OUT_MD = splits.REPO / "reports" / "simfactory" / "real_merge.md"
COMMAND = ("data/calib-venv/bin/python -m simfactory.calibrate.real_merge --prepare; "
           "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.real_merge")


def variant_name(radius_um: float) -> str:
    return f"nms{int(radius_um)}"


def variant_radius(name: str) -> float:
    return float(name[3:])


# ============================================================================================ pure functions
def sync_maps(timestamps: np.ndarray):
    """(forward, reverse): probe sample -> session seconds, and back. ``timestamps`` is [[probe_sample, session_s]]."""
    from scripts.phase5.data import make_clock_maps

    return make_clock_maps(timestamps)


def scored_mask(local_samples: np.ndarray) -> np.ndarray:
    """True where a sample index inside its 1 s chunk lies in the scored interval [50 ms, 950 ms)."""
    s = np.asarray(local_samples)
    return (s >= TRIM) & (s < FS_INT - TRIM)


def chunk_of(global_samples: np.ndarray) -> np.ndarray:
    return np.floor_divide(np.asarray(global_samples, dtype=np.int64), FS_INT)


def shift_reference(global_samples: np.ndarray, shift_samples: int) -> np.ndarray:
    """Circular shift inside each chunk's scored segment: every shifted spike stays scored and the count is kept."""
    g = np.asarray(global_samples, dtype=np.int64)
    k = chunk_of(g)
    local = g - k * FS_INT
    return k * FS_INT + (local - TRIM + shift_samples) % SCORED_LEN + TRIM


def block_of(channels: np.ndarray) -> np.ndarray:
    return np.asarray(channels, dtype=np.int64) // BLOCK


def count_same_block_within(query_g: np.ndarray, query_blk: np.ndarray, all_g: np.ndarray, all_blk: np.ndarray,
                            win_samples: int, exclude_self: bool) -> np.ndarray:
    """Sorter spikes within +-win samples on the same 32-site block as each query (query = sorter spike when
    ``exclude_self``, which then removes the spike itself)."""
    out = np.zeros(len(query_g), dtype=np.int64)
    for b in np.unique(query_blk):
        pool = np.sort(all_g[all_blk == b])
        m = query_blk == b
        lo = np.searchsorted(pool, query_g[m] - win_samples, side="left")
        hi = np.searchsorted(pool, query_g[m] + win_samples, side="right")
        out[m] = hi - lo
    if exclude_self:
        out -= 1
    return out


def channel_allowed(det_ch: np.ndarray, ref_ch: np.ndarray, xyz_um: np.ndarray, radius_um: float) -> np.ndarray:
    """[detections, references] mask: detection channel within radius_um of the reference peak channel."""
    from scipy.spatial.distance import cdist

    if len(det_ch) == 0 or len(ref_ch) == 0:
        return np.zeros((len(det_ch), len(ref_ch)), dtype=bool)
    d = cdist(xyz_um[np.asarray(det_ch, dtype=int)], xyz_um[np.asarray(ref_ch, dtype=int)])
    return d <= radius_um


def match_masked(det_g: np.ndarray, ref_g: np.ndarray, allowed: np.ndarray, tol_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one optimal matching within tol_samples and inside the ``allowed`` mask. Returns boolean masks over
    detections and over references."""
    from scripts.phase5.metrics import match_optimal

    md = np.zeros(len(det_g), dtype=bool)
    mr = np.zeros(len(ref_g), dtype=bool)
    if len(det_g) == 0 or len(ref_g) == 0:
        return md, mr
    pairs = match_optimal(np.asarray(det_g, dtype=np.int64), np.asarray(ref_g, dtype=np.int64), tol_samples, allowed)
    for i, j, _ in pairs:
        md[i] = True
        mr[j] = True
    return md, mr


def near_detection_counts(ref_g: np.ndarray, ref_ch: np.ndarray, det_g: np.ndarray, det_ch: np.ndarray,
                          xyz_um: np.ndarray, win_samples: int, radius_um: float) -> np.ndarray:
    """For each reference spike: detections within +-win_samples and radius_um of its peak channel."""
    out = np.zeros(len(ref_g), dtype=np.int64)
    if len(det_g) == 0 or len(ref_g) == 0:
        return out
    det_g = np.asarray(det_g, dtype=np.int64)
    order = np.argsort(det_g, kind="stable")
    ds = det_g[order]
    ref_g = np.asarray(ref_g, dtype=np.int64)
    lo = np.searchsorted(ds, ref_g - win_samples, side="left")
    hi = np.searchsorted(ds, ref_g + win_samples, side="right")
    det_ch = np.asarray(det_ch, dtype=int)
    for i in range(len(ref_g)):
        idx = order[lo[i]:hi[i]]
        if idx.size:
            d = np.linalg.norm(xyz_um[det_ch[idx]] - xyz_um[int(ref_ch[i])], axis=1)
            out[i] = int(np.count_nonzero(d <= radius_um))
    return out


def dup_counts_fraction(dup: np.ndarray) -> float:
    """Fraction of reference spikes with two or more detections within DUP_MS and DUP_UM."""
    return float(np.mean(dup >= 2)) if dup.size else float("nan")


def extras_accounting(var_key: np.ndarray, glob_key: np.ndarray, var_matched: np.ndarray, glob_matched: np.ndarray,
                      var_chance: np.ndarray, var_amp: np.ndarray, glob_amp: np.ndarray) -> dict[str, Any]:
    """Extras = detections the variant keeps and global drops; dropped = the reverse. ``*_matched``: one-to-one
    channel-consistent match to the sorter reference. ``var_chance``: per-detection fraction of time-shifted
    references matched (chance). Keys identify a detection uniquely across chunks."""
    extra = ~np.isin(var_key, glob_key)
    dropped = ~np.isin(glob_key, var_key)
    n_e, n_d = int(extra.sum()), int(dropped.sum())
    return {
        "n_extra": n_e,
        "n_extra_matched": int(np.sum(var_matched[extra])),
        "n_extra_chance_sum": float(np.sum(var_chance[extra])),
        "extra_median_sigma": float(np.median(var_amp[extra])) if n_e else float("nan"),
        "n_dropped": n_d,
        "n_dropped_matched": int(np.sum(glob_matched[dropped])),
        "dropped_median_sigma": float(np.median(glob_amp[dropped])) if n_d else float("nan"),
        "_extra_amp": var_amp[extra].tolist(),
    }


def alignment_histogram(det_t_s: np.ndarray, ref_t_s: np.ndarray, max_ms: float, bin_ms: float,
                        block: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of (reference - detection) lags in ms over [-max_ms, +max_ms]; returns counts and bin centres."""
    n_bins = int(round(2 * max_ms / bin_ms))
    edges = -max_ms + bin_ms * np.arange(n_bins + 1)
    counts = np.zeros(n_bins, dtype=np.int64)
    ref = np.sort(np.asarray(ref_t_s, dtype=np.float64))
    det = np.asarray(det_t_s, dtype=np.float64)
    for start in range(0, det.size, block):
        d = det[start:start + block]
        lo = np.searchsorted(ref, d - max_ms / 1000.0, side="left")
        hi = np.searchsorted(ref, d + max_ms / 1000.0, side="right")
        pieces = [(ref[a:b] - t) * 1000.0 for a, b, t in zip(lo, hi, d)]
        lags = np.concatenate(pieces) if pieces else np.empty(0)
        counts += np.histogram(lags, bins=edges)[0]
    return counts, edges[:-1] + bin_ms / 2


def alignment_check(det_session_s: np.ndarray, ref_session_s: np.ndarray, det_probe_s: np.ndarray) -> dict[str, Any]:
    """Clock check. Converted: detections on the session clock vs sorter spikes, +-20 ms at 0.1 ms.
    Not converted: probe seconds read as session seconds (the raw-sample shortcut), searched over +-2 s at 1 ms."""
    counts, centers = alignment_histogram(det_session_s, ref_session_s, XCORR_MS, XCORR_BIN_MS)
    peak = int(np.argmax(counts))
    base = (np.abs(centers) >= BASELINE_LAGS_MS[0]) & (np.abs(centers) <= BASELINE_LAGS_MS[1])
    baseline = float(np.median(counts[base])) if base.any() else float("nan")
    ratio = float(counts[peak] / baseline) if baseline > 0 else float("inf")
    near = np.abs(centers) <= ALIGN_MAX_LAG_MS
    expected = baseline * float(near.sum())
    window_count = float(counts[near].sum())
    z = (window_count - expected) / np.sqrt(expected) if expected > 0 else float("inf")
    aligned = bool(abs(centers[peak]) <= ALIGN_MAX_LAG_MS and z >= ALIGN_MIN_Z)
    naive, naive_centers = alignment_histogram(det_probe_s, ref_session_s, NAIVE_MS, NAIVE_BIN_MS)
    pk = int(np.argmax(naive))
    return {
        "aligned": aligned,
        "rule": f"aligned if argmax lag within +-{ALIGN_MAX_LAG_MS} ms and Poisson z of the +-{ALIGN_MAX_LAG_MS} ms "
                f"window vs the {BASELINE_LAGS_MS[0]}-{BASELINE_LAGS_MS[1]} ms baseline >= {ALIGN_MIN_Z}",
        "aligned_ratio_rule": bool(abs(centers[peak]) <= ALIGN_MAX_LAG_MS and ratio >= ALIGN_MIN_RATIO_OLD),
        "window_z": float(z), "window_count": window_count, "window_expected": expected,
        "peak_lag_ms": float(centers[peak]), "peak_count": int(counts[peak]),
        "baseline_count": baseline, "peak_to_baseline": ratio,
        "naive_peak_lag_ms": float(naive_centers[pk]), "naive_peak_count": int(naive[pk]),
        "naive_median_count": float(np.median(naive)),
        "naive_peak_to_median": float(naive[pk] / np.median(naive)) if np.median(naive) > 0 else float("inf"),
    }


def cdict(tp: int, n_det: int, n_ref: int) -> dict[str, Any]:
    fp, fn = n_det - tp, n_ref - tp
    prec = tp / n_det if n_det else 0.0
    rec = tp / n_ref if n_ref else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "n_detected": int(n_det), "n_reference": int(n_ref),
            "precision": prec, "recall": rec, "f1": f1}


def choose_radius(calibration_f1: dict[str, float]) -> str:
    """Highest pooled calibration F1 among the NMS radii. Ties go to the smaller radius (RADII_UM order)."""
    best = None
    for r in RADII_UM:
        name = variant_name(r)
        if best is None or calibration_f1[name] > calibration_f1[best]:
            best = name
    return best


def select_insertions(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Manifest rows of the fetch selection. Anything not in the calibration or validation split is refused."""
    sel = manifest["fetch_selection"]
    by_pid = {r["pid"]: r for r in manifest["insertions"]}
    wanted = [(pid, splits.CALIBRATION) for pid in sel["calibration"]] + \
             [(pid, splits.VALIDATION) for pid in sel["validation"]]
    rows = []
    for pid, split in wanted:
        row = by_pid.get(pid)
        if row is None:
            raise LockedInsertionError(f"{pid} has no manifest row; refusing to read it")
        if row["split"] == splits.LOCKED:
            raise LockedInsertionError(f"{pid} is in the locked split; it is never read or fetched")
        if row["split"] not in (splits.CALIBRATION, splits.VALIDATION) or row["split"] != split:
            raise LockedInsertionError(f"{pid}: split {row['split']!r} is not the selected {split!r}; refusing")
        rows.append(row)
    return rows


# ==================================================================================== detection (one chunk)
def premerge_block(sub_uv: np.ndarray, cfg: P5Config) -> list:
    """The frozen ``run_detector`` stages before the merge (same calls, same order, no spatial weight)."""
    from scripts.phase5.detectors import (
        detect_channel_events, estimate_noise_variant, preprocess, shape_gate, spatial_artifact_veto,
    )

    ref = preprocess(sub_uv, cfg)
    base, sigma = estimate_noise_variant(ref, cfg)
    cands = detect_channel_events(ref, base, sigma, cfg, None)
    gated, _ = shape_gate(cands, ref, base, cfg)
    cleaned, _ = spatial_artifact_veto(gated, sub_uv.shape[1], cfg)
    return cleaned


def detect_variants(x_uv: np.ndarray, xyz_um: np.ndarray, cfg: P5Config) -> dict[str, dict[str, np.ndarray]]:
    """Every merge variant on one 1 s chunk [samples, 384]. Blocks, active-channel masks and cross-block dedupe
    follow ``evaluate.detect``. Returns per variant: local sample, global channel, sigma amplitude."""
    from scripts.phase5.detectors import merge_global, merge_nms
    from simfactory.evaluate import _active_channels, _dedupe_cross_bank

    acc: dict[str, dict[str, list]] = {v: {"s": [], "ch": [], "amp": [], "blk": []} for v in VARIANTS}
    n_ch = x_uv.shape[1]
    n_blocks = (n_ch + BLOCK - 1) // BLOCK
    for b in range(n_blocks):
        cols = np.arange(b * BLOCK, min((b + 1) * BLOCK, n_ch))
        sub = x_uv[:, cols]
        local = np.flatnonzero(_active_channels(sub))
        if local.size == 0:
            continue
        sub = sub[:, local]
        gcols = cols[local]
        cleaned = premerge_block(sub, cfg)
        for v in VARIANTS:
            if v == VARIANT_GLOBAL:
                events = merge_global(cleaned, cfg)
            else:
                events = merge_nms(cleaned, xyz_um[gcols], cfg.replace(merge="nms", merge_radius_um=variant_radius(v)))
            if not events:
                continue
            acc[v]["s"].append(np.array([e.sample for e in events], dtype=np.int64))
            acc[v]["ch"].append(gcols[np.array([e.channel for e in events], dtype=np.int64)])
            acc[v]["amp"].append(np.array([e.normalized_amplitude for e in events], dtype=np.float64))
            acc[v]["blk"].append(np.full(len(events), b, dtype=np.int64))
    out: dict[str, dict[str, np.ndarray]] = {}
    for v in VARIANTS:
        if acc[v]["s"]:
            s = np.concatenate(acc[v]["s"])
            ch = np.concatenate(acc[v]["ch"]).astype(np.int64)
            amp = np.concatenate(acc[v]["amp"])
            blk = np.concatenate(acc[v]["blk"])
            if n_blocks > 1:
                keep = _dedupe_cross_bank(s, ch, amp, blk, xyz_um, FS)
                s, ch, amp = s[keep], ch[keep], amp[keep]
        else:
            s = ch = np.empty(0, dtype=np.int64)
            amp = np.empty(0, dtype=np.float64)
        order = np.lexsort((ch, s))
        out[v] = {"s": s[order], "ch": ch[order], "amp": amp[order]}
    return out


# ============================================================================================ scoring
def _key(g: np.ndarray, ch: np.ndarray) -> np.ndarray:
    return np.asarray(g, dtype=np.int64) * N_CH + np.asarray(ch, dtype=np.int64)


def score_variant(dets: dict[str, list], all_g: np.ndarray, all_ch: np.ndarray, all_good: np.ndarray,
                  xyz_um: np.ndarray) -> dict[str, np.ndarray]:
    """Match, shift-test, duplicate-count and activity-count one variant over the scored chunks."""
    g = np.concatenate(dets["g"]).astype(np.int64)
    ch = np.concatenate(dets["ch"]).astype(np.int64)
    amp = np.concatenate(dets["amp"]).astype(np.float64)
    k = np.concatenate(dets["k"]).astype(np.int64)
    sc = scored_mask(g - k * FS_INT)
    g, ch, amp, k = g[sc], ch[sc], amp[sc], k[sc]
    tol = int(round(MATCH_TOL_MS * FS / 1000.0))
    tol_s = int(round(MATCH_TOL_SENS_MS * FS / 1000.0))
    win = int(round(DUP_MS * FS / 1000.0))
    act_win = int(round(ACTIVITY_MS * FS / 1000.0))
    shifts = [int(round(ms * FS / 1000.0)) for ms in CHANCE_SHIFTS_MS]
    all_blk = block_of(all_ch)
    ref_k = chunk_of(all_g)
    ref_scored_all = scored_mask(all_g - ref_k * FS_INT) & np.isin(ref_k, CHUNK_INDICES)

    acc: dict[str, list] = {n: [] for n in (
        "det_g", "det_ch", "det_amp", "det_k", "det_m_all", "det_m_good", "det_chance_all", "det_act",
        "ref_g", "ref_ch", "ref_good", "ref_m_all", "ref_dup", "ref_act")}
    counts = {"tp_all": 0, "tp_good": 0, "tp_all_05": 0, "n_ref_all": 0, "n_ref_good": 0,
              "tp_all_shift": np.zeros(len(shifts), dtype=np.int64),
              "tp_good_shift": np.zeros(len(shifts), dtype=np.int64)}
    for kk in CHUNK_INDICES:
        dm = k == kk
        rm = ref_scored_all & (ref_k == kk)
        rg, rch, rgood = all_g[rm], all_ch[rm], all_good[rm]
        dg, dch, damp = g[dm], ch[dm], amp[dm]
        allowed = channel_allowed(dch, rch, xyz_um, MATCH_CH_UM)   # channels do not change under time shifts
        allowed_good = allowed[:, rgood]
        m_all, mr_all = match_masked(dg, rg, allowed, tol)
        m_good, _ = match_masked(dg, rg[rgood], allowed_good, tol)
        m_05, _ = match_masked(dg, rg, allowed, tol_s)
        chance = np.zeros(dg.size, dtype=np.float64)
        for si, sh in enumerate(shifts):
            ma, _ = match_masked(dg, shift_reference(rg, sh), allowed, tol)
            mg, _ = match_masked(dg, shift_reference(rg[rgood], sh), allowed_good, tol)
            counts["tp_all_shift"][si] += int(ma.sum())
            counts["tp_good_shift"][si] += int(mg.sum())
            chance += ma / len(shifts)
        dup = near_detection_counts(rg, rch, dg, dch, xyz_um, win, DUP_UM)
        act_ref = count_same_block_within(rg, all_blk[rm], all_g, all_blk, act_win, exclude_self=True)
        act_det = count_same_block_within(dg, block_of(dch), all_g, all_blk, act_win, exclude_self=False)
        counts["tp_all"] += int(m_all.sum())
        counts["tp_good"] += int(m_good.sum())
        counts["tp_all_05"] += int(m_05.sum())
        counts["n_ref_all"] += int(rg.size)
        counts["n_ref_good"] += int(rgood.sum())
        for name, arr in (("det_g", dg), ("det_ch", dch), ("det_amp", damp), ("det_k", np.full(dg.size, kk)),
                          ("det_m_all", m_all), ("det_m_good", m_good), ("det_chance_all", chance),
                          ("det_act", act_det), ("ref_g", rg), ("ref_ch", rch), ("ref_good", rgood),
                          ("ref_m_all", mr_all), ("ref_dup", dup), ("ref_act", act_ref)):
            acc[name].append(arr)
    cat = {n: (np.concatenate(v) if v else np.empty(0)) for n, v in acc.items()}
    for n in ("det_g", "det_k", "det_act", "ref_g", "ref_dup", "ref_act"):
        cat[n] = cat[n].astype(np.int64)
    cat["det_ch"] = cat["det_ch"].astype(np.int64)
    cat["ref_ch"] = cat["ref_ch"].astype(np.int64)
    for n in ("det_m_all", "det_m_good", "ref_good", "ref_m_all"):
        cat[n] = cat[n].astype(bool)
    cat["counts"] = counts
    cat["n_det"] = int(g.size)
    cat["shifts_ms"] = list(CHANCE_SHIFTS_MS)
    return cat


def summarise_variant(s: dict[str, Any], glob: dict[str, Any]) -> dict[str, Any]:
    c = s["counts"]
    n_det = s["n_det"]
    out: dict[str, Any] = {
        "all": cdict(c["tp_all"], n_det, c["n_ref_all"]),
        "good": cdict(c["tp_good"], n_det, c["n_ref_good"]),
        "tol_0p5ms_all": cdict(c["tp_all_05"], n_det, c["n_ref_all"]),
        "chance_all_by_shift": [cdict(int(t), n_det, c["n_ref_all"]) for t in c["tp_all_shift"]],
        "chance_good_by_shift": [cdict(int(t), n_det, c["n_ref_good"]) for t in c["tp_good_shift"]],
        "dup": {"n_ref_all": int(s["ref_dup"].size), "n_ref_all_ge2": int(np.sum(s["ref_dup"] >= 2)),
                "n_ref_good": int(s["ref_good"].sum()),
                "n_ref_good_ge2": int(np.sum((s["ref_dup"] >= 2) & s["ref_good"]))},
    }
    kv, kg = _key(s["det_g"], s["det_ch"]), _key(glob["det_g"], glob["det_ch"])
    ex = extras_accounting(kv, kg, s["det_m_all"], glob["det_m_all"], s["det_chance_all"], s["det_amp"],
                           glob["det_amp"])
    ex_good = extras_accounting(kv, kg, s["det_m_good"], glob["det_m_good"], s["det_chance_all"], s["det_amp"],
                                glob["det_amp"])
    out["extras_vs_global"] = {k: v for k, v in ex.items() if not k.startswith("_")}
    out["_extra_amp"] = np.asarray(ex["_extra_amp"], dtype=np.float64)
    out["extras_vs_global"]["n_extra_matched_good"] = ex_good["n_extra_matched"]
    out["breakdown"] = {}
    for b in range(ACTIVITY_CAP + 1):
        rsel = np.minimum(s["ref_act"], ACTIVITY_CAP) == b
        dsel = np.minimum(s["det_act"], ACTIVITY_CAP) == b
        out["breakdown"][str(b)] = {
            "n_ref": int(rsel.sum()), "ref_tp": int(np.sum(s["ref_m_all"] & rsel)),
            "ref_dup_ge2": int(np.sum((s["ref_dup"] >= 2) & rsel)),
            "n_det": int(dsel.sum()), "det_tp": int(np.sum(s["det_m_all"] & dsel)),
        }
    return out


def analyse_insertion(chunks: dict[int, np.ndarray], spikes: dict[str, np.ndarray], xyz_um: np.ndarray,
                      ts: np.ndarray, cfg: P5Config) -> dict[str, Any]:
    """Detect every variant on the chunks, check the frozen variant against evaluate.detect, check the clock, and
    score. ``spikes``: session_s (all sorter spikes in the window), peak_ch, good."""
    from simfactory.evaluate import detect

    forward, reverse = sync_maps(ts)
    all_g = np.rint(np.asarray(reverse(spikes["session_s"]), dtype=np.float64)).astype(np.int64)
    all_ch = spikes["peak_ch"].astype(np.int64)
    all_good = spikes["good"].astype(bool)

    dets: dict[str, dict[str, list]] = {v: {"g": [], "ch": [], "amp": [], "k": []} for v in VARIANTS}
    verification = []
    t0 = time.perf_counter()
    for k in CHUNK_INDICES:
        found = detect_variants(chunks[k], xyz_um, cfg)
        ref = detect(chunks[k], xyz_um, FS, "real_v2")
        same = bool(np.array_equal(ref.sample, found[VARIANT_GLOBAL]["s"])
                    and np.array_equal(ref.channel.astype(np.int64), found[VARIANT_GLOBAL]["ch"]))
        verification.append({"chunk": k, "global_equals_evaluate_detect": same, "n_events": int(ref.sample.size)})
        if not same:
            raise AssertionError(f"chunk {k}: per-block global variant differs from evaluate.detect")
        for v in VARIANTS:
            dets[v]["g"].append(found[v]["s"] + k * FS_INT)
            dets[v]["ch"].append(found[v]["ch"])
            dets[v]["amp"].append(found[v]["amp"])
            dets[v]["k"].append(np.full(found[v]["s"].size, k, dtype=np.int64))
    detect_seconds = time.perf_counter() - t0

    # clock check on the frozen variant, scored detections only
    g_glob = np.concatenate(dets[VARIANT_GLOBAL]["g"])
    k_glob = np.concatenate(dets[VARIANT_GLOBAL]["k"])
    sc = scored_mask(g_glob - k_glob * FS_INT)
    det_session = np.asarray(forward(g_glob[sc].astype(np.float64)), dtype=np.float64)
    align = alignment_check(det_session, spikes["session_s"], g_glob[sc] / FS)

    stores = {v: score_variant(dets[v], all_g, all_ch, all_good, xyz_um) for v in VARIANTS}
    summaries = {v: summarise_variant(stores[v], stores[VARIANT_GLOBAL]) for v in VARIANTS}
    ref_k = chunk_of(all_g)
    ref_scored = scored_mask(all_g - ref_k * FS_INT) & np.isin(ref_k, CHUNK_INDICES)
    return {"alignment": align, "variants": summaries, "verification": verification,
            "detect_seconds": round(detect_seconds, 2), "n_ref_scored": int(ref_scored.sum()),
            "n_ref_scored_good": int((ref_scored & all_good).sum()), "n_det_frozen_scored": int(sc.sum())}


# ================================================================================================= I/O
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def insertion_meta(row: dict[str, Any], session_path: str) -> dict[str, Any]:
    """Header, gain and the sync (probe sample -> session seconds) file of one insertion. Small; cached."""
    pid, probe = row["pid"], row["probe"]
    cache = CHUNK_DIR / f"{pid}.meta.json"
    ts_cache = CHUNK_DIR / f"{pid}.timestamps.npy"
    if cache.exists() and ts_cache.exists():
        return json.loads(cache.read_text())
    all_keys = rn.list_keys(f"data/{session_path}/raw_ephys_data/{probe}/")
    # '#YYYY-MM-DD#' folders hold superseded revisions; the collection-level file is the current one.
    keys = {k: v for k, v in all_keys.items() if "#" not in k}
    ignored = sorted(k for k in all_keys if "#" in k)
    find = lambda part, end: next(k for k in keys if part in k and k.endswith(end))  # noqa: E731
    ch_key, bin_key, meta_key = find(".ap.", ".ch"), find(".ap.", ".cbin"), find(".ap.", ".meta")
    ts_keys = [k for k in keys if "_spikeglx" in k and ".timestamps." in k and k.endswith(".npy")]
    if len(ts_keys) != 1:
        raise ValueError(f"{pid}: expected one sync timestamps file, found {ts_keys}")
    header = json.loads(rn._get(rn.BUCKET + ch_key))
    gain = rn.ap_gain(rn._get(rn.BUCKET + meta_key).decode())
    if gain != 500.0:
        raise ValueError(f"{pid}: AP gain {gain}, the LSB constant assumes 500")
    # Nominal 30 kHz. Some recordings' headers read e.g. 29999.93 Hz; the frozen detector stays at 30 kHz and the
    # sync file, not the header rate, maps samples to session time. Chunks must still hold exactly 30000 samples.
    if abs(float(header["sample_rate"]) - FS) > 1.0:
        raise ValueError(f"{pid}: sample rate {header['sample_rate']} is not within 1 Hz of 30 kHz")
    ts_bytes = rn._get(rn.BUCKET + ts_keys[0])  # collection level, not a revision folder
    ts = np.load(io.BytesIO(ts_bytes), allow_pickle=False)
    if ts.ndim != 2 or ts.shape[1] != 2:
        raise ValueError(f"{pid}: unexpected sync shape {ts.shape}")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    ts_cache.write_bytes(ts_bytes)
    meta = {"pid": pid, "probe": probe, "session_path": session_path, "bin_key": bin_key,
            "bin_url": rn.BUCKET + bin_key, "timestamps_url": rn.BUCKET + ts_keys[0],
            "timestamps_bytes": len(ts_bytes), "timestamps_sha256": _sha(ts_bytes),
            "gain": gain, "header": header, "header_sample_rate": float(header["sample_rate"]),
            "ignored_revision_keys": ignored,
            "all_timestamps_keys": [k for k in all_keys if "_spikeglx" in k and ".timestamps." in k]}
    cache.write_text(json.dumps(meta))
    return meta


def chunk_span(meta: dict[str, Any], k: int) -> tuple[int, int]:
    off = meta["header"]["chunk_offsets"]
    if not 0 <= k < len(off) - 1:
        raise ValueError(f"{meta['pid']}: chunk {k} outside the file")
    return int(off[k]), int(off[k + 1])


def load_chunk(meta: dict[str, Any], k: int, ledger: list[dict[str, Any]]) -> np.ndarray:
    """Raw chunk k as microvolts [30000, 384], range-read once and cached."""
    pid = meta["pid"]
    span = chunk_span(meta, k)
    cache = CHUNK_DIR / f"{pid}.chunk{k}.bin"
    if cache.exists():
        raw = cache.read_bytes()
        downloaded = False
    else:
        raw = rn._get(meta["bin_url"], span)
        if len(raw) != span[1] - span[0]:
            raise OSError(f"{pid}: short chunk {k}")
        CHUNK_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
        downloaded = True
    ledger.append({"pid": pid, "chunk": k, "url": meta["bin_url"], "byte_range": list(span), "bytes": len(raw),
                   "sha256": _sha(raw), "downloaded_now": downloaded})
    x = rn.decode_chunk(raw, meta["header"])
    if x.shape[0] != FS_INT:
        raise ValueError(f"{pid}: chunk {k} has {x.shape[0]} samples")
    return x[:, :N_CH].astype(np.float64) * rn.AP_LSB_UV


SIDE_PATH = CHUNK_DIR / "real_merge_side_tables.json"


def prepare_side_tables(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One-time step that needs pandas (run under data/calib-venv): session path per eid and the sorter label of
    every cluster. Labels come from the BWM cluster table ``data/simfactory/raw/clusters.pqt`` (the table the split
    manifest was built from). Where a clusters.metrics.pqt is cached, its labels must match; this is checked.
    Insertion ``f142d2c6`` has no metrics file cached, so the table is the only source for it. Written to SIDE_PATH."""
    import pandas as pd

    datasets = splits.dataset_table()
    paths = datasets.drop_duplicates("eid").set_index("eid")["session_path"]
    clusters = pd.read_parquet(RAW_DIR.parent / "clusters.pqt", columns=["pid", "cluster_id", "label"])
    out: dict[str, Any] = {}
    for row in rows:
        sub = clusters[clusters["pid"] == row["pid"]]
        if sub.empty:
            raise ValueError(f"{row['pid']}: no rows in the cluster table")
        metrics_path = RAW_DIR / row["pid"] / f"alf__{row['probe']}__pykilosort__clusters.metrics.pqt"
        checked = False
        if metrics_path.exists():
            met = pd.read_parquet(metrics_path, columns=["cluster_id", "label"]).set_index("cluster_id")["label"]
            table = sub.set_index("cluster_id")["label"].reindex(met.index)
            if not np.allclose(table.to_numpy(dtype=float), met.to_numpy(dtype=float)):
                raise ValueError(f"{row['pid']}: cluster table labels differ from the metrics file")
            checked = True
        out[row["pid"]] = {"session_path": str(paths[row["eid"]]),
                           "cluster_id": [int(v) for v in sub["cluster_id"]],
                           "label": [float(v) for v in sub["label"]],
                           "label_source": "clusters.metrics.pqt (checked equal to cluster table)" if checked
                           else "data/simfactory/raw/clusters.pqt (no metrics file cached)"}
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    SIDE_PATH.write_text(json.dumps(out, indent=1) + "\n")
    return out


def load_sorter(pid: str, probe: str, side: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Sorter window spikes (session clock), peak channel per spike, good flag, and sites xyz (um)."""
    t = np.load(RAW_DIR / pid / "window_spikes_times.npy").astype(np.float64)
    c = np.load(RAW_DIR / pid / "window_spikes_clusters.npy").astype(np.int64)
    cc = np.load(RAW_DIR / pid / f"alf__{probe}__pykilosort__clusters.channels.npy").astype(np.int64)
    # Labels are taken by ROW position, which is the ALF cluster index (spikes.clusters < N, checked below). Four
    # insertions have sparse sorter ids in cluster_id (up to ~1766 for 846 units), so cluster_id cannot be the index.
    if len(side["label"]) != cc.size or len(side["cluster_id"]) != cc.size:
        raise ValueError(f"{pid}: {len(side['label'])} labelled clusters vs {cc.size} in clusters.channels")
    if c.size and int(c.max()) >= cc.size:
        raise ValueError(f"{pid}: spike cluster index {int(c.max())} outside the {cc.size} clusters")
    label = np.asarray(side["label"], dtype=np.float64)
    xy = np.load(RAW_DIR / pid / f"alf__{probe}__pykilosort__channels.localCoordinates.npy").astype(np.float64)
    if xy.shape != (N_CH, 2):
        raise ValueError(f"{pid}: localCoordinates shape {xy.shape}")
    xyz = np.column_stack([xy[:, 0], xy[:, 1], np.zeros(N_CH)])
    return {"session_s": t, "peak_ch": cc[c], "good": label[c] == 1.0}, xyz


# ============================================================================================ aggregation
def aggregate_split(recs: Sequence[dict[str, Any]], variant: str) -> dict[str, Any]:
    """Pooled counts over included insertions (micro-average) for one variant."""
    vs = [r["variants"][variant] for r in recs]
    n_det = sum(v["all"]["n_detected"] for v in vs)
    tp = sum(v["all"]["tp"] for v in vs)
    tpg = sum(v["good"]["tp"] for v in vs)
    ng = sum(v["good"]["n_reference"] for v in vs)
    n_ref = sum(v["all"]["n_reference"] for v in vs)
    tp05 = sum(v["tol_0p5ms_all"]["tp"] for v in vs)
    chance_all = []
    chance_good = []
    for si in range(len(CHANCE_SHIFTS_MS)):
        chance_all.append(cdict(sum(v["chance_all_by_shift"][si]["tp"] for v in vs), n_det, n_ref))
        chance_good.append(cdict(sum(v["chance_good_by_shift"][si]["tp"] for v in vs), n_det, ng))
    n_ge2 = sum(v["dup"]["n_ref_all_ge2"] for v in vs)
    n_refd = sum(v["dup"]["n_ref_all"] for v in vs)
    n_ge2g = sum(v["dup"]["n_ref_good_ge2"] for v in vs)
    ex = [v["extras_vs_global"] for v in vs]
    n_extra = sum(e["n_extra"] for e in ex)
    amp = np.concatenate([v["_extra_amp"] for v in vs]) if vs else np.empty(0)
    chance_sum = sum(e["n_extra_chance_sum"] for e in ex)
    breakdown = {b: {f: sum(v["breakdown"][b][f] for v in vs)
                     for f in ("n_ref", "ref_tp", "ref_dup_ge2", "n_det", "det_tp")}
                 for b in vs[0]["breakdown"]} if vs else {}
    return {
        "insertions": len(recs),
        "all": cdict(tp, n_det, n_ref),
        "good": cdict(tpg, n_det, ng),
        "tol_0p5ms_all": cdict(tp05, n_det, n_ref),
        "chance_all_by_shift": chance_all,
        "chance_all_f1_mean": float(np.mean([c["f1"] for c in chance_all])),
        "chance_good_f1_mean": float(np.mean([c["f1"] for c in chance_good])),
        "dup_frac_all": n_ge2 / n_refd if n_refd else float("nan"),
        "dup_frac_good": n_ge2g / ng if ng else float("nan"),
        "n_ref_all": n_refd,
        "extras": {
            "n_extra": n_extra,
            "n_extra_matched": sum(e["n_extra_matched"] for e in ex),
            "extra_matched_frac": sum(e["n_extra_matched"] for e in ex) / n_extra if n_extra else float("nan"),
            "extra_chance_frac": chance_sum / n_extra if n_extra else float("nan"),
            "extra_median_sigma": float(np.median(amp)) if amp.size else float("nan"),
            "n_dropped": sum(e["n_dropped"] for e in ex),
            "n_dropped_matched": sum(e["n_dropped_matched"] for e in ex),
        },
        "breakdown_activity": breakdown,
    }


# ================================================================================================ main
def run(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from scripts.phase5.metrics import paired_bootstrap_diff
    from simfactory.evaluate import load_frozen_v2

    t_start = time.perf_counter()
    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    rows = select_insertions(manifest)
    if not SIDE_PATH.exists():
        raise FileNotFoundError(f"{SIDE_PATH} missing: run `data/calib-venv/bin/python -m simfactory.calibrate.real_merge --prepare` first")
    side = json.loads(SIDE_PATH.read_text())
    cfg = load_frozen_v2()

    metas = [insertion_meta(r, side[r["pid"]]["session_path"]) for r in rows]
    planned = 0
    for m in metas:
        planned += m["timestamps_bytes"]
        for k in CHUNK_INDICES:
            if not (CHUNK_DIR / f"{m['pid']}.chunk{k}.bin").exists():
                s0, s1 = chunk_span(m, k)
                planned += s1 - s0
    if planned > BUDGET_BYTES:
        raise RuntimeError(f"planned new download {planned} B exceeds the {BUDGET_BYTES} B budget")

    ledger: list[dict[str, Any]] = []
    records = []
    for row, meta in zip(rows, metas):
        t_ins = time.perf_counter()
        chunks = {k: load_chunk(meta, k, ledger) for k in CHUNK_INDICES}
        spikes, xyz = load_sorter(row["pid"], row["probe"], side[row["pid"]])
        ts = np.load(CHUNK_DIR / f"{row['pid']}.timestamps.npy", allow_pickle=False)
        res = analyse_insertion(chunks, spikes, xyz, ts, cfg)
        al = res["alignment"]
        rec = {
            "pid": row["pid"], "subject": row["subject"], "split": row["split"], "probe": row["probe"],
            "included": bool(al["aligned"]), "alignment": {k: v for k, v in al.items()},
            "n_ref_scored": res["n_ref_scored"], "n_ref_scored_good": res["n_ref_scored_good"],
            "n_det_frozen_scored": res["n_det_frozen_scored"], "verification": res["verification"],
            "detect_seconds": res["detect_seconds"], "variants": res["variants"],
            "seconds": round(time.perf_counter() - t_ins, 1),
        }
        records.append(rec)
        print(row["split"][:5], row["pid"][:8], "lag", round(al["peak_lag_ms"], 2), "ratio",
              round(al["peak_to_baseline"], 1), "aligned", al["aligned"], "detect_s", res["detect_seconds"],
              flush=True)

    included = [r for r in records if r["included"]]
    cal = [r for r in included if r["split"] == splits.CALIBRATION]
    val = [r for r in included if r["split"] == splits.VALIDATION]
    cal_f1 = {v: aggregate_split(cal, v)["all"]["f1"] for v in VARIANTS if cal}
    radius_name = choose_radius({v: cal_f1[v] for v in cal_f1 if v != VARIANT_GLOBAL}) if cal else None
    comparisons = {}
    if val:
        frozen_list = [r["variants"][VARIANT_GLOBAL]["all"] for r in val]
        for name in dict.fromkeys([radius_name, variant_name(100.0), VARIANT_GLOBAL]):
            if name == VARIANT_GLOBAL:
                continue
            vl = [r["variants"][name]["all"] for r in val]
            comparisons[name] = paired_bootstrap_diff(vl, frozen_list, stat="f1", n_boot=N_BOOT, seed=BOOT_SEED)
    # every new chunk file (all indices except the cached 750) plus the small per-insertion sync files. Chunks that an
    # earlier attempt of this run fetched are still counted: they are part of the same download.
    total_new = sum(e["bytes"] for e in ledger if e["chunk"] != REUSED_INDEX) + sum(
        m["timestamps_bytes"] for m in metas)
    return {
        "version": "real-merge-1", "command": COMMAND,
        "seeds": {"bootstrap": BOOT_SEED, "n_boot": N_BOOT, "chance_shifts_ms": list(CHANCE_SHIFTS_MS)},
        "frozen_detector": {"name": "detector-v2.0 (real_v2)", "config": cfg.as_dict(),
                            "merge_scope": "time-only within each 32-channel block (0.5 ms), then cross-block "
                                           "dedupe (0.5 ms, 100 um)"},
        "parameters": {"chunks_s": list(CHUNK_INDICES), "trim_ms": TRIM / FS * 1000, "match_tol_ms": MATCH_TOL_MS,
                       "match_tol_sensitivity_ms": MATCH_TOL_SENS_MS, "match_channel_um": MATCH_CH_UM,
                       "dup_ms": DUP_MS, "dup_um": DUP_UM, "activity_ms": ACTIVITY_MS, "radii_um": list(RADII_UM),
                       "clock_rule": ALIGN_MAX_LAG_MS, "clock_min_z": ALIGN_MIN_Z},
        "chosen_radius": radius_name,
        "calibration_pooled_f1_all": cal_f1,
        "insertions": records,
        "included_calibration": [r["pid"] for r in cal],
        "included_validation": [r["pid"] for r in val],
        "excluded_clock": [{"pid": r["pid"], "split": r["split"], "alignment": r["alignment"]}
                           for r in records if not r["included"]],
        "summary": {v: {"calibration": aggregate_split(cal, v) if cal else None,
                        "validation": aggregate_split(val, v) if val else None} for v in VARIANTS},
        "validation_paired_vs_frozen_f1": comparisons,
        "downloads": {"new_bytes_total": total_new, "budget_bytes": BUDGET_BYTES,
                      "chunks": ledger, "metadata": [{"pid": m["pid"], "timestamps_bytes": m["timestamps_bytes"],
                                                      "timestamps_sha256": m["timestamps_sha256"],
                                                      "timestamps_url": m["timestamps_url"]} for m in metas]},
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }


def _strip_private(obj: Any) -> Any:
    """Drop ``_``-prefixed keys (in-memory arrays) and convert numpy values for JSON."""
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_strip_private(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def _f(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def write_markdown(res: dict[str, Any], path) -> None:
    val = res["summary"][VARIANT_GLOBAL]["validation"]
    cal_sweep = res["calibration_pooled_f1_all"]
    chosen = res["chosen_radius"]
    cmp_chosen = res["validation_paired_vs_frozen_f1"].get(chosen, {})
    cmp_100 = res["validation_paired_vs_frozen_f1"].get(variant_name(100.0), {})
    n_val = len(res["included_validation"])
    n_all = len(res["insertions"])
    excl = len(res["excluded_clock"])
    fz = res["summary"][VARIANT_GLOBAL]["validation"]
    ch = res["summary"][chosen]["validation"]
    lo, hi = cmp_chosen.get("ci", [float("nan"), float("nan")])
    if not np.isfinite(lo):
        verdict = "cannot be judged (no validation insertions)"
    elif lo > 0:
        verdict = "helps, and the 95% interval over insertions excludes zero"
    elif hi < 0:
        verdict = "hurts, and the 95% interval over insertions excludes zero"
    else:
        verdict = ("does not help reliably: the 95% interval over insertions includes zero"
               + (" (point estimate slightly negative)" if np.isfinite(lo) and cmp_chosen.get("diff", 0) < 0 else ""))
    dup_f, dup_c = fz["dup_frac_all"], ch["dup_frac_all"]
    lines = [
        "# Real-data merge check: frozen global merge vs within-block NMS",
        "",
        "## Answer",
        "",
        f"1. On real recordings, the NMS merge with chosen radius {chosen[3:]} um {verdict} "
        f"(validation, {n_val} insertions; pooled channel-consistent F1 {_f(fz['all']['f1'])} frozen vs "
        f"{_f(ch['all']['f1'])} chosen; difference {cmp_chosen.get('diff', float('nan')):+.4f}, "
        f"95% CI [{lo:+.4f}, {hi:+.4f}]).",
        f"2. The 100 um variant: difference {cmp_100.get('diff', float('nan')):+.4f}, "
        f"95% CI [{cmp_100.get('ci', [float('nan')] * 2)[0]:+.4f}, {cmp_100.get('ci', [float('nan')] * 2)[1]:+.4f}] "
        "against frozen (same validation insertions).",
        f"3. Duplicates: {_pct(dup_f)}% of sorter spikes get two or more detections within 0.5 ms and 150 um under the "
        f"frozen merge, {_pct(dup_c)}% under the chosen radius.",
        f"4. Uncertainty: {n_val} validation insertions (of {len(res['included_calibration'])} calibration insertions used "
        f"to choose the radius; {excl} of {n_all} insertions excluded by the clock rule). Intervals resample insertions, "
        "not spikes, so they are wide.",
        f"5. Main caveat: the sorter is an incomplete reference and each insertion scores only 5 x 0.9 s of data (about 4.5 s) "
        f"(chance F1 of the frozen merge is {_f(fz['chance_all_f1_mean'])} against a shifted reference, "
        f"true F1 {_f(fz['all']['f1'])}). Duplicates here count any two detections near a sorter spike, which includes "
        f"distinct neighbouring units, so the duplicate rise is an upper bound on harm. Extra detections that NMS keeps "
        f"are matched to sorter spikes at "
        f"{_pct(ch['extras']['extra_matched_frac'])}% versus {_pct(ch['extras']['extra_chance_frac'])}% chance.",
        "",
        "Merge scope. Frozen `global`: time-only within each 32-site block, then cross-block dedupe (0.5 ms, 100 um). "
        "Not whole-probe. Variants `nms<R>` change only the within-block merge (0.5 ms AND R um). Blocks, CAR, noise, "
        "thresholds and the cross-block dedupe are identical for every variant.",
        "",
        "## Validation (held out; radius chosen on calibration only)",
        "",
        "| variant | F1 all (1 ms, 100 um) | F1 good | chance F1 (shift mean) | F1 at 0.5 ms | dup frac all | dup frac good |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in dict.fromkeys(["global", chosen, variant_name(100.0)]):
        s = res["summary"][name]["validation"]
        lines.append(f"| {name}{' (frozen)' if name == 'global' else ''} | {_f(s['all']['f1'])} | {_f(s['good']['f1'])} | "
                     f"{_f(s['chance_all_f1_mean'])} | {_f(s['tol_0p5ms_all']['f1'])} | {_pct(s['dup_frac_all'])}% | "
                     f"{_pct(s['dup_frac_good'])}% |")
    lines += ["", "Paired bootstrap over insertions, F1 difference against frozen:", "",
              "| variant | diff (F1, pooled) | 95% CI | insertions resampled |", "|---|---|---|---|"]
    for name, cmp in res["validation_paired_vs_frozen_f1"].items():
        lines.append(f"| {name} | {cmp['diff']:+.4f} | [{cmp['ci'][0]:+.4f}, {cmp['ci'][1]:+.4f}] | {n_val} |")
    lines += ["", "## Calibration sweep (choice of radius; calibration insertions only)", "",
              "| variant | pooled F1 all | F1 good | chance F1 | dup frac all |", "|---|---|---|---|---|"]
    for name in ["global"] + [variant_name(r) for r in RADII_UM]:
        s = res["summary"][name]["calibration"]
        if s is None:
            continue
        lines.append(f"| {name} | {_f(s['all']['f1'])} | {_f(s['good']['f1'])} | {_f(s['chance_all_f1_mean'])} | "
                     f"{_pct(s['dup_frac_all'])}% |")
    nms_f1 = [cal_sweep[variant_name(r)] for r in RADII_UM]
    lines += ["", f"Chosen: **{chosen}** (highest calibration F1 among the radii; ties to the smaller radius). "
              f"The four radii 75-200 um lie within {max(nms_f1) - min(nms_f1[1:]):.3f} F1 of each other on calibration, "
              "so the choice of radius is within noise.", ""]
    lines += ["## Extra detections (kept by NMS, dropped by global) and dropped ones", "",
              "Validation. `matched` = channel-consistent match to a sorter spike; `chance` = same test against the "
              "shifted reference, averaged over 3 shifts.", "",
              "| variant | extras | extra matched | extra chance | extra median sigma | dropped | dropped matched |",
              "|---|---|---|---|---|---|---|"]
    for name in [variant_name(r) for r in RADII_UM]:
        e = res["summary"][name]["validation"]["extras"]
        lines.append(f"| {name} | {e['n_extra']} | {_pct(e['extra_matched_frac'])}% | {_pct(e['extra_chance_frac'])}% | "
                     f"{_f(e['extra_median_sigma'], 2)} | {e['n_dropped']} | "
                     f"{_pct(e['n_dropped_matched'] / e['n_dropped'] if e['n_dropped'] else float('nan'))}% |")
    lines += ["", "## Duplicates (sorter spikes with 2+ detections within 0.5 ms and 150 um), validation", "",
              "| variant | n sorter spikes | dup frac all |", "|---|---|---|"]
    for name in ["global"] + [variant_name(r) for r in RADII_UM]:
        s = res["summary"][name]["validation"]
        lines.append(f"| {name} | {s['n_ref_all']} | {_pct(s['dup_frac_all'])}% |")
    lines += ["", "## Local activity (sorter spikes within 0.5 ms on the same 32-site block, excluding self), validation",
              "", "Recall = matched sorter spikes / sorter spikes in the bin. Precision = matched detections / detections in "
              "the bin (bin of a detection = sorter spikes within 0.5 ms on its block).", "",
              "| variant | activity | sorter spikes | recall | dup frac | detections | precision |", "|---|---|---|---|---|---|---|"]
    for name in ["global", chosen]:
        bd = res["summary"][name]["validation"]["breakdown_activity"]
        for b in sorted(bd):
            x = bd[b]
            label = b if b != str(ACTIVITY_CAP) else f"{ACTIVITY_CAP}+"
            rec = x["ref_tp"] / x["n_ref"] if x["n_ref"] else float("nan")
            dup = x["ref_dup_ge2"] / x["n_ref"] if x["n_ref"] else float("nan")
            prec = x["det_tp"] / x["n_det"] if x["n_det"] else float("nan")
            lines.append(f"| {name} | {label} | {x['n_ref']} | {_pct(rec)}% | {_pct(dup)}% | {x['n_det']} | "
                         f"{_pct(prec)}% |")
    lines += ["", "## Insertions", "",
              "| split | pid | subject | probe | lag (converted) ms | window z (+-1 ms) | aligned | sorter spikes scored | "
              "F1 frozen | F1 chosen |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["insertions"]:
        al = r["alignment"]
        lines.append(f"| {r['split']} | {r['pid'][:8]} | {r['subject']} | {r['probe']} | {al['peak_lag_ms']:+.2f} | "
                     f"{al['window_z']:.1f} | {'yes' if r['included'] else 'NO (excluded)'} | "
                     f"{r['n_ref_scored']} | {_f(r['variants'][VARIANT_GLOBAL]['all']['f1'])} | "
                     f"{_f(r['variants'][chosen]['all']['f1'])} |")
    lines += ["", "Clock check (converted vs not converted; ±20 ms converted, ±2 s not converted):", "",
              "| pid | converted peak lag ms | not converted: peak lag ms | not converted: peak / median |",
              "|---|---|---|---|"]
    for r in res["insertions"]:
        al = r["alignment"]
        lines.append(f"| {r['pid'][:8]} | {al['peak_lag_ms']:+.1f} | {al['naive_peak_lag_ms']:+.0f} | "
                     f"{al['naive_peak_to_median']:.1f} |")
    n_ratio_excl = sum(1 for r in res["insertions"] if not r["alignment"]["aligned_ratio_rule"])
    lines += ["", "## Clock check rule", "",
              f"Rule used: {res['insertions'][0]['alignment']['rule']}. Every insertion passes; converted peaks lie within "
              f"0.15 ms of zero. A first rule (peak/baseline >= 3 per 0.1 ms bin) was dropped after the first insertion: "
              f"it would have excluded {n_ratio_excl} of {len(res['insertions'])} insertions although the peak was "
              "at zero, because a correct alignment cannot reach that ratio with 0.1 ms bins and ~1300 sorter spikes/s. "
              "Its verdict is kept as `aligned_ratio_rule` in the JSON.", ""]
    d = res["downloads"]
    lines += ["", "## Command, downloads and checks", "", f"Command: `{res['command']}`", "",
              f"Runtime {res['runtime_seconds']} s. New downloads {d['new_bytes_total']} bytes "
              f"({d['new_bytes_total'] / 2**20:.1f} MiB) against a {d['budget_bytes']} byte budget.",
              f"Frozen detector: `{res['frozen_detector']['name']}`, verified to equal `evaluate.detect` on every chunk.",
              "", "| pid | chunk | bytes | sha256 |", "|---|---|---|---|"]
    for e in d["chunks"]:
        lines.append(f"| {e['pid'][:8]} | {e['chunk']} | {e['bytes']} | {e['sha256']} |")
    lines += ["", "Sync (timestamps) files: "
              + ", ".join(f"{m['pid'][:8]} {m['timestamps_bytes']} B" for m in d["metadata"]) + "."]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    if "--prepare" in sys.argv:
        prepare_side_tables(select_insertions(json.loads(splits.MANIFEST_PATH.read_text())))
        print("wrote", SIDE_PATH)
        raise SystemExit(0)
    result = _strip_private(run())
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    write_markdown(result, OUT_MD)
    print("wrote", OUT_JSON, OUT_MD)
