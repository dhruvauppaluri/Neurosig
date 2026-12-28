"""Real-data inputs for the latent-dynamics comparison: IBL calibration and validation insertions only.

Two steps with different interpreters:

* ``build`` (needs pandas/pyarrow: run with data/calib-venv and PYTHONPATH=repo) reads trials, cluster metrics and
  window spikes, bins them at 20 ms over the trial-containing part of the window, builds the covariates and writes
  one cache file per insertion under ``data/simfactory/dynamics/<pid>.npz``.
* ``load_insertion`` only needs numpy, so the models run in the main ``.venv``.

Insertions come from ``reports/simfactory/split_manifest.json`` ``fetch_selection`` and every pid is checked against
the subject split guard (``simfactory.calibrate.splits``); locked insertions are refused.

Units: seconds on the session clock for times; bins are ``BIN_S`` long. The analysed grid is "compressed": only
trial-containing bins are kept and concatenated, so index ``i`` is at compressed time ``i * BIN_S``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from simfactory.calibrate import splits as _splits

REPO = _splits.REPO
RAW_DIR = REPO / "data" / "simfactory" / "raw"
IBL_DIR = RAW_DIR / "ibl"
CACHE_DIR = REPO / "data" / "simfactory" / "dynamics"
MANIFEST_PATH = _splits.MANIFEST_PATH
FETCH_RESULTS_PATH = REPO / "data" / "simfactory" / "fetch_results.json"

BIN_S = 0.020
MIN_RATE_HZ = 0.5
MAX_UNITS = 120
BLOCK_S = 10.0                 # contiguous time blocks for held-out splits
TEST_MODULO = 4                # blocks with index % 4 == 3 are held out (25 percent)
GAP_S = 1.0                    # training bins within GAP_S of a test block are dropped
DRIFT_SPACING_S = 60.0
KERNEL_CENTRES_S = (0.0, 0.2, 0.4)   # raised-cosine event kernels on 0-400 ms
KERNEL_HALF_WIDTH_S = 0.2
WHEEL_LAGS_S = (0.0, 0.1, 0.2)       # neural activity leads the wheel by these lags
HISTORY_LAGS_BINS = 25               # own-spike history up to 500 ms
HISTORY_CENTRES_S = (0.02, 0.06, 0.16, 0.40)  # log-spaced history bumps (see history_basis)
MIDLINE_CCF_UM = 5739.75             # same contralateral rule as simfactory.calibrate.extract
SPLITS_USED = ("calibration", "validation")

GROUP_DRIFT = "drift"
GROUP_TASK = "task"

KERNEL_NAMES = ("stim_left", "stim_right", "choice", "movement_onset", "feedback")


@dataclass(frozen=True)
class Insertion:
    pid: str
    split: str
    eid: str
    probe: str
    counts: np.ndarray          # [T, U] int64 spike counts per 20 ms bin
    cov: np.ndarray             # [T, P] float64 design columns (drift + task)
    cov_names: tuple[str, ...]
    cov_group: tuple[str, ...]  # GROUP_DRIFT or GROUP_TASK per column
    block: np.ndarray           # [T] block index
    test: np.ndarray            # [T] bool, held-out block
    train: np.ndarray           # [T] bool, training bin (not held out, not in a gap)
    unit_ids: np.ndarray        # [U] cluster ids
    region: tuple[str, ...]     # [U] Beryl acronym
    contra_left: bool          # stimulus contralateral to the recorded hemisphere is the left one
    spike_t_s: np.ndarray       # [S] spike times on the compressed clock (s)
    spike_u: np.ndarray         # [S] unit index
    wheel_speed: np.ndarray     # [T] normalised |wheel velocity| at lag 0
    wheel_vel: np.ndarray       # [T] normalised signed wheel velocity at lag 0
    n_good_units_total: int
    window_s: tuple[float, float]

    @property
    def n_bins(self) -> int:
        return int(self.counts.shape[0])

    @property
    def n_units(self) -> int:
        return int(self.counts.shape[1])

    @property
    def duration_s(self) -> float:
        return self.n_bins * BIN_S


def raised_cosine_basis(lags_s: np.ndarray, centres_s: tuple[float, ...], half_width_s: float) -> np.ndarray:
    """[len(lags), n_bases] raised-cosine bumps; each is 1 at its centre and 0 beyond +-half_width_s."""
    lags = np.asarray(lags_s, dtype=np.float64)[:, None]
    c = np.asarray(centres_s, dtype=np.float64)[None, :]
    return 0.5 * (1.0 + np.cos(np.pi * np.clip((lags - c) / half_width_s, -1.0, 1.0)))


def event_kernel_columns(impulses: np.ndarray) -> np.ndarray:
    """Causal convolution of one impulse train [T] with the event basis -> [T, n_bases]."""
    lags = np.arange(int(round(KERNEL_CENTRES_S[-1] / BIN_S)) + 1) * BIN_S
    basis = raised_cosine_basis(lags, KERNEL_CENTRES_S, KERNEL_HALF_WIDTH_S)
    out = np.empty((impulses.size, basis.shape[1]))
    for j in range(basis.shape[1]):
        out[:, j] = fftconvolve(impulses, basis[:, j])[: impulses.size]
    return out


def history_basis() -> np.ndarray:
    """[HISTORY_LAGS_BINS, n_bases] basis over lags 1..L bins (row 0 = lag 1 bin). Bumps are log-spaced."""
    lags = np.arange(1, HISTORY_LAGS_BINS + 1) * BIN_S
    log_c = tuple(np.log10(np.asarray(HISTORY_CENTRES_S)))
    half = float(np.log10(HISTORY_CENTRES_S[1]) - np.log10(HISTORY_CENTRES_S[0]))
    return raised_cosine_basis(np.log10(lags), log_c, half)


def history_columns(counts_u: np.ndarray) -> np.ndarray:
    """Causal own-spike history of one unit: [T, n_bases]; uses only bins strictly before t."""
    basis = history_basis()
    y = np.asarray(counts_u, dtype=np.float64)
    out = np.empty((y.size, basis.shape[1]))
    for j in range(basis.shape[1]):
        kern = np.concatenate([[0.0], basis[:, j]])
        out[:, j] = fftconvolve(y, kern)[: y.size]
    return out


def drift_columns(n_bins: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """Intercept plus Gaussian bumps every DRIFT_SPACING_S over the analysed grid."""
    t = np.arange(n_bins) * BIN_S
    centres = np.arange(0.0, max(t[-1], 0.0) + DRIFT_SPACING_S, DRIFT_SPACING_S)
    rbf = np.exp(-0.5 * ((t[:, None] - centres[None, :]) / DRIFT_SPACING_S) ** 2)
    cols = np.column_stack([np.ones(n_bins), rbf])
    names = ("drift_intercept",) + tuple(f"drift_rbf{i}" for i in range(centres.size))
    return cols, names


def select_units(metrics_cluster: np.ndarray, metrics_rate: np.ndarray, metrics_label: np.ndarray) -> np.ndarray:
    """Good units (label == 1) with rate >= MIN_RATE_HZ, sorted by cluster id, at most MAX_UNITS (evenly spaced)."""
    keep = (metrics_label == 1.0) & (metrics_rate >= MIN_RATE_HZ)
    ids = np.sort(metrics_cluster[keep].astype(np.int64))
    if ids.size > MAX_UNITS:
        idx = np.round(np.linspace(0, ids.size - 1, MAX_UNITS)).astype(np.int64)
        ids = ids[np.unique(idx)]
    return ids


def block_split(n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(block index, held-out mask, training mask). Blocks are BLOCK_S long; every TEST_MODULO-th block is held out
    and training bins within GAP_S of a held-out bin are dropped."""
    per_block = int(round(BLOCK_S / BIN_S))
    gap = int(round(GAP_S / BIN_S))
    block = np.arange(n_bins) // per_block
    test = (block % TEST_MODULO) == (TEST_MODULO - 1)
    dilated = np.convolve(test.astype(np.int64), np.ones(2 * gap + 1, dtype=np.int64), mode="same") > 0
    train = ~dilated
    return block, test, train


def _interval_mask(centres: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    order = np.argsort(starts)
    s, e = starts[order], stops[order]
    idx = np.searchsorted(s, centres, side="right") - 1
    inside = np.zeros(centres.size, dtype=bool)
    ok = idx >= 0
    inside[ok] = centres[ok] < e[idx[ok]]
    return inside


def _wheel_columns(bin_centres: np.ndarray, wheel_t: np.ndarray,
                   wheel_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised speed and signed velocity sampled at each lag (neural leads by +lag).

    Returns (lagged [T, 2 * len(WHEEL_LAGS_S)] = speed block then signed block, speed at lag 0, signed at lag 0).
    Velocity is the gradient of the unique-timestamp position, scaled by its 99th percentile of |velocity|.
    """
    t_u, first = np.unique(wheel_t, return_index=True)
    vel = np.gradient(wheel_pos[first], t_u)
    scale = float(np.percentile(np.abs(vel), 99)) if vel.size else 1.0
    scale = scale if scale > 0 else 1.0
    speed = np.abs(vel) / scale
    signed = vel / scale
    lagged = [np.interp(bin_centres + lag, t_u, speed) for lag in WHEEL_LAGS_S]
    lagged += [np.interp(bin_centres + lag, t_u, signed) for lag in WHEEL_LAGS_S]
    return (np.column_stack(lagged), np.interp(bin_centres, t_u, speed), np.interp(bin_centres, t_u, signed))


def task_columns(n_bins: int, trials: Any, wheel: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                 bin_centres: np.ndarray) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Event kernels (stimulus L/R, choice, movement onset, feedback), wheel columns and their names.

    Returns (columns [n_bins, P], names, wheel_speed_lag0, wheel_vel_lag0). Event times on the grid are rounded
    to the bin they fall in; events outside the grid are dropped (causal kernels still reach bins after them).
    """
    cols: list[np.ndarray] = []
    names: list[str] = []

    def impulse(times: np.ndarray, weights: np.ndarray) -> np.ndarray:
        x = np.zeros(n_bins)
        ok = np.isfinite(times) & np.isfinite(weights)
        idx = np.floor((times[ok] - bin_centres[0] + BIN_S / 2) / BIN_S).astype(np.int64)
        valid = (idx >= 0) & (idx < n_bins)
        np.add.at(x, idx[valid], weights[ok][valid])
        return x

    stim_on = trials["stimOn_times"].to_numpy(float)
    contra_l = trials["contrastLeft"].to_numpy(float)
    contra_r = trials["contrastRight"].to_numpy(float)
    fm = trials["firstMovement_times"].to_numpy(float)
    choice = trials["choice"].to_numpy(float)
    feedback_t = trials["feedback_times"].to_numpy(float)
    feedback_type = trials["feedbackType"].to_numpy(float)
    groups = [
        ("stim_left", impulse(stim_on, np.nan_to_num(contra_l))),
        ("stim_right", impulse(stim_on, np.nan_to_num(contra_r))),
        ("choice", impulse(fm, np.where(np.isin(choice, (-1.0, 1.0)), choice, np.nan))),
        ("movement_onset", impulse(fm, np.ones_like(fm))),
        ("feedback", impulse(feedback_t, feedback_type)),
    ]
    for name, x in groups:
        ev = event_kernel_columns(x)
        cols.append(ev)
        names += [f"{name}_k{j}" for j in range(ev.shape[1])]
    if wheel is not None:
        lagged, speed0, vel0 = wheel
    else:
        lagged = np.zeros((n_bins, 2 * len(WHEEL_LAGS_S)))
        speed0, vel0 = np.zeros(n_bins), np.zeros(n_bins)
    cols.append(lagged)
    names += [f"wheel_speed_lag{int(round(lag * 1000))}ms" for lag in WHEEL_LAGS_S]
    names += [f"wheel_vel_lag{int(round(lag * 1000))}ms" for lag in WHEEL_LAGS_S]
    return np.column_stack(cols), names, speed0, vel0


def _metrics_columns(path: Path, pid: str) -> dict[str, np.ndarray]:
    """cluster_id, firing_rate, label from clusters.metrics.pqt; falls back to raw clusters.pqt when the
    insertion folder has no metrics file (only f142d2c6 at the time of writing; see the report)."""
    import pandas as pd

    if path.exists():
        frame = pd.read_parquet(path, columns=["cluster_id", "firing_rate", "label"])
    else:
        frame = pd.read_parquet(RAW_DIR / "clusters.pqt", columns=["pid", "cluster_id", "firing_rate", "label"])
        frame = _splits.drop_locked_rows(frame)
        frame = frame[frame["pid"] == pid]
    return {c: frame[c].to_numpy() for c in ("cluster_id", "firing_rate", "label")}


def _contra_is_left(pid: str, unit_ids: np.ndarray) -> bool:
    """Same rule as simfactory.calibrate.extract: mean probe-x of the selected units against the midline."""
    import pandas as pd

    frame = pd.read_parquet(RAW_DIR / "clusters.pqt", columns=["pid", "cluster_id", "x"])
    frame = _splits.drop_locked_rows(frame)
    frame = frame[(frame["pid"] == pid) & (frame["cluster_id"].isin(unit_ids))]
    ml_mean_um = 5739.0 + float(frame["x"].mean()) * 1e6
    return bool(ml_mean_um > MIDLINE_CCF_UM)


def build_insertion(pid: str, split: str, eid: str, probe: str, window_s: tuple[float, float],
                    trials_all: Any, n_good_total: int | None = None) -> dict[str, Any]:
    """Compute the 20 ms design for one insertion and return the arrays to be cached."""
    raw = IBL_DIR / pid
    metrics = _metrics_columns(raw / f"alf__{probe}__pykilosort__clusters.metrics.pqt", pid)
    n_clusters = int(np.load(raw / f"alf__{probe}__pykilosort__clusters.channels.npy").shape[0])
    # Same guard as calibrate.extract: ids beyond the per-cluster arrays cannot be matched to spikes or channels.
    in_range = metrics["cluster_id"] < n_clusters
    units = select_units(metrics["cluster_id"][in_range], metrics["firing_rate"][in_range],
                         metrics["label"][in_range])
    n_good = int(np.sum((metrics["label"] == 1.0) & (metrics["firing_rate"] >= MIN_RATE_HZ) & in_range))
    if units.size < 2:
        raise ValueError(f"{pid}: fewer than two units pass the rate filter")
    trials = trials_all[trials_all["eid"] == eid]
    trials = trials[np.isfinite(trials["stimOn_times"].to_numpy(float))]
    starts = trials["intervals_0"].to_numpy(float)
    stops = trials["intervals_1"].to_numpy(float)
    ok = np.isfinite(starts) & np.isfinite(stops)
    trials = trials[ok]
    starts, stops = starts[ok], stops[ok]

    t0, t1 = window_s
    lo, hi = max(t0, float(starts.min())), min(t1, float(stops.max()))
    n_grid = int(math.floor((hi - lo) / BIN_S))
    grid_start = lo + np.arange(n_grid) * BIN_S
    centres = grid_start + BIN_S / 2
    in_trial = _interval_mask(centres, starts, stops)
    kept_idx = np.flatnonzero(in_trial)
    if kept_idx.size < 10 * BLOCK_S / BIN_S:
        raise ValueError(f"{pid}: only {kept_idx.size} trial bins in the window")

    spk_t = np.load(raw / "window_spikes_times.npy").astype(np.float64)
    spk_c = np.load(raw / "window_spikes_clusters.npy").astype(np.int64)
    sel = np.isin(spk_c, units)
    spk_t, spk_c = spk_t[sel], spk_c[sel]
    # Map absolute spike times to grid bins; keep only spikes in trial bins.
    grid_idx = np.floor((spk_t - lo) / BIN_S).astype(np.int64)
    keep_spike = (grid_idx >= 0) & (grid_idx < n_grid)
    keep_spike[keep_spike] = in_trial[grid_idx[keep_spike]]
    grid_idx, spk_t, spk_c = grid_idx[keep_spike], spk_t[keep_spike], spk_c[keep_spike]
    unit_of = np.searchsorted(units, spk_c)

    wheel = None
    wp, wt = raw / "alf___ibl_wheel.position.npy", raw / "alf___ibl_wheel.timestamps.npy"
    if wp.exists() and wt.exists():
        wheel = _wheel_columns(centres, np.load(wt).astype(np.float64), np.load(wp).astype(np.float64))
    trial_cols, task_names, speed0, vel0 = task_columns(n_grid, trials, wheel, centres)
    drift, drift_names = drift_columns(n_grid)

    # Keep the trial-containing bins only; compressed clock index = position in kept_idx.
    pos_in_kept = np.full(n_grid, -1, dtype=np.int64)
    pos_in_kept[kept_idx] = np.arange(kept_idx.size)
    counts_full = np.zeros((n_grid, units.size), dtype=np.int64)
    np.add.at(counts_full, (grid_idx, unit_of), 1)
    counts = counts_full[kept_idx]
    cov = np.column_stack([drift[kept_idx], trial_cols[kept_idx]])
    names = drift_names + tuple(task_names)
    group = tuple([GROUP_DRIFT] * drift.shape[1] + [GROUP_TASK] * trial_cols.shape[1])
    block, test, train = block_split(kept_idx.size)
    spk_compressed = pos_in_kept[grid_idx] * BIN_S + (spk_t - grid_start[grid_idx])
    ok_spk = pos_in_kept[grid_idx] >= 0
    return {
        "pid": pid, "split": split, "eid": eid, "probe": probe,
        "counts": counts, "cov": cov, "cov_names": np.array(names), "cov_group": np.array(group),
        "block": block, "test": test, "train": train, "unit_ids": units,
        "region": np.array(_regions(raw, probe, units), dtype=str),
        "contra_left": np.array(_contra_is_left(pid, units)),
        "spike_t_s": spk_compressed[ok_spk], "spike_u": unit_of[ok_spk],
        "wheel_speed": speed0[kept_idx], "wheel_vel": vel0[kept_idx],
        "n_good_units_total": np.array(n_good), "window_s": np.array(window_s),
    }


def _regions(raw: Path, probe: str, units: np.ndarray) -> list[str]:
    from simfactory.calibrate.extract import region_labels

    channels = np.load(raw / f"alf__{probe}__pykilosort__clusters.channels.npy").astype(np.int64)
    brain = np.load(raw / f"alf__{probe}__pykilosort__channels.brainLocationIds_ccf_2017.npy").astype(np.int64)
    atlas = brain[channels[units]]
    beryl, _ = region_labels(atlas)
    return [str(r) for r in beryl]


def cache_path(pid: str) -> Path:
    return CACHE_DIR / f"{pid}.npz"


def save_cache(payload: dict[str, Any]) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = cache_path(payload["pid"])
    arrays = {k: np.asarray(v) for k, v in payload.items() if k not in ("pid", "split", "eid", "probe")}
    arrays["meta"] = np.array(json.dumps({"pid": payload["pid"], "split": payload["split"], "eid": payload["eid"],
                                          "probe": payload["probe"]}))
    np.savez_compressed(path, **arrays)
    return path


def load_insertion(pid: str, allow_locked: bool = False) -> Insertion:
    """Cached insertion. Refuses any pid that is not calibration or validation (locked guard)."""
    rows = [r for r in json.loads(MANIFEST_PATH.read_text())["insertions"] if r["pid"] == pid]
    if not rows:
        raise KeyError(f"{pid} is not in the split manifest")
    split = rows[0]["split"]
    if split == _splits.LOCKED and not allow_locked:
        raise PermissionError("locked insertion: not loaded")
    if split not in SPLITS_USED:
        raise ValueError(f"{pid} has split {split!r}; only calibration and validation are analysed")
    z = np.load(cache_path(pid), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return Insertion(
        pid=pid, split=meta["split"], eid=meta["eid"], probe=meta["probe"],
        counts=z["counts"].astype(np.int64), cov=z["cov"].astype(np.float64),
        cov_names=tuple(str(x) for x in z["cov_names"]), cov_group=tuple(str(x) for x in z["cov_group"]),
        block=z["block"].astype(np.int64), test=z["test"].astype(bool), train=z["train"].astype(bool),
        unit_ids=z["unit_ids"].astype(np.int64), region=tuple(str(x) for x in z["region"]),
        contra_left=bool(z["contra_left"]), spike_t_s=z["spike_t_s"].astype(np.float64),
        spike_u=z["spike_u"].astype(np.int64), wheel_speed=z["wheel_speed"].astype(np.float64),
        wheel_vel=z["wheel_vel"].astype(np.float64), n_good_units_total=int(z["n_good_units_total"]),
        window_s=tuple(float(x) for x in z["window_s"]),
    )


def analysis_pids() -> list[tuple[str, str]]:
    """(pid, split) for the fetch_selection calibration and validation insertions, guarded against locked rows."""
    manifest = json.loads(MANIFEST_PATH.read_text())
    by_pid = {r["pid"]: r for r in manifest["insertions"]}
    out: list[tuple[str, str]] = []
    for key, split in (("calibration", _splits.CALIBRATION), ("validation", _splits.VALIDATION)):
        for pid in manifest["fetch_selection"][key]:
            if by_pid[pid]["split"] != split:
                raise ValueError(f"{pid} is listed as {key} but its split is {by_pid[pid]['split']}")
            out.append((pid, split))
    return out


def build_all(pids: list[tuple[str, str]] | None = None) -> list[str]:
    """Build caches for every analysed insertion. Requires pandas (data/calib-venv)."""
    import pandas as pd

    manifest = json.loads(MANIFEST_PATH.read_text())
    by_pid = {r["pid"]: r for r in manifest["insertions"]}
    fetch = {s["pid"]: s for s in json.loads(FETCH_RESULTS_PATH.read_text())["sessions"]}
    pairs = pids or analysis_pids()
    eids = {by_pid[pid]["eid"] for pid, _ in pairs}
    trials_all = pd.read_parquet(RAW_DIR / "trials.pqt")
    trials_all = trials_all[trials_all["eid"].isin(eids)]   # analysed sessions only; locked rows never kept
    done: list[str] = []
    for pid, split in pairs:
        row = by_pid[pid]
        window = fetch[pid]["window"]
        payload = build_insertion(pid, split, row["eid"], row["probe"],
                                  (float(window["start_s"]), float(window["stop_s"])), trials_all)
        payload.update({"split": split, "eid": row["eid"], "probe": row["probe"]})
        save_cache(payload)
        done.append(pid)
    return done


def main() -> None:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        print(json.dumps(build_all()))
    else:
        print(json.dumps([p for p, _ in analysis_pids()]))


if __name__ == "__main__":
    main()
