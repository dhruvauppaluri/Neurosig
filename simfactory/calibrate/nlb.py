"""Reference motor recordings (DANDI / Neural Latents Benchmark NWB files) for structural comparison only.

Monkey Utah-array data read here informs or checks latent motor structure. It never enters a mouse waveform,
noise or rate prior. ``load_recording`` returns a plain container of spike times, unit ids and behaviour that
``simfactory.kinematics`` consumes.

``HttpRangeFile`` is a seekable, read-only file-like object over an HTTP(S) URL. It fetches fixed-size blocks with
``Range`` requests, caches them, and enforces a hard byte budget, so h5py can read a large NWB file without
downloading all of it. Every fetched byte range is recorded for the ledger.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import urllib.request
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simfactory.calibrate import splits
from simfactory.kinematics import PERMUTATIONS

REPO = splits.REPO
NLB_DIR = REPO / "data" / "simfactory" / "nlb"
LEDGER_PATH = NLB_DIR / "ledger.json"
DEFAULT_BLOCK_BYTES = 1 << 20
AREA2_BUDGET_BYTES = 150 * (1 << 20)
MC_MAZE_URL = "https://dandiarchive.s3.amazonaws.com/blobs/7f4/e60/7f4e60f3-2184-4e68-ace1-504a2e564939"
AREA2_URL = "https://dandiarchive.s3.amazonaws.com/blobs/a28/c9d/a28c9d7d-1b7c-4e6d-a9d3-bfa6fbb47405"
MC_MAZE_FILE = NLB_DIR / "mc_maze_small_train.nwb"
AREA2_FILE_NAME = "area2_bump_train.nwb"

Opener = Callable[[urllib.request.Request], Any]


class BudgetExceededError(RuntimeError):
    """A read would fetch more bytes than the configured budget allows."""


class RangeError(RuntimeError):
    """The server did not honour a Range request (it returned the whole file or a wrong length)."""


def _default_opener(request: urllib.request.Request) -> Any:
    return urllib.request.urlopen(request, timeout=120)


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP byte ranges, with block cache and a hard budget.

    ``bytes_fetched`` counts payload bytes only. ``ranges`` lists every fetched (start, stop_inclusive) pair.
    """

    def __init__(self, url: str, *, block_bytes: int = DEFAULT_BLOCK_BYTES, budget_bytes: int = AREA2_BUDGET_BYTES,
                 opener: Opener | None = None, size: int | None = None) -> None:
        super().__init__()
        if block_bytes <= 0:
            raise ValueError("block_bytes must be positive")
        self.url = url
        self.block_bytes = int(block_bytes)
        self.budget_bytes = int(budget_bytes)
        self._opener = opener or _default_opener
        self._pos = 0
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        self.bytes_fetched = 0
        self.n_requests = 0
        self.ranges: list[tuple[int, int]] = []
        self.size = int(size) if size is not None else self._head_size()

    def _head_size(self) -> int:
        request = urllib.request.Request(self.url, method="HEAD")
        with self._opener(request) as response:
            length = response.headers.get("Content-Length")
        if length is None:
            raise RangeError(f"HEAD {self.url} returned no Content-Length")
        return int(length)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new = int(offset)
        elif whence == io.SEEK_CUR:
            new = self._pos + int(offset)
        elif whence == io.SEEK_END:
            new = self.size + int(offset)
        else:
            raise ValueError(f"invalid whence {whence}")
        if new < 0:
            raise ValueError("negative seek position")
        self._pos = new
        return self._pos

    def _fetch_block(self, index: int) -> bytes:
        if index in self._blocks:
            self._blocks.move_to_end(index)
            return self._blocks[index]
        start = index * self.block_bytes
        stop = min(start + self.block_bytes, self.size) - 1
        length = stop - start + 1
        if self.bytes_fetched + length > self.budget_bytes:
            raise BudgetExceededError(
                f"fetching bytes {start}-{stop} would exceed budget {self.budget_bytes} "
                f"(already fetched {self.bytes_fetched})")
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{stop}"})
        with self._opener(request) as response:
            status = getattr(response, "status", 206)
            data = response.read()
        if status != 206 or len(data) != length:
            raise RangeError(f"range {start}-{stop}: status {status}, got {len(data)} bytes, expected {length}")
        self.n_requests += 1
        self.bytes_fetched += length
        self.ranges.append((start, stop))
        self._blocks[index] = data
        return data

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        want = len(view)
        if want == 0 or self._pos >= self.size:
            return 0
        end = min(self._pos + want, self.size)
        written = 0
        while self._pos < end:
            index = self._pos // self.block_bytes
            offset = self._pos - index * self.block_bytes
            block = self._fetch_block(index)
            take = min(len(block) - offset, end - self._pos)
            view[written:written + take] = block[offset:offset + take]
            written += take
            self._pos += take
        return written

    def stats(self) -> dict[str, Any]:
        return {"url": self.url, "size_bytes": self.size, "bytes_fetched": self.bytes_fetched,
                "n_requests": self.n_requests, "budget_bytes": self.budget_bytes,
                "block_bytes": self.block_bytes, "ranges": [list(r) for r in self.ranges]}


@dataclass(frozen=True)
class MotorRecording:
    """Spikes and behaviour of one reference session. Times are seconds on one clock."""

    name: str
    species: str
    recording_type: str
    area: str
    task: str
    behaviour: str
    spike_times_s: np.ndarray
    unit_ids: np.ndarray
    n_units: int
    t_start_s: float
    t_stop_s: float
    behaviour_time_s: np.ndarray
    hand_pos: np.ndarray             # [T, 2] (x, y)
    hand_vel: np.ndarray             # [T, 2]
    trials: dict[str, np.ndarray] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- ledger

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_ledger(entry: dict[str, Any], ledger_path: Path = LEDGER_PATH) -> None:
    """Add or replace one entry (keyed by ``name``) in the NLB ledger JSON."""
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
    else:
        ledger = {"entries": []}
    ledger["entries"] = [e for e in ledger["entries"] if e.get("name") != entry["name"]] + [entry]
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")


# ----------------------------------------------------------------------------- NWB readers

def _unit_spikes(spike_times: np.ndarray, index_end: np.ndarray) -> list[np.ndarray]:
    """NWB ragged table: ``index_end[i]`` is the cumulative end offset of unit i."""
    starts = np.concatenate([[0], np.asarray(index_end[:-1], dtype=np.int64)])
    ends = np.asarray(index_end, dtype=np.int64)
    return [np.asarray(spike_times[s:e], dtype=np.float64) for s, e in zip(starts, ends)]


def _flatten_units(per_unit: list[np.ndarray], keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    kept = [per_unit[i] for i in np.flatnonzero(keep)]
    n = len(kept)
    if n == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64), 0
    times = np.concatenate(kept)
    ids = np.concatenate([np.full(arr.size, k, dtype=np.int64) for k, arr in enumerate(kept)])
    order = np.argsort(times, kind="stable")
    return times[order], ids[order], n


def read_mc_maze(path: Path, source: dict[str, Any]) -> MotorRecording:
    """NLB MC_Maze_Small train file (monkey Jenkins, M1/PMd, delayed reaching, centre-out-like mazes)."""
    import h5py

    with h5py.File(path, "r") as f:
        spikes = f["units/spike_times"][:]
        per_unit = _unit_spikes(spikes, f["units/spike_times_index"][:])
        times, ids, n = _flatten_units(per_unit, np.ones(len(per_unit), dtype=bool))
        bt = f["processing/behavior/hand_pos/timestamps"][:]
        pos = f["processing/behavior/hand_pos/data"][:]
        vel = f["processing/behavior/hand_vel/data"][:]
        vel_t = f["processing/behavior/hand_vel/timestamps"][:]
        if vel_t.shape != bt.shape or not np.allclose(vel_t, bt):
            vel = np.stack([np.interp(bt, vel_t, vel[:, k]) for k in range(2)], axis=1)
        trial_names = {"start_s": "intervals/trials/start_time", "stop_s": "intervals/trials/stop_time",
                       "target_on_s": "intervals/trials/target_on_time", "go_cue_s": "intervals/trials/go_cue_time",
                       "move_onset_s": "intervals/trials/move_onset_time", "success": "intervals/trials/success"}
        trials = {k: np.asarray(f[v][:]) for k, v in trial_names.items()}
        trials["success"] = trials["success"].astype(bool)
    return MotorRecording(
        name="MC_Maze_Small", species="rhesus macaque (monkey Jenkins)", recording_type="Utah array, spiking units",
        area="M1 / PMd (units as provided in the NLB file, incl. heldout flag ignored)",
        task="delayed reaching in mazes (target_on -> go cue -> move onset)",
        behaviour="hand position and velocity (2-D, cm, 1 kHz)", spike_times_s=times, unit_ids=ids, n_units=n,
        t_start_s=float(bt[0]), t_stop_s=float(bt[-1]), behaviour_time_s=bt, hand_pos=pos, hand_vel=vel,
        trials=trials, source=source)


def read_area2_bump(path_or_file: Any, source: dict[str, Any]) -> MotorRecording:
    """DANDI 000127 Area2_Bump (monkey Han): centre-out reaching with bumps during the hold. Reads units, trials,
    hand position and velocity only (force, joint and muscle datasets are not needed for this analysis)."""
    import h5py

    with h5py.File(path_or_file, "r") as f:
        spikes = f["units/spike_times"][:]
        per_unit = _unit_spikes(spikes, f["units/spike_times_index"][:])
        times, ids, n = _flatten_units(per_unit, np.ones(len(per_unit), dtype=bool))
        pos_ds = f["processing/behavior/hand_pos/data"]
        vel_ds = f["processing/behavior/hand_vel/data"]
        rate = float(f["processing/behavior/hand_pos/starting_time"].attrs["rate"])
        t0 = float(f["processing/behavior/hand_pos/starting_time"][()])
        pos = pos_ds[:]
        vel = vel_ds[:]
        bt = t0 + np.arange(pos.shape[0]) / rate
        trials: dict[str, np.ndarray] = {}
        for key in ("start_time", "stop_time", "target_on_time", "go_cue_time", "move_onset_time", "bump_time"):
            trials[key.replace("_time", "_s")] = np.asarray(f[f"intervals/trials/{key}"][:], dtype=np.float64)
        trials["result"] = np.asarray(f["intervals/trials/result"][:]).astype(str)
        trials["ctr_hold_bump"] = np.asarray(f["intervals/trials/ctr_hold_bump"][:]).astype(bool)
        trials["target_dir"] = np.asarray(f["intervals/trials/target_dir"][:], dtype=np.float64)
    return MotorRecording(
        name="Area2_Bump", species="rhesus macaque (monkey Han)", recording_type="Utah array, spiking units",
        area="area 2 (somatosensory cortex)",
        task="centre-out reaching with mechanical bumps during the centre hold (active-passive)",
        behaviour="hand position and velocity (2-D, cm, 1 kHz)", spike_times_s=times, unit_ids=ids, n_units=n,
        t_start_s=float(bt[0]), t_stop_s=float(bt[-1]), behaviour_time_s=bt, hand_pos=pos, hand_vel=vel,
        trials=trials, source=source)


def load_mc_maze(path: Path = MC_MAZE_FILE) -> MotorRecording:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; download it from {MC_MAZE_URL}")
    source = {"url": MC_MAZE_URL, "dandiset": "000140", "licence": "CC-BY-4.0", "bytes": path.stat().st_size,
              "sha256": sha256_file(path), "local_path": str(path.relative_to(REPO))}
    return read_mc_maze(path, source)


def open_area2_range(url: str = AREA2_URL, budget_bytes: int = AREA2_BUDGET_BYTES) -> HttpRangeFile:
    return HttpRangeFile(url, budget_bytes=budget_bytes)


def load_area2_bump_remote(url: str = AREA2_URL, budget_bytes: int = AREA2_BUDGET_BYTES) -> MotorRecording:
    reader = open_area2_range(url, budget_bytes)
    try:
        rec = read_area2_bump(reader, {"url": url, "dandiset": "000127", "licence": "CC-BY-4.0",
                                       "bytes": reader.size, "transfer": "HTTP range reads, see stats"})
    finally:
        reader.close()
    return MotorRecording(**{**rec.__dict__, "source": {**rec.source, "range_stats": reader.stats()}})


# ----------------------------------------------------------------------------- comparison inputs

MATCHED_DURATION_S = 240.0
N_SUBSAMPLE_DRAWS = 5
IBL_WINDOW_START_S = 600.0
IBL_WINDOW_S = 300.0
IBL_GOOD_LABEL = 1.0
IBL_RAW_DIR = REPO / "data" / "simfactory" / "raw" / "ibl"
IBL_REQUIRED_FILES = ("window_spikes_times.npy", "window_spikes_clusters.npy", "alf___ibl_wheel.position.npy",
                      "alf___ibl_wheel.timestamps.npy")
IBL_CLUSTERS = REPO / "data" / "simfactory" / "raw" / "clusters.pqt"
IBL_TRIALS = REPO / "data" / "simfactory" / "raw" / "trials.pqt"
SYNTH_SEEDS = (1, 2, 3, 4, 5)
SYNTH_MODES = ("reach", "ibl_wheel", "paw")
SYNTH_PRIORS = ("placeholder", "ibl_v1")     # placeholder = first set; ibl_v1 = IBL-calibrated refit (digest below)
IBL_V1_DIGEST = "c6b68ad00b9d21ce"
SYNTH_DENSITY = 5.0
ARM_LOOK_S = 0.2                 # direction = hand displacement from move onset to move onset + 0.2 s


@dataclass(frozen=True)
class SummaryInput:
    """Everything ``structure_summary`` needs, on a clock starting at 0, cut to the matched duration."""

    name: str
    group: str                    # "monkey_nlb", "monkey_dandi", "synthetic_<mode>", "ibl_real"
    times_s: np.ndarray
    unit_ids: np.ndarray
    n_units: int
    behaviour_time_s: np.ndarray
    velocity: np.ndarray
    trials: dict[str, np.ndarray]
    meta: dict[str, str] = field(default_factory=dict)


def _hand_direction(bt: np.ndarray, pos: np.ndarray, move: np.ndarray) -> np.ndarray:
    """Direction (rad) of the hand displacement from move onset to move onset + ARM_LOOK_S; NaN if undefined."""
    a = np.stack([np.interp(move, bt, pos[:, k]) for k in range(2)], axis=1)
    b = np.stack([np.interp(move + ARM_LOOK_S, bt, pos[:, k]) for k in range(2)], axis=1)
    d = b - a
    out = np.arctan2(d[:, 1], d[:, 0])
    return np.where(np.hypot(d[:, 0], d[:, 1]) > 1e-6, out, np.nan)


def _cut_trials(trials: dict[str, np.ndarray], duration: float) -> dict[str, np.ndarray]:
    on = np.asarray(trials["target_on_s"], dtype=np.float64)
    mv = np.asarray(trials["move_onset_s"], dtype=np.float64)
    go = np.asarray(trials["go_cue_s"], dtype=np.float64)
    keep = np.isfinite(on) & (on >= 0.0) & (np.where(np.isfinite(mv), mv + 0.2, 0.0) < duration) & (go < duration)
    return {k: np.asarray(v)[keep] for k, v in trials.items()}


def _recording_input(rec: MotorRecording, keep_trials: np.ndarray | None, group: str) -> SummaryInput:
    t0 = float(rec.behaviour_time_s[0])
    times = rec.spike_times_s - t0
    bt = rec.behaviour_time_s - t0
    trials = {k: np.asarray(v, dtype=np.float64) for k, v in rec.trials.items()
              if k in ("target_on_s", "go_cue_s", "move_onset_s")}
    if keep_trials is not None:
        trials = {k: v[keep_trials] for k, v in trials.items()}
    trials["direction_rad"] = _hand_direction(bt, rec.hand_pos, trials["move_onset_s"])
    trials = _cut_trials(trials, MATCHED_DURATION_S)
    return SummaryInput(name=rec.name, group=group, times_s=times, unit_ids=rec.unit_ids, n_units=rec.n_units,
                        behaviour_time_s=bt, velocity=rec.hand_vel, trials=trials,
                        meta={"species": rec.species, "recording_type": rec.recording_type, "area": rec.area,
                              "task": rec.task, "behaviour": rec.behaviour})


def mc_maze_input(rec: MotorRecording) -> SummaryInput:
    success = np.asarray(rec.trials["success"], dtype=bool)
    return _recording_input(rec, success, "monkey_nlb")


def area2_input(rec: MotorRecording) -> SummaryInput:
    """Successful, unperturbed trials only (bump trials are excluded from the prep/move epochs)."""
    keep = (np.asarray(rec.trials["result"]) == "R") & (~np.asarray(rec.trials["ctr_hold_bump"], dtype=bool))
    return _recording_input(rec, keep, "monkey_dandi")


def load_ibl_session(pid: str, raw_dir: Path = IBL_RAW_DIR, clusters: Path = IBL_CLUSTERS,
                     trials_path: Path = IBL_TRIALS) -> SummaryInput:
    """One calibration-split IBL insertion: window spikes (session clock), wheel velocity, trial events.

    Window spikes and wheel timestamps are both on the session main clock, so no probe-clock conversion is
    needed here (AGENTS.md's clock rule concerns comparisons against raw samples, which this does not make).
    """
    import pandas as pd

    from simfactory.calibrate import splits

    rows = [r for r in splits.load_split(splits.CALIBRATION) + splits.load_split(splits.VALIDATION)
            if r.get("pid") == pid]
    if not rows:
        raise PermissionError(f"{pid} is not in the calibration or validation split; it is not loaded")
    d = raw_dir / pid
    spike_t = np.load(d / "window_spikes_times.npy").astype(np.float64)
    spike_c = np.load(d / "window_spikes_clusters.npy").astype(np.int64)
    metric_files = sorted(d.glob("alf__probe*__pykilosort__clusters.metrics.pqt"))   # probe00 or probe01
    if len(metric_files) != 1:
        raise FileNotFoundError(f"{pid}: expected one clusters.metrics table, found {len(metric_files)}")
    metrics = pd.read_parquet(metric_files[0])
    good = np.asarray(metrics["label"].values) == IBL_GOOD_LABEL
    if spike_t.size and (spike_t.min() < IBL_WINDOW_START_S or spike_t.max() >= IBL_WINDOW_START_S + IBL_WINDOW_S):
        raise ValueError(f"{pid}: window spikes fall outside the {IBL_WINDOW_S:.0f} s window")
    remap = np.full(good.size, -1, dtype=np.int64)
    remap[good] = np.arange(int(good.sum()))
    ids = np.where((spike_c >= 0) & (spike_c < good.size), remap[np.clip(spike_c, 0, good.size - 1)], -1)
    keep = ids >= 0
    t_rel = spike_t[keep] - IBL_WINDOW_START_S
    eid = str(pd.read_parquet(clusters, columns=["pid", "eid"]).query("pid == @pid")["eid"].iloc[0])
    pos_raw = np.load(d / "alf___ibl_wheel.position.npy").astype(np.float64)
    ts_raw = np.load(d / "alf___ibl_wheel.timestamps.npy").astype(np.float64)
    ts, first = np.unique(ts_raw, return_index=True)       # strictly increasing clock; duplicates would give 1/0
    pos = pos_raw[first]
    vel = np.gradient(pos, ts)
    sel = (ts >= IBL_WINDOW_START_S) & (ts < IBL_WINDOW_START_S + IBL_WINDOW_S)
    tr = pd.read_parquet(trials_path).query("eid == @eid")
    on = tr["stimOn_times"].to_numpy(dtype=np.float64) - IBL_WINDOW_START_S
    go = tr["goCue_times"].to_numpy(dtype=np.float64) - IBL_WINDOW_START_S
    mv = tr["firstMovement_times"].to_numpy(dtype=np.float64) - IBL_WINDOW_START_S
    in_win = (on >= 0.0) & (on < IBL_WINDOW_S)
    trials = {"target_on_s": on[in_win], "go_cue_s": go[in_win], "move_onset_s": mv[in_win],
              "direction_rad": np.full(int(in_win.sum()), np.nan)}
    trials = _cut_trials(trials, MATCHED_DURATION_S)
    split = rows[0]["split"]
    return SummaryInput(name=f"IBL {pid[:8]}", group=f"ibl_real [{split} split]", times_s=t_rel, unit_ids=ids[keep],
                        n_units=int(good.sum()), behaviour_time_s=ts[sel] - IBL_WINDOW_START_S,
                        velocity=vel[sel], trials=trials,
                        meta={"species": "mouse (IBL)", "recording_type": "Neuropixels 1.0, KS2 sorter",
                              "area": "brain-wide (Beryl regions of the calibration insertion)",
                              "task": "IBL two-alternative visual choice (stimulus -> wheel response)",
                              "behaviour": "wheel velocity (rad/s, 1-D)", "eid": eid, "split": split})


def synthetic_input(seed: int, mode: str, priors: str = "placeholder") -> SummaryInput:
    from simfactory.config import BehaviorConfig, FactoryConfig, PopulationConfig, ProbeConfig
    from simfactory.generate import generate_session

    cfg = FactoryConfig(duration_s=300.0, probe=ProbeConfig(kind="np1_32"), behavior=BehaviorConfig(mode=mode),
                        population=PopulationConfig(density_scale=SYNTH_DENSITY), priors=priors)
    session = generate_session(cfg, seed)
    beh = session.behavior
    vals = beh.series.values
    bt = beh.series.t_s
    if mode == "reach":
        velocity = np.stack([np.gradient(vals["paw_x_mm"], beh.series.dt_s),
                             np.gradient(vals["paw_y_mm"], beh.series.dt_s)], axis=1)
        pos = np.stack([vals["paw_x_mm"], vals["paw_y_mm"]], axis=1)
    elif mode == "paw":
        velocity = np.stack([np.gradient(vals["paw_x_mm"], beh.series.dt_s),
                             np.gradient(vals["paw_y_mm"], beh.series.dt_s)], axis=1)
        pos = np.stack([vals["paw_x_mm"], vals["paw_y_mm"]], axis=1)
    else:
        velocity = vals["wheel_velocity_rad_s"]
        pos = None
    tr = beh.trials
    trials = {"target_on_s": tr["stim_on_s"], "go_cue_s": tr["go_cue_s"], "move_onset_s": tr["first_move_s"]}
    if pos is not None:
        trials["direction_rad"] = _hand_direction(bt, pos, trials["move_onset_s"])
    else:
        trials["direction_rad"] = np.full(tr["stim_on_s"].size, np.nan)
    trials = _cut_trials(trials, MATCHED_DURATION_S)
    spikes = session.spikes
    return SummaryInput(name=f"synthetic {mode} seed {seed} [{priors}]", group=f"synthetic_{mode} [{priors}]",
                        times_s=np.asarray(spikes.times_s, dtype=np.float64),
                        unit_ids=np.asarray(spikes.neuron_id, dtype=np.int64), n_units=len(session.neurons),
                        behaviour_time_s=bt, velocity=velocity, trials=trials,
                        meta={"species": "mouse (simulated)", "recording_type": "simulated Neuropixels-like units",
                              "area": "simulated regions (placement from priors)", "task": mode,
                              "behaviour": "paw/hand 2-D velocity" if mode in ("reach", "paw")
                              else "wheel velocity (rad/s, 1-D)",
                              "priors": priors, "priors_digest": session.provenance["priors"]["digest"]
                              if isinstance(session.provenance.get("priors"), dict) and "digest" in
                              session.provenance["priors"] else "see provenance"})


def _clip_to(inp: SummaryInput, duration: float) -> SummaryInput:
    """Restrict spikes and behaviour to [0, duration) so every dataset has the same number of bins."""
    keep_s = inp.times_s < duration
    keep_b = inp.behaviour_time_s < duration
    return SummaryInput(name=inp.name, group=inp.group, times_s=inp.times_s[keep_s], unit_ids=inp.unit_ids[keep_s],
                        n_units=inp.n_units, behaviour_time_s=inp.behaviour_time_s[keep_b],
                        velocity=inp.velocity[keep_b], trials=inp.trials, meta=inp.meta)


AREA2_EXTRACT = NLB_DIR / "area2_bump_extract.npz"
REPORT_JSON = REPO / "reports" / "simfactory" / "kinematics.json"
REPORT_MD = REPO / "reports" / "simfactory" / "kinematics.md"
MD_BEGIN = "<!-- BEGIN GENERATED TABLES -->"
MD_END = "<!-- END GENERATED TABLES -->"
METRICS = ("best_lag_s", "best_r2", "decode_r2", "decode_null_r2_median", "decode_null_r2_p95", "decode_p_value",
           "peak_velocity_gain", "frac_prep_modulated", "frac_move_modulated", "prep_move_tuning_corr",
           "participation_ratio", "top10_variance_fraction")


def _load_area2_cached(url: str = AREA2_URL) -> MotorRecording:
    """Area2_Bump arrays are extracted once (ranges logged in the ledger) and reused from an .npz in data/."""
    if AREA2_EXTRACT.exists():
        z = np.load(AREA2_EXTRACT, allow_pickle=False)
        trials = {k[len("trial_"):]: z[k] for k in z.files if k.startswith("trial_")}
        meta = json.loads(str(z["meta"]))
        return MotorRecording(
            name="Area2_Bump", species="rhesus macaque (monkey Han)", recording_type="Utah array, spiking units",
            area="area 2 (somatosensory cortex)",
            task="centre-out reaching with mechanical bumps during the centre hold (active-passive)",
            behaviour="hand position and velocity (2-D, cm, 1 kHz)", spike_times_s=z["spike_times_s"],
            unit_ids=z["unit_ids"], n_units=int(meta["n_units"]), t_start_s=float(z["behaviour_time_s"][0]),
            t_stop_s=float(z["behaviour_time_s"][-1]), behaviour_time_s=z["behaviour_time_s"],
            hand_pos=z["hand_pos"], hand_vel=z["hand_vel"], trials=trials, source=meta["source"])
    rec = load_area2_bump_remote(url)
    arrays = {"spike_times_s": rec.spike_times_s, "unit_ids": rec.unit_ids, "behaviour_time_s": rec.behaviour_time_s,
              "hand_pos": rec.hand_pos, "hand_vel": rec.hand_vel}
    arrays.update({f"trial_{k}": np.asarray(v) for k, v in rec.trials.items()})
    arrays["meta"] = np.array(json.dumps({"n_units": rec.n_units, "source": rec.source}))
    NLB_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(AREA2_EXTRACT, **arrays)
    update_ledger({"name": "area2_bump_extract", "path": str(AREA2_EXTRACT.relative_to(REPO)),
                   "bytes": AREA2_EXTRACT.stat().st_size, "sha256": sha256_file(AREA2_EXTRACT),
                   "source": rec.source})
    return rec


def _metrics(res: dict[str, Any]) -> dict[str, float]:
    prof, ep, dec, dim = res["lag_profile"], res["epochs"], res["decode_velocity"], res["dimensionality"]
    return {"best_lag_s": prof["best_lag_s"], "best_r2": prof["best_r2"],
            "decode_r2": dec.get("r2", float("nan")), "decode_null_r2_median": dec.get("null_r2_median", float("nan")),
            "decode_null_r2_p95": dec.get("null_r2_p95", float("nan")),
            "decode_p_value": dec.get("p_value", float("nan")),
            "peak_velocity_gain": dec.get("peak_velocity_gain", float("nan")),
            "frac_prep_modulated": ep.get("frac_prep_modulated", float("nan")),
            "frac_move_modulated": ep.get("frac_move_modulated", float("nan")),
            "prep_move_tuning_corr": ep.get("prep_move_tuning_corr", float("nan")),
            "participation_ratio": dim.get("participation_ratio", float("nan")),
            "top10_variance_fraction": dim.get("top10_variance_fraction", float("nan"))}


def _stats(values: list[float]) -> dict[str, float | int]:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "min": float("nan"), "max": float("nan")}
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def run_comparison(n_draws: int = N_SUBSAMPLE_DRAWS, permutations: int = PERMUTATIONS) -> dict[str, Any]:
    from simfactory import kinematics as kin

    inputs: list[SummaryInput] = []
    for name, path in (("dandiset_000140.yaml", NLB_DIR / "dandiset_000140.yaml"),
                       ("dandiset_000127.yaml", NLB_DIR / "dandiset_000127.yaml")):
        if path.exists():
            update_ledger({"name": name, "path": str(path.relative_to(REPO)), "bytes": path.stat().st_size,
                           "sha256": sha256_file(path), "url": f"https://dandiarchive.s3.amazonaws.com/dandisets/"
                           f"{name[9:15]}/draft/dandiset.yaml"})
    mc = load_mc_maze()
    update_ledger({"name": "mc_maze_small_train", "path": mc.source["local_path"], "bytes": mc.source["bytes"],
                   "sha256": mc.source["sha256"], "url": MC_MAZE_URL, "dandiset": "000140",
                   "licence": "CC-BY-4.0"})
    inputs.append(mc_maze_input(mc))
    area2 = _load_area2_cached()
    inputs.append(area2_input(area2))
    skipped_ibl: list[str] = []
    for d in sorted(p for p in IBL_RAW_DIR.iterdir() if p.is_dir()):
        if _ibl_dir_complete(d):
            inputs.append(load_ibl_session(d.name))
        else:
            skipped_ibl.append(d.name)
    for priors in SYNTH_PRIORS:
        for mode in SYNTH_MODES:
            for seed in SYNTH_SEEDS:
                inputs.append(synthetic_input(seed, mode, priors))
    clipped = [_clip_to(x, MATCHED_DURATION_S) for x in inputs]
    n_match = min(x.n_units for x in clipped)
    rows: list[dict[str, Any]] = []
    for idx, (raw, inp) in enumerate(zip(inputs, clipped)):
        print(f"[{idx + 1}/{len(inputs)}] {inp.name}: units {inp.n_units} -> {n_match}", flush=True)
        draws = []
        for d in range(n_draws):
            seed = 1000 * d + idx
            times, ids, n = kin.subsample_units(inp.times_s, inp.unit_ids, inp.n_units, n_match, seed)
            res = kin.structure_summary(times, ids, n, MATCHED_DURATION_S, inp.behaviour_time_s, inp.velocity,
                                        inp.trials, bin_s=kin.DEFAULT_BIN_S, seed=seed,
                                        permutations=permutations)
            draws.append(_metrics(res))
            if d == 0:
                first = res
        rows.append({"name": inp.name, "group": inp.group, "meta": inp.meta, "n_units_full": raw.n_units,
                     "n_units_matched": n_match, "duration_s": MATCHED_DURATION_S,
                     "n_trials": {k: first["epochs"].get("n_trials", {}).get(k, 0)
                                  for k in ("baseline", "prep", "move")} if first["epochs"].get("available") else {},
                     "n_bins": first["n_bins"], "draws": draws,
                     "draw_summary": {m: _stats([x[m] for x in draws]) for m in METRICS}})
    groups: dict[str, dict[str, Any]] = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        members = [r for r in rows if r["group"] == group]
        per_input = {m: [r["draw_summary"][m]["mean"] for r in members] for m in METRICS}
        groups[group] = {"n_inputs": len(members), "across_inputs": {m: _stats(per_input[m]) for m in METRICS}}
    return {"skipped_ibl_incomplete": skipped_ibl, "matched": {"n_units": n_match, "duration_s": MATCHED_DURATION_S, "bin_s": kin.DEFAULT_BIN_S,
                        "n_bins": int(round(MATCHED_DURATION_S / kin.DEFAULT_BIN_S)), "subsample_draws": n_draws,
                        "permutations": permutations, "ridge_lambda": kin.RIDGE_LAMBDA,
                        "decode_shifts": kin.DEFAULT_SHIFTS, "decode_lags_s": list(kin.DECODE_LAGS_S)},
            "inputs": rows, "groups": groups,
            "priors": {"placeholder": "simfactory/priors/placeholder.json (group names end in [placeholder])",
                       "ibl_v1": {"file": "simfactory/priors/ibl_v1.json", "digest": IBL_V1_DIGEST,
                                  "file_sha256": sha256_file(REPO / "simfactory" / "priors" / "ibl_v1.json")}},
            "execution": {"workers": 1, "OPENBLAS_NUM_THREADS": "1 (set in the command line)"},
            "mc_maze_source": {"url": MC_MAZE_URL, "dandiset": "000140", "licence": "CC-BY-4.0"},
            "area2_source": {"url": AREA2_URL, "dandiset": "000127", "licence": "CC-BY-4.0",
                             "range_stats": area2.source.get("range_stats", {})}}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not serialisable: {type(obj)}")


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def render_tables(result: dict[str, Any]) -> str:
    def fmt(x: Any, digits: int = 3) -> str:
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return "n/a"
        return f"{x:.{digits}f}"

    lines = ["### Datasets", "", "| dataset | group | species | recording | area | task | behaviour | units (full -> matched) | trials (prep / move) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in result["inputs"]:
        m = r["meta"]
        tr = r["n_trials"]
        lines.append(f"| {r['name']} | {r['group']} | {m.get('species', '')} | {m.get('recording_type', '')} | "
                     f"{m.get('area', '')} | {m.get('task', '')} | {m.get('behaviour', '')} | "
                     f"{r['n_units_full']} -> {r['n_units_matched']} | "
                     f"{tr.get('prep', 'n/a')} / {tr.get('move', 'n/a')} |")
    lines += ["", "### Group summaries (mean over inputs; sd across inputs; matched units and 240 s)", "",
              "| group | n | best lag (s) | best R2 (lag) | decode R2 | null R2 median | null R2 p95 | peak gain | "
              "prep frac | move frac | prep-move tuning r | PR | top-10 var |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for group, g in result["groups"].items():
        a = g["across_inputs"]

        def cell(metric: str, digits: int = 3) -> str:
            s = a[metric]
            if s["n"] == 0:
                return "n/a"
            if s["n"] == 1:
                return fmt(s["mean"], digits)
            return f"{fmt(s['mean'], digits)} ± {fmt(s['sd'], digits)}"

        lines.append(f"| {group} | {g['n_inputs']} | {cell('best_lag_s')} | {cell('best_r2')} | {cell('decode_r2')} "
                     f"| {cell('decode_null_r2_median')} | {cell('decode_null_r2_p95')} | "
                     f"{cell('peak_velocity_gain')} | {cell('frac_prep_modulated')} | {cell('frac_move_modulated')} | "
                     f"{cell('prep_move_tuning_corr')} | {cell('participation_ratio', 1)} | "
                     f"{cell('top10_variance_fraction')} |")
    lines += ["", "### Per input (mean over subsample draws; sd in brackets)", "",
              "| input | decode R2 | decode p | peak gain | best lag (s) | prep frac | move frac | "
              "prep-move r | PR |", "|---|---|---|---|---|---|---|---|---|"]
    for r in result["inputs"]:
        s = r["draw_summary"]

        def pair(metric: str, digits: int = 3) -> str:
            return f"{fmt(s[metric]['mean'], digits)} ({fmt(s[metric]['sd'], digits)})"

        lines.append(f"| {r['name']} | {pair('decode_r2')} | {fmt(s['decode_p_value']['mean'], 3)} | "
                     f"{pair('peak_velocity_gain')} | {pair('best_lag_s', 3)} | {pair('frac_prep_modulated')} | "
                     f"{pair('frac_move_modulated')} | {pair('prep_move_tuning_corr')} | "
                     f"{pair('participation_ratio', 1)} |")
    if result.get("dimensionality_null"):
        lines += ["", "### Participation ratio against a direction-label shuffle (20 shuffles, 60 units, 240 s)", "",
                  "| input | PR (real) | PR null median | null p05-p95 | real minus null median |", "|---|---|---|---|---|"]
        for name, d in result["dimensionality_null"].items():
            if not d.get("available"):
                continue
            lines.append(f"| {name} | {fmt(d['participation_ratio'], 1)} | {fmt(d['null_pr_median'], 1)} | "
                         f"{fmt(d['null_pr_p05'], 1)}-{fmt(d['null_pr_p95'], 1)} | "
                         f"{fmt(d['participation_ratio'] - d['null_pr_median'], 1)} |")
    return "\n".join(lines) + "\n"


def write_outputs(result: dict[str, Any]) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(_clean(result), indent=2, sort_keys=True) + "\n")
    write_markdown(result)


def write_markdown(result: dict[str, Any]) -> None:
    tables = f"{MD_BEGIN}\n\n{render_tables(result)}\n{MD_END}"
    if REPORT_MD.exists() and MD_BEGIN in REPORT_MD.read_text():
        text = REPORT_MD.read_text()
        head, rest = text.split(MD_BEGIN, 1)
        _, tail = rest.split(MD_END, 1)
        REPORT_MD.write_text(head + tables + tail)
    else:
        REPORT_MD.write_text(tables)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=N_SUBSAMPLE_DRAWS)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--dimensionality-null-only", action="store_true",
                        help="only add the label-shuffle dimensionality null to the existing JSON")
    parser.add_argument("--render-only", action="store_true", help="rebuild the markdown tables from the JSON")
    args = parser.parse_args(argv)
    if args.render_only:
        result = json.loads(REPORT_JSON.read_text())
        write_markdown(result)
        print(f"re-rendered tables in {REPORT_MD}")
        return 0
    if args.dimensionality_null_only:
        result = json.loads(REPORT_JSON.read_text())
        result["dimensionality_null"] = _clean(dimensionality_null())
        REPORT_JSON.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"added dimensionality_null to {REPORT_JSON}")
        return 0
    result = run_comparison(args.draws, args.permutations)
    write_outputs(result)
    print(f"wrote {REPORT_JSON} and {REPORT_MD}; matched units {result['matched']['n_units']}")
    return 0




def dimensionality_null(shuffles: int = 20, n_draws: int = 1) -> dict[str, Any]:
    """Participation ratio of the peri-movement PSTH against a direction-label shuffle (noise floor).

    Same units, trials and PSTH windows as ``run_comparison``; direction labels are permuted across trials
    (seeded), so any tuning is destroyed while trial counts per sector are kept. Updates reports JSON in place.
    """
    from simfactory import kinematics as kin
    from simfactory.seeds import SeedTree

    inputs = _all_inputs()
    clipped = [_clip_to(x, MATCHED_DURATION_S) for x in inputs]
    n_match = min(x.n_units for x in clipped)
    out: dict[str, Any] = {}
    rng = SeedTree(0).rng("behavior", "kinematics", "dim_label_shuffle")
    for idx, inp in enumerate(clipped):
        if "direction_rad" not in inp.trials or not np.isfinite(inp.trials["direction_rad"]).any():
            out[inp.name] = {"available": False}
            continue
        times, ids, n = kin.subsample_units(inp.times_s, inp.unit_ids, inp.n_units, n_match, 0 * 1000 + idx)
        move = inp.trials["move_onset_s"]
        dirs = inp.trials["direction_rad"]
        labels = np.where(np.isfinite(move), kin._direction_sector(dirs), -1)
        real = kin.population_dimensionality(
            kin.condition_psth(times, ids, n, move, labels, kin.PSTH_WINDOW_S, kin.DEFAULT_BIN_S))
        nulls = []
        for _ in range(shuffles):
            shuffled = rng.permutation(labels)
            nulls.append(kin.population_dimensionality(
                kin.condition_psth(times, ids, n, move, shuffled, kin.PSTH_WINDOW_S, kin.DEFAULT_BIN_S))
                ["participation_ratio"])
        nulls_arr = np.asarray(nulls, dtype=np.float64)
        out[inp.name] = {"available": True, "participation_ratio": real["participation_ratio"],
                         "null_pr_median": float(np.nanmedian(nulls_arr)),
                         "null_pr_p05": float(np.nanquantile(nulls_arr, 0.05)),
                         "null_pr_p95": float(np.nanquantile(nulls_arr, 0.95)), "shuffles": shuffles,
                         "n_units": int(n)}
    return out


def _ibl_dir_complete(d: Path) -> bool:
    return all((d / f).exists() for f in IBL_REQUIRED_FILES) and bool(list(d.glob("alf__probe*__pykilosort__clusters.metrics.pqt")))


def _all_inputs() -> list[SummaryInput]:
    """Same input list and order as ``run_comparison`` (used for the dimensionality null only)."""
    inputs: list[SummaryInput] = [mc_maze_input(load_mc_maze()), area2_input(_load_area2_cached())]
    for d in sorted(p for p in IBL_RAW_DIR.iterdir() if p.is_dir()):
        if _ibl_dir_complete(d):
            inputs.append(load_ibl_session(d.name))
    for priors in SYNTH_PRIORS:
        for mode in SYNTH_MODES:
            for seed in SYNTH_SEEDS:
                inputs.append(synthetic_input(seed, mode, priors))
    return inputs


if __name__ == "__main__":
    raise SystemExit(main())
