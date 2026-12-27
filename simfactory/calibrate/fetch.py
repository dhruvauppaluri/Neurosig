"""Selection and download of per-session IBL files for the calibration and validation splits.

Selection (``choose_insertions``): 12 calibration and 6 validation insertions, one per subject across
all 18, each with at least 60 good units. A greedy rule maximises the number of Cosmos divisions
newly covered by the Beryl regions the insertion records (division of each unit's parcel). Ties go to
insertions whose probe was not used by an earlier phase, then to a SHA-256 order of the pid.
Nothing here reads spike data; only the split manifest and the clusters table counts are used.

Downloads (``fetch_session``): public IBL bucket objects, resolved through the dataset table so the
object key carries the dataset UUID inserted before the extension. Budget: 700 MB in total, enforced
by a ledger (``data/simfactory/fetch_ledger.json``) that lists url, bytes and sha256 of every file.
Locked insertions are refused by a code guard. Spike windows use HTTP range requests on the npy files.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import struct
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simfactory.calibrate import splits
from simfactory.calibrate.atlas import load_atlas

REPO = splits.REPO
DATA_DIR = REPO / "data" / "simfactory"
RAW_DIR = DATA_DIR / "raw" / "ibl"
LEDGER_PATH = DATA_DIR / "fetch_ledger.json"
BUDGET_BYTES = 700 * 1024 * 1024
WINDOW_START_S = 600.0
# Deviation from the 900 s brief: 900 s windows for the 18 insertions alone are ~577 MB on top of ~445 MB of
# per-session files, over the 700 MB budget. 300 s (projected ~190 MB) keeps the total under budget.
WINDOW_DURATION_S = 300.0
WORKERS = 4
RETRIES = 4
PROBE_FILES = (
    "drift.times.npy", "drift.um.npy", "drift_depths.um.npy", "clusters.metrics.pqt", "clusters.channels.npy",
    "clusters.depths.npy", "clusters.waveforms.npy", "clusters.waveformsChannels.npy",
    "channels.localCoordinates.npy", "channels.brainLocationIds_ccf_2017.npy",
)
# Channel labels (0 good, 1 dead, 2 noisy, 3 outside) are in the raw folder of the probe, not pykilosort.
LABELS_FILE = "raw_ephys_data/{probe}/_iblqc_ephysChannels.labels.npy"
SESSION_FILES = ("alf/_ibl_wheel.position.npy", "alf/_ibl_wheel.timestamps.npy", "alf/licks.times.npy")
WINDOW_FILES = ("spikes.times.npy", "spikes.clusters.npy")
S3_BASE = "https://ibl-brain-wide-map-public.s3.amazonaws.com/data/"
CALIBRATION_COUNT = 12
VALIDATION_COUNT = 6


class LockedInsertionError(RuntimeError):
    """Raised when a download is requested for an insertion in the locked split."""


class BudgetError(RuntimeError):
    """Raised when a planned download would exceed the 700 MB budget."""


def _pid_hash(pid: str) -> str:
    return hashlib.sha256(("select-v1/" + pid).encode()).hexdigest()


def division_units(row: dict[str, Any]) -> dict[str, int]:
    """Cosmos division -> number of units recorded in that division (from the manifest's Beryl counts)."""
    tree = load_atlas()
    name_to_id = {}
    for node, name in tree.acronyms.items():
        name_to_id.setdefault(name, node)
    out: dict[str, int] = {}
    for region, n in row.get("beryl_regions", {}).items():
        node = name_to_id.get(region)
        division = "root" if node is None else tree.division_of_beryl(node)
        out[division] = out.get(division, 0) + int(n)
    return out


def choose_insertions(manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Deterministic greedy choice of 12 calibration and 6 validation insertions."""
    rows = [r for r in manifest["insertions"] if r["split"] in (splits.CALIBRATION, splits.VALIDATION)
            and r.get("n_good_units", 0) >= splits.MIN_GOOD_UNITS_FETCH and r.get("probe")]
    chosen: dict[str, list[dict[str, Any]]] = {splits.CALIBRATION: [], splits.VALIDATION: []}
    covered: set[str] = set()
    used_subjects: set[str] = set()
    for split, count in ((splits.CALIBRATION, CALIBRATION_COUNT), (splits.VALIDATION, VALIDATION_COUNT)):
        pool = [r for r in rows if r["split"] == split]
        while len(chosen[split]) < count:
            best = None
            best_key = None
            for row in pool:
                if row["subject"] in used_subjects or any(row["pid"] == c["pid"] for c in chosen[split]):
                    continue
                divisions = {d for d, n in division_units(row).items() if n > 0 and d != "root"}
                gain = len(divisions - covered)
                # Larger key wins. Ties: unused probes first, then the smaller SHA-256 prefix.
                key = (gain, not row.get("previously_used", False), -int(_pid_hash(row["pid"])[:16], 16))
                if best_key is None or key > best_key:
                    best, best_key = row, key
            if best is None:
                raise RuntimeError(f"not enough eligible {split} insertions")
            chosen[split].append(best)
            used_subjects.add(best["subject"])
            covered |= {d for d, n in division_units(best).items() if n > 0 and d != "root"}
    return chosen


def object_key(session_path: str, rel_path: str, uuid: str) -> str:
    """S3 key: data/<session_path>/<rel_path with the dataset uuid before the extension>."""
    head, sep, tail = rel_path.rpartition("/")
    stem, dot, ext = tail.rpartition(".")
    name = f"{stem}.{uuid}.{ext}" if dot else f"{tail}.{uuid}"
    prefix = f"{head}/" if sep else ""
    return f"{session_path}/{prefix}{name}"


def url_for(session_path: str, rel_path: str, uuid: str) -> str:
    return S3_BASE + object_key(session_path, rel_path, uuid)


@dataclass
class LedgerEntry:
    url: str
    path: str
    bytes: int
    sha256: str


def ledger_key(path: Path) -> str:
    """Path relative to the data directory when inside it, else the path as given (tests, scratch runs)."""
    try:
        return str(path.relative_to(DATA_DIR))
    except ValueError:
        return str(path)


class Ledger:
    """Byte ledger with the 700 MB budget; the file is rewritten atomically after each download."""

    def __init__(self, path: Path = LEDGER_PATH, budget: int = BUDGET_BYTES) -> None:
        self.path = path
        self.budget = budget
        self.lock = threading.Lock()
        self.entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            self.entries = {e["path"]: e for e in json.loads(path.read_text())["entries"]}

    @property
    def total_bytes(self) -> int:
        return sum(int(e["bytes"]) for e in self.entries.values())

    def check_room(self, planned_bytes: int) -> None:
        if self.total_bytes + planned_bytes > self.budget:
            raise BudgetError(f"{self.total_bytes + planned_bytes} bytes would exceed budget {self.budget}")

    def record(self, url: str, path: Path, sha: str, size: int) -> None:
        with self.lock:
            try:
                rel = ledger_key(path)
            except ValueError:
                rel = str(path)  # outside the data directory (tests, scratch runs)
            self.entries[rel] = {"url": url, "path": rel, "bytes": size, "sha256": sha}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"budget_bytes": self.budget, "total_bytes": self.total_bytes,
                                       "entries": sorted(self.entries.values(), key=lambda e: e["path"])},
                                      indent=1) + "\n")
            tmp.replace(self.path)


def _request(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "simfactory-calibrate/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    request = urllib.request.Request(url, headers=headers)
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = error
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"download failed after {RETRIES} tries: {url}: {last_error}")


def download(url: str, path: Path, ledger: Ledger, planned_bytes: int) -> Path:
    if path.exists() and ledger_key(path) in ledger.entries:
        return path
    ledger.check_room(planned_bytes)
    data = _request(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    ledger.record(url, path, hashlib.sha256(data).hexdigest(), len(data))
    return path


def parse_npy_header(head: bytes) -> tuple[str, tuple[int, ...], int]:
    """(dtype descr, shape, data offset) of an .npy file from its first bytes (v1, v2 or v3 header)."""
    if head[:6] != b"\x93NUMPY":
        raise ValueError("not an npy file")
    major = head[6]
    if major == 1:
        (hlen,) = struct.unpack("<H", head[8:10])
        start = 10
    else:
        (hlen,) = struct.unpack("<I", head[8:12])
        start = 12
    text = head[start:start + hlen].decode("latin1")
    descr = text.split("'descr':")[1].split(",")[0].strip().strip("'\" ")
    shape_text = text.split("'shape':")[1].split(")")[0].lstrip(" (")
    shape = tuple(int(p) for p in shape_text.split(",") if p.strip())
    if "'fortran_order': True" in text:
        raise ValueError("fortran-ordered npy is not supported for range reads")
    return descr, shape, start + hlen


def window_bounds(times_at: Any, n_items: int, start_s: float, stop_s: float) -> tuple[int, int]:
    """Index range [i0, i1) of sorted times in [start_s, stop_s). ``times_at(i)`` returns time of item i."""
    lo, hi = 0, n_items
    while lo < hi:
        mid = (lo + hi) // 2
        if times_at(mid) < start_s:
            lo = mid + 1
        else:
            hi = mid
    i0 = lo
    lo, hi = i0, n_items
    while lo < hi:
        mid = (lo + hi) // 2
        if times_at(mid) < stop_s:
            lo = mid + 1
        else:
            hi = mid
    return i0, lo


def fetch_spike_window(session_path: str, probe: str, uuids: dict[str, str], window_s: tuple[float, float],
                       ledger: Ledger, out_dir: Path) -> dict[str, Any]:
    """Range-read the spike times and clusters inside ``window_s`` (seconds) into npy files."""
    import numpy as np

    times_rel = f"alf/{probe}/pykilosort/spikes.times.npy"
    clusters_rel = f"alf/{probe}/pykilosort/spikes.clusters.npy"
    times_url = url_for(session_path, times_rel, uuids[times_rel])
    clusters_url = url_for(session_path, clusters_rel, uuids[clusters_rel])
    t_head = _request(times_url, (0, 255))
    t_descr, t_shape, t_off = parse_npy_header(t_head)
    c_descr, c_shape, c_off = parse_npy_header(_request(clusters_url, (0, 255)))
    n_spikes = int(t_shape[0])
    item = np.dtype(t_descr).itemsize

    def time_at(i: int) -> float:
        return float(np.frombuffer(_request(times_url, (t_off + i * item, t_off + i * item + item - 1)),
                                   dtype=np.dtype(t_descr))[0])

    last_time = time_at(n_spikes - 1)
    start_s = min(window_s[0], max(0.0, last_time - (window_s[1] - window_s[0])))
    i0, i1 = window_bounds(time_at, n_spikes, start_s, start_s + (window_s[1] - window_s[0]))
    cl_item = np.dtype(c_descr).itemsize
    planned = (i1 - i0) * (item + cl_item)
    ledger.check_room(planned)
    t_bytes = _request(times_url, (t_off + i0 * item, t_off + i1 * item - 1))
    c_bytes = _request(clusters_url, (c_off + i0 * cl_item, c_off + i1 * cl_item - 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    times = np.frombuffer(t_bytes, dtype=np.dtype(t_descr)).copy()
    clusters = np.frombuffer(c_bytes, dtype=np.dtype(c_descr)).copy()
    t_path = out_dir / "window_spikes_times.npy"
    c_path = out_dir / "window_spikes_clusters.npy"
    np.save(t_path, times)
    np.save(c_path, clusters)
    for url, path, data in ((times_url, t_path, t_bytes), (clusters_url, c_path, c_bytes)):
        ledger.record(url + "#range", path, hashlib.sha256(data).hexdigest(), len(data))
    return {"start_s": float(start_s), "stop_s": float(start_s + (window_s[1] - window_s[0])),
            "n_spikes": int(i1 - i0), "n_spikes_session": n_spikes, "times_npy": str(t_path),
            "clusters_npy": str(c_path)}


def fetch_session(eid: str, probe: str, files: list[str], window: tuple[float, float] | None = None,
                  manifest: dict[str, Any] | None = None, ledger: Ledger | None = None,
                  datasets: Any = None) -> dict[str, Any]:
    """Download ``files`` (paths relative to the session's alf folder or raw folder) for one (eid, probe).

    ``files`` may contain ``{probe}``, replaced by ``probe``. ``window`` is (start_s, stop_s) for the spike
    window; spikes files are read by range request, never in full. Refuses locked insertions.
    """
    manifest = manifest or json.loads(splits.MANIFEST_PATH.read_text())
    row = next((r for r in manifest["insertions"] if r["eid"] == eid and r.get("probe") == probe), None)
    if row is None:
        raise LockedInsertionError(f"no manifest row for {eid} {probe}; refusing to fetch")
    if row["split"] == splits.LOCKED:
        raise LockedInsertionError(f"{row['pid']} is in the locked split; it is never fetched")
    ledger = ledger or Ledger()
    datasets = datasets if datasets is not None else splits.dataset_table()
    session_rows = datasets[datasets["eid"] == eid]
    session_path = str(session_rows["session_path"].iloc[0])
    uuids = {str(r["rel_path"]): str(r["id"]) for _, r in session_rows.iterrows()}
    out_dir = RAW_DIR / row["pid"]
    results: dict[str, Any] = {"pid": row["pid"], "eid": eid, "probe": probe, "split": row["split"],
                               "files": [], "window": None}
    jobs = []
    for rel in files:
        rel = rel.replace("{probe}", probe)
        if rel not in uuids:
            results["files"].append({"rel_path": rel, "status": "missing from dataset table"})
            continue
        size = int(session_rows.loc[session_rows["rel_path"] == rel, "file_size"].iloc[0])
        jobs.append((rel, size))
    planned = sum(size for _, size in jobs)
    ledger.check_room(planned)

    def run(job: tuple[str, int]) -> dict[str, Any]:
        rel, size = job
        target = out_dir / rel.replace("/", "__")
        url = url_for(session_path, rel, uuids[rel])
        download(url, target, ledger, size)
        return {"rel_path": rel, "path": str(target), "bytes": size, "status": "ok"}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results["files"].extend(pool.map(run, jobs))
    if window is not None:
        results["window"] = fetch_spike_window(session_path, probe, uuids, window, ledger, out_dir)
    return results


def fetch_selected(chosen: dict[str, list[dict[str, Any]]], window: tuple[float, float] = (
        WINDOW_START_S, WINDOW_START_S + WINDOW_DURATION_S)) -> list[dict[str, Any]]:
    """Fetch the chosen calibration and validation insertions (per-probe files and session files)."""
    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    ledger = Ledger()
    datasets = splits.dataset_table()
    out = []
    for split in (splits.CALIBRATION, splits.VALIDATION):
        for row in chosen[split]:
            if row["split"] == splits.LOCKED:
                raise LockedInsertionError(row["pid"])
            files = [f"alf/{{probe}}/pykilosort/{name}" for name in PROBE_FILES] + [LABELS_FILE]
            files += list(SESSION_FILES)
            out.append(fetch_session(row["eid"], row["probe"], files, window, manifest, ledger, datasets))
    return out


def main() -> None:
    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    chosen = choose_insertions(manifest)
    manifest["fetch_selection"] = {
        "rule": "greedy Cosmos-division coverage, one insertion per subject, unused probes preferred, then SHA-256 order",
        "window_s": [WINDOW_START_S, WINDOW_START_S + WINDOW_DURATION_S],
        **{split: [r["pid"] for r in rows] for split, rows in chosen.items()},
    }
    splits.write_manifest(manifest)
    results = fetch_selected(chosen)
    summary = {"budget_bytes": BUDGET_BYTES, "total_bytes": Ledger().total_bytes, "sessions": results}
    (DATA_DIR / "fetch_results.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"fetched {len(results)} insertions, ledger total {summary['total_bytes']} bytes")


if __name__ == "__main__":
    main()
