"""More real mice for ``ibl_v3``: a larger calibration set and a new, unopened test set.

``ibl_v1`` and ``ibl_v2`` were fitted on windows of 12 calibration mice. Mice differ enough that a median over 12 of
them is uncertain. This module adds one insertion of every other calibration mouse with at least 60 good units, and
names the validation mice that nobody has opened. Those stay closed until the final check of ``ibl_v3``. The locked
split is not used.

The older extracts are not touched, so ``ibl_v1`` and ``ibl_v2`` can still be reproduced.

    .venv/bin/python -m simfactory.calibrate.extended select                    # writes the selection once
    data/calib-venv/bin/python -m simfactory.calibrate.extended fetch           # about 2 GB, calibration only
    OPENBLAS_NUM_THREADS=1 data/calib-venv/bin/python -m simfactory.calibrate.extended extract
    data/calib-venv/bin/python -m simfactory.calibrate.extended trajectories
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import sys
from typing import Any

import numpy as np

from simfactory.calibrate import extract, fetch, raw_noise, splits

SELECTION_PATH = splits.REPO / "reports" / "simfactory" / "extended_selection.json"
REPORT_PATH = splits.REPO / "reports" / "simfactory" / "extended_extract.json"
EXTRACT_DIR = splits.REPO / "data" / "simfactory" / "extract_extended"
TRAJECTORIES_PATH = EXTRACT_DIR / "trajectories.json"
FETCHED_PATH = splits.REPO / "data" / "simfactory" / "fetch_results_extended.json"
BUDGET_BYTES = 4500 * 1024 * 1024          # ledger total including earlier downloads
WINDOW = (fetch.WINDOW_START_S, fetch.WINDOW_START_S + fetch.WINDOW_DURATION_S)


def pid_hash(pid: str) -> str:
    return hashlib.sha256(f"extended-v1/{pid}".encode()).hexdigest()


def choose(manifest: dict[str, Any], split: str, opened: set[str]) -> list[dict[str, Any]]:
    """One insertion per subject of ``split`` that has none in ``opened``, by hash among those with enough units."""
    if split == splits.LOCKED:
        raise ValueError("the locked split is not used here")
    subjects = {r["subject"] for r in manifest["insertions"] if r["pid"] in opened}
    best: dict[str, dict[str, Any]] = {}
    for row in manifest["insertions"]:
        if row["split"] != split or row["subject"] in subjects or not row["probe"] \
                or (row["n_good_units"] or 0) < splits.MIN_GOOD_UNITS_FETCH:
            continue
        held = best.get(row["subject"])
        if held is None or pid_hash(row["pid"]) < pid_hash(held["pid"]):
            best[row["subject"]] = row
    return sorted(best.values(), key=lambda r: pid_hash(r["pid"]))


def select() -> dict[str, Any]:
    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    first = manifest["fetch_selection"]
    opened = {*first["calibration"], *first["validation"]}
    out = {"version": "extended-1", "rule": f"one insertion per unopened subject, at least "
           f"{splits.MIN_GOOD_UNITS_FETCH} good units, smallest SHA-256 of extended-v1/<pid>",
           "manifest_sha256": splits.manifest_sha256(), "window_s": list(WINDOW),
           "calibration": [*first["calibration"], *(r["pid"] for r in choose(manifest, splits.CALIBRATION, opened))],
           "test": [r["pid"] for r in choose(manifest, splits.VALIDATION, opened)]}
    if SELECTION_PATH.exists() and json.loads(SELECTION_PATH.read_text()) != out:
        raise SystemExit("a different selection exists already")
    SELECTION_PATH.write_text(json.dumps(out, indent=1) + "\n")
    return out


def rows_of(key: str) -> list[dict[str, Any]]:
    chosen = json.loads(SELECTION_PATH.read_text())[key]
    rows = {r["pid"]: r for r in json.loads(splits.MANIFEST_PATH.read_text())["insertions"]}
    if any(rows[p]["split"] == splits.LOCKED for p in chosen):
        raise ValueError("locked insertion in the selection")
    return [dict(rows[p]) for p in chosen]


def download(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tables, templates, one 300 s spike window and one raw 1 s chunk per insertion. Failures are returned, not hidden."""
    manifest, datasets = json.loads(splits.MANIFEST_PATH.read_text()), splits.dataset_table()
    ledger = fetch.Ledger(budget=BUDGET_BYTES)
    files = [f"alf/{{probe}}/pykilosort/{n}" for n in fetch.PROBE_FILES] + [fetch.LABELS_FILE, *fetch.SESSION_FILES]
    paths = datasets.drop_duplicates("eid").set_index("eid")["session_path"]
    raw_noise.CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for row in rows:
        item: dict[str, Any] = {"pid": row["pid"], "subject": row["subject"], "split": row["split"]}
        try:
            item["window"] = fetch.fetch_session(row["eid"], row["probe"], files, WINDOW, manifest, ledger, datasets)["window"]
        except (RuntimeError, ValueError, OSError, KeyError) as error:
            item["error"] = repr(error)
        out.append(item)
        print(len(out), row["pid"][:8], item.get("error", "ok"), round(ledger.total_bytes / 1e6), "MB", flush=True)

    def noise(pair: tuple[dict[str, Any], dict[str, Any]]) -> None:
        row, item = pair
        try:
            item["noise"] = raw_noise.fetch_one(row, str(paths[row["eid"]]))
        except Exception as error:  # noqa: BLE001  (a missing raw file must not lose the spikes of that mouse)
            item["noise_error"] = repr(error)
    with ThreadPoolExecutor(raw_noise.WORKERS) as pool:
        list(pool.map(noise, [(r, i) for r, i in zip(rows, out) if "error" not in i]))
    return out


def _extract_one(args: tuple[dict[str, Any], Any, Any, Any]) -> dict[str, Any]:
    return extract.window_insertion(*args)


def summarise(rows: list[dict[str, Any]], items: list[dict[str, Any]], workers: int = 4) -> tuple[dict[str, np.ndarray], list[Any]]:
    """Window statistics of fetched insertions with the functions of extract.py."""
    window = {i["pid"]: i["window"] for i in items if "error" not in i}
    rows = [{**r, "window": window[r["pid"]]} for r in rows if r["pid"] in window]
    frame = extract.load_clusters(extract.load_manifest(), {r["pid"] for r in rows})
    trials, datasets = extract.load_trials({str(r["eid"]) for r in rows}), splits.dataset_table()
    jobs = [(r, frame[frame["pid"] == r["pid"]], trials[trials["eid"] == r["eid"]], datasets[datasets["eid"] == r["eid"]])
            for r in rows]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_extract_one, jobs))
    return extract._stack_units(parts, rows[0]["split"]), parts


def write_extract() -> None:
    items = json.loads(FETCHED_PATH.read_text())
    units, parts = summarise(rows_of("calibration"), items)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EXTRACT_DIR / "window_units_calibration.npz", **units)
    report = {"version": "extended-extract-1", "split": "calibration",
              "selection_sha256": hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest(),
              "failed": [i for i in items if "error" in i], "n_mice": len(parts), "n_units": int(units["pid"].size),
              "window_insertions": [{"pid": p["pid"], "probe": p["probe"], "n_good_units": p["n_good_units"],
                                     "session": p["session"]} for p in parts],
              "noise": [i["noise"] for i in items if "noise" in i],
              "noise_failed": [i["pid"] for i in items if "noise_error" in i]}
    REPORT_PATH.write_text(json.dumps(report, indent=1, default=extract._json_default, sort_keys=True) + "\n")
    print("mice", report["n_mice"], "units", report["n_units"], "noise", len(report["noise"]), "failed",
          len(report["failed"]), report["noise_failed"])


def write_trajectories() -> None:
    """Path of every calibration insertion with the units found on each stretch, from the public clusters table."""
    pids = [r["pid"] for r in json.loads(REPORT_PATH.read_text())["window_insertions"]]
    frame = extract.load_clusters(extract.load_manifest(), set(pids))
    out = []
    for pid in pids:
        item = extract.fit_trajectory(frame, pid)
        if item is None:
            continue
        depth = frame.loc[(frame["pid"] == pid) & (frame["label"] >= 0.66), "axial_um"].to_numpy(float)
        spans = item["segments"]
        first = max(0.0, float(depth.min()) - extract.SITE_PITCH_UM)
        spans[0]["y_lo_um"] = first if first < spans[0]["y_hi_um"] else spans[0]["y_lo_um"]
        for s in spans:
            n = int(((depth >= s["y_lo_um"]) & (depth < s["y_hi_um"])).sum())
            s["units_per_mm"] = round(1000.0 * n / (s["y_hi_um"] - s["y_lo_um"]), 3)
        out.append({**item, "source": f"IBL pid {pid}"})
    TRAJECTORIES_PATH.write_text(json.dumps({"trajectories": out}) + "\n")
    print(f"{len(out)} trajectories of {len(pids)} insertions")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command == "select":
        out = select()
        print({k: len(out[k]) for k in ("calibration", "test")})
    elif command == "fetch":
        FETCHED_PATH.write_text(json.dumps(download(rows_of("calibration")), indent=1, default=str) + "\n")
    elif command == "extract":
        write_extract()
    elif command == "trajectories":
        write_trajectories()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
