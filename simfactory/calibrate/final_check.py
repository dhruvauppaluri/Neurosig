"""The single evaluation on locked mice. Everything it does was fixed before the locked mice were opened.

Rules, in force from the commit that adds this file:

- Selection: for every locked subject, insertions with at least 60 good units; per subject the one with the smallest
  SHA-256 of "final-v1/<pid>"; of those the first ``N_INSERTIONS`` by the same hash. Only unit counts are used.
- Question 1: do ``ibl_v2`` sessions differ from unseen mice by more than other real mice do? The table and the verdict
  rule are those of realism.py, unchanged.
- Question 2: is ``ibl_v2`` closer than ``ibl_v1``? Counted over the per-unit statistics of that table, and by the mean
  distance.
- The priors, the code and the split must be committed. The result file is created before the first locked file is
  requested, so a second run is refused. Whatever comes out is reported, and nothing may be tuned on it.
- A run that crashes before it has produced a table can be continued with ``--resume "reason"``. Nothing about the
  locked data has been shown at that point except the error. Every attempt, its commit and its error stay in the result
  file.

    OPENBLAS_NUM_THREADS=1 data/calib-venv/bin/python -m simfactory.calibrate.final_check --rehearse
    OPENBLAS_NUM_THREADS=1 data/calib-venv/bin/python -m simfactory.calibrate.final_check --open-locked-mice
The rehearsal runs the same code on the validation insertions, with their probe names withheld, and writes nothing under reports/.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from simfactory.calibrate import extract, fetch, raw_noise, realism, splits

N_INSERTIONS = 10
MIN_GOOD_UNITS = 60
BUDGET_BYTES = 1200 * 1024 * 1024          # ledger total including the earlier 18 insertions
OUT_JSON = splits.REPO / "reports" / "simfactory" / "final_check.json"
OUT_MD = OUT_JSON.with_suffix(".md")
FROZEN_PATHS = ("simfactory", "reports/simfactory/history_fit.json", "reports/simfactory/shared_factors.json",
                "reports/simfactory/split_manifest.json")
NOTE = ("These mice were not used for fitting, for choosing what to fix, or for any earlier table. They were opened once,",
        "after priors and code were committed. Nothing was changed afterwards.")


def pid_hash(pid: str) -> str:
    return hashlib.sha256(f"final-v1/{pid}".encode()).hexdigest()


def choose(rows: list[dict[str, Any]], good_units: dict[str, int], count: int = N_INSERTIONS) -> list[dict[str, Any]]:
    """One insertion per subject by hash. ``rows`` are manifest rows of one split."""
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        if good_units.get(row["pid"], 0) < MIN_GOOD_UNITS:
            continue
        held = best.get(row["subject"])
        if held is None or pid_hash(row["pid"]) < pid_hash(held["pid"]):
            best[row["subject"]] = row
    return sorted(best.values(), key=lambda r: pid_hash(r["pid"]))[:count]


def frozen_commit() -> str:
    """The commit that is being evaluated. Refuses when priors or code differ from it."""
    run = lambda *a: subprocess.run(["git", *a], cwd=splits.REPO, check=True, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    dirty = run("status", "--porcelain", "--", *FROZEN_PATHS)
    if dirty:
        raise RuntimeError(f"commit first; these files are not frozen:\n{dirty}")
    return run("rev-parse", "HEAD")


def cluster_rows(pids: set[str]) -> Any:
    """clusters.pqt rows of the given insertions with region labels (extract.load_clusters drops locked rows)."""
    import pandas as pd

    frame = pd.read_parquet(splits.RAW_DIR / "clusters.pqt", columns=extract.TABLE_COLUMNS)
    frame = frame[frame["pid"].isin(pids)].copy()
    frame["region"], frame["division"] = extract.region_labels(frame["atlas_id"].to_numpy())
    return frame


def load_real(split: str, count: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select, download and summarise insertions with the functions used for calibration and validation."""
    import pandas as pd

    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    rows = [dict(r) for r in splits.load_split(split, allow_locked=True)]
    labels = pd.read_parquet(splits.RAW_DIR / "clusters.pqt", columns=["pid", "label"])
    labels = labels[labels["pid"].isin({r["pid"] for r in rows})]
    good = labels[labels["label"] == 1.0].groupby("pid").size().to_dict()
    total = labels.groupby("pid").size().to_dict()
    if split == splits.LOCKED:
        chosen = choose(rows, good, count)
    else:
        chosen = [r for r in rows if r["pid"] in set(manifest["fetch_selection"][split])]
    datasets = splits.dataset_table()
    for row in chosen:
        row["split"] = "final" if split == splits.LOCKED else split
        # validation rows carry a probe name, locked rows do not; both are resolved the same way here
        row["probe"] = splits.probe_for_pid(datasets[datasets["eid"] == row["eid"]], total[row["pid"]])
        if row["probe"] is None:
            raise RuntimeError(f"{row['pid']}: probe name cannot be resolved")
    opened = {**manifest, "insertions": chosen}
    ledger = fetch.Ledger(budget=BUDGET_BYTES)
    files = [f"alf/{{probe}}/pykilosort/{n}" for n in fetch.PROBE_FILES] + [fetch.LABELS_FILE, *fetch.SESSION_FILES]
    window = (fetch.WINDOW_START_S, fetch.WINDOW_START_S + fetch.WINDOW_DURATION_S)
    for row in chosen:
        row["window"] = fetch.fetch_session(row["eid"], row["probe"], files, window, opened, ledger, datasets)["window"]
    frame, trials = cluster_rows({r["pid"] for r in chosen}), extract.load_trials({str(r["eid"]) for r in chosen})
    parts = [extract.window_insertion(row, frame, trials, datasets) for row in chosen]
    paths = datasets.drop_duplicates("eid").set_index("eid")["session_path"]
    raw_noise.CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(raw_noise.WORKERS) as pool:
        noise = list(pool.map(lambda r: raw_noise.fetch_one(r, str(paths[r["eid"]]), allowed=(r["split"],)), chosen))
    as_float = lambda v: float("nan") if v is None else float(v)  # noqa: E731
    licks = [fetch.RAW_DIR / r["pid"] / "alf__licks.times.npy" for r in chosen]
    real = {"units": extract._stack_units(parts, "final"),
            "session": {k: np.array([as_float(p["session"].get(k)) for p in parts]) for k in realism.SESSION_STATS},
            "n_units": [int(p["n_good_units"]) for p in parts], "noise": [n["stats"] for n in noise],
            "licks": [realism.lick_rate_hz(np.load(p)) for p in licks if p.exists()]}
    record = [{"pid": r["pid"], "subject": r["subject"], "lab": r["lab"], "probe": r["probe"], "n_good_units": n,
               "ap_chunk": c["source"]} for r, n, c in zip(chosen, real["n_units"], noise)]
    return real, record


def answers(report: dict[str, Any]) -> dict[str, Any]:
    old, new = "ibl_v1", "ibl_v2"
    d = {p: {k: row[p]["wasserstein_over_real_iqr"] for k, row in report["unit_statistics"].items()}
         for p in (old, new, "calibration_mice")}
    verdicts = {p: [realism.verdict(d[p][k], d["calibration_mice"][k]) for k in d[p]] for p in (old, new)}
    return {"n_statistics": len(d[new]), "closer_than_previous": int(sum(d[new][k] < d[old][k] for k in d[new])),
            "mean_distance": {p: float(np.nanmean(list(v.values()))) for p, v in d.items()},
            "verdict_counts": {p: {name: v.count(name) for name in sorted(set(v))} for p, v in verdicts.items()}}


def open_once(commit: str, resume: str | None, path: Path | None = None) -> dict[str, Any]:
    """Create or continue the result file before any locked data is requested, and return its content."""
    path = path or OUT_JSON
    attempt = {"commit": commit, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resume_reason": resume}
    if resume is None:
        try:
            with path.open("x") as handle:
                state = {"status": "opened", "attempts": [attempt]}
                handle.write(json.dumps(state, indent=1) + "\n")
            return state
        except FileExistsError:
            raise SystemExit(f"{path.name} exists: these mice have been used") from None
    state = json.loads(path.read_text())
    if state.get("status") not in ("opened", "crashed"):
        raise SystemExit("the final check has already produced its result; it cannot be run again")
    state["attempts"].append(attempt)
    path.write_text(json.dumps(state, indent=1) + "\n")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--open-locked-mice", action="store_true")
    parser.add_argument("--resume", metavar="REASON", help="continue a run that crashed before it gave a table")
    args = parser.parse_args()
    if args.rehearse:
        real, _ = load_real(splits.VALIDATION, N_INSERTIONS)
        report = realism.build(real, "validation (rehearsal)")
        print(realism.markdown(report))
        print(json.dumps(answers(report), indent=1))
        return
    if OUT_JSON.exists() and not args.resume:
        raise SystemExit(f"{OUT_JSON.name} exists: the locked mice have been used")
    commit = frozen_commit()
    state = open_once(commit, args.resume)
    try:
        real, record = load_real(splits.LOCKED, N_INSERTIONS)
        report = realism.build(real, "locked")
    except BaseException as error:
        state["status"] = "crashed"
        state["attempts"][-1]["error"] = repr(error)
        OUT_JSON.write_text(json.dumps(state, indent=1) + "\n")
        raise
    report.update({"version": "final-check-1", "status": "done", "attempts": state["attempts"], "command": "python -m simfactory.calibrate.final_check --open-locked-mice",
                   "evaluated_commit": commit, "insertions": record, "answers": answers(report)})
    OUT_JSON.write_text(json.dumps(report, indent=1) + "\n")
    text = realism.markdown(report, "Final check: synthetic sessions against locked mice", NOTE)
    OUT_MD.write_text(text + "\n## Summary counts\n\n```json\n" + json.dumps(report["answers"], indent=1) + "\n```\n")
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
