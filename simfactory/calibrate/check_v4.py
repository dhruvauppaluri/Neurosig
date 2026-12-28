"""One test of ``ibl_v4`` on the six validation mice that nobody has opened.

Rules, in force from the commit that freezes ``ibl_v4`` and before the data are requested:

- Test mice: every validation mouse without an opened insertion; of each, the insertion with most good units (first pid
  if tied). They were left out before because they have fewer than 60 good units, so they are poorer recordings than
  those behind the priors.
- Question 1 (main): are detector choices better predicted? For the settings of decisions.py, scored against all sorted
  clusters: mean absolute error of the predicted change in F1, ``ibl_v4`` against ``ibl_v3``, with a 95 % interval from
  resampling the mice. "Yes" needs an interval below zero.
- Question 2: F1 of the frozen detector and events per second by size and kind, real and synthetic.
- Question 3: distance of the wheel, stimulus and choice coefficients, ``ibl_v2``, ``ibl_v3``, ``ibl_v4``. With about 200
  units this is a weak test and is reported without a verdict.
- Priors and code must be committed; the result file is created before the first request; a second run is refused, a crash
  can be continued with ``--resume "reason"``; nothing is tuned on the result. Afterwards these mice are used up.

    OPENBLAS_NUM_THREADS=1 data/calib-venv/bin/python -m simfactory.calibrate.check_v4 open       # about 400 MB
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.check_v4 evaluate
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from typing import Any

import numpy as np

from simfactory.calibrate import decisions, extended, final_check, refine_v4 as v4, splits
from simfactory.prior_set import load_priors

REPORTS = splits.REPO / "reports" / "simfactory"
OUT_JSON = REPORTS / "final_check_v4.json"
UNITS_PATH = extended.EXTRACT_DIR / "window_units_final_v4.npz"
SIDE_PATH = extended.EXTRACT_DIR / "final_v4_side_tables.json"
PRIOR_SETS = ("ibl_v2", "ibl_v3", "ibl_v4")
COEFFICIENTS = ("glm_move", "glm_stim", "glm_choice")
SEEDS = list(range(7201, 7237))


def choose() -> list[dict[str, Any]]:
    """Reads only the manifest and the two earlier selections."""
    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    first, second = manifest["fetch_selection"], json.loads(extended.SELECTION_PATH.read_text())
    opened = {*first["calibration"], *first["validation"], *second["calibration"], *second["test"]}
    subjects = {r["subject"] for r in manifest["insertions"] if r["pid"] in opened}
    best: dict[str, dict[str, Any]] = {}
    free = [r for r in manifest["insertions"] if r["split"] == splits.VALIDATION and r["subject"] not in subjects and r["probe"]]
    for row in sorted(free, key=lambda r: (-(r["n_good_units"] or 0), r["pid"])):
        best.setdefault(row["subject"], row)
    return sorted((dict(r) for r in best.values()), key=lambda r: r["pid"])


def open_mice(resume: str | None) -> None:
    """Fetch windows and raw chunks, extract units, and write the small tables that need pandas."""
    from simfactory.calibrate import real_merge as rm

    state = final_check.open_once(final_check.frozen_commit(), resume, OUT_JSON)
    try:
        rows = choose()
        items = extended.download(rows)
        units, _ = extended.summarise(rows, items)
        np.savez(UNITS_PATH, **units)
        keep, target = rm.SIDE_PATH, SIDE_PATH
        rm.SIDE_PATH = target
        try:
            side = rm.prepare_side_tables(rows)
        finally:
            rm.SIDE_PATH = keep
        ledger: list[dict[str, Any]] = []
        for row in rows:
            meta = rm.insertion_meta(row, side[row["pid"]]["session_path"])
            for k in decisions.CHUNKS:
                rm.load_chunk(meta, k, ledger)
        state["insertions"] = [{k: i[k] for k in ("pid", "subject", "error", "noise_error") if k in i} for i in items]
        state["raw_chunk_bytes"] = sum(e["bytes"] for e in ledger)
        state["status"] = "opened"
    except BaseException as error:
        state["status"] = "crashed"
        state["attempts"][-1]["error"] = repr(error)
        raise
    finally:
        OUT_JSON.write_text(json.dumps(state, indent=1) + "\n")


def error_difference(real: list[list[dict[str, Any]]], made: dict[str, list[list[dict[str, Any]]]], score: str,
                     draws: int = 2000) -> dict[str, Any]:
    """Mean absolute error of the predicted F1 changes, ``ibl_v4`` minus ``ibl_v3``, over resampled mice."""
    c = np.stack([decisions.counts(g, score) for g in real])
    change = lambda total: (lambda f: (f - f[..., :1])[..., 1:])(2 * total[..., 0] / total[..., 1])  # noqa: E731
    synthetic = {p: change(np.stack([decisions.counts(g, score) for g in made[p]]).sum(axis=0)) for p in PRIOR_SETS[1:]}
    error = lambda r, p: np.mean(np.abs(r - synthetic[p]), axis=-1)  # noqa: E731
    pick = np.random.default_rng(31).integers(len(c), size=(draws, len(c)))
    boot = change(c[pick].sum(axis=1))
    whole = change(c.sum(axis=0))
    return {**{p: float(error(whole, p)) for p in synthetic},
            "difference": float(error(whole, "ibl_v4") - error(whole, "ibl_v3")),
            "interval": np.quantile(error(boot, "ibl_v4") - error(boot, "ibl_v3"), (0.025, 0.975)).tolist()}


def evaluate() -> None:
    from simfactory.calibrate import real_merge as rm
    from simfactory.calibrate.simstats import simulate_statistics
    from simfactory.stats import compare_samples

    state = json.loads(OUT_JSON.read_text())
    if state["status"] != "opened":
        raise SystemExit(f"status is {state['status']}; the test gives one result")
    if final_check.frozen_commit() != state["attempts"][-1]["commit"]:
        raise SystemExit("the code changed after the mice were opened")
    rows = [r for r in choose() if not any(i["pid"] == r["pid"] and "error" in i for i in state["insertions"])]
    rm.SIDE_PATH = SIDE_PATH
    with ProcessPoolExecutor(4) as pool:
        flat = list(pool.map(decisions.real_job, [(r, k) for r in rows for k in decisions.CHUNKS]))
        made = {p: [[t] for t in pool.map(decisions.synthetic_job, [(p, s) for s in decisions.SEEDS])] for p in PRIOR_SETS[1:]}
    n = len(decisions.CHUNKS)
    real = [flat[i: i + n] for i in range(0, len(flat), n)]
    events = {"real": v4.pool_tables(flat, v4.SCORED_S * len(flat)),
              **{p: v4.pool_tables([t for g in groups for t in g], v4.SCORED_S * len(groups)) for p, groups in made.items()}}
    units = np.load(UNITS_PATH, allow_pickle=True)
    counts = [int(np.sum(units["pid"] == r["pid"])) for r in rows]
    window = np.load(extended.EXTRACT_DIR / "window_units_calibration.npz", allow_pickle=True)
    coefficients = {"calibration_mice": {k: compare_samples(window[k], units[k], False)["wasserstein_over_real_iqr"]
                                         for k in COEFFICIENTS}}
    for p in PRIOR_SETS:
        sim = simulate_statistics(p, SEEDS, counts)["units"]
        coefficients[p] = {k: compare_samples(sim[k], units[k], False)["wasserstein_over_real_iqr"] for k in COEFFICIENTS}
    result = {**decisions.run_result("test", list(PRIOR_SETS[1:]), rows, real, made),
              "main": {s: error_difference(real, made, s) for s in decisions.SCORES}, "events": events,
              "coefficients": coefficients, "n_units": sum(counts), "coefficient_seeds": SEEDS}
    state.update(result, version="final-check-v4-1", status="done", command="python -m simfactory.calibrate.check_v4 evaluate",
                 finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 priors_digest={p: load_priors(p).digest for p in PRIOR_SETS})
    OUT_JSON.write_text(json.dumps(state, indent=1) + "\n")
    OUT_JSON.with_suffix(".md").write_text(markdown(state))
    print(markdown(state))


def markdown(r: dict[str, Any]) -> str:
    lines = ["# Final check of ibl_v4 on six unopened mice", "",
             "These mice were not used for fitting or for any earlier table. They were opened once, after priors, code and rules "
             "were committed. Nothing was changed afterwards. They have fewer well isolated units than the mice behind the "
             "priors. Rules: `simfactory/calibrate/check_v4.py`.", "", "## Error of the predicted F1 change", "",
             "| reference | ibl_v3 | ibl_v4 | difference | 95% interval |", "|---|---|---|---|---|"]
    for s, m in r["main"].items():
        lines.append(f"| {'all sorted clusters (main)' if s == 'all' else 'well isolated units'} | {m['ibl_v3']:.4f} | "
                     f"{m['ibl_v4']:.4f} | {m['difference']:+.4f} | {m['interval'][0]:+.4f} to {m['interval'][1]:+.4f} |")
    lines += ["", "## Frozen detector", "", "| per second | " + " | ".join(r["events"]) + " |", "|---|" + "---|" * len(r["events"])]
    e = r["events"].values()
    for key, title in (("good_spikes_per_s", "spikes of well isolated units"), ("other_spikes_per_s", "spikes of other clusters")):
        lines.append(f"| {title} | " + " | ".join(f"{x[key]:.0f}" for x in e) + " |")
    f = [x["variants"]["frozen"] for x in e]
    lines.append("| detections | " + " | ".join(f"{x['detections_per_s']:.0f}" for x in f) + " |")
    lines.append("| detections that match no cluster | " + " | ".join(f"{sum(x['per_s_by_sigma']['none']):.0f}" for x in f) + " |")
    for key in ("f1_all", "f1_good", "recall_good", "duplicate_fraction"):
        lines.append(f"| {key} (not per second) | " + " | ".join(f"{x[key]:.3f}" for x in f) + " |")
    lines += ["", f"## Task coefficients, {r['n_units']} units", "", "Distance over interquartile range; the first column is what "
              "real calibration mice reach.", "", "| | " + " | ".join(r["coefficients"]) + " |",
              "|---|" + "---|" * len(r["coefficients"])]
    lines += [f"| {k} | " + " | ".join(f"{v[k]:.3f}" for v in r["coefficients"].values()) + " |" for k in COEFFICIENTS]
    return "\n".join(lines) + "\n\n" + decisions.markdown(r).replace("# Detector choices", "## Detector choices", 1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["open"] and len(sys.argv) in (2, 4):
        open_mice(sys.argv[3] if len(sys.argv) == 4 and sys.argv[2] == "--resume" else None)
    elif sys.argv[1:] == ["evaluate"]:
        evaluate()
    else:
        raise SystemExit(__doc__)
