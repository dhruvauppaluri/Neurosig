"""``ibl_v3`` against real mice: a development table, and one test on nine mice that were never opened.

Rules, in force from the commit that freezes ``ibl_v3`` and before the test mice are requested:

- Test mice: the ``test`` list of extended_selection.json, fixed by hash before any of this work.
- Table and verdict rule: those of realism.py. The other-mice column uses the calibration mice of ``ibl_v3``.
- Question 1: is ``ibl_v3`` closer to the test mice than ``ibl_v2``? Mean distance over the per-unit statistics, the count
  of statistics that got closer, and an interval from resampling the test mice.
- Question 2: could ``ibl_v3`` pass for real mice? As many calibration mice as there are test mice are drawn at random and
  compared with the other calibration mice, 200 times. The share of draws with a larger mean distance than
  ``ibl_v3`` has is reported.
- Question 3: how correlation depends on distance and lag. The mean absolute error of the covariance surface, for
  ``ibl_v2``, ``ibl_v3`` and the calibration mice.
- Priors and code must be committed. The result file is created before the first request, a second run is refused, a crash
  can be continued with ``--resume "reason"``, and nothing is tuned on the result.

    OPENBLAS_NUM_THREADS=1 data/calib-venv/bin/python -m simfactory.calibrate.realism_v3 --develop
    OPENBLAS_NUM_THREADS=1 data/calib-venv/bin/python -m simfactory.calibrate.realism_v3 --open-test-mice
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from typing import Any

import numpy as np

from simfactory.calibrate import covariance, extended, final_check, joint, realism, splits
from simfactory.calibrate.extract import EXTRACT_DIR
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors
from simfactory.stats import compare_samples

REPORTS = splits.REPO / "reports" / "simfactory"
DEV_JSON, TEST_JSON = REPORTS / "realism_v3.json", REPORTS / "final_check_v3.json"
PRIOR_SETS = ("ibl_v1", "ibl_v2", "ibl_v3")
SEEDS = list(range(7001, 7037))
STRUCTURE_SEEDS = list(range(7101, 7125))
DRAWS = 200
STATISTICS = {**realism.SPIKE_STATS, **realism.SHAPE_STATS}
DEV_NOTE = ("These six validation mice were already looked at while `ibl_v1` and `ibl_v2` were made, so this is a development",
            "table. All fitted values come from calibration mice. The unopened mice are in final_check_v3.md.")
TEST_NOTE = ("These mice were not used for fitting, for choosing what to fix, or for any earlier table. They were opened once,",
             "after priors, code and rules were committed. Nothing was changed afterwards.")


def side(units: dict[str, np.ndarray], rows: list[dict[str, Any]], noise: list[dict[str, Any]]) -> dict[str, Any]:
    """One group of real mice in the form that realism.build takes, plus the rows for the covariance surface."""
    value = lambda r, k: float("nan") if r["session"].get(k) is None else float(r["session"][k])  # noqa: E731
    licks = [realism.RAW_IBL / r["pid"] / "alf__licks.times.npy" for r in rows]
    return {"units": units, "rows": rows, "n_units": [int(r["n_good_units"]) for r in rows], "noise": noise,
            "session": {k: np.array([value(r, k) for r in rows]) for k in realism.SESSION_STATS},
            "licks": [realism.lick_rate_hz(np.load(p)) for p in licks if p.exists()]}


def calibration_side() -> dict[str, Any]:
    data, report = np.load(extended.EXTRACT_DIR / "window_units_calibration.npz", allow_pickle=True), \
        json.loads(extended.REPORT_PATH.read_text())
    return side({k: data[k] for k in data.files}, report["window_insertions"], [n["stats"] for n in report["noise"]])


def validation_side() -> dict[str, Any]:
    data = np.load(EXTRACT_DIR / "window_units_validation.npz", allow_pickle=True)
    rows = json.loads((REPORTS / "calibration_extract.json").read_text())["splits"]["validation"]["window_insertions"]
    return side({k: data[k] for k in data.files}, rows, [r["stats"] for r in realism._insertions("validation")])


def test_side() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = extended.rows_of("test")
    items = extended.download(rows)
    units, parts = extended.summarise(rows, items)
    record = [{k: i[k] for k in ("pid", "subject", "error", "noise_error") if k in i} for i in items]
    return side(units, parts, [i["noise"]["stats"] for i in items if "noise" in i]), record


# ---------------------------------------------------------------- distances

def distances(synth: dict[str, np.ndarray], real: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(compare_samples(synth[k], real[k], log).get("wasserstein_over_real_iqr", float("nan")))
            for k, (_, log) in STATISTICS.items()}


def _pick(units: dict[str, np.ndarray], pids: Any) -> dict[str, np.ndarray]:
    """Units of the listed insertions; an insertion listed twice counts twice."""
    index = np.concatenate([np.flatnonzero(units["pid"] == p) for p in pids])
    return {k: np.asarray(units[k])[index] for k in STATISTICS}


def real_against_real(units: dict[str, np.ndarray], n_mice: int, seed: int = 21) -> list[float]:
    """Mean distance between ``n_mice`` random calibration mice and all others. What a perfect model would score."""
    rng, mice = np.random.default_rng(seed), sorted(set(units["pid"].tolist()))
    out = []
    for _ in range(DRAWS):
        order = rng.permutation(len(mice))
        held, rest = ([mice[i] for i in part] for part in (order[:n_mice], order[n_mice:]))
        out.append(float(np.nanmean(list(distances(_pick(units, rest), _pick(units, held)).values()))))
    return out


def _sim_cov(args: tuple[str, int, int]) -> dict[str, np.ndarray]:
    priors, seed, n = args
    session = generate_session(FactoryConfig(duration_s=joint.DURATION_S, priors=priors).with_updates(
        {"population.max_neurons": n, "population.neurons_per_mm": 60.0, "recording.hash_scale": 0.0,
             "population.multiunit_scale": 0.0}), seed,
        priors=load_priors(priors))
    order = np.argsort(session.spikes.neuron_id, kind="stable")
    counts = np.bincount(session.spikes.neuron_id, minlength=len(session.neurons))
    trains = np.split(session.spikes.times_s[order], np.cumsum(counts)[:-1])
    return covariance.covariance_sums(trains, session.neurons.xyz_um[:, 1], np.array(session.neurons.region).astype(str),
                                      joint.DURATION_S)


def surface(parts: list[dict[str, np.ndarray]]) -> np.ndarray:
    """Covariance [distance, lag], pairs from the same and from different regions together."""
    weight = np.sum([p["weight"].sum(axis=0) for p in parts], axis=0)
    return np.sum([p["pair"].sum(axis=0) for p in parts], axis=0) / weight[:, None]


def structure(real: dict[str, Any], calibration: dict[str, Any]) -> dict[str, Any]:
    sessions = {name: [s["cov"] for s in joint.real_sessions(dict(part["units"]), part["rows"])]
                for name, part in (("held_out_mice", real), ("calibration_mice", calibration))}
    n = [min(v, 250) for v in real["n_units"]]
    with ProcessPoolExecutor(4) as pool:
        for p in PRIOR_SETS[1:]:
            sessions[p] = list(pool.map(_sim_cov, [(p, s, n[k % len(n)]) for k, s in enumerate(STRUCTURE_SEEDS)]))
    table = {name: surface(parts) for name, parts in sessions.items()}
    held = table["held_out_mice"]
    return {"distance_um": list(covariance.DISTANCE_EDGES_UM[:-1]), "seeds": STRUCTURE_SEEDS,
            "lag_s": [lag * covariance.BIN_S for lag in covariance.LAG_BINS],
            "surface": {k: v.tolist() for k, v in table.items()},
            "mean_absolute_error": {k: float(np.mean(np.abs(v - held))) for k, v in table.items() if k != "held_out_mice"}}


def evaluate(real: dict[str, Any], label: str) -> dict[str, Any]:
    calibration = calibration_side()
    report = realism.build(real, label, calibration, PRIOR_SETS, SEEDS)
    d = {p: {k: row[p]["wasserstein_over_real_iqr"] for k, row in report["unit_statistics"].items()}
         for p in (*PRIOR_SETS, "calibration_mice")}
    verdicts = [realism.verdict(d["ibl_v3"][k], d["calibration_mice"][k]) for k in d["ibl_v3"]]
    reference = real_against_real(calibration["units"], len(real["rows"]))
    mean = {p: float(np.nanmean(list(v.values()))) for p, v in d.items()}
    report["structure"] = structure(real, calibration)
    report["answers"] = {
        "mean_distance": mean, "n_statistics": len(verdicts),
        "ibl_v3_closer_than_ibl_v2": int(sum(d["ibl_v3"][k] < d["ibl_v2"][k] for k in d["ibl_v3"])),
        "verdict_counts_ibl_v3": {v: verdicts.count(v) for v in sorted(set(verdicts))},
        "real_against_real_quantiles_5_50_95": np.percentile(reference, (5, 50, 95)).tolist(),
        "share_of_real_draws_farther_than_ibl_v3": float(np.mean(np.array(reference) > mean["ibl_v3"])),
        "covariance_mean_absolute_error": report["structure"]["mean_absolute_error"],
        "ibl_v3_minus_ibl_v2_interval": interval(report, real)}
    report["n_calibration_mice"] = len(calibration["rows"])
    return report


def interval(report: dict[str, Any], real: dict[str, Any], seed: int = 22) -> list[float]:
    """95 % interval of the difference in mean distance over resampled held-out mice. Simulated spike samples are redrawn
    once, with the seeds and unit counts of the table; shapes likewise."""
    synth = {}
    for p in PRIOR_SETS[1:]:
        spikes = realism.simulate_statistics(p, report["seeds"]["spikes"], real["n_units"])["units"]
        synth[p] = {**spikes, **realism.simulated_shapes(p)}
    rng, mice = np.random.default_rng(seed), [r["pid"] for r in real["rows"]]
    out = []
    for _ in range(DRAWS):
        sample = _pick(real["units"], rng.choice(mice, len(mice)))
        a, b = (np.nanmean(list(distances(synth[p], sample).values())) for p in ("ibl_v3", "ibl_v2"))
        out.append(float(a - b))
    return np.percentile(out, (2.5, 97.5)).tolist()


def write(report: dict[str, Any], path: Any, title: str, note: tuple[str, ...]) -> None:
    path.write_text(json.dumps(report, indent=1) + "\n")
    s = report["structure"]
    lines = ["", "## Shared rate covariance by distance along the probe", "",
             "Covariance of relative rates in 20 ms bins at lag 0, 0.1 s and 0.4 s.", "",
             "| distance from (um) | " + " | ".join(s["surface"]) + " |", "|---" * (1 + len(s["surface"])) + "|"]
    lags = [s["lag_s"].index(v) for v in (0.0, 0.1, 0.4)]
    for i, distance in enumerate(s["distance_um"]):
        lines.append(f"| {distance:g} | " + " | ".join(" / ".join(f"{v[i][k]:.3f}" for k in lags)
                                                       for v in s["surface"].values()) + " |")
    lines += ["", "## Answers", "", "```json", json.dumps(report["answers"], indent=1), "```", ""]
    path.with_suffix(".md").write_text(realism.markdown(report, title, note) + "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--develop", action="store_true")
    mode.add_argument("--open-test-mice", action="store_true")
    parser.add_argument("--resume", metavar="REASON", help="continue a run that crashed before it gave a table")
    args = parser.parse_args()
    if args.develop:
        report = evaluate(validation_side(), "validation")
        report["command"] = "python -m simfactory.calibrate.realism_v3 --develop"
        write(report, DEV_JSON, "ibl_v3 against validation mice (development)", DEV_NOTE)
    else:
        if TEST_JSON.exists() and not args.resume:
            raise SystemExit(f"{TEST_JSON.name} exists: the test mice have been used")
        commit = final_check.frozen_commit()
        state = final_check.open_once(commit, args.resume, TEST_JSON)
        try:
            real, record = test_side()
            report = evaluate(real, "test")
        except BaseException as error:
            state["status"] = "crashed"
            state["attempts"][-1]["error"] = repr(error)
            TEST_JSON.write_text(json.dumps(state, indent=1) + "\n")
            raise
        report.update({"version": "final-check-v3-1", "status": "done", "attempts": state["attempts"], "insertions": record,
                       "command": "python -m simfactory.calibrate.realism_v3 --open-test-mice", "evaluated_commit": commit,
                       "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        write(report, TEST_JSON, "Final check of ibl_v3: synthetic sessions against nine unopened mice", TEST_NOTE)
    print(json.dumps(report["answers"], indent=1))


if __name__ == "__main__":
    main()
