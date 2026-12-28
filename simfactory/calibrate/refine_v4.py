"""Build the ``ibl_v4`` priors: ``ibl_v3`` with the population a probe really picks up, and wider task responses.

``ibl_v1`` to ``ibl_v3`` took the density of neurons from every cluster with quality label 0.66 or more, but amplitude,
rate and spike statistics from clusters with label 1. A simulated probe therefore had about five times too many large,
well isolated neurons and nothing between them and the noise. The realism tables compare equal numbers of units, so
they could not show it. Changes, all from calibration mice:

- density of well isolated neurons: clusters with label 1;
- all other clusters are added as poorly isolated ones, with rate and amplitude taken together from one real cluster;
- density and size of the unsorted background such that the frozen detector finds as many events of each size that
  match no sorted cluster as in real recordings; the noise is matched again with that background present;
- spread, tail and skew of movement, stimulus and choice gains, each with its own shape.

    data/calib-venv/bin/python -m simfactory.calibrate.refine_v4 clusters                  # seconds
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.refine_v4 background   # minutes
    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.refine_v4 gains        # about 30 min
    .venv/bin/python -m simfactory.calibrate.refine_v4 write
writes simfactory/priors/ibl_v4.json and reports/simfactory/refine_v4.json.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from simfactory.calibrate import extended, joint, refine as v1, refine_v3 as v3, splits
from simfactory.prior_set import PriorSet, load_priors, validate_priors

BASE = "ibl_v3"
PRIORS_PATH = v1.PRIORS_PATH.with_name("ibl_v4.json")
REPORT_PATH = v1.REPORT_DIR / "refine_v4.json"
CLUSTERS_PATH = extended.EXTRACT_DIR / "ibl_v4_clusters.json"
BACKGROUND_PATH = extended.EXTRACT_DIR / "ibl_v4_background.json"
GAINS_PATH = extended.EXTRACT_DIR / "ibl_v4_gains.json"
LIBRARY_ROWS = 3000
MIN_CLUSTER_RATE_HZ = 0.01

# ---------------------------------------------------------------- clusters


def clusters() -> None:
    """Density of good and other clusters per stretch, and rate and amplitude of the others (public clusters table)."""
    from simfactory.calibrate import extract

    paths = json.loads(extended.TRAJECTORIES_PATH.read_text())["trajectories"]
    pids = [t["pid"] for t in paths]
    manifest = {r["pid"]: r["split"] for r in json.loads(splits.MANIFEST_PATH.read_text())["insertions"]}
    if {manifest[p] for p in pids} != {splits.CALIBRATION}:
        raise ValueError("only calibration mice may enter the priors")
    frame = extract.load_clusters(extract.load_manifest(), set(pids))
    window = np.load(v3.UNITS_PATH, allow_pickle=True)
    # The table gives the median spike amplitude (V); the generator needs the trough of the mean waveform (uV).
    table = {(p, int(c)): a for p, c, a in zip(frame["pid"], frame["cluster_id"], frame["amp_median"])}
    pairs = np.array([(a, 1e6 * table[(p, int(c))]) for p, c, a in zip(window["pid"], window["cluster_id"], window["amp_uv"])
                      if (p, int(c)) in table])
    ratio = float(np.median(pairs[:, 0] / pairs[:, 1]))
    good = (frame["label"] == 1.0).to_numpy()
    segments: dict[str, list[dict[str, float]]] = {}
    for t in paths:
        mine = (frame["pid"] == t["pid"]).to_numpy()
        depth = frame["axial_um"].to_numpy(float)
        out = []
        for s in t["segments"]:
            inside, mm = mine & (depth >= s["y_lo_um"]) & (depth < s["y_hi_um"]), (s["y_hi_um"] - s["y_lo_um"]) / 1000.0
            out.append({"units_per_mm": round(float((inside & good).sum() / mm), 3),
                        "multiunit_per_mm": round(float((inside & ~good).sum() / mm), 3)})
        segments[t["pid"][:8]] = out
    rest = frame[~good]
    rate, amp = rest["firing_rate"].to_numpy(float), 1e6 * ratio * rest["amp_median"].to_numpy(float)
    ok = np.isfinite(rate) & np.isfinite(amp) & (amp > 0)
    pick = np.random.default_rng(9).permutation(np.flatnonzero(ok))[:LIBRARY_ROWS]
    rows = [[round(math.log10(max(rate[i], MIN_CLUSTER_RATE_HZ)), 3), round(math.log(amp[i]), 3)] for i in sorted(pick)]
    out = {"n_insertions": len(pids), "good_per_insertion": float(good.sum() / len(pids)),
           "other_per_insertion": float((~good).sum() / len(pids)), "trough_to_table_amplitude": ratio,
           "pairs": int(len(pairs)), "density_ratio": float(good.sum() / (frame["label"] >= 0.66).sum()),
           "segments": segments, "rows": rows}
    CLUSTERS_PATH.write_text(json.dumps(out) + "\n")
    print({k: v for k, v in out.items() if k not in ("segments", "rows")})


def install_clusters(payload: dict[str, Any], found: dict[str, Any]) -> None:
    for t in payload["trajectories"]:
        for s, new in zip(t["segments"], found["segments"][t["name"].removeprefix("ibl_")], strict=True):
            s.update(new)
    for block in (payload["global"], *payload["divisions"].values(), *payload["regions"].values()):
        if block.get("units_per_mm") is not None:       # used only by probes without measured stretches
            block["units_per_mm"] = round(block["units_per_mm"] * found["density_ratio"], 3)
    payload["multiunit"] = {"columns": ["log10_rate", "ln_amplitude"], "rows": found["rows"],
                            "source": f"clusters with label below 1 of {found['n_insertions']} calibration insertions"}


# ---------------------------------------------------------------- background

SIGMA_EDGES = (4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, math.inf)
BACKGROUND_SEEDS = range(701, 725)
BACKGROUND_START = {"hash_units_per_mm": 400.0, "hash_amplitude_uv": 10.0}
HASH_AMPLITUDE_MIN_UV = 20.0             # about 2 sigma; smaller units are part of the matched noise
HASH_AMPLITUDE_MAX_UV = 150.0            # wide enough not to shape the result: the exponential decides
FIT_BINS = 5                             # 4 to 8 sigma; larger unmatched events are rare and mostly second detections


def event_table(found: dict[str, dict[str, np.ndarray]], ref_sample: np.ndarray, ref_channel: np.ndarray, good: np.ndarray,
                xyz: np.ndarray) -> dict[str, Any]:
    """Detections by merge variant and by what they match: a good unit, another cluster, nothing. One 1 s chunk."""
    from simfactory.calibrate import real_merge as rm

    tol = int(round(rm.MATCH_TOL_MS * rm.FS / 1000.0))
    keep = rm.scored_mask(ref_sample) & (ref_sample >= 0) & (ref_sample < rm.FS_INT)
    sample, channel, good = ref_sample[keep], ref_channel[keep], good[keep]
    out: dict[str, Any] = {"n_good": int(good.sum()), "n_other": int((~good).sum()), "variants": {}}
    for name, d in found.items():
        m = rm.scored_mask(d["s"])
        s, c, a = d["s"][m], d["ch"][m], d["amp"][m]
        allowed = rm.channel_allowed(c, channel, xyz, rm.MATCH_CH_UM)
        hit_good, _ = rm.match_masked(s, sample[good], allowed[:, good], tol)
        rest = np.flatnonzero(~hit_good)
        hit_other, _ = rm.match_masked(s[rest], sample[~good], allowed[np.ix_(rest, ~good)], tol)
        hit_all, _ = rm.match_masked(s, sample, allowed, tol)
        kind = np.where(hit_good, 2, 0)
        kind[rest[hit_other]] = 1
        dup = rm.near_detection_counts(sample, channel, s, c, xyz, int(round(rm.DUP_MS * rm.FS / 1000.0)), rm.DUP_UM)
        out["variants"][name] = {
            "n": int(s.size), "tp_good": int(hit_good.sum()), "tp_all": int(hit_all.sum()), "dup": int((dup >= 2).sum()),
            "by_sigma": [np.histogram(a[kind == k], SIGMA_EDGES)[0].tolist() for k in (2, 1, 0)]}
    return out


def pool_tables(tables: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    """Events per second and scores of one or many chunks."""
    good, other = (sum(t[k] for t in tables) for k in ("n_good", "n_other"))
    out: dict[str, Any] = {"good_spikes_per_s": good / seconds, "other_spikes_per_s": other / seconds, "variants": {}}
    for name in tables[0]["variants"]:
        v = [t["variants"][name] for t in tables]
        n, tp_good, tp_all, dup = (sum(x[k] for x in v) for k in ("n", "tp_good", "tp_all", "dup"))
        out["variants"][name] = {
            "detections_per_s": n / seconds, "f1_good": 2 * tp_good / (n + good), "f1_all": 2 * tp_all / (n + good + other),
            "recall_good": tp_good / max(good, 1), "precision_all": tp_all / max(n, 1), "recall_all": tp_all / (good + other),
            "duplicate_fraction": dup / (good + other),
            "per_s_by_sigma": {k: (np.sum([x["by_sigma"][i] for x in v], axis=0) / seconds).round(2).tolist()
                               for i, k in enumerate(("good", "other", "none"))}}
    return out


def _real_events(args: tuple[dict[str, Any], tuple[int, ...]]) -> list[dict[str, Any]]:
    from simfactory.calibrate import real_merge as rm
    from simfactory.evaluate import load_frozen_v2

    row, chunks = args
    if row["split"] == splits.LOCKED:
        raise ValueError("the locked split is never read")
    side = json.loads(rm.SIDE_PATH.read_text())[row["pid"]]
    meta = rm.insertion_meta(row, side["session_path"])
    spikes, xyz = rm.load_sorter(row["pid"], row["probe"], side)
    _, reverse = rm.sync_maps(np.load(rm.CHUNK_DIR / f"{row['pid']}.timestamps.npy", allow_pickle=False))
    sample = np.rint(np.asarray(reverse(spikes["session_s"]), dtype=float)).astype(np.int64)
    config, ledger = load_frozen_v2(), []
    return [event_table(rm.detect_variants(rm.load_chunk(meta, k, ledger), xyz, config), sample - k * rm.FS_INT,
                        spikes["peak_ch"].astype(np.int64), spikes["good"].astype(bool), xyz) for k in chunks]


def _simulated_events(args: tuple[dict[str, Any], int]) -> dict[str, Any]:
    from simfactory.calibrate import real_merge as rm
    from simfactory.config import FactoryConfig, ProbeConfig
    from simfactory.evaluate import load_frozen_v2
    from simfactory.generate import generate_session
    from simfactory.report import observed_trace, spike_channels, spike_positions_um

    body, seed = args
    session = generate_session(FactoryConfig(duration_s=1.0, probe=ProbeConfig(kind="np1_384")), seed,
                               priors=PriorSet(body, source="fit"))
    found = rm.detect_variants(observed_trace(session).astype(np.float64), session.placement.array.xyz_um(), load_frozen_v2())
    good = session.neurons["multiunit"][session.spikes.neuron_id] == 0.0
    return event_table(found, session.spikes.sample.astype(np.int64), spike_channels(session, spike_positions_um(session)),
                       good, session.placement.array.xyz_um())


def real_event_tables(split: str, pool: ProcessPoolExecutor) -> list[list[dict[str, Any]]]:
    from simfactory.calibrate import real_merge as rm

    rows = [r for r in rm.select_insertions(json.loads(splits.MANIFEST_PATH.read_text())) if r["split"] == split]
    return list(pool.map(_real_events, [(r, rm.CHUNK_INDICES) for r in rows]))


def simulated_event_tables(body: dict[str, Any], seeds: range | list[int], pool: ProcessPoolExecutor) -> list[dict[str, Any]]:
    return list(pool.map(_simulated_events, [(body, int(s)) for s in seeds]))


SCORED_S = 0.9                           # of every 1 s chunk, see real_merge.scored_mask


def background(iterations: int = 5) -> None:
    """Match the unmatched events by size with two numbers, matching the noise again after each change."""
    payload = copy.deepcopy(load_priors(BASE).payload)
    payload["name"] = "ibl_v4"
    install_clusters(payload, json.loads(CLUSTERS_PATH.read_text()))
    session = payload["session"]
    session.update(BACKGROUND_START, hash_amplitude_min_uv=HASH_AMPLITUDE_MIN_UV, hash_amplitude_max_uv=HASH_AMPLITUDE_MAX_UV)
    stats = [r["stats"] for r in json.loads(extended.REPORT_PATH.read_text())["noise"]]
    history: list[dict[str, Any]] = []
    with ProcessPoolExecutor(4) as pool:
        real = [t for tables in real_event_tables(splits.CALIBRATION, pool) for t in tables]
        target = pool_tables(real, SCORED_S * len(real))
        want = np.array(target["variants"]["global"]["per_s_by_sigma"]["none"][:FIT_BINS])
        x = np.log([session["hash_units_per_mm"], session["hash_amplitude_uv"]])

        def run(at: np.ndarray) -> dict[str, Any]:
            session["hash_units_per_mm"], session["hash_amplitude_uv"] = (float(v) for v in np.exp(at))
            tables = simulated_event_tables(payload, BACKGROUND_SEEDS, pool)
            return pool_tables(tables, SCORED_S * len(tables))

        def residual(result: dict[str, Any]) -> np.ndarray:
            got = np.array(result["variants"]["global"]["per_s_by_sigma"]["none"][:FIT_BINS])
            return np.sqrt(got) - np.sqrt(want)          # equal weight per Poisson standard deviation

        for step in range(iterations + 1):
            session["hash_units_per_mm"], session["hash_amplitude_uv"] = (float(v) for v in np.exp(x))
            noise = v1.match_noise(payload, stats=stats, iterations=2 if step else 4)
            now = run(x)
            r = residual(now)
            history.append({"hash_units_per_mm": float(np.exp(x[0])), "hash_amplitude_uv": float(np.exp(x[1])),
                            "loss": float(r @ r), "none_per_s": now["variants"]["global"]["per_s_by_sigma"]["none"]})
            print(json.dumps(history[-1]), "want", want.tolist(), flush=True)
            if step == iterations or (step and history[-1]["loss"] > 0.9 * history[-2]["loss"]):
                break                                      # two steps in a row give the same match
            jac = np.stack([(residual(run(x + 0.15 * e)) - r) / 0.15 for e in np.eye(2)], axis=1)
            steps = [np.clip(np.linalg.solve(jac.T @ jac + ridge * np.trace(jac.T @ jac) * np.eye(2), -jac.T @ r), -1.0, 1.0)
                     for ridge in (0.001, 0.05)]
            losses = [float(np.sum(residual(run(x + s)) ** 2)) for s in steps]
            if min(losses) >= history[-1]["loss"]:
                break
            x = x + steps[int(np.argmin(losses))]
        session["hash_units_per_mm"], session["hash_amplitude_uv"] = history[-1]["hash_units_per_mm"], history[-1]["hash_amplitude_uv"]
    BACKGROUND_PATH.write_text(json.dumps({"payload": payload, "target": target, "got": now, "history": history,
                                           "noise": {"target": noise["target"], "got": noise["history"][-1]}}) + "\n")


# ---------------------------------------------------------------- task gains

# name: (where, key, start or None for a factor on every region, step, lower, upper, scale) as in refine_v3
GAINS: dict[str, tuple[str, float | None, float, float, float, str]] = {
    "movement_gain_mean": ("all", None, 1.0, -20.0, 40.0, "factor"),
    "movement_gain_sd": ("all", None, 0.2, 0.1, 5.0, "log"),
    "movement_tail": ("tuning", None, 0.07, 0.0, 0.6, "linear"),
    "movement_skew": ("tuning", 0.1, 0.15, 0.0, 1.0, "linear"),
    "movement_rate_slope": ("tuning", None, 0.1, -0.5, 1.0, "linear"),
    "stim_gain_sd": ("all", None, 0.2, 0.1, 5.0, "log"),
    "stim_tail": ("tuning", None, 0.07, 0.0, 0.6, "linear"),
    "choice_gain_sd": ("all", None, 0.2, 0.1, 5.0, "log"),
    "choice_tail": ("tuning", None, 0.07, 0.0, 0.6, "linear"),
    "rate_slope": ("tuning", None, 0.1, -0.5, 1.0, "linear"),
}
GAIN_MOMENTS = ("glm_move", "glm_stim", "glm_choice", "ln_move")


def gain_values(base: dict[str, Any], x: np.ndarray) -> dict[str, float]:
    tuning, out = base["dynamics"]["tuning"], {}
    for v, (name, (where, start, step, lo, hi, scale)) in zip(x, GAINS.items()):
        first = 1.0 if where == "all" else tuning.get(name, tuning["tail"]) if start is None else start
        value = math.exp(v * step) if scale == "log" else first + v * step
        out[name] = float(np.clip(value, lo, hi))
    return out


def install_gains(base: dict[str, Any], values: dict[str, float]) -> dict[str, Any]:
    body = copy.deepcopy(base)
    for name, value in values.items():
        if GAINS[name][0] == "all":
            v1._scale_everywhere(body, name, value)
        else:
            body["dynamics"]["tuning"][name] = value
    return body


def gains(iterations: int = 4) -> None:
    """Gauss-Newton on the moments of the task responses alone; everything else keeps its ibl_v3 value."""
    window, rows, _ = v3.real_side()
    real = joint.real_sessions(v3.UNITS_PATH, rows)
    target = joint.moments(real)
    tol = joint.tolerance(target, joint.bootstrap_se(real))
    names = joint.names()
    use = np.array([n.split("|")[0] in GAIN_MOMENTS for n in names]) & np.isfinite(target)
    base = copy.deepcopy(load_priors(BASE).payload)
    seeds = {k: v3.balanced_seeds(a, b, n) for k, (a, b, n) in
             {"jacobian": (7001, 7201, 24), "fit": (7201, 7801, 60), "check": (8001, 8401, 60)}.items()}
    units = {k: v3.unit_counts(rows, len(v)) for k, v in seeds.items()}
    x, history = np.zeros(len(GAINS)), []
    with ProcessPoolExecutor(4) as pool:
        def run(points: list[np.ndarray], kind: str) -> list[np.ndarray]:
            bodies = [install_gains(base, gain_values(base, p)) for p in points]
            return [joint.moments(s) for s in joint.simulate_all(bodies, seeds[kind], units[kind], pool)]

        def scaled(got: np.ndarray) -> np.ndarray:
            return np.where(use & np.isfinite(got), (got - target) / tol, 0.0)[use]

        now = scaled(run([x], "fit")[0])
        first = float(np.mean(now ** 2))
        for _ in range(iterations):
            began = time.time()
            parts = [scaled(g) for g in run([x, *(x + e for e in np.eye(x.size))], "jacobian")]
            jac = np.stack([p - parts[0] for p in parts[1:]], axis=1)
            steps = [np.clip(np.linalg.solve(jac.T @ jac + ridge * np.eye(x.size), -jac.T @ now), -3, 3)
                     for ridge in (0.3, 1.0, 3.0, 10.0, 30.0)]
            tried = [scaled(g) for g in run([x + s for s in steps], "fit")]
            best = int(np.argmin([np.mean(t ** 2) for t in tried]))
            before, after = float(np.mean(now ** 2)), float(np.mean(tried[best] ** 2))
            if after < before:
                x, now = x + steps[best], tried[best]
            history.append({"before": before, "after": after, "values": gain_values(base, x), "seconds": round(time.time() - began)})
            print(json.dumps(history[-1]), flush=True)
            if before - after < 0.02 * before:
                break
        old, new = run([np.zeros(x.size), x], "check")
    moments = {n: [float(target[i]), float(tol[i]), float(old[i]), float(new[i])] for i, n in enumerate(names) if use[i]}
    whole = {k: v3.loss(g, target, tol) for k, g in (("ibl_v3", old), ("ibl_v4", new))}
    GAINS_PATH.write_text(json.dumps({
        "values": gain_values(base, x), "history": history, "seeds": seeds, "start_mean_square": first, "moments": moments,
        "check_mean_square": {"ibl_v3": float(np.mean(scaled(old) ** 2)), "ibl_v4": float(np.mean(scaled(new) ** 2))},
        "loss_of_all_moments_on_check_seeds": whole,
        "moment_columns": ["target", "tolerance", "ibl_v3 with fresh seeds", "ibl_v4 with fresh seeds"]}) + "\n")
    print("check", json.loads(GAINS_PATH.read_text())["check_mean_square"], whole)


# ---------------------------------------------------------------- write

def write() -> None:
    found, back, gain = (json.loads(p.read_text()) for p in (CLUSTERS_PATH, BACKGROUND_PATH, GAINS_PATH))
    body = install_gains(back["payload"], gain["values"])
    label = {
        "units_per_mm": ("measured", "clusters with label 1 on each stretch of 74 calibration insertions"),
        "multiunit": ("measured", "rate and amplitude of clusters with label below 1; amplitude scaled from the median spike "
                      "amplitude to the trough of the mean waveform with the ratio found on good units"),
        "multiunit_dynamics": ("assumed", "spike statistics, tuning, waveform shape and distance of poorly isolated clusters "
                               "follow the rules of good units; a real one may mix several neurons"),
        "hash_units_per_mm": ("inferred", "events of the frozen detector that match no sorted cluster, by size, on 12 "
                              "calibration insertions; trades off against hash_rate_hz, which is a placeholder"),
        "hash_amplitude_uv": ("inferred", "as hash_units_per_mm"),
        "hash_amplitude_min_uv": ("assumed", "about two noise SD; smaller units are part of the matched noise"),
        "hash_amplitude_max_uv": ("assumed", "far above the fitted scale"),
    }
    for key, (kind, text) in label.items():
        v1._note(body, key, kind, text)
    for key in GAINS:
        v1._note(body, key if GAINS[key][0] == "all" else f"tuning.{key}", "inferred",
                 "fitted by simulation to the task responses of 74 calibration windows (refine_v4.py)")
    body["name"], body["version"] = "ibl_v4", "ibl-v4.0"
    body["provenance"]["refine_v4"] = {
        "script": "simfactory/calibrate/refine_v4.py", "report": "reports/simfactory/refine_v4.json", "base": BASE,
        "base_digest": load_priors(BASE).digest, "manifest_sha256": splits.manifest_sha256(),
        "extract_sha256": hashlib.sha256(extended.REPORT_PATH.read_bytes()).hexdigest()}
    validate_priors(body)
    PRIORS_PATH.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    REPORT_PATH.write_text(json.dumps({
        "version": "refine-v4-1", "command": "python -m simfactory.calibrate.refine_v4 clusters|background|gains|write",
        "split": "calibration", "clusters": {k: v for k, v in found.items() if k not in ("segments", "rows")},
        "background": {k: v for k, v in back.items() if k != "payload"}, "sigma_edges": [*SIGMA_EDGES[:-1], None],
        "gains": gain}, indent=1) + "\n")
    print("wrote", PRIORS_PATH, load_priors("ibl_v4").digest)


if __name__ == "__main__":
    commands = {"clusters": clusters, "background": background, "gains": gains, "write": write}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
