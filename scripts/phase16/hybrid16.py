"""Phase 16 detection driver: hybrid ground truth on fresh sessions, candidate families, select, single locked run.

Rule: ``reports/phase16/detect_rule.json`` (written before any run). Templates, injection and scoring are
``scripts/phase7/hybrid.py`` unchanged; detection uses ``scripts/phase16/detectors16.py``.

    .venv/bin/python scripts/phase16/hybrid16.py dev       # grid on dev, classifier leave-one-session-out
    .venv/bin/python scripts/phase16/hybrid16.py select    # family winners on Q, R, U
    .venv/bin/python scripts/phase16/hybrid16.py locked    # single use on T, V, W, X1-X3
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.data import load_window, window_path
from scripts.phase5.detectors import filter_causal, run_detector
from scripts.phase5.metrics import paired_bootstrap_diff, pooled, window_metrics
from scripts.phase7.hybrid import AMP_EDGES, TOL_SAMPLES, _match, build_library, corrected, inject, score_events
from scripts.phase16.detectors16 import (D16, V2, V21, Logistic, build_kernel, gate_neighbours, load_gate, candidates, coords3, fit_logistic,
                                         front_end, gate_and_merge, snippet_features)
from scripts.phase16.split16 import RULE, rule, windows

OUT = ROOT / "reports" / "phase16"
KERNEL_FILE = OUT / "mf_kernel.json"
MODELS_FILE = OUT / "ts_models.json"
DEV_OUT, SEL_OUT, LOCK_OUT = OUT / "dev_detect.json", OUT / "select_detect.json", OUT / "locked_detect.json"
REF = "v2.1"
THETAS = [float(x) for x in np.arange(-2.0, 6.01, 0.5)]
SORTER_TOLS = (0.2, 0.5, 1.0, 2.0)
NULL_SHIFTS_S = (0.041, 0.073)
RADIUS_UM = 60.0
NEG_GAP = 45            # 1.5 ms: a negative training candidate has no injected/sorter spike this close...
NEG_RADIUS_UM = 100.0   # ...within this distance
WORKERS = 7
N_BOOT = 2000
FD_BUDGET = 1.20


# ---------------------------------------------------------------------- grid
def dev_grid() -> dict[str, D16]:
    g = {REF: D16(),
         "ctl_t3.5": D16(base=V21.replace(threshold_sigma=3.5)),
         "ctl_t3.75": D16(base=V21.replace(threshold_sigma=3.75))}
    for eps in (0.01, 0.1):
        for t in (3.5, 4.0, 4.5):
            g[f"W_e{eps}_t{t}"] = D16(base=V21.replace(threshold_sigma=t), whiten=True, whiten_eps_rel=eps)
    for a in (0.0, 0.5):
        for wh in (False, True):
            for t in (3.5, 4.0, 4.5, 5.0):
                g[f"MF_a{a}_w{int(wh)}_t{t}"] = D16(base=V21.replace(threshold_sigma=t), mf=True,
                                                    mf_neighbor_weight=a, whiten=wh)
    g["TS_w0"] = D16(two_stage=True)
    g["TS_w1"] = D16(two_stage=True, whiten=True)
    g["TS_mlp"] = D16(two_stage=True)          # detector-v2.3 (MLP gate); evaluated only by hybrid23.py
    g["TS_lrA"] = D16(two_stage=True)          # v2.2 recipe retrained LOSO on the 19 sessions (noise16.py)
    g["TS_lrB"] = D16(two_stage=True)          # v2.3b candidates (corrected labels); hybrid23.py only
    g["TS_mlpB"] = D16(two_stage=True)
    return g


def family(name: str) -> str:
    if name == REF:
        return "reference"
    return name.split("_")[0].replace("ctl", "lower_threshold_control")


def ts_name(name: str, theta: float) -> str:
    return f"{name}@{theta:g}"


def resolve(name: str) -> tuple[str, D16]:
    """'TS_w1@1.5' -> ('TS_w1', D16(two_stage, whiten, clf_threshold=1.5))."""
    base, _, th = name.partition("@")
    cfg = dev_grid()[base]
    return base, (cfg.replace(clf_threshold=float(th)) if th else cfg)


# ------------------------------------------------------------------ helpers
def _distances(w: dict) -> np.ndarray:
    pos = np.asarray(w["coordinates_um"])[:, :3]
    return np.linalg.norm(pos[:, None] - pos[None], axis=2)


def _hybrid(w: dict, spec: dict, library, n_inj: int, seed: int):
    base_run = run_detector(w["voltages_uv"], V2, w["coordinates_um"])
    rng = np.random.default_rng([seed, int(spec["t0_s"] * 1000), int(spec["pid"][:8], 16)])
    return inject(w["voltages_uv"], library, base_run["sigma"], V2, rng, n_inj)


def _model_for(models, session: str, base_name: str) -> Logistic | None:
    if models is None:
        return None
    m = models.get(base_name)
    if isinstance(m, dict) and "w" not in m and m.get("kind") != "mlp":
        m = m.get(session)
    if m is None:
        return None
    return load_gate(m)


def _sub_scores(fe: dict, cands, cfg: D16, model: Logistic | None) -> np.ndarray | None:
    if model is None:
        return None
    idx = [i for i, e in enumerate(cands) if e.normalized_amplitude < cfg.keep_sigma]
    s = np.full(len(cands), -np.inf)
    if idx:
        s[idx] = model.score(snippet_features(fe["det"], fe["bd"], fe["sd"], [cands[i] for i in idx], gate_neighbours(fe, model)))
    return s


# ------------------------------------------------------------------- workers
def train_window(args) -> dict:
    """Labelled 3-4 sigma candidates from a hybrid window, for the two-stage classifier."""
    path, spec, library, n_inj, seed, cfg, kernel = args
    w = load_window(path)
    hybrid, truth = _hybrid(w, spec, library, n_inj, seed)
    dist = _distances(w)
    fe = front_end(hybrid, cfg, w["coordinates_um"], filter_causal(hybrid, V2), kernel)
    cands = candidates(fe, cfg)
    sub = [e for e in cands if e.normalized_amplitude < cfg.keep_sigma]
    if not sub:
        return {"session": spec["session"], "x": np.zeros((0, 96)), "y": np.zeros(0)}
    ev_s = np.array([e.sample for e in sub], dtype=np.int64)
    ev_c = np.array([e.channel for e in sub], dtype=int)
    _, pos = _match(ev_s, ev_c, truth["sample"], truth["contact"], dist, RADIUS_UM)
    ref_s = np.rint(w["sorter_times_s"] * w["fs"]).astype(np.int64)
    ref_c = np.asarray(w["sorter_local_channel"], dtype=int)

    def near(ts, tc):
        if len(ts) == 0:
            return np.zeros(len(ev_s), dtype=bool)
        close_t = np.abs(ev_s[:, None] - ts[None, :]) <= NEG_GAP
        close_d = dist[np.ix_(ev_c, tc)] <= NEG_RADIUS_UM
        return (close_t & close_d).any(axis=1)

    neg = ~near(truth["sample"], truth["contact"]) & ~near(ref_s, ref_c)
    keep = pos | neg
    x = snippet_features(fe["det"], fe["bd"], fe["sd"], [e for e, k in zip(sub, keep) if k], fe["neighbours"])
    return {"session": spec["session"], "x": x, "y": pos[keep].astype(float)}


def eval_window(args) -> dict:
    path, spec, library, n_inj, seed, names, kernel, models = args
    w = load_window(path)
    fs, dur = w["fs"], w["duration_s"]
    coords = coords3(w["coordinates_um"], w["voltages_uv"].shape[1])
    dist = _distances(w)
    hybrid, truth = _hybrid(w, spec, library, n_inj, seed)
    ref_s = np.rint(w["sorter_times_s"] * fs).astype(np.int64)
    ref_c = np.asarray(w["sorter_local_channel"], dtype=int)
    sig = {"h": hybrid, "o": w["voltages_uv"]}
    filt = {k: filter_causal(v, V2) for k, v in sig.items()}
    fe_cache: dict = {}

    def fe(which: str, cfg: D16) -> dict:
        key = (which, cfg.front_key())
        if key not in fe_cache:
            fe_cache[key] = front_end(sig[which], cfg, w["coordinates_um"], filt[which], kernel)
        return fe_cache[key]

    # group names by base config so a two-stage front end + candidates is computed once for all thresholds
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(n.partition("@")[0], []).append(n)
    out = {"session": spec["session"], "duration_s": dur, "amp": truth["amp"], "configs": {}}
    for base_name, members in groups.items():
        _, cfg0 = resolve(members[0])
        model = _model_for(models, spec["session"], base_name)
        per = {}
        for which in ("h", "o"):
            f = fe(which, cfg0)
            cands = candidates(f, cfg0)
            scores = _sub_scores(f, cands, cfg0, model) if cfg0.two_stage else None
            for n in members:
                _, cfg = resolve(n)
                ev = gate_and_merge(cands, scores, cfg, coords)
                per.setdefault(n, {})[which] = score_events(ev, truth, dist, ref_s, ref_c, dur)
        for n in members:
            h, o = per[n]["h"], per[n]["o"]
            out["configs"][n] = {"hit60": h["hit60"], "control_hit60": o["hit60"], "fd_per_s": h["fd_per_s"],
                                 "n_events": h["n_events"], "orig_n_events": o["n_events"]}
    return out


def sorter_window(args) -> dict:
    """Sorter-referenced channel-consistent metrics on the untouched window (secondary)."""
    path, spec, names, kernel, models = args
    w = load_window(path)
    fs, dur = w["fs"], w["duration_s"]
    coords = coords3(w["coordinates_um"], w["voltages_uv"].shape[1])
    filt = filter_causal(w["voltages_uv"], V2)
    ref_t, ref_ch = w["sorter_times_s"], np.asarray(w["sorter_local_channel"], dtype=int)
    out = {"session": spec["session"], "configs": {}}
    for n in names:
        base_name, cfg = resolve(n)
        f = front_end(w["voltages_uv"], cfg, w["coordinates_um"], filt, kernel)
        cands = candidates(f, cfg)
        scores = _sub_scores(f, cands, cfg, _model_for(models, spec["session"], base_name)) if cfg.two_stage else None
        ev = gate_and_merge(cands, scores, cfg, coords)
        per_tol = {}
        for tol in SORTER_TOLS:
            m = window_metrics(ev, ref_t, fs, dur, tol, ref_ch, w["coordinates_um"], RADIUS_UM)
            chance = []
            for sh in NULL_SHIFTS_S:
                shifted = (ref_t + sh) % dur
                o = np.argsort(shifted)
                chance.append(window_metrics(ev, shifted[o], fs, dur, tol, ref_ch[o], w["coordinates_um"], RADIUS_UM)["tp"])
            per_tol[str(tol)] = {k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "n_detected",
                                                   "n_reference")} | {"chance_tp": float(np.mean(chance))}
        out["configs"][n] = per_tol
    return out


# --------------------------------------------------------------- aggregation
def _bins(amp: np.ndarray) -> np.ndarray:
    return np.digitize(amp, AMP_EDGES[1:-1])


LOW = (1, 2)   # AMP_EDGES bins 3-4 and 4-5 sigma


def _pool(results, idx, name, low_only=True):
    h = np.concatenate([results[i]["configs"][name]["hit60"] for i in idx])
    c = np.concatenate([results[i]["configs"][name]["control_hit60"] for i in idx])
    if low_only:
        b = np.concatenate([_bins(results[i]["amp"]) for i in idx])
        sel = np.isin(b, LOW)
        h, c = h[sel], c[sel]
    fd = sum(results[i]["configs"][name]["fd_per_s"] * results[i]["duration_s"] for i in idx)
    return corrected(h, c), fd


def summarize_config(results, name) -> dict:
    idx = np.arange(len(results))
    prim, fd = _pool(results, idx, name)
    allr, _ = _pool(results, idx, name, low_only=False)
    _, fd_ref = _pool(results, idx, REF)
    h = np.concatenate([r["configs"][name]["hit60"] for r in results])
    c = np.concatenate([r["configs"][name]["control_hit60"] for r in results])
    b = np.concatenate([_bins(r["amp"]) for r in results])
    dur = sum(r["duration_s"] for r in results)
    return {"primary_corrected_3to5": prim, "corrected_all": allr, "fd_per_s": fd / dur,
            "fd_ratio": fd / fd_ref if fd_ref else float("inf"),
            "corrected_by_bin": [corrected(h[b == i], c[b == i]) if (b == i).any() else None
                                 for i in range(len(AMP_EDGES) - 1)],
            "events_per_s": sum(r["configs"][name]["n_events"] for r in results) / dur}


def compare(results, cand, ref=REF, seed=0) -> dict:
    n = len(results)
    idx = np.arange(n)
    a, fa = _pool(results, idx, cand)
    b, fb = _pool(results, idx, ref)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(N_BOOT):
        j = rng.integers(0, n, n)
        diffs.append(_pool(results, j, cand)[0] - _pool(results, j, ref)[0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    sess = {}
    for s in sorted({r["session"] for r in results}):
        j = [i for i, r in enumerate(results) if r["session"] == s]
        pa, pb = _pool(results, j, cand)[0], _pool(results, j, ref)[0]
        sess[s] = None if pa is None or pb is None else pa - pb
    return {"candidate": cand, "primary": a, "reference_primary": b, "delta": a - b,
            "delta_ci95": [float(lo), float(hi)], "fd_ratio": fa / fb if fb else float("inf"),
            "delta_by_session": sess}


def sorter_summary(rows, names, ref=REF) -> dict:
    out = {}
    for tol in SORTER_TOLS:
        t = str(tol)
        per = {n: [r["configs"][n][t] for r in rows] for n in names}
        entry = {}
        for n in names:
            p = pooled(per[n])
            ctp = sum(x["chance_tp"] for x in per[n])
            cp = ctp / p["n_detected"] if p["n_detected"] else 0.0
            cr = ctp / p["n_reference"] if p["n_reference"] else 0.0
            entry[n] = {"f1": p["f1"], "precision": p["precision"], "recall": p["recall"],
                        "chance_f1": 2 * cp * cr / (cp + cr) if cp + cr else 0.0}
            if n != ref:
                d = paired_bootstrap_diff(per[n], per[ref], "f1", n_boot=N_BOOT, seed=1)
                entry[n]["delta_f1"], entry[n]["delta_f1_ci95"] = d["diff"], d["ci"]
                sess = {}
                for s in sorted({r["session"] for r in rows}):
                    a = [r["configs"][n][t] for r in rows if r["session"] == s]
                    b = [r["configs"][ref][t] for r in rows if r["session"] == s]
                    sess[s] = pooled(a)["f1"] - pooled(b)["f1"]
                entry[n]["delta_f1_by_session"] = sess
        out[t] = entry
    return out


# ------------------------------------------------------------------- stages
def libraries(split: str) -> dict[str, list[dict]]:
    pids = {w["session"]: w["pid"] for w in windows(split)}
    libs = {s: build_library(p[:8]) for s, p in pids.items()}
    for s, l in libs.items():
        assert len(l) >= 3, f"session {s} has {len(l)} templates; the rule excludes it"
    return libs


def jobs_for(split: str, libs):
    return [(window_path(w["pid"], w["t0_s"], w["duration_s"]), w, libs[w["session"]]) for w in windows(split)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train_models(split_jobs, n_inj, seed, kernel, loso: bool) -> dict:
    """{'TS_w0': {session: Logistic} or Logistic, ...}"""
    grid = dev_grid()
    out = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for name in ("TS_w0", "TS_w1"):
            data = list(ex.map(train_window, [(p, s, lib, n_inj, seed, grid[name], kernel) for p, s, lib in split_jobs]))
            sessions = sorted({d["session"] for d in data})
            if loso:
                out[name] = {}
                for held in sessions:
                    tr = [d for d in data if d["session"] != held and len(d["y"])]
                    out[name][held] = fit_logistic(np.concatenate([d["x"] for d in tr]), np.concatenate([d["y"] for d in tr]))
            else:
                tr = [d for d in data if len(d["y"])]
                out[name] = fit_logistic(np.concatenate([d["x"] for d in tr]), np.concatenate([d["y"] for d in tr]))
            print(f"  trained {name} ({'LOSO' if loso else 'all dev'}): "
                  f"{int(sum(d['y'].sum() for d in data))} pos / {int(sum((1 - d['y']).sum() for d in data))} neg", flush=True)
    return out


def evaluate(split_jobs, names, n_inj, seed, kernel, models) -> list[dict]:
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(eval_window, [(p, s, lib, n_inj, seed, names, kernel, models) for p, s, lib in split_jobs]))


def sorter_eval(split_jobs, names, kernel, models) -> list[dict]:
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(sorter_window, [(p, s, names, kernel, models) for p, s, _ in split_jobs]))


def _ser_models(models) -> dict:
    out = {}
    for k, v in models.items():
        out[k] = v.as_dict() if isinstance(v, Logistic) else {s: m.as_dict() for s, m in v.items()}
    return out


def stage_dev() -> None:
    r = rule()
    t0 = time.time()
    libs = libraries("dev")
    print("dev templates: " + ", ".join(f"{s} {len(l)}" for s, l in libs.items()), flush=True)
    kernel = build_kernel([u["template"] for l in libs.values() for u in l])
    KERNEL_FILE.write_text(json.dumps({"kernel": kernel.tolist(), "n_templates": sum(len(l) for l in libs.values()),
                                       "sessions": list(libs), "taps": len(kernel)}, indent=1))
    jobs = jobs_for("dev", libs)
    n_inj, seeds = r["injections_per_window"], r["seeds"]
    print(f"{len(jobs)} dev windows; training two-stage classifiers", flush=True)
    loso = train_models(jobs, n_inj, seeds["dev_classifier_training"], kernel, loso=True)
    final = train_models(jobs, n_inj, seeds["dev_classifier_training"], kernel, loso=False)
    MODELS_FILE.write_text(json.dumps({"trained_on": "all dev sessions", "seed": seeds["dev_classifier_training"],
                                       "models": _ser_models(final)}))
    grid = dev_grid()
    names = [n for n, c in grid.items() if not c.two_stage] + [ts_name(n, th) for n in ("TS_w0", "TS_w1") for th in THETAS]
    print(f"evaluating {len(names)} configurations", flush=True)
    res = evaluate(jobs, names, n_inj, seeds["dev_eval"], kernel, loso)
    table = {n: summarize_config(res, n) | {"family": family(n)} for n in names}
    winners = {}
    for fam in sorted({v["family"] for v in table.values()} - {"reference"}):
        ok = [n for n, v in table.items() if v["family"] == fam and v["fd_ratio"] <= FD_BUDGET and v["primary_corrected_3to5"] is not None]
        if ok:
            winners[fam] = max(ok, key=lambda n: (table[n]["primary_corrected_3to5"], -table[n]["fd_ratio"]))
    comps = {fam: compare(res, n) for fam, n in winners.items()}
    srt = sorter_summary(sorter_eval(jobs, [REF, *winners.values()], kernel, loso), [REF, *winners.values()])
    DEV_OUT.write_text(json.dumps({"rule_sha256": sha(RULE), "n_windows": len(res), "seconds": time.time() - t0,
                                   "n_injected": int(sum(len(x["amp"]) for x in res)), "table": table,
                                   "family_winners": winners, "winner_vs_v2.1": comps, "sorter": srt}, indent=1))
    show(table, winners, comps, srt)


def show(table, winners, comps, srt) -> None:
    f = lambda x: float("nan") if x is None else x
    print(f"\n{'config':22s} {'prim3-5':>8s} {'all':>6s} {'FDx':>6s}   by bin " + " ".join(
        f"{AMP_EDGES[i]:g}-{AMP_EDGES[i + 1]:g}" for i in range(len(AMP_EDGES) - 1)))
    for n, v in table.items():
        if "@" in n and n not in winners.values():
            continue
        print(f"{n:22s} {f(v['primary_corrected_3to5']):8.3f} {f(v['corrected_all']):6.3f} {v['fd_ratio']:6.2f}   "
              + " ".join(f"{f(x):.3f}" for x in v["corrected_by_bin"]))
    print("\nfamily winners (FD <= x1.20) vs v2.1:")
    for fam, c in comps.items():
        print(f"  {fam:26s} {c['candidate']:20s} delta {c['delta']:+.3f} [{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}]"
              f" FD x{c['fd_ratio']:.2f}  " + " ".join(f"{s} {f(d):+.3f}" for s, d in c["delta_by_session"].items()))
    one = srt["1.0"]
    print("\nsorter channel-consistent F1 @1 ms: " + "; ".join(
        f"{n} {v['f1']:.3f}" + (f" ({v['delta_f1']:+.3f})" if "delta_f1" in v else "") for n, v in one.items()))


def _load_models():
    d = json.loads(MODELS_FILE.read_text())["models"]
    return {k: Logistic.from_dict(v) for k, v in d.items()}


def stage_select() -> None:
    r = rule()
    dev = json.loads(DEV_OUT.read_text())
    kernel = np.asarray(json.loads(KERNEL_FILE.read_text())["kernel"])
    models = _load_models()
    cands = list(dev["family_winners"].values())
    libs = libraries("select")
    jobs = jobs_for("select", libs)
    res = evaluate(jobs, [REF, *cands], r["injections_per_window"], r["seeds"]["select_eval"], kernel, models)
    rows = []
    for c in cands:
        cmp_ = compare(res, c)
        why = []
        if not cmp_["delta_ci95"][0] > 0:
            why.append("delta CI includes 0")
        if cmp_["fd_ratio"] > FD_BUDGET:
            why.append(f"FD x{cmp_['fd_ratio']:.2f}")
        worst = min(v for v in cmp_["delta_by_session"].values() if v is not None)
        if worst < -0.02:
            why.append(f"a session drops {worst:+.3f}")
        cmp_["eligible"], cmp_["reasons"] = not why, why
        cmp_["summary"] = summarize_config(res, c)
        rows.append(cmp_)
    elig = [c for c in rows if c["eligible"]]
    chosen = max(elig, key=lambda c: (round(c["delta"], 6), -c["fd_ratio"]))["candidate"] if elig else None
    srt = sorter_summary(sorter_eval(jobs, [REF, *cands], kernel, models), [REF, *cands])
    SEL_OUT.write_text(json.dumps({"rule_sha256": sha(RULE), "dev_sha256": sha(DEV_OUT), "n_windows": len(res),
                                   "templates": {s: len(l) for s, l in libs.items()}, "reference": summarize_config(res, REF),
                                   "candidates": rows, "chosen": chosen, "sorter": srt}, indent=1))
    for c in rows:
        print(f"{c['candidate']:20s} delta {c['delta']:+.3f} [{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}] "
              f"FD x{c['fd_ratio']:.2f} -> {'ELIGIBLE' if c['eligible'] else 'no: ' + '; '.join(c['reasons'])}")
    print(f"chosen: {chosen or 'none (keep v2.1)'}")


def stage_locked() -> None:
    if LOCK_OUT.exists():
        sys.exit(f"{LOCK_OUT.name} exists: the locked run is single use")
    sel = json.loads(SEL_OUT.read_text())
    chosen = sel["chosen"]
    if not chosen:
        sys.exit("selection chose nothing; no locked run")
    r = rule()
    frozen = OUT / "detector-v2.2-candidate.json"
    base_name, cfg = resolve(chosen)
    doc = {"candidate": chosen, "config": cfg.as_dict(), "kernel_sha256": sha(KERNEL_FILE),
           "models_sha256": sha(MODELS_FILE), "rule_sha256": sha(RULE), "select_sha256": sha(SEL_OUT),
           "dev_sha256": sha(DEV_OUT)}
    frozen.write_text(json.dumps(doc, indent=1, default=str))
    LOCK_OUT.write_text(json.dumps({"status": "started", "frozen": doc}, indent=1, default=str))  # single-use marker
    kernel = np.asarray(json.loads(KERNEL_FILE.read_text())["kernel"])
    models = _load_models()
    libs = libraries("locked")
    jobs = jobs_for("locked", libs)
    res = evaluate(jobs, [REF, chosen], r["injections_per_window"], r["seeds"]["locked_eval"], kernel, models)
    c = compare(res, chosen)
    srt = sorter_summary(sorter_eval(jobs, [REF, chosen], kernel, models), [REF, chosen])
    worst_f1 = min(srt["1.0"][chosen]["delta_f1_by_session"].values())
    why = []
    if not c["delta_ci95"][0] > 0:
        why.append("primary delta CI includes 0")
    if c["fd_ratio"] > 1.25:
        why.append(f"FD x{c['fd_ratio']:.2f}")
    if worst_f1 < -0.01:
        why.append(f"a session's sorter F1 drops {worst_f1:+.3f}")
    out = {"status": "done", "frozen": doc, "n_windows": len(res), "templates": {s: len(l) for s, l in libs.items()},
           "hybrid": c, "reference": summarize_config(res, REF), "candidate": summarize_config(res, chosen),
           "sorter": srt, "passed": not why, "reasons": why}
    LOCK_OUT.write_text(json.dumps(out, indent=1, default=str))
    print(f"{chosen}: delta {c['delta']:+.3f} [{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}] FD x{c['fd_ratio']:.2f}")
    print("sessions: " + " ".join(f"{s} {d:+.3f}" for s, d in c["delta_by_session"].items() if d is not None))
    s1 = srt["1.0"]
    print(f"sorter F1 @1 ms: v2.1 {s1[REF]['f1']:.3f} -> {s1[chosen]['f1']:.3f} ({s1[chosen]['delta_f1']:+.3f})")
    print(f"LOCKED {'PASSED' if not why else 'FAILED: ' + '; '.join(why)}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"dev": stage_dev, "select": stage_select, "locked": stage_locked}.get(
        stage, lambda: sys.exit("usage: hybrid16.py dev|select|locked"))()
