"""detector-v2.3 (5-contact MLP gate) under reports/phase16/detect_rule_v23.json. Runs in data/ibl-venv (sklearn).

    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/hybrid23.py dev       # LOSO training + theta choice + final model
    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/hybrid23.py manifest  # reserve the new locked insertions
    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/hybrid23.py fetch     # download their windows
    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/hybrid23.py locked    # single use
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
from scripts.phase5.detectors import filter_causal
from scripts.phase7.hybrid import _match, build_library
from scripts.phase16 import hybrid16 as H
from scripts.phase16.detectors16 import D16, V2, Logistic, MLPGate, candidates, front_end, snippet_features
from scripts.phase16.split16 import all_windows

OUT = ROOT / "reports" / "phase16"
RULE = OUT / "detect_rule_v23.json"
DEV_OUT, GATE_FILE = OUT / "dev_v23.json", OUT / "v23_gate.json"
MANIFEST, LOCK_OUT = OUT / "split_manifest_v23.json", OUT / "locked_v23.json"
V22 = "TS_w0@1"
THETAS = [float(x) for x in np.arange(-4.0, 6.01, 0.5)]
CFG = D16(two_stage=True)


def rule() -> dict:
    return json.loads(RULE.read_text())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def v22_models() -> dict:
    return {"TS_w0": Logistic.from_dict(json.loads((OUT / "ts_models.json").read_text())["models"]["TS_w0"])}


def dev_specs() -> list[dict]:
    ss = rule()["dev"]["sessions"]
    return sorted([w for w in all_windows() if w["session"] in ss], key=lambda w: (ss.index(w["session"]), w["t0_s"]))


def jobs(specs):
    pids = {w["session"]: w["pid"] for w in specs}
    libs = {s: build_library(p[:8]) for s, p in pids.items()}
    for s, l in libs.items():
        assert len(l) >= 3, f"{s}: {len(l)} templates"
    return [(window_path(w["pid"], w["t0_s"], w["duration_s"]), w, libs[w["session"]]) for w in specs], libs


# ------------------------------------------------------------------- training
def train_window5(args) -> dict:
    path, spec, library, n_inj, seed = args[:5]
    corrected_labels = len(args) > 5 and args[5]
    w = load_window(path)
    hyb, truth = H._hybrid(w, spec, library, n_inj, seed)
    dist = H._distances(w)
    fe = front_end(hyb, CFG, w["coordinates_um"], filter_causal(hyb, V2))
    sub = [e for e in candidates(fe, CFG) if e.normalized_amplitude < CFG.keep_sigma]
    if not sub:
        return {"session": spec["session"], "x": np.zeros((0, 160), np.float32), "y": np.zeros(0, np.int8)}
    ev_s = np.array([e.sample for e in sub], dtype=np.int64); ev_c = np.array([e.channel for e in sub], dtype=int)
    _, pos = _match(ev_s, ev_c, truth["sample"], truth["contact"], dist, H.RADIUS_UM)
    ref_s = np.rint(w["sorter_times_s"] * w["fs"]).astype(np.int64); ref_c = np.asarray(w["sorter_local_channel"], dtype=int)

    def near(ts, tc):
        if len(ts) == 0:
            return np.zeros(len(ev_s), dtype=bool)
        return ((np.abs(ev_s[:, None] - ts[None]) <= H.NEG_GAP) & (dist[np.ix_(ev_c, tc)] <= H.NEG_RADIUS_UM)).any(axis=1)

    if corrected_labels:      # v2.3b: positives only for injected spikes < 5 sigma; echoes of >= 5 sigma spikes dropped
        from scripts.phase5.metrics import match_optimal
        amp_m = np.full(len(sub), np.nan)
        for d_, r_, _ in match_optimal(ev_s, truth["sample"], H.TOL_SAMPLES, dist[np.ix_(ev_c, truth["contact"])] <= H.RADIUS_UM):
            amp_m[d_] = truth["amp"][r_]
        echo = pos & (amp_m >= 5.0)
        pos = pos & (amp_m < 5.0)
        keep = (pos | (~near(truth["sample"], truth["contact"]) & ~near(ref_s, ref_c))) & ~echo
    else:
        keep = pos | (~near(truth["sample"], truth["contact"]) & ~near(ref_s, ref_c))
    x = snippet_features(fe["det"], fe["bd"], fe["sd"], [e for e, k in zip(sub, keep) if k], fe["neighbours4"])
    return {"session": spec["session"], "x": x.astype(np.float32), "y": pos[keep].astype(np.int8)}


def fit_mlp(x: np.ndarray, y: np.ndarray) -> MLPGate:
    from sklearn.neural_network import MLPClassifier
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.r_[pos, rng.choice(neg, min(len(neg), 8 * len(pos)), replace=False)]
    mu, sd = x[idx].mean(axis=0), x[idx].std(axis=0) + 1e-6
    m = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=0)
    m.fit((x[idx] - mu) / sd, y[idx])
    return MLPGate(m.coefs_[0].astype(float), m.intercepts_[0].astype(float), m.coefs_[1].ravel().astype(float),
                   float(m.intercepts_[1][0]), mu.astype(float), sd.astype(float), 5,
                   {"n_pos": int(len(pos)), "n_neg_used": int(len(idx) - len(pos)), "n_iter": int(m.n_iter_)})


def _fit(kind, xs, ys):
    if kind == "mlp":
        return fit_mlp(xs, ys)
    from scripts.phase16.detectors16 import fit_logistic
    return fit_logistic(xs[:, :96].astype(float), ys.astype(float))


def _fit_job(args):
    held, xs, ys, kind = args if len(args) == 4 else (*args, "mlp")
    return held, _fit(kind, xs, ys)


def train(job_list, seed, loso: bool, corrected: bool = False, kinds=("mlp",), data=None):
    """Returns {kind: model or {held_session: model}} for corrected labels, else the v2.3 result (mlp only)."""
    n_inj = H.rule()["injections_per_window"]
    if data is None:
        with ProcessPoolExecutor(max_workers=H.WORKERS) as ex:
            data = list(ex.map(train_window5, [(p, s, lib, n_inj, seed, corrected) for p, s, lib in job_list]))
    if corrected:
        print(f"  training data (corrected labels): {sum(int(d['y'].sum()) for d in data)} pos / "
              f"{sum(int((1 - d['y']).sum()) for d in data)} neg", flush=True)
        sessions = sorted({d["session"] for d in data})
        out = {}
        for kind in kinds:
            if not loso:
                out[kind] = _fit(kind, np.concatenate([d["x"] for d in data]), np.concatenate([d["y"] for d in data]))
                continue
            args = []
            for held in sessions:
                tr = [d for d in data if d["session"] != held]
                args.append((held, np.concatenate([d["x"] for d in tr]), np.concatenate([d["y"] for d in tr]), kind))
            with ProcessPoolExecutor(max_workers=4) as ex:
                out[kind] = dict(ex.map(_fit_job, args))
        return out, data
    print(f"  training data: {sum(int(d['y'].sum()) for d in data)} pos / {sum(int((1 - d['y']).sum()) for d in data)} neg", flush=True)
    sessions = sorted({d["session"] for d in data})
    if not loso:
        return fit_mlp(np.concatenate([d["x"] for d in data]), np.concatenate([d["y"] for d in data]))
    fit_args = []
    for held in sessions:
        tr = [d for d in data if d["session"] != held]
        fit_args.append((held, np.concatenate([d["x"] for d in tr]), np.concatenate([d["y"] for d in tr])))
    with ProcessPoolExecutor(max_workers=4) as ex:
        return dict(ex.map(_fit_job, fit_args))


# ---------------------------------------------------------------------- stages
def stage_dev():
    r = rule()
    t0 = time.time()
    jl, libs = jobs(dev_specs())
    print(f"{len(jl)} dev windows over {len(libs)} sessions", flush=True)
    loso = train(jl, r["dev"]["training_seed"], loso=True)
    print(f"  LOSO models trained ({time.time() - t0:.0f}s)", flush=True)
    models = v22_models() | {"TS_mlp": loso}
    names = [H.REF, V22] + [H.ts_name("TS_mlp", th) for th in THETAS]
    res = H.evaluate(jl, names, H.rule()["injections_per_window"], r["dev"]["eval_seed"], None, models)
    table = {n: H.summarize_config(res, n) for n in names}
    _, fd22 = H._pool(res, np.arange(len(res)), V22)
    ok = []
    for n in names[2:]:
        _, fd = H._pool(res, np.arange(len(res)), n)
        table[n]["fd_ratio_vs_v22"] = fd / fd22
        if fd / fd22 <= 1.00:
            ok.append(n)
    chosen = max(ok, key=lambda n: table[n]["primary_corrected_3to5"])
    theta = float(chosen.partition("@")[2])
    cmp_ = H.compare(res, chosen, ref=V22)
    print(f"  chosen theta {theta}: primary {table[chosen]['primary_corrected_3to5']:.3f} vs v2.2 "
          f"{table[V22]['primary_corrected_3to5']:.3f} (v2.1 {table[H.REF]['primary_corrected_3to5']:.3f}); "
          f"delta {cmp_['delta']:+.3f} [{cmp_['delta_ci95'][0]:+.3f}, {cmp_['delta_ci95'][1]:+.3f}] "
          f"FD x{table[chosen]['fd_ratio_vs_v22']:.2f} of v2.2", flush=True)
    print("  per session: " + " ".join(f"{s} {d:+.3f}" for s, d in cmp_["delta_by_session"].items() if d is not None), flush=True)
    final = train(jl, r["dev"]["training_seed"], loso=False)
    GATE_FILE.write_text(json.dumps({"theta": theta, "trained_on": r["dev"]["sessions"], "seed": r["dev"]["training_seed"],
                                     "model": final.as_dict()}))
    DEV_OUT.write_text(json.dumps({"rule_sha256": sha(RULE), "n_windows": len(res), "seconds": time.time() - t0,
                                   "table": table, "chosen": chosen, "theta": theta, "v23_vs_v22": cmp_,
                                   "v22_vs_v21": H.compare(res, V22), "v23_vs_v21": H.compare(res, chosen)}, indent=1))
    print(f"wrote {DEV_OUT.name}, {GATE_FILE.name} ({time.time() - t0:.0f}s)")


def candidates_locked() -> list[dict]:
    used = {w["pid"] for w in all_windows()}
    for f in ["reports/phase5/split_manifest.json", "reports/phase6/split_manifest_phase6.json"] + \
             [f"reports/phase{p}/split_manifest_phase{p}.json" for p in (10, 11, 12, 14, 15)]:
        d = json.loads((ROOT / f).read_text())
        used |= {w["pid"] for w in d["windows"]} | {s.get("pid") for s in d.get("skipped_for_availability") or []}
    cands = {}
    for f in ("reports/phase11/insertion_search.json", "reports/phase14/insertion_search14.json",
              "reports/phase15/insertion_search15.json", "reports/phase16/insertion_search16.json"):
        p = ROOT / f
        if p.exists():
            for c in json.loads(p.read_text()):
                if c.get("vis", 0) >= 32 and c.get("raw_ap") and c["pid"] not in used:
                    cands[c["pid"]] = c
    return [cands[k] for k in sorted(cands)]


def stage_manifest():
    if MANIFEST.exists():
        sys.exit("manifest exists; the v2.3 locked set must not be redrawn")
    from one.api import ONE
    one = ONE(base_url="https://openalyx.internationalbrainlab.org", username="intbrainlab", password="international",
              silent=True, cache_dir="data/neuropixels/ibl_cache")
    rng = np.random.default_rng(20261128)
    sessions, wins, skipped = {}, [], []
    for c in candidates_locked():
        if len(sessions) == 8:
            break
        try:
            eid, probe = one.pid2eid(c["pid"])
            ts = np.asarray(one.load_dataset(eid, "_spikeglx_*.timestamps.npy", collection=f"raw_ephys_data/{probe}"), float)
        except Exception as e:  # noqa: BLE001
            skipped.append({"pid": c["pid"], "reason": f"{type(e).__name__}: {str(e)[:80]}"}); continue
        if ts.shape[0] < 3:
            skipped.append({"pid": c["pid"], "reason": f"degenerate probe sync {ts.shape}"}); continue
        total = float(ts[-1, 0] / 30000.0)
        key = f"Y{len(sessions) + 1}"
        sessions[key] = dict(pid=c["pid"], eid=str(eid), lab=c["lab"], probe_duration_s=total, vis_contacts=c["vis"])
        slots = np.arange(300.0, total - 180.0, 60.0)
        for i in np.sort(rng.choice(len(slots), size=12, replace=False)):
            wins.append(dict(session=key, pid=c["pid"], t0_s=round(float(slots[i] + rng.uniform(0, 30)), 3),
                             duration_s=2.0, split="locked_v23"))
    MANIFEST.write_text(json.dumps(dict(seed=20261128, window_s=2.0, skipped_for_availability=skipped,
                                        rule="detector-v2.3 locked set, reserved before any download; single use",
                                        sessions=sessions, windows=wins), indent=1) + "\n")
    print(json.dumps(sessions, indent=1), len(wins), "windows; skipped", skipped)


def stage_fetch():
    from scripts.phase5.data import fetch_window
    for w in json.loads(MANIFEST.read_text())["windows"]:
        if window_path(w["pid"], w["t0_s"], w["duration_s"]).exists():
            continue
        for attempt in range(4):
            try:
                fetch_window(w["pid"], w["t0_s"], w["duration_s"]); print("ok", w["session"], w["t0_s"], flush=True); break
            except Exception as e:  # noqa: BLE001
                print("retry", attempt, w["session"], type(e).__name__, str(e)[:80], flush=True); time.sleep(10)
        else:
            print("FAILED", w["session"], w["t0_s"], flush=True)


def stage_locked():
    if LOCK_OUT.exists():
        sys.exit(f"{LOCK_OUT.name} exists: the locked run is single use")
    r = rule()
    man = json.loads(MANIFEST.read_text())
    specs = [w for w in man["windows"] if window_path(w["pid"], w["t0_s"], w["duration_s"]).exists()]
    pids = {w["session"]: w["pid"] for w in specs}
    libs = {s: build_library(p[:8]) for s, p in pids.items()}
    eligible = {s for s, l in libs.items() if len(l) >= 3}
    specs = [w for w in specs if w["session"] in eligible]
    gate = json.loads(GATE_FILE.read_text())
    chosen = H.ts_name("TS_mlp", gate["theta"])
    frozen = {"candidate": chosen, "gate_sha256": sha(GATE_FILE), "rule_sha256": sha(RULE), "dev_sha256": sha(DEV_OUT),
              "manifest_sha256": sha(MANIFEST), "templates": {s: len(l) for s, l in libs.items()},
              "eligible_sessions": sorted(eligible)}
    LOCK_OUT.write_text(json.dumps({"status": "started", "frozen": frozen}, indent=1))       # single-use marker
    jl = [(window_path(w["pid"], w["t0_s"], w["duration_s"]), w, libs[w["session"]]) for w in specs]
    models = v22_models() | {"TS_mlp": MLPGate.from_dict(gate["model"])}
    names = [H.REF, V22, chosen]
    res = H.evaluate(jl, names, H.rule()["injections_per_window"], r["locked"]["seed"], None, models)
    c = H.compare(res, chosen, ref=V22)
    srt = H.sorter_summary(H.sorter_eval(jl, names, None, models), names, ref=V22)
    srt21 = H.sorter_summary(H.sorter_eval(jl, [H.REF, chosen], None, models), [H.REF, chosen], ref=H.REF)
    worst = min(srt["1.0"][chosen]["delta_f1_by_session"].values())
    why = []
    if not c["delta_ci95"][0] > 0:
        why.append("primary delta CI includes 0")
    if c["fd_ratio"] > 1.10:
        why.append(f"FD x{c['fd_ratio']:.2f} of v2.2")
    if worst < -0.01:
        why.append(f"a session's sorter F1 drops {worst:+.3f}")
    out = {"status": "done", "frozen": frozen, "n_windows": len(res), "v23_vs_v22": c,
           "v23_vs_v21": H.compare(res, chosen), "summary": {n: H.summarize_config(res, n) for n in names},
           "sorter_vs_v22": srt, "sorter_vs_v21": srt21, "passed": not why, "reasons": why}
    LOCK_OUT.write_text(json.dumps(out, indent=1, default=str))
    s = out["summary"]
    print(f"{len(res)} windows, sessions {sorted(eligible)}")
    print(f"primary 3-5 sigma: v2.1 {s[H.REF]['primary_corrected_3to5']:.3f}  v2.2 {s[V22]['primary_corrected_3to5']:.3f}  "
          f"v2.3 {s[chosen]['primary_corrected_3to5']:.3f}")
    print(f"v2.3 - v2.2 {c['delta']:+.3f} [{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}] FD x{c['fd_ratio']:.2f}; "
          + " ".join(f"{k} {v:+.3f}" for k, v in c["delta_by_session"].items() if v is not None))
    one = srt["1.0"]
    print(f"sorter F1 @1 ms: v2.1 {one[H.REF]['f1']:.3f} v2.2 {one[V22]['f1']:.3f} v2.3 {one[chosen]['f1']:.3f}")
    print(f"LOCKED {'PASSED' if not why else 'FAILED: ' + '; '.join(why)}")


RULE_B, DEVB_OUT, GATE_B = OUT / "detect_rule_v23b.json", OUT / "dev_v23b.json", OUT / "v23b_gate.json"
THETAS_LR = [float(x) for x in np.arange(-2.0, 6.01, 0.5)]


def stage_devb():
    r = rule()
    t0 = time.time()
    jl, libs = jobs(dev_specs())
    loso, data = train(jl, r["dev"]["training_seed"], loso=True, corrected=True, kinds=("lr", "mlp"))
    print(f"  LOSO models trained ({time.time() - t0:.0f}s)", flush=True)
    models = v22_models() | {"TS_lrB": loso["lr"], "TS_mlpB": loso["mlp"]}
    names = [H.REF, V22] + [H.ts_name("TS_lrB", th) for th in THETAS_LR] + [H.ts_name("TS_mlpB", th) for th in THETAS]
    res = H.evaluate(jl, names, H.rule()["injections_per_window"], r["dev"]["eval_seed"], None, models)
    idx = np.arange(len(res))
    table = {n: H.summarize_config(res, n) for n in names}
    _, fd22 = H._pool(res, idx, V22)
    best = {}
    for fam in ("TS_lrB", "TS_mlpB"):
        ok = []
        for n in [x for x in names if x.startswith(fam + "@")]:
            table[n]["fd_ratio_vs_v22"] = H._pool(res, idx, n)[1] / fd22
            if table[n]["fd_ratio_vs_v22"] <= 1.00:
                ok.append(n)
        best[fam] = max(ok, key=lambda n: table[n]["primary_corrected_3to5"])
    comps = {fam: H.compare(res, n, ref=V22) for fam, n in best.items()}
    for fam, c in comps.items():
        n = best[fam]
        print(f"  {n:14s} primary {table[n]['primary_corrected_3to5']:.3f} (v2.2 {table[V22]['primary_corrected_3to5']:.3f}) "
              f"delta {c['delta']:+.3f} [{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}] FD x{table[n]['fd_ratio_vs_v22']:.2f}; "
              + " ".join(f"{s} {d:+.3f}" for s, d in c["delta_by_session"].items() if d is not None), flush=True)
    fam = max(best, key=lambda f: table[best[f]]["primary_corrected_3to5"])
    go = comps[fam]["delta_ci95"][0] > 0
    final, _ = train(jl, r["dev"]["training_seed"], loso=False, corrected=True, kinds=(fam.split("_")[1][:-1],), data=data)
    model = next(iter(final.values()))
    GATE_B.write_text(json.dumps({"candidate": best[fam], "theta": float(best[fam].partition("@")[2]), "family": fam,
                                  "goes_to_locked": bool(go), "model": model.as_dict()}))
    DEVB_OUT.write_text(json.dumps({"rule_sha256": sha(RULE_B), "n_windows": len(res), "seconds": time.time() - t0,
                                    "table": table, "best": best, "vs_v22": comps, "chosen_family": fam,
                                    "goes_to_locked": bool(go)}, indent=1))
    print(f"chosen {best[fam]}; goes to locked: {go} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    {"devb": stage_devb, "dev": stage_dev, "manifest": stage_manifest, "fetch": stage_fetch, "locked": stage_locked}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
