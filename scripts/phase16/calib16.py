"""Phase 16 B2: cross-animal calibration cost (data/dl-venv; rule: reports/phase16/decode_rule.json).

Usage:
  calib16.py pmlr   <mouse> <task>                 per-mouse logistic on k labelled trials
  calib16.py dp15   <mouse> <task>                 D-P15 zero-shot (k=0) and refit on training mice + k trials
  calib16.py shared <mouse|eval> <task> [kind]     shared GRU/transformer: pretrain on the training mice (checkpointed
                                                   every epoch), fit only the new mouse's read-in; 'eval' pretrains on
                                                   all 24 dev mice and adapts every secondary or locked mouse whose
                                                   marker is set
  calib16.py mark <secondary|locked>               single-use marker for b2 (written to the rule before the run)
  calib16.py freeze                                dev selections -> reports/phase16/decode/frozen_b2.json
  calib16.py summarize                             -> reports/phase16/decode/b2_summary.json
Dev mice are evaluated over every hyperparameter in the rule's grid; secondary / locked mice only with frozen values.
Every result file is rewritten atomically after each k, so an interrupted job resumes at the next k.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from edge.phase16 import data16 as DD  # noqa: E402
from edge.phase16 import shared as S  # noqa: E402

OUT = ROOT / "reports/phase16/decode/b2"
CKPT = Path(os.environ.get("NS16_CKPT", ROOT / "data/phase16_ckpt")) / "b2"
FROZEN = ROOT / "reports/phase16/decode/frozen_b2.json"
KS = (0, 1, 2, 5, 10, 20)
SEEDS = (0, 1, 2, 3, 4)
GRID = {"pmlr": (1e-3, 1e-2, 1e-1, 1.0), "dp15": (1.0, 10.0, 100.0), "shared": (0.1, 1.0, 10.0)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def threads():
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))


def mouse_set(m, rule):
    M = rule["mice"]
    return "dev" if m in M["dev"] else "secondary" if m in M["secondary_reused"] else "locked" if m in M["locked"] else None


def grid_for(method, m, task, k, rule):
    """Dev: the full grid. Secondary / locked: only the frozen value (requires frozen_b2.json and the marker)."""
    s = mouse_set(m, rule)
    if s == "dev":
        return GRID[method]
    if not rule["locked_use"].get(f"b2_{s}"):
        raise SystemExit(f"b2_{s} marker not set")
    fz = json.loads(FROZEN.read_text())
    return (fz["choice"][method][task][str(k)],)


def save(path: Path, res: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(res) + "\n"); os.replace(tmp, path)


def load_res(path: Path, base: dict) -> dict:
    return json.loads(path.read_text()) if path.exists() else base


def new_mouse(m, task):
    """Calibration pool / fixed test half and label-free unit standardization of the new mouse."""
    C, y, units = DD.load_block(m, task)
    pool, test = S.calib_split(y)
    return C, y, units, pool, test


# ----------------------------------------------------------------------------------------------------- per-mouse LR
def run_pmlr(m, task):
    rule = DD.rule(); grp = mouse_set(m, rule)
    path = OUT / f"pmlr_{m}_{task}.json"
    C, y, _, pool, test = new_mouse(m, task)
    X = C.sum(2).astype(np.float32); X = (X - X.mean(0)) / (X.std(0) + 1e-3)    # label-free, all block trials
    nc = len(DD.CLASSES[task])
    res = load_res(path, {"method": "per_mouse_lr", "mouse": m, "set": grp, "task": task, "n_test": int(test.sum()), "k": {}})
    for k in KS[1:]:
        if str(k) in res["k"]:
            continue
        r = {}
        for lam in grid_for("pmlr", m, task, k, rule):
            r[str(lam)] = [S.bacc(y[test], S.softmax_lr(X[s], y[s], nc, lam, Xte=X[test])[2].argmax(1))
                           for s in (S.sample_k(y, pool, k, sd) for sd in SEEDS)]
        res["k"][str(k)] = r; save(path, res); log("pmlr", m, task, k, {a: round(float(np.mean(b)), 3) for a, b in r.items()})


# ------------------------------------------------------------------------------------------------------------ D-P15
def dp15_feats(mice, task, centres, spec):
    from edge.phase15 import xanimal as X
    F, Y = [], []
    for s in mice:
        C, y, units = DD.load_block(s, task)
        F.append(X.features(C.astype(np.float32), DD.xanimal_dict(units), spec, centres)); Y.append(y)
    return F, Y


def train_mice(m, rule):
    dev = rule["mice"]["dev"]
    return [s for s in dev if s != m]                # LOMO for a dev mouse; all 24 dev mice for secondary / locked


def run_dp15(m, task):
    from edge.phase15 import xanimal as X
    rule = DD.rule(); grp = mouse_set(m, rule); threads()
    if grp != "dev":
        grid_for("dp15", m, task, 1, rule)           # marker + frozen checks before anything is decoded
    path = OUT / f"dp15_{m}_{task}.json"
    res = load_res(path, {"method": "dp15_refit", "mouse": m, "set": grp, "task": task, "k": {}})
    if all(str(k) in res["k"] for k in KS):
        return
    spec = X.Spec(groups=("area", "fclust"), bin_ms=25, unit_norm="none", sess_norm="z", C=0.1, model="lr")
    tr = train_mice(m, rule)
    P = []
    for s in tr:
        C, _, _ = DD.load_block(s, task); P.append(X.fclust_profiles(C.astype(np.float32), spec))
    centres = X.kmeans(np.vstack(P), spec.k_fclust, seed=0)
    Ftr, Ytr = dp15_feats(tr, task, centres, spec)
    Xtr, ytr = np.vstack(Ftr), np.concatenate(Ytr)
    C, y, units = DD.load_block(m, task)
    Xte = X.features(C.astype(np.float32), DD.xanimal_dict(units), spec, centres)
    pool, test = S.calib_split(y)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    nc = len(DD.CLASSES[task])
    W0 = S.softmax_lr(A, ytr, nc, 1.0 / (spec.C * len(ytr)), iters=300)     # sklearn C=0.1 objective in mean form
    res["n_train_mice"] = len(tr); res["n_features"] = int(A.shape[1]); res["n_test"] = int(test.sum())
    p0 = S.softmax_np(B[test] @ W0[0] + W0[1]).argmax(1)
    res["k"]["0"] = {"zero_shot": [S.bacc(y[test], p0)] * len(SEEDS)}; save(path, res); log("dp15", m, task, 0, round(res["k"]["0"]["zero_shot"][0], 3))
    for k in KS[1:]:
        if str(k) in res["k"]:
            continue
        r = {}
        for w in grid_for("dp15", m, task, k, rule):
            sc = []
            for sdd in SEEDS:
                s = S.sample_k(y, pool, k, sdd)
                Xa = np.vstack([A, B[s]]); ya = np.concatenate([ytr, y[s]]); wa = np.concatenate([np.ones(len(ytr)), np.full(len(s), w)])
                Wk = S.softmax_lr(Xa, ya, nc, 1.0 / (spec.C * wa.sum()), w=wa, W0=W0, iters=100)
                sc.append(S.bacc(y[test], S.softmax_np(B[test] @ Wk[0] + Wk[1]).argmax(1)))
            r[str(w)] = sc
        res["k"][str(k)] = r; save(path, res); log("dp15", m, task, k, {a: round(float(np.mean(b)), 3) for a, b in r.items()})


# ----------------------------------------------------------------------------------------------------------- shared
def shared_cfg(rule, kind):
    c = rule["B2_calibration"]["shared_config"][kind]
    return c


def prep_shared(s, task):
    C, y, units = DD.load_block(s, task)
    X = np.minimum(S.rebin(C, 10), 255).astype(np.uint8)
    mu, sd = S.unit_stats(X)
    return X, y, DD.groups_of(units), mu, sd


def pretrain_for(train, task, kind, rule, tag):
    import torch
    cfg = shared_cfg(rule, kind)
    key = hashlib.sha256(json.dumps([sorted(train), task, kind, cfg]).encode()).hexdigest()[:12]
    CKPT.mkdir(parents=True, exist_ok=True)
    final = CKPT / f"shared_{tag}_{task}_{kind}_{key}.final.pt"
    data = {s: prep_shared(s, task) for s in train}
    if final.exists():
        model = S.SharedModel({s: v[2] for s, v in data.items()}, len(DD.CLASSES[task]), kind, hidden=cfg["hidden"], layers=cfg["layers"], T=25)
        model.load_state_dict(torch.load(final, weights_only=False)); log("loaded", final.name)
        return model, key
    model = S.pretrain_shared(data, len(DD.CLASSES[task]), kind, hidden=cfg["hidden"], layers=cfg["layers"], lam_D=cfg["lam_D"],
                              epochs=cfg["epochs"], batch=cfg["batch"], lr=cfg["lr"], wd=cfg["wd"], seed=0,
                              dev=os.environ.get("NS16_DEVICE", "cpu"), max_trials=cfg["max_trials"], log=log,
                              ckpt=str(CKPT / f"shared_{tag}_{task}_{kind}_{key}.ckpt.pt"))
    torch.save(model.state_dict(), final)
    return model, key


def adapt_mouse(base, m, task, kind, rule, key, extras=False):
    import torch
    grp = mouse_set(m, rule)
    path = OUT / f"shared_{kind}_{m}_{task}.json"
    res = load_res(path, {"method": f"shared_{kind}", "mouse": m, "set": grp, "task": task, "backbone_key": key, "k": {}})
    X, y, g, mu, sd = prep_shared(m, task)
    Z = S.zscore(X, mu, sd); pool, test = S.calib_split(y)
    res["n_test"] = int(test.sum())
    res["params"] = {"backbone": base.shared_params(), "readin_new_mouse": int(len(g) * base.backbone.G.shape[1] + base.backbone.G.shape[1])}
    for k in KS:
        if str(k) in res["k"]:
            continue
        r = {}
        for lam in (grid_for("shared", m, task, k, rule) if k else ("prior",)):
            sc = []
            for sdd in SEEDS:
                s = S.sample_k(y, pool, k, sdd)
                dv = os.environ.get("NS16_DEVICE", "cpu")
                mdl = S.fit_readin(copy.deepcopy(base), Z[s] if k else None, y[s] if k else None, g, lam=float(lam) if k else 0.0, iters=50, mouse=m, dev=dv)
                P = S.predict_shared(mdl, Z[test], m, dev=dv)
                sc.append(S.bacc(y[test], P.argmax(1)))
                if extras and k == 20 and sdd == 0:
                    res["int8"] = int8_check(mdl, Z, y, test, m, sc[-1])
                    res["latency_ms_cpu_1thread"] = latency(mdl, Z[test][:1], m)
                if k == 0:
                    sc = [sc[0]] * len(SEEDS); break   # k = 0 has no sampling: one deterministic fit
            r[str(lam)] = sc
        res["k"][str(k)] = r; save(path, res); log("shared", kind, m, task, k, {a: round(float(np.mean(b)), 3) for a, b in r.items()})
    return res


def int8_check(mdl, Z, y, test, m, fp32_bacc):
    q = S.int8_dynamic(mdl)
    b8 = S.bacc(y[test], S.predict_shared(q, Z[test], m).argmax(1))
    return {"fp32_bacc": fp32_bacc, "int8_bacc": b8, "drop": fp32_bacc - b8, "scheme": "torch dynamic int8 (Linear+GRU weights), read-in fp32"}


def latency(mdl, x1, m):
    import torch
    n0 = torch.get_num_threads(); torch.set_num_threads(1)
    mdl.eval(); q = S.int8_dynamic(mdl); xt = torch.as_tensor(x1)
    with torch.no_grad():
        out = {"fp32": S.latency_ms(lambda: mdl(xt, m)), "int8": S.latency_ms(lambda: q(xt, m))}
    torch.set_num_threads(n0)
    return out


def run_shared(target, task, kind="gru"):
    rule = DD.rule(); threads()
    if target == "eval":
        sets = [s for s in ("secondary", "locked") if rule["locked_use"].get(f"b2_{s}")]
        if not sets:
            raise SystemExit("no b2 marker set")
        fz = json.loads(FROZEN.read_text()); kind = fz["backbone"]
        mice = [m for s in sets for m in rule["mice"]["secondary_reused" if s == "secondary" else "locked"]]
        base, key = pretrain_for(rule["mice"]["dev"], task, kind, rule, "eval24")
        for m in mice:
            adapt_mouse(base, m, task, kind, rule, key, extras=True)
        return
    if mouse_set(target, rule) != "dev":
        raise SystemExit("per-mouse shared runs are for dev mice; use 'eval'")
    base, key = pretrain_for(train_mice(target, rule), task, kind, rule, f"lomo{target}")
    adapt_mouse(base, target, task, kind, rule, key)


# ------------------------------------------------------------------------------------------------- mark / freeze / summary
def mark(which):
    rule = DD.rule(); key = f"b2_{which}"
    if rule["locked_use"].get(key):
        raise SystemExit(f"{key} already set: {rule['locked_use'][key]}")
    if not FROZEN.exists():
        raise SystemExit("freeze first")
    rule["locked_use"][key] = {"set_on": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen_sha256_16": hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16]}
    DD.RULE.write_text(json.dumps(rule, indent=1) + "\n"); print(key, rule["locked_use"][key])


def rows(prefix, grp=None):
    R = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{prefix}_*.json"))]
    return [r for r in R if grp is None or r["set"] == grp]


def freeze():
    rule = DD.rule()
    if FROZEN.exists():
        raise SystemExit("frozen_b2.json exists; never re-frozen")
    out = {"frozen_on": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": "on dev mice only: argmax of mean dev balanced accuracy", "choice": {}, "dev_means": {}}
    kinds = [k for k in ("gru", "tfm") if rows(f"shared_{k}", "dev")]
    for method, prefix in (("pmlr", "pmlr"), ("dp15", "dp15"), *((f"shared_{k}", f"shared_{k}") for k in kinds)):
        out["choice"][method] = {}; out["dev_means"][method] = {}
        for task in DD.TASKS:
            R = [r for r in rows(prefix, "dev") if r["task"] == task]
            out["choice"][method][task] = {}; out["dev_means"][method][task] = {}
            for k in KS[1:]:
                vals = {}
                for r in R:
                    for a, b in r["k"].get(str(k), {}).items():
                        vals.setdefault(a, []).append(float(np.mean(b)))
                if not vals:
                    continue
                mean = {a: float(np.mean(v)) for a, v in vals.items()}
                out["dev_means"][method][task][str(k)] = mean | {"n_mice": len(R)}
                out["choice"][method][task][str(k)] = float(max(mean, key=mean.get))
    sel = {}
    for k in kinds:
        sel[k] = float(np.mean([max(v for a, v in d.items() if a != "n_mice") for t in out["dev_means"][f"shared_{k}"].values() for d in t.values()]))
    out["backbone_dev_mean_k_ge_1"] = sel
    out["backbone"] = "tfm" if "tfm" in sel and sel["tfm"] >= sel.get("gru", -1) + 0.02 else "gru"
    out["choice"]["shared"] = out["choice"][f"shared_{out['backbone']}"]
    FROZEN.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out["choice"], indent=0)[:2000]); print(sel, out["backbone"])


def curve(r, frozen_choice, method_key, task, grp):
    """Mean over seeds per k: dev uses the dev-selected value too (selection bias noted), eval has one value."""
    out = {}
    for k, d in r["k"].items():
        if len(d) == 1:
            out[int(k)] = float(np.mean(next(iter(d.values()))))
        else:
            a = frozen_choice[method_key][task][k]
            key = next(x for x in d if float(x) == a)
            out[int(k)] = float(np.mean(d[key]))
    return out


def k_to_target(c: dict, target: float):
    ks = sorted(c)
    for i, k in enumerate(ks):
        if c[k] >= target:
            if i == 0:
                return float(k)
            k0, k1 = ks[i - 1], k
            x0, x1 = np.log1p(k0), np.log1p(k1)
            return float(np.expm1(x0 + (target - c[k0]) / max(c[k1] - c[k0], 1e-9) * (x1 - x0)))
    return None


def summarize():
    from edge.phase13.decode import across_sessions
    rule = DD.rule(); fz = json.loads(FROZEN.read_text()) if FROZEN.exists() else None
    b1 = json.loads((ROOT / "reports/phase16/decode/b1_summary.json").read_text())
    bb = fz["backbone"] if fz else "gru"
    methods = {"per_mouse_lr": ("pmlr", "pmlr"), "dp15_refit": ("dp15", "dp15"), f"shared_{bb}": (f"shared_{bb}", f"shared_{bb}")}
    for other in ("gru", "tfm"):                    # the non-selected backbone: dev-only comparison curve
        if fz and other != bb and rows(f"shared_{other}"):
            methods[f"shared_{other}"] = (f"shared_{other}", f"shared_{other}")
    out = {"backbone": bb, "tasks": {}}
    for task in DD.TASKS:
        T = {}
        for grp in ("dev", "secondary", "locked"):
            G = {}
            for name, (prefix, fkey) in methods.items():
                for r in rows(prefix, grp):
                    if r["task"] == task and fz:
                        G.setdefault(r["mouse"], {})[name] = curve(r, fz["choice"], fkey, task, grp)
                        for x in ("int8", "latency_ms_cpu_1thread", "params"):
                            if x in r:
                                G[r["mouse"]].setdefault("_extra", {})[name + ":" + x] = r[x]
            if not G:
                continue
            ceil = b1["tasks"][task]["ceiling"]
            per = {}
            for m, d in G.items():
                c = ceil.get(m, {}).get("bacc")
                per[m] = {"curves": {n: v for n, v in d.items() if n != "_extra"}, "ceiling": c, "extra": d.get("_extra", {}),
                          "k_to_90pct_ceiling": {n: (k_to_target(v, 0.9 * c) if c else None) for n, v in d.items() if n != "_extra"}}
            mean = {n: {k: float(np.mean([p["curves"][n][k] for p in per.values() if n in p["curves"] and k in p["curves"][n]]))
                        for k in KS if any(n in p["curves"] and k in p["curves"][n] for p in per.values())} for n in methods}
            mean = {n: c for n, c in mean.items() if c}
            paired = {}
            for other in ("per_mouse_lr", "dp15_refit"):
                paired[f"shared_{bb}-{other}"] = {k: across_sessions([p["curves"][f"shared_{bb}"][k] - p["curves"][other][k] for p in per.values()
                                                                    if f"shared_{bb}" in p["curves"] and other in p["curves"] and k in p["curves"][f"shared_{bb}"] and k in p["curves"][other]])
                                                for k in KS if k > 0 or other == "dp15_refit"}
            T[grp] = {"n_mice": len(per), "mean_curve": mean, "paired": paired, "per_mouse": per,
                      "ceiling_mean": float(np.mean([p["ceiling"] for p in per.values() if p["ceiling"]])) if per else None,
                      "selection_note": "dev curves use the dev-selected hyperparameter (optimistic); secondary is reused; locked used once" }
        out["tasks"][task] = T
    (ROOT / "reports/phase16/decode/b2_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for t, T in out["tasks"].items():
        for g, d in T.items():
            print(t, g, d["n_mice"], {n: {k: round(v, 3) for k, v in c.items()} for n, c in d["mean_curve"].items()})


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "pmlr":
        run_pmlr(sys.argv[2], sys.argv[3])
    elif c == "dp15":
        run_dp15(sys.argv[2], sys.argv[3])
    elif c == "shared":
        run_shared(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "gru")
    elif c == "mark":
        mark(sys.argv[2])
    elif c == "freeze":
        freeze()
    else:
        summarize()
