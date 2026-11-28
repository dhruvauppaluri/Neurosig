"""Phase 16 B1: within-session decoding ceiling per mouse (data/dl-venv; rule: reports/phase16/decode_rule.json).

Usage:
  within16.py run <mouse> <task> [--models a,b,...]   one mouse x task -> reports/phase16/decode/b1/<mouse>_<task>.json
  within16.py mark <secondary|locked>                 set the single-use marker in the rule (before those jobs run)
  within16.py summarize                               -> reports/phase16/decode/b1_summary.json
Protocol: 5 repeat-grouped outer folds (edge/phase16/shared.repeat_folds), nested tuning on an inner repeat-grouped
validation split, refit on all training folds, out-of-fold balanced accuracy.
"""
from __future__ import annotations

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

OUT = ROOT / "reports/phase16/decode/b1"
CKPT = Path(os.environ.get("NS16_CKPT", ROOT / "data/phase16_ckpt")) / "b1"
LIN = ("lr_counts", "lr_bins", "lda")
NETS = ("mlp", "tcn", "gru", "tfm")
LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WDS = (1e-3, 1e-1)


def mouse_set(m: str, rule: dict) -> str:
    M = rule["mice"]
    return "dev" if m in M["dev"] else "secondary_reused" if m in M["secondary_reused"] else "locked" if m in M["locked"] else "?"


def check_use(m: str, rule: dict, stage: str):
    s = mouse_set(m, rule)
    if s == "?":
        raise SystemExit(f"{m} not in the rule")
    if s in ("locked", "secondary_reused"):
        key = f"{stage}_{'locked' if s == 'locked' else 'secondary'}"
        if not rule["locked_use"].get(key):
            raise SystemExit(f"{key} marker not set; run 'mark' first")
    return s


def fit_lr(Xtr, ytr, Xte, nc, inner):
    A, B = S.standardize(Xtr, Xte)
    m, s = Xtr[~inner].mean(0), Xtr[~inner].std(0) + 1e-6
    a_tr, a_va = (Xtr[~inner] - m) / s, (Xtr[inner] - m) / s
    scores = {}
    for lam in LAMS:
        _, _, P = S.softmax_lr(a_tr, ytr[~inner], nc, lam, Xte=a_va)
        scores[lam] = S.bacc(ytr[inner], P.argmax(1))
    lam = max(scores, key=lambda k: (scores[k], k))
    _, _, P = S.softmax_lr(A, ytr, nc, lam, Xte=B)
    return P, {"lam": lam, "inner": scores}


def seq_std(Xtr, Xte):
    mu, sd = S.unit_stats(Xtr)
    return S.zscore(Xtr, mu, sd), S.zscore(Xte, mu, sd)


def fit_net(kind, Xtr, ytr, Xte, nc, inner, dev):
    a_tr, a_va = seq_std(Xtr[~inner], Xtr[inner])
    best = None
    for wd in WDS:
        net = S.make_net(kind, Xtr.shape[1], Xtr.shape[2], nc)
        _, ep, sc = S.train_net(net, a_tr, ytr[~inner], a_va, ytr[inner], wd=wd, epochs=30, patience=4, dev=dev)
        if best is None or sc > best[2] + 1e-9:
            best = (wd, ep, sc)
    wd, ep, sc = best
    A, B = seq_std(Xtr, Xte)
    net = S.make_net(kind, Xtr.shape[1], Xtr.shape[2], nc)
    net, _, _ = S.train_net(net, A, ytr, wd=wd, fixed_epochs=max(ep, 1), dev=dev)
    return S.predict_net(net, B, dev=dev), {"wd": wd, "epochs": ep, "inner": sc, "params": S.n_params(net)}


def run(m: str, task: str, models):
    rule = DD.rule(); grp = check_use(m, rule, "b1")
    out = OUT / f"{m}_{task}.json"
    done_models = set(json.loads(out.read_text())["models"]) if out.exists() else set()
    if grp == "locked" and set(models) <= done_models:
        raise SystemExit(f"{out} complete: locked mice are decoded once (resume only fills missing models)")
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    dev = os.environ.get("NS16_DEVICE", "cpu")
    C, y, _ = DD.load_block(m, task)
    nc = len(DD.CLASSES[task])
    feats = {"lr_counts": C.sum(2).astype(np.float32), "lr_bins": S.rebin(C, 25).reshape(len(y), -1), "lda": C.sum(2).astype(np.float32),
             "mlp": S.rebin(C, 25), "tcn": S.rebin(C, 10), "gru": S.rebin(C, 10), "tfm": S.rebin(C, 10)}
    folds = S.repeat_folds(y, 5)
    res = {"mouse": m, "set": grp, "task": task, "n_trials": int(len(y)), "n_units": int(C.shape[1]), "n_classes": nc,
           "chance": 1.0 / nc, "models": {}, "y": y.astype(int).tolist()}
    for name in models:
        if name in done_models:
            continue
        t0 = time.time(); P = np.zeros((len(y), nc), np.float32); info = []
        X = feats[name]
        for f in range(5):
            tr, te = folds != f, folds == f
            ck = CKPT / f"{m}_{task}_{name}_f{f}.npz"
            if ck.exists():                     # fold checkpoint: resume after preemption / time limit
                z = np.load(ck); P[te] = z["P"]; info.append(json.loads(str(z["info"]))); continue
            inner = S.inner_split(y[tr])
            if name.startswith("lr_"):
                p, inf = fit_lr(X[tr], y[tr], X[te], nc, inner)
            elif name == "lda":
                from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
                A, B = S.standardize(X[tr], X[te])
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(A, y[tr])
                p = np.zeros((te.sum(), nc), np.float32); p[:, lda.classes_] = lda.predict_proba(B); inf = {}
            else:
                p, inf = fit_net(name, X[tr], y[tr], X[te], nc, inner, dev)
            P[te] = p; info.append(inf)
            CKPT.mkdir(parents=True, exist_ok=True)
            np.savez(ck, P=p, info=json.dumps(inf, default=float))
        pred = P.argmax(1)
        res["models"][name] = {"bacc": S.bacc(y, pred), "accuracy": float(np.mean(pred == y)), "folds": info,
                               "pred": pred.astype(int).tolist(), "seconds": round(time.time() - t0, 1)}
        print(m, task, name, round(res["models"][name]["bacc"], 3), f"{time.time() - t0:.0f}s", flush=True)
        save(res)                            # checkpoint after every model


def save(res):
    """Atomic write; merges models written by other jobs of the same mouse x task."""
    out = OUT / f"{res['mouse']}_{res['task']}.json"
    if out.exists():
        old = json.loads(out.read_text())
        old["models"].update(res["models"]); res = {**old, "models": old["models"]}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(res) + "\n"); os.replace(tmp, out)


def mark(which: str):
    rule = DD.rule(); key = f"b1_{which}"
    if rule["locked_use"].get(key):
        raise SystemExit(f"{key} already set: {rule['locked_use'][key]}")
    rule["locked_use"][key] = {"set_on": time.strftime("%Y-%m-%d %H:%M:%S"), "rule_sha256_16": hashlib.sha256(DD.RULE.read_bytes()).hexdigest()[:16]}
    DD.RULE.write_text(json.dumps(rule, indent=1) + "\n"); print(key, rule["locked_use"][key])


def summarize():
    from edge.phase13.decode import across_sessions
    rule = DD.rule(); nets_dev = set(rule["B1_within"]["mice_run"]["nets_dev_subset"])
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    out = {"rule": "reports/phase16/decode_rule.json", "tasks": {}}
    for task in DD.TASKS:
        R = [r for r in rows if r["task"] == task]
        T = {"per_mouse": {r["mouse"]: {"set": r["set"], **{k: v["bacc"] for k, v in r["models"].items()}} for r in R}}
        full = [r for r in R if r["set"] == "dev" and r["mouse"] in nets_dev and all(k in r["models"] for k in LIN + NETS)]
        dev_lin = [r for r in R if r["set"] == "dev" and all(k in r["models"] for k in LIN)]
        T["dev_mean_all_models"] = {k: float(np.mean([r["models"][k]["bacc"] for r in full])) for k in LIN + NETS} if full else {}
        T["dev_mean_linear"] = {k: float(np.mean([r["models"][k]["bacc"] for r in dev_lin])) for k in LIN} if dev_lin else {}
        T["ceiling_model"] = max(T["dev_mean_all_models"], key=T["dev_mean_all_models"].get) if full else None
        T["ceiling_model_linear"] = max(T["dev_mean_linear"], key=T["dev_mean_linear"].get) if dev_lin else None
        T["ceiling"] = {}
        for r in R:
            k = T["ceiling_model"] if T["ceiling_model"] in r["models"] else T["ceiling_model_linear"]
            if k in r["models"]:
                T["ceiling"][r["mouse"]] = {"model": k, "bacc": r["models"][k]["bacc"]}
        T["vs_lr_bins"] = {}
        for grp in ("dev", "secondary_reused", "locked"):
            G = [r for r in R if r["set"] == grp and "lr_bins" in r["models"]]
            T["vs_lr_bins"][grp] = {k: across_sessions([r["models"][k]["bacc"] - r["models"]["lr_bins"]["bacc"] for r in G if k in r["models"]])
                                    for k in LIN + NETS if k != "lr_bins" and any(k in r["models"] for r in G)}
            T.setdefault("mean", {})[grp] = {k: float(np.mean([r["models"][k]["bacc"] for r in G if k in r["models"]]))
                                             for k in LIN + NETS if any(k in r["models"] for r in G)}
            T.setdefault("n_mice", {})[grp] = {k: int(sum(k in r["models"] for r in G)) for k in LIN + NETS}
        out["tasks"][task] = T
    (ROOT / "reports/phase16/decode/b1_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for t, T in out["tasks"].items():
        print(t, "ceiling model", T["ceiling_model"], {g: {k: round(v, 3) for k, v in d.items()} for g, d in T["mean"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        models = LIN + NETS
        if "--models" in sys.argv:
            models = tuple(sys.argv[sys.argv.index("--models") + 1].split(","))
        run(sys.argv[2], sys.argv[3], models)
    elif cmd == "mark":
        mark(sys.argv[2])
    else:
        summarize()
