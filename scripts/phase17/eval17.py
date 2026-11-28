"""Phase 17 evaluation on fresh mice (dev, then locked once): calibration curves, ceilings, generic-stimulus calibration.

Usage: eval17.py run <session>      one dev or locked session, all methods (GPU if NS17_DEVICE=cuda); resumes per (method, task, k)
       eval17.py freeze             dev only: per (method, task family, k) argmax of mean dev bacc -> reports/phase17/frozen17.json
       eval17.py mark               sets locked_use.eval in the rule (needs frozen17.json)
       eval17.py summarize          -> reports/phase17/eval17_summary.json
Methods (see the rule's eval section):
  pmlr                  L2 softmax regression on unit counts, k trials only (k >= 1)
  <run>:readin          frozen backbone AND frozen pretrained task head, fit D, b only (k = 0: label-free prior)   runs main, sup_only
  <run>:readin_head     frozen backbone, fit D, b and a fresh linear head (k >= 1)                                 runs main, bo_only, sup_only
  main:gabor_then       fit D, b on ALL of this session's gabor trials through the frozen gabor head (no target labels),
                        then decode the target with its frozen head (k = 0), or continue on k target trials
Ceiling: within-session 5-fold repeat-grouped CV, max of shrinkage LDA on counts and L2 LR (lam 1e-2) on 30 ms bins.
"""
from __future__ import annotations
import copy, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge.phase16 import shared as S  # noqa: E402
from edge.phase17 import model17 as M  # noqa: E402
from edge.phase17.prep17 import CACHE, SETS, RULE, N_FEAT  # noqa: E402

OUT = Path(os.environ.get("NS17_EVAL_OUT", ROOT / "reports/phase17/eval")); FROZEN = ROOT / "reports/phase17/frozen17.json"
CK = Path(os.environ.get("NS17_CKPT", ROOT / "data/phase17/ckpt"))
KS = (0, 1, 2, 5, 10, 20); SEEDS = (0, 1, 2, 3, 4)
TEST = os.environ.get("NS17_EVAL_TEST")          # code test only: alias every run to this checkpoint, allow pretrain sessions
if TEST:
    KS, SEEDS = (0, 2), (0,)
GRID = {"pmlr": (1e-3, 1e-2, 1e-1, 1.0), "readin": (0.1, 1.0, 10.0), "readin_head": (0.1, 1.0, 10.0), "gabor_then": (0.1, 1.0, 10.0)}
RUNS_READIN = ("main", "sup_only"); RUNS_HEAD = ("main", "bo_only", "sup_only")


def family(t):
    return "vbn_img" if t.startswith("vbn_img") else t


def primary(meta):
    return [t for t in meta["tasks"] if t.startswith("vbn_img") or t == "fc_dg4"]


def load(s):
    d = CACHE / s; meta = json.loads((d / "meta.json").read_text()); u = np.load(d / "units.npz")
    data = {t: (np.load(d / f"{t}_X.npy"), np.load(d / f"{t}_y.npy").astype(np.int64)) for t in meta["tasks"]}
    if TEST:   # code test: keep it small
        data = {t: (X[:: max(1, len(y) // 400)], y[:: max(1, len(y) // 400)]) for t, (X, y) in data.items()}
    return meta, u, data


def zs(X, u):
    return ((X.astype(np.float32) - u["mu"][None, :, None]) / u["sd"][None, :, None]).astype(np.float32)


def remap(y):
    cls = np.unique(y); return np.searchsorted(cls, y), cls


def ceiling(X, y):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    yy, _ = remap(y); f = S.repeat_folds(yy, 5); P = {"lda": np.zeros(len(yy), int), "lr_bins": np.zeros(len(yy), int)}
    A = X.sum(2).astype(np.float32)
    B = np.stack([X[:, :, i:i + 2].sum(2) if i + 2 <= X.shape[2] else X[:, :, i:].sum(2) for i in range(0, X.shape[2], 3)], 2).reshape(len(X), -1).astype(np.float32)  # ~30 ms bins
    for k in range(5):
        tr, te = f != k, f == k
        a, b = S.standardize(A[tr], A[te])
        P["lda"][te] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(a, yy[tr]).predict(b)
        a, b = S.standardize(B[tr], B[te])
        _, _, pr = S.softmax_lr(a, yy[tr], int(yy.max()) + 1, 1e-2, Xte=b)
        P["lr_bins"][te] = pr.argmax(1)
    r = {k: S.bacc(yy, v) for k, v in P.items()}; r["ceiling"] = max(r.values()); return r


def load_run(run, dev):
    o = torch.load(CK / f"p17_{TEST or run}.final.pt", map_location=dev, weights_only=False)
    cfg = o["cfg"]; model = M.Model17(o["tasks"], N_FEAT, **{k: cfg[k] for k in ("d", "width", "layers", "heads", "ff", "drop")}).to(dev)
    for s in o["sessions"]:
        model.add_session(s, np.zeros(1, int), np.zeros((1, N_FEAT), np.float32))
        model.D[s] = torch.nn.Parameter(torch.zeros_like(o["model"][f"D.{s}"])); model.c[s] = torch.nn.Parameter(torch.zeros_like(o["model"][f"c.{s}"]))
        setattr(model, f"g_{s}", torch.zeros_like(o["model"][f"g_{s}"])); setattr(model, f"f_{s}", torch.zeros_like(o["model"][f"f_{s}"]))
    model.load_state_dict(o["model"]); model.eval()
    return model, o


def grid_for(method, t, k, rule):
    m = method.split(":")[-1]
    if rule["locked_use"].get("eval"):
        return (json.loads(FROZEN.read_text())["choice"][method][family(t)][str(k)],)
    return GRID[m]


def save(p, r):
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1) + "\n"); os.replace(tmp, p)


def run_session(s):
    rule = json.loads(RULE.read_text()); sets = json.loads(SETS.read_text())
    grp = "dev" if s in sets["dev"] else "locked" if s in sets["locked"] else None
    if grp is None and TEST:
        grp = "test"
    if grp is None:
        raise SystemExit("not a dev/locked session")
    if grp == "locked" and not rule["locked_use"].get("eval"):
        raise SystemExit("locked marker not set")
    dev = os.environ.get("NS17_DEVICE", "cpu"); OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{s}.json"
    res = json.loads(p.read_text()) if p.exists() else {"session": s, "mouse": sets["mouse"][s], "set": grp, "tasks": {}}
    meta, u, data = load(s)
    tasks = [t for t in meta["tasks"] if meta["tasks"][t] >= 40]
    gab = next((t for t in tasks if t.endswith("gabor")), None)
    models = {}
    for t in tasks:
        R = res["tasks"].setdefault(t, {"primary": t in primary(meta)})
        X, yraw = data[t]; y, cls = remap(yraw); Z = zs(X, u); pool, test = S.calib_split(y)
        R["n_test"] = int(test.sum()); R["n_classes"] = int(len(cls))
        if "ceiling" not in R:
            R["ceiling"] = ceiling(X, yraw); save(p, res)
        methods = ["pmlr"] + [f"{r}:readin" for r in RUNS_READIN]
        if R["primary"]:
            methods += [f"{r}:readin_head" for r in RUNS_HEAD] + (["main:gabor_then"] if gab else [])
        for meth in methods:
            Rm = R.setdefault(meth, {})
            for k in KS:
                if str(k) in Rm or (k == 0 and meth.split(":")[-1] in ("pmlr", "readin_head")):
                    continue
                out = {}
                for lam in (grid_for(meth, t, k, rule) if (k > 0 or meth.endswith("gabor_then")) else ("prior",)):
                    sc = []
                    for sd in SEEDS:
                        ix = S.sample_k(y, pool, k, sd)
                        sc.append(fit_score(meth, models, s, t, Z, y, cls, ix, test, lam, dev, u, data, gab))
                        if k == 0:
                            sc = sc * len(SEEDS); break
                    out[str(lam)] = sc
                Rm[str(k)] = out; save(p, res)
                print(s, t, meth, k, {a: (round(float(np.mean([x for x in b if x is not None])), 3) if any(x is not None for x in b) else None)
                                      for a, b in out.items()}, flush=True)
        if R["primary"] and "deploy" not in R and grp in ("locked", "test"):
            R["deploy"] = deploy(models, s, t, Z, y, cls, pool, test, dev, u); save(p, res)


def get_model(models, run, s, u, dev):
    if run not in models:
        models[run] = load_run(run, dev)[0]
    m = models[run]
    if s not in m.D:
        m.add_session(s, u["groups"], u["feats"])
    return m


def fit_score(meth, models, s, t, Z, y, cls, ix, test, lam, dev, u, data, gab):
    if meth == "pmlr":
        A = Z[ix].sum(2); B = Z[test].sum(2)
        _, _, P = S.softmax_lr(A, y[ix], len(cls), float(lam), Xte=B); return S.bacc(y[test], P.argmax(1))
    run, how = meth.split(":")
    m = get_model(models, run, s, u, dev)
    with torch.no_grad():
        m.D[s].zero_(); m.b[s].zero_()
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    if how == "readin":
        head = m.heads[t] if t in m.heads else None
        if head is None:
            return None
        M.fit_new(m, s, T(Z[ix]) if len(ix) else None, T(cls[y[ix]]) if len(ix) else None, t, lam=float(lam) if lam != "prior" else 0.0, iters=30)
        P = M.predict(m, s, T(Z[test]), head); P = P[:, full_index(cls, t, m)]
        return S.bacc(y[test], P.argmax(1))
    if how == "readin_head":
        head = M.fit_new(m, s, T(Z[ix]), T(y[ix]), t, lam=float(lam), iters=30, fresh_head=True, n_classes=len(cls))
        return S.bacc(y[test], M.predict(m, s, T(Z[test]), head).argmax(1))
    if how == "gabor_then":
        if t not in m.heads or gab not in m.heads:
            return None
        key = ("gabfit", run, s, float(lam))
        if key not in models:                      # the gabor fit has no target labels: same for every k and seed
            Xg, yg = data[gab]
            M.fit_new(m, s, T(zs(Xg, u)), T(yg), gab, lam=float(lam), iters=30)
            models[key] = (m.D[s].detach().clone(), m.b[s].detach().clone())
        with torch.no_grad():
            m.D[s].copy_(models[key][0]); m.b[s].copy_(models[key][1])
        if len(ix):
            M.fit_new(m, s, T(Z[ix]), T(cls[y[ix]]), t, lam=float(lam), iters=30)
        P = M.predict(m, s, T(Z[test]), m.heads[t])[:, full_index(cls, t, m)]
        return S.bacc(y[test], P.argmax(1))


def full_index(cls, t, m):
    """Session class values are already vocabulary indices (prep17), so the head column is the value itself."""
    return np.asarray(cls, np.int64)


def deploy(models, s, t, Z, y, cls, pool, test, dev, u):
    m = get_model(models, "main", s, u, dev)
    ix = S.sample_k(y, pool, 20, 0)
    with torch.no_grad():
        m.D[s].zero_(); m.b[s].zero_()
    M.fit_new(m, s, torch.as_tensor(Z[ix], device=dev), torch.as_tensor(cls[y[ix]], device=dev), t, lam=1.0, iters=30)
    mc = copy.deepcopy(m).cpu().eval()
    torch.backends.mha.set_fastpath_enabled(False)   # the fused encoder path rejects dynamically quantized Linear weights
    fp = M.predict(mc, s, torch.as_tensor(Z[test]), mc.heads[t])[:, full_index(cls, t, mc)]
    q = S.int8_dynamic(mc)
    i8 = M.predict(q, s, torch.as_tensor(Z[test]), q.heads[t])[:, full_index(cls, t, q)]
    n0 = torch.get_num_threads(); torch.set_num_threads(1); x1 = torch.as_tensor(Z[test][:1])
    with torch.no_grad():
        E = mc.embed(s); b = mc.b[s]; Eq = q.embed(s); bq = q.b[s]
        lat = {"fp32": S.latency_ms(lambda: mc.heads[t](mc.encode(x1, E, b).mean(1)), n=100),
               "int8": S.latency_ms(lambda: q.heads[t](q.encode(x1, Eq, bq).mean(1)), n=100)}
    torch.set_num_threads(n0)
    return {"fp32_bacc": S.bacc(y[test], fp.argmax(1)), "int8_bacc": S.bacc(y[test], i8.argmax(1)), "latency_ms_1thread": lat,
            "shared_params": int(sum(p.numel() for p in mc.shared_params())), "per_mouse_params": int(mc.D[s].numel() + mc.b[s].numel())}


def rows(grp=None):
    R = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    return [r for r in R if grp is None or r["set"] == grp]


def freeze():
    if FROZEN.exists():
        raise SystemExit("frozen17.json exists")
    out = {"frozen_on": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": "dev only: argmax of mean dev bacc per (method, task family, k)", "choice": {}, "dev_means": {}}
    for r in rows("dev"):
        for t, R in r["tasks"].items():
            for meth, Rm in R.items():
                if not isinstance(Rm, dict) or meth == "ceiling":
                    continue
                for k, d in Rm.items():
                    for lam, sc in d.items():
                        v = [x for x in sc if x is not None]
                        if v:
                            out["dev_means"].setdefault(meth, {}).setdefault(family(t), {}).setdefault(k, {}).setdefault(lam, []).append(float(np.mean(v)))
    for meth, F_ in out["dev_means"].items():
        for fam, K in F_.items():
            for k, L in K.items():
                means = {lam: float(np.mean(v)) for lam, v in L.items()}
                K[k] = means
                if k != "0" or meth.endswith("gabor_then"):
                    best = max(means, key=means.get)
                    out["choice"].setdefault(meth, {}).setdefault(fam, {})[k] = float(best) if best != "prior" else best
    FROZEN.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out["choice"])[:1500])


def mark():
    r = json.loads(RULE.read_text())
    if r["locked_use"].get("eval"):
        raise SystemExit("already marked")
    if not FROZEN.exists():
        raise SystemExit("freeze first")
    r["locked_use"]["eval"] = {"set_on": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen_sha256_16": hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16]}
    RULE.write_text(json.dumps(r, indent=1) + "\n"); print(r["locked_use"])


def summarize():
    from edge.phase13.decode import across_sessions
    fz = json.loads(FROZEN.read_text()) if FROZEN.exists() else None
    out = {"sets": {}}
    for grp in ("dev", "locked"):
        per = {}   # mouse -> family -> method -> k -> bacc (mean over seeds, frozen choice; dev uses the dev-selected value)
        ceil = {}
        for r in rows(grp):
            for t, R in r["tasks"].items():
                fam = family(t)
                ceil.setdefault(r["mouse"], {}).setdefault(fam, []).append(R["ceiling"]["ceiling"])
                for meth, Rm in R.items():
                    if not isinstance(Rm, dict) or meth in ("ceiling", "deploy"):
                        continue
                    for k, d in Rm.items():
                        if len(d) == 1:
                            sc = next(iter(d.values()))
                        else:
                            lam = fz["choice"][meth][fam][k]; sc = next(v for a, v in d.items() if a == "prior" or float(a) == lam)
                        sc = [x for x in sc if x is not None]
                        if sc:
                            per.setdefault(r["mouse"], {}).setdefault(fam, {}).setdefault(meth, {}).setdefault(int(k), []).append(float(np.mean(sc)))
        G = {}
        fams = sorted({f for m in per.values() for f in m})
        for fam in fams:
            mice = [m for m in per if fam in per[m]]
            curves = {m: {meth: {k: float(np.mean(v)) for k, v in K.items()} for meth, K in per[m][fam].items()} for m in mice}
            meths = sorted({x for c in curves.values() for x in c})
            mean = {meth: {k: float(np.mean([c[meth][k] for c in curves.values() if meth in c and k in c[meth]]))
                           for k in KS if any(meth in c and k in c[meth] for c in curves.values())} for meth in meths}
            cm = {m: float(np.mean(ceil[m][fam])) for m in mice}
            def k90(c, target):
                return S_k_to_target(c, target)
            reach = {meth: {m: k90(curves[m].get(meth, {}), 0.9 * cm[m]) for m in mice} for meth in meths}
            pairs = {}
            for a, b in (("main:readin", "pmlr"), ("main:readin_head", "bo_only:readin_head"), ("main:readin", "sup_only:readin"),
                         ("main:gabor_then", "main:readin"), ("main:gabor_then", "pmlr"), ("main:readin_head", "pmlr")):
                pairs[f"{a} - {b}"] = {k: across_sessions([curves[m][a][k] - curves[m][b][k] for m in mice
                                                          if a in curves[m] and b in curves[m] and k in curves[m][a] and k in curves[m][b]]) for k in KS}
            G[fam] = {"n_mice": len(mice), "mean_curve": mean, "ceiling_mean": float(np.mean(list(cm.values()))), "paired": pairs,
                      "k_to_90pct_ceiling": reach, "per_mouse": curves}
        dep = [R["deploy"] for r in rows(grp) for R in r["tasks"].values() if isinstance(R, dict) and "deploy" in R]
        out["sets"][grp] = {"families": G, "deploy": dep}
    (ROOT / "reports/phase17/eval17_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for g, d in out["sets"].items():
        for fam, x in d["families"].items():
            print(g, fam, x["n_mice"], "ceil", round(x["ceiling_mean"], 3), {m: {k: round(v, 3) for k, v in c.items()} for m, c in x["mean_curve"].items()})


def S_k_to_target(c, target):
    ks = sorted(c)
    for i, k in enumerate(ks):
        if c[k] >= target:
            if i == 0:
                return float(k)
            k0 = ks[i - 1]; x0, x1 = np.log1p(k0), np.log1p(k)
            return float(np.expm1(x0 + (target - c[k0]) / max(c[k] - c[k0], 1e-9) * (x1 - x0)))
    return None


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run_session(a[1]), "freeze": freeze, "mark": mark, "summarize": summarize}[a[0]]()
