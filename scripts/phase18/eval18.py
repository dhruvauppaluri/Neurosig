"""Phase 18 evaluation (rule: reports/phase18/rule18.json -> eval). Regularisation is fixed before training; nothing is selected.

Usage: eval18.py run <session>     one dev or locked session (GPU if NS18_DEVICE=cuda); resumes per (task, method, k)
       eval18.py mark              record which runs are included (NS18_RUNS) and set locked_use.eval in the rule
       eval18.py summarize         -> reports/phase18/eval18_summary.json
Tasks per session: primary (vbn_img_* / fc_dg4), gabor_seen54 and gabor_new27 (the session's Gabor trials split by the rule's
held-out positions), flash (control).
Methods:  pmlr | <run>:readin (seen classes, pretrained head) | <run>:readin_head (fresh head) |
          <run>:seen_then_new (gabor_new27: D,b fitted on all seen-position Gabor trials through the pretrained head, then a fresh
          head on k new-position trials with D,b frozen) | ens:<how> (main_s0 + main_s1 probabilities averaged)
          scratch:seen_lda, scratch:seen_cov (gabor_new27, amendment 2): no pretraining, but the same seen-position trials as seen_then_new
Gabor tasks also report mean position error in degrees.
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
from edge.phase17.prep17 import CACHE, N_FEAT  # noqa: E402
from scripts.phase17 import eval17 as E17  # noqa: E402  (ceiling, zs, remap)

RULE_P = ROOT / "reports/phase18/rule18.json"; SETS = ROOT / "reports/phase18/sets18.json"
OUT = Path(os.environ.get("NS18_EVAL_OUT", ROOT / "reports/phase18/eval"))
CK = Path(os.environ.get("NS18_CKPT", ROOT / "data/phase18/ckpt"))
KS = (0, 1, 2, 5, 10, 20); SEEDS = (0, 1, 2, 3, 4)
CONTROLS = ("scratch:seen_lda", "scratch:seen_cov")
LAM = 0.1; HEAD_LAM = 1e-2; ITERS = 30
TEST = os.environ.get("NS18_EVAL_TEST")            # code test: alias runs to this checkpoint tag, allow pretrain sessions
if TEST:
    KS, SEEDS = (0, 2), (0,)
VOCAB = json.loads((ROOT / "data/phase17/vocab17.json").read_text()) if (ROOT / "data/phase17/vocab17.json").exists() else None


def runs_included(rule):
    r = rule["locked_use"].get("eval", {}).get("runs") or os.environ.get("NS18_RUNS", "main_s0").split(",")
    return [x for x in r if x]


def methods_for(task, runs):
    full = [r for r in runs if r.startswith("main")]; scale = [r for r in runs if r.startswith("scale")]
    ens = "main_s0" in runs and "main_s1" in runs
    if task == "flash":
        return ["pmlr"] + (["main_s0:readin"] if "main_s0" in runs else [])
    if task == "gabor_new27":
        m = ["pmlr", *CONTROLS] + [f"{r}:{h}" for r in full for h in ("readin_head", "seen_then_new")] + [f"{r}:readin_head" for r in scale]
        return m + (["ens:readin_head", "ens:seen_then_new"] if ens else [])
    m = ["pmlr"] + [f"{r}:{h}" for r in full for h in ("readin", "readin_head")] + [f"{r}:readin" for r in scale]
    return m + (["ens:readin", "ens:readin_head"] if ens else [])


def pos_deg(vocab_idx):
    lab = np.array(VOCAB["vbn_gabor"])[vocab_idx]
    return np.array([[float(a) for a in s.split("_")] for s in lab])


def load_run(run, dev):
    o = torch.load(CK / f"p18_{TEST or run}.final.pt", map_location=dev, weights_only=False)
    cfg = o["cfg"]; model = M.Model17(o["tasks"], N_FEAT, **{k: cfg[k] for k in ("d", "width", "layers", "heads", "ff", "drop")}).to(dev)
    for s in o["sessions"]:
        model.add_session(s, np.zeros(1, int), np.zeros((1, N_FEAT), np.float32))
        model.D[s] = torch.nn.Parameter(torch.zeros_like(o["model"][f"D.{s}"])); model.c[s] = torch.nn.Parameter(torch.zeros_like(o["model"][f"c.{s}"]))
        setattr(model, f"g_{s}", torch.zeros_like(o["model"][f"g_{s}"])); setattr(model, f"f_{s}", torch.zeros_like(o["model"][f"f_{s}"]))
    model.load_state_dict(o["model"]); model.eval()
    return model


def save(p, r):
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1) + "\n"); os.replace(tmp, p)


def session_tasks(meta, data, held):
    """-> {name: (X, y_vocab, head_task or None, family)}"""
    out = {}
    for t in meta["tasks"]:
        if meta["tasks"][t] < 40:
            continue
        X, y = data[t]
        if t.startswith("vbn_img") or t == "fc_dg4":
            out["primary"] = (X, y, t, "vbn_img" if t.startswith("vbn_img") else "fc_dg4")
        elif t.endswith("gabor"):
            new = np.isin(y, held)
            out["gabor_seen54"] = (X[~new], y[~new], t, t); out["gabor_new27"] = (X[new], y[new], t, t)
        elif t.endswith("flash"):
            out["flash"] = (X, y, t, t)
    return out


class Ctx:
    def __init__(self, s, u, data, tasks, dev):
        self.s, self.u, self.data, self.tasks, self.dev = s, u, data, tasks, dev
        self.models, self.cache = {}, {}

    def T(self, a):
        return torch.as_tensor(a, device=self.dev)

    def model(self, run):
        if run not in self.models:
            self.models[run] = load_run(run, self.dev)
        m = self.models[run]
        if self.s not in m.D:
            m.add_session(self.s, self.u["groups"], self.u["feats"])
        return m


def probs(ctx, meth, task, Z, y, cls, ix, test, fam, rule, k):
    """Class probabilities over cls for the test trials (None if the method does not apply)."""
    s = ctx.s
    if meth == "pmlr":
        lam = rule["eval"]["pmlr_lam"][fam][str(k)]
        _, _, P = S.softmax_lr(Z[ix].sum(2), y[ix], len(cls), float(lam), Xte=Z[test].sum(2)); return P
    run, how = meth.split(":")
    if run == "scratch":
        if "scratch" not in ctx.cache:
            Xs, ys = ctx.tasks["gabor_seen54"][:2]
            ctx.cache["scratch"] = scratch_fit(E17.zs(Xs, ctx.u).sum(2), ys)
        return scratch_probs(ctx.cache["scratch"], how, Z[ix].sum(2), y[ix], Z[test].sum(2), len(cls))
    if run == "ens":
        ab = []
        for r in ("main_s0", "main_s1"):
            P = ctx.cache.get((r, how, task, k, ix.tobytes()))
            ab.append(P if P is not None else probs(ctx, f"{r}:{how}", task, Z, y, cls, ix, test, fam, rule, k))
        return None if any(x is None for x in ab) else (ab[0] + ab[1]) / 2
    m = ctx.model(run); head_t = ctx.tasks[task][2]
    with torch.no_grad():
        m.D[s].zero_(); m.b[s].zero_()
    if how == "readin":
        if head_t not in m.heads:
            return None
        M.fit_new(m, s, ctx.T(Z[ix]) if len(ix) else None, ctx.T(cls[y[ix]]) if len(ix) else None, head_t, lam=LAM if len(ix) else 0.0, iters=ITERS)
        P = M.predict(m, s, ctx.T(Z[test]), m.heads[head_t])[:, np.asarray(cls, np.int64)]
        P = P / P.sum(1, keepdims=True)
    elif how == "readin_head":
        head = M.fit_new(m, s, ctx.T(Z[ix]), ctx.T(y[ix]), head_t, lam=LAM, iters=ITERS, fresh_head=True, head_lam=HEAD_LAM, n_classes=len(cls))
        P = M.predict(m, s, ctx.T(Z[test]), head)
    elif how == "seen_then_new":
        if head_t not in m.heads:
            return None
        key = ("seenfit", run)
        if key not in ctx.cache:                    # label source: all seen-position Gabor trials (no new-position labels)
            Xs, ys = ctx.tasks["gabor_seen54"][:2]
            M.fit_new(m, s, ctx.T(E17.zs(Xs, ctx.u)), ctx.T(ys), head_t, lam=LAM, iters=ITERS)
            ctx.cache[key] = (m.D[s].detach().clone(), m.b[s].detach().clone())
        with torch.no_grad():
            m.D[s].copy_(ctx.cache[key][0]); m.b[s].copy_(ctx.cache[key][1])
        P = fresh_head_only(m, s, ctx.T(Z[ix]), ctx.T(y[ix]), ctx.T(Z[test]), len(cls))
    else:
        raise ValueError(meth)
    ctx.cache[(run, how, task, k, ix.tobytes())] = P
    return P


def scratch_fit(As, ys):
    """From-scratch control (amendment 2), fitted on seen-position trials only: A [N, units] window counts.
    Returns the shrinkage-LDA projection and the Ledoit-Wolf within-class precision."""
    from sklearn.covariance import LedoitWolf
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    As = As.astype(np.float64); yy, _ = E17.remap(ys)
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(As, yy)
    mu = np.stack([As[yy == c].mean(0) for c in range(yy.max() + 1)])
    return {"lda": lda, "prec": LedoitWolf(assume_centered=True).fit(As - mu[yy]).precision_}


def scratch_probs(fit, how, A, y, Ate, n_classes):
    """seen_lda: fresh softmax head (L2 HEAD_LAM) on the seen-position discriminant features.
    seen_cov: LDA with the seen-position covariance and class means from the k new-position trials."""
    A, Ate = A.astype(np.float64), Ate.astype(np.float64)
    if how == "seen_lda":
        _, _, P = S.softmax_lr(fit["lda"].transform(A), y, n_classes, HEAD_LAM, Xte=fit["lda"].transform(Ate)); return P
    if how != "seen_cov":
        raise ValueError(how)
    mu = np.stack([A[y == c].mean(0) for c in range(n_classes)]); W = fit["prec"] @ mu.T
    return S.softmax_np(Ate @ W - 0.5 * (mu * W.T).sum(1))


def fresh_head_only(m, s, X, y, Xte, n_classes):
    """D, b frozen; fit a fresh linear head (L2 HEAD_LAM) on the frozen features of k trials."""
    with torch.no_grad():
        H = m.encode(X, m.embed(s), m.b[s]).mean(1); He = m.encode(Xte, m.embed(s), m.b[s]).mean(1)
    head = torch.nn.Linear(H.shape[1], n_classes).to(H.device)
    opt = torch.optim.LBFGS(head.parameters(), lr=1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(H), y) + HEAD_LAM * head.weight.pow(2).sum() / 2
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return torch.softmax(head(He), -1).cpu().numpy()


def run_session(s):
    rule = json.loads(RULE_P.read_text()); sets = json.loads(SETS.read_text())
    grp = "dev" if s in sets["dev"] else "locked" if s in sets["locked"] else ("test" if TEST else None)
    if grp is None:
        raise SystemExit("not a dev/locked session")
    if grp == "locked" and not rule["locked_use"].get("eval"):
        raise SystemExit("locked marker not set")
    runs = ["main_s0"] if grp == "dev" else runs_included(rule)
    dev = os.environ.get("NS18_DEVICE", "cpu"); OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{s}.json"
    res = json.loads(p.read_text()) if p.exists() else {"session": s, "mouse": sets["mouse"][s], "set": grp, "runs": runs, "tasks": {}}
    meta, u, data = E17.load(s)
    held = np.array([VOCAB["vbn_gabor"].index(x) for x in rule["heldout_gabor"]["positions"]])
    tasks = session_tasks(meta, data, held)
    ctx = Ctx(s, u, data, tasks, dev)
    for task in ("primary", "gabor_seen54", "gabor_new27", "flash"):
        if task not in tasks:
            continue
        X, yraw, head_t, fam = tasks[task]
        R = res["tasks"].setdefault(task, {"head_task": head_t})
        y, cls = E17.remap(yraw); Z = E17.zs(X, u); pool, test = S.calib_split(y)
        R["n_test"] = int(test.sum()); R["n_classes"] = int(len(cls))
        if "ceiling" not in R:
            R["ceiling"] = E17.ceiling(X, yraw); save(p, res)
        gab = task.startswith("gabor")
        tpos = pos_deg(cls[y[test]]) if gab else None
        for meth in methods_for(task, runs):
            Rm = R.setdefault(meth, {})
            for k in KS:
                how = meth.split(":")[-1]
                if str(k) in Rm or (k == 0 and how in ("pmlr", "readin_head", "seen_then_new", "seen_lda", "seen_cov")):
                    continue
                if k == 0 and meth.startswith("ens:"):
                    continue
                acc, err = [], []
                for sd in (SEEDS if k > 0 else (0,)):
                    ix = S.sample_k(y, pool, k, sd); torch.manual_seed(1000 * k + sd)
                    P = probs(ctx, meth, task, Z, y, cls, ix, test, fam, rule, k)
                    if P is None:
                        acc.append(None); err.append(None); continue
                    pr = P.argmax(1); acc.append(S.bacc(y[test], pr))
                    err.append(float(np.linalg.norm(pos_deg(cls[pr]) - tpos, axis=1).mean()) if gab else None)
                Rm[str(k)] = {"bacc": acc, "err_deg": err}; save(p, res)
                v = [a for a in acc if a is not None]
                print(s, task, meth, k, round(float(np.mean(v)), 3) if v else None, flush=True)
        if task == "primary" and grp in ("locked", "test") and "deploy" not in R and "main_s0" in runs:
            R["deploy"] = deploy(ctx, head_t, Z, y, cls, pool, test); save(p, res)


def deploy(ctx, t, Z, y, cls, pool, test):
    m = ctx.model("main_s0"); s = ctx.s; ix = S.sample_k(y, pool, 20, 0)
    with torch.no_grad():
        m.D[s].zero_(); m.b[s].zero_()
    M.fit_new(m, s, ctx.T(Z[ix]), ctx.T(cls[y[ix]]), t, lam=LAM, iters=ITERS)
    mc = copy.deepcopy(m).cpu().eval()
    torch.backends.mha.set_fastpath_enabled(False)
    ci = np.asarray(cls, np.int64)
    fp = M.predict(mc, s, torch.as_tensor(Z[test]), mc.heads[t])[:, ci]
    q = S.int8_dynamic(mc)
    i8 = M.predict(q, s, torch.as_tensor(Z[test]), q.heads[t])[:, ci]
    n0 = torch.get_num_threads(); torch.set_num_threads(1); x1 = torch.as_tensor(Z[test][:1])
    with torch.no_grad():
        E = mc.embed(s); b = mc.b[s]; Eq = q.embed(s); bq = q.b[s]
        lat = {"fp32": S.latency_ms(lambda: mc.heads[t](mc.encode(x1, E, b).mean(1)), n=100),
               "int8": S.latency_ms(lambda: q.heads[t](q.encode(x1, Eq, bq).mean(1)), n=100)}
    torch.set_num_threads(n0)
    return {"fp32_bacc": S.bacc(y[test], fp.argmax(1)), "int8_bacc": S.bacc(y[test], i8.argmax(1)), "latency_ms_1thread": lat,
            "shared_params": int(sum(p.numel() for p in mc.shared_params())), "per_mouse_params": int(mc.D[s].numel() + mc.b[s].numel())}


def mark():
    r = json.loads(RULE_P.read_text())
    if r["locked_use"].get("eval"):
        raise SystemExit("already marked")
    runs = [x for x in os.environ["NS18_RUNS"].split(",") if x]
    fin = {x: hashlib.sha256((CK / f"p18_{x}.final.pt").read_bytes()).hexdigest()[:16] for x in runs}
    r["locked_use"]["eval"] = {"set_on": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": runs, "final_ckpt_sha256_16": fin}
    RULE_P.write_text(json.dumps(r, indent=1) + "\n"); print(r["locked_use"])


def summarize():
    from edge.phase13.decode import across_sessions
    out = {"sets": {}}
    for grp in ("dev", "locked"):
        rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
        rows = [r for r in rows if r["set"] == grp]
        if not rows:
            continue
        per, ceil = {}, {}
        for r in rows:
            for task, R in r["tasks"].items():
                fam = task if task.startswith("gabor") or task == "flash" else "primary"
                src = "fc" if r["mouse"].startswith("fc:") else "vbn"
                key = f"{src}:{fam}"
                ceil.setdefault(r["mouse"], {}).setdefault(key, []).append(R["ceiling"]["ceiling"])
                for meth, Rm in R.items():
                    if not isinstance(Rm, dict) or meth in ("ceiling", "deploy"):
                        continue
                    for k, d in Rm.items():
                        for metric in ("bacc", "err_deg"):
                            v = [x for x in d.get(metric, []) if x is not None]
                            if v:
                                per.setdefault(metric, {}).setdefault(r["mouse"], {}).setdefault(key, {}).setdefault(meth, {}).setdefault(int(k), []).append(float(np.mean(v)))
        G = {}
        for metric, PM in per.items():
            keys = sorted({f for m in PM.values() for f in m})
            for key in keys:
                mice = [m for m in PM if key in PM[m]]
                curves = {m: {meth: {k: float(np.mean(v)) for k, v in K.items()} for meth, K in PM[m][key].items()} for m in mice}
                meths = sorted({x for c in curves.values() for x in c})
                mean = {meth: {k: float(np.mean([c[meth][k] for c in curves.values() if meth in c and k in c[meth]]))
                               for k in KS if any(meth in c and k in c[meth] for c in curves.values())} for meth in meths}
                want = [(a, "pmlr") for a in meths if a != "pmlr"]
                want += [("main_s0:seen_then_new", "main_s0:readin_head")]
                want += [(f"{r}:seen_then_new", c) for r in ("main_s0", "main_s1", "ens") for c in CONTROLS]
                want += [(f"main_s0:{h}", f"main_s1:{h}") for h in ("readin", "readin_head", "seen_then_new")]
                want += [(f"ens:{h}", f"main_s0:{h}") for h in ("readin", "readin_head", "seen_then_new")]
                want += [(f"{a}:{h}", f"{b}:{h}") for h in ("readin", "readin_head") for a, b in (("main_s0", "scale50"), ("scale50", "scale25"))]
                pairs = {}
                for a, b in want:
                    if a in meths and b in meths:
                        pairs[f"{a} - {b}"] = {k: across_sessions([curves[m][a][k] - curves[m][b][k] for m in mice
                                                                  if a in curves[m] and b in curves[m] and k in curves[m][a] and k in curves[m][b]]) for k in KS}
                entry = G.setdefault(key, {})
                entry[metric] = {"n_mice": len(mice), "mean_curve": mean, "paired": pairs, "per_mouse": curves}
                if metric == "bacc":
                    entry["ceiling_mean"] = float(np.mean([np.mean(ceil[m][key]) for m in mice]))
        dep = [R["deploy"] for r in rows for R in r["tasks"].values() if isinstance(R, dict) and "deploy" in R]
        out["sets"][grp] = {"families": G, "deploy": dep}
    (ROOT / "reports/phase18/eval18_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for g, d in out["sets"].items():
        for key, x in d["families"].items():
            b = x["bacc"]; print(g, key, b["n_mice"], "ceil", round(x.get("ceiling_mean", float("nan")), 3),
                                 {m: {k: round(v, 3) for k, v in c.items()} for m, c in b["mean_curve"].items()})


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run_session(a[1]), "mark": mark, "summarize": summarize}[a[0]]()
