"""Phase 17 pretraining (one GPU, wall-clock budget, resumable).

Usage: train17.py <run> [--hours H] [--smoke]
  runs (reports/phase17/scale_rule.json -> runs):
    main      all pretrain sessions; supervised + masked-unit self-supervision + simulated-new-mouse meta step + augmentation
    bo_only   BO1.1 pretrain sessions only, same objectives            (does more data help?)
    sup_only  all pretrain sessions; supervised + augmentation only    (do self-supervision and the meta step help?)
Every step accumulates 4 micro-batches; each micro-batch is one session and one objective. The last 10% (time order) of
every pretrain session's trials per task is held out as a monitor set (never used for any choice that touches dev/locked).
Checkpoint every 30 min (atomic), resumed automatically. Cosine LR over a step count fixed after measuring speed.
"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge.phase17 import model17 as M  # noqa: E402
from edge.phase17.prep17 import CACHE, SETS, N_FEAT  # noqa: E402

CK = Path(os.environ.get("NS17_CKPT", ROOT / "data/phase17/ckpt"))
LOG = ROOT / "reports/phase17/train"
OBJ = {"main": {"sup": 0.5, "ssl": 0.25, "meta": 0.25}, "bo_only": {"sup": 0.5, "ssl": 0.25, "meta": 0.25}, "sup_only": {"sup": 1.0}}
CFG = dict(d=64, width=384, layers=8, heads=6, ff=1536, drop=0.1, lr=3e-4, wd=0.05, lam_D=1e-3, micro=128, accum=4,
           warmup=1000, ssl_mask=0.3, meta_k=(1, 2, 5, 10), meta_cap=256, meta_steps=5, meta_alpha=0.05)


class Store:
    """Memory-mapped sessions; y kept in RAM; per-task train/monitor split by time."""

    def __init__(self, sessions):
        self.s = {}
        for s in sessions:
            d = CACHE / s; meta = json.loads((d / "meta.json").read_text()); u = np.load(d / "units.npz")
            tasks = {}
            for t, n in meta["tasks"].items():
                if n < 20:
                    continue
                X = np.load(d / f"{t}_X.npy", mmap_mode="r"); y = np.load(d / f"{t}_y.npy").astype(np.int64)
                cut = int(len(y) * 0.9)
                tasks[t] = (X, y, cut)
            unl = np.load(d / "unl.npy", mmap_mode="r") if (d / "unl.npy").exists() else None
            self.s[s] = {"tasks": tasks, "unl": unl, "mu": u["mu"], "sd": u["sd"], "groups": u["groups"], "feats": u["feats"],
                         "n": sum(c for _, _, c in tasks.values())}
        self.names = sorted(self.s)
        w = np.sqrt([self.s[s]["n"] for s in self.names]); self.p = w / w.sum()

    def task_names(self):
        return sorted({t for v in self.s.values() for t in v["tasks"]})


def zs(x, st, dev):
    mu = torch.as_tensor(st["mu"], device=dev).view(1, -1, 1); sd = torch.as_tensor(st["sd"], device=dev).view(1, -1, 1)
    return (x - mu) / sd


def batch_trials(st, t, n, rng, dev, train=True):
    X, y, cut = st["tasks"][t]
    ix = np.sort(rng.integers(0, cut, n)) if train else np.arange(cut, len(y))
    return torch.as_tensor(np.asarray(X[ix]), device=dev).float(), torch.as_tensor(y[ix], device=dev)


def pick_task(st, rng):
    ts = list(st["tasks"]); w = np.sqrt([st["tasks"][t][2] for t in ts]); return ts[rng.choice(len(ts), p=w / w.sum())]


def loss_sup(model, s, st, rng, dev, aug=True):
    t = pick_task(st, rng); x, y = batch_trials(st, t, CFG["micro"], rng, dev)
    z = M.unit_dropout(zs(M.augment(x) if aug else x, st, dev))
    h = model.encode(z, model.embed(s), model.b[s])
    return F.cross_entropy(model.classify(h, t), y) + CFG["lam_D"] * model.D[s].pow(2).mean(), "sup"


def loss_ssl(model, s, st, rng, dev):
    T = 25
    if st["unl"] is not None and rng.random() < 0.5:
        L = st["unl"].shape[0]; st0 = np.sort(rng.integers(0, L - T, CFG["micro"]))
        x = torch.as_tensor(np.stack([np.asarray(st["unl"][a:a + T]).T for a in st0]), device=dev).float()
    else:
        x, _ = batch_trials(st, pick_task(st, rng), CFG["micro"], rng, dev)
    xa = M.augment(x)
    mask = (torch.rand(x.shape[0], x.shape[1], 1, device=dev) < CFG["ssl_mask"]).float()
    z = zs(xa, st, dev) * (1 - mask)
    E = model.embed(s)
    lr_ = model.log_rates(model.encode(z, E, model.b[s]), E, model.c[s])          # [B, T, U]
    nll = F.poisson_nll_loss(lr_, xa.transpose(1, 2), log_input=True, reduction="none")
    m = mask.transpose(1, 2).expand_as(nll)
    return (nll * m).sum() / m.sum().clamp(min=1), "ssl"


def loss_meta(model, s, st, rng, dev):
    """Simulated new mouse: random 40-80% of units, learned D discarded, D fitted on k trials/class (first-order), query loss."""
    t = pick_task(st, rng); X, y, cut = st["tasks"][t]
    U = len(st["groups"]); sub = np.sort(rng.choice(U, max(8, int(U * rng.uniform(0.4, 0.8))), replace=False))
    C = int(y[:cut].max()) + 1; k = int(rng.choice(CFG["meta_k"])); k = max(1, min(k, CFG["meta_cap"] // max(C, 1)))
    pool = rng.permutation(cut); sup, seen = [], {}
    for i in pool:
        if seen.get(y[i], 0) < k:
            sup.append(i); seen[y[i]] = seen.get(y[i], 0) + 1
    sup = np.sort(sup[: CFG["meta_cap"]]); rest = np.setdiff1d(pool, sup); qry = np.sort(rng.choice(rest, min(CFG["micro"], len(rest)), replace=False))
    st_sub = {"mu": st["mu"][sub], "sd": st["sd"][sub]}
    xs = zs(torch.as_tensor(np.asarray(X[sup])[:, sub], device=dev).float(), st_sub, dev); ys = torch.as_tensor(y[sup], device=dev)
    xq = zs(M.augment(torch.as_tensor(np.asarray(X[qry])[:, sub], device=dev).float()), st_sub, dev); yq = torch.as_tensor(y[qry], device=dev)
    P = model.prior(s)[torch.as_tensor(sub, device=dev)]
    D = torch.zeros(len(sub), CFG["d"], device=dev, requires_grad=True); b = torch.zeros(CFG["d"], device=dev, requires_grad=True)
    for _ in range(CFG["meta_steps"]):
        h = model.encode(xs, P.detach() + D, b)
        ls = F.cross_entropy(model.classify(h, t), ys) + 1.0 * D.pow(2).mean()
        gD, gb = torch.autograd.grad(ls, (D, b))
        D = (D - CFG["meta_alpha"] * gD / (gD.pow(2).mean().sqrt() + 1e-8)).detach().requires_grad_(True)
        b = (b - CFG["meta_alpha"] * gb / (gb.pow(2).mean().sqrt() + 1e-8)).detach().requires_grad_(True)
    h = model.encode(xq, P + D.detach(), b.detach())
    return F.cross_entropy(model.classify(h, t), yq), "meta"


@torch.no_grad()
def monitor(model, store, dev, max_sess=12):
    model.eval(); acc = {}
    for s in store.names[:: max(1, len(store.names) // max_sess)]:
        st = store.s[s]
        for t in st["tasks"]:
            x, y = batch_trials(st, t, 0, None, dev, train=False)
            if len(y) == 0:
                continue
            p = model.classify(model.encode(zs(x[:512], st, dev), model.embed(s), model.b[s]), t).argmax(1)
            acc.setdefault(t, []).append(float((p == y[:512]).float().mean()))
    model.train(); return {t: round(float(np.mean(v)), 3) for t, v in acc.items()}


def save(path, obj):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


def main(run, hours=23.0, smoke=False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    sets = json.loads(SETS.read_text())
    sess = [s for s in sets["pretrain"] if (run != "bo_only" or sets["mouse"][s].startswith("bo:"))]
    if smoke:
        sess = sess[::12]
    store = Store(sess); tasks = {}
    vocab = json.loads((ROOT / "data/phase17/vocab17.json").read_text())
    for t in store.task_names():
        tasks[t] = len(vocab[t])
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = M.Model17(tasks, N_FEAT, **{k: CFG[k] for k in ("d", "width", "layers", "heads", "ff", "drop")}).to(dev)
    for s in store.names:
        model.add_session(s, store.s[s]["groups"], store.s[s]["feats"])
    own = {id(p) for pd in (model.D, model.b, model.c) for p in pd.values()}
    opt = torch.optim.AdamW([{"params": model.shared_params(), "weight_decay": CFG["wd"]},
                             {"params": [p for p in model.parameters() if id(p) in own], "weight_decay": 0.0}], lr=CFG["lr"])
    CK.mkdir(parents=True, exist_ok=True); LOG.mkdir(parents=True, exist_ok=True)
    tag = run + ("_smoke" if smoke else ""); ck = CK / f"p17_{tag}.pt"; logf = LOG / f"{tag}.jsonl"
    step, total, elapsed = 0, None, 0.0
    if ck.exists():
        o = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(o["model"]); opt.load_state_dict(o["opt"]); step, total, elapsed = o["step"], o["total"], o["elapsed"]
        rng = o["rng"]; torch.set_rng_state(o["torch_rng"]); print("resumed", step, total, flush=True)
    budget = (0.25 if smoke else hours) * 3600
    n_par = sum(p.numel() for p in model.shared_params())
    print(run, "sessions", len(store.names), "tasks", tasks, "shared params", n_par, flush=True)
    t0 = time.time(); last_ck = t0; acc_l = {}
    objs = list(OBJ[run]); pw = np.array([OBJ[run][o] for o in objs])
    model.train()
    while True:
        el = elapsed + time.time() - t0
        if total is None and step >= 300:
            rate = step / el; total = int(rate * budget * 0.97); print("total steps", total, f"{rate:.2f} steps/s", flush=True)
        if (total is not None and step >= total) or el > budget:
            break
        T_ = total or 10 ** 9
        lr = CFG["lr"] * min(1.0, (step + 1) / CFG["warmup"]) * (0.5 * (1 + math.cos(math.pi * min(step / T_, 1.0))) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(CFG["accum"]):
            s = store.names[rng.choice(len(store.names), p=store.p)]; st = store.s[s]
            o = objs[rng.choice(len(objs), p=pw)]
            if o == "ssl":
                loss, name = loss_ssl(model, s, st, rng, dev)
            elif o == "meta":
                loss, name = loss_meta(model, s, st, rng, dev)
            else:
                loss, name = loss_sup(model, s, st, rng, dev)
            (loss / CFG["accum"]).backward(); acc_l.setdefault(name, []).append(float(loss))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if step % 200 == 0:
            rec = {"step": step, "total": total, "lr": lr, "elapsed_h": round((elapsed + time.time() - t0) / 3600, 3),
                   **{k: round(float(np.mean(v)), 4) for k, v in acc_l.items()}}
            if step % 2000 == 0:
                rec["monitor"] = monitor(model, store, dev)
            acc_l = {}; print(json.dumps(rec), flush=True); open(logf, "a").write(json.dumps(rec) + "\n")
        if time.time() - last_ck > (300 if smoke else 1800):
            save(ck, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "total": total,
                      "elapsed": elapsed + time.time() - t0, "rng": rng, "torch_rng": torch.get_rng_state(), "cfg": CFG, "tasks": tasks})
            last_ck = time.time()
    final = {"model": model.state_dict(), "step": step, "total": total, "elapsed": elapsed + time.time() - t0, "cfg": CFG, "tasks": tasks,
             "sessions": store.names, "shared_params": n_par, "monitor": monitor(model, store, dev, max_sess=40)}
    save(CK / f"p17_{tag}.final.pt", final); save(ck, final | {"opt": opt.state_dict(), "rng": rng, "torch_rng": torch.get_rng_state()})
    print("done", json.dumps({k: final[k] for k in ("step", "elapsed", "shared_params", "monitor")}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], float(a[a.index("--hours") + 1]) if "--hours" in a else 23.0, "--smoke" in a)
