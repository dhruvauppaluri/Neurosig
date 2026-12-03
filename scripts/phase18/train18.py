"""Phase 18 pretraining (one GPU, fixed step count, resumable). Rule: reports/phase18/rule18.json.

Usage: train18.py <main_s0|main_s1|scale50|scale25> [--steps N] [--smoke]
Changes vs Phase 17 main (same architecture and objectives):
  * 27 held-out Gabor positions are removed from the store at load (no supervised, meta, SSL or monitor use)
  * fixed step count (140k) instead of a speed-derived one; cosine to 5% of peak
  * EMA of all weights (decay 0.999); the final checkpoint's "model" holds the EMA weights ("model_raw" the raw ones)
  * label smoothing 0.1 on supervised and meta losses
  * bf16 autocast when the GPU supports it (not P100)
Every step accumulates 4 micro-batches (one session + one objective each). Last 10% (time order) of every kept trial list
per task is a monitor set. Checkpoint every 30 min (atomic) to $NS18_CKPT; resumed automatically.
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
from edge.phase17.prep17 import CACHE, N_FEAT  # noqa: E402

RULE = json.loads((ROOT / "reports/phase18/rule18.json").read_text())
SETS = ROOT / "reports/phase18/sets18.json"
CK = Path(os.environ.get("NS18_CKPT", ROOT / "data/phase18/ckpt"))
LOG = ROOT / "reports/phase18/train"
OBJ = {"sup": 0.5, "ssl": 0.25, "meta": 0.25}
CFG = dict(d=64, width=384, layers=8, heads=6, ff=1536, drop=0.1, lr=3e-4, wd=0.05, lam_D=1e-3, micro=128, accum=4,
           warmup=1000, ssl_mask=0.3, meta_k=(1, 2, 5, 10), meta_cap=256, meta_steps=5, meta_alpha=0.05,
           steps=RULE["training"]["steps"], ema=0.999, smooth=0.1)
RUNS = {"main_s0": (1.0, 0), "main_s1": (1.0, 1), "scale50": ("50", 0), "scale25": ("25", 0)}


def heldout_idx(vocab):
    pos = RULE["heldout_gabor"]["positions"]
    assert vocab["vbn_gabor"] == vocab["fc_gabor"]
    return np.array([vocab["vbn_gabor"].index(p) for p in pos], np.int64)


class Store:
    """Memory-mapped sessions. tasks[t] = (X memmap, y, train_idx, monitor_idx); held-out Gabor trials are never indexed."""

    def __init__(self, sessions, held):
        self.s = {}
        for s in sessions:
            d = CACHE / s; meta = json.loads((d / "meta.json").read_text()); u = np.load(d / "units.npz")
            tasks = {}
            for t, n in meta["tasks"].items():
                if n < 20:
                    continue
                X = np.load(d / f"{t}_X.npy", mmap_mode="r"); y = np.load(d / f"{t}_y.npy").astype(np.int64)
                keep = np.flatnonzero(~np.isin(y, held)) if t.endswith("gabor") else np.arange(len(y))
                cut = int(len(keep) * 0.9)
                tasks[t] = (X, y, keep[:cut], keep[cut:])
            unl = np.load(d / "unl.npy", mmap_mode="r") if (d / "unl.npy").exists() else None
            self.s[s] = {"tasks": tasks, "unl": unl, "mu": u["mu"], "sd": u["sd"], "groups": u["groups"], "feats": u["feats"],
                         "n": sum(len(tr) for _, _, tr, _ in tasks.values())}
        self.names = sorted(self.s)
        w = np.sqrt([self.s[s]["n"] for s in self.names]); self.p = w / w.sum()

    def task_names(self):
        return sorted({t for v in self.s.values() for t in v["tasks"]})


def zs(x, st, dev):
    mu = torch.as_tensor(st["mu"], device=dev).view(1, -1, 1); sd = torch.as_tensor(st["sd"], device=dev).view(1, -1, 1)
    return (x - mu) / sd


def batch_trials(st, t, n, rng, dev, train=True):
    X, y, tr, mo = st["tasks"][t]
    ix = np.sort(tr[rng.integers(0, len(tr), n)]) if train else mo
    return torch.as_tensor(np.asarray(X[ix]), device=dev).float(), torch.as_tensor(y[ix], device=dev)


def pick_task(st, rng):
    ts = list(st["tasks"]); w = np.sqrt([len(st["tasks"][t][2]) for t in ts]); return ts[rng.choice(len(ts), p=w / w.sum())]


def loss_sup(model, s, st, rng, dev):
    t = pick_task(st, rng); x, y = batch_trials(st, t, CFG["micro"], rng, dev)
    z = M.unit_dropout(zs(M.augment(x), st, dev))
    h = model.encode(z, model.embed(s), model.b[s])
    return F.cross_entropy(model.classify(h, t).float(), y, label_smoothing=CFG["smooth"]) + CFG["lam_D"] * model.D[s].pow(2).mean(), "sup"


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
    lr_ = model.log_rates(model.encode(z, E, model.b[s]), E, model.c[s]).float()
    nll = F.poisson_nll_loss(lr_, xa.transpose(1, 2), log_input=True, reduction="none")
    m = mask.transpose(1, 2).expand_as(nll)
    return (nll * m).sum() / m.sum().clamp(min=1), "ssl"


def loss_meta(model, s, st, rng, dev):
    """Simulated new mouse: random 40-80% of units, D fitted from zero on k trials/class (first-order), query loss."""
    t = pick_task(st, rng); X, y, tr, _ = st["tasks"][t]
    U = len(st["groups"]); sub = np.sort(rng.choice(U, max(8, int(U * rng.uniform(0.4, 0.8))), replace=False))
    C = len(np.unique(y[tr])); k = int(rng.choice(CFG["meta_k"])); k = max(1, min(k, CFG["meta_cap"] // max(C, 1)))
    pool = tr[rng.permutation(len(tr))]; sup, seen = [], {}
    for i in pool:
        if seen.get(y[i], 0) < k:
            sup.append(i); seen[y[i]] = seen.get(y[i], 0) + 1
    sup = np.sort(sup[: CFG["meta_cap"]]); rest = np.setdiff1d(pool, sup)
    qry = np.sort(rng.choice(rest, min(CFG["micro"], len(rest)), replace=False))
    st_sub = {"mu": st["mu"][sub], "sd": st["sd"][sub]}
    xs = zs(torch.as_tensor(np.asarray(X[sup])[:, sub], device=dev).float(), st_sub, dev); ys = torch.as_tensor(y[sup], device=dev)
    xq = zs(M.augment(torch.as_tensor(np.asarray(X[qry])[:, sub], device=dev).float()), st_sub, dev); yq = torch.as_tensor(y[qry], device=dev)
    P = model.prior(s)[torch.as_tensor(sub, device=dev)]
    D = torch.zeros(len(sub), CFG["d"], device=dev, requires_grad=True); b = torch.zeros(CFG["d"], device=dev, requires_grad=True)
    for _ in range(CFG["meta_steps"]):
        h = model.encode(xs, P.detach() + D, b)
        ls = F.cross_entropy(model.classify(h, t).float(), ys) + 1.0 * D.pow(2).mean()
        gD, gb = torch.autograd.grad(ls, (D, b))
        gD, gb = gD.float(), gb.float()
        D = (D - CFG["meta_alpha"] * gD / (gD.pow(2).mean().sqrt() + 1e-8)).detach().requires_grad_(True)
        b = (b - CFG["meta_alpha"] * gb / (gb.pow(2).mean().sqrt() + 1e-8)).detach().requires_grad_(True)
    h = model.encode(xq, P + D.detach(), b.detach())
    return F.cross_entropy(model.classify(h, t).float(), yq, label_smoothing=CFG["smooth"]), "meta"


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


def sessions_for(run, sets):
    frac, _ = RUNS[run]
    if frac == 1.0:
        return list(sets["pretrain"])
    mice = set(sets["scale"][frac])
    return [s for s in sets["pretrain"] if sets["mouse"][s] in mice]


def main(run, steps=None, smoke=False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    sets = json.loads(SETS.read_text())
    sess = sessions_for(run, sets)
    if smoke:
        sess = sess[::12]
    vocab = json.loads((ROOT / "data/phase17/vocab17.json").read_text()); held = heldout_idx(vocab)
    store = Store(sess, held)
    tasks = {t: len(vocab[t]) for t in store.task_names()}
    seed = RUNS[run][1]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = M.Model17(tasks, N_FEAT, **{k: CFG[k] for k in ("d", "width", "layers", "heads", "ff", "drop")}).to(dev)
    for s in store.names:
        model.add_session(s, store.s[s]["groups"], store.s[s]["feats"])
    own = {id(p) for pd in (model.D, model.b, model.c) for p in pd.values()}
    opt = torch.optim.AdamW([{"params": model.shared_params(), "weight_decay": CFG["wd"]},
                             {"params": [p for p in model.parameters() if id(p) in own], "weight_decay": 0.0}], lr=CFG["lr"])
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    CK.mkdir(parents=True, exist_ok=True); LOG.mkdir(parents=True, exist_ok=True)
    tag = run + ("_smoke" if smoke else ""); ck = CK / f"p18_{tag}.pt"; logf = LOG / f"{tag}.jsonl"
    total = steps or (600 if smoke else CFG["steps"])
    step, elapsed = 0, 0.0
    if ck.exists():
        o = torch.load(ck, map_location="cpu", weights_only=False)   # CPU: set_rng_state and AdamW step counters need CPU tensors
        model.load_state_dict(o["model_raw"]); opt.load_state_dict(o["opt"]); ema = {k: v.to(dev) for k, v in o["ema"].items()}
        step, elapsed = o["step"], o["elapsed"]; rng = o["rng"]; torch.set_rng_state(o["torch_rng"])
        print("resumed", step, total, flush=True)
    n_par = sum(p.numel() for p in model.shared_params())
    print(run, "sessions", len(store.names), "held-out gabor classes", len(held), "tasks", tasks, "shared params", n_par,
          "bf16", bf16, "device", torch.cuda.get_device_name() if dev == "cuda" else "cpu", flush=True)
    t0 = time.time(); last_ck = t0; acc_l = {}
    objs = list(OBJ); pw = np.array([OBJ[o] for o in objs])
    fn = {"sup": loss_sup, "ssl": loss_ssl, "meta": loss_meta}
    model.train()

    def ckpt(final=False):
        o = {"model_raw": model.state_dict(), "ema": ema, "opt": opt.state_dict(), "step": step, "total": total,
             "elapsed": elapsed + time.time() - t0, "rng": rng, "torch_rng": torch.get_rng_state(), "cfg": CFG, "tasks": tasks}
        save(ck, o)

    while step < total:
        lr = CFG["lr"] * min(1.0, (step + 1) / CFG["warmup"]) * (0.5 * (1 + math.cos(math.pi * min(step / total, 1.0))) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(CFG["accum"]):
            s = store.names[rng.choice(len(store.names), p=store.p)]; st = store.s[s]
            o = objs[rng.choice(len(objs), p=pw)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss, name = fn[o](model, s, st, rng, dev)
            (loss / CFG["accum"]).backward(); acc_l.setdefault(name, []).append(float(loss))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        with torch.no_grad():
            dcy = min(CFG["ema"], (1 + step) / (10 + step))
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(dcy).add_(v.detach(), alpha=1 - dcy)
                else:
                    ema[k].copy_(v)
        if step % 200 == 0:
            el = elapsed + time.time() - t0
            rec = {"step": step, "total": total, "lr": lr, "elapsed_h": round(el / 3600, 3), "steps_per_s": round(step / max(el, 1e-9), 3),
                   **{k: round(float(np.mean(v)), 4) for k, v in acc_l.items()}}
            if step % 4000 == 0:
                raw = {k: v.clone() for k, v in model.state_dict().items()}; model.load_state_dict(ema)
                rec["monitor_ema"] = monitor(model, store, dev); model.load_state_dict(raw)
            acc_l = {}; print(json.dumps(rec), flush=True); open(logf, "a").write(json.dumps(rec) + "\n")
        if time.time() - last_ck > (120 if smoke else 1800):
            ckpt(); last_ck = time.time()
    ckpt()
    model.load_state_dict(ema)
    final = {"model": ema, "model_raw_note": "raw weights are in p18_<run>.pt", "step": step, "total": total,
             "elapsed": elapsed + time.time() - t0, "cfg": CFG, "tasks": tasks, "sessions": store.names, "shared_params": n_par,
             "heldout_gabor": RULE["heldout_gabor"]["positions"], "monitor_ema": monitor(model, store, dev, max_sess=40)}
    save(CK / f"p18_{tag}.final.pt", final)
    print("done", json.dumps({k: final[k] for k in ("step", "elapsed", "shared_params", "monitor_ema")}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[a.index("--steps") + 1]) if "--steps" in a else None, "--smoke" in a)
