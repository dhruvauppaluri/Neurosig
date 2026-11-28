"""Phase 16 Part B: learned decoders and a shared cross-animal latent model (data/dl-venv: torch, scikit-learn).

Everything here is pure computation on in-memory arrays (no file I/O) so it can be unit-tested on synthetic data.

Inputs are per-trial spike counts in fixed time bins relative to stimulus onset (float32; the Allen cache stores
5 ms bins over 0-250 ms, so "spike times" enter as float32 trial-relative bin counts, never float64 on MPS).

Folds (B1). ``repeat_folds`` groups trials by stimulus repeat: within each class, trials are ranked in presentation
order and the r-th repeat of every class goes to fold floor(r * K / R_class). Every fold therefore holds whole,
time-contiguous repeat blocks of every class (no repeat of a stimulus is split between train and test, slow drift is
blocked) and folds are class-balanced. Nested tuning uses the same rule inside the training folds.

Models (B1 within-session):
  lr_counts    L2 softmax regression on per-unit total counts (convex, full-batch L-BFGS)
  lr_bins      L2 softmax regression on per-unit 25 ms bin counts
  lda          shrinkage LDA (Ledoit-Wolf, scikit-learn lsqr) on counts
  mlp          one hidden layer (256, ReLU, dropout) on 25 ms bins
  tcn          per-step unit read-in -> 3 dilated causal 1-D convolutions -> mean pool (10 ms bins)
  gru          per-step unit read-in -> 1-layer GRU (128) -> last state (10 ms bins)
  tfm          per-step unit read-in -> 2-layer transformer encoder (d 128, 4 heads) -> mean pool (10 ms bins)

Shared model (B2). For mouse m with units u: read-in weight e_m(u) = G[group(u)] + D_m[u] (64-d), bias b_m; the
latent at time t is LayerNorm(sum_u x_tu e_m(u) / sqrt(U_m) + b_m). group(u) is the label-free Phase 15 attribute
area x layer x waveform type (36 groups + 1 unassigned). G, the backbone (GRU or transformer, 1-3M parameters) and
the task head are shared and pretrained on the training mice together with every training mouse's D_m (L2 penalty
toward the group prior). For a new mouse only D_new and b_new are fitted on its k labelled trials per class
(``fit_readin``); with k = 0 the group prior alone gives a zero-shot decoder.
"""
from __future__ import annotations

import copy
import math
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

N_GROUPS = 37  # 6 areas x 3 layers x 2 types + unassigned


# ------------------------------------------------------------------------------------------------------- folds
def repeat_index(y: np.ndarray) -> np.ndarray:
    """0-based occurrence number of each trial's label in presentation order."""
    r = np.zeros(len(y), int)
    for c in np.unique(y):
        ix = np.flatnonzero(y == c)
        r[ix] = np.arange(len(ix))
    return r


def repeat_folds(y: np.ndarray, k: int = 5) -> np.ndarray:
    """Fold id per trial; whole repeat blocks of each class, in time order."""
    f = np.zeros(len(y), int)
    for c in np.unique(y):
        ix = np.flatnonzero(y == c)
        f[ix] = np.minimum(np.arange(len(ix)) * k // max(len(ix), 1), k - 1)
    return f


def inner_split(y: np.ndarray, frac: float = 0.25) -> np.ndarray:
    """Boolean validation mask: the last ``frac`` of each class's repeats (time order), for nested tuning."""
    v = np.zeros(len(y), bool)
    for c in np.unique(y):
        ix = np.flatnonzero(y == c)
        n = max(1, int(round(len(ix) * frac))) if len(ix) > 1 else 0
        if n:
            v[ix[-n:]] = True
    return v


def calib_split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B2: calibration pool = first half of each class's repeats, test = second half (fixed for every k and seed)."""
    r = repeat_index(y)
    n = np.array([np.sum(y == c) for c in y])
    pool = r < n // 2
    return pool, ~pool


def sample_k(y: np.ndarray, pool: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Indices of k pool trials per class (all of a class if it has fewer), seeded."""
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y):
        ix = np.flatnonzero(pool & (y == c))
        out.append(rng.choice(ix, min(k, len(ix)), replace=False))
    return np.sort(np.concatenate(out)) if out else np.zeros(0, int)


def lomo(mice) -> list:
    """Leave-one-mouse-out: [(train mice, [test mouse])]."""
    return [([m for m in mice if m != t], [t]) for t in mice]


def group_folds(groups) -> list:
    """Leave-one-group-out over disjoint mouse groups: [(train mice, test mice)]."""
    allm = [m for g in groups for m in g]
    assert len(set(allm)) == len(allm), "groups overlap"
    return [([m for m in allm if m not in g], list(g)) for g in groups]


# ------------------------------------------------------------------------------------------------- features
def rebin(C: np.ndarray, bin_ms: int, src_ms: int = 5) -> np.ndarray:
    """[N, U, B] counts -> [N, U, B * src_ms / bin_ms] float32."""
    k = bin_ms // src_ms
    nb = C.shape[2] // k
    return C[:, :, : nb * k].astype(np.float32).reshape(C.shape[0], C.shape[1], nb, k).sum(3)


def unit_groups(area: np.ndarray, layer: np.ndarray, typ: np.ndarray) -> np.ndarray:
    g = area * 6 + layer * 2 + typ
    return np.where(area >= 0, g, N_GROUPS - 1).astype(int)


def device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


# ----------------------------------------------------------------------------------------- convex softmax regression
def softmax_lr(Xtr, ytr, n_classes, lam, Xte=None, w=None, W0=None, iters=200, dev="cpu"):
    """L2 multinomial logistic regression (mean NLL + lam/2 ||W||^2, bias unpenalized) by full-batch L-BFGS.
    Returns (W, b) numpy and test probabilities if Xte is given. Optional per-sample weights ``w``."""
    d = torch.device(dev)
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=d)
    y = torch.as_tensor(ytr, dtype=torch.long, device=d)
    sw = torch.ones(len(y), device=d) if w is None else torch.as_tensor(w, dtype=torch.float32, device=d)
    sw = sw / sw.sum()
    W = torch.zeros(X.shape[1], n_classes, device=d) if W0 is None else torch.as_tensor(W0[0], dtype=torch.float32, device=d).clone()
    b = torch.zeros(n_classes, device=d) if W0 is None else torch.as_tensor(W0[1], dtype=torch.float32, device=d).clone()
    W.requires_grad_(True); b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = (Fn.cross_entropy(X @ W + b, y, reduction="none") * sw).sum() + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    Wn, bn = W.detach().cpu().numpy(), b.detach().cpu().numpy()
    if Xte is None:
        return Wn, bn
    return Wn, bn, softmax_np(Xte @ Wn + bn)


def softmax_np(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


# ------------------------------------------------------------------------------------------------- B1 networks
class MLP(nn.Module):
    def __init__(self, d_in, n_classes, hidden=256, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, n_classes))

    def forward(self, x):                     # x [N, U, T]
        return self.net(x.flatten(1))


class TCN(nn.Module):
    def __init__(self, n_units, n_classes, d=64, drop=0.3):
        super().__init__()
        self.readin = nn.Conv1d(n_units, d, 1)
        self.convs = nn.ModuleList([nn.Conv1d(d, d, 3, dilation=r) for r in (1, 2, 4)])
        self.drop = nn.Dropout(drop); self.head = nn.Linear(d, n_classes); self.dil = (1, 2, 4)

    def forward(self, x):                     # [N, U, T]
        h = self.drop(self.readin(x))
        for c, r in zip(self.convs, self.dil):
            h = h + Fn.gelu(c(Fn.pad(h, (2 * r, 0))))   # causal, residual
        return self.head(self.drop(h.mean(2)))


class GRUNet(nn.Module):
    def __init__(self, n_units, n_classes, d=64, hidden=128, drop=0.3):
        super().__init__()
        self.readin = nn.Linear(n_units, d); self.gru = nn.GRU(d, hidden, batch_first=True)
        self.drop = nn.Dropout(drop); self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        h, _ = self.gru(self.drop(self.readin(x.transpose(1, 2))))
        return self.head(self.drop(h[:, -1]))


class TinyTransformer(nn.Module):
    def __init__(self, n_units, n_classes, d=128, layers=2, heads=4, ff=256, T=25, drop=0.3):
        super().__init__()
        self.readin = nn.Linear(n_units, d); self.pos = nn.Parameter(torch.zeros(1, T, d))
        el = nn.TransformerEncoderLayer(d, heads, ff, dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(drop); self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        h = self.readin(x.transpose(1, 2)) + self.pos[:, : x.shape[2]]
        return self.head(self.drop(self.enc(self.drop(h)).mean(1)))


def make_net(kind, n_units, n_steps, n_classes):
    if kind == "mlp":
        return MLP(n_units * n_steps, n_classes)
    if kind == "tcn":
        return TCN(n_units, n_classes)
    if kind == "gru":
        return GRUNet(n_units, n_classes)
    if kind == "tfm":
        return TinyTransformer(n_units, n_classes, T=n_steps)
    raise ValueError(kind)


def train_net(net, Xtr, ytr, Xva=None, yva=None, wd=1e-2, lr=1e-3, epochs=60, patience=8, batch=128, seed=0, dev="cpu",
              fixed_epochs=None):
    """AdamW cross-entropy training. With a validation set: early stopping on validation balanced accuracy, returns
    (best net, best epoch count). With ``fixed_epochs``: trains exactly that many epochs."""
    torch.manual_seed(seed)
    d = torch.device(dev)
    net = net.to(d)
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=d); y = torch.as_tensor(ytr, dtype=torch.long, device=d)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_ep, best_state, bad = -1.0, 0, None, 0
    n_ep = fixed_epochs if fixed_epochs is not None else epochs
    for ep in range(1, n_ep + 1):
        net.train()
        perm = torch.randperm(len(y), generator=g).to(d)
        for i in range(0, len(y), batch):
            ix = perm[i:i + batch]
            opt.zero_grad()
            Fn.cross_entropy(net(X[ix]), y[ix]).backward()
            opt.step()
        if fixed_epochs is None and Xva is not None:
            P = predict_net(net, Xva, dev=dev)
            s = bacc(yva, P.argmax(1))
            if s > best + 1e-9:
                best, best_ep, best_state, bad = s, ep, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, (best_ep if fixed_epochs is None else n_ep), best


@torch.no_grad()
def predict_net(net, X, dev="cpu", batch=1024):
    net.eval()
    d = torch.device(dev)
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.softmax(net(torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=d)), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def bacc(y, p) -> float:
    cls = np.unique(y)
    return float(np.mean([np.mean(p[y == c] == c) for c in cls]))


# --------------------------------------------------------------------------------------------- B2 shared model
class ReadIn(nn.Module):
    """Per-mouse linear read-in from that mouse's units to the shared latent; prior from label-free groups."""
    def __init__(self, groups: np.ndarray, d: int):
        super().__init__()
        self.register_buffer("g", torch.as_tensor(groups, dtype=torch.long))
        self.D = nn.Parameter(torch.zeros(len(groups), d)); self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x, G):                  # x [N, U, T], G [N_GROUPS, d]
        E = G[self.g] + self.D                # [U, d]
        return torch.einsum("nut,ud->ntd", x, E) / math.sqrt(x.shape[1]) + self.b


class Backbone(nn.Module):
    def __init__(self, kind="gru", d=64, hidden=384, layers=2, n_classes=5, T=25, drop=0.2):
        super().__init__()
        self.kind = kind
        self.G = nn.Parameter(torch.randn(N_GROUPS, d) * 0.3)
        self.norm = nn.LayerNorm(d)
        if kind == "gru":
            self.core = nn.GRU(d, hidden, num_layers=layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
            h_out = hidden
        else:
            self.inp = nn.Linear(d, hidden); self.pos = nn.Parameter(torch.zeros(1, T, hidden))
            el = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=drop, batch_first=True, norm_first=True)
            self.core = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
            h_out = hidden
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(h_out, n_classes)

    def forward(self, z):                     # z [N, T, d]
        z = self.drop(self.norm(z))
        if self.kind == "gru":
            h, _ = self.core(z)
            h = h[:, -1]
        else:
            h = self.core(self.inp(z) + self.pos[:, : z.shape[1]]).mean(1)
        return self.head(self.drop(h))


class SharedModel(nn.Module):
    def __init__(self, groups_by_mouse: dict, n_classes: int, kind="gru", d=64, hidden=384, layers=2, T=25):
        super().__init__()
        self.backbone = Backbone(kind, d, hidden, layers, n_classes, T)
        self.readins = nn.ModuleDict({str(k): ReadIn(g, d) for k, g in groups_by_mouse.items()})

    def forward(self, x, mouse):
        return self.backbone(self.readins[str(mouse)](x, self.backbone.G))

    def shared_params(self) -> int:
        return n_params(self.backbone)


def unit_stats(X: np.ndarray):
    """Label-free per-unit mean / sd over trials and time bins of [N, U, T] counts (float32)."""
    X = X.astype(np.float32)
    return X.mean(axis=(0, 2)), X.std(axis=(0, 2)) + 1e-3


def zscore(X: np.ndarray, mu, sd) -> np.ndarray:
    return ((X.astype(np.float32) - mu[None, :, None]) / sd[None, :, None]).astype(np.float32)


def pretrain_shared(data: dict, n_classes: int, kind="gru", hidden=384, layers=2, lam_D=1e-3, epochs=15, batch=256,
                    lr=1e-3, wd=1e-2, seed=0, dev="cpu", max_trials=None, log=None, ckpt=None, stop_after=None):
    """data: mouse -> (X [N, U, T] raw counts (uint8 kept on device), y [N], groups [U], mu [U], sd [U]); each batch is
    standardized on the fly with that mouse's label-free unit statistics. Batches mix mice by sampling one mouse per
    batch proportional to its trial count. Returns the trained SharedModel (on CPU).
    ``ckpt``: path of a checkpoint written atomically after every epoch (model, optimizer, scheduler and both RNG
    states); an existing checkpoint is resumed, so a preempted or time-limited job continues where it stopped."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d = torch.device(dev)
    T = next(iter(data.values()))[0].shape[2]
    model = SharedModel({m: v[2] for m, v in data.items()}, n_classes, kind, hidden=hidden, layers=layers, T=T).to(d)
    Xs, ys, st = {}, {}, {}
    for m, (X, y, _, mu, sd) in data.items():
        ix = np.arange(len(y))
        if max_trials and len(ix) > max_trials:
            ix = np.sort(rng.choice(ix, max_trials, replace=False))
        Xs[m] = torch.as_tensor(np.ascontiguousarray(X[ix]), device=d); ys[m] = torch.as_tensor(y[ix], dtype=torch.long, device=d)
        st[m] = (torch.as_tensor(mu, dtype=torch.float32, device=d)[None, :, None], torch.as_tensor(sd, dtype=torch.float32, device=d)[None, :, None])
    sizes = {m: len(v) for m, v in ys.items()}
    total = sum(sizes.values()); steps = max(1, total // batch)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "weight_decay": wd},
                             {"params": model.readins.parameters(), "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.1)
    mice = list(sizes); p = np.array([sizes[m] for m in mice], float); p /= p.sum()
    t0 = time.time(); start = 0
    if ckpt is not None and os.path.exists(ckpt):
        st_ = torch.load(ckpt, map_location=d, weights_only=False)
        model.load_state_dict(st_["model"]); opt.load_state_dict(st_["opt"]); sched.load_state_dict(st_["sched"])
        rng.bit_generator.state = st_["np_rng"]; torch.set_rng_state(st_["torch_rng"]); start = st_["epoch"]
        if log:
            log(f"resumed from {ckpt} at epoch {start}")
    for ep in range(start, epochs):
        model.train(); tot = 0.0
        for _ in range(steps):
            m = mice[rng.choice(len(mice), p=p)]
            ix = torch.as_tensor(rng.integers(0, sizes[m], batch), device=d)
            opt.zero_grad()
            ri = model.readins[str(m)]
            xb = (Xs[m][ix].float() - st[m][0]) / st[m][1]
            loss = Fn.cross_entropy(model(xb, m), ys[m][ix]) + lam_D * (ri.D * ri.D).sum() / ri.D.shape[0]
            loss.backward(); opt.step(); sched.step(); tot += float(loss.detach())
        if log:
            log(f"pretrain ep {ep + 1}/{epochs} loss {tot / steps:.3f} {time.time() - t0:.0f}s")
        if ckpt is not None:
            tmp = f"{ckpt}.tmp{os.getpid()}"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1,
                        "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, ckpt)
        if stop_after is not None and ep + 1 >= stop_after:   # simulated interruption (tests)
            break
    return model.cpu()


def fit_readin(model: SharedModel, X, y, groups, lam=1.0, iters=100, mouse="new", dev="cpu"):
    """Fit ONLY a new mouse's read-in (D, b) on labelled trials with the backbone, head and group prior frozen.
    Objective: mean NLL + lam * mean(D^2) (shrinks toward the group prior). k = 0 (empty X) leaves D = b = 0."""
    d = torch.device(dev)
    model = model.to(d)
    ri = ReadIn(groups, model.backbone.G.shape[1]).to(d)
    model.readins[str(mouse)] = ri
    for p_ in model.backbone.parameters():
        p_.requires_grad_(False)
    model.backbone.eval()
    if X is not None and len(X):
        Xt = torch.as_tensor(X, dtype=torch.float32, device=d); yt = torch.as_tensor(y, dtype=torch.long, device=d)
        opt = torch.optim.LBFGS([ri.D, ri.b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = Fn.cross_entropy(model(Xt, mouse), yt) + lam * (ri.D * ri.D).mean()
            loss.backward()
            return loss
        # cuDNN cannot backpropagate through an RNN in eval mode; the frozen backbone must stay in eval mode (no
        # dropout), so the native kernel is used for this fit on CUDA (identical maths to the CPU path)
        with torch.backends.cudnn.flags(enabled=False):
            opt.step(closure)
    for p_ in model.backbone.parameters():
        p_.requires_grad_(True)
    return model.cpu()


@torch.no_grad()
def predict_shared(model, X, mouse, dev="cpu", batch=1024):
    model.eval(); d = torch.device(dev); model = model.to(d)
    out = [torch.softmax(model(torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=d), mouse), 1).cpu().numpy()
           for i in range(0, len(X), batch)]
    model.cpu()
    return np.concatenate(out)


def latency_ms(fn, n=200, warm=20) -> float:
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)


def int8_dynamic(model: nn.Module) -> nn.Module:
    """Post-training dynamic INT8 (weights int8, activations quantized on the fly) of Linear and GRU layers (CPU)."""
    import torch.ao.quantization as Q
    eng = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "fbgemm" if "fbgemm" in eng else "qnnpack" if "qnnpack" in eng else torch.backends.quantized.engine
    return Q.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear, nn.GRU}, dtype=torch.qint8)


# ------------------------------------------------------------------------------------------------- synthetic data
def synthetic_session(n_per_class=40, n_classes=4, n_units=60, T=25, seed=0, signal=1.0):
    """Poisson counts with class-specific unit tuning and latency (for tests)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 1.0, n_units)
    tune = rng.normal(0, signal, (n_classes, n_units))
    prof = np.exp(-0.5 * ((np.arange(T) - T / 3) / (T / 6)) ** 2)
    y = np.tile(np.arange(n_classes), n_per_class)
    lam = base[None, :, None] * np.exp(0.5 * tune[y])[:, :, None] * (0.3 + prof)[None, None, :]
    X = rng.poisson(lam).astype(np.float32)
    area = rng.integers(0, 6, n_units); layer = rng.integers(0, 3, n_units); typ = rng.integers(0, 2, n_units)
    return X, y, unit_groups(area, layer, typ)
