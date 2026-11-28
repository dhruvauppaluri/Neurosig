"""Phase 17 scaled cross-mouse model.

Unit embedding (label-free prior + per-session residual):  e_s(u) = G[group(u)] + MLP(feats(u)) + D_s[u]      (d = 64)
Window [B, U, T] z-scored 10 ms counts -> h_t = LN(sum_u x_ut e_s(u) / sqrt(U) + b_s) -> Linear(d, W) + pos -> pre-norm
transformer (W 384, 8 layers, 6 heads, ff 1536) -> LN -> tokens [B, T, W]
  task heads      mean over time -> Linear(W, C_task)                                   (supervised)
  spike decoder   log rate_ut = <Linear(W, d)(h_t), e_s(u)> / sqrt(d) + c_s[u]           (masked-unit self-supervision)
A new mouse adds (D, b, c) only; fit_new fits D, b (and optionally a fresh head) with everything else frozen.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_GROUPS = 37


class Model17(nn.Module):
    def __init__(self, tasks: dict, n_feat: int, d=64, width=384, layers=8, heads=6, ff=1536, T=25, drop=0.1):
        super().__init__()
        self.d, self.T = d, T
        self.G = nn.Parameter(torch.randn(N_GROUPS, d) * 0.3)
        self.fmlp = nn.Sequential(nn.Linear(n_feat, 64), nn.GELU(), nn.Linear(64, d))
        self.D, self.b, self.c = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        self._units = {}
        self.ln_in = nn.LayerNorm(d)
        self.inp = nn.Linear(d, width)
        self.pos = nn.Parameter(torch.zeros(T, width))
        layer = nn.TransformerEncoderLayer(width, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.heads = nn.ModuleDict({t: nn.Linear(width, c) for t, c in tasks.items()})
        self.dec = nn.Linear(width, d)

    # ---------------------------------------------------------------- sessions
    def add_session(self, s: str, groups: np.ndarray, feats: np.ndarray):
        U = len(groups)
        dev = self.G.device
        self.D[s] = nn.Parameter(torch.zeros(U, self.d, device=dev))
        self.b[s] = nn.Parameter(torch.zeros(self.d, device=dev))
        self.c[s] = nn.Parameter(torch.zeros(U, device=dev))
        self.register_buffer(f"g_{s}", torch.as_tensor(groups, dtype=torch.long, device=dev), persistent=True)
        self.register_buffer(f"f_{s}", torch.as_tensor(feats, dtype=torch.float32, device=dev), persistent=True)

    def prior(self, s):
        return self.G[getattr(self, f"g_{s}")] + self.fmlp(getattr(self, f"f_{s}"))

    def embed(self, s, D=None):
        return self.prior(s) + (self.D[s] if D is None else D)

    def shared_params(self):
        own = {id(p) for pd in (self.D, self.b, self.c) for p in pd.values()}
        return [p for p in self.parameters() if id(p) not in own]

    # ---------------------------------------------------------------- forward
    def encode(self, x, E, b):
        h = torch.einsum("but,ud->btd", x, E) / math.sqrt(x.shape[1]) + b
        h = self.inp(self.ln_in(h)) + self.pos[: x.shape[2]]
        return self.norm(self.enc(h))

    def classify(self, h, task):
        return self.heads[task](h.mean(1))

    def log_rates(self, h, E, c):
        return torch.einsum("btd,ud->btu", self.dec(h), E) / math.sqrt(self.d) + c


# -------------------------------------------------------------------- augmentation (counts, on device)
def augment(x: torch.Tensor, gen=None) -> torch.Tensor:
    """x float counts [B, U, T]: Poisson resampling, +-1 bin per-unit jitter, +-10% time warp."""
    B, U, T = x.shape
    if torch.rand((), generator=gen, device="cpu") < 0.5:
        x = torch.poisson(x)
    sh = torch.randint(-1, 2, (B, U, 1), device=x.device) * (torch.rand(B, U, 1, device=x.device) < 0.3)
    t = (torch.arange(T, device=x.device).view(1, 1, T) - sh).clamp(0, T - 1)
    x = torch.gather(x, 2, t.expand(B, U, T))
    s = 0.9 + 0.2 * torch.rand(B, 1, 1, device=x.device)
    p = (torch.arange(T, device=x.device).view(1, 1, T) * s).clamp(0, T - 1)
    lo = p.floor().long(); hi = (lo + 1).clamp(max=T - 1); w = p - lo
    return torch.gather(x, 2, lo.expand(B, U, T)) * (1 - w) + torch.gather(x, 2, hi.expand(B, U, T)) * w


def unit_dropout(z: torch.Tensor, p=0.1) -> torch.Tensor:
    keep = (torch.rand(z.shape[0], z.shape[1], 1, device=z.device) > p).float()
    return z * keep


# -------------------------------------------------------------------- new mouse
def fit_new(model: Model17, s: str, X: torch.Tensor, y: torch.Tensor, task: str, lam=1.0, iters=50, fresh_head=False,
            head_lam=1e-2, n_classes=None, Xe=None):
    """Fit only this session's D, b (and a fresh linear head if fresh_head) on z-scored X [N, U, T]; everything else frozen.
    X may be None (k = 0: prior only). Returns head (module) to use for prediction."""
    model.eval()
    shared = [p for p in model.parameters() if p.requires_grad]
    for p in model.parameters():
        p.requires_grad_(False)
    D, b = model.D[s], model.b[s]
    D.requires_grad_(True); b.requires_grad_(True)
    W = model.norm.normalized_shape[0]
    head = model.heads[task] if not fresh_head else nn.Linear(W, n_classes).to(D.device)
    params = [D, b] + (list(head.parameters()) if fresh_head else [])
    if X is not None and len(X):
        opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            h = model.encode(X, model.embed(s), b)
            loss = F.cross_entropy(head(h.mean(1)), y) + lam * D.pow(2).mean()
            if fresh_head:
                loss = loss + head_lam * head.weight.pow(2).sum() / 2
            loss.backward()
            return loss
        opt.step(closure)
    for p in shared:
        p.requires_grad_(True)
    D.requires_grad_(True); b.requires_grad_(True)
    return head


@torch.no_grad()
def predict(model: Model17, s: str, X: torch.Tensor, head, batch=512):
    model.eval()
    out = []
    E = model.embed(s); b = model.b[s]
    for i in range(0, len(X), batch):
        out.append(torch.softmax(head(model.encode(X[i:i + batch], E, b).mean(1)), -1).cpu())
    return torch.cat(out).numpy()
