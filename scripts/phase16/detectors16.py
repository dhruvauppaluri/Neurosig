"""Phase 16 detector candidates for low-SNR recall (software only, float64).

Every candidate starts from detector-v2.1 (``reports/phase7/detector-v2.1.json``): causal 200-4500 Hz biquads,
median CAR, iterated-MAD sigma, negative threshold crossing, 1 ms refractory, spatial artifact veto, strongest-first
NMS within 0.5 ms and 100 um. Three optional stages can be added:

  whiten      ZCA spatial whitening of the CAR'd contacts (Kilosort4 / MountainSort5 practice). The covariance uses
              only samples where every contact is within ``whiten_clip_sigma``, so spikes do not shape it.
              Hardware: one 32-tap MAC per sample per contact (coefficients fixed per recording).
  mf          temporal matched filter per contact (``kernel``, 24 taps) plus ``mf_neighbor_weight`` x the two nearest
              contacts' outputs. Detection runs on the filter output; the event time is moved back to the signal
              trough within +-``realign_samples``. Hardware: 24 MAC + 2 adds per sample per contact.
  two_stage   candidates at ``low_sigma``; those >= ``keep_sigma`` are always kept, the others only when a logistic
              score of the 3-contact sigma-normalised snippet exceeds ``clf_threshold``.
              Hardware: 96 MAC per sub-threshold candidate (not per sample).

With every option off, ``run16`` returns exactly the events of ``scripts.phase5.detectors.run_detector`` for v2.1
(tested in ``tests/test_phase16_detect.py``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from scripts.detect_spikes import Event
from scripts.phase5.detectors import (P5Config, detect_channel_events, estimate_noise_variant, filter_causal,
                                      merge_nms, preprocess, spatial_artifact_veto)

V2 = P5Config(highpass_hz=200.0, lowpass_hz=4500.0)
V21 = V2.replace(merge="nms", merge_radius_um=100.0)

SNIP_PRE, SNIP_POST = 12, 20          # snippet [t-12, t+20) samples, same as Phase 7 headroom_diag
KERNEL_HALF = 12                      # matched-filter kernel: 24 samples (0.8 ms) centred on the trough


@dataclass(frozen=True)
class D16:
    base: P5Config = V21
    whiten: bool = False
    whiten_eps_rel: float = 0.01
    whiten_clip_sigma: float = 4.0
    mf: bool = False
    mf_neighbor_weight: float = 0.0
    realign_samples: int = 6
    two_stage: bool = False
    low_sigma: float = 3.0
    keep_sigma: float = 4.0
    clf_threshold: float = 0.0

    def replace(self, **kw) -> "D16":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        d = asdict(self)
        return d

    def front_key(self) -> tuple:
        """Everything that determines the detection signal (for caching inside one window)."""
        return (self.whiten, self.whiten_eps_rel if self.whiten else None, self.whiten_clip_sigma if self.whiten else None,
                self.mf, self.mf_neighbor_weight if self.mf else None)


# ------------------------------------------------------------------ geometry
def nearest_neighbours(coordinates_um: np.ndarray, k: int = 2) -> np.ndarray:
    pos = np.asarray(coordinates_um, dtype=float)[:, :3]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def coords3(coordinates_um, n_ch: int) -> np.ndarray:
    if coordinates_um is None:
        return np.zeros((n_ch, 3))
    c = np.asarray(coordinates_um, dtype=float)
    return c[:, :3] if c.shape[1] >= 3 else np.pad(c, ((0, 0), (0, 3 - c.shape[1])))


# ----------------------------------------------------------------- whitening
def zca_matrix(x: np.ndarray, baseline: np.ndarray, sigma: np.ndarray, eps_rel: float, clip_sigma: float) -> np.ndarray:
    """ZCA whitening matrix from quiet samples. Scaled so the mean output variance equals the mean input variance."""
    centred = x - baseline
    quiet = np.all(np.abs(centred) <= clip_sigma * sigma, axis=1)
    if quiet.sum() < 10 * x.shape[1]:
        quiet = np.ones(x.shape[0], dtype=bool)
    q = centred[quiet]
    cov = q.T @ q / q.shape[0]
    lam, vec = np.linalg.eigh(cov)
    lam = np.maximum(lam, 0.0)
    floor = eps_rel * float(lam.mean())
    w = (vec / np.sqrt(lam + floor)) @ vec.T
    return w * np.sqrt(float(lam.mean()))


# ------------------------------------------------------------ matched filter
def build_kernel(templates: list[np.ndarray], cfg: P5Config = V2) -> np.ndarray:
    """Unit-norm mean of the peak-contact filtered trough waveforms (24 samples centred on the trough)."""
    from scripts.phase7.hybrid import filtered_response
    acc = []
    for t in templates:
        ft = filtered_response(t, cfg)
        c = int(np.argmin(ft.min(axis=0)))
        p = int(np.argmin(ft[:, c]))
        if p - KERNEL_HALF < 0 or p + KERNEL_HALF > ft.shape[0]:
            continue
        seg = ft[p - KERNEL_HALF:p + KERNEL_HALF, c]
        acc.append(seg / (np.linalg.norm(seg) + 1e-12))
    k = np.mean(acc, axis=0)
    return k / np.linalg.norm(k)


def matched_score(x: np.ndarray, kernel: np.ndarray, neighbours: np.ndarray, weight: float) -> np.ndarray:
    """Negative-going matched-filter output (a spike-like trough gives a negative peak at the trough time)."""
    s = -ndimage.correlate1d(x, kernel, axis=0, mode="constant", origin=0)
    if weight > 0:
        s = s + weight * s[:, neighbours].sum(axis=2)
    return s


# ---------------------------------------------------------------- classifier
def snippet_features(sig: np.ndarray, baseline: np.ndarray, sigma: np.ndarray, events: list[Event],
                     neighbours: np.ndarray) -> np.ndarray:
    """[events, (1 + n_neighbours) * 32]: contact-major sigma-normalised snippets (event contact first)."""
    n = sig.shape[0]
    k = 1 + neighbours.shape[1]
    out = np.zeros((len(events), k * (SNIP_PRE + SNIP_POST)))
    for i, e in enumerate(events):
        chans = [e.channel, *neighbours[e.channel]]
        lo, hi = e.sample - SNIP_PRE, e.sample + SNIP_POST
        a, b = max(lo, 0), min(hi, n)
        snip = np.zeros((SNIP_PRE + SNIP_POST, k))
        snip[a - lo:b - lo] = (sig[a:b][:, chans] - baseline[chans]) / sigma[chans]
        out[i] = snip.T.ravel()
    return out


@dataclass
class Logistic:
    w: np.ndarray
    b: float
    mu: np.ndarray
    sd: np.ndarray
    meta: dict = field(default_factory=dict)

    def score(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0)
        return ((x - self.mu) / self.sd) @ self.w + self.b

    def as_dict(self) -> dict:
        return {"w": self.w.tolist(), "b": self.b, "mu": self.mu.tolist(), "sd": self.sd.tolist(), "meta": self.meta}

    @staticmethod
    def from_dict(d: dict) -> "Logistic":
        return Logistic(np.asarray(d["w"]), float(d["b"]), np.asarray(d["mu"]), np.asarray(d["sd"]), d.get("meta", {}))


@dataclass
class MLPGate:
    """One-hidden-layer ReLU MLP on standardised snippet features (detector-v2.3). ``n_contacts`` is 3 or 5."""
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    mu: np.ndarray
    sd: np.ndarray
    n_contacts: int = 5
    meta: dict = field(default_factory=dict)

    def score(self, x: np.ndarray) -> np.ndarray:
        """Output logit (log-odds of the training distribution, which has subsampled negatives)."""
        if len(x) == 0:
            return np.zeros(0)
        h = np.maximum(((x - self.mu) / self.sd) @ self.w1 + self.b1, 0.0)
        return h @ self.w2 + self.b2

    def as_dict(self) -> dict:
        return {"kind": "mlp", "w1": self.w1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": self.b2,
                "mu": self.mu.tolist(), "sd": self.sd.tolist(), "n_contacts": self.n_contacts, "meta": self.meta}

    @staticmethod
    def from_dict(d: dict) -> "MLPGate":
        return MLPGate(np.asarray(d["w1"]), np.asarray(d["b1"]), np.asarray(d["w2"]).ravel(), float(d["b2"]),
                       np.asarray(d["mu"]), np.asarray(d["sd"]), int(d["n_contacts"]), d.get("meta", {}))


def load_gate(d):
    """Logistic (v2.2) or MLPGate (v2.3) from a dict, or pass an object through."""
    if d is None or isinstance(d, (Logistic, MLPGate)):
        return d
    return MLPGate.from_dict(d) if d.get("kind") == "mlp" else Logistic.from_dict(d)


def gate_contacts(model) -> int:
    return getattr(model, "n_contacts", 3)


def fit_logistic(x: np.ndarray, y: np.ndarray, c: float = 0.05) -> Logistic:
    """L2 logistic regression on standardised features, sklearn convention: 0.5|w|^2 + C * sum(logloss), balanced
    class weights."""
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
    z = (x - mu) / sd
    y = y.astype(float)
    wpos = 0.5 * len(y) / max(y.sum(), 1.0)
    wneg = 0.5 * len(y) / max((1 - y).sum(), 1.0)
    sw = np.where(y > 0, wpos, wneg)

    def f(theta):
        w, b = theta[:-1], theta[-1]
        m = z @ w + b
        loss = np.logaddexp(0.0, m) - y * m
        p = 1.0 / (1.0 + np.exp(-m))
        g = sw * (p - y)
        return 0.5 * w @ w + c * float(sw @ loss), np.concatenate([w + c * (z.T @ g), [c * g.sum()]])

    res = minimize(f, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return Logistic(res.x[:-1], float(res.x[-1]), mu, sd, {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                                                          "C": c, "converged": bool(res.success)})


# ------------------------------------------------------------------- pipeline
def front_end(voltages_uv: np.ndarray, cfg: D16, coordinates_um=None, filtered_cache=None,
              kernel: np.ndarray | None = None) -> dict:
    """Detection signal and its per-contact baseline/sigma, plus the (possibly whitened) signal for re-alignment."""
    base_cfg = cfg.base
    ref = preprocess(np.asarray(voltages_uv, dtype=np.float64), base_cfg, filtered_cache)
    b0, s0 = estimate_noise_variant(ref, base_cfg)
    sig_x = ref
    if cfg.whiten:
        w = zca_matrix(ref, b0, s0, cfg.whiten_eps_rel, cfg.whiten_clip_sigma)
        sig_x = (ref - b0) @ w.T
        b0, s0 = estimate_noise_variant(sig_x, base_cfg)
    n_ch = ref.shape[1]
    nb4 = nearest_neighbours(coords3(coordinates_um, n_ch), k=4)
    nb = nb4[:, :2]
    det, bd, sd = sig_x, b0, s0
    if cfg.mf:
        if kernel is None:
            raise ValueError("matched filter needs a kernel")
        det = matched_score(sig_x, kernel, nb, cfg.mf_neighbor_weight)
        bd, sd = estimate_noise_variant(det, base_cfg)
    return {"x": sig_x, "bx": b0, "det": det, "bd": bd, "sd": sd, "neighbours": nb, "neighbours4": nb4, "n_ch": n_ch}


def gate_neighbours(fe: dict, model) -> np.ndarray:
    return fe["neighbours4"] if gate_contacts(model) == 5 else fe["neighbours"]


def candidates(fe: dict, cfg: D16) -> list[Event]:
    thr = cfg.low_sigma if cfg.two_stage else cfg.base.threshold_sigma
    c = detect_channel_events(fe["det"], fe["bd"], fe["sd"], cfg.base.replace(threshold_sigma=thr))
    if cfg.mf and cfg.realign_samples > 0:
        x, r, n = fe["x"], cfg.realign_samples, fe["x"].shape[0]
        moved = []
        for e in c:
            lo, hi = max(0, e.sample - r), min(n, e.sample + r + 1)
            t = lo + int(np.argmin(x[lo:hi, e.channel]))
            moved.append(Event(t, e.channel, e.voltage_uv, e.normalized_amplitude))
        c = sorted(moved, key=lambda e: (e.sample, e.channel))
    if cfg.base.artifact_channel_fraction <= 1.0:
        c, _ = spatial_artifact_veto(c, fe["n_ch"], cfg.base)
    return c


def fast_nms(events: list[Event], coords: np.ndarray, cfg: P5Config) -> list[Event]:
    """Same result as ``scripts.phase5.detectors.merge_nms`` (strongest-first, stable order), but each event is only
    compared with kept events in neighbouring time buckets instead of every kept event."""
    if not events:
        return []
    ms = cfg.samples(cfg.merge_ms)
    width = ms + 1
    order = sorted(events, key=lambda e: -e.normalized_amplitude)
    buckets: dict[int, list[Event]] = {}
    kept: list[Event] = []
    r = cfg.merge_radius_um
    for e in order:
        b = e.sample // width
        clash = False
        for bb in (b - 1, b, b + 1):
            for k in buckets.get(bb, ()):
                if abs(e.sample - k.sample) <= ms:
                    if r <= 0 or float(np.linalg.norm(coords[e.channel] - coords[k.channel])) <= r:
                        clash = True
                        break
            if clash:
                break
        if not clash:
            kept.append(e)
            buckets.setdefault(b, []).append(e)
    return sorted(kept, key=lambda e: (e.sample, e.channel))


def gate_and_merge(cands: list[Event], scores: np.ndarray | None, cfg: D16, coords: np.ndarray) -> list[Event]:
    if cfg.two_stage:
        keep = [e for i, e in enumerate(cands)
                if e.normalized_amplitude >= cfg.keep_sigma or (scores is not None and scores[i] > cfg.clf_threshold)]
    else:
        keep = cands
    if cfg.base.merge == "nms":
        return fast_nms(keep, coords, cfg.base)
    return merge_nms(keep, coords, cfg.base)


def run16(voltages_uv: np.ndarray, cfg: D16, coordinates_um=None, filtered_cache=None,
          kernel: np.ndarray | None = None, model: Logistic | None = None) -> dict:
    fe = front_end(voltages_uv, cfg, coordinates_um, filtered_cache, kernel)
    cands = candidates(fe, cfg)
    scores = None
    if cfg.two_stage and model is not None:
        sub = [e for e in cands if e.normalized_amplitude < cfg.keep_sigma]
        s_sub = model.score(snippet_features(fe["det"], fe["bd"], fe["sd"], sub, gate_neighbours(fe, model)))
        scores = np.full(len(cands), -np.inf)
        j = 0
        for i, e in enumerate(cands):
            if e.normalized_amplitude < cfg.keep_sigma:
                scores[i] = s_sub[j]
                j += 1
    events = gate_and_merge(cands, scores, cfg, coords3(coordinates_um, fe["n_ch"]))
    return {"events": events, "candidates": cands, "scores": scores, "front": fe, "sigma": fe["sd"]}


__all__ = ["D16", "V2", "V21", "run16", "front_end", "candidates", "gate_and_merge", "build_kernel", "matched_score",
           "zca_matrix", "snippet_features", "fit_logistic", "Logistic", "MLPGate", "load_gate", "gate_neighbours", "nearest_neighbours", "filter_causal"]
