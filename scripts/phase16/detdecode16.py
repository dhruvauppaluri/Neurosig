"""Detector-limited decoding (semi-synthetic), rule ``reports/phase16/detdecode_rule.json``.

Real Allen sorted-unit counts are degraded by each detector's measured hybrid recall-vs-amplitude curve and
false-detection rate, then decoded either per unit (sorting kept) or per channel (threshold-crossing counts).

    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/detdecode16.py [--sigma 7.3] [--mice N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import signal

from edge.phase13 import decode as D
from scripts.filter_iir import IirConfig, design_sos

RULE = ROOT / "reports" / "phase16" / "detdecode_rule.json"
LOCKED = ROOT / "reports" / "phase16" / "locked_detect.json"
OUTDIR = ROOT / "reports" / "phase16" / "detdecode"
EDGES = [2.5, 3.0, 4.0, 5.0, 7.0, 12.0]
NB = 5      # 50 ms bins from 10 x 5 ms


def labels(d):
    T = {}
    o = d["dg_orientation"]; T["DG_orientation8"] = ("dg", np.isfinite(o), np.nan_to_num(o).round().astype(int))
    sf = d["sg_spatial_frequency"]; T["SG_sf5"] = ("sg", np.isfinite(sf), np.round(np.nan_to_num(sf) * 100).astype(int))
    fr = d["ns_frame"]; T["NS_image118"] = ("ns", np.isfinite(fr) & (fr >= 0), np.nan_to_num(fr, nan=-1).astype(int))
    return T


def curves() -> dict:
    lk = json.loads(LOCKED.read_text())
    fd = {"v21": lk["reference"]["fd_per_s"], "v22": lk["candidate"]["fd_per_s"]}
    rec = {"v21": lk["reference"]["corrected_by_bin"], "v22": lk["candidate"]["corrected_by_bin"]}
    return {"fd": fd, "rec": {k: [max(0.0, x) for x in v] for k, v in rec.items()}}


def recall_of(a: np.ndarray, rec: list[float]) -> np.ndarray:
    r = np.zeros_like(a)
    for i in range(len(EDGES) - 1):
        r[(a >= EDGES[i]) & (a < EDGES[i + 1])] = rec[i]
    r[a >= EDGES[-1]] = rec[-1]
    return r


def unit_amplitudes(d, sigma_uv: float) -> np.ndarray:
    sos = design_sos(IirConfig(sample_rate_hz=30_000.0, highpass_hz=200.0, lowpass_hz=4500.0))
    out = np.zeros(len(d["unit_id"]))
    for i, w in enumerate(d["wave"]):
        c = int(np.argmin(w.min(axis=0)))
        x = w[:, c] - np.median(w[:8, c])
        pad = np.concatenate([np.zeros(40), x, np.zeros(120)])
        out[i] = -signal.sosfilt(sos, pad).min() / sigma_uv
    return out


def unit_recall(amp: np.ndarray, rec: list[float], rng) -> np.ndarray:
    z = rng.lognormal(0.0, 0.2, size=(len(amp), 400))
    return recall_of(amp[:, None] * z, rec).mean(axis=1)


def channel_index(d) -> np.ndarray:
    keys = list(zip(d["unit_probe"].tolist(), d["unit_vpos"].tolist(), d["unit_hpos"].tolist()))
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([uniq[k] for k in keys])


def representations(C: np.ndarray, r_u: dict, ch: np.ndarray, fd: dict, rng) -> dict:
    """C: [trials, units, 50] uint8 counts of 5 ms bins."""
    n_ch = ch.max() + 1
    pool = np.zeros((C.shape[1], n_ch), dtype=np.float32)
    pool[np.arange(C.shape[1]), ch] = 1.0
    bin10 = lambda X: X.reshape(X.shape[0], X.shape[1], NB, -1).sum(3)
    R = {"sorted": bin10(C.astype(np.float32))}
    thin = {}
    for k in ("v21", "v22"):
        thin[k] = rng.binomial(C, r_u[k][None, :, None]).astype(np.float32)
        R[f"sorted_{k}"] = bin10(thin[k])
    to_ch = lambda X: np.einsum("tub,uc->tcb", X, pool)
    R["chan"] = to_ch(R["sorted"])
    for k in ("v21", "v22"):
        lam = fd[k] / 32.0 * 0.050           # per channel per 50 ms bin
        R[f"chan_{k}"] = to_ch(R[f"sorted_{k}"]) + rng.poisson(lam, size=(C.shape[0], n_ch, NB)).astype(np.float32)
    return {k: v.reshape(v.shape[0], -1) for k, v in R.items()}


def run_mouse(args) -> dict:
    sess, sigma_uv, seed, fd_scale = args
    d = np.load(ROOT / "data" / "phase14" / f"allen_{sess}.npz", allow_pickle=True)
    rng = np.random.default_rng([seed, int(sess)])
    cv = curves()
    cv["fd"] = {k: v * fd_scale for k, v in cv["fd"].items()}
    amp = unit_amplitudes(d, sigma_uv)
    r_u = {k: unit_recall(amp, cv["rec"][k], rng) for k in ("v21", "v22")}
    ch = channel_index(d)
    out = {"mouse": sess, "n_units": int(len(amp)), "n_channels": int(ch.max() + 1),
           "amp_sigma_pct": np.percentile(amp, [5, 25, 50, 75, 95]).round(2).tolist(),
           "unit_recall_mean": {k: float(v.mean()) for k, v in r_u.items()},
           "spikes_kept_fraction": {}, "tasks": {}}
    for t, (key, m, y) in labels(d).items():
        C = d[f"{key}_counts"]
        ii = np.flatnonzero(m); yy = y[ii]
        R = representations(C[ii], r_u, ch, cv["fd"], rng)
        if t == "DG_orientation8":
            tot = C[ii].sum()
            out["spikes_kept_fraction"] = {k: float(R[f"sorted_{k}"].sum() / tot) for k in ("v21", "v22")}
        folds = D.blocked_folds(len(ii))
        res, preds = {}, {}
        for r, X in R.items():
            p, P, cls = D.oof_classify(X, yy, folds, "lr", seed=seed)
            met = D.clf_metrics(yy, p, P, cls)
            res[r] = {"balanced_accuracy": met["balanced_accuracy"], "accuracy": met["accuracy"]}
            preds[r] = p
        res["chance"] = 1.0 / len(np.unique(yy))
        out["tasks"][t] = res
        print(sess, t, {k: round(v["balanced_accuracy"], 3) for k, v in res.items() if isinstance(v, dict)}, flush=True)
    return out


def summarize(rows) -> dict:
    s = {}
    comps = {"v22_vs_v21_sorted": ("sorted_v22", "sorted_v21"), "v22_vs_v21_chan": ("chan_v22", "chan_v21"),
             "sorting_value_oracle": ("sorted", "chan"), "sorting_value_v22": ("sorted_v22", "chan_v22"),
             "detection_loss_sorted_v22": ("sorted_v22", "sorted"), "detection_loss_chan_v22": ("chan_v22", "chan")}
    for t in rows[0]["tasks"]:
        e = {"mean_balanced_accuracy": {r: float(np.mean([x["tasks"][t][r]["balanced_accuracy"] for x in rows]))
                                        for r in rows[0]["tasks"][t] if r != "chance"},
             "chance": rows[0]["tasks"][t]["chance"], "paired": {}}
        for name, (a, b) in comps.items():
            diff = np.array([x["tasks"][t][a]["balanced_accuracy"] - x["tasks"][t][b]["balanced_accuracy"] for x in rows])
            rng = np.random.default_rng(0)
            boot = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
            e["paired"][name] = {"mean": float(diff.mean()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                                 "n_positive": int((diff > 0).sum()), "n": len(diff)}
        s[t] = e
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=7.3)
    ap.add_argument("--mice", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fd-scale", type=float, default=1.0,
                    help="post-hoc diagnostic: scale the false-event rate (rule value 1.0)")
    a = ap.parse_args()
    rule = json.loads(RULE.read_text())
    mice = rule["mice"][:a.mice]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(run_mouse, [(m, a.sigma, rule["seed"], a.fd_scale) for m in mice]))
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / (f"detdecode_sigma{a.sigma:g}.json" if a.fd_scale == 1.0 else f"detdecode_sigma{a.sigma:g}_fd{a.fd_scale:g}.json")
    summ = summarize(rows)
    out.write_text(json.dumps({"rule": RULE.name, "sigma_uv": a.sigma, "fd_scale": a.fd_scale, "seconds": time.time() - t0, "mice": rows,
                               "summary": summ}, indent=1))
    for t, e in summ.items():
        print(f"\n{t} (chance {e['chance']:.3f}): " + "  ".join(f"{r} {v:.3f}" for r, v in e["mean_balanced_accuracy"].items()))
        for n, p in e["paired"].items():
            print(f"   {n:28s} {p['mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] {p['n_positive']}/{p['n']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
