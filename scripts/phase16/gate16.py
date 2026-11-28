"""Gate model study (dev only, leave-one-session-out): can a stronger model than the 96-weight logistic separate
injected 3-4 sigma spikes from non-spike candidates? Same labels as detector-v2.2's training (seed 202).

Feature sets
  s3     3 contacts x 32 samples (v2.2's features)
  s5     5 contacts (event + 4 nearest) x 32 samples
  s5l    5 contacts x 45 samples [-15, +30)
Models
  lr     L2 logistic (C 0.05), the v2.2 model
  mlp    1 hidden layer of 64, alpha 1e-3, early stopping
  cnn-ish is not tried here (no torch in this venv); the MLP bounds what a small nonlinear model adds.
Metric: held-out-session AUC, and recall of positives at the false-positive rate the v2.2 gate runs at.

    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/gate16.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.detect_spikes import Event
from scripts.phase5.data import load_window
from scripts.phase5.detectors import filter_causal
from scripts.phase7.hybrid import _match
from scripts.phase16.detectors16 import D16, V2, candidates, front_end, nearest_neighbours, coords3, fit_logistic
from scripts.phase16.hybrid16 import NEG_GAP, NEG_RADIUS_UM, RADIUS_UM, _distances, _hybrid, jobs_for, libraries
from scripts.phase16.split16 import rule

CFG = D16(two_stage=True)
OUT = ROOT / "reports" / "phase16" / "gate_study_dev.json"
SETS = {"s3": (2, 12, 20), "s5": (4, 12, 20), "s5l": (4, 15, 30)}


def feats(sig, b, s, events, nb, k, pre, post):
    n = sig.shape[0]
    out = np.zeros((len(events), (k + 1) * (pre + post)), dtype=np.float32)
    for i, e in enumerate(events):
        ch = [e.channel, *nb[e.channel][:k]]
        lo, hi = e.sample - pre, e.sample + post
        a, z = max(lo, 0), min(hi, n)
        snip = np.zeros((pre + post, k + 1))
        snip[a - lo:z - lo] = (sig[a:z][:, ch] - b[ch]) / s[ch]
        out[i] = snip.T.ravel()
    return out


def one(args):
    path, spec, lib, n_inj, seed = args
    w = load_window(path)
    hyb, truth = _hybrid(w, spec, lib, n_inj, seed)
    dist = _distances(w)
    fe = front_end(hyb, CFG, w["coordinates_um"], filter_causal(hyb, V2))
    nb = nearest_neighbours(coords3(w["coordinates_um"], hyb.shape[1]), k=4)
    sub = [e for e in candidates(fe, CFG) if e.normalized_amplitude < CFG.keep_sigma]
    ev_s = np.array([e.sample for e in sub], dtype=np.int64); ev_c = np.array([e.channel for e in sub], dtype=int)
    _, pos = _match(ev_s, ev_c, truth["sample"], truth["contact"], dist, RADIUS_UM)
    ref_s = np.rint(w["sorter_times_s"] * w["fs"]).astype(np.int64); ref_c = np.asarray(w["sorter_local_channel"], dtype=int)

    def near(ts, tc):
        if len(ts) == 0:
            return np.zeros(len(ev_s), dtype=bool)
        return ((np.abs(ev_s[:, None] - ts[None]) <= NEG_GAP) & (dist[np.ix_(ev_c, tc)] <= NEG_RADIUS_UM)).any(axis=1)

    keep = pos | (~near(truth["sample"], truth["contact"]) & ~near(ref_s, ref_c))
    evs = [e for e, k in zip(sub, keep) if k]
    return {"session": spec["session"], "y": pos[keep].astype(np.int8),
            **{name: feats(fe["det"], fe["bd"], fe["sd"], evs, nb, k, pre, post) for name, (k, pre, post) in SETS.items()}}


def main():
    from sklearn.metrics import roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    r = rule()
    libs = libraries("dev")
    jobs = [(p, s, lib, r["injections_per_window"], r["seeds"]["dev_classifier_training"]) for p, s, lib in jobs_for("dev", libs)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        data = list(ex.map(one, jobs))
    sessions = sorted({d["session"] for d in data})
    res = {}
    for fs in SETS:
        for model in ("lr", "mlp"):
            aucs, recs = {}, {}
            for held in sessions:
                tr = [d for d in data if d["session"] != held]; te = [d for d in data if d["session"] == held]
                Xtr = np.concatenate([d[fs] for d in tr]); ytr = np.concatenate([d["y"] for d in tr])
                Xte = np.concatenate([d[fs] for d in te]); yte = np.concatenate([d["y"] for d in te])
                if model == "lr":
                    m = fit_logistic(Xtr.astype(float), ytr.astype(float)); s = m.score(Xte.astype(float))
                else:
                    rng = np.random.default_rng(0)
                    neg = np.flatnonzero(ytr == 0); pos = np.flatnonzero(ytr == 1)
                    idx = np.r_[pos, rng.choice(neg, min(len(neg), 8 * len(pos)), replace=False)]
                    sc = StandardScaler().fit(Xtr[idx])
                    mm = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300,
                                       random_state=0).fit(sc.transform(Xtr[idx]), ytr[idx])
                    s = mm.predict_proba(sc.transform(Xte))[:, 1]
                aucs[held] = float(roc_auc_score(yte, s))
                fpr_target = 0.05   # recall at 5% of negatives accepted
                thr = np.quantile(s[yte == 0], 1 - fpr_target)
                recs[held] = float((s[yte == 1] > thr).mean())
            res[f"{fs}:{model}"] = {"auc_by_session": aucs, "auc_mean": float(np.mean(list(aucs.values()))),
                                   "recall_at_5pct_fp_mean": float(np.mean(list(recs.values()))), "recall_at_5pct_fp": recs}
            print(f"{fs:4s} {model:4s} AUC {res[f'{fs}:{model}']['auc_mean']:.3f}  recall@5%FP {res[f'{fs}:{model}']['recall_at_5pct_fp_mean']:.3f}  "
                  + " ".join(f"{k} {v:.2f}" for k, v in aucs.items()), flush=True)
    OUT.write_text(json.dumps({"note": "dev only, leave-one-session-out; labels as detector-v2.2 training", "results": res}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
