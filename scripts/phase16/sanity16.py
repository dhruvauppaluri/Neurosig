"""A4 (descriptive): do detector-v2.2's extra real detections look like spikes of nearby sorter units?

On the untouched select + locked windows (already evaluated; nothing is chosen here), events are split into
  shared   v2.2 events with a v2.1 event within 0.5 ms and 60 um
  new      v2.2 events with no such v2.1 event (what the second stage added)
  random   random times on the same contacts as the new events (noise control)
Each snippet (3 contacts: event contact + 2 nearest, [-12, +20) samples, filtered + median CAR) is correlated with
every sorter-unit template of that insertion whose peak contact is within 60 um (templates filtered by the same
front end, aligned at the trough). The score is the best Pearson correlation. Hybrid recall cannot see false
positives among real spikes the sorter omits; this checks whether the new events have spike shapes at all.

    .venv/bin/python scripts/phase16/sanity16.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.data import load_window, window_path
from scripts.phase5.detectors import common_reference, filter_causal
from scripts.phase7.hybrid import build_library, filtered_response, PAD_BEFORE
from scripts.phase16.detectors16 import (D16, SNIP_POST, SNIP_PRE, V2, Logistic, candidates, coords3, front_end,
                                         gate_and_merge, nearest_neighbours, snippet_features)
from scripts.phase16.split16 import windows

OUT = ROOT / "reports" / "phase16" / "sanity_new_events.json"
MODELS = ROOT / "reports" / "phase16" / "ts_models.json"
CFG = D16(two_stage=True, clf_threshold=1.0)


def unit_shapes(library, nb):
    out = []
    for u in library:
        ft = common_reference(filtered_response(u["template"], V2), "median")
        c = int(np.argmin(ft.min(axis=0)))
        p = int(np.argmin(ft[:, c]))
        if p - SNIP_PRE < 0 or p + SNIP_POST > ft.shape[0]:
            continue
        out.append({"contact": c, "shape": ft[p - SNIP_PRE:p + SNIP_POST]})
    return out


def best_corr(snip_full: np.ndarray, ch: int, units, nb, dist) -> float:
    chans = [ch, *nb[ch]]
    s = snip_full[:, chans].T.ravel()
    best = -1.0
    for u in units:
        if dist[ch, u["contact"]] > 60.0:
            continue
        t = u["shape"][:, chans].T.ravel()
        if s.std() == 0 or t.std() == 0:
            continue
        best = max(best, float(np.corrcoef(s, t)[0, 1]))
    return best


def one(args):
    path, spec, library, model_d = args
    w = load_window(path)
    model = Logistic.from_dict(model_d)
    v, coords = w["voltages_uv"], coords3(w["coordinates_um"], w["voltages_uv"].shape[1])
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    nb = nearest_neighbours(coords)
    filt = filter_causal(v, V2)
    ref = common_reference(filt, "median")
    units = unit_shapes(library, nb)
    fe21 = front_end(v, D16(), w["coordinates_um"], filt)
    e21 = gate_and_merge(candidates(fe21, D16()), None, D16(), coords)
    fe = front_end(v, CFG, w["coordinates_um"], filt)
    cands = candidates(fe, CFG)
    idx = [i for i, e in enumerate(cands) if e.normalized_amplitude < CFG.keep_sigma]
    sc = np.full(len(cands), -np.inf)
    if idx:
        sc[idx] = model.score(snippet_features(fe["det"], fe["bd"], fe["sd"], [cands[i] for i in idx], fe["neighbours"]))
    e22 = gate_and_merge(cands, sc, CFG, coords)
    s21 = np.array([e.sample for e in e21]); c21 = np.array([e.channel for e in e21])
    rng = np.random.default_rng(int(spec["t0_s"] * 1000))
    rows = {"shared": [], "new": [], "random": []}
    n = ref.shape[0]
    for e in e22:
        if e.sample - SNIP_PRE < 0 or e.sample + SNIP_POST > n:
            continue
        near = len(s21) and np.any((np.abs(s21 - e.sample) <= 15) & (dist[c21, e.channel] <= 60.0))
        kind = "shared" if near else "new"
        rows[kind].append(best_corr(ref[e.sample - SNIP_PRE:e.sample + SNIP_POST], e.channel, units, nb, dist))
        if kind == "new":
            t = int(rng.integers(SNIP_PRE, n - SNIP_POST))
            rows["random"].append(best_corr(ref[t - SNIP_PRE:t + SNIP_POST], e.channel, units, nb, dist))
    return {"session": spec["session"], **rows}


def main():
    model = json.loads(MODELS.read_text())["models"]["TS_w0"]
    jobs = []
    for split in ("select", "locked"):
        ws = windows(split)
        libs = {s: build_library(p[:8]) for s, p in {x["session"]: x["pid"] for x in ws}.items()}
        jobs += [(window_path(x["pid"], x["t0_s"], x["duration_s"]), x, libs[x["session"]], model) for x in ws]
    with ProcessPoolExecutor(max_workers=7) as ex:
        res = list(ex.map(one, jobs))
    summary = {}
    for kind in ("shared", "new", "random"):
        v = np.array([x for r in res for x in r[kind] if x > -1.0])
        summary[kind] = {"n": int(len(v)), "median_corr": float(np.median(v)) if len(v) else None,
                         "frac_ge_0.7": float((v >= 0.7).mean()) if len(v) else None,
                         "frac_ge_0.5": float((v >= 0.5).mean()) if len(v) else None}
    per = {}
    for s in sorted({r["session"] for r in res}):
        sub = [r for r in res if r["session"] == s]
        per[s] = {k: float(np.median([x for r in sub for x in r[k] if x > -1.0] or [np.nan])) for k in ("shared", "new", "random")}
    OUT.write_text(json.dumps({"config": "detector-v2.2 (TS_w0@1)", "windows": len(res), "summary": summary,
                               "median_by_session": per}, indent=1))
    for k, v in summary.items():
        print(f"{k:7s} n {v['n']:6d}  median r {v['median_corr']:.3f}  r>=0.5 {v['frac_ge_0.5']:.2f}  r>=0.7 {v['frac_ge_0.7']:.2f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
