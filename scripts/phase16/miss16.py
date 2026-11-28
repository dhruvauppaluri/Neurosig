"""Where does detector-v2.2 still lose 3-5 sigma injected spikes? Descriptive, dev sessions only, eval seed.

Each injected spike (filtered trough 3-5 sigma) is followed through the v2.2 stages:
  no_candidate    no 3-sigma candidate within 1 ms and 60 um
  gated_out       a candidate existed but every matching one was below 4 sigma and rejected by the logistic gate
  suppressed      a kept candidate existed but NMS removed it (a stronger event within 0.5 ms and 100 um)
  wrong_place     no final event within 60 um, but one within 150 um and 1 ms
  detected        final event within 1 ms and 60 um
Uses the all-dev classifier (reports/phase16/ts_models.json), so 'gated_out' is slightly optimistic for dev.

    .venv/bin/python scripts/phase16/miss16.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.data import load_window
from scripts.phase5.detectors import filter_causal
from scripts.phase7.hybrid import _match
from scripts.phase16.detectors16 import D16, V2, Logistic, candidates, coords3, fast_nms, front_end, snippet_features
from scripts.phase16.hybrid16 import _distances, _hybrid, jobs_for, libraries
from scripts.phase16.split16 import rule

CFG = D16(two_stage=True, clf_threshold=1.0)
OUT = ROOT / "reports" / "phase16" / "miss_taxonomy_dev.json"


def hits(events, truth, dist, radius):
    if not events:
        return np.zeros(len(truth["sample"]), dtype=bool)
    s = np.array([e.sample for e in events], dtype=np.int64)
    c = np.array([e.channel for e in events], dtype=int)
    return _match(s, c, truth["sample"], truth["contact"], dist, radius)[0]


def one(args):
    path, spec, lib, n_inj, seed, model_d = args
    model = Logistic.from_dict(model_d)
    w = load_window(path)
    hyb, truth = _hybrid(w, spec, lib, n_inj, seed)
    dist = _distances(w)
    coords = coords3(w["coordinates_um"], hyb.shape[1])
    fe = front_end(hyb, CFG, w["coordinates_um"], filter_causal(hyb, V2))
    cands = candidates(fe, CFG)
    sub = [i for i, e in enumerate(cands) if e.normalized_amplitude < CFG.keep_sigma]
    sc = np.full(len(cands), np.inf)
    if sub:
        sc[sub] = model.score(snippet_features(fe["det"], fe["bd"], fe["sd"], [cands[i] for i in sub], fe["neighbours"]))
    kept = [e for i, e in enumerate(cands) if sc[i] > CFG.clf_threshold]
    final = fast_nms(kept, coords, CFG.base)
    h_c, h_k, h_f = hits(cands, truth, dist, 60.0), hits(kept, truth, dist, 60.0), hits(final, truth, dist, 60.0)
    h_f150 = hits(final, truth, dist, 150.0)
    # trough depth actually seen at the truth contact (sigma units), within +-0.5 ms of the truth time
    x, b, s = fe["det"], fe["bd"], fe["sd"]
    seen = np.array([float((b[c] - x[max(0, t - 15):t + 16, c].min()) / s[c]) for t, c in zip(truth["sample"], truth["contact"])])
    stage = np.where(h_f, "detected", np.where(h_f150, "wrong_place", np.where(h_k, "suppressed",
                     np.where(h_c, "gated_out", "no_candidate"))))
    return {"session": spec["session"], "amp": truth["amp"], "stage": stage, "seen": seen}


def main():
    r = rule()
    libs = libraries("dev")
    model = json.loads((ROOT / "reports/phase16/ts_models.json").read_text())["models"]["TS_w0"]
    jobs = [(p, s, lib, r["injections_per_window"], r["seeds"]["dev_eval"], model) for p, s, lib in jobs_for("dev", libs)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(one, jobs))
    amp = np.concatenate([x["amp"] for x in res]); st = np.concatenate([x["stage"] for x in res])
    seen = np.concatenate([x["seen"] for x in res])
    out = {"note": __doc__.split("\n\n")[0], "bins": {}}
    names = ["detected", "wrong_place", "suppressed", "gated_out", "no_candidate"]
    for lo, hi in ((3, 4), (4, 5), (5, 7)):
        m = (amp >= lo) & (amp < hi)
        e = {n: float((st[m] == n).mean()) for n in names}
        nc = m & (st == "no_candidate")
        e["no_candidate_seen_sigma_median"] = float(np.median(seen[nc])) if nc.any() else None
        e["no_candidate_seen_below_3"] = float((seen[nc] < 3).mean()) if nc.any() else None
        e["n"] = int(m.sum())
        out["bins"][f"{lo}-{hi}"] = e
        print(f"{lo}-{hi} sigma (n {e['n']}): " + "  ".join(f"{n} {e[n]:.2f}" for n in names)
              + f"  | no-candidate: seen median {e['no_candidate_seen_sigma_median']:.2f} sigma, "
              f"{100 * e['no_candidate_seen_below_3']:.0f}% below 3")
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
