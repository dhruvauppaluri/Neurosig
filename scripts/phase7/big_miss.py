"""Why does the v2 detector miss sorter spikes whose trough is already >= 5 sigma?

For each such reference spike (best contact within 60 um), classify the outcome:
  matched              a v2 event within 1 ms and 60 um of the sorter's contact
  lost_to_other_spike  a per-contact candidate was on the sorter's contact, but the final event within 1 ms is
                       elsewhere: the global 0.5 ms merge kept a different (stronger) spike
  vetoed               a candidate was on the sorter's contact and no event survived within 1 ms (artifact veto)
  timing               an event within 1-5 ms and 60 um
  unseen_nearby        an event elsewhere within 1 ms, but no candidate on the sorter's contact
  no_candidate         nothing within 1 ms (refractory rule or peak search)
Descriptive; sessions E-H are locked, so nothing here may be used to tune on them.

    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase7/big_miss.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.detectors import run_detector
from scripts.phase5.metrics import window_metrics
from scripts.phase7.headroom_diag import FS, RADIUS_UM, SEARCH, V2, windows

MIN_SIGMA = 5.0
CATS = ["matched", "lost_to_other_spike", "vetoed", "timing", "unseen_nearby", "no_candidate"]
OUT = ROOT / "reports" / "phase7" / "big_miss.json"


def classify(w: dict) -> list[str]:
    run = run_detector(w["voltages_uv"], V2, w["coordinates_um"])
    ref, base, sigma = run["reference"], run["baseline"], run["sigma"]
    events, cands = run["events"], run["candidates"]
    pos = np.asarray(w["coordinates_um"])[:, :3]
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    rs = np.rint(w["sorter_times_s"] * FS).astype(np.int64)
    rc = np.asarray(w["sorter_local_channel"], dtype=int)
    n = ref.shape[0]
    m = window_metrics(events, w["sorter_times_s"], FS, w["duration_s"], 1.0, rc, w["coordinates_um"], RADIUS_UM)
    matched = np.zeros(len(rs), dtype=bool)
    matched[m["matched_ref_idx"]] = True
    es = np.array([e.sample for e in events], dtype=np.int64)
    ec = np.array([e.channel for e in events], dtype=int)
    cs = np.array([e.sample for e in cands], dtype=np.int64)
    cc = np.array([e.channel for e in cands], dtype=int)
    one_ms, five_ms = int(FS / 1000), int(5 * FS / 1000)
    out = []
    for i, (t, c) in enumerate(zip(rs, rc)):
        lo, hi = t - SEARCH, t + SEARCH + 1
        if lo < 0 or hi > n:
            continue
        near = np.flatnonzero(dist[c] <= RADIUS_UM)
        seg = (ref[lo:hi][:, near] - base[near]) / -sigma[near]
        if (-seg).max() < MIN_SIGMA:
            continue
        if matched[i]:
            out.append("matched")
            continue
        ev1 = np.abs(es - t) <= one_ms
        ev_near = ev1 & (dist[c, ec] <= RADIUS_UM) if len(es) else ev1
        cand_near = ((np.abs(cs - t) <= one_ms) & (dist[c, cc] <= RADIUS_UM)).any() if len(cs) else False
        if ev_near.any():
            out.append("matched")  # an event sits on the sorter's contact; counts as detected
        elif cand_near and ev1.any():
            out.append("lost_to_other_spike")   # seen on the right contact, then beaten in the global merge
        elif cand_near:
            out.append("vetoed")                # seen on the right contact, nothing survived the artifact veto
        elif ((np.abs(es - t) <= five_ms) & (dist[c, ec] <= RADIUS_UM)).any():
            out.append("timing")
        elif ev1.any():
            out.append("unseen_nearby")         # an event elsewhere, but no candidate on the sorter's contact
        else:
            out.append("no_candidate")
    return out


def main() -> None:
    by_session: dict[str, list[str]] = {}
    for w, spec in windows():
        by_session.setdefault(spec["session"], []).extend(classify(w))
    table = {}
    print(f"reference spikes with best-contact trough >= {MIN_SIGMA:.0f} sigma, outcome shares")
    print("session " + " ".join(f"{c:>14s}" for c in CATS) + "      n")
    for s in sorted(by_session):
        v = np.array(by_session[s])
        table[s] = {c: float((v == c).mean()) for c in CATS} | {"n": int(len(v))}
        print(f"{s:7s} " + " ".join(f"{table[s][c]:14.3f}" for c in CATS) + f" {len(v):6d}")
    OUT.write_text(json.dumps(table, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
