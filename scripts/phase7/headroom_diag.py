"""Phase 7 diagnosis: how much detection headroom is there below the 4-sigma threshold?

Two analyses, both against the (imperfect) IBL sorter reference, using the frozen v2 detector
(200-4500 Hz, median CAR, 4 sigma) as the operating point to beat.

A. Per-session profile (sessions A-H, descriptive only): reference-spike amplitude distribution,
   spike width, burstiness and v2 recall per amplitude bin. This looks at the locked sessions E-H
   descriptively because the Phase 6 report asked for a session-F investigation. Nothing is fitted on
   E-H, and any detector change motivated by it cannot be re-evaluated on E-H.

B. Headroom (sessions A-D only, leave-one-session-out): candidates at 3 sigma are labelled positive when
   a sorter spike sits within 1.5 ms and 100 um, negative otherwise. Models score each candidate from its
   waveform snippet: amplitude only, matched filter, and logistic regression on 1 or 3 contacts. We then
   report the recall they would reach at the same number of unmatched detections per second as the
   4-sigma rule. Negatives include real spikes the sorter omits, so this understates a classifier's
   true precision; it is a headroom estimate, not a deployable result.

    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase7/headroom_diag.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.phase5.data import load_window, manifest_windows, window_path
from scripts.phase5.detectors import P5Config, detect_channel_events, run_detector
from scripts.phase5.metrics import window_metrics

V2 = P5Config(highpass_hz=200.0, lowpass_hz=4500.0)
FS = 30_000.0
RADIUS_UM = 60.0          # same radius as the channel-consistent metric
NEG_EXCLUDE_UM = 100.0    # a candidate near a sorter spike is not a clean negative
NEG_EXCLUDE_S = 0.0015
PRE, POST = 12, 20        # snippet = samples [t-12, t+20)
SEARCH = 15               # 0.5 ms trough search around the reference time
BINS = [(3, 4), (4, 5), (5, 7), (7, 1e9)]
OUT = ROOT / "reports" / "phase7" / "headroom_diag.json"
P6 = ROOT / "reports" / "phase6" / "split_manifest_phase6.json"


def windows() -> list[tuple[dict, dict]]:
    specs = []
    for split in ("calibration", "selection", "heldout", "seen"):
        specs += manifest_windows(split)
    if P6.exists():
        specs += [w for w in json.loads(P6.read_text())["windows"] if w["split"] == "locked_final"]
    items = []
    for s in specs:
        p = window_path(s["pid"], s["t0_s"], s["duration_s"])
        if not p.exists():
            print("missing", p.name, file=sys.stderr)
            continue
        w = load_window(p)
        if w["sync_version"] >= 3:
            items.append((w, s))
    return items


def neighbours(coords: np.ndarray) -> np.ndarray:
    pos = np.asarray(coords)[:, :3]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, :2]


def bin_index(a: np.ndarray) -> np.ndarray:
    out = np.full(a.shape, -1, dtype=int)
    for i, (lo, hi) in enumerate(BINS):
        out[(a >= lo) & (a < hi)] = i
    return out


def trough_width(trace: np.ndarray, peak: int, base: float) -> int:
    level = base - 0.5 * (base - trace[peak])
    lo = hi = peak
    while lo > 0 and trace[lo - 1] < level:
        lo -= 1
    while hi < len(trace) - 1 and trace[hi + 1] < level:
        hi += 1
    return hi - lo + 1


def analyse(w: dict, spec: dict) -> dict:
    run = run_detector(w["voltages_uv"], V2, w["coordinates_um"])
    ref, base, sigma, events = run["reference"], run["baseline"], run["sigma"], run["events"]
    n = ref.shape[0]
    pos = np.asarray(w["coordinates_um"])[:, :3]
    nbr = neighbours(w["coordinates_um"])
    rs = np.rint(w["sorter_times_s"] * FS).astype(np.int64)
    rc = np.asarray(w["sorter_local_channel"], dtype=int)
    dur = w["duration_s"]

    # v2 channel-consistent matches at 1 ms
    m = window_metrics(events, w["sorter_times_s"], FS, dur, 1.0, rc, w["coordinates_um"], RADIUS_UM)
    matched = np.zeros(len(rs), dtype=bool)
    matched[m["matched_ref_idx"]] = True

    # best trough among contacts within 60 um of the sorter's peak contact
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    near = [np.flatnonzero(dist[c] <= RADIUS_UM) for c in range(len(pos))]
    amp = np.zeros(len(rs))
    best_ch = np.zeros(len(rs), dtype=int)
    best_t = np.zeros(len(rs), dtype=np.int64)
    width = np.zeros(len(rs))
    valid = np.zeros(len(rs), dtype=bool)
    for i, (t, c) in enumerate(zip(rs, rc)):
        lo, hi = t - SEARCH, t + SEARCH + 1
        if lo < PRE or hi + POST > n:
            continue
        valid[i] = True
        seg = ref[lo:hi][:, near[c]]
        k = np.unravel_index(np.argmin((seg - base[near[c]]) / sigma[near[c]]), seg.shape)
        ch = int(near[c][k[1]])
        tt = int(lo + k[0])
        best_ch[i], best_t[i] = ch, tt
        amp[i] = (base[ch] - ref[tt, ch]) / sigma[ch]
        width[i] = trough_width(ref[:, ch], tt, base[ch])

    # burstiness: reference spike within 1 ms of another on the same contact
    same_ch_gap = np.full(len(rs), np.inf)
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        order = idx[np.argsort(rs[idx])]
        gaps = np.diff(rs[order])
        same_ch_gap[order[1:]] = gaps
        same_ch_gap[order[:-1]] = np.minimum(same_ch_gap[order[:-1]], gaps)

    # 3-sigma candidates, labelled by proximity to sorter spikes
    cands = detect_channel_events(ref, base, sigma, V2.replace(threshold_sigma=3.0))
    cs = np.array([e.sample for e in cands], dtype=np.int64)
    cc = np.array([e.channel for e in cands], dtype=int)
    ca = np.array([e.normalized_amplitude for e in cands])
    ok = (cs >= PRE) & (cs + POST <= n)
    cs, cc, ca = cs[ok], cc[ok], ca[ok]
    tol = int(round(NEG_EXCLUDE_S * FS))
    is_neg = np.ones(len(cs), dtype=bool)
    if len(rs):
        order = np.argsort(rs)
        rs_sorted = rs[order]
        for j, (t, ch) in enumerate(zip(cs, cc)):
            a = np.searchsorted(rs_sorted, t - tol)
            b = np.searchsorted(rs_sorted, t + tol, side="right")
            for r in order[a:b]:
                if np.linalg.norm(pos[rc[r], :3] - pos[ch]) <= NEG_EXCLUDE_UM:
                    is_neg[j] = False
                    break

    def snippets(t, ch):
        x1 = np.stack([(ref[a - PRE:a + POST, c] - base[c]) / sigma[c] for a, c in zip(t, ch)]) if len(t) else np.zeros((0, PRE + POST))
        x3 = np.stack([np.concatenate([(ref[a - PRE:a + POST, k] - base[k]) / sigma[k] for k in (c, *nbr[c])])
                       for a, c in zip(t, ch)]) if len(t) else np.zeros((0, 3 * (PRE + POST)))
        return x1, x3

    pmask = valid & (amp >= 3.0)
    p1, p3 = snippets(best_t[pmask], best_ch[pmask])
    nmask = is_neg
    n1, n3 = snippets(cs[nmask], cc[nmask])
    return {
        "session": spec["session"], "split": spec["split"], "duration_s": dur,
        "n_ref": int(len(rs)), "n_ref_valid": int(valid.sum()),
        "sigma_median_uv": float(np.median(sigma)),
        "ref_amp": amp[valid], "ref_matched": matched[valid], "ref_width": width[valid],
        "ref_burst": (same_ch_gap[valid] < 30), "ref_clusters": np.asarray(w["sorter_clusters"])[valid],
        "pos_amp": amp[pmask], "pos_1": p1, "pos_3": p3,
        "neg_amp": ca[nmask], "neg_1": n1, "neg_3": n3,
    }


def session_profile(rows: list[dict]) -> dict:
    out = {}
    for s in sorted({r["session"] for r in rows}):
        sub = [r for r in rows if r["session"] == s]
        amp = np.concatenate([r["ref_amp"] for r in sub])
        hit = np.concatenate([r["ref_matched"] for r in sub])
        wid = np.concatenate([r["ref_width"] for r in sub])
        bur = np.concatenate([r["ref_burst"] for r in sub])
        dur = sum(r["duration_s"] for r in sub)
        prof = {
            "windows": len(sub), "ref_spikes_per_s": float(sum(r["n_ref_valid"] for r in sub) / dur),
            "n_clusters_per_window": float(np.mean([len(np.unique(r["ref_clusters"])) for r in sub])),
            "sigma_uv_median": float(np.median([r["sigma_median_uv"] for r in sub])),
            "median_trough_sigma": float(np.median(amp)), "median_width_samples": float(np.median(wid)),
            "burst_fraction_1ms": float(bur.mean()), "overall_recall_v2": float(hit.mean()),
            "share_below_3sigma": float((amp < 3).mean()),
        }
        for i, (lo, hi) in enumerate(BINS):
            sel = bin_index(amp) == i
            prof[f"share_{lo}-{hi if hi < 1e8 else 'inf'}"] = float(sel.mean())
            prof[f"recall_{lo}-{hi if hi < 1e8 else 'inf'}"] = float(hit[sel].mean()) if sel.any() else None
        out[s] = prof
    return out


def fit_scores(train, test, key: str) -> dict:
    """Return test scores of the amplitude, matched-filter and logistic models."""
    x_tr = np.concatenate([train["pos_" + key], train["neg_" + key]])
    y_tr = np.concatenate([np.ones(len(train["pos_" + key])), np.zeros(len(train["neg_" + key]))])
    x_te = np.concatenate([test["pos_" + key], test["neg_" + key]])
    template = train["pos_" + key].mean(axis=0)
    template /= np.linalg.norm(template) + 1e-12
    sc = StandardScaler().fit(x_tr)
    lr = LogisticRegression(C=0.05, max_iter=400).fit(sc.transform(x_tr), y_tr)
    return {"matched_filter": x_te @ template, "logistic": lr.decision_function(sc.transform(x_te))}


def pool(rows: list[dict], sessions: set[str]) -> dict:
    sub = [r for r in rows if r["session"] in sessions]
    cat = lambda k: np.concatenate([r[k] for r in sub]) if sub else np.zeros(0)
    return {"pos_amp": cat("pos_amp"), "neg_amp": cat("neg_amp"),
            **{f"{p}_{k}": np.concatenate([r[f"{p}_{k}"] for r in sub]) for p in ("pos", "neg") for k in ("1", "3")},
            "duration_s": sum(r["duration_s"] for r in sub)}


def headroom(rows: list[dict], dev_sessions: list[str]) -> dict:
    results = {}
    for held in dev_sessions:
        train = pool(rows, set(dev_sessions) - {held})
        test = pool(rows, {held})
        npos, nneg = len(test["pos_amp"]), len(test["neg_amp"])
        amp_all = np.concatenate([test["pos_amp"], test["neg_amp"]])
        y = np.concatenate([np.ones(npos), np.zeros(nneg)])
        bi = bin_index(amp_all)
        base_neg = int((test["neg_amp"] >= 4).sum())           # unmatched detections of the 4-sigma rule
        base_rec = float((test["pos_amp"] >= 4).mean())
        entry = {"n_pos_ge3sigma": npos, "n_neg_ge3sigma": nneg, "duration_s": test["duration_s"],
                 "fourSigma_recall_of_ge3sigma_refs": base_rec, "fourSigma_unmatched_per_s": base_neg / test["duration_s"],
                 "auc_by_bin": {}, "models": {}}
        scores_by_model = {"amplitude": {"all": amp_all}}
        for key, tag in (("1", "1ch"), ("3", "3ch")):
            for name, s in fit_scores(train, test, key).items():
                scores_by_model[f"{name}_{tag}"] = {"all": s}
        for model, d in scores_by_model.items():
            s = d["all"]
            per_bin = {}
            for i, (lo, hi) in enumerate(BINS):
                sel = bi == i
                if sel.any() and len(np.unique(y[sel])) == 2:
                    per_bin[f"{lo}-{hi if hi < 1e8 else 'inf'}"] = float(roc_auc_score(y[sel], s[sel]))
            entry["auc_by_bin"][model] = per_bin
            # recall at the same number of unmatched detections as the 4-sigma rule
            neg_scores = s[y == 0]
            pos_scores = s[y == 1]
            thr = np.sort(neg_scores)[::-1][min(base_neg, len(neg_scores)) - 1] if base_neg > 0 else np.inf
            r_same_fp = float((pos_scores > thr).mean())
            # unmatched detections at the same recall as the 4-sigma rule
            thr2 = np.quantile(pos_scores, 1 - base_rec)
            fp_same_recall = int((neg_scores >= thr2).sum())
            entry["models"][model] = {"recall_at_same_unmatched": r_same_fp,
                                      "unmatched_at_same_recall_per_s": fp_same_recall / test["duration_s"]}
        results[held] = entry
    return results


def main() -> None:
    items = windows()
    print(f"{len(items)} windows", flush=True)
    rows = []
    for i, (w, spec) in enumerate(items):
        rows.append(analyse(w, spec))
        if (i + 1) % 20 == 0:
            print(f"  analysed {i + 1}/{len(items)}", flush=True)
    profile = session_profile(rows)
    dev = ["A", "B", "C", "D"]
    hr = headroom(rows, [s for s in dev if any(r["session"] == s for r in rows)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"session_profile": profile, "headroom_loso_ABCD": hr}, indent=1))

    cols = ["windows", "ref_spikes_per_s", "sigma_uv_median", "median_trough_sigma", "median_width_samples",
            "burst_fraction_1ms", "overall_recall_v2", "share_below_3sigma"]
    print("\n== A. session profile (v2 detector; E-H descriptive only)")
    print("session " + " ".join(f"{c[:14]:>14s}" for c in cols))
    for s, p in profile.items():
        print(f"{s:7s} " + " ".join(f"{p[c]:14.3f}" for c in cols))
    print("\nrecall of v2 by reference-trough amplitude (sigma bin)")
    keys = [k for k in next(iter(profile.values())) if k.startswith("recall_")]
    print("session " + " ".join(f"{k[7:]:>9s}" for k in keys) + "   | share of refs: " + " ".join(k[6:] for k in keys))
    for s, p in profile.items():
        sh = [p["share_" + k[7:]] for k in keys]
        print(f"{s:7s} " + " ".join(f"{(p[k] if p[k] is not None else float('nan')):9.3f}" for k in keys)
              + "   | " + " ".join(f"{x:.2f}" for x in sh))

    print("\n== B. headroom, leave-one-session-out on A-D (positives/negatives are >=3 sigma candidates)")
    for held, e in hr.items():
        print(f"\nheld-out {held}: {e['n_pos_ge3sigma']} sorter-matched, {e['n_neg_ge3sigma']} unmatched candidates; "
              f"4-sigma rule keeps {e['fourSigma_recall_of_ge3sigma_refs']:.3f} of the matched ones at "
              f"{e['fourSigma_unmatched_per_s']:.0f} unmatched/s")
        print(f"  {'model':20s} {'AUC 3-4':>8s} {'AUC 4-5':>8s} {'recall@same-FP':>15s} {'unmatched/s@same-recall':>24s}")
        for model, mm in e["models"].items():
            a = e["auc_by_bin"][model]
            print(f"  {model:20s} {a.get('3-4', float('nan')):8.3f} {a.get('4-5', float('nan')):8.3f} "
                  f"{mm['recall_at_same_unmatched']:15.3f} {mm['unmatched_at_same_recall_per_s']:24.1f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
