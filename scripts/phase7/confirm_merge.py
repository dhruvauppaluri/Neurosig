"""Choose-then-confirm for the merge stage, under reports/phase7/merge_selection_rule.json.

    .venv/bin/python scripts/phase7/confirm_merge.py select    # calibration + selection, picks a candidate
    .venv/bin/python scripts/phase7/confirm_merge.py confirm   # heldout, single use, refuses to run twice
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.benchmark import evaluate_window, per_tol_windows
from scripts.phase5.data import load_window, manifest_windows, window_path
from scripts.phase5.metrics import paired_bootstrap_diff, pooled
from scripts.phase7.hybrid import CONFIGS, build_library, corrected, process_window

RULE = ROOT / "reports" / "phase7" / "merge_selection_rule.json"
SEL_OUT = ROOT / "reports" / "phase7" / "merge_selection.json"
CONF_OUT = ROOT / "reports" / "phase7" / "merge_confirmation.json"
N_BOOT = 2000


def run(splits: list[str], seed: int, n_inj: int, configs: list[str]) -> list[dict]:
    specs = [s for sp in splits for s in manifest_windows(sp)]
    libs = {pid: build_library(pid[:8]) for pid in sorted({s["pid"] for s in specs})}
    jobs = [(window_path(s["pid"], s["t0_s"], s["duration_s"]), s, libs[s["pid"]], n_inj, seed, configs)
            for s in specs if libs[s["pid"]]]
    with ProcessPoolExecutor(max_workers=7) as ex:
        return list(ex.map(process_window, jobs))


def _pool(results, idx, name):
    h = np.concatenate([results[i]["configs"][name]["hit60"] for i in idx])
    c = np.concatenate([results[i]["configs"][name]["control_hit60"] for i in idx])
    fd = sum(results[i]["configs"][name]["fd_per_s"] * results[i]["duration_s"] for i in idx)
    return corrected(h, c), fd


def compare(results: list[dict], cand: str, ref: str = "v2") -> dict:
    n = len(results)
    all_idx = np.arange(n)
    a, fa = _pool(results, all_idx, cand)
    b, fb = _pool(results, all_idx, ref)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        diffs.append(_pool(results, idx, cand)[0] - _pool(results, idx, ref)[0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    sessions = {}
    for s in sorted({r["session"] for r in results}):
        idx = [i for i, r in enumerate(results) if r["session"] == s]
        sessions[s] = _pool(results, idx, cand)[0] - _pool(results, idx, ref)[0]
    return {"candidate": cand, "corrected_recall": a, "reference_corrected_recall": b, "delta": a - b,
            "delta_ci95": [float(lo), float(hi)], "fd_ratio": fa / fb if fb else float("inf"),
            "delta_by_session": sessions}


def gate(c: dict, max_fd_ratio: float) -> tuple[bool, list[str]]:
    why = []
    if not c["delta_ci95"][0] > 0:
        why.append("delta CI includes 0")
    if c["fd_ratio"] > max_fd_ratio:
        why.append(f"false detections x{c['fd_ratio']:.2f}")
    worst = min(c["delta_by_session"].values())
    if worst < -0.02:
        why.append(f"a session drops {worst:+.3f}")
    return not why, why


def sorter_f1(splits: list[str], cand: str, ref: str = "v2") -> dict:
    """Secondary: sorter-referenced channel-consistent F1 at 1 ms, paired over windows."""
    out = {}
    for name in (ref, cand):
        rows = []
        for s in [s for sp in splits for s in manifest_windows(sp)]:
            w = load_window(window_path(s["pid"], s["t0_s"], s["duration_s"]))
            rows.append(evaluate_window(w, s, CONFIGS[name], {}))
        out[name] = per_tol_windows(rows, 1.0, "channel_consistent")
    d = paired_bootstrap_diff(out[cand], out[ref], "f1", seed=1)
    return {"ref_f1": pooled(out[ref])["f1"], "cand_f1": pooled(out[cand])["f1"],
            "ref_precision": pooled(out[ref])["precision"], "cand_precision": pooled(out[cand])["precision"],
            "ref_recall": pooled(out[ref])["recall"], "cand_recall": pooled(out[cand])["recall"],
            "delta_f1": d["diff"], "delta_f1_ci95": d["ci"]}


def show(c: dict, ok: bool, why: list[str]) -> None:
    sess = " ".join(f"{k} {v:+.3f}" for k, v in c["delta_by_session"].items())
    print(f"{c['candidate']:18s} recall {c['corrected_recall']:.3f} (v2 {c['reference_corrected_recall']:.3f})  "
          f"delta {c['delta']:+.3f} [{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}]  "
          f"FD x{c['fd_ratio']:.2f}  | {sess}  -> {'ELIGIBLE' if ok else 'no: ' + '; '.join(why)}")


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    rule = json.loads(RULE.read_text())
    if stage == "select":
        sel = rule["selection"]
        cands = rule["candidates"]
        res = run(["calibration", "selection"], sel["seed"], sel["injections_per_window"], ["v2", *cands])
        rows = []
        for cand in cands:
            c = compare(res, cand)
            ok, why = gate(c, 1.30)
            c["eligible"], c["reasons"] = ok, why
            rows.append(c)
            show(c, ok, why)
        eligible = [c for c in rows if c["eligible"]]
        chosen = max(eligible, key=lambda c: (round(c["delta"], 6), -c["fd_ratio"]))["candidate"] if eligible else None
        print(f"\nchosen: {chosen or 'none (keep v2)'}")
        SEL_OUT.write_text(json.dumps({"rule": str(RULE.name), "n_windows": len(res), "candidates": rows,
                                       "chosen": chosen}, indent=1))
    elif stage == "confirm":
        if CONF_OUT.exists():
            sys.exit(f"{CONF_OUT.name} exists: the confirmation is single use")
        chosen = json.loads(SEL_OUT.read_text())["chosen"]
        if not chosen:
            sys.exit("selection chose nothing; nothing to confirm")
        conf = rule["confirmation"]
        res = run(["heldout"], conf["seed"], conf["injections_per_window"], ["v2", chosen])
        c = compare(res, chosen)
        ok, why = gate(c, 1.35)
        show(c, ok, why)
        f1 = sorter_f1(["heldout"], chosen)
        print(f"sorter channel-consistent F1 @1 ms (not gating): v2 {f1['ref_f1']:.3f} -> {f1['cand_f1']:.3f}  "
              f"delta {f1['delta_f1']:+.4f} [{f1['delta_f1_ci95'][0]:+.4f}, {f1['delta_f1_ci95'][1]:+.4f}]  "
              f"recall {f1['ref_recall']:.3f} -> {f1['cand_recall']:.3f}, precision {f1['ref_precision']:.3f} -> {f1['cand_precision']:.3f}")
        print(f"\nCONFIRMATION {'PASSED' if ok else 'FAILED'}")
        CONF_OUT.write_text(json.dumps({"rule": str(RULE.name), "chosen": chosen, "n_windows": len(res),
                                        "hybrid": c, "passed": ok, "reasons": why, "sorter_f1": f1}, indent=1))
    else:
        sys.exit("usage: confirm_merge.py select|confirm")


if __name__ == "__main__":
    main()
