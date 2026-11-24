"""Single-use evaluation of detector-v2.1 vs v2 on the Phase 6 locked_final windows (E-H).

Rule: reports/phase7/locked_rule_v21.json (written before this run). Refuses to run twice.

    .venv/bin/python scripts/phase7/run_locked_v21.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.phase5.benchmark import compare, evaluate_window, summarize
from scripts.phase5.data import load_window, window_path
from scripts.phase6.manifests import specs
from scripts.phase7.confirm_merge import compare as hybrid_compare, gate
from scripts.phase7.freeze_detector_v21 import OUT as FROZEN, V2, V21, document
from scripts.phase7.hybrid import build_library, process_window

RULE = ROOT / "reports" / "phase7" / "locked_rule_v21.json"
OUT = ROOT / "reports" / "phase7" / "locked_v21.json"
P6 = ROOT / "reports" / "phase6" / "split_manifest_phase6.json"
SEED, N_INJ = 31, 100


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the locked evaluation of v2.1 is single use")
    assert json.loads(FROZEN.read_text()) == document(), "frozen v2.1 file does not match code"
    locked = specs("locked_final", "phase6")
    items = [(load_window(window_path(s["pid"], s["t0_s"], s["duration_s"])), s) for s in locked
             if window_path(s["pid"], s["t0_s"], s["duration_s"]).exists()]
    print(f"locked windows: {len(items)} of {len(locked)}", flush=True)

    # secondary: sorter-referenced metrics (Phase 6 protocol)
    res = {name: [evaluate_window(w, s, cfg, {}) for w, s in items] for name, cfg in (("v2", V2), ("v2.1", V21))}
    sorter = {"v2": summarize(res["v2"]), "v2.1": summarize(res["v2.1"])}
    sorter_cmp = {str(t): compare(res["v2"], res["v2.1"], t) for t in (0.5, 1.0, 2.0)}

    # primary: hybrid ground truth
    libs = {pid: build_library(pid[:8]) for pid in sorted({s["pid"] for _, s in items})}
    units = {s["session"]: len(libs[s["pid"]]) for _, s in items}
    jobs = [(window_path(s["pid"], s["t0_s"], s["duration_s"]), s, libs[s["pid"]], N_INJ, SEED, ["v2", "v2_nms_100um"])
            for _, s in items if libs[s["pid"]]]
    with ProcessPoolExecutor(max_workers=7) as ex:
        hres = list(ex.map(process_window, jobs))
    hyb = hybrid_compare(hres, "v2_nms_100um") if hres else None
    ok, why = gate(hyb, 1.35) if hyb else (False, ["no hybrid units"])

    out = {"rule_sha256": sha(RULE), "frozen_sha256": sha(FROZEN), "locked_manifest_sha256": sha(P6),
           "windows": len(items), "units_per_session": units, "hybrid": hyb, "passed": ok, "reasons": why,
           "sorter": {name: {t: {k: s["tol"][t]["channel_consistent"][k] for k in
                                 ("f1", "recall", "precision", "chance_f1", "false_detections_per_s", "f1_ci95")}
                             for t in ("0.5", "1.0", "2.0")} | {"per_session_f1_1ms": {k: v["1.0"]["channel_consistent"]["f1"]
                                                                                      for k, v in s["per_session"].items()}}
                      for name, s in sorter.items()},
           "sorter_v21_vs_v2": sorter_cmp}
    OUT.write_text(json.dumps(out, indent=1))

    print(f"units per session (hybrid templates): {units}")
    if hyb:
        sess = " ".join(f"{k} {v:+.3f}" for k, v in hyb["delta_by_session"].items())
        print(f"\nPRIMARY hybrid chance-corrected recall: v2 {hyb['reference_corrected_recall']:.3f} -> v2.1 {hyb['corrected_recall']:.3f}  "
              f"delta {hyb['delta']:+.3f} [{hyb['delta_ci95'][0]:+.3f}, {hyb['delta_ci95'][1]:+.3f}]  FD x{hyb['fd_ratio']:.2f}  | {sess}")
    print(f"LOCKED EVALUATION {'PASSED' if ok else 'FAILED: ' + '; '.join(why)}")
    print("\nsecondary, sorter channel-consistent (chance in brackets)")
    for t in ("0.5", "1.0", "2.0"):
        a, b, c = sorter["v2"]["tol"][t]["channel_consistent"], sorter["v2.1"]["tol"][t]["channel_consistent"], sorter_cmp[t]
        print(f"  {t} ms: F1 {a['f1']:.3f} -> {b['f1']:.3f} (chance {b['chance_f1']:.3f})  delta {c['delta_f1']:+.4f} "
              f"[{c['delta_f1_ci95'][0]:+.4f}, {c['delta_f1_ci95'][1]:+.4f}]  recall {a['recall']:.3f} -> {b['recall']:.3f}  "
              f"precision {a['precision']:.3f} -> {b['precision']:.3f}  FD/s x{c['fdr_ratio']:.2f}")
    print("  per session dF1 @1 ms: " + " ".join(f"{k} {v:+.3f}" for k, v in sorter_cmp["1.0"]["delta_f1_per_session"].items()))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
