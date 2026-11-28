"""Phase 17 step 0: draw the mouse split from public metadata only (no neural data opened), then write the rule.

Sources (copied to data/phase17/meta, fetched 2026-11-28):
  sessions.csv            Allen Visual Coding Neuropixels session table (58: 32 brain_observatory_1.1 + 26 functional_connectivity)
  ecephys_sessions.csv    Allen Visual Behavior Neuropixels session table (153 sessions, 81 mice)
Usage: split17.py   -> writes reports/phase17/scale_rule.json (refuses if it exists; the split is never redrawn)
"""
import csv, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data/phase17/meta"
RULE = ROOT / "reports/phase17/scale_rule.json"
SEED = 20271128


def main():
    if RULE.exists():
        raise SystemExit("rule exists; split never redrawn")
    vc = list(csv.DictReader(open(META / "sessions.csv")))
    vb = list(csv.DictReader(open(META / "ecephys_sessions.csv")))
    bo = sorted(r["id"] for r in vc if r["session_type"] == "brain_observatory_1.1")
    fc = sorted(r["id"] for r in vc if r["session_type"] == "functional_connectivity")
    bad = {r["ecephys_session_id"] for r in vb if r["abnormal_activity"] not in ("", "[]")}
    by_mouse = {}
    for r in vb:
        by_mouse.setdefault(r["mouse_id"], []).append(r)
    clean2 = sorted(m for m, rs in by_mouse.items() if len(rs) == 2 and not any(r["ecephys_session_id"] in bad for r in rs))
    rng = np.random.default_rng(SEED)
    fc_order = [fc[i] for i in rng.permutation(len(fc))]
    vb_order = [clean2[i] for i in rng.permutation(len(clean2))]
    rest_vb = sorted(set(by_mouse) - set(clean2))
    rule = {
        "phase": 17, "name": "scaled cross-mouse decoder", "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "split drawn from metadata only, before any FC or VBN neural data was opened",
        "seed": SEED,
        "sources": {"bo11": "DANDI 000021 (cached data/phase14)", "fc": "s3 allen-brain-observatory visual-coding-neuropixels/ecephys-cache",
                    "vbn": "s3 visual-behavior-neuropixels-data behavior_ecephys_sessions"},
        "excluded_sessions_abnormal_activity": sorted(bad),
        "split": {
            "bo11_pretrain": bo,
            "fc_order": fc_order, "vbn_order": vb_order, "vbn_pretrain_only": rest_vb,
            "assignment": ("FC: walk fc_order, the first 6 eligible sessions are LOCKED, the next 4 eligible are DEV, the rest PRETRAIN. "
                           "VBN: walk vbn_order (mice with 2 sessions, none with abnormal_activity), the first 16 eligible mice are LOCKED, "
                           "the next 8 eligible are DEV, the rest PRETRAIN; vbn_pretrain_only mice (1 session or abnormal) are PRETRAIN, "
                           "minus abnormal_activity sessions. Eligible = >= 20 good units in VIS areas in each session used, checked on the "
                           "units table only."),
            "good_unit": "quality == good (or default Allen filters: isi_violations < 0.5, amplitude_cutoff < 0.1, presence_ratio > 0.9)",
        },
        "locked_use": {},
        "amendments": [],
    }
    RULE.parent.mkdir(parents=True, exist_ok=True)
    RULE.write_text(json.dumps(rule, indent=1) + "\n")
    print("FC", len(fc), "VBN mice", len(by_mouse), "clean 2-session", len(clean2), "abnormal sessions", len(bad))


if __name__ == "__main__":
    main()
