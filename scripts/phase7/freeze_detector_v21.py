"""Write (once) or verify reports/phase7/detector-v2.1.json, the frozen v2 + 100 um spatial-merge detector.

    .venv/bin/python scripts/phase7/freeze_detector_v21.py          # verify
    .venv/bin/python scripts/phase7/freeze_detector_v21.py --write  # first write only
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.phase5.detectors import BASELINE
from scripts.phase7.hybrid import CONFIGS

V2 = BASELINE.replace(highpass_hz=200.0, lowpass_hz=4500.0)
V21 = V2.replace(merge="nms", merge_radius_um=100.0)
OUT = ROOT / "reports" / "phase7" / "detector-v2.1.json"
EVIDENCE = ["reports/phase7/merge_selection_rule.json", "reports/phase7/merge_selection.json",
            "reports/phase7/merge_confirmation.json", "reports/phase7/hybrid_v2.json"]


def sha(p: str) -> str:
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def document() -> dict:
    assert CONFIGS["v2_nms_100um"].as_dict() == V21.as_dict(), "hybrid harness config differs from v2.1"
    assert CONFIGS["v2"].as_dict() == V2.as_dict()
    return {
        "version": "detector-v2.1",
        "frozen_at": "after the Phase 7 hybrid held-out confirmation, before any locked_final (E-H) evaluation of v2.1",
        "change_from_v2": "merge: global 0.5 ms 'keep strongest on the whole probe' -> strongest-first suppression within "
                          "0.5 ms and 100 um (merge='nms', merge_radius_um=100). Every other stage is identical to v2.",
        "evidence_sha256": {p: sha(p) for p in EVIDENCE},
        "configs": {"v2": V2.as_dict(), "v2.1": V21.as_dict()},
    }


if __name__ == "__main__":
    doc = document()
    if "--write" in sys.argv:
        if OUT.exists():
            sys.exit(f"{OUT.name} already exists; it is frozen")
        OUT.write_text(json.dumps(doc, indent=1))
        print(f"wrote {OUT}")
    else:
        assert json.loads(OUT.read_text()) == doc, "frozen file differs from code or evidence"
        print("detector-v2.1.json matches the code definitions and evidence hashes")
