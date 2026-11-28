"""Write (once) or verify reports/phase16/detector-v2.2.json: v2.1 plus a 3-sigma two-stage gate.

    .venv/bin/python scripts/phase16/freeze_detector_v22.py          # verify
    .venv/bin/python scripts/phase16/freeze_detector_v22.py --write  # first write only (after the locked pass)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.phase16.detectors16 import D16
from scripts.phase16.hybrid16 import resolve

OUT = ROOT / "reports" / "phase16" / "detector-v2.2.json"
CHOSEN = "TS_w0@1"
EVIDENCE = ["reports/phase16/detect_rule.json", "reports/phase16/dev_detect.json", "reports/phase16/select_detect.json",
            "reports/phase16/locked_detect.json", "reports/phase16/ts_models.json", "reports/phase16/mf_kernel.json"]


def sha(p: str) -> str:
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def document() -> dict:
    _, cfg = resolve(CHOSEN)
    assert cfg == D16(two_stage=True, clf_threshold=1.0)
    locked = json.loads((ROOT / "reports/phase16/locked_detect.json").read_text())
    assert locked["passed"] and locked["frozen"]["candidate"] == CHOSEN
    model = json.loads((ROOT / "reports/phase16/ts_models.json").read_text())["models"]["TS_w0"]
    return {
        "version": "detector-v2.2",
        "frozen_at": "after the Phase 16 single-use locked run (T, V, W, X1-X3) passed",
        "change_from_v2.1": "candidates at 3 sigma instead of 4. Candidates >= 4 sigma are kept as before; 3-4 sigma "
                            "candidates are kept only when an L2 logistic score of the 3-contact (event + 2 nearest) "
                            "sigma-normalised snippet [-12, +20) samples exceeds 1.0. The NMS merge (0.5 ms, 100 um) and "
                            "every other stage are unchanged. No whitening, no matched filter.",
        "config": cfg.as_dict(),
        "classifier": {"source": "reports/phase16/ts_models.json models.TS_w0", "n_features": len(model["w"]),
                       "trained_on": "hybrid-injected spikes in dev sessions A-D, J, K, L, N, O, P (seed 202)"},
        "hardware_note": "per sub-threshold candidate: 96 MAC + compare; weights 96 x Q-format coefficients; "
                         "no per-sample cost beyond v2.1 except the lower comparison threshold",
        "evidence_sha256": {p: sha(p) for p in EVIDENCE},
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
        print("detector-v2.2.json matches the code definitions and evidence hashes")
