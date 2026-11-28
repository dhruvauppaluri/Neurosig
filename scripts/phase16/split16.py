"""Phase 16 detection split: session -> cached IBL windows, from ``reports/phase16/detect_rule.json``."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "reports" / "phase16" / "detect_rule.json"
MANIFESTS = [ROOT / "reports" / "phase5" / "split_manifest.json"] + [
    ROOT / "reports" / f"phase{p}" / f"split_manifest_phase{p}.json" for p in (10, 11, 12, 14, 15)]


def rule() -> dict:
    return json.loads(RULE.read_text())


def all_windows() -> list[dict]:
    out = []
    for m in MANIFESTS:
        out += json.loads(m.read_text())["windows"]
    return out


def windows(split: str) -> list[dict]:
    """Every manifest window of the sessions in the rule's ``split`` (dev / select / locked)."""
    sessions = rule()["sessions"][split]
    ws = [w for w in all_windows() if w["session"] in sessions]
    assert {w["session"] for w in ws} == set(sessions), f"missing sessions in {split}"
    return sorted(ws, key=lambda w: (sessions.index(w["session"]), w["t0_s"]))


def session_pids(split: str) -> dict[str, str]:
    return {w["session"]: w["pid"] for w in windows(split)}


if __name__ == "__main__":
    for sp in ("dev", "select", "locked"):
        ws = windows(sp)
        print(f"{sp:7s} {len(ws):3d} windows  sessions {sorted({w['session'] for w in ws})}")
