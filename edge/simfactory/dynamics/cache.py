"""Resolve the BF-2 recording cache and refuse the locked test split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
BF2_CACHE = Path(
    "/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/data/neuropixels/bf2_calibration"
)
WORKTREE_CACHE = ROOT / "data" / "neuropixels" / "bf2_calibration"
MANIFEST_PATH = ROOT / ".neurosig-bf-2" / "calibration" / "split_manifest.json"
LOCKED_NOTE = "Locked-test recordings must not be loaded."


def resolve_cache_root(cache_root: Path | None = None) -> Path:
    if cache_root is not None:
        path = Path(cache_root)
        if not path.is_dir():
            raise FileNotFoundError(f"cache root is not readable: {path}")
        return path
    if BF2_CACHE.is_dir():
        return BF2_CACHE
    if WORKTREE_CACHE.is_dir():
        return WORKTREE_CACHE
    raise FileNotFoundError(
        "BF-2 calibration cache is not readable at "
        f"{BF2_CACHE} or {WORKTREE_CACHE}"
    )


def load_split_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = Path(path or MANIFEST_PATH)
    return json.loads(manifest_path.read_text())


def locked_identifiers(manifest: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for row in manifest.get("locked_test", []):
        for key in ("insertion_id", "session_id", "pid", "eid", "subject_id"):
            value = row.get(key)
            if value:
                ids.add(str(value))
    for source in ("ibl", "steinmetz"):
        subjects = manifest.get(source, {}).get("subjects", {}).get("locked_test", [])
        ids.update(str(item) for item in subjects)
    return ids


def assert_not_locked(record: dict[str, Any], manifest: dict[str, Any]) -> None:
    split = str(record.get("split") or "")
    if split == "locked_test":
        raise RuntimeError(LOCKED_NOTE)
    locked = locked_identifiers(manifest)
    for key in ("insertion_id", "session_id", "pid", "eid", "subject_id"):
        value = record.get(key)
        if value and str(value) in locked:
            raise RuntimeError(LOCKED_NOTE)


def iter_split_records(
    manifest: dict[str, Any],
    split: str,
    *,
    loaded_only: bool = True,
) -> list[dict[str, Any]]:
    if split == "locked_test":
        raise RuntimeError(LOCKED_NOTE)
    if split not in {"calibration", "validation"}:
        raise ValueError(f"unsupported split: {split}")
    rows = []
    for row in manifest.get(split, []):
        assert_not_locked(row, manifest)
        exclusion = row.get("exclusion") or {}
        if loaded_only and exclusion.get("not_loaded"):
            continue
        if loaded_only and row.get("regions") is None and exclusion.get("kept") is None:
            continue
        rows.append(row)
    return rows
