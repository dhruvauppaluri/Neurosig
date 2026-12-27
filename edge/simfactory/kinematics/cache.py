"""Cache locations for BF-4 kinematics. Locked-test recordings stay unloaded."""

from __future__ import annotations

from pathlib import Path

from edge.simfactory.dynamics.cache import (
    BF2_CACHE,
    MANIFEST_PATH,
    ROOT,
    WORKTREE_CACHE,
    assert_not_locked,
    iter_split_records,
    load_split_manifest,
    locked_identifiers,
    resolve_cache_root,
)

BF4_POSE_CACHE = ROOT / "data" / "neuropixels" / "bf4_kinematics"
NLB_CACHE = ROOT / "data" / "nlb"

__all__ = [
    "BF2_CACHE",
    "BF4_POSE_CACHE",
    "MANIFEST_PATH",
    "NLB_CACHE",
    "ROOT",
    "WORKTREE_CACHE",
    "assert_not_locked",
    "iter_split_records",
    "load_split_manifest",
    "locked_identifiers",
    "resolve_cache_root",
    "resolve_pose_cache",
]


def resolve_pose_cache(pose_root: Path | None = None) -> Path:
    if pose_root is not None:
        return Path(pose_root)
    return BF4_POSE_CACHE
