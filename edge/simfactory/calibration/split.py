"""Split by mouse/session/insertion. Never split spikes or trials."""

from __future__ import annotations

from typing import Any

import numpy as np


SPLIT_SEED = 20261226


def assign_subject_splits(
    subjects: list[str],
    *,
    seed: int = SPLIT_SEED,
    fractions: tuple[float, float, float] = (0.60, 0.20, 0.20),
) -> dict[str, str]:
    unique = sorted(set(subjects))
    rng = np.random.default_rng(seed)
    order = list(unique)
    rng.shuffle(order)
    n = len(order)
    if n < 3:
        raise ValueError("need at least 3 subjects to form calibration, validation, and locked test")
    n_cal = max(1, int(round(fractions[0] * n)))
    n_val = max(1, int(round(fractions[1] * n)))
    if n_cal + n_val >= n:
        n_cal = max(1, n - 2)
        n_val = 1
    assignment = {}
    for i, subject in enumerate(order):
        if i < n_cal:
            assignment[subject] = "calibration"
        elif i < n_cal + n_val:
            assignment[subject] = "validation"
        else:
            assignment[subject] = "locked_test"
    return assignment


def build_split_manifest(records: list[dict[str, Any]], assignment: dict[str, str]) -> dict[str, Any]:
    buckets = {"calibration": [], "validation": [], "locked_test": []}
    for record in records:
        split = assignment[record["subject_id"]]
        row = dict(record)
        row["split"] = split
        buckets[split].append(row)
    subjects = {
        split: sorted({row["subject_id"] for row in rows})
        for split, rows in buckets.items()
    }
    overlap = (
        set(subjects["calibration"]) & set(subjects["validation"])
        | set(subjects["calibration"]) & set(subjects["locked_test"])
        | set(subjects["validation"]) & set(subjects["locked_test"])
    )
    if overlap:
        raise RuntimeError(f"subject leakage across splits: {sorted(overlap)}")
    return {
        "rule": "Split by mouse/subject. Sessions and insertions from one mouse stay in one split.",
        "seed": SPLIT_SEED,
        "subjects": subjects,
        "calibration": buckets["calibration"],
        "validation": buckets["validation"],
        "locked_test": buckets["locked_test"],
        "locked_test_policy": (
            "Locked test insertions are listed here and are not downloaded, "
            "loaded, or used for fitting or validation comparison."
        ),
    }


def ids_for_split(manifest: dict[str, Any], split: str) -> set[str]:
    return {row["insertion_id"] for row in manifest[split]}


LOCKED_REGIONS_NOTE = "Locked-test regions and exclusions were not loaded."
UNLOADED_SESSION_NOTE = (
    "This calibration or validation session was not loaded; "
    "regions and exclusion reasons were not taken from data."
)


def _session_summary_fields(session: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    if "record" in session:
        insertion_id = session["record"]["insertion_id"]
    else:
        insertion_id = session["insertion_id"]
    return insertion_id, list(session["regions"]), dict(session["exclusion"])


def _annotate_row(row: dict[str, Any], summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    annotated = dict(row)
    if annotated.get("split") == "locked_test":
        annotated["regions"] = None
        annotated["exclusion"] = None
        annotated["regions_and_exclusions_note"] = LOCKED_REGIONS_NOTE
        return annotated
    summary = summaries.get(annotated["insertion_id"])
    if summary is None:
        annotated["regions"] = None
        annotated["exclusion"] = {"not_loaded": True}
        annotated["regions_and_exclusions_note"] = UNLOADED_SESSION_NOTE
        return annotated
    annotated["regions"] = list(summary["regions"])
    annotated["exclusion"] = dict(summary["exclusion"])
    annotated.pop("regions_and_exclusions_note", None)
    return annotated


def annotate_manifest_with_loaded_sessions(
    manifest: dict[str, Any],
    loaded_sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Copy regions and exclusion reasons from loaded calibration/validation sessions.

    Locked-test rows are annotated without loading locked data.
    """
    summaries = {}
    for session in loaded_sessions:
        insertion_id, regions, exclusion = _session_summary_fields(session)
        summaries[insertion_id] = {"regions": regions, "exclusion": exclusion}

    annotated = dict(manifest)
    for split in ("calibration", "validation", "locked_test"):
        annotated[split] = [_annotate_row(row, summaries) for row in manifest[split]]
    for dataset in ("ibl", "steinmetz"):
        if dataset not in manifest:
            continue
        nested = dict(manifest[dataset])
        for split in ("calibration", "validation", "locked_test"):
            nested[split] = [_annotate_row(row, summaries) for row in manifest[dataset][split]]
        annotated[dataset] = nested
    return annotated
