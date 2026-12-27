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
