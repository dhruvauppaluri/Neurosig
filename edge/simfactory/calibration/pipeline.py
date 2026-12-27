"""End-to-end calibration: inventory, split, download, fit, validate."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from edge.simfactory.calibration.compare import compare_validation
from edge.simfactory.calibration.fit import fit_from_sessions
from edge.simfactory.calibration.inventory import build_inventory, resolve_ibl_pids
from edge.simfactory.calibration.io_util import alyx_token
from edge.simfactory.calibration.io_util import DATA_ROOT, ROOT, write_json
from edge.simfactory.calibration.load_ibl import download_ibl_insertion, load_ibl_insertion
from edge.simfactory.calibration.load_steinmetz import (
    download_steinmetz_session,
    load_steinmetz_session,
)
from edge.simfactory.calibration.split import (
    annotate_manifest_with_loaded_sessions,
    assign_subject_splits,
    build_split_manifest,
)
from edge.simfactory.priors import list_placeholder_priors


IBL_SUBJECT_CAP = 24
STEINMETZ_SESSIONS_PER_MOUSE_DOWNLOAD = 2


def _cap_ibl(records: list[dict[str, Any]], cap: int = IBL_SUBJECT_CAP) -> list[dict[str, Any]]:
    import numpy as np

    ordered = sorted(records, key=lambda row: row["subject_id"])
    rng = np.random.default_rng(20261226)
    idx = np.arange(len(ordered))
    rng.shuffle(idx)
    chosen = [ordered[i] for i in idx[: min(cap, len(ordered))]]
    return sorted(chosen, key=lambda row: row["subject_id"])


def _steinmetz_for_download(records: list[dict[str, Any]], allowed_subjects: set[str]) -> list[dict[str, Any]]:
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if row["subject_id"] in allowed_subjects:
            by_subject.setdefault(row["subject_id"], []).append(row)
    chosen = []
    for subject, rows in sorted(by_subject.items()):
        rows = sorted(rows, key=lambda row: row["session_id"])
        chosen.extend(rows[:STEINMETZ_SESSIONS_PER_MOUSE_DOWNLOAD])
    return chosen


def run_calibration(
    *,
    download: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir or (ROOT / ".neurosig-bf-2" / "calibration"))
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory()
    ibl_records = resolve_ibl_pids(_cap_ibl(inventory["ibl"]), alyx_token())
    steinmetz_records = inventory["steinmetz"]

    ibl_assignment = assign_subject_splits([row["subject_id"] for row in ibl_records])
    stein_assignment = assign_subject_splits([row["subject_id"] for row in steinmetz_records])
    assignment = {**ibl_assignment, **stein_assignment}

    ibl_manifest = build_split_manifest(ibl_records, ibl_assignment)
    # Steinmetz split is by mouse; all sessions of a mouse inherit that split.
    stein_manifest = build_split_manifest(steinmetz_records, stein_assignment)
    manifest = {
        "rule": "Split by mouse/subject independently for IBL and Steinmetz. Locked test is unused.",
        "ibl": ibl_manifest,
        "steinmetz": stein_manifest,
        "calibration": ibl_manifest["calibration"] + stein_manifest["calibration"],
        "validation": ibl_manifest["validation"] + stein_manifest["validation"],
        "locked_test": ibl_manifest["locked_test"] + stein_manifest["locked_test"],
        "locked_test_policy": ibl_manifest["locked_test_policy"],
        "quality_filters": {
            "ibl": "clusters.metrics label >= 1 and at least 20 spikes",
            "steinmetz": "phy_annotations >= 2 and at least 20 spikes",
        },
    }
    write_json(output_dir / "split_manifest.json", manifest)

    download_subjects = {
        row["subject_id"]
        for row in manifest["calibration"] + manifest["validation"]
    }
    locked_ids = {row["insertion_id"] for row in manifest["locked_test"]}

    loaded = []
    download_log = []
    if download:
        for row in ibl_manifest["calibration"] + ibl_manifest["validation"]:
            if row["insertion_id"] in locked_ids:
                raise RuntimeError("refusing to download a locked test insertion")
            print(f"download IBL {row['insertion_id']} {row['subject_id']}", flush=True)
            path = download_ibl_insertion(row)
            download_log.append({"insertion_id": row["insertion_id"], "path": str(path), "source": "ibl"})
        for row in _steinmetz_for_download(steinmetz_records, download_subjects):
            if row["insertion_id"] in locked_ids:
                raise RuntimeError("refusing to download a locked test session")
            print(f"download Steinmetz {row['insertion_id']}", flush=True)
            path = download_steinmetz_session(row)
            download_log.append({"insertion_id": row["insertion_id"], "path": str(path), "source": "steinmetz"})

    for row in ibl_manifest["calibration"] + ibl_manifest["validation"]:
        loaded.append(load_ibl_insertion(row))
    downloaded_stein = {
        row["insertion_id"]
        for row in _steinmetz_for_download(steinmetz_records, download_subjects)
    }
    for row in stein_manifest["calibration"] + stein_manifest["validation"]:
        if row["insertion_id"] not in downloaded_stein:
            continue
        loaded.append(load_steinmetz_session(row))

    # Fitting uses calibration sessions only.
    cal_ids = {row["insertion_id"] for row in manifest["calibration"]}
    val_ids = {row["insertion_id"] for row in manifest["validation"]}
    cal_sessions = [session for session in loaded if session["record"]["insertion_id"] in cal_ids]
    val_sessions = [session for session in loaded if session["record"]["insertion_id"] in val_ids]
    if any(session["record"]["insertion_id"] in locked_ids for session in loaded):
        raise RuntimeError("locked test data were loaded")

    session_summaries = []
    for session in loaded:
        session_summaries.append(
            {
                "insertion_id": session["record"]["insertion_id"],
                "subject_id": session["record"]["subject_id"],
                "source": session["record"]["source"],
                "split": assignment[session["record"]["subject_id"]],
                "n_units_kept": len(session["units"]),
                "regions": session["regions"],
                "exclusion": session["exclusion"],
                "duration_s": session["duration_s"],
                "correlation": session["correlation"],
                "noise": session["noise"],
                "drift": session["drift"],
                "behavior": session["behavior"],
            }
        )
    manifest = annotate_manifest_with_loaded_sessions(manifest, session_summaries)
    write_json(output_dir / "split_manifest.json", manifest)
    write_json(ROOT / "edge" / "simfactory" / "fixtures" / "calibration_split_manifest.json", manifest)

    table, fit_report = fit_from_sessions(cal_sessions, manifest)
    priors_path = output_dir / "fitted_priors.json"
    write_json(priors_path, table.to_dict())
    fixture_path = ROOT / "edge" / "simfactory" / "fixtures" / "fitted_priors_bf2.json"
    write_json(fixture_path, table.to_dict())

    comparison = compare_validation(val_sessions, manifest, table, str(priors_path))

    report = {
        "status": "builder calibration run; not verified",
        "priors_version": table.version,
        "n_loaded_sessions": len(loaded),
        "n_calibration_sessions": len(cal_sessions),
        "n_validation_sessions": len(val_sessions),
        "locked_test_loaded": False,
        "download_log": download_log,
        "fit": fit_report,
        "validation_comparison": comparison,
        "sessions": session_summaries,
        "placeholder_priors_remaining": list_placeholder_priors(table),
        "data_root": str(DATA_ROOT),
    }
    write_json(output_dir / "calibration_run.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate Brain Factory priors on IBL and Steinmetz.")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_calibration(download=not args.no_download, output_dir=args.out)
    print(
        f"calibration complete: {report['n_calibration_sessions']} calibration sessions, "
        f"{report['n_validation_sessions']} validation sessions, locked test loaded="
        f"{report['locked_test_loaded']}"
    )
    return 0
