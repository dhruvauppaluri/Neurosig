"""Subject-level calibration, validation and locked splits for the IBL public data.

Splits are by mouse (subject), never by insertion. A subject's split is the first
16 hex digits of sha256("simfactory-v1/" + subject) mapped to [0, 1):
[0, 0.6) calibration, [0.6, 0.8) validation, [0.8, 1) locked.

Insertions whose probe UUID (pid) appears in any committed earlier split manifest
were already used by a previous phase. Their subject is moved to calibration so
that nothing used before is held out as locked.

Locked rows are guarded: ``load_split("locked")`` raises unless ``allow_locked=True``,
and ``drop_locked_rows`` removes locked pids from any table before analysis.
Only identifiers and split labels are written for locked insertions; no unit,
trial or waveform statistics are computed for them.
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RAW_DIR = REPO / "data" / "simfactory" / "raw"
MANIFEST_PATH = REPO / "reports" / "simfactory" / "split_manifest.json"
REPORTS_DIR = REPO / "reports"

SALT = "simfactory-v1/"
CALIBRATION = "calibration"
VALIDATION = "validation"
LOCKED = "locked"
EXCLUDED = "excluded"
SPLIT_NAMES = (CALIBRATION, VALIDATION, LOCKED)
FRACTIONS = {CALIBRATION: 0.6, VALIDATION: 0.2, LOCKED: 0.2}
MIN_GOOD_UNITS_ANALYSIS = 20
MIN_GOOD_UNITS_FETCH = 60
BWM_ZIPS = ("bwm_cache.zip", "bwm_cache_2022.zip")
S3_PREFIX = "https://ibl-brain-wide-map-public.s3.amazonaws.com/data/"


def hash_fraction(subject: str) -> float:
    """Deterministic value in [0, 1) for a subject; independent of any other subject."""
    digest = hashlib.sha256((SALT + subject).encode()).hexdigest()
    return int(digest[:16], 16) / float(16**16)


def split_for_subject(subject: str) -> str:
    fraction = hash_fraction(subject)
    if fraction < FRACTIONS[CALIBRATION]:
        return CALIBRATION
    if fraction < FRACTIONS[CALIBRATION] + FRACTIONS[VALIDATION]:
        return VALIDATION
    return LOCKED


def _collect_pids(node: Any, found: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "pid" and isinstance(value, str):
                found.add(value)
            elif key == "pids" and isinstance(value, list):
                found.update(v for v in value if isinstance(v, str))
            else:
                _collect_pids(value, found)
    elif isinstance(node, list):
        for value in node:
            _collect_pids(value, found)


def previously_used_pids(reports_dir: Path = REPORTS_DIR) -> dict[str, list[str]]:
    """pid -> list of committed report files that mention it (split manifests and IBL reports)."""
    files: list[Path] = []
    for phase in range(5, 16):
        phase_dir = reports_dir / f"phase{phase}"
        if phase_dir.is_dir():
            files += sorted(phase_dir.rglob("*split*.json")) + sorted(phase_dir.rglob("*manifest*.json"))
    files += sorted(reports_dir.glob("ibl-*.json"))
    used: dict[str, list[str]] = {}
    for path in sorted(set(files)):
        found: set[str] = set()
        _collect_pids(json.loads(path.read_text()), found)
        for pid in found:
            used.setdefault(pid, []).append(str(path.relative_to(reports_dir.parent)))
    return used


def load_split(name: str, allow_locked: bool = False, manifest_path: Path = MANIFEST_PATH) -> list[dict[str, Any]]:
    """Insertion records of one split from the committed manifest."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}")
    if name == LOCKED and not allow_locked:
        raise PermissionError("the locked split is held out; pass allow_locked=True only for the final evaluation")
    manifest = json.loads(manifest_path.read_text())
    return [row for row in manifest["insertions"] if row["split"] == name]


def locked_pids(manifest_path: Path = MANIFEST_PATH) -> set[str]:
    manifest = json.loads(manifest_path.read_text())
    return {row["pid"] for row in manifest["insertions"] if row["split"] == LOCKED}


def drop_locked_rows(frame: Any, pid_column: str = "pid", manifest_path: Path = MANIFEST_PATH) -> Any:
    """Return ``frame`` without any row whose pid is in the locked split. Call right after loading."""
    locked = locked_pids(manifest_path)
    return frame[~frame[pid_column].isin(locked)]


def probe_from_rel_path(rel_path: str) -> str | None:
    parts = rel_path.split("/")
    for part in parts:
        if part.startswith("probe") and part[5:].isdigit():
            return part
    return None


def _read_bwm_table(zip_name: str, member: str, raw_dir: Path = RAW_DIR) -> Any:
    import io
    import zipfile

    import pandas as pd

    with zipfile.ZipFile(raw_dir / zip_name) as archive:
        return pd.read_parquet(io.BytesIO(archive.read(member)))


def subject_table(raw_dir: Path = RAW_DIR) -> Any:
    """eid -> lab, subject, date, number from both BWM cache archives (first archive wins on overlap)."""
    import pandas as pd

    frames = [_read_bwm_table(z, "sessions.pqt", raw_dir) for z in BWM_ZIPS]
    sessions = pd.concat(frames)
    sessions = sessions[~sessions.index.duplicated(keep="first")]
    return sessions[["lab", "subject", "date", "number"]]


def dataset_table(raw_dir: Path = RAW_DIR) -> Any:
    import pandas as pd

    frames = [_read_bwm_table(z, "datasets.pqt", raw_dir).reset_index() for z in BWM_ZIPS]
    return pd.concat(frames, ignore_index=True).drop_duplicates(["eid", "id"], keep="first")


def probe_for_pid(eid_datasets: Any, n_units: int) -> str | None:
    """Probe name whose clusters.channels.npy size matches n_units (int64 array, 128-byte header)."""
    rows = eid_datasets[eid_datasets["rel_path"].str.endswith("clusters.channels.npy")]
    for _, row in rows.iterrows():
        if int(row["file_size"]) == n_units * 8 + 128:
            return probe_from_rel_path(str(row["rel_path"]))
    return None


def build_manifest(clusters_path: Path = RAW_DIR / "clusters.pqt", raw_dir: Path = RAW_DIR,
                   reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Build the split manifest. Statistics are computed for non-locked insertions only."""
    import pandas as pd

    from simfactory.calibrate.atlas import beryl_region_counts

    clusters = pd.read_parquet(clusters_path, columns=["pid", "eid", "label", "acronym", "atlas_id", "axial_um"])
    sessions = subject_table(raw_dir)
    datasets = dataset_table(raw_dir)
    used = previously_used_pids(reports_dir)
    eid_subject = sessions["subject"].to_dict()
    eid_lab = sessions["lab"].to_dict()
    subject_of_eid = {eid: eid_subject.get(eid) for eid in clusters["eid"].unique()}
    pid_meta = clusters.groupby("pid").agg(eid=("eid", "first"), n_units=("label", "size"))
    subject_used: dict[str, list[str]] = {}
    for pid in pid_meta.index:
        subject = subject_of_eid.get(pid_meta.loc[pid, "eid"])
        if subject is not None and pid in used:
            subject_used.setdefault(subject, []).append(pid)

    insertions: list[dict[str, Any]] = []
    for pid, meta in pid_meta.iterrows():
        eid = str(meta["eid"])
        subject = subject_of_eid.get(eid)
        previously = pid in used
        if subject is None:
            insertions.append({"pid": pid, "eid": eid, "subject": None, "split": EXCLUDED,
                               "exclusion_reason": "subject unknown (eid not in BWM session tables)",
                               "previously_used": previously})
            continue
        split = CALIBRATION if subject in subject_used else split_for_subject(subject)
        if split == LOCKED and previously:
            split = CALIBRATION
        row: dict[str, Any] = {"pid": pid, "eid": eid, "subject": subject, "lab": eid_lab.get(eid),
                               "probe": None, "split": split, "previously_used": previously,
                               "previously_used_in": sorted(used.get(pid, []))}
        if split == LOCKED:
            # Locked rows: identifiers only. Nothing is computed from their units.
            row["exclusion_reason"] = None
            insertions.append(row)
            continue
        table = clusters[clusters["pid"] == pid]
        row["probe"] = probe_for_pid(datasets[datasets["eid"] == eid], len(table))
        good = int((table["label"] == 1.0).sum())
        row.update({
            "n_units": int(len(table)),
            "n_good_units": good,
            "n_units_label_ge_0.66": int((table["label"] >= 0.66).sum()),
            "beryl_regions": beryl_region_counts(table["atlas_id"].to_numpy()),
            "exclusion_reason": None if good >= MIN_GOOD_UNITS_ANALYSIS else
            f"fewer than {MIN_GOOD_UNITS_ANALYSIS} good units",
            "quality_filters": {"good_label": 1.0, "density_label_min": 0.66,
                                "min_good_units_analysis": MIN_GOOD_UNITS_ANALYSIS,
                                "min_good_units_fetch": MIN_GOOD_UNITS_FETCH},
        })
        insertions.append(row)
    insertions.sort(key=lambda r: r["pid"])
    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES + (EXCLUDED,)}
    for row in insertions:
        splits[row["split"]].append(row["pid"])
    subjects = {}
    for subject in sorted({r["subject"] for r in insertions if r["subject"]}):
        group = [r for r in insertions if r["subject"] == subject]
        subjects[subject] = {"split": group[0]["split"], "hash_fraction": round(hash_fraction(subject), 6),
                             "previously_used": subject in subject_used, "n_insertions": len(group)}
    return {
        "version": "simfactory-v1",
        "salt": SALT,
        "fractions": FRACTIONS,
        "rule": "split by subject: sha256(salt + subject)[:16] / 2^64; previously used subjects -> calibration",
        "previously_used_sources": sorted({f for v in used.values() for f in v}),
        "n_previously_used_pids": len(used),
        "n_insertions": len(insertions),
        "n_subjects": len(subjects),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "subjects": subjects,
        "insertions": insertions,
    }


def write_manifest(manifest: dict[str, Any], path: Path = MANIFEST_PATH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def manifest_sha256(path: Path = MANIFEST_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pids_of(rows: Iterable[dict[str, Any]]) -> list[str]:
    return [str(r["pid"]) for r in rows]
