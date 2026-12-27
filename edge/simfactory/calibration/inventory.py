"""Build the IBL and Steinmetz insertion inventory used for splitting."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
import zipfile

import pyarrow.parquet as pq

from edge.simfactory.calibration.io_util import (
    DATA_ROOT,
    alyx_get,
    alyx_token,
    download_url,
    write_json,
)

CACHE_URL = "https://ibl-brain-wide-map-public.s3.amazonaws.com/caches/openalyx/cache.zip"
DANDI_ASSETS = "https://api.dandiarchive.org/api/dandisets/000017/versions/draft/assets/?page_size=100"
SORTING_REVISION = "#2024-05-06#"
MAX_SPIKE_TIMES_BYTES = 180_000_000
MIN_SPIKE_TIMES_BYTES = 8_000_000


def load_openalyx_cache(cache_dir: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache_dir = cache_dir or (DATA_ROOT / "meta")
    path = download_url(CACHE_URL, cache_dir / "openalyx_cache.zip")
    with zipfile.ZipFile(path) as archive:
        sessions = pq.read_table(archive.open("sessions.pqt")).to_pylist()
        datasets = pq.read_table(archive.open("datasets.pqt")).to_pylist()
    return sessions, datasets


def list_steinmetz_assets() -> list[dict[str, Any]]:
    import urllib.request

    request = urllib.request.Request(DANDI_ASSETS, headers={"User-Agent": "neurosig-brain-factory-2"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode())
    rows = []
    for asset in payload["results"]:
        path = asset["path"]
        subject = path.split("/")[0].replace("sub-", "")
        session = path.split("/")[-1].replace(".nwb", "")
        rows.append(
            {
                "source": "steinmetz",
                "subject_id": f"steinmetz:{subject}",
                "session_id": session,
                "insertion_id": f"steinmetz:{session}",
                "probe": "nwb",
                "dandi_asset_id": asset["asset_id"],
                "dandi_path": path,
                "size_bytes": int(asset["size"]),
                "eid": None,
                "pid": None,
                "lab": "steinmetzlab_2019",
            }
        )
    return rows


def list_ibl_insertions(
    sessions: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
    *,
    token: str | None = None,
) -> list[dict[str, Any]]:
    session_by_id = {row["id"]: row for row in sessions}
    bwm = {
        row["id"]
        for row in sessions
        if row.get("projects") and "ibl_neuropixel_brainwide_01" in str(row["projects"])
    }
    spikes: dict[tuple[str, str], dict[str, Any]] = {}
    for row in datasets:
        if row["eid"] not in bwm or not row.get("exists"):
            continue
        path = str(row["rel_path"])
        if not path.endswith("spikes.times.npy"):
            continue
        if SORTING_REVISION not in path:
            continue
        if not row.get("default_revision", True):
            continue
        parts = path.split("/")
        probe = next((part for part in parts if part.startswith("probe")), None)
        if probe is None:
            continue
        size = int(row["file_size"] or 0)
        if size < MIN_SPIKE_TIMES_BYTES or size > MAX_SPIKE_TIMES_BYTES:
            continue
        spikes[(row["eid"], probe)] = row

    records = []
    seen_subjects: set[str] = set()
    # One insertion per mouse keeps the split at subject level and limits download size.
    candidates = sorted(spikes.items(), key=lambda item: (session_by_id[item[0][0]]["subject"], item[0][1]))
    for (eid, probe), spike_row in candidates:
        session = session_by_id[eid]
        subject = str(session["subject"])
        if subject in seen_subjects:
            continue
        seen_subjects.add(subject)
        date = str(session["date"])
        number = int(session["number"])
        records.append(
            {
                "source": "ibl",
                "subject_id": f"ibl:{subject}",
                "session_id": eid,
                "insertion_id": f"{eid}:{probe}",
                "pid": None,
                "eid": eid,
                "probe": probe,
                "lab": session["lab"],
                "subject": subject,
                "date": date,
                "number": number,
                "task_protocol": session.get("task_protocol"),
                "spikes_times_bytes": int(spike_row["file_size"]),
                "rel_path_spikes_times": spike_row["rel_path"],
                "session_root": (
                    f"data/{session['lab']}/Subjects/{subject}/{date}/{number:03d}/"
                ),
            }
        )
    if token:
        records = resolve_ibl_pids(records, token)
    return records


def resolve_ibl_pids(records: list[dict[str, Any]], token: str) -> list[dict[str, Any]]:
    resolved = []
    for row in records:
        insertions = alyx_get(f"insertions?session={row['eid']}", token)["results"]
        match = next((item for item in insertions if item.get("name") == row["probe"]), None)
        updated = dict(row)
        if match is not None:
            updated["pid"] = str(match["id"])
            updated["insertion_id"] = str(match["id"])
        resolved.append(updated)
        time.sleep(0.25)
    return resolved


def build_inventory(cache_dir: Path | None = None) -> dict[str, Any]:
    cache_dir = cache_dir or (DATA_ROOT / "meta")
    sessions, datasets = load_openalyx_cache(cache_dir)
    ibl = list_ibl_insertions(sessions, datasets, token=None)
    steinmetz = list_steinmetz_assets()
    payload = {
        "ibl_n_insertions": len(ibl),
        "steinmetz_n_sessions": len(steinmetz),
        "ibl": ibl,
        "steinmetz": steinmetz,
        "ibl_selection": {
            "project": "ibl_neuropixel_brainwide_01",
            "sorting_revision": SORTING_REVISION,
            "one_insertion_per_subject": True,
            "spikes_times_bytes_range": [MIN_SPIKE_TIMES_BYTES, MAX_SPIKE_TIMES_BYTES],
        },
    }
    write_json(cache_dir / "inventory.json", payload)
    return payload
