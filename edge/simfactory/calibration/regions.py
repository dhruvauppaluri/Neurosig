"""Allen CCF atlas-id to acronym mapping."""

from __future__ import annotations

import csv
from pathlib import Path

from edge.simfactory.calibration.io_util import DATA_ROOT, download_url

ALLEN_URL = (
    "https://raw.githubusercontent.com/int-brain-lab/iblatlas/master/"
    "iblatlas/allen_structure_tree.csv"
)


def load_allen_maps(cache_dir: Path | None = None) -> tuple[dict[int, str], dict[int, str]]:
    cache_dir = cache_dir or (DATA_ROOT / "meta")
    path = download_url(ALLEN_URL, cache_dir / "allen_structure_tree.csv")
    atlas_to_acronym: dict[int, str] = {}
    id_to_acronym: dict[int, str] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            acronym = str(row["acronym"])
            if row.get("atlas_id"):
                atlas_to_acronym[int(row["atlas_id"])] = acronym
            if row.get("id"):
                id_to_acronym[int(row["id"])] = acronym
    return atlas_to_acronym, id_to_acronym


def id_to_acronym(region_id: int, atlas_map: dict[int, str], id_map: dict[int, str]) -> str:
    rid = int(region_id)
    if rid in atlas_map:
        return atlas_map[rid]
    if rid in id_map:
        return id_map[rid]
    if rid < 0 and (-rid) in atlas_map:
        return atlas_map[-rid]
    return f"id_{rid}"


def coarse_region(acronym: str) -> str:
    """Strip layer suffixes so sparse laminar labels can share a parent."""
    text = str(acronym)
    for suffix in ("2/3", "6a", "6b", "1", "4", "5", "6"):
        if text.endswith(suffix) and len(text) > len(suffix) + 1:
            stem = text[: -len(suffix)]
            # Keep names such as CA1. Laminar labels have a longer parent acronym.
            if len(stem) >= 3 and stem[-1].isalpha():
                return stem
    return text
