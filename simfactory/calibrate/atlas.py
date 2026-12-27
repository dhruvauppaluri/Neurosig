"""Allen structure tree helpers: Beryl and Cosmos parents from the structure paths.

The IBL atlas files in data/simfactory/ibla/iblatlas are read as data only:
``allen_structure_tree.csv`` (id, acronym, structure_id_path), ``beryl.npy`` and
``cosmos.npy`` (Allen ids of the Beryl and Cosmos parcels, one column each).
A region's Beryl (Cosmos) parcel is its deepest ancestor, or itself, whose id is
in the parcel list. Regions with no such ancestor, including void and root,
are reported as "root".
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

IBLA_DIR = Path(__file__).resolve().parents[2] / "data" / "simfactory" / "ibla" / "iblatlas"
COSMOS_NAMES = ("Isocortex", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB")


@dataclass(frozen=True)
class AtlasTree:
    ids: np.ndarray            # Allen structure ids, int
    acronyms: dict[int, str]
    ancestors: dict[int, tuple[int, ...]]  # id -> path from root to itself, inclusive
    beryl_ids: frozenset[int]
    cosmos_ids: frozenset[int]

    def parcel(self, allen_id: int, parcel_ids: frozenset[int]) -> int | None:
        for node in reversed(self.ancestors.get(int(allen_id), ())):
            if node in parcel_ids:
                return node
        return None

    def parcel_acronym(self, allen_id: int, level: str) -> str:
        parcel_ids = self.beryl_ids if level == "beryl" else self.cosmos_ids
        node = self.parcel(allen_id, parcel_ids)
        return "root" if node is None else self.acronyms[node]

    def division_of_beryl(self, allen_id: int) -> str:
        node = self.parcel(allen_id, self.cosmos_ids)
        return "root" if node is None else self.acronyms[node]


@lru_cache(maxsize=4)
def load_atlas(ibla_dir: Path = IBLA_DIR) -> AtlasTree:
    import csv

    acronyms: dict[int, str] = {}
    ancestors: dict[int, tuple[int, ...]] = {}
    ids: list[int] = []
    with (ibla_dir / "allen_structure_tree.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            node = int(row["id"])
            ids.append(node)
            acronyms[node] = row["acronym"]
            path = [int(p) for p in (row["structure_id_path"] or "").strip("/").split("/") if p]
            ancestors[node] = tuple(path) if path else (node,)
    beryl = frozenset(int(v) for v in np.load(ibla_dir / "beryl.npy").ravel())
    cosmos = frozenset(int(v) for v in np.load(ibla_dir / "cosmos.npy").ravel())
    return AtlasTree(np.asarray(ids), acronyms, ancestors, beryl, cosmos)


def beryl_region_counts(atlas_ids: np.ndarray, tree: AtlasTree | None = None) -> dict[str, int]:
    tree = tree or load_atlas()
    counts: dict[str, int] = {}
    for allen_id, n in zip(*np.unique(np.asarray(atlas_ids, dtype=np.int64), return_counts=True)):
        name = tree.parcel_acronym(int(allen_id), "beryl")
        counts[name] = counts.get(name, 0) + int(n)
    return dict(sorted(counts.items()))
