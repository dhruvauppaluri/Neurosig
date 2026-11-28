"""Phase 16 Part B data access: the cached Allen blocks (data/phase14/allen_<sess>.npz), loading only what a task
needs. Labels follow scripts/phase14/run_vis14.labels (blank presentations excluded); class values are mapped to a
fixed per-task class list so the shared model's head means the same stimulus in every mouse."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/phase14"
RULE = ROOT / "reports/phase16/decode_rule.json"
TASKS = ("SG_sf5", "DG_orientation8", "NS_image118")
BLOCK = {"SG_sf5": "sg", "DG_orientation8": "dg", "NS_image118": "ns"}
CLASSES = {"SG_sf5": (2, 4, 8, 16, 32), "DG_orientation8": (0, 45, 90, 135, 180, 225, 270, 315), "NS_image118": tuple(range(118))}
UNIT_KEYS = ("unit_area", "unit_probe", "unit_vpos", "wave", "unit_firing_rate")


def rule() -> dict:
    return json.loads(RULE.read_text())


def raw_labels(z, task):
    if task == "SG_sf5":
        v = z["sg_spatial_frequency"]; m = np.isfinite(v); y = np.round(np.nan_to_num(v) * 100).astype(int)
    elif task == "DG_orientation8":
        v = z["dg_orientation"]; m = np.isfinite(v); y = np.nan_to_num(v).round().astype(int)
    else:
        v = z["ns_frame"]; m = np.isfinite(v) & (v >= 0); y = np.nan_to_num(v, nan=-1).astype(int)
    return m, y


def load_block(sess: str, task: str):
    """Returns (C uint8 [N, U, 50] 5 ms counts in presentation order, y class index [N], unit dict)."""
    with np.load(CACHE / f"allen_{sess}.npz", allow_pickle=False) as z:
        m, yv = raw_labels(z, task)
        start = z[f"{BLOCK[task]}_start"]
        C = z[f"{BLOCK[task]}_counts"]
        units = {k[5:] if k.startswith("unit_") else k: z[k] for k in UNIT_KEYS}
    order = np.argsort(start[m], kind="stable")
    C = C[m][order]; yv = yv[m][order]
    cls = np.array(CLASSES[task])
    if not np.all(np.isin(yv, cls)):
        raise ValueError(f"{sess} {task}: unexpected label values {sorted(set(yv) - set(cls))[:5]}")
    y = np.searchsorted(cls, yv)
    return C, y, units


def groups_of(units: dict) -> np.ndarray:
    """Label-free Phase 15 unit attributes (area, layer third, narrow/broad) -> shared.unit_groups id."""
    from edge.phase15.xanimal import unit_groups
    from edge.phase16.shared import unit_groups as ug
    g = unit_groups({"unit_area": units["area"], "unit_probe": units["probe"], "unit_vpos": units["vpos"], "wave": units["wave"]})
    return ug(g["area"], g["layer"], g["type"])


def xanimal_dict(units: dict) -> dict:
    """Unit dict in the edge/phase15/xanimal key convention (for D-P15 features)."""
    return {"unit_area": units["area"], "unit_probe": units["probe"], "unit_vpos": units["vpos"], "wave": units["wave"],
            "unit_firing_rate": units["firing_rate"]}
