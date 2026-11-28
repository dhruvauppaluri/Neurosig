"""Phase 17: unify BO1.1 (data/phase14), FC and VBN (data/phase17/s_*.npz) into one memory-mappable cache.

data/phase17/cache/<session>/
  meta.json            mouse, source, set (pretrain|dev|locked), tasks {name: n_trials}, n_units
  units.npz            groups [U] (area x layer x type, edge.phase16.shared.unit_groups), feats [U, F] label-free features,
                       mu/sd [U] per-unit count statistics (label-free, over all of this session's windows)
  <task>_X.npy         uint8 [N, U, 25] 10 ms counts, 0..250 ms, presentation (time) order
  <task>_y.npy         int16 class index into VOCAB[task]
  unl.npy              uint8 [T, U] continuous 10 ms counts (spontaneous), if any
Usage: python -m edge.phase17.prep17 assign | <session> | all
  assign: walks the rule's FC/VBN orders over the fetch inventory (eligibility only) and writes reports/phase17/sets17.json
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P17 = ROOT / "data/phase17"; CACHE = P17 / "cache"; RULE = ROOT / "reports/phase17/scale_rule.json"; SETS = ROOT / "reports/phase17/sets17.json"
AREAS = ("VISp", "VISl", "VISal", "VISrl", "VISam", "VISpm")
BO_TASKS = {"SG_sf5": "sg", "DG_orientation8": "dg", "NS_image118": "ns"}
FC_TASKS = ("fc_dg4", "fc_gabor", "fc_flash")
VBN_TASKS = ("vbn_img", "vbn_gabor", "vbn_flash")
N_FEAT = 6 + 1 + 3 + 2 + 2


def rule():
    return json.loads(RULE.read_text())


def vbn_meta():
    return {r["ecephys_session_id"]: r for r in csv.DictReader(open(P17 / "meta/ecephys_sessions.csv"))}


def inv(s):
    p = P17 / "inv" / f"{s}.json"
    return json.loads(p.read_text()) if p.exists() else None


def assign():
    """Eligibility-only walk of the pre-drawn orders. Refuses to rewrite."""
    if SETS.exists():
        raise SystemExit("sets17.json exists")
    r = rule(); sp = r["split"]; vm = vbn_meta(); bad = set(r["excluded_sessions_abnormal_activity"])
    out = {"pretrain": [], "dev": [], "locked": [], "skipped": {}, "mouse": {}}
    for s in sp["bo11_pretrain"]:
        out["pretrain"].append(s); out["mouse"][s] = f"bo:{s}"
    n = {"locked": 0, "dev": 0}
    for s in sp["fc_order"]:
        i = inv(s)
        if not i or i["status"] != "ok":
            out["skipped"][s] = i["status"] if i else "missing"; continue
        g = "locked" if n["locked"] < 6 else "dev" if n["dev"] < 4 else "pretrain"
        n[g] = n.get(g, 0) + 1; out[g].append(s); out["mouse"][s] = f"fc:{s}"
    by_m = {}
    for sid, row in vm.items():
        if sid not in bad:
            by_m.setdefault(row["mouse_id"], []).append(sid)
    n = {"locked": 0, "dev": 0}
    for m in sp["vbn_order"]:
        ss = sorted(by_m.get(m, []))
        oks = [s for s in ss if (inv(s) or {}).get("status") == "ok"]
        if len(oks) < 2:
            g = "pretrain"
            for s in ss:
                if s not in oks:
                    out["skipped"][s] = (inv(s) or {}).get("status", "missing")
            ss = oks
        else:
            g = "locked" if n["locked"] < 16 else "dev" if n["dev"] < 8 else "pretrain"
            n[g] = n.get(g, 0) + 1
        for s in ss:
            out[g].append(s); out["mouse"][s] = f"vbn:{m}"
    for m in sp["vbn_pretrain_only"]:
        for s in sorted(by_m.get(m, [])):
            if (inv(s) or {}).get("status") == "ok":
                out["pretrain"].append(s); out["mouse"][s] = f"vbn:{m}"
            else:
                out["skipped"][s] = (inv(s) or {}).get("status", "missing")
    out["n_mice"] = {g: len({out["mouse"][s] for s in out[g]}) for g in ("pretrain", "dev", "locked")}
    out["n_sessions"] = {g: len(out[g]) for g in ("pretrain", "dev", "locked")}
    SETS.write_text(json.dumps(out, indent=1) + "\n"); print(out["n_mice"], out["n_sessions"], len(out["skipped"]), "skipped")


def layer_of(probe, vpos, area_ix):
    layer = np.zeros(len(vpos), int); rel = np.full(len(vpos), 0.5)
    for p in np.unique(probe):
        m = (probe == p) & (area_ix >= 0)
        if m.sum() < 3:
            continue
        v = vpos[m]; top, bot = v.max(), v.min(); rr = (top - v) / max(top - bot, 1e-6)
        rel[np.flatnonzero(m)] = rr; layer[np.flatnonzero(m)] = np.minimum((rr * 3).astype(int), 2)
    return layer, rel


def feats_groups(area, probe, vpos, fr, narrow):
    from edge.phase16.shared import unit_groups
    a = np.array([AREAS.index(x) if x in AREAS else -1 for x in area])
    layer, rel = layer_of(np.asarray(probe).astype(str), np.asarray(vpos, float), a)
    g = unit_groups(a, layer, narrow.astype(int))
    F = np.zeros((len(a), N_FEAT), np.float32)
    F[np.arange(len(a)), np.where(a >= 0, a, 6)] = 1
    F[np.arange(len(a)), 7 + layer] = 1
    F[np.arange(len(a)), 10 + narrow.astype(int)] = 1
    F[:, 12] = rel; F[:, 13] = np.log10(np.maximum(np.asarray(fr, float), 0.05))
    return g, F


def vocab():
    """Fixed class lists per task (stimulus metadata only). VBN image names per image set."""
    V = {"SG_sf5": [2, 4, 8, 16, 32], "DG_orientation8": [0, 45, 90, 135, 180, 225, 270, 315], "NS_image118": list(range(118))}
    vm = vbn_meta()
    lab = {}
    for p in sorted((P17).glob("s_*.npz")):
        s = p.stem[2:]
        with np.load(p) as z:
            for t in FC_TASKS + VBN_TASKS:
                if f"{t}_y" in z:
                    name = f"vbn_img_{vm[s]['image_set']}" if t == "vbn_img" else t
                    lab.setdefault(name, set()).update(z[f"{t}_y"].tolist())
    for t, v in lab.items():
        V[t] = sorted(v)
    (P17 / "vocab17.json").write_text(json.dumps(V, indent=0) + "\n")
    return V


def save_task(d, t, X, y, V):
    cls = V[t]; ix = {c: i for i, c in enumerate(cls)}
    keep = np.array([v in ix for v in y]); yi = np.array([ix[v] for v in np.asarray(y)[keep]], np.int16)
    np.save(d / f"{t}_X.npy", np.ascontiguousarray(X[keep])); np.save(d / f"{t}_y.npy", yi)
    return int(keep.sum())


def prep(s, sets, V):
    from edge.phase16.data16 import load_block
    from edge.phase15.xanimal import unit_groups as xg
    d = CACHE / s; d.mkdir(parents=True, exist_ok=True)
    grp = next(g for g in ("pretrain", "dev", "locked") if s in sets[g])
    meta = {"session": s, "mouse": sets["mouse"][s], "set": grp, "tasks": {}}
    if sets["mouse"][s].startswith("bo:"):
        for t, b in BO_TASKS.items():
            C, y, units = load_block(s, t)
            X = C.reshape(C.shape[0], C.shape[1], 25, 2).sum(3).clip(0, 255).astype(np.uint8)
            meta["tasks"][t] = save_task(d, t, X, np.array(V[t])[y].tolist(), V)
        narrow = xg({"unit_area": units["area"], "unit_probe": units["probe"], "unit_vpos": units["vpos"], "wave": units["wave"]})["type"]
        g, F = feats_groups(units["area"], units["probe"], units["vpos"], units["firing_rate"], narrow)
    else:
        vm = vbn_meta()
        with np.load(P17 / f"s_{s}.npz") as z:
            narrow = np.nan_to_num(z["unit_wdur"], nan=1.0) < 0.4
            g, F = feats_groups(z["unit_area"], z["unit_probe"], z["unit_vpos"], z["unit_firing_rate"], narrow)
            for t in FC_TASKS + VBN_TASKS:
                if f"{t}_counts" not in z:
                    continue
                name = f"vbn_img_{vm[s]['image_set']}" if t == "vbn_img" else t
                meta["tasks"][name] = save_task(d, name, z[f"{t}_counts"], z[f"{t}_y"].tolist(), V)   # labels are strings
            if z["unl_counts"].shape[0] > 0:
                np.save(d / "unl.npy", np.ascontiguousarray(z["unl_counts"])); meta["unl_bins"] = int(z["unl_counts"].shape[0])
    # label-free per-unit statistics over every stored window
    s1 = np.zeros(len(g)); s2 = np.zeros(len(g)); n = 0
    for t in meta["tasks"]:
        X = np.load(d / f"{t}_X.npy", mmap_mode="r")
        for i in range(0, len(X), 2000):
            b = np.asarray(X[i:i + 2000], np.float64); s1 += b.sum((0, 2)); s2 += (b ** 2).sum((0, 2)); n += b.shape[0] * b.shape[2]
    mu = s1 / n; sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0)) + 1e-3
    np.savez(d / "units.npz", groups=g, feats=F, mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    meta["n_units"] = int(len(g)); (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main(arg):
    if arg == "assign":
        return assign()
    sets = json.loads(SETS.read_text())
    V = json.loads((P17 / "vocab17.json").read_text()) if (P17 / "vocab17.json").exists() else vocab()
    todo = [s for g in ("pretrain", "dev", "locked") for s in sets[g]] if arg == "all" else [arg]
    for s in todo:
        if (CACHE / s / "meta.json").exists():
            continue
        m = prep(s, sets, V); print(s, m["set"], m["n_units"], m["tasks"], flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT)); main(sys.argv[1])
