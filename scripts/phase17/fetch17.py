"""Phase 17: stream one Functional Connectivity or Visual Behavior Neuropixels session from Allen's public S3 (remfile,
no full download) and keep a compact cache (run in the cluster's fetch-venv: numpy, h5py, remfile).

Kept per session (data/phase17/s_<session>.npz):
  units   good VIS units only: quality == good AND isi_violations < 0.5 AND amplitude_cutoff < 0.1 AND presence_ratio > 0.9
          (unit_id, unit_area, unit_probe, unit_vpos, unit_firing_rate, unit_wdur = waveform_duration in ms)
  tasks   uint8 spike counts in 10 ms bins over 0..250 ms after onset, plus the raw label and onset time
          FC : fc_dg4   drifting_gratings_75_repeats, label = orientation
               fc_gabor gabors, label = (x_position, y_position)       fc_flash  flashes, label = color
          VBN: vbn_img  image presentations (not omitted), label = image_name, plus 'active' flag
               vbn_gabor gabor_20_deg_250ms, label = (position_x, position_y)   vbn_flash flash_250ms, label = color
  unl     continuous 10 ms counts over spontaneous blocks, at most 600 s (self-supervised pretraining)
Usage: fetch17.py <fc|vbn> <session_id>   -> data/phase17/s_<id>.npz and data/phase17/inv/<id>.json
"""
import json, sys, time
from pathlib import Path
import h5py, numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/phase17"; INV = OUT / "inv"
BIN, NB, UNL_MAX = 0.010, 25, 600.0
URL = {"fc": "https://allen-brain-observatory.s3.amazonaws.com/visual-coding-neuropixels/ecephys-cache/session_{s}/session_{s}.nwb",
       "vbn": "https://visual-behavior-neuropixels-data.s3.us-west-2.amazonaws.com/visual-behavior-neuropixels/behavior_ecephys_sessions/{s}/ecephys_session_{s}.nwb"}
TASKS = {"fc": {"fc_dg4": ("drifting_gratings_75_repeats_presentations", ("orientation",)),
                "fc_gabor": ("gabors_presentations", ("x_position", "y_position")),
                "fc_flash": ("flashes_presentations", ("color",))},
         "vbn": {"vbn_img": ("Natural_Images", ("image_name",)),
                 "vbn_gabor": ("gabor_20_deg_250ms_presentations", ("position_x", "position_y")),
                 "vbn_flash": ("flash_250ms_presentations", ("color",))}}


def strs(x):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in x[:]])


def col(g, c):
    v = g[c][:]
    if v.dtype.kind in "fiub":
        return v.astype(float)
    s = strs(g[c])
    try:
        return s.astype(float)
    except ValueError:
        return s


def win_counts(s, onsets):
    edges = onsets[:, None] + np.arange(NB + 1) * BIN
    ix = np.searchsorted(s, edges.ravel()).reshape(edges.shape)
    return np.minimum(np.diff(ix, axis=1), 255).astype(np.uint8)


def unl_edges(iv):
    if "spontaneous_presentations" not in iv:
        return np.zeros(0)
    g = iv["spontaneous_presentations"]; out, tot = [], 0.0
    for a, b in sorted(zip(g["start_time"][:], g["stop_time"][:]), key=lambda x: x[1] - x[0], reverse=True):
        d = min(b - a, UNL_MAX - tot)
        if d < 1.0:
            continue
        out.append(np.arange(a, a + d, BIN)); tot += d
        if tot >= UNL_MAX:
            break
    return np.concatenate(out) if out else np.zeros(0)


def _process(f, kind, sess):
    iv = f["intervals"]
    el = f["general/extracellular_ephys/electrodes"]
    eid = el["id"][:]; loc = strs(el["location"]); vpos = el["probe_vertical_position"][:]
    pid = el["probe_id"][:] if "probe_id" in el else strs(el["group_name"])
    e_ix = {int(e): i for i, e in enumerate(eid)}
    u = f["units"]
    ui = np.array([e_ix.get(int(p), -1) for p in u["peak_channel_id"][:]])
    good = (strs(u["quality"]) == "good") & (u["isi_violations"][:] < 0.5) & (u["amplitude_cutoff"][:] < 0.1) & (u["presence_ratio"][:] > 0.9)
    vis = np.flatnonzero((ui >= 0) & np.char.startswith(loc[np.maximum(ui, 0)], "VIS") & good)
    if len(vis) < 20:
        return {"status": f"skipped: {len(vis)} good visual units", "n_vis_good_units": int(len(vis))}
    stim = {}
    for t, (name, cols) in TASKS[kind].items():
        key = name if name in iv else next((k for k in iv if k.startswith(name) and k.endswith("_presentations")), None)
        if key is None:
            continue
        g = iv[key]; st = g["start_time"][:]; keep = np.ones(len(st), bool)
        lab = [col(g, c) for c in cols]
        if t == "vbn_img":
            keep &= ~col(g, "omitted").astype(bool) if "omitted" in g else keep
            keep &= lab[0] != "omitted"
        if len(cols) == 1 and lab[0].dtype.kind == "f":
            keep &= np.isfinite(lab[0])
        d = {"start": st[keep], "y": np.array(["_".join(str(l[i]) for l in lab) for i in np.flatnonzero(keep)]), "key": key}
        if t == "vbn_img" and "active" in g:
            d["active"] = col(g, "active").astype(bool)[keep]
        o = np.argsort(d["start"], kind="stable")
        stim[t] = {k: (v[o] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    ue = unl_edges(iv)
    counts = {t: np.zeros((len(v["start"]), len(vis), NB), np.uint8) for t, v in stim.items()}
    unl = np.zeros((max(len(ue) - 1, 0), len(vis)), np.uint8)
    sti = u["spike_times_index"][:]; starts = np.concatenate([[0], sti[:-1]]); sp = u["spike_times"]
    blocks, cur = [], [vis[0]]
    for x in vis[1:]:
        if x == cur[-1] + 1 and len(cur) < 64:
            cur.append(x)
        else:
            blocks.append(cur); cur = [x]
    blocks.append(cur)
    for b in blocks:
        lo, hi = int(starts[b[0]]), int(sti[b[-1]]); arr = sp[lo:hi]
        for x in b:
            j = int(np.searchsorted(vis, x)); s = np.sort(arr[int(starts[x]) - lo:int(sti[x]) - lo])
            for t, v in stim.items():
                counts[t][:, j] = win_counts(s, v["start"])
            if len(ue) > 1:
                ix = np.searchsorted(s, ue); unl[:, j] = np.minimum(np.diff(ix), 255)
    unit = {"id": u["id"][:][vis], "area": loc[ui[vis]], "probe": np.asarray(pid)[ui[vis]].astype(str), "vpos": vpos[ui[vis]],
            "firing_rate": u["firing_rate"][:][vis], "wdur": u["waveform_duration"][:][vis] if "waveform_duration" in u else np.full(len(vis), np.nan)}
    if len(ue) > 1:   # drop gap bins between spontaneous blocks (edges are concatenated per block)
        unl = unl[np.diff(ue) < BIN * 1.5]
    arrays = {f"unit_{k}": v for k, v in unit.items()} | {f"{t}_counts": c for t, c in counts.items()} | {"unl_counts": unl}
    for t, v in stim.items():
        arrays |= {f"{t}_y": v["y"], f"{t}_start": v["start"]} | ({f"{t}_active": v["active"]} if "active" in v else {})
    tmp = OUT / f"s_{sess}.tmp.npz"; np.savez_compressed(tmp, **arrays); tmp.rename(OUT / f"s_{sess}.npz")
    return {"status": "ok", "kind": kind, "n_vis_good_units": int(len(vis)), "areas": sorted(set(unit["area"].tolist())),
            "trials": {t: int(len(v["start"])) for t, v in stim.items()}, "classes": {t: int(len(set(v["y"]))) for t, v in stim.items()},
            "keys": {t: v["key"] for t, v in stim.items()}, "unl_s": round(len(unl) * BIN, 1)}


def main(kind, sess):
    import remfile
    OUT.mkdir(parents=True, exist_ok=True); INV.mkdir(exist_ok=True)
    if (INV / f"{sess}.json").exists() and json.loads((INV / f"{sess}.json").read_text())["status"] == "ok":
        print("done already"); return
    t = time.time(); r = None
    for attempt in range(3):
        try:
            rf = remfile.File(URL[kind].format(s=sess), _min_chunk_size=4 << 20, _max_threads=8, _max_chunk_size=64 << 20)
            with h5py.File(rf, "r") as f:
                r = _process(f, kind, sess)
            break
        except Exception as e:  # noqa: BLE001
            r = {"status": f"failed: {type(e).__name__}: {str(e)[:160]}"}; time.sleep(30)
    r |= {"session": sess, "seconds": round(time.time() - t)}
    (INV / f"{sess}.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, default=str)[:600])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
