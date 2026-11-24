"""Hybrid ground truth for the spike detector: real recordings plus injected spikes at known times.

Why: the IBL sorter output is not ground truth (it omits small and multi-unit spikes), so "recall against the
sorter" cannot say how many real spikes the detector loses. Here the truth is exact because we put the spikes in.

Method
  1. Template library. For each insertion, collect sorter spikes of every unit across all cached windows of that
     insertion (probe-clock times), re-align each spike to its trough on the unit's peak contact, drop spikes with
     another sorter spike within 1.5 ms, and take the per-sample median over spikes. Median keeps one unit's
     footprint and rejects the neighbours that occasionally overlap. A rank-3 SVD removes residual noise.
     Templates are therefore realistic 32-contact spatiotemporal footprints at this probe's geometry.
  2. Injection. Add scaled copies at random times into windows of the same insertion, at the template's native
     contacts. The target amplitude is set on the *filtered* signal: the trough, in units of that contact's noise
     sigma (v2 filter, median CAR; sigma from the untouched window), so "5 sigma" means what the detector sees.
  3. Truth. Time = the trough of the filtered template; contact = the one with the largest sigma-normalised trough
     (the same criterion the cross-contact merge uses), so contact ambiguity is removed from the truth.
  4. Control. The identical scoring on the untouched window gives the chance rate of hitting an injected-spike
     location with a real event; reported next to every recall.

Scoring is one-to-one optimal matching within 1 ms and a contact radius (60/100/150 um). False detections are events
that match neither an injected spike (60 um) nor a sorter spike (60 um); background spikes the sorter omitted count
against the detector, so absolute FD/s is pessimistic; compare configs on the same footing, not against zero.

Only the development sessions (A-D) are used here. The locked sessions E-H are not touched.

    .venv/bin/python scripts/phase7/hybrid.py --splits calibration selection heldout
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.data import CACHE, load_window, manifest_windows, window_path
from scripts.phase5.detectors import P5Config, filter_causal, run_detector
from scripts.phase5.metrics import match_optimal

FS = 30_000.0
PRE, POST = 30, 60            # template span: 90 samples (3 ms)
PAD_BEFORE, PAD_AFTER = 40, 120
MIN_SPIKES = 60
ISO_SAMPLES = 45               # 1.5 ms
TOL_SAMPLES = 30               # 1 ms matching tolerance
MERGE_SAMPLES = 15             # 0.5 ms merge window
RADII_UM = (60.0, 100.0, 150.0)
AMP_EDGES = [2.5, 3.0, 4.0, 5.0, 7.0, 12.0]
V2 = P5Config(highpass_hz=200.0, lowpass_hz=4500.0)

CONFIGS = {
    "v2": V2,
    "v2_thr3.5": V2.replace(threshold_sigma=3.5),
    "v2_thr3.0": V2.replace(threshold_sigma=3.0),
    "v2_merge_0.25ms": V2.replace(merge_ms=0.25),
    "v2_no_merge": V2.replace(merge_ms=0.0),
    "v2_nms_60um": V2.replace(merge="nms", merge_radius_um=60.0),
    "v2_nms_100um": V2.replace(merge="nms", merge_radius_um=100.0),
    "v2_nms_150um": V2.replace(merge="nms", merge_radius_um=150.0),
    "v2_artifact_off": V2.replace(artifact_channel_fraction=2.0),
    "v2_spatial_w0.5": V2.replace(spatial_weight=0.5, spatial_radius_um=40.0),
}


# --------------------------------------------------------------------- library
def _detrend(snip: np.ndarray) -> np.ndarray:
    """Subtract a line through the means of the first and last 8 samples (per contact)."""
    a, b = snip[:8].mean(axis=0), snip[-8:].mean(axis=0)
    ramp = np.linspace(0.0, 1.0, snip.shape[0])[:, None]
    return snip - (a + (b - a) * ramp)


def denoise(template: np.ndarray, rank: int = 3, edge: int = 8) -> np.ndarray:
    u, s, vt = np.linalg.svd(template, full_matrices=False)
    t = (u[:, :rank] * s[:rank]) @ vt[:rank]
    taper = np.ones(t.shape[0])
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, edge)))
    taper[:edge], taper[-edge:] = ramp, ramp[::-1]
    return t * taper[:, None]


def build_library(pid8: str, min_spikes: int = MIN_SPIKES) -> list[dict]:
    snippets: dict[int, list[np.ndarray]] = {}
    for f in sorted(CACHE.glob(f"{pid8}_*.npz")):
        w = load_window(f)
        if w["sync_version"] < 3 or len(w["sorter_times_s"]) == 0:
            continue
        v, fs = w["voltages_uv"], w["fs"]
        st = np.rint(w["sorter_times_s"] * fs).astype(np.int64)
        cl, ch = np.asarray(w["sorter_clusters"]), np.asarray(w["sorter_local_channel"], dtype=int)
        order = np.argsort(st)
        gap_prev = np.full(len(st), 10 ** 9)
        gap_next = np.full(len(st), 10 ** 9)
        gap_prev[order[1:]] = np.diff(st[order])
        gap_next[order[:-1]] = np.diff(st[order])
        iso = (gap_prev > ISO_SAMPLES) & (gap_next > ISO_SAMPLES)
        for i in np.flatnonzero(iso):
            t, c = int(st[i]), int(ch[i])
            if t - PRE - 12 < 0 or t + POST + 12 > v.shape[0]:
                continue
            lo = t - 6
            a = lo + int(np.argmin(v[lo:t + 7, c] - np.median(v[t - PRE - 12:t - 12, c])))
            if a - PRE < 0 or a + POST > v.shape[0]:
                continue
            snippets.setdefault(int(cl[i]), []).append(_detrend(v[a - PRE:a + POST]))
    library = []
    for cluster, snips in snippets.items():
        if len(snips) < min_spikes:
            continue
        tmpl = denoise(np.median(np.stack(snips), axis=0))
        library.append({"cluster": cluster, "n": len(snips), "template": tmpl,
                        "peak_uv": float(-tmpl.min()), "peak_channel": int(np.argmin(tmpl.min(axis=0)))})
    return library


# ------------------------------------------------------------------- injection
def filtered_response(template: np.ndarray, cfg: P5Config) -> np.ndarray:
    pad = np.zeros((PAD_BEFORE + template.shape[0] + PAD_AFTER, template.shape[1]))
    pad[PAD_BEFORE:PAD_BEFORE + template.shape[0]] = template
    return filter_causal(pad, cfg)


def inject(voltages: np.ndarray, library: list[dict], sigma: np.ndarray, cfg: P5Config,
           rng: np.random.Generator, n_inj: int, amp_range=(AMP_EDGES[0], AMP_EDGES[-1]),
           min_gap: int = 90) -> tuple[np.ndarray, dict]:
    """Return (hybrid voltages, truth). Truth samples/contacts refer to the filtered-signal trough."""
    n = voltages.shape[0]
    resp = []
    for u in library:
        ft = filtered_response(u["template"], cfg)
        norm = (-ft.min(axis=0)) / sigma
        c = int(np.argmax(norm))
        resp.append({"contact": c, "a_native": float(norm[c]),
                     "peak_offset": int(np.argmin(ft[:, c])) - PAD_BEFORE})
    hybrid = voltages.copy()
    times, taken = [], []
    lo_edge, hi_edge = 150, n - PRE - POST - PAD_AFTER - 10
    for _ in range(n_inj * 20):
        if len(times) >= n_inj:
            break
        t = int(rng.integers(lo_edge, hi_edge))
        if all(abs(t - s) >= min_gap for s in taken):
            taken.append(t)
            times.append(t)
    t_s, t_c, t_a, t_u = [], [], [], []
    for start in times:
        k = int(rng.integers(len(library)))
        amp = float(rng.uniform(*amp_range))
        scale = amp / resp[k]["a_native"]
        hybrid[start:start + library[k]["template"].shape[0]] += scale * library[k]["template"]
        t_s.append(start + resp[k]["peak_offset"])
        t_c.append(resp[k]["contact"])
        t_a.append(amp)
        t_u.append(k)
    return hybrid, {"sample": np.array(t_s, dtype=np.int64), "contact": np.array(t_c, dtype=int),
                    "amp": np.array(t_a), "unit": np.array(t_u, dtype=int)}


# --------------------------------------------------------------------- scoring
def _match(ev_s, ev_c, tr_s, tr_c, dist, radius):
    hit = np.zeros(len(tr_s), dtype=bool)
    used = np.zeros(len(ev_s), dtype=bool)
    if len(ev_s) and len(tr_s):
        allowed = dist[np.ix_(ev_c, tr_c)] <= radius
        pairs = match_optimal(ev_s, tr_s, TOL_SAMPLES, allowed)
        for d, r, _ in pairs:
            hit[r] = True
            used[d] = True
    return hit, used


def score_events(events, truth, dist, ref_s, ref_c, duration_s) -> dict:
    ev_s = np.array([e.sample for e in events], dtype=np.int64)
    ev_c = np.array([e.channel for e in events], dtype=int)
    out = {}
    used60 = None
    for r in RADII_UM:
        hit, used = _match(ev_s, ev_c, truth["sample"], truth["contact"], dist, r)
        out[f"hit{int(r)}"] = hit
        if r == RADII_UM[0]:
            used60 = used
    rest = ~used60
    if len(ref_s) and rest.any():
        _, used_ref = _match(ev_s[rest], ev_c[rest], ref_s, ref_c, dist, RADII_UM[0])
        # used_ref indexes into the 'rest' events
        n_fd = int(rest.sum() - used_ref.sum())
    else:
        n_fd = int(rest.sum())
    out["fd_per_s"] = n_fd / duration_s
    out["n_events"] = int(len(ev_s))
    return out


def process_window(args) -> dict:
    path, spec, library, n_inj, seed, config_names = args
    w = load_window(path)
    cfg0 = CONFIGS["v2"]
    fs, dur = w["fs"], w["duration_s"]
    pos = np.asarray(w["coordinates_um"])[:, :3]
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    base_run = run_detector(w["voltages_uv"], cfg0, w["coordinates_um"])
    rng = np.random.default_rng([seed, int(spec["t0_s"] * 1000), int(spec["pid"][:8], 16)])
    hybrid, truth = inject(w["voltages_uv"], library, base_run["sigma"], cfg0, rng, n_inj)
    ref_s = np.rint(w["sorter_times_s"] * fs).astype(np.int64)
    ref_c = np.asarray(w["sorter_local_channel"], dtype=int)
    # collision flag: a sorter spike within the 0.5 ms merge window of the injected spike (any contact)
    coll = np.zeros(len(truth["sample"]), dtype=bool)
    if len(ref_s):
        srt = np.sort(ref_s)
        a = np.searchsorted(srt, truth["sample"] - MERGE_SAMPLES)
        b = np.searchsorted(srt, truth["sample"] + MERGE_SAMPLES, side="right")
        coll = b > a
    out = {"session": spec["session"], "split": spec["split"], "duration_s": dur,
           "amp": truth["amp"], "collision": coll, "configs": {}}
    caches_h, caches_o = {}, {}
    for name in config_names:
        cfg = CONFIGS[name]
        key = (cfg.highpass_hz, cfg.lowpass_hz)
        if key not in caches_h:
            caches_h[key] = filter_causal(hybrid, cfg)
            caches_o[key] = filter_causal(w["voltages_uv"], cfg)
        hyb = run_detector(hybrid, cfg, w["coordinates_um"], filtered_cache=caches_h[key])
        org = run_detector(w["voltages_uv"], cfg, w["coordinates_um"], filtered_cache=caches_o[key])
        sh = score_events(hyb["events"], truth, dist, ref_s, ref_c, dur)
        so = score_events(org["events"], truth, dist, ref_s, ref_c, dur)
        out["configs"][name] = {**{k: sh[k] for k in sh}, "control_hit60": so["hit60"],
                                "control_hit100": so["hit100"], "control_hit150": so["hit150"],
                                "orig_fd_per_s": so["fd_per_s"], "orig_n_events": so["n_events"]}
    return out


# ------------------------------------------------------------------ aggregation
def corrected(hit: np.ndarray, control: np.ndarray) -> float | None:
    """Chance-corrected recall: (recall - control) / (1 - control). The control is the rate at which the untouched
    recording already has an event at the injected spike's place and time, so raw recall overstates detection."""
    if len(hit) == 0:
        return None
    r, c = float(np.mean(hit)), float(np.mean(control))
    return (r - c) / (1.0 - c) if c < 1.0 else None


def aggregate(results: list[dict], config_names: list[str]) -> dict:
    amp = np.concatenate([r["amp"] for r in results])
    coll = np.concatenate([r["collision"] for r in results])
    dur = sum(r["duration_s"] for r in results)
    bins = np.digitize(amp, AMP_EDGES[1:-1])
    summary = {"n_injected": int(len(amp)), "duration_s": dur, "collision_fraction": float(coll.mean()),
               "amp_edges": AMP_EDGES, "configs": {}}
    for name in config_names:
        cat = lambda k: np.concatenate([r["configs"][name][k] for r in results])
        entry = {"fd_per_s": float(np.mean([r["configs"][name]["fd_per_s"] for r in results])),
                 "orig_fd_per_s": float(np.mean([r["configs"][name]["orig_fd_per_s"] for r in results])),
                 "events_per_s": float(sum(r["configs"][name]["n_events"] for r in results) / dur)}
        for rad in RADII_UM:
            h, c = cat(f"hit{int(rad)}"), cat(f"control_hit{int(rad)}")
            entry[f"recall{int(rad)}"] = float(h.mean())
            entry[f"control{int(rad)}"] = float(c.mean())
            entry[f"corrected{int(rad)}"] = corrected(h, c)
            entry[f"recall{int(rad)}_by_amp"] = [float(h[bins == i].mean()) if (bins == i).any() else None
                                                 for i in range(len(AMP_EDGES) - 1)]
            entry[f"corrected{int(rad)}_by_amp"] = [corrected(h[bins == i], c[bins == i]) if (bins == i).any() else None
                                                    for i in range(len(AMP_EDGES) - 1)]
        h60, c60 = cat("hit60"), cat("control_hit60")
        entry["corrected60_isolated"] = corrected(h60[~coll], c60[~coll])
        entry["corrected60_colliding"] = corrected(h60[coll], c60[coll])
        sess = np.concatenate([[r["session"]] * len(r["amp"]) for r in results])
        entry["by_session_corrected60"] = {s: corrected(h60[sess == s], c60[sess == s]) for s in sorted(set(sess))}
        h150, c150 = cat("hit150"), cat("control_hit150")
        entry["by_session_corrected150"] = {s: corrected(h150[sess == s], c150[sess == s]) for s in sorted(set(sess))}
        summary["configs"][name] = entry
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["calibration", "selection", "heldout"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--n-inj", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "reports" / "phase7" / "hybrid_v2.json"))
    a = ap.parse_args()

    specs = [s for sp in a.splits for s in manifest_windows(sp)]
    assert all(s["session"] in "ABCD" for s in specs), "development sessions only"
    libs = {}
    for pid in sorted({s["pid"] for s in specs}):
        libs[pid] = build_library(pid[:8])
        print(f"{pid[:8]}: {len(libs[pid])} units (>= {MIN_SPIKES} isolated spikes); peak trough uV "
              f"median {np.median([u['peak_uv'] for u in libs[pid]]):.0f}", flush=True)
    jobs = []
    for s in specs:
        p = window_path(s["pid"], s["t0_s"], s["duration_s"])
        if p.exists() and libs[s["pid"]]:
            jobs.append((p, s, libs[s["pid"]], a.n_inj, a.seed, a.configs))
    print(f"{len(jobs)} windows x {len(a.configs)} configs, {a.n_inj} injections each", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = []
        for i, r in enumerate(ex.map(process_window, jobs)):
            results.append(r)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    summary = aggregate(results, a.configs)
    summary["seed"], summary["n_inj_per_window"], summary["splits"] = a.seed, a.n_inj, a.splits
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1))

    print(f"\n{summary['n_injected']} injected spikes over {summary['duration_s']:.0f} s; "
          f"{100 * summary['collision_fraction']:.0f}% within 0.5 ms of a sorter spike")
    f = lambda x: float("nan") if x is None else x
    print("\nchance-corrected recall of injected spikes by filtered trough amplitude (sigma), radius 60 um")
    print(f"{'config':18s} " + " ".join(f"{AMP_EDGES[i]:.1f}-{AMP_EDGES[i + 1]:.0f}".rjust(8) for i in range(len(AMP_EDGES) - 1))
          + "  | raw@60 ctrl@60 corr@60 corr@100 corr@150 | isolated colliding | FD/s")
    for name, e in summary["configs"].items():
        by = " ".join(f"{f(x):8.3f}" for x in e["corrected60_by_amp"])
        print(f"{name:18s} {by}  | {e['recall60']:6.3f} {e['control60']:6.3f} {e['corrected60']:7.3f} {e['corrected100']:8.3f} "
              f"{e['corrected150']:8.3f} | {f(e['corrected60_isolated']):8.3f} {f(e['corrected60_colliding']):9.3f} | {e['fd_per_s']:5.0f}")
    print("\nper-session chance-corrected recall, v2 (60 um / 150 um)")
    if "v2" in summary["configs"]:
        e = summary["configs"]["v2"]
        for s in e["by_session_corrected60"]:
            print(f"  {s}: {f(e['by_session_corrected60'][s]):.3f} / {f(e['by_session_corrected150'][s]):.3f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
