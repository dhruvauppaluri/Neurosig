"""Spike-free noise surrogates and noise-only false detections (rule: reports/phase16/noise_rule.json).

    PYTHONPATH=. data/ibl-venv/bin/python scripts/phase16/noise16.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.phase5.data import load_window
from scripts.phase5.detectors import filter_causal
from scripts.phase16 import hybrid16 as H
from scripts.phase16.detectors16 import D16, V2, V21, candidates, coords3, front_end, gate_and_merge

OUT = ROOT / "reports" / "phase16" / "noise_fd_dev.json"
RULE = ROOT / "reports" / "phase16" / "noise_rule.json"
CTL = {"v2.1": D16(), "ctl_t3.5": D16(base=V21.replace(threshold_sigma=3.5)),
       "ctl_t3.75": D16(base=V21.replace(threshold_sigma=3.75))}


def phase_surrogate(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same random phase per frequency on every contact: keeps auto- and cross-spectra, destroys spike alignment."""
    n = v.shape[0]
    x = np.fft.rfft(v - v.mean(axis=0), axis=0)
    ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=x.shape[0]))
    ph[0] = 1.0
    if n % 2 == 0:
        ph[-1] = 1.0
    return np.fft.irfft(x * ph[:, None], n=n, axis=0) + v.mean(axis=0)


def resolve(name: str) -> D16:
    if name in CTL:
        return CTL[name]
    return H.resolve(name)[1]


def noise_window(args) -> dict:
    path, spec, names, models = args
    w = load_window(path)
    rng = np.random.default_rng([909, int(spec["t0_s"] * 1000), int(spec["pid"][:8], 16)])
    sur = phase_surrogate(w["voltages_uv"], rng)
    coords = coords3(w["coordinates_um"], sur.shape[1])
    dur = w["duration_s"]
    filt_s, filt_o = filter_causal(sur, V2), filter_causal(w["voltages_uv"], V2)
    fe_s = front_end(sur, D16(two_stage=True), w["coordinates_um"], filt_s)
    fe_o = front_end(w["voltages_uv"], D16(two_stage=True), w["coordinates_um"], filt_o)
    out = {"session": spec["session"], "duration_s": dur,
           "sigma_ratio": float(np.median(fe_s["sd"] / fe_o["sd"])), "fd": {}}
    cache = {}
    for n in names:
        cfg = resolve(n)
        key = (cfg.base.threshold_sigma, cfg.two_stage)
        if key not in cache:
            cache[key] = candidates(fe_s, cfg)
        cands = cache[key]
        model = H._model_for(models, spec["session"], n.partition("@")[0]) if cfg.two_stage else None
        scores = H._sub_scores(fe_s, cands, cfg, model) if cfg.two_stage else None
        out["fd"][n] = len(gate_and_merge(cands, scores, cfg, coords)) / dur
    ev_o = gate_and_merge(candidates(fe_o, D16()), None, D16(), coords)
    out["v21_events_per_s_original"] = len(ev_o) / dur
    return out


def main():
    from scripts.phase16 import hybrid23 as M
    t0 = time.time()
    r = M.rule()
    jl, _ = M.jobs(M.dev_specs())
    seed_tr, seed_ev = r["dev"]["training_seed"], r["dev"]["eval_seed"]
    print(f"{len(jl)} windows; training LOSO gates", flush=True)
    # v2.2 recipe (original labels, 3-contact logistic) and v2.3 (original labels, MLP) need the original-label data
    import scripts.phase16.hybrid23 as h23
    with ProcessPoolExecutor(max_workers=H.WORKERS) as ex:
        data_a = list(ex.map(h23.train_window5, [(p, s, lib, 100, seed_tr, False) for p, s, lib in jl]))
    # train(..., corrected=True, data=...) is the generic LOSO fitter; with data_a the labels are the original ones
    lo_a, _ = h23.train(jl, seed_tr, loso=True, corrected=True, kinds=("lr", "mlp"), data=data_a)
    lo_b, _ = h23.train(jl, seed_tr, loso=True, corrected=True, kinds=("lr", "mlp"))
    models = {"TS_lrA": lo_a["lr"], "TS_mlp": lo_a["mlp"], "TS_lrB": lo_b["lr"], "TS_mlpB": lo_b["mlp"]} | M.v22_models()
    print(f"  trained ({time.time() - t0:.0f}s)", flush=True)
    th_lr = [float(x) for x in np.arange(-2.0, 4.01, 0.5)]
    th_mlp = [float(x) for x in np.arange(-4.0, 3.01, 0.5)]
    gate_names = ([H.ts_name("TS_lrA", t) for t in th_lr] + [H.ts_name("TS_lrB", t) for t in th_lr]
                  + [H.ts_name("TS_mlp", t) for t in th_mlp] + [H.ts_name("TS_mlpB", t) for t in th_mlp] + [M.V22])
    names = list(CTL) + gate_names
    res = H.evaluate(jl, names, 100, seed_ev, None, models)
    print(f"  hybrid done ({time.time() - t0:.0f}s)", flush=True)
    with ProcessPoolExecutor(max_workers=H.WORKERS) as ex:
        nz = list(ex.map(noise_window, [(p, s, names, models) for p, s, _ in jl]))
    dur = sum(x["duration_s"] for x in nz)
    table = {}
    idx = np.arange(len(res))
    for n in names:
        e = {"noise_fd_per_s": sum(x["fd"][n] * x["duration_s"] for x in nz) / dur}
        s = H.summarize_config(res, n)
        e |= {"primary_corrected_3to5": s["primary_corrected_3to5"], "hybrid_fd_per_s": s["fd_per_s"],
              "corrected_by_bin": s["corrected_by_bin"]}
        table[n] = e
    val = {"sigma_ratio_median": float(np.median([x["sigma_ratio"] for x in nz])),
           "sigma_ratio_p5_p95": np.percentile([x["sigma_ratio"] for x in nz], [5, 95]).tolist(),
           "v21_noise_fd_per_s": table["v2.1"]["noise_fd_per_s"],
           "v21_events_per_s_original": float(np.mean([x["v21_events_per_s_original"] for x in nz]))}
    OUT.write_text(json.dumps({"rule": RULE.name, "n_windows": len(nz), "seconds": time.time() - t0, "validation": val,
                               "table": table}, indent=1))
    print(json.dumps(val, indent=1))
    for n, e in table.items():
        if "@" in n and float(n.split("@")[1]) % 1:
            continue
        print(f"{n:14s} noiseFD {e['noise_fd_per_s']:7.1f}  " + (f"recall {e['primary_corrected_3to5']:.3f}  hybFD {e['hybrid_fd_per_s']:.1f}" if "primary_corrected_3to5" in e else ""))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
