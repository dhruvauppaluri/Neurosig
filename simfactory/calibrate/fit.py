"""Direct estimates from the calibration split only, written to reports/simfactory/ibl_v1_direct.json.

refine.py turns them into simfactory/priors/ibl_v1.json: several of these numbers are estimator outputs (for example
correlations with PC1), not simulator parameters.

Inputs are the outputs of extract.py (data/simfactory/extract/*.npz, trajectories.json, and
reports/simfactory/calibration_extract.json). Region values use hierarchical shrinkage:
region -> Cosmos division -> global, with an empirical-Bayes weight w = n_eff / (n_eff + k) at each level.
n_eff = n_units / (1 + (m - 1) * ICC), where ICC is the one-way ANOVA intra-insertion correlation of the key
and m the mean units per insertion in that group. k = within-group variance / between-group variance.

Evidence labels are per group (see payload["evidence"]) and per key (payload["evidence_detail"]).
Keys that could not be estimated keep the placeholder value from simfactory/priors/placeholder.json and are
labelled placeholder. The raw AP noise is not in the public tables, so noise stays placeholder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from simfactory.calibrate import extract as ex
from simfactory.calibrate import splits
from simfactory.prior_set import PRIORS_DIR, load_priors, validate_priors

EXTRACT_DIR = ex.EXTRACT_DIR
REPORT_PATH = ex.REPORT_PATH
OUT_PATH = REPORT_PATH.parent / "ibl_v1_direct.json"
PLACEHOLDER_PATH = PRIORS_DIR / "placeholder.json"
RANK = {"placeholder": 0, "assumed": 1, "inferred": 2, "measured": 3}
STATS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda v: float(np.mean(v)),
    "sd": lambda v: float(np.std(v, ddof=1)),
}


def _clean(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def hierarchical(values: np.ndarray, regions: np.ndarray, divisions: np.ndarray, insertions: np.ndarray,
                 stat: str = "mean") -> dict[str, Any]:
    """Shrunk region, division and global estimates for one key. Values are unit-level (or cell-level)."""
    keep = np.isfinite(np.asarray(values, dtype=float))
    values, regions, divisions, insertions = (np.asarray(a)[keep] for a in (values, regions, divisions, insertions))
    fn = STATS[stat]
    out: dict[str, Any] = {"global": {"value": fn(values), "n_units": int(values.size),
                                      "n_insertions": int(len(set(insertions.tolist())))},
                           "divisions": {}, "regions": {}}
    if values.size < 3:
        return out
    # ICC of insertions within regions: centre each unit on its region mean so that between-region
    # differences do not count as clustering by insertion.
    centred = values.astype(float).copy()
    for reg in set(regions.tolist()):
        sel = regions == reg
        centred[sel] = values[sel] - values[sel].mean()
    icc, _ = ex.anova_icc(centred, insertions)
    within = []
    for reg in set(regions.tolist()):
        v = values[regions == reg]
        if v.size >= 2:
            within.append((v.size - 1, float(np.var(v, ddof=1))))
    within_var = sum(w * x for w, x in within) / max(sum(w for w, _ in within), 1) if within else float(
        np.var(values, ddof=1))

    def level(labels: np.ndarray) -> dict[str, dict[str, Any]]:
        groups: dict[str, dict[str, Any]] = {}
        for g in sorted(set(labels.tolist())):
            sel = labels == g
            n = int(sel.sum())
            n_ins = int(len(set(insertions[sel].tolist())))
            m = n / n_ins
            groups[g] = {"value": fn(values[sel]) if n >= 2 else float("nan"), "n_units": n,
                         "n_insertions": n_ins, "mean_units_per_insertion": m,
                         "effective_n": ex.effective_n(n, m, icc)}
        return groups

    division_raw = level(divisions)
    division_ok = {d: g for d, g in division_raw.items() if np.isfinite(g["value"])}
    global_value = out["global"]["value"]
    # tau^2 is estimated from groups with >= 5 units, as deviations from their parent level, so that a few
    # units cannot inflate the between-group variance. Small groups then shrink toward their parent.
    d_big = [g for g in division_ok.values() if g["n_units"] >= 5]
    d_dev = np.array([g["value"] - global_value for g in d_big]) if len(d_big) >= 2 else np.array(
        [g["value"] - global_value for g in division_ok.values()])
    d_samp = np.array([within_var / max(g["effective_n"], 1e-9) for g in division_ok.values()])
    tau_d = float(np.var(d_dev, ddof=1)) if d_dev.size >= 2 else 0.0
    k_div = ex.shrink_k(within_var, tau_d, float(d_samp.mean()) if d_samp.size else 0.0)
    for d, g in division_ok.items():
        w = ex.shrink_weight(g["effective_n"], k_div)
        out["divisions"][d] = {**g, "weight_to_global": w, "k": k_div,
                               "value_shrunk": float(w * g["value"] + (1 - w) * global_value)}

    region_raw = level(regions)
    region_ok = {r: g for r, g in region_raw.items() if np.isfinite(g["value"]) and r != "root"}
    region_division = {}
    for r in region_ok:
        ds = divisions[regions == r]
        region_division[r] = str(ds[0]) if ds.size else "root"
    r_big = [r for r, g in region_ok.items() if g["n_units"] >= 5 and region_division[r] in division_ok]
    r_dev = np.array([region_ok[r]["value"] - division_ok[region_division[r]]["value"] for r in r_big])
    r_samp = np.array([within_var / max(g["effective_n"], 1e-9) for g in region_ok.values()])
    tau_r = float(np.var(r_dev, ddof=1)) if r_dev.size >= 2 else 0.0
    k_reg = ex.shrink_k(within_var, tau_r, float(r_samp.mean()) if r_samp.size else 0.0)
    for r, g in region_ok.items():
        d = region_division[r]
        parent = out["divisions"].get(d, {}).get("value_shrunk", global_value)
        w = ex.shrink_weight(g["effective_n"], k_reg)
        out["regions"][r] = {**g, "division": d, "weight": w, "k": k_reg,
                             "value_shrunk": float(w * g["value"] + (1 - w) * parent)}
    out["icc"] = icc
    out["within_var"] = within_var
    return out


def build() -> dict[str, Any]:
    placeholder = json.loads(PLACEHOLDER_PATH.read_text())
    extract = json.loads(REPORT_PATH.read_text())
    cal = extract["splits"][splits.CALIBRATION]
    table = np.load(EXTRACT_DIR / "table_units_calibration.npz")
    cells = np.load(EXTRACT_DIR / "table_cells_calibration.npz")
    window = np.load(EXTRACT_DIR / "window_units_calibration.npz")
    trajectories_raw = json.loads((EXTRACT_DIR / "trajectories.json").read_text())["trajectories"]
    manifest_hash = splits.manifest_sha256()

    detail: dict[str, dict[str, str]] = {}

    def note(key: str, label: str, reason: str) -> None:
        detail[key] = {"evidence": label, "reason": reason}

    # ---- region-level keys (table: all calibration insertions; window: fetched calibration insertions)
    t_regions, t_divs, t_ins = table["region"], table["division"], table["pid"]
    region_tables: dict[str, dict[str, Any]] = {}
    for key, column, stat in (("log10_rate_mean", "log10_rate_hz", "mean"),
                              ("log10_rate_sd", "log10_rate_hz", "sd"),
                              ("ln_amplitude_mean", "ln_amp_uv", "mean"),
                              ("ln_amplitude_sd", "ln_amp_uv", "sd")):
        region_tables[key] = hierarchical(table[column], t_regions, t_divs, t_ins, stat)
        note(key, "measured", f"{stat} of {column} over good units (label 1), calibration split, table level")
    cell_region = cells["region"]
    cell_div = cells["division"]
    cell_ins = cells["pid"]
    density = np.where(np.isfinite(cells["units_per_mm"]), cells["units_per_mm"], np.nan)
    region_tables["units_per_mm"] = hierarchical(density, cell_region, cell_div, cell_ins, "mean")
    note("units_per_mm", "measured",
         "mean units (label >= 0.66) per mm over insertion-region cells with span >= 60 um; n = cells")

    w_regions, w_divs, w_ins = window["region"], window["division"], window["pid"]
    for key, column, stat in (("narrow_fraction", None, "mean"),
                              ("burst_gain_mean", "burst_gain", "mean"),
                              ("global_loading_sd", None, "sd"),
                              ("region_loading_sd", None, "sd"),
                              ("stim_gain_sd", "glm_stim", "sd"),
                              ("choice_gain_sd", "glm_choice", "sd"),
                              ("movement_gain_mean", "glm_move", "mean"),
                              ("movement_gain_sd", "glm_move", "sd")):
        if key == "narrow_fraction":
            vals = (window["cls"] == "narrow").astype(float)
            vals = np.where(window["cls"] == "none", np.nan, vals)
            label = "measured"
            reason = "fraction of fetched calibration units with peak-to-trough < 0.35 ms"
        elif key == "global_loading_sd":
            vals = window["loading_global"]
            label, reason = "inferred", "SD of correlation of each unit with the session PC1 (100 ms sqrt counts)"
        elif key == "region_loading_sd":
            vals = window["loading_region"]
            label, reason = "inferred", "SD of leave-one-out region-factor correlations, regions >= 5 units"
        elif key == "burst_gain_mean":
            vals = window[column]
            label, reason = "inferred", "ln(observed ISI<10 ms fraction / Poisson expectation at the unit's rate)"
        else:
            vals = window[column]
            label, reason = "inferred", "GLM-lite gain (sqrt counts, 100 ms bins, OLS on shared design)"
        region_tables[key] = hierarchical(vals, w_regions, w_divs, w_ins, stat)
        note(key, label, reason)

    # ---- assemble regions and divisions
    regions: dict[str, dict[str, Any]] = {}
    divisions: dict[str, dict[str, Any]] = {}
    for key, result in region_tables.items():
        for reg, entry in result["regions"].items():
            item = regions.setdefault(reg, {"parent": entry["division"], "n_units": 0, "n_insertions": 0,
                                            "effective_n": {}, "weights": {}})
            item[key] = round(entry["value_shrunk"], 6)
            item["weights"][key] = round(entry["weight"], 4)
            item["n_units"] = max(item["n_units"], entry["n_units"])
            item["n_insertions"] = max(item["n_insertions"], entry["n_insertions"])
            item["effective_n"][key] = round(entry["effective_n"], 2)
        for div, entry in result["divisions"].items():
            item = divisions.setdefault(div, {"n_units": 0, "n_insertions": 0})
            item[key] = round(entry["value_shrunk"], 6)
            item["n_units"] = max(item["n_units"], entry["n_units"])
            item["n_insertions"] = max(item["n_insertions"], entry["n_insertions"])
    globals_: dict[str, float] = {}
    for key, result in region_tables.items():
        globals_[key] = round(float(result["global"]["value"]), 6)

    # ---- keys without an estimate keep the placeholder value
    adapt = placeholder["global"]["adapt_gain_mean"]
    globals_["adapt_gain_mean"] = adapt
    note("adapt_gain_mean", "placeholder", "not estimated (needs a history fit beyond ISI statistics)")
    global_block = {k: globals_[k] for k in placeholder["global"] if k in globals_}
    for k in placeholder["global"]:
        global_block.setdefault(k, placeholder["global"][k])

    # ---- cell classes
    win_cls = window["cls"]
    classes: dict[str, dict[str, Any]] = {}
    for cls in ("broad", "narrow"):
        sel = win_cls == cls
        block: dict[str, Any] = {}
        # decay_um: exponential-model length. The offset and line-source fits pin at the 1 um bound (they
        # reduce to 1/r here) and fit worse (median residual ~0.29 against ~0.11), so they are not used.
        for key, column in (("trough_ms", "trough_ms"), ("peak_to_trough_ms", "peak_to_trough_ms"),
                            ("repol_ratio", "repol_ratio"), ("repol_ms", "repol_ms"),
                            ("prepeak_ratio", "prepeak_ratio"), ("decay_um", "L_exp_um"),
                            ("propagation_ms_per_mm", "prop_ms_per_mm")):
            v = _clean(window[column][sel])
            if v.size >= 5:
                block[key] = [round(float(np.mean(v)), 6), round(float(np.std(v, ddof=1)), 6)]
                note(f"{cls}.{key}", "inferred" if key in ("decay_um", "propagation_ms_per_mm") else "measured",
                     f"mean and SD over {v.size} {cls} units" + (" (exponential footprint fit)"
                                                                if key == "decay_um" else ""))
            else:
                block[key] = placeholder["cell_classes"][cls][key]
                note(f"{cls}.{key}", "placeholder", f"only {v.size} {cls} units fetched; placeholder value kept")
        classes[cls] = block

    # ---- session
    sessions = [item["session"] for item in cal["window_insertions"]]

    def sess(key: str) -> list[float]:
        return [float(s[key]) for s in sessions if s.get(key) is not None and np.isfinite(s.get(key, np.nan))]

    drift = np.log(np.array(sess("drift_rms_um")))
    density_by_ins = {}
    for p in sorted(set(cell_ins.tolist())):
        sel = (cell_ins == p) & np.isfinite(density)
        if sel.any():
            density_by_ins[p] = float(np.median(density[sel]))
    ln_dens = np.log(np.array(list(density_by_ins.values())))
    refr = _clean(window["refr_ms"])
    session_block = {
        "ln_noise_uv_mean": placeholder["session"]["ln_noise_uv_mean"],
        "ln_noise_uv_sd": placeholder["session"]["ln_noise_uv_sd"],
        "dead_fraction_mean": round(float(np.mean(sess("dead_fraction"))), 6),
        "noisy_fraction_mean": round(float(np.mean(sess("noisy_fraction"))), 6),
        "ln_drift_um_mean": round(float(drift.mean()), 6),
        "ln_drift_um_sd": round(float(drift.std(ddof=1)), 6),
        "ln_density_scale_sd": round(float(ln_dens.std(ddof=1)), 6),
        "refractory_ms": round(float(np.median(refr)), 6),
        "burst_tau_ms": placeholder["session"]["burst_tau_ms"],
        "adapt_tau_ms": placeholder["session"]["adapt_tau_ms"],
        "hash_units_per_mm": placeholder["session"]["hash_units_per_mm"],
        "hash_amplitude_uv": placeholder["session"]["hash_amplitude_uv"],
        "hash_rate_hz": placeholder["session"]["hash_rate_hz"],
    }
    note("ln_noise_uv_mean", "placeholder", "raw AP noise is not in the public tables; placeholder kept")
    note("ln_noise_uv_sd", "placeholder", "raw AP noise is not in the public tables; placeholder kept")
    note("dead_fraction_mean", "measured", f"channels.labels == 1 over {len(sessions)} fetched sessions")
    note("noisy_fraction_mean", "measured", f"channels.labels == 2 over {len(sessions)} fetched sessions")
    note("ln_drift_um_mean", "measured", "ln of median 10 s-window RMS drift (drift.um, median removed)")
    note("ln_drift_um_sd", "measured", "SD of the same across fetched sessions")
    note("ln_density_scale_sd", "measured", "SD over insertions of ln(median units per mm)")
    note("refractory_ms", "inferred", "median over fetched units of the 0.1th percentile of ISIs (empirical bound, not a fit)")
    for key in ("burst_tau_ms", "adapt_tau_ms", "hash_units_per_mm", "hash_amplitude_uv", "hash_rate_hz"):
        note(key, "placeholder", "not estimable from the public tables; placeholder kept")

    # ---- dynamics
    tau_g = [s for s in sess("tau_global_s") if s > 0]
    tau_r = [t for s in sessions for t in s.get("tau_region_s", []) if t and np.isfinite(t) and t > 0]
    dyn_placeholder = placeholder["dynamics"]
    dynamics = {k: dyn_placeholder[k] for k in dyn_placeholder}
    dynamics["global_tau_s"] = round(float(np.median(tau_g)), 4) if tau_g else dyn_placeholder["global_tau_s"]
    dynamics["region_tau_s"] = round(float(np.median(tau_r)), 4) if tau_r else dyn_placeholder["region_tau_s"]
    note("global_tau_s", "inferred", "exponential decay of the ACF of session PC1 (100 ms bins), median of sessions")
    note("region_tau_s", "inferred", "exponential decay of the ACF of region-mean z-scores, median over regions")
    for key in dyn_placeholder:
        if key not in ("global_tau_s", "region_tau_s"):
            note(key, "placeholder", "not estimated; placeholder kept")

    # ---- behaviour
    beh = cal["behaviour"]
    wheel_peak = sess("wheel_peak_speed_rad_s_median")
    wheel_dur = sess("wheel_movement_duration_s_median")
    licks = sess("lick_rate_hz_in_bouts_median")
    spont = sess("spontaneous_move_rate_hz")
    behavior = {
        "trial_interval_s": round(beh["trial_interval_median_s"], 6),
        "reaction_time_median_s": round(beh["reaction_time_median_s"], 6),
        "reaction_time_ln_sd": round(beh["reaction_time_ln_sd"], 6),
        "wheel_speed_peak_rad_s": round(float(np.median(wheel_peak)), 6),
        "movement_duration_s": round(float(np.median(wheel_dur)), 6),
        "lick_rate_hz": round(float(np.median(licks)), 6),
        "accuracy_by_contrast": [round(float(a), 6) for a in beh["accuracy_by_contrast"]],
        "contrasts": [float(c) for c in beh["contrasts"]],
        "spontaneous_move_rate_hz": round(float(np.median(spont)), 6),
    }
    for key in ("trial_interval_s", "reaction_time_median_s", "reaction_time_ln_sd", "wheel_speed_peak_rad_s",
                "movement_duration_s", "lick_rate_hz", "accuracy_by_contrast", "spontaneous_move_rate_hz"):
        note(key, "measured", "from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions")
    note("contrasts", "measured", "contrast levels of the BWM trials")

    # ---- trajectories
    trajectories = []
    for traj in trajectories_raw:
        segments = [{"region": s["region"], "y_lo_um": round(float(s["y_lo_um"]), 3),
                     "y_hi_um": round(float(s["y_hi_um"]), 3)} for s in traj["segments"]]
        trajectories.append({"name": f"ibl_{traj['pid'][:8]}", "tip_ccf_um": [round(v, 3) for v in traj["tip_ccf_um"]],
                             "axis_y_ccf": [round(v, 9) for v in traj["axis_y_ccf"]], "segments": segments,
                             "source": traj["source"]})
    note("trajectories", "inferred", "tip and axis from a line fit of CCF position against axial depth")

    # ---- evidence groups (conservative label over the keys of each group)
    groups = {
        "rates": ["log10_rate_mean", "log10_rate_sd"],
        "amplitudes": ["ln_amplitude_mean", "ln_amplitude_sd"],
        "waveform_shapes": [k for k in detail if k.split(".")[-1] in (
            "trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio")],
        "footprints": [k for k in detail if k.endswith("decay_um") or k.endswith("propagation_ms_per_mm")],
        "density": ["units_per_mm", "ln_density_scale_sd"],
        "history": ["burst_gain_mean", "adapt_gain_mean", "refractory_ms", "burst_tau_ms", "adapt_tau_ms"],
        "loadings": ["global_loading_sd", "region_loading_sd"],
        "tuning": ["stim_gain_sd", "choice_gain_sd", "movement_gain_mean", "movement_gain_sd"],
        "noise": ["ln_noise_uv_mean", "ln_noise_uv_sd"],
        "channel_quality": ["dead_fraction_mean", "noisy_fraction_mean"],
        "drift": ["ln_drift_um_mean", "ln_drift_um_sd"],
        "background": ["hash_units_per_mm", "hash_amplitude_uv", "hash_rate_hz"],
        "latent_dynamics": ["global_tau_s", "region_tau_s", "arousal_tau_s", "osc_hz", "osc_bandwidth_hz",
                            "osc_loading_sd", "lick_gain_sd", "reward_gain_sd", "arousal_gain_sd",
                            "movement_dir_gain_sd", "movement_lag_s_mean", "movement_lag_s_sd"],
        "behavior": ["trial_interval_s", "reaction_time_median_s", "reaction_time_ln_sd", "wheel_speed_peak_rad_s",
                     "movement_duration_s", "lick_rate_hz", "accuracy_by_contrast", "contrasts",
                     "spontaneous_move_rate_hz"],
        "trajectories": ["trajectories"],
    }
    evidence: dict[str, str] = {}
    for group, keys in groups.items():
        labels = [detail[k]["evidence"] for k in keys if k in detail]
        evidence[group] = min(labels, key=lambda lab: RANK[lab]) if labels else "placeholder"
    evidence_detail = {k: v for k, v in sorted(detail.items())}
    # Waveform and footprint keys are reported with their class prefix; keep them listed for transparency.
    payload = {
        "name": "ibl_v1",
        "status": "ibl-calibrated",
        "version": "ibl-v1",
        "provenance": {
            "split_manifest": "reports/simfactory/split_manifest.json",
            "split_manifest_sha256": manifest_hash,
            "split_rule": "subject-level sha256('simfactory-v1/'+subject); calibration split only",
            "extract_report": "reports/simfactory/calibration_extract.json",
            "extract_report_sha256": hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest(),
            "scripts": ["simfactory/calibrate/splits.py", "simfactory/calibrate/atlas.py",
                        "simfactory/calibrate/fetch.py", "simfactory/calibrate/extract.py",
                        "simfactory/calibrate/fit.py"],
            "data": {
                "tables": "IBL public bucket, BWM tables: clusters.pqt, trials.pqt, bwm_cache.zip, bwm_cache_2022.zip",
                "bucket": "https://ibl-brain-wide-map-public.s3.amazonaws.com/data/",
                "window_files": "per-session npy and pqt files of the fetched insertions (drift, waveforms, "
                                 "channels, spike window, wheel, licks, labels)",
                "window_s": [600.0, 900.0],
                "window_note": "spike and per-unit window is [600, 900) s of each session (300 s; brief asked 900 s "
                               "for the 700 MB budget)",
                "n_fetched_insertions": int(len(cal["window_insertions"])),
            },
            "licence": "CC-BY 4.0 (International Brain Laboratory public data)",
            "atlas": "IBL iblatlas files (allen_structure_tree.csv, beryl.npy, cosmos.npy); parents from structure_id_path",
            "hierarchy": "region -> Cosmos division -> global, empirical-Bayes weights (see fit.py)",
            "not_calibrated": ["ln_noise", "hash background", "burst/adapt time constants", "osc and arousal",
                               "lick/reward/arousal gains", "movement lag and direction gains", "adapt_gain_mean"],
            "contra_side_assumption": "probe ml > 5739.75 CCF um -> contralateral stimulus is contrastLeft",
        },
        "evidence": evidence,
        "evidence_detail": evidence_detail,
        "regions": regions,
        "divisions": divisions,
        "global": global_block,
        "cell_classes": classes,
        "session": session_block,
        "dynamics": dynamics,
        "behavior": behavior,
        "trajectories": trajectories,
    }
    return payload


def main() -> None:
    payload = build()
    # Validation of every key before writing, then a reload through the public loader.
    validate_priors(payload)
    OUT_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    loaded = load_priors(str(OUT_PATH))
    print(f"wrote {OUT_PATH} digest {loaded.digest} regions {len(loaded.regions)} "
          f"trajectories {len(loaded.trajectories)}")


if __name__ == "__main__":
    main()
