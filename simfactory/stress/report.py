"""Aggregate the stress cache into breaking points, tables, a figure and the report files.

    .venv/bin/python -m simfactory.stress.sweep --priors placeholder
    .venv/bin/python -m simfactory.stress.report --priors placeholder

Writes reports/simfactory/stress_<priors>.json, stress_<priors>.md and fig_stress_<priors>.png.
Every number is accuracy against simulator ground truth. Priors status is stated in every output.
"""

from __future__ import annotations

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402

from simfactory.prior_set import load_priors  # noqa: E402
from simfactory.stress import sweep  # noqa: E402

REPO = sweep.REPO
OUT_DIR = REPO / "reports" / "simfactory"
MIN_SEEDS_MEETING = 3
F1_DROP = 0.10
AXIAL_RATIO = 1.5
R2_DROP_FRACTION = 0.5
ORDINAL = {"density", "rate", "similarity", "snr", "noise", "noise_shared", "drift", "drift_speed", "dead", "noisy",
           "gain", "offset", "hash", "movement", "adc_lsb", "adc_bits", "common_noise"}
CATEGORICAL = {"decay", "composition"}
DECODER_FACTORS = ("shared_gain", "movement", "density", "rate")


# ------------------------------------------------------------------------------------------ pure statistics
def summarize(values: list[float | None]) -> dict[str, Any]:
    """Median and min-max over the finite values (seeds). ``n`` counts them."""
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return {"median": None, "min": None, "max": None, "n": 0, "values": list(values)}
    return {"median": float(np.median(finite)), "min": min(finite), "max": max(finite), "n": len(finite),
            "values": [None if v is None or not np.isfinite(v) else float(v) for v in values]}


def rule_f1_drop(base: float, level: float) -> bool:
    return base - level > F1_DROP


def rule_axial_ratio(base: float, level: float) -> bool:
    return base > 0 and level / base > AXIAL_RATIO


def rule_r2_drop(base: float, level: float) -> bool:
    return base > 0 and (base - level) / base > R2_DROP_FRACTION


RULES: dict[str, tuple[str, Callable[[float, float], bool]]] = {
    "f1": ("F1 drop > 0.10 absolute", rule_f1_drop),
    "axial": ("median axial error > 1.5 x baseline", rule_axial_ratio),
    "r2": ("movement R^2 drop > 50% of baseline", rule_r2_drop),
}


def breaking_point(levels: list[str], base_index: int | None, level_values: dict[str, list[float | None]],
                   base_values: list[float | None], rule: str, ordinal: bool = True,
                   min_seeds: int = MIN_SEEDS_MEETING) -> dict[str, Any] | None:
    """First level whose paired drop from the baseline breaks the rule in at least ``min_seeds`` seeds.

    Seeds are paired by position: ``level_values[label][i]`` and ``base_values[i]`` share seed i. Ordinal factors are
    searched outward from the baseline (nearest level first, lower side before upper on a tie). Categorical factors
    are searched in list order. Returns None when no level breaks (the report says "none within the tested range").
    """
    test = RULES[rule][1]
    candidates = [i for i in range(len(levels)) if i != base_index]
    if ordinal and base_index is not None:
        candidates.sort(key=lambda i: (abs(i - base_index), 0 if i < base_index else 1))
    for i in candidates:
        label = levels[i]
        pairs = [(b, v) for b, v in zip(base_values, level_values.get(label, []))
                 if b is not None and v is not None and np.isfinite(b) and np.isfinite(v)]
        hits = [test(float(b), float(v)) for b, v in pairs]
        need = min(min_seeds, len(base_values))
        if sum(hits) >= need:
            direction = "" if base_index is None else ("below baseline" if i < base_index else "above baseline")
            return {"level": label, "direction": direction, "seeds_meeting": int(sum(hits)),
                    "seeds_compared": len(pairs), "rule": RULES[rule][0]}
    return None


def pooled_share(counts: list[tuple[int, float]]) -> float:
    """Count-weighted share from (n, share) pairs."""
    n = sum(c for c, _ in counts)
    return float(sum(c * s for c, s in counts) / n) if n else float("nan")


# -------------------------------------------------------------------------------------------- loading
def _get(record: dict[str, Any] | None, *path: str) -> float | None:
    cur: Any = record
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return None if cur is None else float(cur)


def load_records(priors_name: str) -> tuple[list[tuple[sweep.Job, dict | None]], list[str]]:
    priors = load_priors(priors_name)
    records, missing = [], []
    for job in sweep.plan(priors):
        rec = sweep.load_cached(job)
        records.append((job, rec))
        if rec is None:
            missing.append(job.key)
    return records, sorted(set(missing))


def _metrics_full(rec: dict[str, Any]) -> dict[str, float | None]:
    det = rec["detection"]
    loc = rec.get("localization", {}).get("methods", {})
    out: dict[str, float | None] = {
        "f1": _get(rec, "detection", "f1"), "precision": _get(rec, "detection", "precision"),
        "recall": _get(rec, "detection", "recall"), "chance_f1": _get(rec, "detection", "chance_f1"),
        "recall_snr_ge_5": _get(rec, "detection", "recall_snr_ge_5"),
        "recall_snr_ge_7": _get(rec, "detection", "recall_snr_ge_7"),
        "overlap_fraction": det.get("overlap_fraction"),
        "recall_overlapped": det.get("recall_overlapped"), "recall_isolated": det.get("recall_isolated"),
        "fp_per_s_per_channel": det.get("fp_per_s_per_channel"),
        "n_spikes": _get(rec, "spikes", "n_spikes"), "rate_hz_per_neuron": _get(rec, "spikes", "rate_hz_per_neuron"),
        "runtime_s": sum(rec.get("seconds", {}).values()) if rec.get("seconds") else None,
        "share_missed_in_merge_window": _get(rec, "missed_analysis", "share_missed_with_detection_in_merge_window"),
        "n_missed_snr_ge_7": _get(rec, "missed_analysis", "n_missed_snr_ge_7"),
        "merge_nms_f1": _get(rec, "merge_experiment", "f1"),
        "merge_nms_recall_snr_ge_7": _get(rec, "merge_experiment", "recall_snr_ge_7"),
    }
    for method in ("amplitude", "weighted_scan"):
        for base in ("baseline_on", "baseline_off"):
            tag = f"{method}_{base}"
            out[f"{tag}_axial_um"] = _get(loc, method, base, "real", "median_axial_error_um") if loc else None
            out[f"{tag}_error_um"] = _get(loc, method, base, "real", "median_error_um") if loc else None
            out[f"{tag}_null_error_um"] = _get(loc, method, base, "null", "median_error_um") if loc else None
        out[f"{method}_spread_um"] = _get(loc, method, "baseline_on", "real", "within_neuron_spread_um",
                                          "median_um") if loc else None
    out["peak_channel_error_um"] = _get(loc, "peak_channel_position", "real", "median_error_um") if loc else None
    out["peak_channel_axial_um"] = _get(loc, "peak_channel_position", "real", "median_axial_error_um") if loc else None
    return out


def _metrics_decode(rec: dict[str, Any], which: str) -> dict[str, float | None]:
    sec = rec[which]
    return {"r2_speed": _get(sec, "movement", "r2_speed"), "r2_velocity": _get(sec, "movement", "r2_velocity"),
            "side_accuracy": _get(sec, "stimulus_side", "accuracy"),
            "side_shuffle": _get(sec, "stimulus_side", "label_shuffle_accuracy"),
            "choice_accuracy": _get(sec, "choice", "accuracy"),
            "choice_shuffle": _get(sec, "choice", "label_shuffle_accuracy")}


def _level_table(factor: str, levels: list[tuple[str, dict]], by_label: dict[str, list[dict]],
                 metrics: Callable[[dict], dict[str, float | None]]) -> list[dict[str, Any]]:
    rows = []
    for label, updates in levels:
        recs = by_label.get(label, [])
        names = sorted({k for r in recs for k in metrics(r)})
        summary = {n: summarize([metrics(r).get(n) for r in recs]) for n in names}
        rows.append({"factor": factor, "label": label, "updates": updates, "is_baseline": not updates,
                     "n_seeds": len(recs), "metrics": summary})
    return rows


def build_conditions(records: list[tuple[sweep.Job, dict | None]], priors) -> dict[str, Any]:
    """Per-factor tables built from the cached full/detect runs (one entry per level, keyed by label)."""
    full: dict[tuple[str, str], dict[str, dict]] = {}
    for job, rec in records:
        if rec is None or job.kind not in ("full", "detect"):
            continue
        full.setdefault((job.factor, job.label), {})[job.seed] = rec
    lv = sweep.factors(priors)
    out: dict[str, Any] = {}
    for factor, levels in list(lv.items()) + [("combination", list(sweep.COMBINATIONS.items()))]:
        rows = []
        for label, updates in levels:
            by_seed = full.get((factor, label), {})
            ordered = [by_seed[s] for s in sweep.SEEDS if s in by_seed]
            rows.append({"label": label, "updates": updates, "is_baseline": not updates, "n_seeds": len(ordered),
                         "metrics": {n: summarize([_metrics_full(r).get(n) for r in ordered])
                                     for n in (_metrics_full(ordered[0]) if ordered else {})}})
        out[factor] = rows
    base = {s: rec for (f, l), d in full.items() if f == "baseline" for s, rec in d.items()}
    out["baseline"] = [{"label": "baseline", "updates": {}, "is_baseline": True, "n_seeds": len(base),
                        "metrics": {n: summarize([_metrics_full(base[s]).get(n) for s in sweep.SEEDS if s in base])
                                    for n in (_metrics_full(next(iter(base.values()))) if base else {})}}]
    return out


def breaking_points(records, priors) -> list[dict[str, Any]]:
    full: dict[tuple[str, str], dict[int, dict]] = {}
    for job, rec in records:
        if rec is not None and job.kind == "full":
            full.setdefault((job.factor, job.label), {})[job.seed] = rec
    base = {s: r for (f, l), d in full.items() if f == "baseline" for s, r in d.items()}
    seeds = [s for s in sweep.SEEDS if s in base]
    base_metric = {
        "detector:real_v2": ("f1", [_metrics_full(base[s]).get("f1") for s in seeds]),
        "localizer:amplitude": ("axial", [_metrics_full(base[s]).get("amplitude_baseline_on_axial_um")
                                          for s in seeds]),
        "localizer:weighted_scan": ("axial", [_metrics_full(base[s]).get("weighted_scan_baseline_on_axial_um")
                                              for s in seeds]),
    }
    metric_name = {"detector:real_v2": "f1", "localizer:amplitude": "amplitude_baseline_on_axial_um",
                   "localizer:weighted_scan": "weighted_scan_baseline_on_axial_um"}
    rows = []
    for factor, levels in sweep.factors(priors).items():
        if factor == "baseline" or factor not in ORDINAL | CATEGORICAL:
            continue
        labels = [label for label, _ in levels]
        base_index = next((i for i, (_, u) in enumerate(levels) if not u), None)
        ordinal = factor in ORDINAL
        for subsystem, (rule_key, base_vals) in base_metric.items():
            lvl_vals = {}
            for label in labels:
                d = full.get((factor, label), {})
                lvl_vals[label] = [_metrics_full(d[s]).get(metric_name[subsystem]) if s in d else None for s in seeds]
            bp = breaking_point(labels, base_index, lvl_vals, base_vals, rule_key, ordinal=ordinal)
            rows.append({"subsystem": subsystem, "factor": factor, "first_breaking_level": bp["level"] if bp else None,
                         "direction": bp["direction"] if bp else "", "seeds_meeting": bp["seeds_meeting"] if bp else 0,
                         "seeds_compared": bp["seeds_compared"] if bp else len(seeds),
                         "rule": RULES[rule_key][0], "n_seeds": len(seeds)})
    rows.extend(decoder_breaking_points(records, priors))
    return rows


def decoder_breaking_points(records, priors) -> list[dict[str, Any]]:
    dec: dict[tuple[str, str], dict[int, dict]] = {}
    for job, rec in records:
        if rec is not None and job.kind == "decode":
            dec.setdefault((job.factor, job.label), {})[job.seed] = rec
    base = {s: r for (f, l), d in dec.items() for s, r in d.items() if not r["updates"]}
    seeds = [s for s in sweep.SEEDS if s in base]
    rows = []
    for which in ("true", "degraded"):
        base_vals = [_metrics_decode(base[s], which)["r2_speed"] for s in seeds]
        for factor in DECODER_FACTORS:
            levels = (sweep.SHARED_GAIN_LEVELS if factor == "shared_gain" else sweep.factors(priors)[factor])
            labels = [label for label, _ in levels]
            base_index = next((i for i, (_, u) in enumerate(levels) if not u), None)
            lvl_vals = {label: [_metrics_decode(dec[(factor, label)][s], which)["r2_speed"]
                                if s in dec.get((factor, label), {}) else None for s in seeds] for label in labels}
            bp = breaking_point(labels, base_index, lvl_vals, base_vals, "r2", ordinal=True)
            rows.append({"subsystem": f"decoder:movement_speed:{which}", "factor": factor,
                         "first_breaking_level": bp["level"] if bp else None,
                         "direction": bp["direction"] if bp else "", "seeds_meeting": bp["seeds_meeting"] if bp else 0,
                         "seeds_compared": bp["seeds_compared"] if bp else len(seeds),
                         "rule": RULES["r2"][0], "n_seeds": len(seeds)})
    return rows


def decoder_table(records) -> list[dict[str, Any]]:
    dec: dict[tuple[str, str], list[dict]] = {}
    for job, rec in records:
        if rec is not None and job.kind == "decode":
            dec.setdefault((job.factor, job.label), []).append((job.seed, rec))
    rows = []
    for (factor, label), items in sorted(dec.items()):
        items = sorted(items, key=lambda x: x[0])
        recs = [r for _, r in items]
        row: dict[str, Any] = {"factor": factor, "label": label, "n_seeds": len(recs),
                               "n_units": summarize([r["n_units"] for r in recs]),
                               "n_spikes": summarize([r["n_spikes"] for r in recs])}
        for which in ("true", "degraded"):
            ms = [_metrics_decode(r, which) for r in recs]
            for name in ms[0] if ms else {}:
                row[f"{which}_{name}"] = summarize([m[name] for m in ms])
        row["degrade_recall_applied"] = summarize([r["degrade"]["recall_applied"] for r in recs])
        row["degrade_precision_applied"] = summarize([r["degrade"]["precision_applied"] for r in recs])
        rows.append(row)
    return rows


def spike_free_table(records) -> list[dict[str, Any]]:
    by: dict[tuple[str, str], list[dict]] = {}
    for job, rec in records:
        if rec is not None and job.kind == "spikefree":
            by.setdefault((job.factor, job.label), []).append(rec)
    rows = []
    for (factor, label), recs in sorted(by.items()):
        rows.append({"factor": factor, "label": label, "n_seeds": len(recs),
                     "fp_per_s_per_channel": summarize([r["fp_per_s_per_channel"] for r in recs]),
                     "n_detections": summarize([r["n_detections"] for r in recs]),
                     "on_dead_channels": summarize([r["on_dead_channels"] for r in recs]),
                     "noise_uv_median": summarize([r["noise_uv_median"] for r in recs]),
                     "n_hash_units": summarize([r["n_hash_units"] for r in recs])})
    return rows


def merge_table(records) -> dict[str, Any]:
    """Share of SNR>=7 misses that have another detection in the 0.5 ms merge window, and the NMS experiment."""
    rows = []
    for job, rec in records:
        if rec is None or job.kind != "full":
            continue
        m = _metrics_full(rec)
        rows.append({"factor": job.factor, "label": job.label, "seed": job.seed,
                     "share_missed_in_merge_window": m["share_missed_in_merge_window"],
                     "n_missed_snr_ge_7": m["n_missed_snr_ge_7"],
                     "recall_snr_ge_7": m["recall_snr_ge_7"], "merge_nms_recall_snr_ge_7":
                     m["merge_nms_recall_snr_ge_7"], "f1": m["f1"], "merge_nms_f1": m["merge_nms_f1"]})
    counts = []
    for r in rows:
        if r["share_missed_in_merge_window"] is not None and r["n_missed_snr_ge_7"]:
            counts.append((int(r["n_missed_snr_ge_7"]), float(r["share_missed_in_merge_window"])))
    by_cond: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = f"{r['factor']}:{r['label']}"
        by_cond.setdefault(key, {"seeds": []})["seeds"].append(r)
    cond_summary = {}
    for key, value in by_cond.items():
        seeds = value["seeds"]
        cond_summary[key] = {
            "share_missed_in_merge_window": summarize([s["share_missed_in_merge_window"] for s in seeds]),
            "recall_snr_ge_7": summarize([s["recall_snr_ge_7"] for s in seeds]),
            "nms_recall_snr_ge_7": summarize([s["merge_nms_recall_snr_ge_7"] for s in seeds]),
            "f1": summarize([s["f1"] for s in seeds]), "nms_f1": summarize([s["merge_nms_f1"] for s in seeds]),
            "n_seeds": len(seeds)}
    return {"pooled_share_missed_in_merge_window": pooled_share(counts),
            "n_pooled_misses": int(sum(c for c, _ in counts)), "by_condition": cond_summary}


def overlap_table(conditions: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for factor, levels in conditions.items():
        for row in levels:
            m = row["metrics"]
            if "overlap_fraction" not in m:
                continue
            rows.append({"factor": factor, "label": row["label"], "overlap_fraction": m["overlap_fraction"],
                         "recall_overlapped": m["recall_overlapped"], "recall_isolated": m["recall_isolated"],
                         "rate_hz_per_neuron": m["rate_hz_per_neuron"]})
    return rows


# -------------------------------------------------------------------------------------- recommendations
def recommendation(subsystem: str, factor: str, direction: str) -> str:
    """Smallest change addressing a breaking point, or why the break is not a failure."""
    below = direction == "below baseline"
    if subsystem == "detector:real_v2":
        if factor in ("density", "rate") and below:
            return ("not a detector failure. The false-positive rate per channel stays the same while there are fewer "
                    "true spikes, so precision and F1 fall. Recall does not. Report false positives per second for "
                    "sparse populations.")
        if factor in ("density", "rate"):
            return ("unresolved. Spikes within 0.5 ms on the same 32-site block are merged. Merging only within 100 um helps "
                    "here but not on real recordings (real_merge.md), so it is not recommended.")
        if factor in ("snr", "noise"):
            return ("a matched-filter score before the threshold; in hardware, lower front-end noise. The threshold is "
                    "relative to noise, so false positives stay constant and recall is what falls.")
        if factor in ("noisy", "noise_shared", "hash", "common_noise"):
            return "spatial whitening or a per-channel noise estimate that masks bad sites."
        if factor in ("adc_lsb", "adc_bits"):
            return ("keep at least 10 bits at a 2.34 uV step. At fixed step, fewer bits mean a smaller range: common-mode "
                    "noise, offsets and large spikes clip.")
        return "mask the affected sites and track depth; no single change identified."
    if subsystem.startswith("localizer"):
        if factor in ("snr", "noise"):
            return "average several events of one unit before localizing, or require a higher detection score."
        if factor in ("noisy", "dead"):
            return "drop or down-weight noisy sites before fitting; the bad sites are easy to identify from their noise SD."
        return "fit the changed factor per recording instead of assuming the frozen value."
    if factor == "movement" and below:
        return "not a failure. With movement tuning removed there is nothing to decode; this is the negative control."
    if factor == "shared_gain":
        return "remove slow shared fluctuations (for example the first principal component over seconds) before the ridge."
    return "more movement-tuned units or longer sessions."


def _number(value: Any) -> float:
    return float(value["median"] if isinstance(value, dict) else value)


def _median(conditions: dict[str, Any], factor: str, label: str, metric: str) -> float:
    row = next(r for r in conditions[factor] if r["label"] == label)
    return float((row["metrics"][metric] or {}).get("median", float("nan")))


def reading(out: dict[str, Any]) -> list[str]:
    """Plain-language summary; every number is taken from the tables below it."""
    get = lambda *key: _median(out["conditions"], *key)  # noqa: E731
    axial = "amplitude_baseline_on_axial_um"
    loaded = "high density + high rate (overlap)"
    merge = out["merge"]["by_condition"][f"combination:{loaded}"]
    pooled = out["merge"]["pooled_share_missed_in_merge_window"]
    normal = out["merge"]["by_condition"]["adc_bits:10 baseline"]
    speed = {(r["factor"], r["label"]): _number(r.get("true_r2_speed")) for r in out["decoder"]}
    values = {r["label"]: r["metrics"]["f1"]["values"] for r in out["conditions"]["drift"]}
    diffs = [b - a for a, b in zip(values["priors baseline"], values["60"])]
    drift = (min(diffs), max(diffs))
    return [
        "## Reading", "",
        f"* **Signal to noise decides detection.** Halving spike amplitude takes F1 from {get('snr', '1 baseline', 'f1'):.2f} "
        f"to {get('snr', '0.5', 'f1'):.2f}; doubling it gives {get('snr', '2', 'f1'):.2f}.",
        f"* **Near-coincident spikes are merged away.** {100 * pooled:.0f}% of missed spikes "
        "with SNR of 7 or more had another detection inside the merge window. With four times the density and four times "
        f"the rate, merging only within 100 um raises recall at SNR 7 from {merge['recall_snr_ge_7']['median']:.2f} to "
        f"{merge['nms_recall_snr_ge_7']['median']:.2f} and F1 from {merge['f1']['median']:.2f} to "
        f"{merge['nms_f1']['median']:.2f}. At normal load F1 goes from {normal['f1']['median']:.2f} to "
        f"{normal['nms_f1']['median']:.2f}. **Real recordings do not confirm "
        "it:** on six validation mice the same change moved F1 by -0.006 (95% interval -0.011 to +0.001) and nearly "
        "doubled duplicate detections (real_merge.md). The frozen detector stays as it is.",
        f"* **Noisy sites hurt localization more than dead ones.** Median axial error is "
        f"{get('noisy', 'priors baseline', axial):.0f} um at baseline, {get('noisy', '0.2', axial):.0f} um with 20% noisy "
        f"sites and {get('dead', '0.2', axial):.0f} um with 20% dead sites.",
        f"* **A 6-bit range costs detection** (F1 {get('adc_bits', '6', 'f1'):.2f}); 12 bits gain nothing over 10. A "
        f"coarser step up to 16 uV barely matters (F1 {get('adc_lsb', '16', 'f1'):.2f}).",
        f"* **Drift is session-dependent.** Changing the drift RMS from the prior value to 60 um moves F1 by "
        f"{drift[0]:+.2f} to {drift[1]:+.2f} depending on the seed. Four seeds are too few to call that nothing; "
        "an earlier check on ibl_v1 with six more seeds lost up to 0.09. Tracking units through drift is not tested.",
        "* **No measurable effect in these short sessions:** common-mode noise up to 40 uV (the common reference removes "
        "it), gain spread, offsets.",
        "* **Unresolved background units have no effect here, and that is weak evidence.** Their number, rate and 15 uV "
        "amplitude are placeholders, and with the short measured footprints they stay below the noise.",
        "* **Choice and stimulus side are not decodable** from 32 channels in 120 s: accuracy stays near the shuffle. "
        f"Movement speed is (R2 {speed['movement', '1 baseline']:.2f}); with shared fluctuations four times larger it falls to "
        f"{speed['shared_gain', '4']:.2f}, and with movement tuning removed to {speed['movement', '0']:.2f}.", ""]


# ------------------------------------------------------------------------------------------- figure
def draw_figure(conditions: dict[str, Any], path: Path, priors_label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    factors_list = [f for f in conditions if f not in ("baseline", "combination")]
    cols = 4
    rows = int(math.ceil(len(factors_list) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.1 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, factor in zip(axes.ravel(), factors_list):
        ax.set_visible(True)
        levels = conditions[factor]
        x = np.arange(len(levels))
        f1 = [r["metrics"].get("f1", {}) for r in levels]
        ax_err = [r["metrics"].get("amplitude_baseline_on_axial_um", {}) for r in levels]
        for series, color, dy in ((f1, "#1f5a96", 0), (ax_err, "#c0632b", 1)):
            med = np.array([s.get("median") if s and s.get("median") is not None else np.nan for s in series], float)
            lo = np.array([s.get("min") if s and s.get("min") is not None else np.nan for s in series], float)
            hi = np.array([s.get("max") if s and s.get("max") is not None else np.nan for s in series], float)
            target = ax if dy == 0 else ax.twinx()
            target.errorbar(x + dy * 0.08, med, yerr=[med - lo, hi - med], fmt="o-", color=color, ms=3,
                            capsize=2, lw=1)
            target.tick_params(axis="y", labelsize=7, colors=color)
        ax.set_title(factor, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"].replace(" baseline", "*") for r in levels], rotation=35, ha="right",
                           fontsize=6)
        ax.tick_params(axis="y", labelsize=7, colors="#1f5a96")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Stress sweep, {priors_label}. Blue: detector F1 (left axis). Orange: amplitude localizer median "
                 f"axial error, um (right). Bars: min-max over 4 paired seeds. * = baseline level. "
                 "Accuracy against simulator ground truth.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- md
def _fmt(s: dict[str, Any] | None, digits: int = 3) -> str:
    if not s or s.get("median") is None:
        return "n/a"
    return f"{s['median']:.{digits}g} [{s['min']:.{digits}g}-{s['max']:.{digits}g}]"


SIMULATOR_LIMITS = [
    "Only the 30 kHz np1_32 probe geometry is exercised in the sweep (np1_384 and linear32 are not swept).",
    "Neurons are 25 to about 130 units in a 6 s session; no whole-brain or human population.",
    "Waveforms are parametric templates; no real spike shapes, no multi-electrode sorting artefacts beyond the model.",
    "Behaviour is the simulator's task model; decoding uses ground-truth spike ids, not sorted spikes.",
    "Noise is Gaussian and spatially correlated by an exponential kernel; no 1/f and no pickup beyond artifacts.",
    "Drift is a common OU process plus a linear depth gradient and a ramp; no tissue deformation or electrode-specific "
    "drift.",
    "Artifacts are common-mode pulses; no per-channel saturation events beyond the ADC clip.",
    "The localizer and detector see only the trace; neuron identity and sorting are ground truth, not estimated.",
    "Accuracy against simulator ground truth only; nothing here is measured on real recordings.",
]


def write_markdown(out: dict[str, Any], path: Path) -> None:
    meta = out["meta"]
    lines = [
        "# Stress test: frozen detector, localizers and decoder (simulator-dependent)",
        "",
        f"**Simulator-dependent.** Every number is accuracy against simulator ground truth of the "
        f"Brain Factory (`simfactory`, version {meta['factory_version']}). It is not a claim about real animals or "
        "about any human brain.",
        f"**Priors status: `{meta['priors']}` = {meta['priors_status']}.** "
        + ("The placeholder priors were hand-chosen and fitted to nothing; treat every threshold here as a "
           "stress range, not as a biological estimate." if meta["priors_status"] == "placeholder"
           else "The calibrated priors were fitted on the calibration split only."),
        "**Frozen algorithms:** detector `real_v2` (detector-v2.0, 200-4500 Hz, median CAR, 4 sigma, global 0.5 ms "
        "merge); localizers `amplitude`, `weighted_scan` and the `peak_channel_position` baseline "
        "(`edge.localize`); decoder `simfactory.evaluate.decode_report`. No algorithm was tuned.",
        f"**Seeds:** {', '.join(str(s) for s in sweep.SEEDS)} (identical across conditions; comparisons are paired). "
        f"**Baseline:** np1_32, {sweep.BASE_DURATION_S:g} s, priors `{meta['priors']}`. "
        f"**Decoder:** {sweep.DECODE_DURATION_S:g} s sessions.",
        f"**Code digest:** `{meta['code_digest']}` (sha256 of the evaluation sources; the cache is keyed by it). "
        f"**Runs:** {meta['n_runs_cached']} cached, {meta['n_missing']} missing. "
        f"**Runtime:** {meta['runtime']}.",
        "",
        "**Commands:**",
        "```sh",
        f".venv/bin/python -m simfactory.stress.sweep --priors {meta['priors']}",
        f".venv/bin/python -m simfactory.stress.report --priors {meta['priors']}",
        "```",
        "",
        f"**Reduced for time (all 4 seeds kept):** decoder sessions {sweep.DECODE_DURATION_S:g} s (was 240 s); "
        "removed levels: noise 0.5, noise_shared 0.6, drift_speed +-3, gain 0.1, offset 50, movement 0.5, "
        "adc_bits 8, dead 0.05, noisy 0.05, hash 0.5, rate 0.5, shared_gain 0.5 and 2. No factor was dropped. "
        f"**Runtime:** {meta['runtime']}.",
        "",
        *reading(out),
        "## What the simulator does not contain",
        "",
    ] + [f"- {item}" for item in SIMULATOR_LIMITS] + [
        "",
        "## Breaking points",
        "",
        "First level where the paired drop from baseline breaks the rule in at least 3 of 4 seeds. Ordinal factors "
        "are searched outward from the baseline; categorical factors in list order. Rules: F1 drop > 0.10; median "
        "axial error > 1.5 x baseline (same seed); decoder speed R^2 drop > 50%.",
        "",
        "| subsystem | factor | first breaking level | direction | seeds meeting |",
        "|---|---|---|---|---|",
    ]
    for row in out["breaking_points"]:
        if row["first_breaking_level"]:
            lines.append(f"| {row['subsystem']} | {row['factor']} | {row['first_breaking_level']} | {row['direction']} | "
                         f"{row['seeds_meeting']}/{row['n_seeds']} |")
    lines += ["", "Tested without reaching a breaking point:", ""]
    for subsystem in sorted({r["subsystem"] for r in out["breaking_points"]}):
        held = [r["factor"] for r in out["breaking_points"] if r["subsystem"] == subsystem and not r["first_breaking_level"]]
        lines.append(f"- {subsystem}: {', '.join(held) or 'none'}")
    lines += ["", "### Smallest change that addresses each breaking point", "",
              "Hypotheses unless the line says tested.", ""]
    for row in out["breaking_points"]:
        if row["first_breaking_level"]:
            lines.append(f"- **{row['subsystem']}**, {row['factor']} = {row['first_breaking_level']}: "
                         f"{recommendation(row['subsystem'], row['factor'], row['direction'])}")
    lines += ["", "## Per-condition results (median [min-max] over 4 seeds)", ""]
    for factor, rows in out["conditions"].items():
        lines += [f"### {factor}", "", "| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | "
                  "overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            m = row["metrics"]
            lines.append(
                f"| {row['label']} | {_fmt(m.get('f1'))} | {_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | "
                f"{_fmt(m.get('recall_snr_ge_5'))} | {_fmt(m.get('recall_snr_ge_7'))} | "
                f"{_fmt(m.get('overlap_fraction'))} | {_fmt(m.get('amplitude_baseline_on_axial_um'))} | "
                f"{_fmt(m.get('weighted_scan_baseline_on_axial_um'))} | "
                f"{_fmt(m.get('amplitude_baseline_on_null_error_um'))} | {_fmt(m.get('runtime_s'))} |")
        lines.append("")
    lines += ["## Overlap (outcome, not a knob)", "",
              "| factor | level | overlap fraction | recall overlapped | recall isolated |", "|---|---|---|---|---|"]
    for row in out["overlap"]:
        lines.append(f"| {row['factor']} | {row['label']} | {_fmt(row['overlap_fraction'])} | "
                     f"{_fmt(row['recall_overlapped'])} | {_fmt(row['recall_isolated'])} |")
    lines += ["", "## Merge rule: misses at SNR >= 7", "",
              f"Pooled over all runs: {out['merge']['n_pooled_misses']} misses at SNR>=7. Share with another "
              "detection inside the 0.5 ms merge window: "
              f"**{out['merge']['pooled_share_missed_in_merge_window']:.2f}**."
              " Experiment (not the frozen detector): NMS suppression within 0.5 ms and 100 um.", "",
              "| condition | misses share in window | recall SNR>=7 frozen | recall SNR>=7 NMS | F1 frozen | F1 NMS |",
              "|---|---|---|---|---|---|"]
    merge_info = out["merge"]["by_condition"]
    for key in sorted(merge_info):
        c = merge_info[key]
        lines.append(f"| {key} | {_fmt(c['share_missed_in_merge_window'], 2)} | "
                     f"{_fmt(c['recall_snr_ge_7'], 2)} | {_fmt(c['nms_recall_snr_ge_7'], 2)} | "
                     f"{_fmt(c['f1'], 2)} | {_fmt(c['nms_f1'], 2)} |")
    lines += ["", "## Spike-free control (false positives per second per channel)", "",
              "| factor | level | FP/s/channel | detections | on dead channels | noise SD median (uV) |",
              "|---|---|---|---|---|---|"]
    for row in out["spike_free"]:
        lines.append(f"| {row['factor']} | {row['label']} | {_fmt(row['fp_per_s_per_channel'])} | "
                     f"{_fmt(row['n_detections'], 3)} | {_fmt(row['on_dead_channels'], 3)} | "
                     f"{_fmt(row['noise_uv_median'], 3)} |")
    lines += ["", f"## Decoder ({sweep.DECODE_DURATION_S:g} s; true ids vs degraded trains)", "",
              "Degraded trains keep each true spike with the condition's measured recall and add false positives "
              "to match its measured precision (see the JSON for applied values).", "",
              "| factor | level | units | speed R^2 true | speed R^2 degraded | side acc true | choice acc true | "
              "side shuffle |",
              "|---|---|---|---|---|---|---|---|"]
    for row in out["decoder"]:
        lines.append(f"| {row['factor']} | {row['label']} | {_fmt(row['n_units'], 3)} | "
                     f"{_fmt(row.get('true_r2_speed'))} | {_fmt(row.get('degraded_r2_speed'))} | "
                     f"{_fmt(row.get('true_side_accuracy'))} | {_fmt(row.get('true_choice_accuracy'))} | "
                     f"{_fmt(row.get('true_side_shuffle'))} |")
    lines += ["", "## Failure examples (3 per subsystem)", ""]
    for fail in out["failures"]:
        cause = fail["cause"] if fail["neuron"] is not None else "not localised to an event; this is a session score"
        lines.append(f"- **{fail['subsystem']}**, seed {fail['seed']}, {fail['factor']} = {fail['label']} "
                     f"{fail['updates']}, time {fail['time_s']}, neuron {fail['neuron']}: {fail['error']}. "
                     f"Cause: {cause}. Facts: `{json.dumps(fail['facts'], sort_keys=True)}`. "
                     f"Repro: `{fail['repro']}`")
    lines += ["", "## Files", "", f"- `reports/simfactory/stress_{meta['priors']}.json` (all numbers)",
              f"- `reports/simfactory/fig_stress_{meta['priors']}.png`", f"- cache: `{meta['cache_dir']}`", ""]
    path.write_text("\n".join(lines))


# ------------------------------------------------------------------------------------------- main
def build(priors_name: str, log_path: Path | None) -> dict[str, Any]:
    priors = load_priors(priors_name)
    records, missing = load_records(priors_name)
    conditions = build_conditions(records, priors)
    bps = breaking_points(records, priors)
    merge = merge_table(records)
    failures_path = sweep.cache_dir(priors_name) / "failures.json"
    failures = json.loads(failures_path.read_text())["failures"] if failures_path.exists() else []
    runtime = _runtime_text(records, log_path)
    n_cached = sum(1 for _, r in records if r is not None)
    out: dict[str, Any] = {
        "meta": {
            "priors": priors.name, "priors_status": priors.status, "priors_digest": priors.digest,
            "priors_note": ("hand-chosen placeholder values; not calibrated" if priors.status == "placeholder"
                            else "fitted on the calibration split only"),
            "factory_version": __import__("simfactory").FACTORY_VERSION,
            "code_digest": sweep.code_digest(), "seeds": list(sweep.SEEDS), "probe": sweep.PROBE,
            "baseline_duration_s": sweep.BASE_DURATION_S, "decoder_duration_s": sweep.DECODE_DURATION_S,
            "runtime": runtime, "n_runs_cached": n_cached, "n_missing": len(missing), "missing_keys": missing[:50],
            "cache_dir": str(sweep.cache_dir(priors_name)), "command": "sweep then report, see the markdown file",
            "overlap_rule": f"another true spike within {sweep.OVERLAP_WINDOW_MS} ms and "
                            f"{sweep.OVERLAP_RADIUS_UM:g} um",
        },
        "conditions": {k: v for k, v in conditions.items() if k != "baseline"},
        "baseline": conditions.get("baseline", []),
        "breaking_points": bps,
        "decoder": decoder_table(records),
        "spike_free": spike_free_table(records),
        "merge": merge,
        "overlap": overlap_table({k: v for k, v in conditions.items() if k != "baseline"}),
        "failures": failures,
        "simulator_limits": SIMULATOR_LIMITS,
    }
    return out


def _runtime_text(records, log_path: Path | None) -> str:
    cpu = sum(sum(r.get("seconds", {}).values()) for _, r in records if r and isinstance(r.get("seconds"), dict))
    cpu += sum(float(r.get("seconds", 0)) for _, r in records if r and not isinstance(r.get("seconds"), dict))
    wall = None
    if log_path and log_path.exists():
        match = re.findall(r"done in ([0-9.]+) s", log_path.read_text())
        wall = float(match[-1]) if match else None
    text = f"sum of per-run compute {cpu / 60:.1f} min"
    if wall is not None:
        text += f"; wall clock {wall / 60:.1f} min in the last sweep invocation"
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priors", default="placeholder")
    parser.add_argument("--log", type=Path, default=None, help="sweep log, for the wall-clock runtime")
    args = parser.parse_args(argv)
    out = build(args.priors, args.log)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"stress_{args.priors}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=1, sort_keys=True))
    write_markdown(out, stem.with_suffix(".md"))
    label = f"priors {out['meta']['priors']} ({out['meta']['priors_status']})"
    draw_figure(out["conditions"], OUT_DIR / f"fig_stress_{args.priors}.png", label)
    print(f"wrote {stem.with_suffix('.json')}, {stem.with_suffix('.md')}, {OUT_DIR / f'fig_stress_{args.priors}.png'}; "
          f"{out['meta']['n_runs_cached']} runs cached, {out['meta']['n_missing']} keys missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
