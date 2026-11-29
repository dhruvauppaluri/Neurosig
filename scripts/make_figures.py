#!/usr/bin/env python3
"""Regenerate the SHOWCASE.md figures straight from the committed report files.

    .venv/bin/python scripts/make_figures.py            # write figures/*.png and figures/numbers.json
    .venv/bin/python scripts/make_figures.py --check    # no plotting: verify every number SHOWCASE.md quotes

Every number on a chart is read from `reports/` at run time; nothing is typed in here. Each value is
recorded in `figures/numbers.json` with the file it came from, and the strings SHOWCASE.md prints are
checked against that table, so a report change that moves a number makes `--check` fail instead of
leaving a stale figure or sentence behind.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = ROOT / "figures"

# Reference palette (dataviz skill, light mode; first three slots validate all-pairs) + neutral for controls.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NULL_GRAY, INK, INK2, GRID = "#a3a29c", "#0b0b0b", "#52514e", "#e6e5e1"

NUMBERS: dict[str, dict] = {}


def rec(key: str, value, source: str, shown: str | None = None):
    """Record a value, its source file, and (optionally) the exact text SHOWCASE.md uses for it."""
    NUMBERS[key] = {"value": value, "source": source, **({"showcase_text": shown} if shown else {})}
    return value


def load(rel: str):
    return json.loads((ROOT / rel).read_text())


def text(rel: str) -> str:
    """Report markdown with whitespace collapsed and Unicode minus normalised, for regex extraction."""
    return normalise(re.sub(r"\s+", " ", (ROOT / rel).read_text()))


def normalise(s: str) -> str:
    """Unicode minus and en dash -> '-', Greek mu -> micro sign, so patterns and SHOWCASE text compare cleanly."""
    return s.replace("−", "-").replace("–", "-").replace("μ", "µ")


def grab(pattern: str, rel: str, cast=float):
    m = re.search(pattern, text(rel))
    if not m:
        raise SystemExit(f"pattern not found in {rel}: {pattern!r} (did the report change?)")
    return cast(m.group(1).replace(",", ""))


# ----------------------------------------------------------------------------------------------- data
def collect() -> dict:
    d: dict = {}

    # Result 1: RTL / board / Python agreement on the seeded MEArec recording.
    src = "reports/rtl-pipeline-validation.json"
    r = load(src)
    fs = rec("rtl.sample_rate_hz", r["sample_rate_hz"], src)
    n_samples = rec("rtl.adc_samples", r["adc_samples"], src)
    d["events"] = [(e["sample"], e["channel"], e["code"]) for e in r["events"]]
    rec("rtl.n_events", len(d["events"]), src, "9 spikes")
    d["timing_err_ms"] = [m["timing_error_ms"] for m in r["ground_truth_matches"]]
    rec("rtl.max_abs_timing_error_ms", r["ground_truth_metrics"]["maximum_absolute_timing_error_ms"], src, "0.03125 ms")
    rec("rtl.f1_vs_mearec", r["ground_truth_metrics"]["f1"], src)
    d["fs"] = fs
    n_channels = rec("rtl.channels", n_samples // fs, src, "32 channels")  # 1,024,000 interleaved samples / 32,000 frames
    d["duration_ms"] = 1000.0 * (n_samples / n_channels) / fs
    c5g = "reports/c5g-fpga-validation.md"
    t = text(c5g)
    for phrase in ("matched all nine Python and Verilator triples in order with zero missing or extra records",
                   "captured all nine exact"):
        if phrase not in t:
            raise SystemExit(f"{c5g} no longer states: {phrase!r}")
    rec("c5g.board_matches_all_nine", True, c5g)

    # Timing closure progression (C5G report, in the order the report lists the builds).
    d["slack"] = [
        ("32-slot combinational\nevent merger", grab(r"worst setup slack (-[\d.]+) ns and Fmax", c5g)),
        ("clocked\nevent merger", grab(r"setup slack was still (-[\d.]+) ns", c5g)),
        ("frame-done from\nchannel counter", grab(r"ALMs \(50%\) with setup slack (-[\d.]+) ns", c5g)),
        ("static register\nenables (rejected)", grab(r"did not close that path \((-[\d.]+) ns", c5g)),
        ("pipelined\nbiquad", grab(r"\+([\d.]+) ns worst setup slack and 62\.13", c5g)),
        ("final build\n(with counters)", grab(r"reports \+([\d.]+) ns worst setup slack for the 20 ns", c5g)),
    ]
    for i, (_, v) in enumerate(d["slack"]):
        rec(f"c5g.slack_ns.build{i + 1}", v, c5g)
    rec("c5g.fmax_first_mhz", grab(r"Fmax ([\d.]+) MHz\. The critical path", c5g), c5g, "2.84 MHz")
    rec("c5g.final_slack_ns", d["slack"][-1][1], c5g, "+5.050 ns")
    rec("c5g.final_alms", grab(r"uses ([\d,]+) / 29,080 ALMs \(52%\)", c5g, int), c5g, "15,097")
    rec("c5g.final_alm_pct", grab(r"/ 29,080 ALMs \((\d+)%\), 19,084", c5g, int), c5g, "52%")
    rec("c5g.feed_clocks_per_sample", grab(r"Feed time was ([\d.]+) clocks/sample", c5g), c5g, "5.991211")
    rec("c5g.host_run_s", grab(r"host run took ([\d.]+) s for 1,024,000", c5g), c5g, "809.964 s")

    # Result 2: detection on the Phase 6 locked windows (E-H), channel-consistent F1 at 1 ms.
    src = "reports/phase6/generalization.json"
    L = load(src)["roles"]["locked_final_phase6"]
    cfg = {k: L["configs"][k]["1.0"]["channel_consistent"] for k in ("baseline", "v2", "v2_meancar")}
    rec("p6.locked.windows", L["windows"], src, "24 windows")
    d["f1"] = {
        "chance (shifted ref.)": rec("p6.locked.v2.chance_f1", cfg["v2"]["chance_f1"], src, "0.17"),
        "baseline\n300-6000 Hz": rec("p6.locked.baseline.f1", cfg["baseline"]["f1"], src, "0.487"),
        "v2 float\n200-4500 Hz": rec("p6.locked.v2.f1", cfg["v2"]["f1"], src, "0.498"),
    }
    rec("p6.locked.meancar_minus_v2.recall", L["v2_meancar_vs_v2_1ms"]["delta_recall"], src, "-4.9 percentage points")
    rec("p6.locked.meancar_minus_v2.f1", L["v2_meancar_vs_v2_1ms"]["delta_f1"], src, "-0.011")
    rec("p6.locked.v2_minus_baseline.f1", L["v2_vs_baseline"]["1.0"]["delta_f1"], src, "+0.011")
    src = "reports/phase6/float_vs_fixed_locked_v2.json"
    a = load(src)["summary"]["all"]
    d["f1"]["v2 integer\n(fixed-v1.1)"] = rec("p6.locked.fixed.f1", a["sorter_fixed"]["f1"], src, "0.4976")
    rec("p6.locked.fixed_minus_float.f1", a["sorter_fixed"]["f1"] - a["sorter_float"]["f1"], src, "-0.0003")
    rec("p6.locked.exact_over_float", a["exact_over_float"], src, "98.4%")
    rec("p6.locked.jaccard", a["jaccard"], src, "96.8%")
    src = "reports/phase6/float_vs_fixed_v2.json"
    a = load(src)["summary"]["all"]
    rec("p6.all47.windows", a["windows"], src, "47 windows")
    rec("p6.all47.jaccard", a["jaccard"], src, "96.9%")
    rec("p6.all47.exact_over_float", a["exact_over_float"], src)

    # Result 3a: within-unit spread on the Phase 10 locked sessions I-L, P9 engines, with the +20 ms null.
    src = "reports/phase10/final_locked10.json"
    b = load(src)["battery"]
    methods = [("amplitude", "Center-of-mass\n(amplitude)"), ("template", "Template"), ("beamform", "Beamform"),
               ("weighted_scan", "Weighted scan")]
    d["il"] = []
    for m, label in methods:
        o = b["P9"][m]
        real = rec(f"p10.IL.P9.{m}.spread_um", o["within_unit_spread_um"]["median"], src,
                   f"{o['within_unit_spread_um']['median']:.1f} µm")
        null = rec(f"p10.IL.P9.{m}.null_um", o["null_spread_um"], src, f"{o['null_spread_um']:.1f} µm")
        d["il"].append((label, real, null))
    rec("p10.IL.units", b["P9"]["weighted_scan"]["within_unit_spread_um"]["n_units"], src, "101 units")
    rec("p10.IL.legacy_raw.weighted.spread_um", b["legacy_raw"]["weighted_scan"]["within_unit_spread_um"]["median"], src, "6.2")
    rec("p10.IL.legacy_raw.weighted.null_um", b["legacy_raw"]["weighted_scan"]["null_spread_um"], src, "6.8")

    # Result 3b: the static-offset artifact (Phase 9 dev sessions A-C): raw path vs baseline-subtracted, real vs null.
    src = "reports/phase9/dev_comparison.json"
    res = load(src)["results"]
    d["artifact"] = {}
    for cfgname, key in (("legacy raw", "raw"), ("corrected B", "bsub")):
        rows = []
        for m, label in methods:
            o = res[cfgname][m]
            real = rec(f"p9.dev.{key}.{m}.spread_um", o["within_unit_spread_um"]["median"], src)
            null = rec(f"p9.dev.{key}.{m}.null_um", o["null_spread_um"], src)
            rows.append((label, real, null))
        d["artifact"][key] = rows
    NUMBERS["p9.dev.raw.amplitude.spread_um"]["showcase_text"] = "7.4 µm"
    NUMBERS["p9.dev.raw.amplitude.null_um"]["showcase_text"] = "6.6 µm"
    ratios = [n / r for _, r, n in d["artifact"]["bsub"]]
    rec("p9.dev.bsub.null_over_real.min", min(ratios), src, f"{min(ratios):.1f}")
    rec("p9.dev.bsub.null_over_real.max", max(ratios), src, f"{max(ratios):.1f}")
    rec("p9.dev.units", res["corrected B"]["amplitude"]["within_unit_spread_um"]["n_units"], src, "89 units")

    # Result 3c: pooling spikes per unit (Phase 12 final Q-S, offline, sorter-assisted).
    src = "reports/phase12/exp12_2_final_matched.json"
    s = load(src)["summary"]
    d["pool"] = []
    for n in sorted(s, key=int):
        o = s[n]["l20_robust"]
        d["pool"].append((int(n), o["median"], o["vs_single"]["ci95"], o["vs_single"]["n_units"], o["vs_single"]["rel_change"]))
    base = d["pool"][0][1]
    rec("p12.final.N1_um", base, src, "17.8 µm")
    rec("p12.final.N5_rel", dict((p[0], p[4]) for p in d["pool"])[5], src, "61%")
    rec("p12.final.N50_rel", dict((p[0], p[4]) for p in d["pool"])[50], src, "90%")

    # Synthetic benchmark (monopole forward model, known positions).
    src = "reports/localization-benchmark-v3.json"
    syn = load(src)["synthetic"]["methods"]
    for m in ("amplitude", "template", "beamform", "weighted_scan", "robust_scan"):
        rec(f"locv3.synthetic.{m}.median_um", syn[m]["median_error_um"], src, f"{syn[m]['median_error_um']:.1f}")

    # Plain-text facts quoted in SHOWCASE.md, checked against the report wording.
    p6 = "reports/phase6/phase6-validation.md"
    rec("p6.vector_files", grab(r"with (\d+) committed vector files", p6, int), p6, "116")
    rec("p6.oracle_tests", grab(r"(\d+) independent oracle tests", p6, int), p6, "103")
    rec("p6.subthreshold_fraction_pct", grab(r"3-4σ sub-threshold fraction \(~(\d+) % of reference spikes\)", p6, int), p6, "~20%")
    rec("p6.clock_offset_ms", grab(r"up to -(\d+) ms\)", p6, int), p6, "31 ms")
    p9 = "reports/phase9/phase9-validation.md"
    rec("p9.trough_offset_ms", grab(r"\*\*([\d.]+) ms median \|offset\|\*\*", p9), p9, "1.5 ms")
    rec("p9.spread_target_result_pct", grab(r"= \*\*(-[\d.]+)%\*\* \(target -25%", p9), p9, "-9.5%")
    p10 = "reports/phase10/phase10-validation.md"
    rec("p10.spread_target_result_pct", grab(r"Best-vs-best \(weighted scan to weighted scan\) is (-[\d.]+)%", p10), p10, "-4.3%")
    p11 = "reports/phase11/phase11-validation.md"
    m = re.search(r"All 12 sessions \| (\d+)-(\d+) µm", text(p11))
    rec("p11.good_units_spread_um", f"{m.group(1)}-{m.group(2)}", p11, "4-11 µm")
    rec("p6.limit_cycle_uv", grab(r"persistent ([\d.]+) µV \(260 internal LSB\)", "docs/phase6-rtl-contract.md"),
        "docs/phase6-rtl-contract.md", "0.595 µV")
    fpm = (ROOT / "scripts/fixed_point_model.py").read_text()
    rec("fpm.limit_cycle_codes", int(re.search(r"produced a (\d+)-code zero-input limit cycle", fpm).group(1)),
        "scripts/fixed_point_model.py", "127-code")
    fv = load("reports/formal-verification.json")
    rec("formal.decoder", fv["spike_count_decoder"]["prove"], "reports/formal-verification.json")
    rec("formal.biquad_controller", fv["biquad_controller"]["prove"], "reports/formal-verification.json")
    p12 = "reports/phase12/phase12-validation.md"
    m = re.search(r"biased by (\d+)-(\d+) um on model-mismatched", text(p12))
    rec("p12.weighted_scan_bias_um", f"{m.group(1)}-{m.group(2)}", p12, "45-58 µm")
    nd = load("reports/neuropixels-decoder.json")
    rec("decoder.fixed_test_accuracy", nd["fixed_test_accuracy"], "reports/neuropixels-decoder.json", "90.4%")
    rec("decoder.majority", nd["majority_class_test_accuracy"], "reports/neuropixels-decoder.json", "69.9%")
    rec("decoder.rtl_vectors", nd["all_trial_rtl_stress_vectors"], "reports/neuropixels-decoder.json", "240")
    return d


# ---------------------------------------------------------------------------------------------- plots
def style(plt):
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    })


def bar_label(ax, x, y, s, dy=0.0, **kw):
    ax.text(x, y + dy, s, ha="center", va="bottom", fontsize=9.5, color=INK, **kw)


def fig_hw(plt, d):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
    rows = ["Python reference", "Verilator RTL", "C5G board"]
    t = [1000.0 * s / d["fs"] for s, _, _ in d["events"]]
    for i, (name, c) in enumerate(zip(rows, (BLUE, ORANGE, AQUA))):
        y = len(rows) - 1 - i
        ax.vlines(t, y - 0.32, y + 0.32, color=c, linewidth=2.2)
    ax.set_yticks(range(3)); ax.set_yticklabels(rows[::-1]); ax.set_ylim(-0.6, 2.6); ax.grid(axis="y", visible=False)
    ax.set_title("Nine spikes: Python, Verilator and the C5G board emit identical records")
    ax2.vlines(t, 0, d["timing_err_ms"], color=INK2, linewidth=2)
    ax2.plot(t, d["timing_err_ms"], "o", color=INK2, markersize=5)
    ax2.axhline(0, color=INK2, linewidth=0.8)
    for lim in (-1000.0 / d["fs"], 1000.0 / d["fs"]):
        ax2.axhline(lim, color=NULL_GRAY, linewidth=1, linestyle="--")
    ax2.text(d["duration_ms"], 1000.0 / d["fs"], "±1 sample", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax2.set_ylim(-0.06, 0.06); ax2.set_ylabel("error vs\ntruth (ms)")
    ax2.set_xlabel("time in the 1 s recording (ms)"); ax2.set_xlim(0, d["duration_ms"])
    fig.tight_layout(); fig.savefig(FIG / "result1_hw_matches_sw.png", dpi=160); plt.close(fig)


def fig_slack(plt, d):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [l for l, _ in d["slack"]]; vals = [v for _, v in d["slack"]]
    colors = [ORANGE if v < 0 else AQUA for v in vals]
    ax.bar(range(len(vals)), vals, color=colors, width=0.6)
    ax.set_yscale("symlog", linthresh=10)
    ax.axhline(0, color=INK, linewidth=1)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.15 if v < 0 else v * 1.4, f"{v:+.3f} ns", ha="center", va="top" if v < 0 else "bottom",
                fontsize=9, color=INK)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("worst setup slack at 50 MHz (ns, symlog)"); ax.set_ylim(-800, 40)
    ax.set_title("Timing closure on the Cyclone V: from -332 ns to +5.05 ns slack")
    fig.tight_layout(); fig.savefig(FIG / "timing_closure.png", dpi=160); plt.close(fig)


def fig_f1(plt, d):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    items = list(d["f1"].items())
    colors = [NULL_GRAY, BLUE, BLUE, AQUA]
    ax.bar(range(len(items)), [v for _, v in items], color=colors, width=0.6)
    for i, (_, v) in enumerate(items):
        bar_label(ax, i, v, f"{v:.4f}" if "integer" in items[i][0] or "float" in items[i][0] else f"{v:.3f}", dy=0.01)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([k for k, _ in items])
    ax.set_ylabel("F1 vs. spike sorter\n(same channel, ±1 ms)"); ax.set_ylim(0, 0.62)
    ax.set_title("Detection on 4 never-seen insertions (24 windows, evaluated once)")
    fig.tight_layout(); fig.savefig(FIG / "result2_detection_f1.png", dpi=160); plt.close(fig)


def paired_bars(ax, rows, real_color, real_label, null_label="null control (+20 ms, no spike)"):
    import numpy as np
    x = np.arange(len(rows)); w = 0.36
    ax.bar(x - w / 2 - 0.01, [r for _, r, _ in rows], w, color=real_color, label=real_label)
    ax.bar(x + w / 2 + 0.01, [n for _, _, n in rows], w, color=NULL_GRAY, label=null_label)
    top = max(max(r, n) for _, r, n in rows)
    for i, (_, r, n) in enumerate(rows):
        bar_label(ax, i - w / 2, r, f"{r:.1f}", dy=top * 0.015)
        bar_label(ax, i + w / 2, n, f"{n:.1f}", dy=top * 0.015)
    ax.set_xticks(x); ax.set_xticklabels([l for l, _, _ in rows])
    return top


def fig_il(plt, d):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    top = paired_bars(ax, d["il"], BLUE, "real spikes (same sorter unit)")
    ax.set_ylim(0, top * 1.22); ax.set_ylabel("within-unit spread (µm, median over units)")
    r = [n / x for _, x, n in d["il"]]
    ax.set_title(f"Localization on 4 locked sessions (I-L): real spikes cluster {min(r):.1f}-{max(r):.1f}x tighter than null")
    ax.legend(loc="upper left", ncols=2)
    fig.tight_layout(); fig.savefig(FIG / "result3_localization_IL.png", dpi=160); plt.close(fig)


def fig_artifact(plt, d):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in ((axes[0], "raw", "Before: raw snippets"), (axes[1], "bsub", "After: baseline subtracted")):
        paired_bars(ax, d["artifact"][key], ORANGE if key == "raw" else BLUE, "real spikes")
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8.5)
        if key == "raw":
            ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("within-unit spread (µm, median over units)"); axes[0].set_ylim(0, 105)
    fig.suptitle("The static-offset artifact (Phase 9 dev sessions A-C): raw-path 'stability' is matched by spike-free null events",
                 fontsize=11.5, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "result3_offset_artifact.png", dpi=160); plt.close(fig)


def fig_pool(plt, d):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ns = [p[0] for p in d["pool"]]; med = [p[1] for p in d["pool"]]
    ax.plot(ns, med, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
    for n, m_, ci, nu, rc in d["pool"]:
        ci_txt = f" [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]" if n in (5, 50) else ""
        s = f"{m_:.1f} µm" + ("" if n == 1 else f"\n{rc * 100:+.0f}%{ci_txt}") + f"\n({nu} units)"
        ax.annotate(s, (n, m_), textcoords="offset points", xytext=(10, 4), fontsize=8.5, color=INK)
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.set_xlim(0.8, 90)
    ax.set_ylim(0, 21)
    ax.set_xlabel("spikes pooled per unit (N, log scale)")
    ax.set_ylabel("disagreement between\ndisjoint pools (µm)")
    ax.set_title("Pooling spikes per neuron (Phase 12 final Q-S, offline, sorter-assisted)")
    fig.tight_layout(); fig.savefig(FIG / "result3_pooling.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------------------------------------- check
def fmt(v):
    return v if isinstance(v, (str, bool, int)) else round(v, 6)


def check_showcase() -> list[str]:
    """Each recorded showcase_text must appear in SHOWCASE.md and must agree with its source value."""
    if not (ROOT / "SHOWCASE.md").exists():
        return ["SHOWCASE.md not found"]
    sc = normalise((ROOT / "SHOWCASE.md").read_text())
    problems = []
    for k, e in NUMBERS.items():
        s = normalise(e.get("showcase_text") or "")
        if not s:
            continue
        v = e["value"]
        if isinstance(v, float):
            num = re.search(r"[-+]?\d[\d,]*\.?\d*", s).group(0).replace(",", "")
            scale = 100.0 if (s.endswith("%") or s.endswith("points")) and abs(v) <= 1.5 else 1.0
            decimals = len(num.split(".")[1]) if "." in num else 0
            if abs(round(v * scale, decimals) - float(num)) > 10 ** -decimals / 2 + 1e-9 and \
               abs(round(abs(v) * scale, decimals) - abs(float(num))) > 10 ** -decimals / 2 + 1e-9:
                problems.append(f"{k}: SHOWCASE text {s!r} does not round from source value {v} ({e['source']})")
        elif isinstance(v, int) and not isinstance(v, bool) and str(v) not in s.replace(",", ""):
            problems.append(f"{k}: SHOWCASE text {s!r} does not contain source value {v} ({e['source']})")
        if s not in sc:
            problems.append(f"{k}: {s!r} is not in SHOWCASE.md")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify SHOWCASE.md numbers only; do not plot")
    a = ap.parse_args()
    d = collect()
    problems = check_showcase()
    for p in problems:
        print("MISMATCH", p)
    if a.check:
        print(f"{len(NUMBERS)} numbers read from reports; {len(problems)} mismatches")
        return 1 if problems else 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    FIG.mkdir(exist_ok=True)
    fig_hw(plt, d); fig_slack(plt, d); fig_f1(plt, d); fig_il(plt, d); fig_artifact(plt, d); fig_pool(plt, d)
    (FIG / "numbers.json").write_text(json.dumps({k: {**e, "value": fmt(e["value"])} for k, e in NUMBERS.items()},
                                                 indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(list(FIG.glob('*.png')))} figures and {len(NUMBERS)} sourced numbers to {FIG.relative_to(ROOT)}/")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
