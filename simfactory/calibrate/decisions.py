"""Would a detector setting chosen on synthetic sessions also be the better one on real recordings?

Every setting below differs from the frozen detector (``real_v2``) in one respect. Each is scored on real recordings
against the spike sorter, and on synthetic sessions against the simulated units a sorter would report. What is compared
is the change in F1 against the frozen detector, not the F1 itself. The list was fixed before any result was seen.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.decisions validation ibl_v3 ibl_v4

The first argument is the split (calibration or validation). Writes reports/simfactory/decisions_<split>.{json,md}.
The sorter misses spikes and has its own errors, so "real" means agreement with the sorter, not truth.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from simfactory.calibrate import refine_v4 as v4, splits
from simfactory.prior_set import load_priors

VARIANTS: dict[str, dict[str, Any]] = {
    "frozen": {},
    "threshold 3.5": {"threshold_sigma": 3.5}, "threshold 4.5": {"threshold_sigma": 4.5},
    "threshold 5": {"threshold_sigma": 5.0}, "threshold 6": {"threshold_sigma": 6.0},
    "high-pass 300": {"highpass_hz": 300.0}, "high-pass 600": {"highpass_hz": 600.0},
    "low-pass 3000": {"lowpass_hz": 3000.0}, "low-pass 6000": {"lowpass_hz": 6000.0},
    "no reference": {"car": "none"}, "mean reference": {"car": "mean"},
    "merge 0.25 ms": {"merge_ms": 0.25}, "merge 1 ms": {"merge_ms": 1.0},
    "merge within 50 um": {"merge": "nms", "merge_radius_um": 50.0},
    "merge within 100 um": {"merge": "nms", "merge_radius_um": 100.0},
    "merge within 150 um": {"merge": "nms", "merge_radius_um": 150.0},
    "refractory 0.5 ms": {"refractory_ms": 0.5}, "refractory 2 ms": {"refractory_ms": 2.0},
    "add neighbours": {"spatial_weight": 0.3},
}
CHUNKS = (640, 720, 800)
SEEDS = tuple(range(9001, 9025))
SCORES = ("all", "good")                 # reference: every sorted cluster, or the well isolated units
N_BOOT = 2000


def detect_all(x_uv: np.ndarray, xyz_um: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Events of every variant on one 1 s chunk, with the blocks and cross-block step of ``evaluate.detect``."""
    from scripts.phase5 import detectors as p5
    from simfactory.calibrate.real_merge import BLOCK, FS
    from simfactory.evaluate import _active_channels, _dedupe_cross_bank, load_frozen_v2

    frozen = load_frozen_v2()
    parts: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTS}
    for b in range(0, x_uv.shape[1], BLOCK):
        cols = np.arange(b, min(b + BLOCK, x_uv.shape[1]))
        cols = cols[_active_channels(x_uv[:, cols])]
        if cols.size == 0:
            continue
        # The stages of run_detector, each run once per distinct setting of what precedes it (test_decisions compares).
        filtered, referenced, cleaned = {}, {}, {}
        for name, change in VARIANTS.items():
            c = frozen.replace(**change)
            band = (c.highpass_hz, c.lowpass_hz)
            front = (*band, c.car, c.spatial_weight)
            before_merge = (*front, c.threshold_sigma, c.refractory_ms)
            if band not in filtered:
                filtered[band] = p5.filter_causal(x_uv[:, cols], c)
            if front not in referenced:
                ref = p5.common_reference(filtered[band], c.car)
                if c.spatial_weight > 0:
                    ref = ref @ p5.spatial_matrix(xyz_um[cols], c.spatial_weight, c.spatial_radius_um).T
                referenced[front] = (ref, *p5.estimate_noise_variant(ref, c))
            if before_merge not in cleaned:
                ref, base, sigma = referenced[front]
                gated, _ = p5.shape_gate(p5.detect_channel_events(ref, base, sigma, c, None), ref, base, c)
                cleaned[before_merge] = p5.spatial_artifact_veto(gated, cols.size, c)[0]
            events = p5.merge_global(cleaned[before_merge], c) if c.merge == "global" else p5.merge_nms(
                cleaned[before_merge], xyz_um[cols], c)
            parts[name].append(np.array([(e.sample, cols[e.channel], e.normalized_amplitude, b // BLOCK) for e in events],
                                        dtype=float).reshape(-1, 4))
    out = {}
    for name, rows in parts.items():
        s, ch, amp, block = np.concatenate(rows).T
        s, ch, block = s.astype(np.int64), ch.astype(np.int64), block.astype(np.int64)
        keep = _dedupe_cross_bank(s, ch, amp, block, xyz_um, FS)
        out[name] = {"s": s[keep], "ch": ch[keep], "amp": amp[keep]}
    return out


def real_job(args: tuple[dict[str, Any], int]) -> dict[str, Any]:
    from simfactory.calibrate import real_merge as rm

    row, k = args
    if row["split"] == splits.LOCKED:
        raise ValueError("the locked split is never read")
    side = json.loads(rm.SIDE_PATH.read_text())[row["pid"]]
    meta = rm.insertion_meta(row, side["session_path"])
    spikes, xyz = rm.load_sorter(row["pid"], row["probe"], side)
    _, reverse = rm.sync_maps(np.load(rm.CHUNK_DIR / f"{row['pid']}.timestamps.npy", allow_pickle=False))
    sample = np.rint(np.asarray(reverse(spikes["session_s"]), dtype=float)).astype(np.int64) - k * rm.FS_INT
    return v4.event_table(detect_all(rm.load_chunk(meta, k, []), xyz), sample, spikes["peak_ch"].astype(np.int64),
                          spikes["good"].astype(bool), xyz)


def synthetic_job(args: tuple[str, int]) -> dict[str, Any]:
    from simfactory.config import FactoryConfig, ProbeConfig
    from simfactory.generate import generate_session
    from simfactory.report import observed_trace, spike_channels, spike_positions_um

    priors, seed = args
    session = generate_session(FactoryConfig(duration_s=1.0, priors=priors, probe=ProbeConfig(kind="np1_384")), seed)
    xyz = session.placement.array.xyz_um()
    return v4.event_table(detect_all(observed_trace(session).astype(np.float64), xyz), session.spikes.sample.astype(np.int64),
                          spike_channels(session, spike_positions_um(session)),
                          session.neurons["multiunit"][session.spikes.neuron_id] == 0.0, xyz)


def counts(tables: list[dict[str, Any]], score: str) -> np.ndarray:
    """[variant, (matched, detections + reference spikes)] summed over the chunks of one recording."""
    ref = sum(t["n_good"] + (t["n_other"] if score == "all" else 0) for t in tables)
    return np.array([[sum(t["variants"][v][f"tp_{score}"] for t in tables),
                      sum(t["variants"][v]["n"] for t in tables) + ref] for v in VARIANTS], dtype=float)


def f1_change(groups: list[list[dict[str, Any]]], score: str) -> dict[str, np.ndarray]:
    """Pooled F1 of every variant minus that of the frozen detector, with a bootstrap over recordings."""
    c = np.stack([counts(g, score) for g in groups])
    f1 = lambda total: 2 * total[..., 0] / total[..., 1]  # noqa: E731
    value = f1(c.sum(axis=0))
    pick = np.random.default_rng(0).integers(len(c), size=(N_BOOT, len(c)))
    boot = f1(c[pick].sum(axis=1))
    lo, hi = np.quantile(boot - boot[:, :1], (0.025, 0.975), axis=0)
    return {"f1": value, "change": value - value[0], "low": lo, "high": hi}


def agreement(real: dict[str, np.ndarray], synthetic: dict[str, np.ndarray]) -> dict[str, Any]:
    """How well the changes on synthetic sessions predict those on real recordings."""
    a, b = real["change"][1:], synthetic["change"][1:]
    sure = (real["low"][1:] > 0) | (real["high"][1:] < 0)
    pick = int(np.argmax(synthetic["change"]))
    return {"rank_correlation": float(spearmanr(a, b).statistic), "clear_on_real": int(sure.sum()),
            "same_sign_when_clear": int(np.sum(np.sign(a[sure]) == np.sign(b[sure]))),
            "mean_absolute_error": float(np.mean(np.abs(a - b))), "largest_error": float(np.max(np.abs(a - b))),
            "largest_error_at": list(VARIANTS)[1 + int(np.argmax(np.abs(a - b)))],
            "chosen_on_synthetic": list(VARIANTS)[pick], "real_change_of_that_choice": float(real["change"][pick]),
            "best_real_change": float(real["change"].max()), "best_on_real": list(VARIANTS)[int(np.argmax(real["change"]))]}


def compare(real: list[list[dict[str, Any]]], synthetic: dict[str, list[list[dict[str, Any]]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for score in SCORES:
        r = f1_change(real, score)
        out[score] = {"real": {k: v.tolist() for k, v in r.items()}}
        for name, groups in synthetic.items():
            s = f1_change(groups, score)
            out[score][name] = {**{k: v.tolist() for k, v in s.items()}, "agreement": agreement(r, s)}
    return out


def markdown(result: dict[str, Any]) -> str:
    names, lines = result["priors"], [
        f"# Detector choices on synthetic and on real recordings ({result['split']} mice)", "",
        f"Command: `{result['command']}`. {result['n_recordings']} recordings, {len(CHUNKS)} one-second chunks each; "
        f"{len(SEEDS)} synthetic one-second sessions per priors, 384 channels.", "",
        "Change in F1 against the frozen detector when one setting is changed. Real: agreement with the spike sorter, which is "
        "not truth. 95% intervals are bootstraps over recordings.", ""]
    for score, title in (("all", "Reference: all sorted clusters"), ("good", "Reference: well isolated units only")):
        block = result["scores"][score]
        lines += [f"## {title}", "", "| setting | real | 95% interval | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names),
                  f"| frozen detector, F1 | {block['real']['f1'][0]:.3f} | | " + " | ".join(f"{block[n]['f1'][0]:.3f}" for n in names) + " |"]
        for i, v in enumerate(VARIANTS):
            if i:
                r = block["real"]
                lines.append(f"| {v} | {r['change'][i]:+.3f} | {r['low'][i]:+.3f} to {r['high'][i]:+.3f} | "
                             + " | ".join(f"{block[n]['change'][i]:+.3f}" for n in names) + " |")
        lines += ["", "| agreement with real | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        a = [block[n]["agreement"] for n in names]
        lines += ["| rank correlation of the changes | " + " | ".join(f"{x['rank_correlation']:.2f}" for x in a) + " |",
                  "| same direction, where the real one is clear | " + " | ".join(
                      f"{x['same_sign_when_clear']} of {x['clear_on_real']}" for x in a) + " |",
                  "| mean error of the predicted change | " + " | ".join(f"{x['mean_absolute_error']:.3f}" for x in a) + " |",
                  "| largest error | " + " | ".join(f"{x['largest_error']:.3f} ({x['largest_error_at']})" for x in a) + " |",
                  "| best setting on synthetic, and its real change | " + " | ".join(
                      f"{x['chosen_on_synthetic']}: {x['real_change_of_that_choice']:+.3f}" for x in a) + " |",
                  f"| best possible real change | {a[0]['best_on_real']}: {a[0]['best_real_change']:+.3f} |" + " |" * (len(names) - 1), ""]
    return "\n".join(lines)


def run_result(split: str, priors: list[str], rows: list[dict[str, Any]], real: list[list[dict[str, Any]]],
               made: dict[str, list[list[dict[str, Any]]]]) -> dict[str, Any]:
    return {"version": "decisions-1", "command": f"python -m simfactory.calibrate.decisions {split} {' '.join(priors)}",
            "split": split, "n_recordings": len(rows), "pids": [r["pid"] for r in rows], "chunks_s": list(CHUNKS),
            "seeds": list(SEEDS), "priors": priors, "priors_digest": {p: load_priors(p).digest for p in priors},
            "variants": VARIANTS, "scores": compare(real, made)}


def run(split: str, priors: list[str]) -> dict[str, Any]:
    from simfactory.calibrate import real_merge as rm

    rows = [r for r in rm.select_insertions(json.loads(splits.MANIFEST_PATH.read_text())) if r["split"] == split]
    with ProcessPoolExecutor(4) as pool:
        flat = list(pool.map(real_job, [(r, k) for r in rows for k in CHUNKS]))
        made = {p: [[t] for t in pool.map(synthetic_job, [(p, s) for s in SEEDS])] for p in priors}
    real = [flat[i: i + len(CHUNKS)] for i in range(0, len(flat), len(CHUNKS))]
    return run_result(split, priors, rows, real, made)


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] not in (splits.CALIBRATION, splits.VALIDATION):
        raise SystemExit(__doc__)
    result = run(sys.argv[1], sys.argv[2:])
    target = splits.REPO / "reports" / "simfactory" / f"decisions_{sys.argv[1]}"
    target.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    target.with_suffix(".md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
