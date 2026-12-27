"""Run the declared Brain Factory stress sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.stress.evaluate import score_session
from edge.simfactory.stress.sweeps import (
    BREAKING_POINT_RULES,
    COMBINATIONS,
    DURATION_S,
    FACTORS,
    N_CHANNELS,
    SEEDS,
)


def _median(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return float(np.median(np.asarray(clean, dtype=np.float64)))


def config_for_level(level: dict[str, Any]) -> FactoryConfig:
    extra: dict[str, Any] = {}
    if level.get("stress") is not None:
        extra["stress"] = dict(level["stress"])
    if level.get("region_weights") is not None:
        extra["region_weights"] = dict(level["region_weights"])
    if level.get("behavior_model") is not None:
        extra["behavior_model"] = str(level["behavior_model"])
    kwargs: dict[str, Any] = {
        "duration_s": DURATION_S,
        "n_channels": N_CHANNELS,
        "n_neurons": level.get("n_neurons"),
        "n_background_units": int(level.get("n_background_units", 4)),
        "noise_uv": level.get("noise_uv"),
        "correlated_noise": bool(level.get("correlated_noise", True)),
        "amplitude_model": str(level.get("amplitude_model", "offset_reciprocal")),
        "enable_adc": bool(level.get("enable_adc", False)),
        "adc_bits": int(level.get("adc_bits", 16)),
        "adc_full_scale_uv": float(level.get("adc_full_scale_uv", 135.0)),
        "extra": extra,
    }
    return FactoryConfig(**kwargs)


def run_one(level: dict[str, Any], seed: int) -> dict[str, Any]:
    config = config_for_level(level)
    t0 = time.perf_counter()
    try:
        session = generate_session(config, seed)
        scored = score_session(session)
        elapsed = time.perf_counter() - t0
        return {
            "seed": int(seed),
            "ok": True,
            "runtime_s": elapsed,
            "config": config.to_dict(),
            "seeds": session.seeds.to_dict(),
            "behavior_model": session.provenance.get("behavior_model"),
            "stress": session.provenance.get("stress"),
            **scored,
        }
    except Exception as exc:  # noqa: BLE001 - record the failure; do not invent a score
        return {
            "seed": int(seed),
            "ok": False,
            "runtime_s": time.perf_counter() - t0,
            "config": config.to_dict(),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _level_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [row for row in rows if row.get("ok")]
    return {
        "n_seeds": len(rows),
        "n_ok": len(ok_rows),
        "seeds": [int(row["seed"]) for row in rows],
        "median_f1_vs_resolvable_ground_truth": _median(
            [row["detector"]["f1_vs_resolvable_ground_truth"] for row in ok_rows]
        ),
        "median_f1_vs_all_ground_truth": _median(
            [row["detector"]["f1_vs_all_ground_truth"] for row in ok_rows]
        ),
        "median_baseline_subtracted_error_um": _median(
            [row["localization"]["baseline_subtracted_median_error_um"] for row in ok_rows]
        ),
        "median_raw_error_um": _median(
            [row["localization"]["raw_median_error_um"] for row in ok_rows]
        ),
        "median_decoder_r2": _median([row["decoder"]["r2"] for row in ok_rows]),
        "median_runtime_s": _median([row["runtime_s"] for row in rows]),
        "null_windows_spike_free": all(
            row["localization"]["null_check"]["null_windows_spike_free"] for row in ok_rows
        )
        if ok_rows
        else False,
        "n_null_windows_with_ground_truth_spike": int(
            sum(row["localization"]["null_check"]["n_null_windows_with_ground_truth_spike"] for row in ok_rows)
        ),
        "failure_examples": [
            {"seed": row["seed"], "examples": row.get("failure_examples", []), "error": row.get("error")}
            for row in rows
            if (not row.get("ok")) or row.get("failure_examples")
        ],
    }


def first_breaking_point(
    summaries: list[dict[str, Any]],
    *,
    metric_key: str,
    baseline_value: float | None,
    threshold: float,
    direction: str,
) -> dict[str, Any]:
    if baseline_value is None:
        return {
            "found": False,
            "reason": "baseline median was unavailable",
            "level_id": None,
        }
    for summary in summaries[1:]:
        value = summary.get(metric_key)
        if value is None:
            continue
        if direction == "drop" and (baseline_value - float(value)) >= threshold:
            return {
                "found": True,
                "level_id": summary["level_id"],
                "median": float(value),
                "baseline_median": float(baseline_value),
                "delta": float(value) - float(baseline_value),
            }
        if direction == "rise" and (float(value) - baseline_value) >= threshold:
            return {
                "found": True,
                "level_id": summary["level_id"],
                "median": float(value),
                "baseline_median": float(baseline_value),
                "delta": float(value) - float(baseline_value),
            }
    return {
        "found": False,
        "reason": "no breaking point was found in the swept range",
        "level_id": None,
        "baseline_median": float(baseline_value),
    }


def run_level(level: dict[str, Any], seeds: tuple[int, ...] = SEEDS) -> dict[str, Any]:
    rows = [run_one(level, seed) for seed in seeds]
    summary = _level_summary(rows)
    summary["level_id"] = level["id"]
    summary["level"] = {key: value for key, value in level.items() if key != "stress"}
    if level.get("stress") is not None:
        summary["level"]["stress"] = dict(level["stress"])
    summary["per_seed"] = rows
    return summary


def run_suite(*, seeds: tuple[int, ...] = SEEDS) -> dict[str, Any]:
    t0 = time.perf_counter()
    factors_out = []
    for factor in FACTORS:
        print(f"factor {factor['name']}", flush=True)
        level_summaries = []
        for level in factor["levels"]:
            print(f"  level {level['id']}", flush=True)
            level_summaries.append(run_level(level, seeds))
        baseline = level_summaries[0]
        factors_out.append(
            {
                "name": factor["name"],
                "baseline": factor["baseline"],
                "levels": [
                    {key: value for key, value in summary.items() if key != "per_seed"}
                    | {"per_seed": summary["per_seed"]}
                    for summary in level_summaries
                ],
                "breaking_points": {
                    "detector": first_breaking_point(
                        level_summaries,
                        metric_key="median_f1_vs_resolvable_ground_truth",
                        baseline_value=baseline["median_f1_vs_resolvable_ground_truth"],
                        threshold=BREAKING_POINT_RULES["detector_f1_drop"],
                        direction="drop",
                    ),
                    "localization": first_breaking_point(
                        level_summaries,
                        metric_key="median_baseline_subtracted_error_um",
                        baseline_value=baseline["median_baseline_subtracted_error_um"],
                        threshold=BREAKING_POINT_RULES["localization_error_rise_um"],
                        direction="rise",
                    ),
                    "decoder": first_breaking_point(
                        level_summaries,
                        metric_key="median_decoder_r2",
                        baseline_value=baseline["median_decoder_r2"],
                        threshold=BREAKING_POINT_RULES["decoder_r2_drop"],
                        direction="drop",
                    ),
                },
            }
        )
    combinations_out = []
    for combo in COMBINATIONS:
        print(f"combination {combo['name']}", flush=True)
        summary = run_level(combo["level"], seeds)
        combinations_out.append(
            {
                "name": combo["name"],
                "declared": combo["declared"],
                "summary": {key: value for key, value in summary.items() if key != "per_seed"},
                "per_seed": summary["per_seed"],
            }
        )
    default_short = generate_session(
        FactoryConfig(duration_s=0.25, n_channels=32, n_neurons=6, n_background_units=2, chunk_samples=512),
        seed=21,
    )
    return {
        "label": "simulator-dependent synthetic stress results",
        "locked_test_loaded": False,
        "seeds": list(seeds),
        "duration_s": DURATION_S,
        "n_channels": N_CHANNELS,
        "breaking_point_rules": BREAKING_POINT_RULES,
        "default_generator_checksums": {
            "seed": 21,
            "duration_s": 0.25,
            "n_neurons": 6,
            "n_background_units": 2,
            "chunk_samples": 512,
            "ground_truth_checksum": default_short.ground_truth_checksum(),
            "trace_checksum": default_short.trace_checksum(),
        },
        "factors": factors_out,
        "combinations": combinations_out,
        "not_run": [],
        "runtime_s": time.perf_counter() - t0,
        "honesty": {
            "synthetic_localization": "error against simulator ground truth only",
            "real_data_accuracy": "not claimed",
            "detector": "detect_real with frozen_real_detector; not the MEArec/RTL detector",
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Brain Factory adversarial stress-test suite.")
    parser.add_argument("--out", type=Path, default=Path(".neurosig-bf-5"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_suite()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "stress_results.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"wrote": str(path), "runtime_s": report["runtime_s"]}, indent=2))
    return 0
