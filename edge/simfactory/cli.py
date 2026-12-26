"""Command-line demo: generate a short seeded Brain Factory session."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.io import save_session
from edge.simfactory.smoke import run_detector_smoke, run_localizer_smoke
from edge.simfactory.validate import validate_synthetic_fixtures


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux ru_maxrss is kilobytes.
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a seeded NeuroSig Brain Factory session. "
            "Priors are placeholders, not calibrated on real data."
        )
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=0.5)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--sample-rate", type=float, default=30_000.0)
    parser.add_argument(
        "--amplitude-model",
        choices=("offset_reciprocal", "line_source"),
        default="offset_reciprocal",
    )
    parser.add_argument("--neurons", type=int, default=None)
    parser.add_argument("--chunk-samples", type=int, default=4096)
    parser.add_argument("--adc", action="store_true")
    parser.add_argument("--noise-seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="run detector and localizer smoke tests")
    parser.add_argument(
        "--validate-fixtures",
        action="store_true",
        help="write a synthetic-fixture validation report; not real-data calibrated",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    probe_kind = "linear32" if args.channels <= 32 else "neuropixels_like"
    config = FactoryConfig(
        duration_s=args.duration,
        sample_rate_hz=args.sample_rate,
        n_channels=args.channels,
        probe_kind=probe_kind,
        amplitude_model=args.amplitude_model,
        n_neurons=args.neurons,
        chunk_samples=args.chunk_samples,
        enable_adc=args.adc,
    )
    overrides = None if args.noise_seed is None else {"noise": int(args.noise_seed)}
    t0 = time.perf_counter()
    session = generate_session(config, args.seed, seed_overrides=overrides)
    elapsed = time.perf_counter() - t0
    summary = session.summary()
    summary["runtime_s"] = elapsed
    summary["peak_rss_mb"] = _peak_rss_mb()
    if args.out is not None:
        save_session(session, args.out)
        summary["output_dir"] = str(args.out)
    if args.smoke:
        detector = run_detector_smoke(session)
        localizer = run_localizer_smoke(session)
        summary["detector_smoke"] = {k: v for k, v in detector.items() if k != "events"}
        summary["localizer_smoke"] = {
            k: v
            for k, v in localizer.items()
            if k not in {"events_baseline_subtracted", "null_events_baseline_subtracted"}
        }
    if args.validate_fixtures:
        report = validate_synthetic_fixtures()
        summary["validation"] = report
        if args.out is not None:
            path = Path(args.out) / "validation-synthetic.json"
            path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0
