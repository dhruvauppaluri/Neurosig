"""Command line: generate, verify and evaluate synthetic sessions.

    .venv/bin/python -m simfactory demo --seed 7
    .venv/bin/python -m simfactory generate --seed 7 --out data/simfactory/s7 --set duration_s=20
    .venv/bin/python -m simfactory verify data/simfactory/s7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time
from typing import Any

import numpy as np

from simfactory.config import FactoryConfig, ProbeConfig
from simfactory.contracts import VirtualSession
from simfactory.generate import generate_session
from simfactory.store import save_session, verify_session


def parse_updates(items: list[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--set needs key=value, got {item!r}")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def summarize(session: VirtualSession) -> dict[str, Any]:
    neurons = session.neurons
    counts = np.bincount(session.spikes.neuron_id, minlength=len(neurons))
    rates = counts / session.config.duration_s
    regions, sizes = np.unique(np.asarray(neurons.region), return_counts=True)
    return {
        "priors": session.provenance["priors"]["name"], "priors_status": session.provenance["priors"]["status"],
        "trajectory": session.placement.trajectory, "channels": session.placement.array.n_channels,
        "duration_s": session.config.duration_s, "neurons": len(neurons), "spikes": len(session.spikes),
        "neurons_by_region": {str(r): int(n) for r, n in zip(regions, sizes)},
        "median_rate_hz": round(float(np.median(rates)), 2),
        "median_amplitude_uv": round(float(np.median(neurons["amplitude_uv"])), 1),
        "median_noise_uv": round(float(np.median(session.channels.noise_uv)), 1),
        "trials": len(session.behavior.trials["start_s"]),
    }


def build_config(args: argparse.Namespace) -> FactoryConfig:
    base = FactoryConfig(duration_s=args.duration, priors=args.priors, probe=ProbeConfig(kind=args.probe))
    return base.with_updates(parse_updates(args.set))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m simfactory", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "generate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--seed", type=int, default=7)
        cmd.add_argument("--duration", type=float, default=5.0)
        cmd.add_argument("--probe", default="np1_32" if name == "demo" else "np1_384")
        cmd.add_argument("--priors", default="placeholder")
        cmd.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                         help="config override with a dotted key, e.g. recording.drift_um=20")
        cmd.add_argument("--out", type=Path, required=name == "generate", default=Path("data/simfactory/demo"))
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    if args.command == "verify":
        result = verify_session(args.directory)
        print(json.dumps(result))
        return 0 if all(result.values()) else 1

    started = time.perf_counter()
    session = generate_session(build_config(args), args.seed)
    sampled = time.perf_counter()
    record = save_session(session, args.out)
    report = {"session": summarize(session), "truth_sha256": record["truth"]["sha256"],
              "trace_sha256": record["trace"]["sha256"], "out": str(args.out),
              "seconds": {"sample_truth": round(sampled - started, 2),
                          "render_and_save": round(time.perf_counter() - sampled, 2)},
              "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    if args.command == "demo":
        from simfactory.report import quick_evaluation

        report["evaluation"] = quick_evaluation(session)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
