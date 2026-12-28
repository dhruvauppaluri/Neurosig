"""Acceptance checks for the generator, with measured runtime and memory.

    .venv/bin/python -m simfactory.acceptance --priors ibl_v3
writes reports/simfactory/acceptance_<priors>.{json,md}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

from simfactory.config import FactoryConfig, ProbeConfig
from simfactory.evaluate import PEAK_CHANNEL_METHOD
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors
from simfactory.report import evaluate_session, jsonable
from simfactory.store import trace_digest, truth_arrays, truth_digest

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "simfactory"
SEEDS = (7, 8)
EVALUATION_SEEDS = (3, 7, 11, 12)
NOISE_SEED = 99
NOISE_ONLY = {"channel_gain", "channel_offset_uv", "channel_noise_uv", "channel_common_noise_uv", "channel_status"}


def determinism(priors: str) -> dict[str, Any]:
    config = FactoryConfig(duration_s=5.0, priors=priors, probe=ProbeConfig(kind="np1_32"))
    first, again = generate_session(config, SEEDS[0]), generate_session(config, SEEDS[0])
    other = generate_session(config, SEEDS[1])
    noise = generate_session(config, SEEDS[0], {"noise": NOISE_SEED})
    base, noisy = truth_arrays(first), truth_arrays(noise)
    changed = sorted(k for k in base if not np.array_equal(base[k], noisy[k], equal_nan=base[k].dtype.kind == "f"))
    digests = {"seed_7": (truth_digest(first), trace_digest(first)),
               "seed_7_again": (truth_digest(again), trace_digest(again)),
               "seed_8": (truth_digest(other), trace_digest(other)),
               "seed_7_new_noise": (truth_digest(noise), trace_digest(noise))}
    differs = {
        "neurons": not np.array_equal(first.neurons.xyz_um, other.neurons.xyz_um),
        "latents": any(not np.array_equal(v, other.latent.values.get(k)) for k, v in first.latent.values.items()),
        "spikes": not np.array_equal(first.spikes.sample, other.spikes.sample),
        "trace": digests["seed_7"][1] != digests["seed_8"][1]}
    return {"digests": digests,
            "two_seeds_differ": differs, "same_seed_identical": digests["seed_7"] == digests["seed_7_again"],
            "noise_seed_changes_trace": digests["seed_7"][1] != digests["seed_7_new_noise"][1],
            "truth_arrays_changed_by_noise_seed": changed,
            "noise_seed_alters_noise_only": set(changed) <= NOISE_ONLY}


def runtime(priors: str, probe: str, duration_s: float) -> dict[str, Any]:
    """One session in its own process, so the peak memory belongs to it alone."""
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run([sys.executable, "-m", "simfactory", "generate", "--seed", "7", "--duration", str(duration_s),
                               "--probe", probe, "--priors", priors, "--out", str(Path(folder) / "s")],
                              check=True, capture_output=True, text=True)
    return json.loads(done.stdout)


def smoke(priors: str, probe: str, seed: int) -> dict[str, Any]:
    session = generate_session(FactoryConfig(duration_s=10.0, priors=priors, probe=ProbeConfig(kind=probe)), seed)
    full = evaluate_session(session, decode=False)
    found, methods = full["detection"]["real_v2"], full["localization"]["methods"]
    amplitude, peak = methods["amplitude"], methods[PEAK_CHANNEL_METHOD]
    return {"seed": seed, "probe": probe, "neurons": len(session.neurons), "spikes": len(session.spikes),
            "precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
            "chance_f1": found["chance"]["f1_mean"],
            "median_error_um": amplitude["baseline_on"]["real"]["median_error_um"],
            "null_error_um": amplitude["baseline_on"]["null"]["median_error_um"],
            "no_baseline_um": amplitude["baseline_off"]["real"]["median_error_um"],
            "peak_channel_um": peak["real"]["median_error_um"],
            "axial_um": amplitude["baseline_on"]["real"]["median_axial_error_um"],
            "null_axial_um": amplitude["baseline_on"]["null"]["median_axial_error_um"],
            "peak_channel_axial_um": peak["real"]["median_axial_error_um"]}


def evidence(priors: str) -> dict[str, Any]:
    payload = load_priors(priors).payload
    grouped: dict[str, list[str]] = {}
    for key, label in payload["evidence"].items():
        grouped.setdefault(str(label), []).append(key)
    return {"by_group": grouped, "detail": payload.get("evidence_detail", {})}


def _cell(value: Any) -> str:
    return "n/a" if value is None else f"{value:.3g}" if isinstance(value, float) else str(value)


def markdown(r: dict[str, Any]) -> str:
    d = r["determinism"]
    lines = ["# Generator acceptance", "", f"Command: `{r['command']}`. Priors `{r['priors']}`, digest "
             f"`{r['priors_digest'][:16]}`.", "", "| check | result |", "|---|---|"]
    lines += [f"| two seeds differ in {k} | {v} |" for k, v in d["two_seeds_differ"].items()]
    lines += [f"| same seed gives identical truth and trace checksums | {d['same_seed_identical']} |",
              f"| a new noise seed changes the trace | {d['noise_seed_changes_trace']} |",
              f"| a new noise seed alters nothing but noise | {d['noise_seed_alters_noise_only']} (truth arrays changed: "
              f"{', '.join(d['truth_arrays_changed_by_noise_seed']) or 'none'}) |", "",
              "## Runtime and memory", "", "One process per session, on a shared 4-core container.", "",
              "| probe | simulated s | neurons | spikes | truth s | render and save s | peak RSS MB |",
              "|---|---|---|---|---|---|---|"]
    for row in r["runtime"]:
        s = row["session"]
        lines.append(f"| {s['channels']} channels | {s['duration_s']} | {s['neurons']} | {s['spikes']} | "
                     f"{row['seconds']['sample_truth']} | {row['seconds']['render_and_save']} | {row['peak_rss_mb']} |")
    lines += ["", "Peak RSS includes the pages of the memory-mapped output trace (23 MB per second at 384 channels), which the",
              "system can drop. The rest does not grow with duration."]
    keys = ("precision", "recall", "f1", "chance_f1", "median_error_um", "null_error_um", "no_baseline_um", "peak_channel_um",
            "axial_um", "null_axial_um", "peak_channel_axial_um")
    lines += ["", "## Detector and localizer against simulator truth", "",
              "Detector `real_v2` (30 kHz, CAR, 4 sigma), amplitude localizer with baseline subtraction, 10 s sessions. The",
              "null columns are the same localizer at spike-free times, scored against the same truth. The peak-channel columns put",
              "every event at its loudest site. The first error columns are 3-D and include depth away from the shank, which",
              "these sites barely constrain and whose spread is assumed; the last three are along the shank.", "",
              "| probe | seed | neurons | " + " | ".join(k.replace("_", " ") for k in keys) + " |",
              "|" + "---|" * (len(keys) + 3)]
    lines += [f"| {s['probe']} | {s['seed']} | {s['neurons']} | " + " | ".join(_cell(s[k]) for k in keys) + " |"
              for s in r["smoke"]]
    wins = sum(s["axial_um"] < s["peak_channel_axial_um"] for s in r["smoke"])
    lines += ["", f"Along the shank the amplitude localizer beats the loudest-site baseline in {wins} of {len(r['smoke'])} "
              "sessions. Being better than the null does not make it better than that baseline."]
    lines += ["", "## Evidence behind the priors", ""]
    lines += [f"* {label}: {', '.join(names)}" for label, names in r["evidence"]["by_group"].items()]
    lines += ["", "| parameter | evidence |", "|---|---|"]
    lines += [f"| {k} | {v['evidence']}: {v['reason']} |" for k, v in r["evidence"]["detail"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priors", default="ibl_v3")
    priors = parser.parse_args().priors
    report = jsonable({
        "command": f"python -m simfactory.acceptance --priors {priors}", "priors": priors,
        "priors_digest": load_priors(priors).digest, "determinism": determinism(priors),
        "runtime": [runtime(priors, "np1_32", 10.0), runtime(priors, "np1_384", 10.0), runtime(priors, "np1_384", 60.0)],
        "smoke": [smoke(priors, p, s) for p in ("np1_32", "np1_384") for s in EVALUATION_SEEDS],
        "evidence": evidence(priors)})
    (REPORT_DIR / f"acceptance_{priors}.json").write_text(json.dumps(report, indent=1) + "\n")
    text = markdown(report)
    (REPORT_DIR / f"acceptance_{priors}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
