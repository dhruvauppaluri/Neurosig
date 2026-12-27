"""Compare synthetic sessions with validation recordings. Locked test is unused."""

from __future__ import annotations

from typing import Any

import numpy as np

from collections import Counter

from edge.simfactory.calibration.extract import isi_stats, summarize_numeric
from edge.simfactory.calibration.regions import coarse_region
from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.priors import CalibrationTable
from edge.simfactory.validate import session_fixture_stats


def _wasserstein(a: list[float], b: list[float]) -> float | None:
    if not a or not b:
        return None
    try:
        from scipy.stats import wasserstein_distance
    except ImportError:
        return float(abs(np.median(a) - np.median(b)))
    return float(wasserstein_distance(a, b))


def synthetic_unit_stats(session) -> dict[str, Any]:
    rates = []
    cvs = []
    duration = session.config.duration_s
    resolvable = [neuron for neuron in session.neurons if not neuron.is_background]
    for neuron in resolvable:
        times = session.spikes.times_s[session.spikes.neuron_ids == neuron.neuron_id]
        rates.append(float(times.size / duration))
        stats = isi_stats(times)
        if stats["cv"] is not None:
            cvs.append(float(stats["cv"]))
    return {
        "n_neurons": len(resolvable),
        "regions": sorted({coarse_region(neuron.region) for neuron in resolvable}),
        "firing_rate_hz": summarize_numeric(rates),
        "cv": summarize_numeric(cvs),
        "rates": rates,
        "cvs": cvs,
        "fixture": session_fixture_stats(session),
    }


def compare_validation(
    validation_sessions: list[dict[str, Any]],
    split_manifest: dict[str, Any],
    priors: CalibrationTable,
    priors_path: str,
    *,
    seed: int = 21,
) -> dict[str, Any]:
    allowed = {row["insertion_id"] for row in split_manifest["validation"]}
    locked = {row["insertion_id"] for row in split_manifest["locked_test"]}
    comparisons = []
    for session in validation_sessions:
        insertion_id = session["record"]["insertion_id"]
        if insertion_id in locked:
            raise RuntimeError(f"locked test insertion reached validation comparison: {insertion_id}")
        if insertion_id not in allowed:
            continue
        real_rates = [float(u["firing_rate_hz"]) for u in session["units"] if u.get("firing_rate_hz") is not None]
        real_cv = [float(u["cv"]) for u in session["units"] if u.get("cv") is not None]
        region_counts = Counter(coarse_region(str(unit["region"])) for unit in session["units"])
        # Keep every validation region, including names absent from the fitted
        # table. population._choose_region maps those names to GLOBAL_FALLBACK.
        region_weights = {
            name: float(count) for name, count in region_counts.items() if count > 0
        }
        unmatched = {
            name: int(count)
            for name, count in region_counts.items()
            if name not in priors.regions or name == priors.global_fallback_region
        }
        n_units = len(session["units"])
        fallback_units = int(sum(unmatched.values()))
        fallback_share = None if n_units == 0 else float(fallback_units / n_units)
        recorded_channels = int(session.get("n_channels") or 384)
        # Factory geometry is a single stylized probe. Steinmetz files can
        # concatenate more than one probe, so comparison uses at most 384 sites.
        n_channels = 384 if recorded_channels >= 384 else recorded_channels
        n_neurons = int(min(48, max(8, len(session["units"]))))
        config = FactoryConfig(
            duration_s=4.0,
            n_channels=n_channels,
            probe_kind="neuropixels_like" if n_channels > 32 else "linear32",
            n_neurons=n_neurons,
            priors_path=priors_path,
            extra={"region_weights": region_weights} if region_weights else {},
        )
        synthetic = generate_session(config, seed)
        synth = synthetic_unit_stats(synthetic)
        comparisons.append(
            {
                "insertion_id": insertion_id,
                "subject_id": session["record"]["subject_id"],
                "source": session["record"]["source"],
                "validation_regions": session["regions"],
                "validation_n_units": len(session["units"]),
                "validation_n_channels": recorded_channels,
                "matched_region_weights": {
                    name: weight
                    for name, weight in region_weights.items()
                    if name in priors.regions and name != priors.global_fallback_region
                },
                "synthetic_region_weights": region_weights,
                "unmatched_validation_regions": unmatched,
                "fallback_share": fallback_share,
                "fallback_units": fallback_units,
                "synthetic_n_neurons": synth["n_neurons"],
                "synthetic_n_channels": n_channels,
                "synthetic_regions": synth["regions"],
                "real_firing_rate": summarize_numeric(real_rates),
                "synthetic_firing_rate": synth["firing_rate_hz"],
                "real_cv": summarize_numeric(real_cv),
                "synthetic_cv": synth["cv"],
                "wasserstein_firing_rate_hz": _wasserstein(real_rates, synth["rates"]),
                "wasserstein_cv": _wasserstein(real_cv, synth["cvs"]),
                "real_median_corr": session["correlation"].get("median_corr"),
                "note": (
                    "Synthetic sessions use a stylized Neuropixels-like probe with "
                    "the validation channel count and coarse region weights from "
                    "that validation insertion. They are not a replay of the real "
                    "probe trajectory, CCF coordinates, or trial structure."
                ),
            }
        )
    rate_gaps = [row["wasserstein_firing_rate_hz"] for row in comparisons if row["wasserstein_firing_rate_hz"] is not None]
    cv_gaps = [row["wasserstein_cv"] for row in comparisons if row["wasserstein_cv"] is not None]
    return {
        "n_validation_sessions_compared": len(comparisons),
        "locked_test_touched": False,
        "comparisons": comparisons,
        "median_wasserstein_firing_rate_hz": None if not rate_gaps else float(np.median(rate_gaps)),
        "median_wasserstein_cv": None if not cv_gaps else float(np.median(cv_gaps)),
        "priors_version": priors.version,
    }
