"""Fit versioned factory priors from the calibration split only."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge.simfactory.calibration.extract import summarize_numeric
from edge.simfactory.calibration.regions import coarse_region
from edge.simfactory.calibration.shrink import shrink_mean, shrink_std
from edge.simfactory.priors import (
    BehaviorPrior,
    CalibrationTable,
    RecordingPrior,
    RegionPrior,
    WaveformClassPrior,
    placeholder_priors,
)


FITTED_VERSION = "bf2-ibl-steinmetz-v1"
PLACEHOLDER_FIELDS = {
    "recording.neighbor_corr": "Channel covariance was not measured because raw AP traces were not decoded.",
    "recording.gain_std": "Per-channel gain was not measured from the loaded files.",
    "recording.offset_uv_std": "Per-channel offset was not measured from the loaded files.",
    "recording.artifact_rate_hz": "Artifact rate was not measured.",
    "recording.artifact_amplitude_uv": "Artifact amplitude was not measured.",
    "recording.common_mode_uv": "Common-mode amplitude was not measured.",
    "behavior.wheel_gain": "Wheel encoder units were summarized, but the factory wheel_gain mapping was not fit.",
    "waveform.repolarization": "Template repolarization was not measured from the loaded waveforms.",
    "waveform.jitter_samples": "Template jitter was not measured from the loaded waveforms.",
}


def _values(units: list[dict[str, Any]], key: str) -> list[float]:
    out = []
    for unit in units:
        value = unit.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            out.append(number)
    return out


def fit_from_sessions(
    sessions: list[dict[str, Any]],
    split_manifest: dict[str, Any],
) -> tuple[CalibrationTable, dict[str, Any]]:
    allowed = {row["insertion_id"] for row in split_manifest["calibration"]}
    locked = {row["insertion_id"] for row in split_manifest["locked_test"]}
    used = []
    units: list[dict[str, Any]] = []
    for session in sessions:
        insertion_id = session["record"]["insertion_id"]
        if insertion_id in locked:
            raise RuntimeError(f"locked test insertion reached the fitter: {insertion_id}")
        if insertion_id not in allowed:
            continue
        used.append(insertion_id)
        units.extend(session["units"])
    if not units:
        raise RuntimeError("no calibration units available to fit priors")

    placeholder = placeholder_priors()
    global_rates = _values(units, "firing_rate_hz")
    global_amps = _values(units, "amplitude_uv")
    by_region: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        by_region.setdefault(coarse_region(str(unit["region"])), []).append(unit)

    total_units = len(units)
    regions: dict[str, RegionPrior] = {}
    region_reports = {}
    for name, rows in sorted(by_region.items()):
        rate = shrink_mean(_values(rows, "firing_rate_hz"), global_rates)
        rate_std = shrink_std(_values(rows, "firing_rate_hz"), global_rates)
        amp = shrink_mean(_values(rows, "amplitude_uv"), global_amps)
        amp_std = shrink_std(_values(rows, "amplitude_uv"), global_amps)
        refractory = shrink_mean(_values(rows, "refractory_ms_est"), _values(units, "refractory_ms_est"))
        burst = shrink_mean(_values(rows, "burst_fraction"), _values(units, "burst_fraction"))
        # Map burst fraction onto the factory burst_gain scale around 1.
        burst_gain = 1.0 + float(burst["shrunk_mean"] or 0.25)
        regions[name] = RegionPrior(
            name=name,
            composition_weight=float(len(rows) / total_units),
            baseline_rate_hz_mean=float(rate["shrunk_mean"] or placeholder.region("GLOBAL_FALLBACK").baseline_rate_hz_mean),
            baseline_rate_hz_std=float(max(0.2, rate_std["shrunk_std"] or 1.0)),
            refractory_ms=float(max(0.8, refractory["shrunk_mean"] or 2.0)),
            burst_gain=float(burst_gain),
            amplitude_uv_mean=float(amp["shrunk_mean"] or 70.0),
            amplitude_uv_std=float(max(1.0, amp_std["shrunk_std"] or 10.0)),
            excitatory_fraction=placeholder.region("GLOBAL_FALLBACK").excitatory_fraction,
            status="fitted",
            label="fitted",
        )
        region_reports[name] = {
            "n_units": len(rows),
            "effective_n_rate": rate["effective_n"],
            "rate": rate,
            "rate_std": rate_std,
            "amplitude": amp,
            "refractory_ms": refractory,
            "burst_fraction": burst,
            "firing_rate_summary": summarize_numeric(_values(rows, "firing_rate_hz")),
            "cv_summary": summarize_numeric(_values(rows, "cv")),
            "excitatory_fraction_status": "placeholder",
        }

    fallback_rate = shrink_mean(global_rates, global_rates)
    regions["GLOBAL_FALLBACK"] = RegionPrior(
        name="GLOBAL_FALLBACK",
        composition_weight=0.0,
        baseline_rate_hz_mean=float(fallback_rate["shrunk_mean"] or 6.0),
        baseline_rate_hz_std=float(max(0.2, np.std(global_rates) if global_rates else 2.0)),
        refractory_ms=float(np.median(_values(units, "refractory_ms_est") or [2.0])),
        burst_gain=float(1.0 + np.median(_values(units, "burst_fraction") or [0.25])),
        amplitude_uv_mean=float(np.median(global_amps) if global_amps else 70.0),
        amplitude_uv_std=float(np.std(global_amps) if len(global_amps) >= 2 else 15.0),
        excitatory_fraction=0.8,
        status="fitted",
        label="fitted",
    )

    widths = _values(units, "wave_peak_to_trough_s")
    asym = _values(units, "wave_asymmetry")
    narrow = [u for u in units if (u.get("wave_peak_to_trough_s") or 1) < 0.0004]
    broad = [u for u in units if (u.get("wave_peak_to_trough_s") or 0) >= 0.0004]
    waveforms = {
        "narrow": _waveform_prior("narrow", narrow or units, placeholder.waveform_classes["narrow"]),
        "broad": _waveform_prior("broad", broad or units, placeholder.waveform_classes["broad"]),
        "triphasic": _waveform_prior("triphasic", units, placeholder.waveform_classes["triphasic"]),
    }

    noise_vals = [s["noise"].get("noise_uv") for s in sessions if s["record"]["insertion_id"] in allowed]
    dead_vals = [s["noise"].get("dead_channel_fraction") for s in sessions if s["record"]["insertion_id"] in allowed]
    noisy_vals = [s["noise"].get("noisy_channel_fraction") for s in sessions if s["record"]["insertion_id"] in allowed]
    drift_vals = [s["drift"].get("drift_um_per_s") for s in sessions if s["record"]["insertion_id"] in allowed]
    drift_span = [s["drift"].get("drift_span_um") for s in sessions if s["record"]["insertion_id"] in allowed]
    rec = placeholder.recording
    recording = RecordingPrior(
        noise_uv=float(np.median([v for v in noise_vals if v is not None]) if any(v is not None for v in noise_vals) else rec.noise_uv),
        common_mode_uv=rec.common_mode_uv,
        neighbor_corr=rec.neighbor_corr,
        dead_channel_fraction=float(np.median([v for v in dead_vals if v is not None]) if any(v is not None for v in dead_vals) else rec.dead_channel_fraction),
        noisy_channel_fraction=float(np.median([v for v in noisy_vals if v is not None]) if any(v is not None for v in noisy_vals) else rec.noisy_channel_fraction),
        gain_std=rec.gain_std,
        offset_uv_std=rec.offset_uv_std,
        drift_um_per_s=float(np.median([v for v in drift_vals if v is not None]) if any(v is not None for v in drift_vals) else rec.drift_um_per_s),
        drift_wobble_um=float(np.median([v for v in drift_span if v is not None]) / 10.0 if any(v is not None for v in drift_span) else rec.drift_wobble_um),
        artifact_rate_hz=rec.artifact_rate_hz,
        artifact_amplitude_uv=rec.artifact_amplitude_uv,
        status="fitted",
        label="fitted",
    )

    trial_d = [s["behavior"].get("trial_duration_s") for s in sessions if s["record"]["insertion_id"] in allowed]
    stim_on = [s["behavior"].get("stimulus_onset_s") for s in sessions if s["record"]["insertion_id"] in allowed]
    choice_d = [s["behavior"].get("choice_delay_s") for s in sessions if s["record"]["insertion_id"] in allowed]
    lick = [s["behavior"].get("lick_rate_hz") for s in sessions if s["record"]["insertion_id"] in allowed]
    beh = placeholder.behavior
    behavior = BehaviorPrior(
        trial_duration_s=float(np.nanmedian([v for v in trial_d if v is not None]) if any(v is not None for v in trial_d) else beh.trial_duration_s),
        stimulus_onset_s=float(np.nanmedian([v for v in stim_on if v is not None]) if any(v is not None for v in stim_on) else beh.stimulus_onset_s),
        choice_delay_s=float(np.nanmedian([v for v in choice_d if v is not None]) if any(v is not None for v in choice_d) else beh.choice_delay_s),
        wheel_gain=beh.wheel_gain,
        lick_rate_hz=float(np.nanmedian([v for v in lick if v is not None]) if any(v is not None for v in lick) else beh.lick_rate_hz),
        status="fitted",
        label="fitted",
    )

    quantity_status = {
        "region.firing_rate": "fitted",
        "region.amplitude": "fitted",
        "region.refractory": "fitted",
        "region.burst": "fitted",
        "region.composition": "fitted",
        "region.excitatory_fraction": "placeholder",
        "waveform.width_asymmetry": "fitted" if widths else "placeholder",
        "waveform.repolarization": "placeholder",
        "waveform.jitter_samples": "placeholder",
        "recording.noise_uv": "fitted" if any(v is not None for v in noise_vals) else "placeholder",
        "recording.dead_noisy": "fitted" if any(v is not None for v in dead_vals) else "placeholder",
        "recording.drift": "fitted" if any(v is not None for v in drift_vals) else "placeholder",
        "behavior.trial_timing": "fitted" if any(v is not None for v in trial_d) else "placeholder",
        "behavior.lick_rate": "fitted" if any(v is not None for v in lick) else "placeholder",
        **{key: "placeholder" for key in PLACEHOLDER_FIELDS},
    }

    table = CalibrationTable(
        version=FITTED_VERSION,
        status="fitted",
        source="IBL brain-wide map pykilosort 2024-05-06 plus Steinmetz 2019 DANDI 000017",
        warning=(
            "Fitted priors use the calibration split only. Unfitted fields remain "
            "placeholders and must not be described as calibrated."
        ),
        regions=regions,
        waveform_classes=waveforms,
        recording=recording,
        behavior=behavior,
        global_fallback_region="GLOBAL_FALLBACK",
        split_manifest={
            "calibration": [row["insertion_id"] for row in split_manifest["calibration"]],
            "validation": [row["insertion_id"] for row in split_manifest["validation"]],
            "locked_test": [row["insertion_id"] for row in split_manifest["locked_test"]],
        },
        quantity_status=quantity_status,
        extras={
            "n_calibration_units": total_units,
            "n_calibration_insertions_used": len(used),
            "waveform_width_s": summarize_numeric(widths),
            "waveform_asymmetry": summarize_numeric(asym),
            "placeholder_fields": PLACEHOLDER_FIELDS,
        },
    )
    report = {
        "version": FITTED_VERSION,
        "n_units": total_units,
        "insertions_used": used,
        "regions": region_reports,
        "quantity_status": quantity_status,
        "global_firing_rate": summarize_numeric(global_rates),
        "global_amplitude_uv": summarize_numeric(global_amps),
        "global_cv": summarize_numeric(_values(units, "cv")),
        "pairwise_corr": summarize_numeric(
            [s["correlation"].get("median_corr") for s in sessions if s["record"]["insertion_id"] in allowed]
        ),
    }
    return table, report


def _waveform_prior(name: str, units: list[dict[str, Any]], fallback: WaveformClassPrior) -> WaveformClassPrior:
    widths = _values(units, "wave_peak_to_trough_s")
    asym = _values(units, "wave_asymmetry")
    # Factory width_scale is dimensionless around 1. Map measured trough-to-peak
    # relative to a 0.45 ms reference.
    width_scale = fallback.width_scale
    if widths:
        width_scale = float(np.clip(np.median(widths) / 0.00045, 0.5, 2.0))
    asymmetry = fallback.asymmetry if not asym else float(np.clip(1.0 + np.median(asym), 0.5, 1.8))
    return WaveformClassPrior(
        name=name,
        width_scale=width_scale,
        asymmetry=asymmetry,
        repolarization=fallback.repolarization,
        jitter_samples=fallback.jitter_samples,
        status="fitted" if widths else "placeholder",
        label="fitted" if widths else "placeholder",
    )


def fit_priors_from_unit_table(unit_table: Any, split_manifest: dict[str, Any]) -> CalibrationTable:
    """Fit a CalibrationTable from extracted session summaries or a unit list."""
    if isinstance(unit_table, dict) and "sessions" in unit_table:
        table, _report = fit_from_sessions(unit_table["sessions"], split_manifest)
        return table
    if isinstance(unit_table, list) and unit_table and isinstance(unit_table[0], dict) and "units" in unit_table[0]:
        table, _report = fit_from_sessions(unit_table, split_manifest)
        return table
    raise TypeError(
        "fit_priors_from_unit_table expects extracted session summaries from the "
        f"calibration split, got {type(unit_table).__name__}"
    )
