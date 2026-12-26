"""Region-conditioned PLACEHOLDER priors and a later calibration interface.

Every numeric prior in this module is a placeholder chosen so the pipeline can
run. None of these values were fit to IBL, Steinmetz, Allen, or any other real
recording. Do not describe them as calibrated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

PriorStatus = Literal["placeholder", "fitted"]

PLACEHOLDER_LABEL = "placeholder"
PLACEHOLDER_WARNING = (
    "PLACEHOLDER prior: not calibrated on real IBL, Steinmetz, or other "
    "recordings. Values exist only so the first factory slice can run."
)


@dataclass(frozen=True)
class RegionPrior:
    """Placeholder firing, waveform, and composition parameters for one region."""

    name: str
    composition_weight: float
    baseline_rate_hz_mean: float
    baseline_rate_hz_std: float
    refractory_ms: float
    burst_gain: float
    amplitude_uv_mean: float
    amplitude_uv_std: float
    excitatory_fraction: float
    status: PriorStatus = "placeholder"
    label: str = PLACEHOLDER_LABEL

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WaveformClassPrior:
    name: str
    width_scale: float
    asymmetry: float
    repolarization: float
    jitter_samples: int
    status: PriorStatus = "placeholder"
    label: str = PLACEHOLDER_LABEL

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecordingPrior:
    noise_uv: float
    common_mode_uv: float
    neighbor_corr: float
    dead_channel_fraction: float
    noisy_channel_fraction: float
    gain_std: float
    offset_uv_std: float
    drift_um_per_s: float
    drift_wobble_um: float
    artifact_rate_hz: float
    artifact_amplitude_uv: float
    status: PriorStatus = "placeholder"
    label: str = PLACEHOLDER_LABEL

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BehaviorPrior:
    trial_duration_s: float
    stimulus_onset_s: float
    choice_delay_s: float
    wheel_gain: float
    lick_rate_hz: float
    status: PriorStatus = "placeholder"
    label: str = PLACEHOLDER_LABEL

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationTable:
    """Priors plus provenance. Slice 1 tables are always placeholders."""

    version: str
    status: PriorStatus
    source: str
    warning: str
    regions: dict[str, RegionPrior]
    waveform_classes: dict[str, WaveformClassPrior]
    recording: RecordingPrior
    behavior: BehaviorPrior
    global_fallback_region: str
    split_manifest: dict[str, Any] = field(default_factory=dict)

    def region(self, name: str) -> RegionPrior:
        if name in self.regions:
            return self.regions[name]
        return self.regions[self.global_fallback_region]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "status": self.status,
            "source": self.source,
            "warning": self.warning,
            "label": PLACEHOLDER_LABEL if self.status == "placeholder" else self.status,
            "global_fallback_region": self.global_fallback_region,
            "regions": {key: value.to_dict() for key, value in self.regions.items()},
            "waveform_classes": {
                key: value.to_dict() for key, value in self.waveform_classes.items()
            },
            "recording": self.recording.to_dict(),
            "behavior": self.behavior.to_dict(),
            "split_manifest": self.split_manifest,
        }


def placeholder_priors() -> CalibrationTable:
    """Return the frozen slice-1 placeholder table.

    Region names reuse Allen/IBL acronyms only as labels. The numbers are not
    measurements from those datasets.
    """
    regions = {
        "VISp": RegionPrior("VISp", 0.40, 6.0, 2.0, 2.0, 1.35, 70.0, 15.0, 0.80),
        "CA1": RegionPrior("CA1", 0.25, 3.5, 1.5, 2.5, 1.80, 85.0, 18.0, 0.90),
        "MOs": RegionPrior("MOs", 0.20, 8.0, 2.5, 1.8, 1.25, 65.0, 12.0, 0.75),
        "TH": RegionPrior("TH", 0.15, 10.0, 3.0, 1.5, 1.20, 60.0, 12.0, 0.70),
        "GLOBAL_FALLBACK": RegionPrior(
            "GLOBAL_FALLBACK", 0.0, 6.0, 2.0, 2.0, 1.30, 70.0, 15.0, 0.80
        ),
    }
    waveforms = {
        "narrow": WaveformClassPrior("narrow", 0.78, 0.85, 0.70, 1),
        "broad": WaveformClassPrior("broad", 1.18, 1.15, 1.20, 1),
        "triphasic": WaveformClassPrior("triphasic", 1.00, 1.00, 1.00, 1),
    }
    recording = RecordingPrior(
        noise_uv=7.5,
        common_mode_uv=3.0,
        neighbor_corr=0.35,
        dead_channel_fraction=0.03,
        noisy_channel_fraction=0.06,
        gain_std=0.05,
        offset_uv_std=4.0,
        drift_um_per_s=8.0,
        drift_wobble_um=2.0,
        artifact_rate_hz=1.5,
        artifact_amplitude_uv=25.0,
    )
    behavior = BehaviorPrior(
        trial_duration_s=1.2,
        stimulus_onset_s=0.25,
        choice_delay_s=0.45,
        wheel_gain=1.0,
        lick_rate_hz=4.0,
    )
    return CalibrationTable(
        version="slice1-placeholder-v1",
        status="placeholder",
        source="hand-set placeholder values for pipeline bring-up",
        warning=PLACEHOLDER_WARNING,
        regions=regions,
        waveform_classes=waveforms,
        recording=recording,
        behavior=behavior,
        global_fallback_region="GLOBAL_FALLBACK",
        split_manifest={
            "status": "placeholder",
            "note": (
                "No real mouse/session/insertion split exists in this slice. "
                "Later calibration must split by mouse/session/insertion, never "
                "by random spikes or trials from the same session."
            ),
            "calibration": [],
            "validation": [],
            "locked_test": [],
        },
    )


def load_priors(path: str | Path | None = None) -> CalibrationTable:
    """Load a prior table. ``None`` returns the built-in placeholder table.

    A JSON file may override placeholder numbers for tests. The loader refuses
    to treat an unlabeled table as calibrated.
    """
    if path is None:
        return placeholder_priors()
    payload = json.loads(Path(path).read_text())
    status = payload.get("status")
    if status not in {"placeholder", "fitted"}:
        raise ValueError("prior table must declare status placeholder or fitted")
    if status == "fitted":
        raise ValueError(
            "slice 1 does not load fitted real-data priors; calibration is a later phase"
        )
    if payload.get("label") != PLACEHOLDER_LABEL and status == "placeholder":
        raise ValueError("placeholder prior tables must be labeled 'placeholder'")
    base = placeholder_priors()
    # JSON overrides are accepted only as labeled placeholders.
    regions = dict(base.regions)
    for name, row in payload.get("regions", {}).items():
        current = regions.get(name, base.region(name))
        merged = {**current.to_dict(), **row, "status": "placeholder", "label": PLACEHOLDER_LABEL}
        regions[name] = RegionPrior(**{k: merged[k] for k in RegionPrior.__dataclass_fields__})
    return CalibrationTable(
        version=str(payload.get("version", base.version)),
        status="placeholder",
        source=str(payload.get("source", base.source)),
        warning=PLACEHOLDER_WARNING,
        regions=regions,
        waveform_classes=base.waveform_classes,
        recording=base.recording,
        behavior=base.behavior,
        global_fallback_region=base.global_fallback_region,
        split_manifest=payload.get("split_manifest", base.split_manifest),
    )


def fit_priors_from_unit_table(
    unit_table: Any,
    split_manifest: dict[str, Any],
) -> CalibrationTable:
    """Interface for later IBL/Steinmetz calibration.

    Slice 1 does not fit real data. The function exists so a later phase can
    fill a versioned CalibrationTable from unit, waveform, and footprint
    summaries without changing the generator call sites.
    """
    raise NotImplementedError(
        "Real-data prior fitting is out of scope for Brain Factory slice 1. "
        "Provide a labeled placeholder table, or wait for the calibration phase. "
        f"Received unit_table type {type(unit_table).__name__} and split keys "
        f"{sorted(split_manifest)}."
    )


def list_placeholder_priors(table: CalibrationTable | None = None) -> list[dict[str, Any]]:
    """Flatten every placeholder prior for reports."""
    table = table or placeholder_priors()
    rows: list[dict[str, Any]] = []
    for region in table.regions.values():
        for key, value in region.to_dict().items():
            if key in {"name", "status", "label"}:
                continue
            rows.append(
                {
                    "name": f"region.{region.name}.{key}",
                    "value": value,
                    "status": "placeholder",
                    "label": PLACEHOLDER_LABEL,
                }
            )
    for waveform in table.waveform_classes.values():
        for key, value in waveform.to_dict().items():
            if key in {"name", "status", "label"}:
                continue
            rows.append(
                {
                    "name": f"waveform.{waveform.name}.{key}",
                    "value": value,
                    "status": "placeholder",
                    "label": PLACEHOLDER_LABEL,
                }
            )
    for group_name, group in (("recording", table.recording), ("behavior", table.behavior)):
        for key, value in group.to_dict().items():
            if key in {"status", "label"}:
                continue
            rows.append(
                {
                    "name": f"{group_name}.{key}",
                    "value": value,
                    "status": "placeholder",
                    "label": PLACEHOLDER_LABEL,
                }
            )
    return rows
