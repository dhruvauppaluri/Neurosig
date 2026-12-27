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
QuantityStatus = Literal["placeholder", "fitted"]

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
    quantity_status: dict[str, str] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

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
            "quantity_status": self.quantity_status,
            "extras": self.extras,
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


def _region_from_row(name: str, row: dict[str, Any], fallback: RegionPrior) -> RegionPrior:
    merged = {**fallback.to_dict(), **row, "name": name}
    status = merged.get("status", fallback.status)
    if status not in {"placeholder", "fitted"}:
        raise ValueError(f"region {name} must declare status placeholder or fitted")
    merged["status"] = status
    merged["label"] = "fitted" if status == "fitted" else PLACEHOLDER_LABEL
    return RegionPrior(**{k: merged[k] for k in RegionPrior.__dataclass_fields__})


def _waveform_from_row(name: str, row: dict[str, Any], fallback: WaveformClassPrior) -> WaveformClassPrior:
    merged = {**fallback.to_dict(), **row, "name": name}
    status = merged.get("status", fallback.status)
    merged["status"] = status
    merged["label"] = "fitted" if status == "fitted" else PLACEHOLDER_LABEL
    return WaveformClassPrior(**{k: merged[k] for k in WaveformClassPrior.__dataclass_fields__})


def load_priors(path: str | Path | None = None) -> CalibrationTable:
    """Load a prior table. ``None`` returns the built-in placeholder table.

    Placeholder JSON may override numbers for tests. Fitted tables must label
    every unfitted field through ``quantity_status`` and must not describe
    placeholder values as calibrated.
    """
    if path is None:
        return placeholder_priors()
    payload = json.loads(Path(path).read_text())
    status = payload.get("status")
    if status not in {"placeholder", "fitted"}:
        raise ValueError("prior table must declare status placeholder or fitted")
    if status == "placeholder" and payload.get("label") != PLACEHOLDER_LABEL:
        raise ValueError("placeholder prior tables must be labeled 'placeholder'")
    base = placeholder_priors()
    if status == "placeholder":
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

    regions = {}
    fallback_region = base.region("GLOBAL_FALLBACK")
    for name, row in payload.get("regions", {}).items():
        regions[name] = _region_from_row(name, row, regions.get(name, fallback_region))
    if not regions:
        raise ValueError("fitted prior table must include regions")
    waveforms = dict(base.waveform_classes)
    for name, row in payload.get("waveform_classes", {}).items():
        current = waveforms.get(name, next(iter(base.waveform_classes.values())))
        waveforms[name] = _waveform_from_row(name, row, current)
    rec_payload = {**base.recording.to_dict(), **payload.get("recording", {})}
    rec_status = rec_payload.get("status", "fitted")
    rec_payload["status"] = rec_status
    rec_payload["label"] = "fitted" if rec_status == "fitted" else PLACEHOLDER_LABEL
    beh_payload = {**base.behavior.to_dict(), **payload.get("behavior", {})}
    beh_status = beh_payload.get("status", "fitted")
    beh_payload["status"] = beh_status
    beh_payload["label"] = "fitted" if beh_status == "fitted" else PLACEHOLDER_LABEL
    return CalibrationTable(
        version=str(payload.get("version", "fitted")),
        status="fitted",
        source=str(payload.get("source", "real-data calibration")),
        warning=str(payload.get("warning", "Fitted table; check quantity_status for placeholders.")),
        regions=regions,
        waveform_classes=waveforms,
        recording=RecordingPrior(**{k: rec_payload[k] for k in RecordingPrior.__dataclass_fields__}),
        behavior=BehaviorPrior(**{k: beh_payload[k] for k in BehaviorPrior.__dataclass_fields__}),
        global_fallback_region=str(payload.get("global_fallback_region", "GLOBAL_FALLBACK")),
        split_manifest=payload.get("split_manifest", {}),
        quantity_status=dict(payload.get("quantity_status", {})),
        extras=dict(payload.get("extras", {})),
    )


def fit_priors_from_unit_table(
    unit_table: Any,
    split_manifest: dict[str, Any],
) -> CalibrationTable:
    """Fit versioned priors from extracted calibration-split summaries."""
    from edge.simfactory.calibration.fit import fit_priors_from_unit_table as _fit

    return _fit(unit_table, split_manifest)


def list_placeholder_priors(table: CalibrationTable | None = None) -> list[dict[str, Any]]:
    """Flatten every still-placeholder prior for reports."""
    table = table or placeholder_priors()
    rows: list[dict[str, Any]] = []

    def _maybe_add(name: str, value: Any, status: str) -> None:
        if status != "placeholder":
            return
        rows.append(
            {
                "name": name,
                "value": value,
                "status": "placeholder",
                "label": PLACEHOLDER_LABEL,
            }
        )

    for region in table.regions.values():
        for key, value in region.to_dict().items():
            if key in {"name", "status", "label"}:
                continue
            field_status = table.quantity_status.get(
                f"region.{region.name}.{key}",
                table.quantity_status.get(f"region.{key}", region.status),
            )
            if region.status == "placeholder":
                field_status = "placeholder"
            _maybe_add(f"region.{region.name}.{key}", value, field_status)
    for waveform in table.waveform_classes.values():
        for key, value in waveform.to_dict().items():
            if key in {"name", "status", "label"}:
                continue
            field_status = table.quantity_status.get(
                f"waveform.{waveform.name}.{key}",
                table.quantity_status.get(f"waveform.{key}", waveform.status),
            )
            if waveform.status == "placeholder":
                field_status = "placeholder"
            _maybe_add(f"waveform.{waveform.name}.{key}", value, field_status)
    for group_name, group in (("recording", table.recording), ("behavior", table.behavior)):
        for key, value in group.to_dict().items():
            if key in {"status", "label"}:
                continue
            field_status = table.quantity_status.get(f"{group_name}.{key}", group.status)
            if group.status == "placeholder":
                field_status = "placeholder"
            _maybe_add(f"{group_name}.{key}", value, field_status)
    return rows
