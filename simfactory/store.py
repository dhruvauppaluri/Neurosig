"""Save, load and verify generated sessions.

Layout of a session directory::

    manifest.json   config, seeds, priors provenance, versions, checksums, units
    truth.npz       every ground-truth array
    trace.npy       [samples, channels] int16 ADC codes, or float32 microvolts when ADC is off
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
import scipy

from simfactory import FACTORY_VERSION, SCHEMA_VERSION
from simfactory.config import FactoryConfig
from simfactory.contracts import CHANNEL_STATUS_NAMES, VirtualSession
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors
from simfactory.recording import Recorder


def truth_arrays(session: VirtualSession) -> dict[str, np.ndarray]:
    """Flat, pickle-free view of the ground truth."""
    neurons, placement, behavior = session.neurons, session.placement, session.behavior
    out: dict[str, np.ndarray] = {
        "electrode_xyz_um": placement.array.xyz_um(),
        "channel_ids": np.asarray(placement.array.channel_ids(), dtype=np.int32),
        "probe_tip_ccf_um": placement.tip_ccf_um,
        "probe_axes_ccf": placement.axes_ccf,
        "segment_region": np.asarray([s.region for s in placement.segments]),
        "segment_y_um": np.asarray([(s.y_lo_um, s.y_hi_um) for s in placement.segments]),
        "neuron_id": neurons.neuron_id,
        "neuron_region": np.asarray(neurons.region),
        "neuron_cell_class": np.asarray(neurons.cell_class),
        "neuron_xyz_um": neurons.xyz_um,
        "neuron_ccf_um": neurons.ccf_um,
        "spike_time_s": session.spikes.times_s,
        "spike_sample": session.spikes.sample,
        "spike_neuron_id": session.spikes.neuron_id,
        "spike_amplitude_scale": session.spikes.amplitude_scale,
        "drift_t_s": session.drift.t_s,
        "drift_depths_um": session.drift.depths_um,
        "drift_displacement_um": session.drift.displacement_um,
        "channel_gain": session.channels.gain,
        "channel_offset_uv": session.channels.offset_uv,
        "channel_noise_uv": session.channels.noise_uv,
        "channel_common_noise_uv": np.asarray([session.channels.common_noise_uv]),
        "channel_status": session.channels.status,
        "artifact_sample": session.artifacts.sample,
        "artifact_amplitude_uv": session.artifacts.amplitude_uv,
        "hash_unit_xyz_um": session.hash_units.xyz_um,
        "hash_unit_amplitude_uv": session.hash_units.amplitude_uv,
        "hash_event_sample": session.hash_units.sample,
        "hash_event_unit": session.hash_units.unit,
        "lick_times_s": behavior.lick_times_s,
    }
    out.update({f"neuron_{name}": values for name, values in neurons.columns.items()})
    out.update({f"latent_{name}": values for name, values in session.latent.values.items()})
    if session.latent.fields:
        out["latent_field_depth_um"] = session.latent.field_depth_um
        out.update({f"latent_field_{name}": values for name, values in session.latent.fields.items()})
    out.update({f"behavior_{name}": values for name, values in behavior.series.values.items()})
    out.update({f"trial_{name}": values for name, values in behavior.trials.items()})
    return out


def _array_digest(array: np.ndarray) -> str:
    data = np.ascontiguousarray(array)
    head = f"{data.dtype.str}|{data.shape}|".encode()
    return hashlib.sha256(head + data.tobytes()).hexdigest()


def truth_digest(session: VirtualSession) -> str:
    total = hashlib.sha256()
    for name, array in sorted(truth_arrays(session).items()):
        total.update(f"{name}:{_array_digest(array)}\n".encode())
    return total.hexdigest()


def trace_digest(session: VirtualSession) -> str:
    """Checksum of the rendered trace without storing it."""
    recorder, total = Recorder(session), hashlib.sha256()
    for _, _, block in recorder.iter_chunks():
        total.update(np.ascontiguousarray(block).tobytes())
    return total.hexdigest()


def manifest(session: VirtualSession, truth_sha256: str, trace_sha256: str | None) -> dict[str, Any]:
    config, recording = session.config, session.config.recording
    dtype = "int16" if recording.adc else "float32"
    status = session.channels.status
    return {
        "schema_version": SCHEMA_VERSION,
        "factory_version": FACTORY_VERSION,
        "config": config.to_dict(),
        "config_digest": config.digest(),
        "seeds": session.seeds.to_dict(),
        "priors": session.provenance["priors"],
        "probe": {"trajectory": session.placement.trajectory, "provenance": session.placement.provenance,
                  "geometry": session.placement.array.description},
        "trace": {"file": "trace.npy", "shape": [session.n_samples, session.placement.array.n_channels], "dtype": dtype,
                  "unit": "ADC code" if recording.adc else "microvolt",
                  "microvolts_per_code": recording.adc_lsb_uv if recording.adc else 1.0,
                  "sample_rate_hz": session.sample_rate_hz, "sha256": trace_sha256},
        "truth": {"file": "truth.npz", "sha256": truth_sha256},
        "counts": {"neurons": len(session.neurons), "spikes": len(session.spikes),
                   "background_units": len(session.hash_units.amplitude_uv),
                   "background_events": len(session.hash_units.sample),
                   "trials": len(session.behavior.trials["start_s"]), "artifacts": len(session.artifacts.sample),
                   "channels": {name: int(np.sum(status == code)) for code, name in enumerate(CHANNEL_STATUS_NAMES)}},
        "frames": {"probe_um": "x lateral, y axial from the lowest site, z away from the shank face",
                   "ccf_um": "Allen CCFv3 (ap, dv, ml)"},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "claims": {"kind": "synthetic", "truth": "simulator ground truth",
                   "not": "not a whole-brain model, not a human model, not a recording"},
    }


def save_session(session: VirtualSession, directory: str | Path) -> dict[str, Any]:
    """Render in chunks into a memory-mapped file and write truth plus manifest."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / "truth.npz", **truth_arrays(session))
    recorder, total = Recorder(session), hashlib.sha256()
    shape = (session.n_samples, session.placement.array.n_channels)
    dtype = np.int16 if session.config.recording.adc else np.float32
    trace = np.lib.format.open_memmap(target / "trace.npy", mode="w+", dtype=dtype, shape=shape)
    for start, stop, block in recorder.iter_chunks():
        trace[start:stop] = block
        total.update(np.ascontiguousarray(block).tobytes())
    trace.flush()
    del trace
    record = manifest(session, truth_digest(session), total.hexdigest())
    (target / "manifest.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def load_manifest(directory: str | Path) -> dict[str, Any]:
    return json.loads((Path(directory) / "manifest.json").read_text())


def regenerate(record: dict[str, Any]) -> VirtualSession:
    """Rebuild a session from its manifest alone; refuse if the priors have changed."""
    if record["factory_version"] != FACTORY_VERSION:
        raise ValueError(f"manifest is from factory {record['factory_version']}, this is {FACTORY_VERSION}")
    config = FactoryConfig.from_dict(record["config"])
    priors = load_priors(config.priors)
    if priors.digest != record["priors"]["digest"]:
        raise ValueError("the priors file differs from the one that produced this manifest")
    return generate_session(config, record["seeds"]["seed"], record["seeds"]["overrides"], priors)


def verify_session(directory: str | Path) -> dict[str, bool]:
    """Regenerate from the manifest and compare ground truth and trace checksums."""
    record = load_manifest(directory)
    session = regenerate(record)
    return {"truth_matches": truth_digest(session) == record["truth"]["sha256"],
            "trace_matches": trace_digest(session) == record["trace"]["sha256"]}
