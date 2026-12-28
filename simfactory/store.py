"""Save, load and verify generated sessions.

Layout of a session directory::

    manifest.json   config, seeds, priors provenance, versions, checksums, units
    truth.npz       every ground-truth array
    trace.npy       [samples, channels] int16 ADC codes, or float32 microvolts when ADC is off

A config, priors digest and seed fix every spike, neuron and event. Continuous values can differ in the last digit
between processor types, because NumPy and OpenBLAS pick different instructions, and a voltage that falls on a rounding
boundary then moves by one ADC code. Checksums are exact and hold on one processor type; ``session_fingerprint`` and
``verify_session`` compare across types.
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


def _arrays_digest(arrays: dict[str, np.ndarray]) -> str:
    total = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        total.update(f"{name}:{_array_digest(array)}\n".encode())
    return total.hexdigest()


def truth_digest(session: VirtualSession) -> str:
    return _arrays_digest(truth_arrays(session))


def trace_digest(session: VirtualSession) -> str:
    """Checksum of the rendered trace without storing it."""
    recorder, total = Recorder(session), hashlib.sha256()
    for _, _, block in recorder.iter_chunks():
        total.update(np.ascontiguousarray(block).tobytes())
    return total.hexdigest()


FLOAT_TOLERANCE = {"f8": 1e-12, "f4": 1e-7}  # relative; processor types differ by about 3e-16 in float64
TRACE_MISMATCH_FRACTION = 1e-5               # samples one ADC code apart; measured at most 1e-6 between processor types
TRACE_GROUPS = 32


def _weights(n: int) -> np.ndarray:
    """Fixed pseudo-random weights in [0.5, 1.5), exact on every machine."""
    return ((np.arange(n, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)).astype(np.float64) / 2.0**32 + 0.5


def _tolerance(dtype: np.dtype) -> float:
    return FLOAT_TOLERANCE["f4" if dtype.itemsize <= 4 else "f8"]


def session_fingerprint(session: VirtualSession) -> dict[str, Any]:
    """Compact record of a session to compare across processor types with ``fingerprint_differences``.

    Discrete arrays keep an exact checksum. Float arrays keep [weighted sum, weighted absolute sum]. The trace keeps the
    integer sum and a weighted sum of the codes in each of ``TRACE_GROUPS`` interleaved groups of channels.
    """
    arrays: dict[str, Any] = {}
    for name, values in sorted(truth_arrays(session).items()):
        if values.dtype.kind != "f":
            arrays[name] = _array_digest(values)
            continue
        flat = np.nan_to_num(values.astype(np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        w = _weights(flat.size)
        arrays[name] = {"shape": list(values.shape), "dtype": values.dtype.str, "finite": _array_digest(np.isfinite(values)),
                        "sums": [float(np.sum(w * flat)), float(np.sum(w * np.abs(flat)))]}
    recorder, total, n = Recorder(session), np.zeros((2, TRACE_GROUPS)), 0
    for start, _, block in recorder.iter_chunks():
        codes = np.asarray(block, dtype=np.float64)
        groups = np.arange(codes.shape[1]) % TRACE_GROUPS
        weighted = np.sum(codes * _weights(start + codes.shape[0])[start:, None], axis=0)
        total += np.stack([np.bincount(groups, codes.sum(axis=0), TRACE_GROUPS), np.bincount(groups, weighted, TRACE_GROUPS)])
        n += codes.size
    return {"arrays": arrays, "trace": {"samples": n, "sums": total.tolist()}}


def fingerprint_differences(got: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Names of what differs by more than rounding; empty when the sessions are the same."""
    a, b = got["arrays"], expected["arrays"]
    out = sorted(set(a) ^ set(b))
    for name in sorted(set(a) & set(b)):
        x, y = a[name], b[name]
        if isinstance(x, str) or isinstance(y, str):
            same = x == y
        else:
            limit = _tolerance(np.dtype(y["dtype"])) * abs(y["sums"][1])
            same = all(x[k] == y[k] for k in ("shape", "dtype", "finite")) and all(
                abs(p - q) <= limit for p, q in zip(x["sums"], y["sums"]))
        if not same:
            out.append(name)
    x, y = got["trace"], expected["trace"]
    limit = 1.5 * max(3.0, TRACE_MISMATCH_FRACTION * y["samples"] / TRACE_GROUPS)
    if x["samples"] != y["samples"] or np.max(np.abs(np.subtract(x["sums"], y["sums"]))) > limit:
        out.append("trace")
    return out


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind != "f":
        return bool(np.array_equal(a, b))
    finite = np.isfinite(b)
    scale = float(np.max(np.abs(b[finite]), initial=0.0))
    return bool(np.allclose(a, b, rtol=0.0, atol=_tolerance(b.dtype) * scale, equal_nan=True))


def _same_trace(session: VirtualSession, stored: np.ndarray) -> bool:
    """At most one ADC code apart (or float rounding), in at most ``TRACE_MISMATCH_FRACTION`` of the samples."""
    recorder, differing = Recorder(session), 0
    for start, stop, block in recorder.iter_chunks():
        saved = stored[start:stop]
        if saved.shape != block.shape or saved.dtype != block.dtype:
            return False
        if block.dtype.kind == "f":
            if not np.allclose(block, saved, rtol=1e-5, atol=1e-3):
                return False
            continue
        gap = np.abs(block.astype(np.int32) - saved.astype(np.int32))
        if gap.max(initial=0) > 1:
            return False
        differing += int(np.count_nonzero(gap))
    return differing <= max(3, TRACE_MISMATCH_FRACTION * stored.size)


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
    """Regenerate from the manifest and compare ground truth and trace.

    Equal checksums settle it. Otherwise the session may come from another processor type: the stored files must then be
    the ones the manifest describes, and agree with the regenerated session up to rounding.
    """
    target = Path(directory)
    record = load_manifest(target)
    session = regenerate(record)
    truth_ok = truth_digest(session) == record["truth"]["sha256"]
    if not truth_ok:
        fresh = truth_arrays(session)
        with np.load(target / record["truth"]["file"], allow_pickle=False) as data:
            stored = {name: data[name] for name in data.files}
        truth_ok = (_arrays_digest(stored) == record["truth"]["sha256"] and set(stored) == set(fresh)
                    and all(_same_array(fresh[name], stored[name]) for name in stored))
    trace_ok = trace_digest(session) == record["trace"]["sha256"]
    if not trace_ok:
        trace = np.load(target / record["trace"]["file"], mmap_mode="r", allow_pickle=False)
        total = hashlib.sha256()
        for start in range(0, trace.shape[0], 30_000):
            total.update(np.ascontiguousarray(trace[start:start + 30_000]).tobytes())
        trace_ok = total.hexdigest() == record["trace"]["sha256"] and _same_trace(session, trace)
    return {"truth_matches": truth_ok, "trace_matches": trace_ok}
