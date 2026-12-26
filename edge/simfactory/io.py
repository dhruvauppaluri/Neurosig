"""Save and reload a generated session with a provenance manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from edge.simfactory.session import GeneratedSession


def save_session(session: GeneratedSession, output_dir: str | Path) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "trace_uv.npy", session.trace_uv)
    np.savez_compressed(
        out / "spikes.npz",
        times_s=session.spikes.times_s,
        samples=session.spikes.samples,
        neuron_ids=session.spikes.neuron_ids,
        is_background=session.spikes.is_background,
    )
    np.savez_compressed(out / "latent.npz", **session.latent.to_arrays())
    np.save(out / "drift_um.npy", session.drift_um)
    np.save(out / "electrode_xyz_um.npy", session.electrode_xyz_um)
    neurons = [neuron.to_dict() for neuron in session.neurons]
    (out / "neurons.json").write_text(json.dumps(neurons, indent=2) + "\n")
    manifest = {
        "summary": session.summary(),
        "probe": session.probe.to_dict(),
        "channels": session.channels.to_dict(),
        "artifacts": [
            {
                "t_sample": event.t_sample,
                "amplitude_uv": event.amplitude_uv,
                "width_samples": event.width_samples,
            }
            for event in session.artifacts
        ],
        "provenance": session.provenance,
        "files": {
            "trace": "trace_uv.npy",
            "spikes": "spikes.npz",
            "latent": "latent.npz",
            "drift": "drift_um.npy",
            "electrodes": "electrode_xyz_um.npy",
            "neurons": "neurons.json",
        },
        "checksums": {
            "ground_truth": session.ground_truth_checksum(),
            "trace": session.trace_checksum(),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest(output_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(output_dir) / "manifest.json").read_text())
