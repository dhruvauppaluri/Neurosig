"""Sessions of the fitted priors must not change. A new model needs a new priors name, not a new record here.

``ibl_v2`` was recorded with the code of its final check and again after ``ibl_v3`` was added; both agreed bit for bit.
The comparison allows for rounding differences between processor types and nothing else (``store.session_fingerprint``).
"""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.store import (
    _arrays_digest, fingerprint_differences, load_manifest, save_session, session_fingerprint, truth_arrays, verify_session,
)
from simfactory.tests import fingerprints


class FrozenPriorsTests(unittest.TestCase):
    def test_sessions_match_the_record(self) -> None:
        self.assertEqual(set(fingerprints.expected("frozen")), set(fingerprints.frozen_sessions()))
        for key, expected in fingerprints.expected("frozen").items():
            with self.subTest(key):
                got = session_fingerprint(fingerprints.build("frozen", key))
                self.assertEqual(fingerprint_differences(got, expected), [])


class FingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.session = generate_session(FactoryConfig(duration_s=1.0, priors="ibl_v3"), 7)
        cls.record = session_fingerprint(cls.session)

    def _with(self, **changes: np.ndarray) -> list[str]:
        other = copy.deepcopy(self.session)
        for path, values in changes.items():
            owner, field = path.split("__")
            object.__setattr__(getattr(other, owner), field, values)
        return fingerprint_differences(session_fingerprint(other), self.record)

    def test_rounding_passes_and_real_changes_do_not(self) -> None:
        noise = self.session.channels.noise_uv
        self.assertEqual(self._with(channels__noise_uv=np.nextafter(noise, np.inf)), [])
        self.assertIn("channel_noise_uv", self._with(channels__noise_uv=noise * (1 + 1e-9)))
        moved = self.session.spikes.sample.copy()
        moved[len(moved) // 2] += 1
        self.assertIn("spike_sample", self._with(spikes__sample=moved))
        swapped = self.session.neurons.xyz_um.copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        self.assertIn("neuron_xyz_um", self._with(neurons__xyz_um=swapped))
        self.assertIn("trace", self._with(channels__noise_uv=noise * 1.001))

    def test_verify_accepts_rounding_and_rejects_edits(self) -> None:
        import json
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            save_session(self.session, target)
            self.assertEqual(verify_session(target), {"truth_matches": True, "trace_matches": True})
            arrays = truth_arrays(self.session)

            def store(**changed: np.ndarray) -> dict[str, bool]:
                new = {**arrays, **changed}
                np.savez(target / "truth.npz", **new)
                record = load_manifest(target)
                record["truth"]["sha256"] = _arrays_digest(new)
                (target / "manifest.json").write_text(json.dumps(record))
                return verify_session(target)

            self.assertTrue(store(channel_noise_uv=np.nextafter(arrays["channel_noise_uv"], np.inf))["truth_matches"])
            self.assertFalse(store(channel_noise_uv=arrays["channel_noise_uv"] * 1.0001)["truth_matches"])
            self.assertFalse(store(spike_sample=arrays["spike_sample"] + 1)["truth_matches"])
            record = load_manifest(target)
            record["truth"]["sha256"] = "0" * 64  # the stored file is not the one the manifest describes
            (target / "manifest.json").write_text(json.dumps(record))
            self.assertFalse(verify_session(target)["truth_matches"])


if __name__ == "__main__":
    unittest.main()
