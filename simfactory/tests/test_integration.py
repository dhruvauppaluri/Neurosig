"""End-to-end checks of the factory: determinism, seed isolation, storage, and the existing algorithms on its output."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from simfactory.config import FactoryConfig, ProbeConfig, small_config
from simfactory.contracts import CHANNEL_DEAD
from simfactory.generate import generate_session
from simfactory.prior_set import PRIORS_DIR, load_priors
from simfactory.recording import Recorder
from simfactory.report import evaluate_session, neuron_snr, observed_trace, spike_positions_um
from simfactory.store import load_manifest, save_session, trace_digest, truth_arrays, truth_digest, verify_session


class SeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = small_config(1.5)
        cls.session = generate_session(cls.config, 11)

    def test_same_seed_reproduces_truth_and_trace_exactly(self) -> None:
        again = generate_session(self.config, 11)
        self.assertEqual(truth_digest(self.session), truth_digest(again))
        self.assertEqual(trace_digest(self.session), trace_digest(again))

    def test_different_seeds_change_every_layer(self) -> None:
        other = generate_session(self.config, 12)
        self.assertFalse(np.array_equal(self.session.neurons.xyz_um, other.neurons.xyz_um))
        self.assertFalse(np.array_equal(self.session.latent.values["global"], other.latent.values["global"]))
        self.assertFalse(np.array_equal(self.session.spikes.sample, other.spikes.sample))
        self.assertNotEqual(trace_digest(self.session), trace_digest(other))

    def test_noise_seed_changes_only_the_noise(self) -> None:
        other = generate_session(self.config, 11, {"noise": 999})
        self.assertEqual(truth_digest(self.session), truth_digest(other))
        a, b = Recorder(self.session), Recorder(other)
        n = self.session.n_samples
        rest = ("spikes", "hash", "artifacts", "offset")
        np.testing.assert_array_equal(a.render(0, n, rest), b.render(0, n, rest))
        noise_a, noise_b = a.render(0, n, ("noise",)), b.render(0, n, ("noise",))
        self.assertLess(abs(np.corrcoef(noise_a[:, 3], noise_b[:, 3])[0, 1]), 0.05)

    def test_each_seed_stream_is_isolated(self) -> None:
        base = truth_arrays(self.session)
        changed = truth_arrays(generate_session(self.config, 11, {"drift": 5}))
        differing = {k for k in base if not np.array_equal(base[k], changed[k], equal_nan=base[k].dtype.kind == "f")}
        self.assertEqual(differing, {"drift_displacement_um"})

    def test_recording_knobs_do_not_change_the_population(self) -> None:
        louder = generate_session(self.config.with_updates({"recording.noise_scale": 3.0}), 11)
        np.testing.assert_array_equal(self.session.spikes.sample, louder.spikes.sample)
        live = self.session.channels.status != CHANNEL_DEAD
        np.testing.assert_allclose(louder.channels.noise_uv[live], 3.0 * self.session.channels.noise_uv[live])


class StoreTests(unittest.TestCase):
    def test_saved_session_is_complete_and_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            session = generate_session(small_config(1.2, **{"recording.drift_um": 8.0}), 3, {"noise": 4})
            record = save_session(session, folder)
            self.assertEqual(verify_session(folder), {"truth_matches": True, "trace_matches": True})
            trace = np.load(Path(folder) / "trace.npy", mmap_mode="r")
            self.assertEqual((list(trace.shape), str(trace.dtype)), (record["trace"]["shape"], "int16"))
            truth = np.load(Path(folder) / "truth.npz")
            for key in ("electrode_xyz_um", "spike_sample", "spike_neuron_id", "neuron_region", "neuron_xyz_um",
                        "latent_global", "behavior_wheel_velocity_rad_s", "trial_stim_on_s", "drift_displacement_um"):
                self.assertIn(key, truth.files)
            self.assertEqual(load_manifest(folder)["seeds"]["overrides"], {"noise": 4})

    def test_a_tampered_manifest_fails_verification(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            save_session(generate_session(small_config(1.0), 3), folder)
            path = Path(folder) / "manifest.json"
            record = json.loads(path.read_text())
            record["seeds"]["seed"] = 4
            path.write_text(json.dumps(record))
            self.assertEqual(verify_session(folder), {"truth_matches": False, "trace_matches": False})


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.session = generate_session(small_config(4.0), 7)
        cls.result = evaluate_session(cls.session, decode=False)

    def test_existing_detector_beats_chance(self) -> None:
        found = self.result["detection"]["real_v2"]
        self.assertGreater(found["f1"], 2 * found["chance"]["f1_mean"])

    def test_localization_beats_the_spike_free_null(self) -> None:
        block = self.result["localization"]["methods"]["amplitude"]["baseline_on"]
        self.assertGreater(block["null"]["n_valid"], 20)
        self.assertLess(block["real"]["median_axial_error_um"], 0.5 * block["null"]["median_axial_error_um"])

    def test_spike_troughs_sit_at_their_ground_truth_samples(self) -> None:
        session = self.session
        clean = Recorder(session).render(0, session.n_samples, ("spikes",))
        amplitude = session.neurons["amplitude_uv"][session.spikes.neuron_id]
        sites = session.placement.array.xyz_um()
        positions = spike_positions_um(session)
        gaps = np.diff(session.spikes.sample)
        lonely = np.flatnonzero((np.r_[1000, gaps] > 60) & (np.r_[gaps, 1000] > 90) & (amplitude > 80))[:20]
        self.assertGreater(len(lonely), 3)
        for k in lonely:
            sample = session.spikes.sample[k]
            if not 40 < sample < session.n_samples - 40:
                continue
            channel = int(np.argmin(np.linalg.norm(sites - positions[k], axis=1)))
            window = clean[sample - 10:sample + 11, channel]
            self.assertLessEqual(abs(int(np.argmin(window)) - 10), 1)

    def test_snr_ignores_dead_sites(self) -> None:
        config = small_config(0.5, **{"recording.dead_fraction": 0.5})
        dead = generate_session(config, 7)
        healthy = generate_session(small_config(0.5, **{"recording.dead_fraction": 0.0}), 7)
        self.assertTrue(np.all(neuron_snr(dead) <= neuron_snr(healthy) + 1e-9))
        self.assertLess(np.median(neuron_snr(dead)), np.median(neuron_snr(healthy)))

    def test_observed_trace_has_adc_resolution(self) -> None:
        trace = observed_trace(self.session, 0, 3000)
        codes = trace / self.session.config.recording.adc_lsb_uv
        np.testing.assert_allclose(codes, np.rint(codes), atol=1e-4)


class ConfigurationTests(unittest.TestCase):
    def test_every_shipped_prior_generates_every_probe(self) -> None:
        for path in sorted(PRIORS_DIR.glob("*.json")):
            for kind in ("linear32", "np1_32", "np1_384"):
                with self.subTest(priors=path.stem, probe=kind):
                    config = FactoryConfig(duration_s=0.4, priors=path.stem, probe=ProbeConfig(kind=kind))
                    session = generate_session(config, 1)
                    block = Recorder(session).render(0, 1000)
                    self.assertEqual(block.shape, (1000, config.probe.n_channels))
                    self.assertTrue(np.isfinite(block).all())

    def test_placeholder_priors_never_claim_measurement(self) -> None:
        summary = load_priors("placeholder").summary()
        self.assertEqual(summary["status"], "placeholder")
        self.assertEqual(set(summary["evidence"].values()), {"placeholder"})

    def test_config_round_trip_and_unknown_keys(self) -> None:
        config = small_config(1.0, **{"recording.drift_um": 3.0})
        self.assertEqual(FactoryConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        with self.assertRaises(ValueError):
            config.with_updates({"recording.nope": 1})


if __name__ == "__main__":
    unittest.main()
