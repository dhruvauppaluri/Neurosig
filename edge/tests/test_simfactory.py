from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.io import load_manifest, save_session
from edge.simfactory.priors import (
    PLACEHOLDER_LABEL,
    fit_priors_from_unit_table,
    list_placeholder_priors,
    load_priors,
    placeholder_priors,
)
from edge.simfactory.seeds import derive_seeds
from edge.simfactory.smoke import run_localizer_smoke
from edge.simfactory.waveforms import parameterized_template
from edge.forward import triphasic_template
from edge.types import snippet_sample_counts


def _short_config(**overrides) -> FactoryConfig:
    payload = dict(duration_s=0.25, n_channels=32, n_neurons=6, n_background_units=2, chunk_samples=512)
    payload.update(overrides)
    return FactoryConfig(**payload)


class SeedHierarchyTests(unittest.TestCase):
    def test_child_seeds_are_stable_and_distinct(self) -> None:
        a = derive_seeds(7)
        b = derive_seeds(7)
        self.assertEqual(a, b)
        children = [a.animal, a.probe, a.neurons, a.latent, a.spikes, a.noise, a.artifacts]
        self.assertEqual(len(set(children)), len(children))
        other = derive_seeds(8)
        self.assertNotEqual(a.neurons, other.neurons)


class PlaceholderPriorTests(unittest.TestCase):
    def test_every_prior_is_labeled_placeholder(self) -> None:
        table = placeholder_priors()
        self.assertEqual(table.status, "placeholder")
        self.assertIn("PLACEHOLDER", table.warning)
        rows = list_placeholder_priors(table)
        self.assertGreater(len(rows), 10)
        for row in rows:
            self.assertEqual(row["status"], "placeholder")
            self.assertEqual(row["label"], PLACEHOLDER_LABEL)

    def test_calibration_interface_refuses_real_fitting(self) -> None:
        with self.assertRaises(NotImplementedError):
            fit_priors_from_unit_table({"unit": 1}, {"calibration": []})

    def test_unlabeled_table_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "priors.json"
            path.write_text(json.dumps({"status": "placeholder", "regions": {}}))
            with self.assertRaises(ValueError):
                load_priors(path)


class WaveformTests(unittest.TestCase):
    def test_parameterized_templates_are_not_identical(self) -> None:
        a = parameterized_template(80, width_scale=0.8, asymmetry=0.9, repolarization=0.7)
        b = parameterized_template(80, width_scale=1.2, asymmetry=1.1, repolarization=1.2)
        self.assertAlmostEqual(float(np.min(a)), -1.0, places=6)
        self.assertAlmostEqual(float(np.min(b)), -1.0, places=6)
        self.assertFalse(np.allclose(a, b))
        base = triphasic_template(80)
        self.assertEqual(base.shape, a.shape)


class SessionContractTests(unittest.TestCase):
    def test_same_seed_reproduces_ground_truth_and_trace(self) -> None:
        config = _short_config()
        first = generate_session(config, 21)
        second = generate_session(config, 21)
        self.assertEqual(first.ground_truth_checksum(), second.ground_truth_checksum())
        self.assertEqual(first.trace_checksum(), second.trace_checksum())
        np.testing.assert_array_equal(first.trace_uv, second.trace_uv)
        np.testing.assert_array_equal(first.spikes.samples, second.spikes.samples)

    def test_different_seeds_change_population_latent_spikes_and_trace(self) -> None:
        config = _short_config()
        a = generate_session(config, 21)
        b = generate_session(config, 22)
        self.assertFalse(np.allclose(a.neuron_xyz(), b.neuron_xyz()))
        self.assertFalse(
            np.allclose(a.latent.global_factors["arousal"], b.latent.global_factors["arousal"])
        )
        spikes_differ = a.spikes.times_s.shape != b.spikes.times_s.shape or not np.array_equal(
            a.spikes.neuron_ids, b.spikes.neuron_ids
        ) or not np.allclose(a.spikes.times_s, b.spikes.times_s)
        self.assertTrue(spikes_differ)
        self.assertNotEqual(a.trace_checksum(), b.trace_checksum())

    def test_noise_seed_override_preserves_neurons_and_spikes(self) -> None:
        config = _short_config()
        base = generate_session(config, 21)
        noisy = generate_session(config, 21, seed_overrides={"noise": base.seeds.noise + 99})
        np.testing.assert_allclose(base.neuron_xyz(), noisy.neuron_xyz())
        np.testing.assert_array_equal(base.spikes.neuron_ids, noisy.spikes.neuron_ids)
        np.testing.assert_array_equal(base.spikes.samples, noisy.spikes.samples)
        np.testing.assert_allclose(base.spikes.times_s, noisy.spikes.times_s)
        self.assertEqual(base.ground_truth_checksum(), noisy.ground_truth_checksum())
        self.assertNotEqual(base.trace_checksum(), noisy.trace_checksum())

    def test_chunk_size_does_not_change_trace(self) -> None:
        a = generate_session(_short_config(chunk_samples=256), 5)
        b = generate_session(_short_config(chunk_samples=1024), 5)
        np.testing.assert_array_equal(a.trace_uv, b.trace_uv)

    def test_both_amplitude_models_render_finite_traces(self) -> None:
        for model in ("offset_reciprocal", "line_source"):
            session = generate_session(_short_config(amplitude_model=model, duration_s=0.15), 3)
            self.assertTrue(np.isfinite(session.trace_uv).all())
            self.assertEqual(session.trace_uv.shape[1], 32)
            self.assertEqual(session.calibration_status, "placeholder")
            self.assertGreater(session.spikes.times_s.size, 0)

    def test_latent_state_evolves(self) -> None:
        session = generate_session(_short_config(), 4)
        arousal = session.latent.global_factors["arousal"]
        self.assertGreater(float(np.std(arousal)), 0.0)
        self.assertIn("wheel_velocity", session.latent.behavior)
        self.assertIn("pupil", session.latent.behavior)

    def test_save_reload_manifest_checksums(self) -> None:
        session = generate_session(_short_config(duration_s=0.12), 9)
        with tempfile.TemporaryDirectory() as folder:
            manifest = save_session(session, folder)
            loaded = load_manifest(folder)
            self.assertEqual(manifest["checksums"]["trace"], session.trace_checksum())
            self.assertEqual(loaded["checksums"]["ground_truth"], session.ground_truth_checksum())
            trace = np.load(Path(folder) / "trace_uv.npy")
            np.testing.assert_array_equal(trace, session.trace_uv)
            self.assertEqual(loaded["summary"]["calibration_status"], "placeholder")


class NeuropixelsPathTests(unittest.TestCase):
    def test_384_channel_chunked_session_has_expected_shape(self) -> None:
        config = FactoryConfig(
            duration_s=0.05,
            n_channels=384,
            probe_kind="neuropixels_like",
            n_neurons=8,
            n_background_units=2,
            chunk_samples=256,
        )
        session = generate_session(config, 2)
        self.assertEqual(session.trace_uv.shape, (config.n_samples, 384))
        self.assertEqual(session.electrode_xyz_um.shape, (384, 3))
        self.assertTrue(np.isfinite(session.trace_uv).all())


class EndToEndTests(unittest.TestCase):
    def test_generate_save_and_contract_fields(self) -> None:
        config = _short_config(duration_s=0.2, enable_adc=True)
        session = generate_session(config, 15)
        summary = session.summary()
        for key in (
            "units",
            "sample_rate_hz",
            "n_channels",
            "ground_truth_checksum",
            "trace_checksum",
            "seeds",
            "factory_version",
        ):
            self.assertIn(key, summary)
        self.assertEqual(session.units, "microvolts")
        self.assertEqual(len(session.neurons), 8)
        self.assertEqual(session.latent.t_s.size, session.latent.behavior["choice"].size)
        self.assertEqual(session.drift_um.shape[0], session.trace_uv.shape[0])
        with tempfile.TemporaryDirectory() as folder:
            save_session(session, folder)
            self.assertTrue((Path(folder) / "manifest.json").exists())
            self.assertTrue((Path(folder) / "neurons.json").exists())


def _null_windows_with_spikes(session, smoke: dict) -> list[tuple[int, list[int]]]:
    n_pre, n_post = snippet_sample_counts(session.sample_rate_hz)
    spikes = np.asarray(session.spikes.samples)
    contaminated = []
    for row in smoke["null_events_baseline_subtracted"]:
        t_sample = int(row["t_sample"])
        start = t_sample - n_pre
        stop = t_sample + n_post
        hits = spikes[(spikes >= start) & (spikes < stop)]
        if hits.size:
            contaminated.append((t_sample, [int(v) for v in hits.tolist()]))
    return contaminated


class NullControlTests(unittest.TestCase):
    def _assert_reported_null_windows_are_spike_free(self, session) -> None:
        smoke = run_localizer_smoke(session)
        self.assertGreater(len(smoke["null_events_baseline_subtracted"]), 0)
        contaminated = _null_windows_with_spikes(session, smoke)
        self.assertEqual(
            contaminated,
            [],
            msg=f"null windows contain ground-truth spikes: {contaminated}",
        )

    def test_demo_seed1_null_windows_contain_no_ground_truth_spike(self) -> None:
        session = generate_session(FactoryConfig(duration_s=0.5, n_channels=32), 1)
        self._assert_reported_null_windows_are_spike_free(session)

    def test_acceptance_seed11_null_windows_contain_no_ground_truth_spike(self) -> None:
        session = generate_session(
            FactoryConfig(duration_s=0.5, n_channels=32, n_neurons=8), 11
        )
        self._assert_reported_null_windows_are_spike_free(session)

    def test_fixture_seed11_null_windows_contain_no_ground_truth_spike(self) -> None:
        session = generate_session(
            FactoryConfig(duration_s=0.4, n_channels=32, n_neurons=8), 11
        )
        self._assert_reported_null_windows_are_spike_free(session)


if __name__ == "__main__":
    unittest.main()
