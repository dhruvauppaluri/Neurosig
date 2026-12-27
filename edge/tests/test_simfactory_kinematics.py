from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from edge.simfactory.config import FactoryConfig
from edge.simfactory.dynamics.cache import assert_not_locked, load_split_manifest
from edge.simfactory.generate import generate_session
from edge.simfactory.geometry import factory_probe
from edge.simfactory.kinematics.cache import locked_identifiers
from edge.simfactory.kinematics.fit import fit_mouse_kinematics
from edge.simfactory.kinematics.load_mouse import MouseKinematics, load_mouse_kinematics
from edge.simfactory.kinematics.load_nlb import _refuse_test_file
from edge.simfactory.kinematics.simulate import kinematics_drive, simulate_kinematics
from edge.simfactory.kinematics.units import apply_steinmetz_conversion, steinmetz_sample_rate_hz
from edge.simfactory.latent import simulate_latent
from edge.simfactory.population import sample_neurons
from edge.simfactory.priors import placeholder_priors
from edge.simfactory.seeds import rng_for
from edge.simfactory.spikes import default_latent_drive


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GT = "df7503a770823eba117a75bca2071c88e7d555300815af2e0c05ed743b7c069b"
DEFAULT_TRACE = "c25b25da54ff3ca6809f37342a74dbd8f2628959ef96d36a9587207d8d49b422"


def _short_config(**overrides) -> FactoryConfig:
    payload = dict(duration_s=0.25, n_channels=32, n_neurons=6, n_background_units=2, chunk_samples=512)
    payload.update(overrides)
    return FactoryConfig(**payload)


def _toy_mouse(split: str = "calibration", source: str = "ibl") -> MouseKinematics:
    t = (np.arange(80) + 0.5) * 0.05
    wheel = np.sin(t)
    return MouseKinematics(
        source=source,
        split=split,
        subject_id=f"{source}:toy",
        session_id="toy-session",
        insertion_id="toy-insertion",
        t0_s=0.0,
        duration_s=4.0,
        t_s=t,
        unit_ids=[0, 1],
        regions=["VISp", "CA1"],
        trains_s=[np.array([0.1, 0.4, 1.2]), np.array([0.2, 0.8])],
        wheel_position=np.cumsum(wheel) * 0.05,
        wheel_velocity=wheel,
        lick=(np.arange(80) % 11 == 0).astype(np.float64),
        first_movement_s=np.array([0.7, 2.7]),
        stim_on_s=np.array([0.4, 2.4]),
        paw_speed=np.abs(wheel) * 10.0,
        pupil=np.full(80, 12.0),
        units={"wheel_velocity": "rad/s" if source == "ibl" else "mm/s"},
        available={"wheel": True, "lick": True, "paw": source == "ibl", "pupil": True, "first_movement": True},
        notes={},
        record={"split": split},
    )


class DefaultGeneratorTests(unittest.TestCase):
    def test_default_checksums_match_base_commit(self) -> None:
        session = generate_session(_short_config(), seed=21)
        self.assertEqual(session.ground_truth_checksum(), DEFAULT_GT)
        self.assertEqual(session.trace_checksum(), DEFAULT_TRACE)
        self.assertEqual(session.provenance.get("behavior_model"), "placeholder")
        self.assertNotIn("latent_movement", session.latent.behavior)

    def test_kinematics_option_keeps_neuron_identity_and_changes_behavior(self) -> None:
        default = generate_session(_short_config(duration_s=2.5), seed=21)
        kin = generate_session(
            _short_config(duration_s=2.5, extra={"behavior_model": "kinematics"}),
            seed=21,
        )
        self.assertEqual(
            [neuron.neuron_id for neuron in default.neurons],
            [neuron.neuron_id for neuron in kin.neurons],
        )
        self.assertEqual(
            [neuron.xyz_um for neuron in default.neurons],
            [neuron.xyz_um for neuron in kin.neurons],
        )
        self.assertEqual(
            [neuron.waveform_class for neuron in default.neurons],
            [neuron.waveform_class for neuron in kin.neurons],
        )
        self.assertEqual(kin.provenance.get("behavior_model"), "kinematics")
        self.assertIn("latent_prep", kin.latent.behavior)
        self.assertIn("latent_movement", kin.latent.behavior)
        self.assertIn("paw_speed", kin.latent.behavior)
        self.assertNotEqual(default.ground_truth_checksum(), kin.ground_truth_checksum())


class KinematicsLatentTests(unittest.TestCase):
    def test_latent_movement_precedes_wheel(self) -> None:
        rng = rng_for(3)
        probe = factory_probe(32, "linear32")
        neurons = sample_neurons(rng, probe, placeholder_priors(), n_neurons=4, n_background_units=1)
        latent = simulate_kinematics(
            rng,
            duration_s=4.0,
            latent_hz=200.0,
            neurons=neurons,
            table=placeholder_priors(),
            fit={"population_lag_s": 0.10, "trial_duration_s": 2.0, "stimulus_onset_s": 0.4, "prep_duration_s": 0.25},
        )
        move = latent.behavior["latent_movement"]
        wheel = np.abs(latent.behavior["wheel_velocity"])
        self.assertGreater(float(np.max(move)), 0.0)
        move_idx = int(np.argmax(move))
        wheel_idx = int(np.argmax(wheel))
        self.assertLessEqual(move_idx, wheel_idx)
        prep = latent.behavior["latent_prep"]
        self.assertGreater(float(np.max(prep[: move_idx + 1])), 0.0)

    def test_kinematics_drive_uses_latent_state(self) -> None:
        rng = rng_for(4)
        probe = factory_probe(32, "linear32")
        neurons = sample_neurons(rng, probe, placeholder_priors(), n_neurons=3, n_background_units=0)
        latent = simulate_kinematics(
            rng,
            duration_s=2.0,
            latent_hz=100.0,
            neurons=neurons,
            table=placeholder_priors(),
        )
        neuron = neurons[0]
        t_s = float(latent.t_s[len(latent.t_s) // 2])
        drive = kinematics_drive(neuron, latent, t_s)
        baseline = default_latent_drive(neuron, latent, t_s)
        self.assertTrue(np.isfinite(drive))
        self.assertNotEqual(drive, baseline)

    def test_placeholder_latent_still_runs(self) -> None:
        rng = rng_for(5)
        probe = factory_probe(32, "linear32")
        neurons = sample_neurons(rng, probe, placeholder_priors(), n_neurons=3, n_background_units=0)
        latent = simulate_latent(
            rng,
            duration_s=0.2,
            latent_hz=100.0,
            neurons=neurons,
            table=placeholder_priors(),
        )
        self.assertEqual(latent.dynamics_model, "existing_generator")
        self.assertNotIn("latent_movement", latent.behavior)


class UnitAndSplitTests(unittest.TestCase):
    def test_steinmetz_conversion_is_applied_and_rate_below_one_is_period(self) -> None:
        converted = apply_steinmetz_conversion(np.array([0.0, 10.0, 20.0]), 0.135, "mm")
        self.assertTrue(converted["conversion_applied"])
        np.testing.assert_allclose(converted["position"], np.array([0.0, 1.35, 2.70]))
        self.assertEqual(converted["position_unit"], "mm")
        self.assertTrue(converted["scale_mismatch_vs_ibl"])
        self.assertAlmostEqual(steinmetz_sample_rate_hz(0.0004), 2500.0)
        missing = apply_steinmetz_conversion(np.array([1.0, 2.0]), None, None)
        self.assertFalse(missing["conversion_applied"])
        self.assertEqual(missing["position_unit"], "encoder_counts")

    def test_locked_test_is_rejected(self) -> None:
        manifest = load_split_manifest()
        locked = manifest["locked_test"][0]
        with self.assertRaises(RuntimeError):
            assert_not_locked(locked, manifest)
        with self.assertRaises(RuntimeError):
            load_mouse_kinematics(locked, manifest)
        ids = locked_identifiers(manifest)
        self.assertIn(locked["insertion_id"], ids)

    def test_nlb_test_filename_is_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            _refuse_test_file(Path("sub-Jenkins_ses-full_desc-test_behavior+ecephys.nwb"))

    def test_fit_rejects_validation_sessions(self) -> None:
        with self.assertRaises(RuntimeError):
            fit_mouse_kinematics([_toy_mouse(split="validation")])

    def test_fit_does_not_mix_steinmetz_into_ibl_wheel_peak(self) -> None:
        ibl = _toy_mouse(source="ibl")
        stein = _toy_mouse(source="steinmetz")
        stein.wheel_velocity = stein.wheel_velocity * 100.0
        fit = fit_mouse_kinematics([ibl, stein])
        self.assertEqual(fit["generator_fit"]["wheel_unit"], "rad/s")
        self.assertAlmostEqual(
            fit["generator_fit"]["wheel_peak_abs"],
            float(np.nanpercentile(np.abs(ibl.wheel_velocity), 95)),
        )
        self.assertGreater(fit["steinmetz_wheel_peak_abs_mm_s"], fit["generator_fit"]["wheel_peak_abs"])


if __name__ == "__main__":
    unittest.main()
