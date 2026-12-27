from __future__ import annotations

import unittest

import numpy as np

from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.smoke import snippet_window_contains_spike
from edge.simfactory.stress.controls import overlap_fraction_1ms, stress_settings
from edge.simfactory.stress.evaluate import score_session
from edge.simfactory.stress.pipeline import config_for_level, first_breaking_point
from edge.simfactory.stress.sweeps import BREAKING_POINT_RULES, COMBINATIONS, FACTORS, SEEDS


DEFAULT_GT = "df7503a770823eba117a75bca2071c88e7d555300815af2e0c05ed743b7c069b"
DEFAULT_TRACE = "c25b25da54ff3ca6809f37342a74dbd8f2628959ef96d36a9587207d8d49b422"


def _short_config(**overrides) -> FactoryConfig:
    payload = dict(duration_s=0.25, n_channels=32, n_neurons=6, n_background_units=2, chunk_samples=512)
    payload.update(overrides)
    return FactoryConfig(**payload)


class DefaultPathTests(unittest.TestCase):
    def test_default_checksums_match_base_commit(self) -> None:
        session = generate_session(_short_config(), seed=21)
        self.assertEqual(session.ground_truth_checksum(), DEFAULT_GT)
        self.assertEqual(session.trace_checksum(), DEFAULT_TRACE)
        self.assertIsNone(session.provenance.get("stress"))

    def test_disabled_stress_setting_does_not_change_default_output(self) -> None:
        baseline = generate_session(_short_config(), seed=21)
        disabled = generate_session(
            _short_config(extra={"stress": {"enabled": False, "rate_scale": 4.0, "overlap_pair_fraction": 0.9}}),
            seed=21,
        )
        self.assertIsNone(stress_settings(disabled.config.extra))
        self.assertEqual(baseline.ground_truth_checksum(), disabled.ground_truth_checksum())
        self.assertEqual(baseline.trace_checksum(), disabled.trace_checksum())


class StressControlTests(unittest.TestCase):
    def test_rate_scale_keeps_identity_and_changes_spikes(self) -> None:
        baseline = generate_session(_short_config(), seed=21)
        stressed = generate_session(
            _short_config(extra={"stress": {"enabled": True, "rate_scale": 2.5}}),
            seed=21,
        )
        self.assertEqual(
            [neuron.neuron_id for neuron in baseline.neurons],
            [neuron.neuron_id for neuron in stressed.neurons],
        )
        self.assertEqual(
            [neuron.xyz_um for neuron in baseline.neurons],
            [neuron.xyz_um for neuron in stressed.neurons],
        )
        self.assertGreater(
            float(np.mean([neuron.baseline_rate_hz for neuron in stressed.neurons])),
            float(np.mean([neuron.baseline_rate_hz for neuron in baseline.neurons])),
        )
        self.assertNotEqual(baseline.ground_truth_checksum(), stressed.ground_truth_checksum())

    def test_waveform_similarity_collapses_shape_parameters(self) -> None:
        session = generate_session(
            _short_config(extra={"stress": {"enabled": True, "waveform_similarity": 1.0}}),
            seed=21,
        )
        widths = [neuron.width_scale for neuron in session.neurons]
        self.assertTrue(np.allclose(widths, widths[0]))
        self.assertEqual(len(session.neurons), 8)
        self.assertTrue(all(hasattr(neuron, "waveform_class") for neuron in session.neurons))

    def test_overlap_stress_increases_close_spike_pairs(self) -> None:
        baseline = generate_session(_short_config(duration_s=1.0), seed=21)
        stressed = generate_session(
            _short_config(
                duration_s=1.0,
                extra={"stress": {"enabled": True, "overlap_pair_fraction": 0.8}},
            ),
            seed=21,
        )
        base_frac = overlap_fraction_1ms(baseline.spikes, baseline.sample_rate_hz)
        stress_frac = overlap_fraction_1ms(stressed.spikes, stressed.sample_rate_hz)
        self.assertIsNotNone(base_frac)
        self.assertIsNotNone(stress_frac)
        self.assertGreater(stress_frac, base_frac)
        self.assertEqual(
            sorted(int(x) for x in stressed.spikes.neuron_ids),
            sorted(int(x) for x in baseline.spikes.neuron_ids),
        )

    def test_drift_override_sets_direction(self) -> None:
        session = generate_session(
            _short_config(
                extra={"stress": {"enabled": True, "drift_speed_um_per_s": 50.0, "drift_direction": -1.0}}
            ),
            seed=21,
        )
        self.assertLess(float(session.drift_um[-1] - session.drift_um[0]), 0.0)


class SweepDeclarationTests(unittest.TestCase):
    def test_required_seeds_and_frozen_thresholds(self) -> None:
        self.assertEqual(SEEDS, (21, 5, 11))
        self.assertEqual(BREAKING_POINT_RULES["detector_f1_drop"], 0.10)
        self.assertEqual(BREAKING_POINT_RULES["localization_error_rise_um"], 20.0)
        self.assertEqual(BREAKING_POINT_RULES["decoder_r2_drop"], 0.10)
        names = [factor["name"] for factor in FACTORS]
        self.assertIn("neuron_density_and_firing_rate", names)
        self.assertIn("adc_range_and_quantization", names)
        combo_names = [combo["name"] for combo in COMBINATIONS]
        self.assertEqual(
            combo_names,
            [
                "low_snr_with_correlated_noise",
                "drift_with_dead_channels",
                "spike_overlap_with_waveform_similarity",
            ],
        )

    def test_breaking_point_uses_first_crossing_from_baseline(self) -> None:
        summaries = [
            {"level_id": "baseline", "median_f1_vs_resolvable_ground_truth": 0.55},
            {"level_id": "mid", "median_f1_vs_resolvable_ground_truth": 0.50},
            {"level_id": "hard", "median_f1_vs_resolvable_ground_truth": 0.40},
        ]
        hit = first_breaking_point(
            summaries,
            metric_key="median_f1_vs_resolvable_ground_truth",
            baseline_value=0.55,
            threshold=0.10,
            direction="drop",
        )
        self.assertTrue(hit["found"])
        self.assertEqual(hit["level_id"], "hard")
        miss = first_breaking_point(
            summaries,
            metric_key="median_f1_vs_resolvable_ground_truth",
            baseline_value=0.55,
            threshold=0.20,
            direction="drop",
        )
        self.assertFalse(miss["found"])
        self.assertEqual(miss["reason"], "no breaking point was found in the swept range")


class SmokeContractTests(unittest.TestCase):
    def test_score_session_keeps_null_windows_spike_free(self) -> None:
        session = generate_session(_short_config(duration_s=0.5), seed=5)
        scored = score_session(session)
        self.assertTrue(scored["localization"]["null_check"]["null_windows_spike_free"])
        self.assertEqual(scored["localization"]["null_check"]["n_null_windows_with_ground_truth_spike"], 0)
        self.assertTrue(scored["localization"]["baseline_subtraction"])
        truth = np.asarray(session.spikes.samples, dtype=np.int64)
        for row in scored["localization"]["null_check"].get("contaminated_null_samples", []):
            self.assertFalse(
                snippet_window_contains_spike(truth, int(row), sample_rate_hz=session.sample_rate_hz)
            )
        self.assertEqual(scored["decoder"]["target"], "wheel_velocity")
        self.assertEqual(scored["honesty"]["synthetic_results"], "simulator-dependent")
        config = config_for_level({"id": "baseline"})
        self.assertEqual(config.duration_s, 4.0)
        self.assertNotIn("stress", config.extra)
