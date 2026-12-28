"""Raw-chunk decoding, unit fixes and like-for-like statistics used by the refinement step."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

from simfactory.calibrate import extract, raw_noise, refine, simstats
from simfactory.config import FactoryConfig, small_config
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors


class RawChunkTests(unittest.TestCase):
    def test_decode_inverts_time_differencing_in_fortran_order(self) -> None:
        rng = np.random.default_rng(0)
        chunk = rng.integers(-400, 400, (50, 5)).astype(np.int16)
        diff = np.concatenate([chunk[:1], np.diff(chunk, axis=0)]).astype(np.int16)
        header = {"dtype": "int16", "n_channels": 5, "chunk_order": "F", "do_time_diff": True,
                  "do_spatial_diff": False}
        np.testing.assert_array_equal(raw_noise.decode_chunk(zlib.compress(diff.tobytes(order="F")), header), chunk)

    def test_locked_rows_are_refused_before_any_request(self) -> None:
        with self.assertRaises(raw_noise.LockedInsertionError):
            raw_noise.fetch_one({"pid": "x", "split": "locked", "probe": "probe00"}, "nowhere")

    def test_measure_separates_common_mode_from_channel_noise(self) -> None:
        rng = np.random.default_rng(1)
        own = 10.0 * rng.standard_normal((30_000, 32))
        common = 12.0 * rng.standard_normal((30_000, 1))
        xyz = np.column_stack([np.zeros(32), 20.0 * np.arange(32), np.zeros(32)])
        out = raw_noise.measure(own + common, 30_000.0, xyz)
        ratio = out["raw"]["noise_median_uv"] / out["car"]["noise_median_uv"]
        self.assertAlmostEqual(ratio, np.sqrt(10.0 ** 2 + 12.0 ** 2) / 10.0, delta=0.06)


class RefineTests(unittest.TestCase):
    def test_lick_rate_ignores_duplicate_detections(self) -> None:
        licks = np.concatenate([10.0 * k + np.arange(20) / 7.0 for k in range(5)])
        duplicated = np.sort(np.concatenate([licks, licks + 0.004, licks + 0.011]))
        self.assertAlmostEqual(refine.lick_rate_hz(duplicated), 7.0, delta=0.1)

    def test_robust_spread_matches_sd_for_a_normal_sample_and_resists_outliers(self) -> None:
        values = np.random.default_rng(2).normal(3.0, 0.5, 4000)
        values[:40] = 100.0
        centre, spread = refine.robust_mean_sd(values)
        self.assertAlmostEqual(centre, 3.0, delta=0.05)
        self.assertAlmostEqual(spread, 0.5, delta=0.05)

    def test_shape_and_wheel_matching_reproduce_the_measurements(self) -> None:
        payload = json.loads(json.dumps(load_priors("placeholder").payload))
        rng = np.random.default_rng(5)
        window = {"cls": np.array(["broad"] * 50 + ["narrow"] * 50), "trough_ms": 0.09 + 0.01 * rng.random(100),
                  "peak_to_trough_ms": np.full(100, 0.4), "repol_ratio": np.full(100, 0.35)}
        session = {"wheel_peak_speed_rad_s_median": np.array([2.5]), "wheel_movement_duration_s_median": np.array([0.33])}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(refine, "WORK_PATH", Path(folder) / "work.json"), \
                mock.patch.object(refine, "SHAPE_DRAWS", 60), mock.patch.object(refine, "SEEDS", [1, 2, 3]):
            payload.setdefault("evidence_detail", {})
            shapes = refine.match_shapes(payload, window)
            wheel = refine.match_wheel(payload, session)
        for cls in ("broad", "narrow"):
            for key, value in shapes[cls]["target"].items():
                self.assertAlmostEqual(shapes[cls]["history"][-1][key] / value, 1.0, delta=0.08, msg=f"{cls} {key}")
        self.assertAlmostEqual(wheel[-1]["wheel_peak_speed_rad_s_median"], 2.5, delta=0.1)
        self.assertAlmostEqual(wheel[-1]["wheel_movement_duration_s_median"], 0.33, delta=0.03)

    def test_priors_noise_model_reaches_the_config_and_an_explicit_value_wins(self) -> None:
        priors = load_priors("placeholder")
        payload = json.loads(json.dumps(priors.payload))
        payload["session"].update({"noise_spatial_um": 95.0, "noise_shared_fraction": 0.5, "noise_band_db": [0.0] * 8})
        changed = type(priors)(payload, source="test")
        session = generate_session(small_config(0.5, **{"recording.noise_shared_fraction": 0.1}), 1, priors=changed)
        recording = session.config.recording
        self.assertEqual((recording.noise_spatial_um, recording.noise_shared_fraction), (95.0, 0.1))
        self.assertEqual(recording.noise_band_db, (0.0,) * 8)
        self.assertEqual(FactoryConfig.from_dict(json.loads(json.dumps(session.config.to_dict()))), session.config)

    def test_adjust_moves_parameters_toward_the_target(self) -> None:
        payload = json.loads(json.dumps(load_priors("placeholder").payload))
        payload["dynamics"].update({"private_loading_sd": 0.3, "region_loading_mean_ratio": 0.5})
        target = {k: 1.0 for k in ("burst_frac_median", "refr_ms_median", "pc1_var_fraction_median", "pair_corr_mean",
                                   "loading_region_median",
                                   "glm_move_spread", "glm_stim_spread", "glm_choice_spread", "fano1s_median",
                                   "tau_global_s_median", "tau_region_s_median", "ln_drift_um_mean")}
        before = json.loads(json.dumps(payload))
        refine.adjust(payload, {**target, "fano1s_median": 3.0}, {k: 0.5 * v for k, v in target.items()}
                      | {"fano1s_median": 1.5})
        for section, key in (("global", "burst_gain_mean"), ("global", "global_loading_sd"),
                             ("global", "movement_gain_sd"), ("session", "refractory_ms"),
                             ("dynamics", "private_loading_sd"), ("dynamics", "region_loading_mean_ratio"),
                             ("dynamics", "global_tau_s"),
                             ("session", "ln_drift_um_mean")):
            self.assertGreater(payload[section][key], before[section][key], key)

    def test_population_block_finds_a_planted_factor(self) -> None:
        rng = np.random.default_rng(3)
        factor = np.repeat(rng.standard_normal(60), 10)
        weights = np.r_[np.full(10, 0.6), np.zeros(10)]
        counts = rng.poisson(np.exp(1.0 + factor[:, None] * weights))
        regions = np.array(["A"] * 10 + ["B"] * 10, dtype=object)
        loading, region_loading, scalars = extract.population_block(counts.astype(float), regions)
        self.assertGreater(np.abs(loading[:10]).min(), np.abs(loading[10:]).max())
        self.assertGreater(np.median(region_loading[:10]), 0.4)
        self.assertGreater(scalars["pair_corr_mean"], 0.05)

    def test_simulated_statistics_have_the_real_window_layout(self) -> None:
        session = generate_session(small_config(20.0), 5)
        n = min(10, len(session.neurons))
        out = simstats.session_statistics(session, n, np.random.default_rng(0))
        self.assertEqual(set(out["units"]), set(simstats.UNIT_KEYS))
        self.assertTrue(all(len(v) == n for v in out["units"].values()))
        self.assertTrue(set(simstats.SESSION_KEYS) <= set(out["session"]))


if __name__ == "__main__":
    unittest.main()
