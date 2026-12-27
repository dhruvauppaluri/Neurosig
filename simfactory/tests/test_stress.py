"""Tests for simfactory.stress: condition table, pairing and breaking points, overlap, degradation, cache, one tiny run.

Synthetic numbers and a 1-2 s session only; the full sweep is not run here. Total runtime is a few seconds.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simfactory.config import FactoryConfig
from simfactory.prior_set import PriorSet, load_priors
from simfactory.seeds import SeedTree
from simfactory.stress import report as rp
from simfactory.stress import sweep as sw


def _job(**kw) -> sw.Job:
    base = dict(kind="full", factor="baseline", label="baseline", updates={}, seed=11, duration_s=1.0,
                priors="placeholder")
    base.update(kw)
    return sw.Job(**base)


class TestConditionTable(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = load_priors("placeholder")

    def test_every_planned_config_is_valid(self) -> None:
        jobs = sw.plan(self.priors)
        self.assertGreater(len(jobs), 300)
        for job in jobs:
            cfg = job.config()
            self.assertIsInstance(cfg, FactoryConfig)
            self.assertEqual(cfg.priors, "placeholder")

    def test_every_factor_is_present_and_ordinal_factors_have_one_baseline(self) -> None:
        levels = sw.factors(self.priors)
        for name in ("density", "rate", "similarity", "snr", "noise", "noise_shared", "decay", "drift",
                     "drift_speed", "dead", "noisy", "gain", "offset", "hash", "composition", "movement",
                     "adc_lsb", "adc_bits"):
            self.assertIn(name, levels)
            labels = [label for label, _ in levels[name]]
            self.assertEqual(len(labels), len(set(labels)), name)
        for name in ("density", "rate", "snr", "noise", "drift", "hash", "movement", "adc_lsb", "adc_bits"):
            self.assertEqual(sum(1 for _, u in levels[name] if not u), 1, f"{name} needs one baseline level")

    def test_composition_levels_name_real_trajectories(self) -> None:
        names = {t["name"] for t in self.priors.trajectories}
        for _, updates in sw.factors(self.priors)["composition"]:
            self.assertIn(updates["probe.trajectory"], names)

    def test_calibrated_priors_pick_up_to_five_distinct_main_regions(self) -> None:
        payload = copy.deepcopy(self.priors.payload)
        payload["status"] = "ibl-calibrated"
        extra = copy.deepcopy(payload["trajectories"][0])
        extra["name"] = "extra_same_region"
        payload["trajectories"].append(extra)
        ibl = PriorSet(payload, source="fake.json")
        picked = sw._trajectory_levels(ibl)
        regions = []
        for _, updates in picked:
            item = next(t for t in ibl.trajectories if t["name"] == updates["probe.trajectory"])
            regions.append(max(item["segments"], key=lambda s: s["y_hi_um"] - s["y_lo_um"])["region"])
        self.assertEqual(len(regions), len(set(regions)))
        self.assertLessEqual(len(picked), 5)

    def test_spike_free_factors_exist_in_the_condition_table(self) -> None:
        levels = sw.factors(self.priors)
        for name in sw.SPIKE_FREE_FACTORS:
            self.assertTrue(levels[name])


class TestBreakingPoints(unittest.TestCase):
    def test_f1_drop_in_three_of_four_seeds_breaks(self) -> None:
        base = [0.5, 0.5, 0.5, 0.5]
        levels = ["lo", "1 baseline", "hi"]
        values = {"lo": [0.35, 0.36, 0.30, 0.45], "hi": [0.49, 0.5, 0.48, 0.5]}
        bp = rp.breaking_point(levels, 1, values, base, "f1")
        self.assertEqual(bp["level"], "lo")
        self.assertEqual(bp["seeds_meeting"], 3)
        self.assertEqual(bp["direction"], "below baseline")

    def test_two_of_four_seeds_is_not_a_breaking_point(self) -> None:
        base = [0.5, 0.5, 0.5, 0.5]
        values = {"lo": [0.2, 0.2, 0.5, 0.5]}
        self.assertIsNone(rp.breaking_point(["lo", "base"], 1, values, base, "f1"))

    def test_drop_of_exactly_the_threshold_does_not_count(self) -> None:
        self.assertFalse(rp.rule_f1_drop(0.5, 0.4))
        self.assertTrue(rp.rule_f1_drop(0.5, 0.39))

    def test_ordinal_search_is_outward_and_nearest_first(self) -> None:
        levels = ["a", "b", "base", "c", "d"]
        breaking = [0.2, 0.2, 0.2, 0.2]
        values = {"a": breaking, "b": breaking, "c": [0.5] * 4, "d": breaking}
        base = [0.5] * 4
        bp = rp.breaking_point(levels, 2, values, base, "f1")
        self.assertEqual(bp["level"], "b")  # distance 1 on the lower side wins over a (distance 2) and d (distance 2)

    def test_tie_at_equal_distance_prefers_lower_side(self) -> None:
        levels = ["lo", "base", "hi"]
        values = {"lo": [0.1] * 4, "hi": [0.1] * 4}
        bp = rp.breaking_point(levels, 1, values, [0.5] * 4, "f1")
        self.assertEqual(bp["level"], "lo")

    def test_categorical_factor_uses_list_order(self) -> None:
        levels = ["x", "y", "z"]
        values = {"y": [0.1] * 4, "z": [0.1] * 4}
        bp = rp.breaking_point(levels, None, values, [0.5] * 4, "f1", ordinal=False)
        self.assertEqual(bp["level"], "y")

    def test_axial_ratio_threshold(self) -> None:
        self.assertTrue(rp.rule_axial_ratio(10.0, 16.0))
        self.assertFalse(rp.rule_axial_ratio(10.0, 14.0))

    def test_r2_drop_is_relative(self) -> None:
        self.assertTrue(rp.rule_r2_drop(0.6, 0.25))
        self.assertFalse(rp.rule_r2_drop(0.6, 0.35))
        self.assertFalse(rp.rule_r2_drop(0.0, -1.0))

    def test_nan_seeds_are_ignored_not_counted(self) -> None:
        base = [0.5, 0.5, None, float("nan")]
        values = {"lo": [0.1, 0.1, 0.1, 0.1]}
        self.assertIsNone(rp.breaking_point(["lo", "base"], 1, values, base, "f1"))

    def test_summary_ignores_missing_values(self) -> None:
        s = rp.summarize([1.0, None, float("nan"), 3.0])
        self.assertEqual((s["median"], s["min"], s["max"], s["n"]), (2.0, 1.0, 3.0, 2))
        self.assertIsNone(rp.summarize([None])["median"])


class TestOverlap(unittest.TestCase):
    def test_hand_made_example(self) -> None:
        fs = 30_000.0  # 0.5 ms = 15 samples
        samples = np.array([0, 10, 100, 110, 115])
        pos = np.array([[0, 0, 0], [0, 60, 0], [0, 0, 0], [0, 300, 0], [0, 300, 0]], dtype=float)
        got = sw.overlap_mask(samples, pos, fs)
        # 0 and 10: 0.33 ms and 60 um -> both. 100 and 110: 0.33 ms but 300 um apart from each other -> neither.
        # 110 and 115: 0.17 ms and the same site -> both.
        np.testing.assert_array_equal(got, [True, True, False, True, True])

    def test_order_of_input_does_not_change_the_answer(self) -> None:
        fs = 30_000.0
        samples = np.array([0, 10, 100, 110, 115])
        pos = np.array([[0, 0, 0], [0, 60, 0], [0, 0, 0], [0, 300, 0], [0, 300, 0]], dtype=float)
        forward = sw.overlap_mask(samples, pos, fs)
        backward = sw.overlap_mask(samples[::-1], pos[::-1], fs)
        np.testing.assert_array_equal(backward[::-1], forward)

    def test_window_is_inclusive_and_radius_is_strict_at_the_boundary(self) -> None:
        fs = 30_000.0
        got = sw.overlap_mask(np.array([0, 15]), np.array([[0, 0, 0], [0, 100, 0]], float), fs)
        np.testing.assert_array_equal(got, [True, True])  # exactly 0.5 ms and exactly 100 um count
        got = sw.overlap_mask(np.array([0, 16]), np.array([[0, 0, 0], [0, 0, 0]], float), fs)
        np.testing.assert_array_equal(got, [False, False])


class TestDegrade(unittest.TestCase):
    def test_recall_and_precision_are_applied(self) -> None:
        times = np.linspace(0, 10, 20000)
        ids = np.arange(20000) % 7
        rng = SeedTree(3).rng("spikes", "test")
        t, i, info = sw.degrade_spikes(times, ids, 7, 10.0, recall=0.5, precision=0.5, rng=rng)
        self.assertAlmostEqual(info["n_kept"] / info["n_true"], 0.5, delta=0.02)
        self.assertEqual(info["n_false_positive"], info["n_kept"])
        self.assertEqual(t.size, i.size)
        self.assertTrue(np.all(np.diff(t) >= 0))

    def test_same_seed_is_identical(self) -> None:
        times, ids = np.linspace(0, 1, 500), np.zeros(500, dtype=int)
        a = sw.degrade_spikes(times, ids, 1, 1.0, 0.7, 0.8, SeedTree(5).rng("spikes", "x"))
        b = sw.degrade_spikes(times, ids, 1, 1.0, 0.7, 0.8, SeedTree(5).rng("spikes", "x"))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_perfect_precision_adds_nothing(self) -> None:
        t, i, info = sw.degrade_spikes(np.arange(10.0), np.zeros(10, int), 1, 10.0, 1.0, 1.0,
                                       SeedTree(1).rng("spikes", "y"))
        self.assertEqual(info["n_false_positive"], 0)
        self.assertEqual(t.size, 10)


class TestCacheAndCode(unittest.TestCase):
    def test_code_digest_is_stable_hex(self) -> None:
        a, b = sw.code_digest(), sw.code_digest()
        self.assertEqual(a, b)
        self.assertEqual(len(a), 16)
        int(a, 16)

    def test_existing_cache_file_is_reused_not_recomputed(self) -> None:
        job = _job(kind="spikefree", factor="noise", label="1 baseline", duration_s=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            old_root = sw.CACHE_ROOT
            sw.CACHE_ROOT = Path(tmp)
            try:
                path = sw.cache_file(job)
                sw._write_json(path, {"sentinel": 1})
                computed = sw.execute([job], workers=1, log=lambda *_: None)
                self.assertEqual(computed, 0)
                self.assertEqual(json.loads(path.read_text()), {"sentinel": 1})
                self.assertIn(sw.code_digest(), str(path))
            finally:
                sw.CACHE_ROOT = old_root


class TestTinyRealRun(unittest.TestCase):
    def test_full_run_on_one_second_session(self) -> None:
        job = _job(duration_s=1.0)
        result = sw.run_full(job)
        det = result["detection"]
        self.assertIn("f1", det)
        self.assertIn("chance_f1", det)
        loc = result["localization"]["methods"]["amplitude"]["baseline_on"]["real"]
        self.assertIn("median_axial_error_um", loc)
        self.assertGreaterEqual(result["spikes"]["n_spikes"], 0)
        self.assertIn("merge_experiment", result)
        self.assertTrue(np.isfinite(result["merge_experiment"]["recall"]) or result["spikes"]["n_spikes"] == 0)

    def test_spike_free_and_decode_on_short_sessions(self) -> None:
        sf = sw.run_spikefree(_job(kind="spikefree", factor="hash", label="2", updates={"recording.hash_scale": 2.0},
                                   duration_s=0.5))
        self.assertGreaterEqual(sf["fp_per_s_per_channel"], 0.0)
        dec = sw.run_decode(_job(kind="decode", duration_s=20.0), precision=0.5, recall=0.5)
        self.assertEqual(dec["degrade"]["recall_applied"], 0.5)
        self.assertIn("true", dec)

    def test_nms_experiment_runs_on_a_tiny_trace(self) -> None:
        trace = np.zeros((3000, 32))
        det = sw.detect_nms(trace, np.c_[np.zeros(32), np.arange(32) * 20.0, np.zeros(32)], 30_000.0)
        self.assertEqual(len(det), 0)
        self.assertIn("experiment", det.note)


if __name__ == "__main__":
    unittest.main()
