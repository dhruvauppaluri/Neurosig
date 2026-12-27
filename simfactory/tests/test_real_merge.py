"""Unit tests for simfactory.calibrate.real_merge. Synthetic arrays only: no network, no data files."""

from __future__ import annotations

import unittest

import numpy as np

from simfactory.calibrate import real_merge as rm
from simfactory.calibrate import splits
from simfactory.calibrate.fetch import LockedInsertionError


class ClockConversionTest(unittest.TestCase):
    def setUp(self) -> None:
        # probe sample -> session seconds: 30 kHz slope with a 0.0042 s offset, plus one jump to test interpolation
        self.ts = np.array([[0.0, 600.0042], [30_000 * 100.0, 700.0042], [30_000 * 200.0, 800.0042 + 0.001]])
        self.forward, self.reverse = rm.sync_maps(self.ts)

    def test_round_trip(self) -> None:
        samples = np.array([0.0, 12_345.0, 3_000_000.0, 5_000_000.0])
        back = self.reverse(self.forward(samples))
        np.testing.assert_allclose(back, samples, atol=1e-6)

    def test_session_to_probe_seconds_uses_sync_not_identity(self) -> None:
        session = np.array([650.0042])          # 50 s after the first sync point on the session clock
        probe_samples = self.reverse(session)
        np.testing.assert_allclose(probe_samples, [30_000 * 50.0], atol=1e-6)
        # without conversion the same spike would be read 600 s too early
        self.assertGreater(abs(session[0] - probe_samples[0] / rm.FS), 500.0)

    def test_chunk_and_local_index(self) -> None:
        g = np.array([0, 29_999, 30_000, 30_000 * 750 + 5], dtype=np.int64)
        np.testing.assert_array_equal(rm.chunk_of(g), [0, 0, 1, 750])


class EdgeTrimTest(unittest.TestCase):
    def test_scored_interval_is_50_ms_to_950_ms(self) -> None:
        local = np.array([0, rm.TRIM - 1, rm.TRIM, rm.FS_INT - rm.TRIM - 1, rm.FS_INT - rm.TRIM, rm.FS_INT - 1])
        np.testing.assert_array_equal(rm.scored_mask(local), [False, False, True, True, False, False])

    def test_shift_stays_scored_and_keeps_count(self) -> None:
        k = 720
        g = np.array([k * rm.FS_INT + rm.TRIM, k * rm.FS_INT + rm.FS_INT - rm.TRIM - 1, k * rm.FS_INT + 10_000])
        sh = rm.shift_reference(g, 1119)
        self.assertTrue(np.all(rm.chunk_of(sh) == k))
        self.assertTrue(np.all(rm.scored_mask(sh - k * rm.FS_INT)))
        self.assertEqual(np.unique(sh).size, g.size)


class ExtrasAccountingTest(unittest.TestCase):
    def test_extras_and_dropped_are_counted_by_key(self) -> None:
        glob_key = np.array([10, 20, 30, 40], dtype=np.int64)
        var_key = np.array([10, 25, 30, 50, 60], dtype=np.int64)     # 25, 50, 60 extra; 20, 40 dropped
        var_match = np.array([True, True, False, True, False])
        glob_match = np.array([True, True, True, False])
        var_chance = np.array([0.0, 0.0, 0.0, 1.0 / 3, 0.0])
        var_amp = np.array([5.0, 4.0, 6.0, 8.0, 3.0])
        glob_amp = np.array([5.0, 9.0, 6.0, 7.0])
        out = rm.extras_accounting(var_key, glob_key, var_match, glob_match, var_chance, var_amp, glob_amp)
        self.assertEqual(out["n_extra"], 3)
        self.assertEqual(out["n_extra_matched"], 2)                  # 25 and 50 matched; 60 did not
        self.assertAlmostEqual(out["n_extra_chance_sum"], 1.0 / 3)
        self.assertEqual(out["extra_median_sigma"], 4.0)             # median of 4, 8, 3 -> 4
        self.assertEqual(out["n_dropped"], 2)
        self.assertEqual(out["n_dropped_matched"], 1)               # 20 matched in global, 40 not
        self.assertEqual(out["dropped_median_sigma"], 8.0)           # median of 9 and 7

    def test_identical_sets_have_no_extras(self) -> None:
        k = np.array([1, 2, 3], dtype=np.int64)
        m = np.array([True, False, True])
        out = rm.extras_accounting(k, k, m, m, np.zeros(3), np.ones(3), np.ones(3))
        self.assertEqual((out["n_extra"], out["n_dropped"]), (0, 0))


class DuplicateCountingTest(unittest.TestCase):
    def setUp(self) -> None:
        # sites 0 and 1 are 20 um apart vertically; site 2 is 200 um away
        self.xyz = np.array([[0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 200.0, 0.0]])
        self.win = int(round(rm.DUP_MS * rm.FS / 1000.0))         # 15 samples

    def test_two_detections_within_half_ms_and_150_um(self) -> None:
        ref_g = np.array([1000], dtype=np.int64)
        ref_ch = np.array([0])
        det_g = np.array([1005, 1010], dtype=np.int64)            # both within 0.5 ms
        det_ch = np.array([0, 1])
        self.assertEqual(rm.near_detection_counts(ref_g, ref_ch, det_g, det_ch, self.xyz, self.win, 150.0)[0], 2)
        self.assertEqual(rm.dup_counts_fraction(np.array([2])), 1.0)

    def test_detection_outside_time_or_distance_is_not_counted(self) -> None:
        ref_g = np.array([1000], dtype=np.int64)
        ref_ch = np.array([0])
        # one at 0.6 ms (outside), one 200 um away (outside), one inside
        det_g = np.array([1000 + 18, 1000, 1000 + 2], dtype=np.int64)
        det_ch = np.array([0, 2, 1])
        counts = rm.near_detection_counts(ref_g, ref_ch, det_g, det_ch, self.xyz, self.win, 150.0)
        self.assertEqual(counts[0], 1)                             # only the 20 um neighbour 2 samples away
        self.assertEqual(rm.dup_counts_fraction(np.array([1, 1])), 0.0)

    def test_empty_inputs(self) -> None:
        empty = np.empty(0, dtype=np.int64)
        self.assertEqual(rm.near_detection_counts(empty, empty, empty, empty, self.xyz, self.win, 150.0).size, 0)


class LockedSplitRefusalTest(unittest.TestCase):
    def _manifest(self, extra_split: str | None = None) -> dict:
        rows = [{"pid": "cal-1", "split": splits.CALIBRATION}, {"pid": "val-1", "split": splits.VALIDATION},
                {"pid": "lock-1", "split": splits.LOCKED}]
        sel = {"calibration": ["cal-1"], "validation": ["val-1"]}
        if extra_split is not None:
            sel["validation"] = ["lock-1"]
        return {"insertions": rows, "fetch_selection": sel}

    def test_calibration_and_validation_are_selected(self) -> None:
        got = [r["pid"] for r in rm.select_insertions(self._manifest())]
        self.assertEqual(got, ["cal-1", "val-1"])

    def test_locked_pid_in_selection_is_refused(self) -> None:
        with self.assertRaises(LockedInsertionError):
            rm.select_insertions(self._manifest(extra_split="locked"))

    def test_unknown_pid_is_refused(self) -> None:
        m = self._manifest()
        m["fetch_selection"]["calibration"] = ["not-in-manifest"]
        with self.assertRaises(LockedInsertionError):
            rm.select_insertions(m)


class ChoiceAndClockRuleTest(unittest.TestCase):
    def test_radius_choice_uses_max_and_breaks_ties_to_smaller(self) -> None:
        f1 = {rm.variant_name(r): 0.5 for r in rm.RADII_UM}
        f1["global"] = 0.9                                         # global is never a candidate
        self.assertEqual(rm.choose_radius(f1), "nms50")            # tie -> smaller radius
        f1["nms150"] = 0.6
        self.assertEqual(rm.choose_radius(f1), "nms150")

    def test_alignment_peak_near_zero_is_aligned(self) -> None:
        rng = np.random.default_rng(1)
        ref = np.sort(rng.uniform(600, 610, 4000))
        det = ref[::2] + 0.0002                                    # detections 0.2 ms after half the spikes
        out = rm.alignment_check(det, ref, det * 0.0 + 0.0)
        self.assertTrue(out["aligned"])
        self.assertLessEqual(abs(out["peak_lag_ms"]), 0.6)

    def test_alignment_shifted_by_a_constant_is_not_aligned(self) -> None:
        rng = np.random.default_rng(2)
        ref = np.sort(rng.uniform(600, 610, 4000))
        det = ref[::2] - 0.5                                       # 500 ms off: nothing within +-20 ms
        out = rm.alignment_check(det, ref, det)
        self.assertFalse(out["aligned"])


class SamplingModuleTest(unittest.TestCase):
    def test_same_block_activity_excludes_self_and_other_blocks(self) -> None:
        all_g = np.array([100, 105, 300, 110], dtype=np.int64)
        all_blk = np.array([0, 0, 0, 1], dtype=np.int64)          # 110 is on block 1
        counts = rm.count_same_block_within(all_g[:2], all_blk[:2], all_g, all_blk, 15, exclude_self=True)
        np.testing.assert_array_equal(counts, [1, 1])              # 100 sees 105 only; 105 sees 100 only


if __name__ == "__main__":
    unittest.main()
