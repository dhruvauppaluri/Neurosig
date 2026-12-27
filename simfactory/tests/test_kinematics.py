"""Tests for simfactory.kinematics (planted-signal and null toy data) and the HTTP range reader in calibrate.nlb."""

from __future__ import annotations

import io
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from simfactory import kinematics as kin
from simfactory.calibrate.nlb import BudgetExceededError, HttpRangeFile, RangeError

BIN_S = 0.05


def _smooth_signal(n: int, rng: np.random.Generator, width_bins: int = 8) -> np.ndarray:
    kernel = np.exp(-0.5 * (np.arange(-3 * width_bins, 3 * width_bins + 1) / width_bins) ** 2)
    x = np.convolve(rng.standard_normal(n + 6 * width_bins), kernel, mode="valid")[:n]
    return (x - x.mean()) / x.std()


def _poisson_spikes(rate_hz: np.ndarray, bin_s: float, rng: np.random.Generator) -> np.ndarray:
    """Spike times from a piecewise-constant rate (one value per bin)."""
    counts = rng.poisson(rate_hz * bin_s)
    bins = np.repeat(np.arange(rate_hz.size), counts)
    return (bins + rng.uniform(0.0, 1.0, bins.size)) * bin_s


class LagProfileTest(unittest.TestCase):
    def test_neural_leads_gives_positive_lag(self) -> None:
        rng = np.random.default_rng(1)
        n = 6000
        g = _smooth_signal(n, rng)
        counts = np.stack([5.0 + 2.0 * g + 0.3 * rng.standard_normal(n) for _ in range(20)], axis=1)
        velocity = np.roll(g, 4)[:, None] * 1.0      # velocity(t) = g(t - 4 bins): neural activity leads by 4 bins
        velocity[:4] = 0.0
        prof = kin.movement_lag_profile(counts, velocity, BIN_S, max_lag_s=0.4)
        self.assertAlmostEqual(prof["best_lag_s"], 4 * BIN_S, places=9)
        self.assertGreater(prof["best_r2"], 0.8)

    def test_velocity_leads_gives_negative_lag(self) -> None:
        rng = np.random.default_rng(2)
        n = 6000
        g = _smooth_signal(n, rng)
        counts = np.stack([5.0 + 2.0 * g + 0.3 * rng.standard_normal(n) for _ in range(20)], axis=1)
        velocity = np.roll(g, -3)                    # velocity(t) = g(t + 3): velocity leads neural activity
        velocity[-3:] = 0.0
        prof = kin.movement_lag_profile(counts, velocity, BIN_S, max_lag_s=0.4)
        self.assertLess(prof["best_lag_s"], 0.0)
        self.assertAlmostEqual(prof["best_lag_s"], -3 * BIN_S, places=9)

    def test_null_r2_near_zero(self) -> None:
        rng = np.random.default_rng(3)
        counts = rng.poisson(4.0, size=(4000, 30)).astype(float)
        velocity = rng.standard_normal((4000, 2))
        prof = kin.movement_lag_profile(counts, velocity, BIN_S, max_lag_s=0.2)
        self.assertLess(np.max(np.abs(prof["r2"])), 0.02)

    def test_mismatched_lengths_rejected(self) -> None:
        with self.assertRaises(ValueError):
            kin.movement_lag_profile(np.zeros((10, 3)), np.zeros(11), BIN_S)


class DecodeVelocityTest(unittest.TestCase):
    def test_planted_signal_beats_shift_null(self) -> None:
        rng = np.random.default_rng(4)
        n = 4000
        v = np.stack([_smooth_signal(n, rng), _smooth_signal(n, rng)], axis=1)
        # first 8 units carry velocity x, last 8 carry velocity y (a single shared sum could not separate them)
        counts = 3.0 + np.concatenate([np.repeat(v[:, :1], 8, axis=1), np.repeat(v[:, 1:], 8, axis=1)], axis=1)
        counts = counts + rng.standard_normal((n, 16))
        res = kin.decode_velocity(counts, v, BIN_S, lags=[0.0, 0.05], n_shifts=20, seed=5)
        self.assertTrue(res["available"])
        self.assertGreater(res["r2"], 0.7)
        self.assertGreater(res["r2"], res["null_r2_p95"])
        self.assertAlmostEqual(res["p_value"], 1.0 / 21.0)
        self.assertEqual(res["n_shifts"], 20)

    def test_null_decoding_is_near_zero_and_not_significant(self) -> None:
        rng = np.random.default_rng(6)
        counts = rng.poisson(3.0, size=(3000, 20)).astype(float)
        v = rng.standard_normal(3000)
        res = kin.decode_velocity(counts, v, BIN_S, lags=[-0.05, 0.0, 0.05], n_shifts=20, seed=7)
        # cross-validated ridge on pure noise has a small negative bias (about -features / training rows, here -0.025)
        self.assertLess(res["r2"], 0.01)
        self.assertGreater(res["r2"], -0.06)
        self.assertGreater(res["p_value"], 0.05)

    def test_fewer_than_twenty_shifts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            kin.decode_velocity(np.zeros((500, 3)), np.zeros(500), BIN_S, lags=[0.0], n_shifts=19)

    def test_peak_gain_is_one_for_perfect_prediction(self) -> None:
        rng = np.random.default_rng(8)
        n = 3000
        v = _smooth_signal(n, rng)
        counts = np.stack([10.0 * v + 0.01 * rng.standard_normal(n) for _ in range(6)], axis=1)
        res = kin.decode_velocity(counts, v, BIN_S, lags=[0.0], n_shifts=20, seed=9)
        self.assertGreater(res["r2"], 0.95)
        self.assertAlmostEqual(res["peak_velocity_gain"], 1.0, delta=0.1)


class BenjaminiHochbergTest(unittest.TestCase):
    def test_known_example(self) -> None:
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.2, np.nan])
        mask = kin.benjamini_hochberg(p, alpha=0.05)
        # five finite p-values; thresholds alpha*k/5 = 0.01, 0.02, 0.03, 0.04, 0.05; the largest k with p_(k) <= it is 2
        np.testing.assert_array_equal(mask, [True, True, False, False, False, False])

    def test_empty_and_all_nan(self) -> None:
        self.assertFalse(kin.benjamini_hochberg(np.array([np.nan, np.nan])).any())
        self.assertEqual(kin.benjamini_hochberg(np.zeros(0)).size, 0)


class EpochModulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(10)
        n_trials, n_units = 64, 40                       # 64 = 8 directions x 8: balanced, zero-mean cosines
        cls.n_units = n_units
        on = np.arange(n_trials) * 3.0 + 1.0
        go = on + 0.6
        mv = go + rng.uniform(0.25, 0.4, n_trials)
        end = mv + 0.6
        cls.dir_rad = rng.permutation(np.arange(n_trials) % 8) * (2.0 * np.pi / 8.0)
        prep_planted = np.arange(n_units) < 8              # 8 units: +25 Hz during preparation
        move_planted = (np.arange(n_units) >= 8) & (np.arange(n_units) < 14)   # 6 units: +40 Hz around movement
        tuned = np.arange(n_units) < 10                    # direction tuning in both epochs for 10 units
        times, ids = [], []
        grid = np.arange(0.0, end[-1] + 1.0, BIN_S)
        for k in range(n_units):
            base = 20.0 * np.ones(grid.size)     # 20 Hz baseline keeps the +/-15 Hz tuning above zero (no clipping)
            rate = base.copy()
            for i in range(n_trials):
                pre = (grid >= on[i]) & (grid < go[i])
                post = (grid >= mv[i] - 0.1) & (grid < mv[i] + 0.2)
                if prep_planted[k]:
                    rate[pre] += 25.0
                if move_planted[k]:
                    rate[post] += 40.0
                if tuned[k]:
                    rate[pre] += 15.0 * np.cos(cls.dir_rad[i] - 0.5 * k)
                    rate[post] += 20.0 * np.cos(cls.dir_rad[i] - 0.5 * k)
            rate = np.clip(rate, 0.0, None)
            spikes = _poisson_spikes(rate, BIN_S, rng)
            times.append(spikes)
            ids.append(np.full(spikes.size, k))
        cls.times = np.concatenate(times)
        cls.ids = np.concatenate(ids)
        cls.prep_planted = prep_planted
        cls.move_planted = move_planted
        cls.trials = {"target_on_s": on, "go_cue_s": go, "move_onset_s": mv}
        cls.trials_dir = {**cls.trials, "direction_rad": cls.dir_rad}

    def test_planted_units_found_and_controls_mostly_clean(self) -> None:
        res = kin.epoch_modulation(self.times, self.ids, self.n_units, self.trials, seed=11, permutations=1000)
        self.assertTrue(res["available"])
        self.assertAlmostEqual(res["frac_prep_modulated"], 8 / 40, places=6)
        self.assertAlmostEqual(res["frac_move_modulated"], 6 / 40, places=6)   # units 8..13 are planted
        self.assertEqual(res["n_trials"]["prep"], 64)
        self.assertGreater(res["mean_rate_hz"]["prep"], res["mean_rate_hz"]["baseline"])

    def test_direction_tuning_correlates_across_epochs(self) -> None:
        res = kin.epoch_modulation(self.times, self.ids, self.n_units, self.trials_dir, seed=11, permutations=200)
        self.assertGreater(res["prep_move_tuning_corr"], 0.5)
        self.assertEqual(res["tuning_sectors"], kin.N_DIRECTIONS)

    def test_no_direction_gives_nan_correlation(self) -> None:
        res = kin.epoch_modulation(self.times, self.ids, self.n_units, self.trials, seed=11, permutations=200)
        self.assertTrue(np.isnan(res["prep_move_tuning_corr"]))

    def test_pure_null_units_give_no_discoveries(self) -> None:
        rng = np.random.default_rng(12)
        grid_t = np.arange(0.0, 200.0, BIN_S)
        spikes_by_unit = [_poisson_spikes(np.full(grid_t.size, 6.0), BIN_S, rng) for _ in range(30)]
        times = np.concatenate(spikes_by_unit)
        ids = np.concatenate([np.full(s.size, k) for k, s in enumerate(spikes_by_unit)])
        on = np.arange(50) * 3.5 + 1.0
        trials = {"target_on_s": on, "go_cue_s": on + 0.6, "move_onset_s": on + 1.0 + rng.uniform(0, 0.3, 50)}
        res = kin.epoch_modulation(times, ids, 30, trials, seed=13, permutations=1000)
        self.assertEqual(res["n_prep_modulated"], 0)
        self.assertEqual(res["n_move_modulated"], 0)

    def test_missing_events_reported(self) -> None:
        res = kin.epoch_modulation(np.zeros(0), np.zeros(0, dtype=int), 3, {})
        self.assertFalse(res["available"])


class WindowCountsTest(unittest.TestCase):
    def test_matches_brute_force(self) -> None:
        rng = np.random.default_rng(14)
        t = rng.uniform(0, 50, 2000)
        u = rng.integers(0, 6, 2000)
        starts = rng.uniform(-1, 49, 40)
        stops = starts + rng.uniform(0, 3, 40)
        got = kin.window_counts(t, u, 6, starts, stops)
        want = np.zeros((40, 6))
        for w in range(40):
            for k in range(6):
                want[w, k] = np.sum((u == k) & (t >= starts[w]) & (t < stops[w]))
        np.testing.assert_array_equal(got, want)

    def test_bin_counts_total(self) -> None:
        t = np.array([0.0, 0.049, 0.05, 1.2, 9.99, 10.0])
        u = np.array([0, 0, 1, 1, 0, 1])
        c = kin.bin_counts(t, u, 2, 10.0, 0.05)
        self.assertEqual(c.shape, (200, 2))
        self.assertEqual(c.sum(), 5)                  # the spike at exactly 10.0 is outside [0, 10)


class DimensionalityTest(unittest.TestCase):
    def test_independent_units_are_high_dimensional_and_shared_mode_is_low(self) -> None:
        rng = np.random.default_rng(15)
        n_units = 40
        indep = 10.0 + rng.standard_normal((8, 50, n_units)) * 5.0
        pr_indep = kin.population_dimensionality(indep)["participation_ratio"]
        shared = 10.0 + np.sin(np.linspace(0, 6, 50))[None, :, None] * np.ones((8, 1, n_units)) * 5.0
        shared = shared * np.linspace(0.5, 1.5, 8)[:, None, None]
        pr_shared = kin.population_dimensionality(shared)["participation_ratio"]
        self.assertGreater(pr_indep, 20.0)
        self.assertLess(pr_shared, 3.0)

    def test_bad_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            kin.population_dimensionality(np.zeros((4, 5)))

    def test_condition_psth_shape_and_rate(self) -> None:
        events = np.array([1.0, 2.0, 3.0, 4.0])
        labels = np.array([0, 0, 1, 1])
        times = np.concatenate([np.full(10, 1.1), np.full(10, 3.1)])
        ids = np.zeros(20, dtype=int)
        psth = kin.condition_psth(times, ids, 1, events, labels, (-0.5, 0.5), 0.25)
        self.assertEqual(psth.shape, (2, 4, 1))
        # 10 spikes at +0.1 s after the first event of each label, in bin [0, 0.25): one trial of two has them,
        # so the trial-averaged rate is 10 / 0.25 / 2 = 20 Hz; all other bins are empty.
        self.assertAlmostEqual(psth[0, 2, 0], 20.0)
        self.assertAlmostEqual(psth[1, 2, 0], 20.0)
        self.assertEqual(float(np.sum(psth[:, [0, 1, 3], 0])), 0.0)


class SubsampleTest(unittest.TestCase):
    def test_deterministic_and_reindexed(self) -> None:
        t = np.arange(100, dtype=float)
        u = np.arange(100) % 10
        a = kin.subsample_units(t, u, 10, 4, seed=3)
        b = kin.subsample_units(t, u, 10, 4, seed=3)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2], 4)
        self.assertTrue(np.all((a[1] >= 0) & (a[1] < 4)))


class _RangeHandler(BaseHTTPRequestHandler):
    payload: bytes = b""
    honour_range: bool = True

    def log_message(self, *args: object) -> None:  # keep test output quiet
        return

    def do_HEAD(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        rng = self.headers.get("Range")
        if rng and self.honour_range:
            lo, hi = rng.split("=", 1)[1].split("-")
            start, stop = int(lo), min(int(hi), len(self.payload) - 1)
            body = self.payload[start:stop + 1]
            self.send_response(206)
        else:
            body = self.payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class HttpRangeFileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = np.random.default_rng(16).integers(0, 256, 3_500_000, dtype=np.uint8).tobytes()
        handler = type("Handler", (_RangeHandler,), {"payload": cls.payload, "honour_range": True})
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/blob.bin"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.h5_path = Path(cls.tmp.name) / "small.h5"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def test_reads_match_local_bytes_across_seeks(self) -> None:
        r = HttpRangeFile(self.url, block_bytes=64 * 1024, budget_bytes=10_000_000)
        self.assertEqual(r.size, len(self.payload))
        r.seek(1_000_000)
        got = r.read(300_000)
        self.assertEqual(got, self.payload[1_000_000:1_300_000])
        r.seek(-1000, io.SEEK_END)
        self.assertEqual(r.read(), self.payload[-1000:])
        self.assertEqual(r.tell(), len(self.payload))
        self.assertEqual(r.read(10), b"")
        r.close()

    def test_block_cache_and_byte_accounting(self) -> None:
        r = HttpRangeFile(self.url, block_bytes=64 * 1024, budget_bytes=10_000_000)
        r.seek(0)
        r.read(10)
        r.seek(5)
        r.read(10)
        self.assertEqual(r.n_requests, 1)
        self.assertEqual(r.bytes_fetched, 64 * 1024)
        self.assertEqual(r.ranges[0], (0, 64 * 1024 - 1))
        r.close()

    def test_budget_is_enforced(self) -> None:
        r = HttpRangeFile(self.url, block_bytes=64 * 1024, budget_bytes=100 * 1024)
        r.read(64 * 1024)
        with self.assertRaises(BudgetExceededError):
            r.read(200 * 1024)
        r.close()

    def test_server_ignoring_range_is_refused(self) -> None:
        handler = type("NoRange", (_RangeHandler,), {"payload": self.payload[:200_000], "honour_range": False})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/x"
            r = HttpRangeFile(url, block_bytes=64 * 1024, budget_bytes=10_000_000)
            with self.assertRaises(RangeError):
                r.read(10)
        finally:
            server.shutdown()
            server.server_close()

    def test_h5py_reads_through_range_file(self) -> None:
        try:
            import h5py
        except ImportError:
            self.skipTest("h5py not installed")
        values = np.arange(200_000, dtype=np.float64)
        with h5py.File(self.h5_path, "w") as f:
            f.create_dataset("units/spike_times", data=values)
        blob = self.h5_path.read_bytes()
        handler = type("H5", (_RangeHandler,), {"payload": blob, "honour_range": True})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/small.h5"
            r = HttpRangeFile(url, block_bytes=16 * 1024, budget_bytes=10_000_000)
            with h5py.File(r, "r") as f:
                got = f["units/spike_times"][1000:1010]
            np.testing.assert_array_equal(got, values[1000:1010])
            self.assertLess(r.bytes_fetched, len(blob))
            r.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
