"""Tests for simfactory.stats and simfactory.evaluate on synthetic arrays only.

No simulator, no other agent's modules: every trace, spike train and behaviour series is built here from a fixed
numpy generator, so the tests are deterministic.
"""

from __future__ import annotations

import unittest

import numpy as np

from simfactory import evaluate as ev
from simfactory import stats as st
from simfactory.contracts import Behavior, StateSeries

FS = 30_000.0


def linear_xyz(n_ch: int, pitch_um: float = 20.0) -> np.ndarray:
    """Linear probe: sites at x = z = 0, depth y increasing with channel index."""
    return np.c_[np.zeros(n_ch), np.arange(n_ch) * pitch_um, np.zeros(n_ch)]


def _trough(amp_uv: float, sigma_ms: float = 0.15) -> np.ndarray:
    tt = np.arange(-45, 46)
    sigma = sigma_ms * FS / 1000.0
    return -amp_uv * np.exp(-tt ** 2 / (2 * sigma ** 2))


def plant_spikes(x: np.ndarray, samples: np.ndarray, channels: np.ndarray, amp_uv: float = 40.0,
                 spread: int = 2, decay: float = 0.6) -> None:
    """Add a trough on the closest channel and a decayed copy on neighbours. In place."""
    wave = _trough(amp_uv)
    n_ch = x.shape[1]
    for s, c in zip(samples, channels):
        for k in range(-spread, spread + 1):
            cc = int(c) + k
            if 0 <= cc < n_ch:
                x[s - 45:s + 46, cc] += (decay ** abs(k)) * wave


def _amp_pattern_session(neuron_y: np.ndarray, n_ch: int = 32, noise_uv: float = 3.0, offsets_uv: float = 30.0,
                         seed: int = 51):
    """One event every 0.1 s. Event k comes from a neuron at (30 um, neuron_y[k], 0) on a linear probe."""
    rng = np.random.default_rng(seed)
    n_events = neuron_y.size
    xyz = linear_xyz(n_ch)
    duration = int((n_events + 2) * 0.1 * FS)
    x = rng.normal(0.0, noise_uv, size=(duration, n_ch)) + rng.normal(0.0, offsets_uv, size=n_ch)
    samples = np.arange(n_events) * int(0.1 * FS) + int(0.1 * FS)
    for s, y in zip(samples, neuron_y):
        dist = np.sqrt(30.0 ** 2 + (xyz[:, 1] - y) ** 2)
        amp = 60.0 / (dist + 30.0) * 30.0
        x[s - 45:s + 46] += np.outer(_trough(1.0), amp)
    neuron_xyz = np.c_[np.full(n_events, 30.0), neuron_y, np.zeros(n_events)]
    closest = np.argmin(np.abs(xyz[None, :, 1] - neuron_y[:, None]), axis=1).astype(np.int64)
    return x, xyz, samples.astype(np.int64), closest, neuron_xyz


def _detections(samples: np.ndarray, channels: np.ndarray) -> ev.Detections:
    samples = np.asarray(samples, dtype=np.int64)
    return ev.Detections(sample=samples, channel=np.asarray(channels, dtype=np.int32),
                         score_sigma=np.full(samples.size, 6.0), detector="test", note="")


class TestUnitStatistics(unittest.TestCase):
    def test_poisson_units_have_cv_and_fano_near_one(self) -> None:
        rng = np.random.default_rng(11)
        duration = 400.0
        times = np.sort(rng.uniform(0, duration, rng.poisson(15.0 * duration)))
        stats = st.unit_statistics(times, np.zeros(times.size, dtype=int), 1, duration)
        self.assertAlmostEqual(float(stats["isi_cv"][0]), 1.0, delta=0.05)
        self.assertAlmostEqual(float(stats["isi_lv"][0]), 1.0, delta=0.05)
        self.assertAlmostEqual(float(stats["fano_1s"][0]), 1.0, delta=0.1)
        self.assertAlmostEqual(float(stats["fano_100ms"][0]), 1.0, delta=0.1)
        self.assertAlmostEqual(float(stats["rate_hz"][0]), 15.0, delta=0.5)

    def test_regular_train_has_cv_near_zero(self) -> None:
        times = np.arange(0.0, 100.0, 0.05)
        stats = st.unit_statistics(times, np.zeros(times.size, dtype=int), 1, 100.0)
        self.assertLess(float(stats["isi_cv"][0]), 1e-6)
        self.assertLess(float(stats["isi_lv"][0]), 1e-6)
        self.assertLess(float(stats["fano_100ms"][0]), 0.1)

    def test_burst_and_refractory_fractions(self) -> None:
        # ISIs: nine of 5 ms (burst), then ten of 0.5 s
        times = np.concatenate([np.arange(10) * 0.005, 1.0 + np.arange(10) * 0.5])
        stats = st.unit_statistics(times, np.zeros(times.size, dtype=int), 1, 10.0)
        self.assertAlmostEqual(float(stats["burst_fraction"][0]), 9 / 19, places=9)
        self.assertEqual(float(stats["refractory_violation_fraction"][0]), 0.0)

    def test_nan_below_twenty_spikes_but_rate_defined(self) -> None:
        times = np.concatenate([np.linspace(0.1, 9.9, 19), np.linspace(0.05, 9.95, 25)])
        ids = np.concatenate([np.zeros(19, dtype=int), np.ones(25, dtype=int)])
        stats = st.unit_statistics(times, ids, 2, 10.0)
        self.assertTrue(np.isnan(stats["isi_cv"][0]))
        self.assertTrue(np.isnan(stats["fano_1s"][0]))
        self.assertTrue(np.isfinite(stats["isi_cv"][1]))
        self.assertAlmostEqual(float(stats["rate_hz"][0]), 1.9, places=9)

    def test_binned_counts_known_layout(self) -> None:
        times = np.array([0.05, 0.15, 0.16, 0.95, 1.5, -0.1])
        ids = np.array([0, 1, 1, 0, 0, 0])
        counts = st.binned_counts(times, ids, 2, 1.0, 0.1)
        self.assertEqual(counts.shape, (10, 2))
        self.assertEqual(counts[0, 0], 1)
        self.assertEqual(counts[1, 1], 2)
        self.assertEqual(counts[9, 0], 1)
        self.assertEqual(counts.sum(), 4)  # 1.5 s and -0.1 s are outside the window


class TestPopulationStatistics(unittest.TestCase):
    def test_shared_drive_raises_correlation_and_lowers_participation(self) -> None:
        rng = np.random.default_rng(5)
        bins, units, bin_s = 4000, 20, 0.05
        rate = 20.0
        indep = rng.poisson(rate * bin_s, size=(bins, units))
        drive = rng.gamma(4.0, 0.25, size=(bins, 1))  # slow shared gain with mean 1
        shared = rng.poisson(rate * bin_s * (0.2 + 0.8 * drive), size=(bins, units))
        a = st.population_statistics(indep, bin_s)
        b = st.population_statistics(shared, bin_s)
        self.assertLess(abs(a["pairwise_correlation_median"]), 0.05)
        self.assertGreater(b["pairwise_correlation_median"], 0.1)
        self.assertGreater(a["participation_ratio_fraction"], b["participation_ratio_fraction"])
        self.assertGreater(a["participation_ratio"], 10.0)

    def test_pair_subsample_is_capped_and_deterministic(self) -> None:
        rng = np.random.default_rng(2)
        counts = rng.poisson(1.0, size=(2000, 240))  # 28680 pairs, all active at 20 Hz
        first = st.population_statistics(counts, 0.05)["pairwise_correlations"]
        second = st.population_statistics(counts, 0.05)["pairwise_correlations"]
        self.assertEqual(first.size, st.MAX_PAIRS)
        np.testing.assert_array_equal(first, second)


class TestCompareSamples(unittest.TestCase):
    def test_wasserstein_and_ks_on_known_shift(self) -> None:
        a = np.linspace(0.0, 10.0, 201)
        self.assertAlmostEqual(st.wasserstein(a, a + 3.0), 3.0, places=9)
        stat_same, p_same = st.ks(a, a)
        self.assertEqual(stat_same, 0.0)
        self.assertAlmostEqual(p_same, 1.0, places=9)
        stat_shift, _ = st.ks(a, a + 100.0)
        self.assertAlmostEqual(stat_shift, 1.0, places=9)

    def test_compare_reports_nan_safe_iqr_ratio(self) -> None:
        real = np.linspace(0.0, 10.0, 101)
        synth = np.concatenate([real + 2.0, [np.nan, np.inf]])
        out = st.compare_samples(synth, real)
        self.assertTrue(out["available"])
        self.assertEqual(out["n_synth"], 101)
        self.assertAlmostEqual(out["wasserstein"], 2.0, places=6)
        self.assertAlmostEqual(out["wasserstein_over_real_iqr"], 2.0 / 5.0, places=6)
        self.assertIn("ks_p_descriptive", out)

    def test_compare_unavailable_below_five_values(self) -> None:
        out = st.compare_samples(np.array([1.0, 2.0, 3.0]), np.arange(20.0))
        self.assertFalse(out["available"])
        self.assertIn("reason", out)


class TestTraceStatistics(unittest.TestCase):
    def test_noise_level_dead_channels_and_distance_correlation(self) -> None:
        rng = np.random.default_rng(9)
        n_ch = 8
        x = rng.normal(0.0, 6.0, size=(15_000, n_ch))
        common = rng.normal(0.0, 6.0, size=(15_000, 1))
        x[:, :4] = x[:, :4] * 0.5 + common * 0.87  # first four channels share a component
        x[:, 7] = 0.0                              # dead channel
        out = st.trace_statistics(x, FS, linear_xyz(n_ch, pitch_um=20.0))
        self.assertEqual(out["dead_mask"].tolist(), [False] * 7 + [True])
        self.assertAlmostEqual(out["dead_fraction"], 1 / 8)
        self.assertTrue(np.all(np.abs(out["noise_mad_uv"][:7] - 6.0) < 1.0))
        rows = out["channel_correlation_by_distance"]
        close = [r for r in rows if r["lo_um"] == 0.0 and r["hi_um"] == 20.0][0]
        far = [r for r in rows if r["lo_um"] == 100.0 and r["hi_um"] == 150.0][0]
        self.assertGreater(close["median_corr"], 0.2)
        self.assertLess(abs(far["median_corr"]), 0.1)
        self.assertEqual(out["psd_band_uv2_per_hz"].size, 8)

    def test_modulation_index_recovers_planted_correlation(self) -> None:
        rng = np.random.default_rng(4)
        behaviour = rng.normal(size=600)
        counts = np.c_[behaviour * 2 + rng.normal(size=600), rng.normal(size=600)]
        r = st.modulation_index(counts, behaviour)
        self.assertGreater(r[0], 0.7)
        self.assertLess(abs(r[1]), 0.15)

    def test_modulation_index_lag(self) -> None:
        rng = np.random.default_rng(6)
        behaviour = rng.normal(size=400)
        lagged = np.roll(behaviour, 3)  # counts follow behaviour by 3 bins
        r = st.modulation_index(lagged[:, None], behaviour, max_lag_bins=5)
        self.assertGreater(r[0], 0.99)


class TestMatching(unittest.TestCase):
    def setUp(self) -> None:
        self.xyz = linear_xyz(32)

    def test_one_to_one_and_false_positives_and_misses(self) -> None:
        truth = np.array([1000, 2000, 3000])
        truth_ch = np.array([5, 5, 9])
        det = _detections([1003, 1004, 2001, 9000], [5, 5, 5, 3])
        m = ev.match_detections(det, truth, self.xyz[truth_ch], truth_ch, self.xyz, FS)
        self.assertEqual(int(np.count_nonzero(m.det_to_truth >= 0)), 2)
        matched = m.det_to_truth[m.det_to_truth >= 0]
        self.assertEqual(len(set(matched.tolist())), matched.size)  # no truth used twice
        self.assertEqual(m.truth_to_det[2], -1)                       # spike at 3000 missed
        self.assertEqual(m.det_to_truth[3], -1)                       # detection at 9000 is a false positive
        self.assertEqual(m.det_to_truth[0], 0)                        # closer candidate (|dt| = 3) wins
        self.assertEqual(m.det_to_truth[1], -1)

    def test_radius_and_tolerance(self) -> None:
        truth = np.array([1000])
        truth_ch = np.array([5])
        cases = ((_detections([1000], [11]), -1),   # 120 um from the neuron's site: outside 100 um
                 (_detections([1000], [9]), 0),     # 80 um: inside
                 (_detections([1040], [5]), -1))    # 1.33 ms: outside 0.5 ms
        for det, expected in cases:
            m = ev.match_detections(det, truth, self.xyz[truth_ch], truth_ch, self.xyz, FS)
            self.assertEqual(int(m.det_to_truth[0]), expected)

    def test_simultaneous_spikes_in_different_places_both_match(self) -> None:
        truth = np.array([1000, 1000])
        truth_ch = np.array([2, 20])
        m = ev.match_detections(_detections([1000, 1000], [2, 20]), truth, self.xyz[truth_ch], truth_ch, self.xyz, FS)
        np.testing.assert_array_equal(m.det_to_truth, [0, 1])
        # two detections on channel 20: the neuron on channel 2 is 360 um away and cannot match
        same_site = _detections([1000, 1000], [20, 20])
        m2 = ev.match_detections(same_site, truth, self.xyz[truth_ch], truth_ch, self.xyz, FS)
        self.assertEqual(int(np.count_nonzero(m2.det_to_truth >= 0)), 1)
        self.assertEqual(int(m2.truth_to_det[0]), -1)
        self.assertEqual(int(m2.truth_to_det[1]), 0)

    def test_metrics_chance_and_snr_bins(self) -> None:
        truth = np.arange(1, 41) * 3000
        truth_ch = np.full(40, 10)
        m = ev.match_detections(_detections(truth, truth_ch), truth, self.xyz[truth_ch], truth_ch, self.xyz, FS,
                                n_samples=200_000)
        r = ev.detection_metrics(m, truth_snr=np.linspace(2.0, 8.0, 40))
        self.assertEqual(r["reference"], "simulator ground truth")
        self.assertAlmostEqual(r["precision"], 1.0)
        self.assertAlmostEqual(r["recall"], 1.0)
        self.assertAlmostEqual(r["median_abs_timing_error_ms"], 0.0)
        self.assertLess(r["chance"]["recall_mean"], 0.2)
        self.assertEqual(r["recall_by_snr"]["[3,4)"]["recall"], 1.0)
        self.assertEqual(r["counts"]["missed"], 0)


class TestDetection(unittest.TestCase):
    def test_planted_spikes_recalled_by_real_detectors(self) -> None:
        rng = np.random.default_rng(21)
        n_ch = 32
        n = int(0.4 * FS)
        x = rng.normal(0.0, 3.0, size=(n, n_ch))
        samples = np.arange(3000, n - 3000, 3000)
        channels = rng.integers(0, n_ch, samples.size)
        plant_spikes(x, samples, channels)
        xyz = linear_xyz(n_ch)
        for name in ("real_v2", "real_v2_fixed"):
            det = ev.detect(x, xyz, FS, detector=name)
            r = ev.detection_metrics(ev.match_detections(det, samples, xyz[channels], channels, xyz, FS))
            self.assertGreater(r["recall"], 0.9, name)
            self.assertEqual(det.detector, name)

    def test_mearec_golden_notes_contract_rate(self) -> None:
        rng = np.random.default_rng(22)
        x = rng.normal(0.0, 3.0, size=(6000, 32))
        plant_spikes(x, np.array([2000, 4000]), np.array([3, 17]))
        self.assertIn("32 kHz", ev.detect(x, linear_xyz(32), 32_000.0, detector="mearec_golden").note)
        self.assertIn("off-contract", ev.detect(x, linear_xyz(32), 30_000.0, detector="mearec_golden").note)

    def test_real_detectors_reject_wrong_rate_and_unknown_name(self) -> None:
        x = np.random.default_rng(0).normal(0, 3, (100, 32))
        with self.assertRaises(ValueError):
            ev.detect(x, linear_xyz(32), 32_000.0, detector="real_v2")
        with self.assertRaises(ValueError):
            ev.detect(x, linear_xyz(32), 30_000.0, detector="real_v2_typo")

    def test_banked_64_channels_keep_coordinates_and_remove_duplicates(self) -> None:
        rng = np.random.default_rng(31)
        n_ch = 64
        x = rng.normal(0.0, 3.0, size=(int(0.3 * FS), n_ch))
        xyz = linear_xyz(n_ch)
        # isolated spikes on bank 0 (ch 5), bank 1 (ch 40), and one on the 31/32 bank boundary (both sides)
        plant_spikes(x, np.array([4000]), np.array([5]), spread=0)
        plant_spikes(x, np.array([8000]), np.array([40]), spread=0)
        plant_spikes(x, np.array([6000]), np.array([31]), spread=1, decay=1.0)
        det = ev.detect(x, xyz, FS, detector="real_v2")
        self.assertTrue(np.all((det.channel >= 0) & (det.channel < n_ch)))
        boundary = (det.sample > 5900) & (det.sample < 6100)
        # 4 sigma on white noise also fires by chance, so only the planted events' neighbourhoods are checked
        near = np.flatnonzero(np.abs(det.sample - 6000) <= 3)
        self.assertEqual(near.size, 1)                              # duplicate across banks removed
        self.assertIn(int(det.channel[near[0]]), (30, 31, 32))
        for s, c in ((4000, 5), (8000, 40)):
            hit = np.flatnonzero(np.abs(det.sample - s) <= 3)
            self.assertEqual(hit.size, 1)
            self.assertEqual(int(det.channel[hit[0]]), c)

    def test_dedupe_keeps_larger_score_within_window_and_radius(self) -> None:
        sample = np.array([1000, 1005, 1010, 1000])
        channel = np.array([3, 4, 40, 4])
        score = np.array([5.0, 7.0, 9.0, 6.0])
        bank = np.array([0, 1, 1, 1])
        keep = ev._dedupe_cross_bank(sample, channel, score, bank, linear_xyz(64), FS)
        # 0 (bank 0, ch 3) is suppressed by 1 (bank 1, ch 4, 20 um, 5 samples away, larger score)
        # 2 (ch 40) is 740 um from ch 3/4: outside the radius, so it survives
        # 3 is in bank 1 like 1 (same-bank pairs are never suppressed by this rule)
        self.assertEqual(keep.tolist(), [1, 2, 3])
        same_bank = ev._dedupe_cross_bank(sample, channel, score, np.zeros(4, dtype=int), linear_xyz(64), FS)
        self.assertEqual(same_bank.tolist(), [0, 1, 2, 3])

    def test_dead_channel_does_not_crash_any_detector(self) -> None:
        rng = np.random.default_rng(41)
        x = rng.normal(0.0, 3.0, size=(4000, 32))
        x[:, 9] = 0.0
        plant_spikes(x, np.array([2000]), np.array([4]))
        for name in ev.DETECTORS:
            fs = 32_000.0 if name == "mearec_golden" else FS
            det = ev.detect(x, linear_xyz(32), fs, detector=name)
            self.assertNotIn(9, det.channel.tolist())


class TestLocalization(unittest.TestCase):
    def test_baseline_removes_static_offsets_and_raw_does_not(self) -> None:
        x, xyz, samples, closest, _ = _amp_pattern_session(np.linspace(150, 450, 12), seed=51)
        clean = x.copy()
        rng = np.random.default_rng(7)
        offset = rng.normal(0.0, 30.0, size=x.shape[1])
        with_offset = clean + offset
        est_clean = ev.localize_events(clean, samples, closest, xyz, FS, "amplitude", baseline=True)
        est_offset = ev.localize_events(with_offset, samples, closest, xyz, FS, "amplitude", baseline=True)
        np.testing.assert_allclose(est_offset, est_clean, atol=1e-6)
        raw_offset = ev.localize_events(with_offset, samples, closest, xyz, FS, "amplitude", baseline=False)
        raw_clean = ev.localize_events(clean, samples, closest, xyz, FS, "amplitude", baseline=False)
        self.assertGreater(np.nanmedian(np.linalg.norm(raw_offset - raw_clean, axis=1)), 1.0)

    def test_real_events_beat_spike_free_null(self) -> None:
        y = np.linspace(150.0, 450.0, 60)
        x, xyz, samples, closest, neuron_xyz = _amp_pattern_session(y, seed=52)
        det = _detections(samples, closest)
        report = ev.localization_report(x, det, neuron_xyz, xyz, FS, ("amplitude", "peak_channel_position"),
                                        seed=3, max_events=60, truth_sample=samples,
                                        truth_xyz_all_um=neuron_xyz)
        self.assertEqual(report["claim"], "accuracy against simulator ground truth only")
        amp_on = report["methods"]["amplitude"]["baseline_on"]
        self.assertLess(amp_on["real"]["median_error_um"], amp_on["null"]["median_error_um"])
        self.assertGreater(amp_on["null"]["n_valid"], 30)
        self.assertLess(amp_on["real"]["median_error_um"], 60.0)
        self.assertIn("baseline_off", report["methods"]["amplitude"])
        self.assertEqual(report["n_null_dropped"], 0)
        self.assertEqual(report["n_null_used"], samples.size)
        self.assertTrue(np.isfinite(report["methods"]["peak_channel_position"]["real"]["median_error_um"]))

    def test_null_screening_drops_events_near_true_spikes(self) -> None:
        y = np.linspace(150.0, 450.0, 10)
        x, xyz, samples, closest, neuron_xyz = _amp_pattern_session(y, seed=53)
        det = _detections(samples, closest)
        extra = samples + int(0.02 * FS)  # a true spike sits 20 ms after every event
        report = ev.localization_report(x, det, neuron_xyz, xyz, FS, ("peak_channel_position",), max_events=10,
                                        truth_sample=np.concatenate([samples, extra]),
                                        truth_xyz_all_um=np.concatenate([neuron_xyz, neuron_xyz]))
        self.assertEqual(report["n_null_dropped"], 10)
        self.assertEqual(report["n_null_used"], 0)

    def test_drifting_neuron_grouped_by_neuron_ids(self) -> None:
        drift = np.linspace(300.0, 330.0, 60)  # slow 30 um drift along the probe
        x, xyz, samples, closest, neuron_xyz = _amp_pattern_session(drift, noise_uv=1.0, offsets_uv=0.0, seed=54)
        det = _detections(samples, closest)
        ids = np.zeros(samples.size, dtype=np.int64)
        by_id = ev.localization_report(x, det, neuron_xyz, xyz, FS, ("amplitude",), max_events=60,
                                       neuron_ids=ids)
        block = by_id["methods"]["amplitude"]["baseline_on"]["real"]
        self.assertEqual(by_id["neuron_grouping"], "neuron_ids")
        self.assertEqual(block["within_neuron_spread_um"]["n_neurons"], 1)
        raw = block["within_neuron_spread_um"]["median_um"]
        corrected = block["within_neuron_spread_drift_corrected_um"]["median_um"]
        self.assertGreater(raw, 3.0 * corrected)
        self.assertLess(corrected, 10.0)
        by_pos = ev.localization_report(x, det, neuron_xyz, xyz, FS, ("amplitude",), max_events=60)
        self.assertEqual(by_pos["neuron_grouping"], "truth_position")
        self.assertEqual(by_pos["methods"]["amplitude"]["baseline_on"]["real"]
                         ["within_neuron_spread_um"]["n_neurons"], 0)

    def test_engine_runs_for_beamform_block(self) -> None:
        x, xyz, samples, closest, _ = _amp_pattern_session(np.linspace(150, 450, 4), seed=55)
        out = ev.localize_events(x, samples, closest, xyz, FS, "beamform", baseline=True)
        self.assertEqual(out.shape, (4, 3))
        self.assertTrue(np.all(np.isfinite(out)))


def make_behavior(n_trials: int, seed: int, planted: bool) -> tuple[np.ndarray, np.ndarray, int, Behavior]:
    rng = np.random.default_rng(seed)
    n_units = 8
    spacing = 1.5
    start = 0.5 + np.arange(n_trials) * spacing
    stim_on = start + 0.2
    side = rng.choice([-1.0, 1.0], size=n_trials)
    first_move = stim_on + 0.4 + rng.uniform(0.0, 0.3, n_trials)
    choice = np.where(rng.random(n_trials) < 0.85, side, -side)
    duration = float(start[-1] + spacing)
    times, ids = [], []
    for u in range(n_units):
        n = rng.poisson(3.0 * duration)
        times.append(rng.uniform(0, duration, n))
        ids.append(np.full(n, u))
    if planted:
        for k in range(n_trials):
            n0 = rng.poisson((40.0 if side[k] > 0 else 5.0) * 0.3)
            times.append(stim_on[k] + rng.uniform(0, 0.3, n0))
            ids.append(np.zeros(n0, dtype=int))
            n1 = rng.poisson((40.0 if choice[k] > 0 else 5.0) * 0.1)
            times.append(first_move[k] - rng.uniform(0, 0.1, n1))
            ids.append(np.ones(n1, dtype=int))
    dt = 0.05
    n_bins = int(np.ceil(duration / dt))
    tt = np.arange(n_bins) * dt
    speed = np.convolve(rng.normal(size=n_bins), np.ones(20) / 20, mode="same")
    speed = (speed - speed.mean()) / speed.std()
    if planted:
        lagged = np.interp(tt - 0.1, tt, speed)
        for u in range(2, n_units):
            n = rng.poisson(np.clip(3.0 + 3.0 * lagged, 0.05, None) * dt)
            for b in np.flatnonzero(n):
                times.append(tt[b] + rng.uniform(0, dt, n[b]))
                ids.append(np.full(n[b], u))
    vel = np.gradient(speed) / dt
    vel = vel / np.std(vel)
    trials = {"start_s": start, "stim_on_s": stim_on, "go_cue_s": stim_on + 0.1, "first_move_s": first_move,
              "response_s": first_move + 0.05, "feedback_s": first_move + 0.1, "end_s": start + spacing,
              "side": side, "contrast": np.full(n_trials, 0.5), "choice": choice,
              "correct": (choice == side).astype(float), "prob_left": np.full(n_trials, 0.5)}
    series = StateSeries(dt_s=dt, values={"movement_speed_norm": speed, "movement_velocity_norm": vel},
                         units={"movement_speed_norm": "norm", "movement_velocity_norm": "norm"})
    behavior = Behavior(mode="ibl_wheel", series=series, trials=trials, lick_times_s=np.empty(0))
    return np.concatenate(times), np.concatenate(ids).astype(int), n_units, behavior


class TestDecoder(unittest.TestCase):
    def test_planted_signal_decoded_and_shuffle_near_chance(self) -> None:
        t, i, n_units, behavior = make_behavior(200, seed=61, planted=True)
        rep = ev.decode_report(t, i, n_units, behavior, seed=2)
        side, choice = rep["stimulus_side"], rep["choice"]
        self.assertTrue(side["available"] and choice["available"])
        self.assertGreater(side["accuracy"], 0.85)
        self.assertGreater(side["accuracy"], side["majority_baseline_accuracy"] + 0.25)
        self.assertLess(abs(side["label_shuffle_accuracy"] - 0.5), 0.15)
        self.assertGreater(choice["accuracy"], 0.7)
        mov = rep["movement"]
        self.assertTrue(mov["available"])
        self.assertGreater(mov["r2_speed"], 0.2)
        self.assertLess(mov["null_r2_speed_median"], mov["r2_speed"])

    def test_unplanted_signal_stays_near_chance(self) -> None:
        t, i, n_units, behavior = make_behavior(200, seed=62, planted=False)
        side = ev.decode_report(t, i, n_units, behavior, seed=2)["stimulus_side"]
        self.assertLess(abs(side["accuracy"] - 0.5), 0.15)
        self.assertLess(abs(side["label_shuffle_accuracy"] - 0.5), 0.15)

    def test_fewer_than_twenty_trials_is_unavailable(self) -> None:
        t, i, n_units, behavior = make_behavior(12, seed=63, planted=True)
        rep = ev.decode_report(t, i, n_units, behavior)
        self.assertFalse(rep["stimulus_side"]["available"])
        self.assertIn("reason", rep["stimulus_side"])


if __name__ == "__main__":
    unittest.main()
