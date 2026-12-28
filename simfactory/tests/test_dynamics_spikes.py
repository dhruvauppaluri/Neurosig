"""Tests for the latent, behaviour and spike generators. Statistics are checked against their own targets."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

import scipy.sparse as sp

import numpy as np

from simfactory.behavior import sample_behavior
from simfactory.config import FactoryConfig, small_config
from simfactory.contracts import BEHAVIOR_SERIES, NEURON_COLUMNS, TRIAL_COLUMNS, NeuronTable
from simfactory.motor import MOTOR_MODES, MOTOR_SERIES
from simfactory.latent import contralateral_is_left, grid_times, log_rate_drive, ou_process, sample_latent
from simfactory.prior_set import load_priors
from simfactory.seeds import SeedTree
from simfactory.spikes import _simulate, _Population, coupling_matrix, generate_spikes

PRIORS = load_priors("placeholder")
REGIONS = ("VISp", "LP", "CP")


def make_neurons(n: int, seed: int = 0, base_hz: float = 3.0, loading_sd: float = 0.2) -> NeuronTable:
    rng = np.random.default_rng(seed)
    region = tuple(REGIONS[i % len(REGIONS)] for i in range(n))
    ccf = np.column_stack([np.full(n, 6000.0), np.full(n, 4000.0), rng.uniform(5800.0, 6200.0, n)])
    columns = {
        "base_rate_hz": base_hz * rng.lognormal(0.0, 0.3, n),
        "refractory_ms": np.full(n, 1.5), "burst_gain": np.full(n, 0.8), "burst_tau_ms": np.full(n, 4.0),
        "adapt_gain": np.full(n, 0.1), "adapt_tau_ms": np.full(n, 80.0), "amplitude_uv": np.full(n, 90.0),
        "amplitude_cv": np.full(n, 0.08), "trough_ms": np.full(n, 0.16), "peak_to_trough_ms": np.full(n, 0.6),
        "repol_ratio": np.full(n, 0.35), "repol_ms": np.full(n, 0.25), "prepeak_ratio": np.full(n, 0.08),
        "decay_um": np.full(n, 35.0), "propagation_ms_per_mm": np.full(n, 0.6),
        "global_loading": rng.normal(0.0, loading_sd, n), "region_loading": rng.normal(0.0, loading_sd, n),
        "osc_loading": rng.normal(0.0, 0.1, n), "private_loading": np.zeros(n),
        "stim_gain": rng.normal(0.0, 0.4, n),
        "stim_ipsi_gain": np.zeros(n), "choice_gain": rng.normal(0.0, 0.15, n),
        "movement_gain": rng.normal(0.15, 0.3, n), "movement_dir_gain": rng.normal(0.0, 0.1, n),
        "movement_lag_s": rng.normal(0.05, 0.05, n), "lick_gain": rng.normal(0.0, 0.2, n),
        "reward_gain": rng.normal(0.0, 0.2, n), "arousal_gain": rng.normal(0.0, 0.2, n),
    }
    assert set(columns) == set(NEURON_COLUMNS)
    return NeuronTable(neuron_id=np.arange(n, dtype=np.int32), region=region, cell_class=("broad",) * n,
                       xyz_um=np.zeros((n, 3)), ccf_um=ccf, columns=columns)


def zero_columns(neurons: NeuronTable, **values: float) -> NeuronTable:
    """Copy of a neuron table with every loading zero except the ones given."""
    columns = {name: np.zeros(len(neurons)) for name in NEURON_COLUMNS}
    columns["base_rate_hz"] = neurons["base_rate_hz"].copy()
    columns["refractory_ms"] = neurons["refractory_ms"].copy()
    columns["burst_tau_ms"] = neurons["burst_tau_ms"].copy()
    columns["adapt_tau_ms"] = neurons["adapt_tau_ms"].copy()
    columns["amplitude_uv"] = neurons["amplitude_uv"].copy()
    columns["amplitude_cv"] = neurons["amplitude_cv"].copy()
    for name, value in values.items():
        columns[name] = np.full(len(neurons), float(value))
    return NeuronTable(neuron_id=neurons.neuron_id, region=neurons.region, cell_class=neurons.cell_class,
                       xyz_um=neurons.xyz_um, ccf_um=neurons.ccf_um, columns=columns)


def config_for(duration_s: float, mode: str = "task_glm", behavior: str = "ibl_wheel", **updates) -> FactoryConfig:
    base = small_config(duration_s=duration_s)
    values = {"dynamics.mode": mode, "behavior.mode": behavior}
    values.update(updates)
    return base.with_updates(values)


def build_latent(config: FactoryConfig, neurons: NeuronTable, seed: int = 1, regions=REGIONS):
    seeds = SeedTree(seed)
    behavior = sample_behavior(config, PRIORS, seeds)
    latent = sample_latent(config, PRIORS, regions, behavior, seeds)
    return seeds, behavior, latent


class TestLatent(unittest.TestCase):
    def test_ou_has_unit_variance_and_the_right_autocorrelation_time(self) -> None:
        dt, tau = 0.005, 2.0
        x = ou_process(400_000, dt, tau, np.random.default_rng(3))
        self.assertAlmostEqual(float(np.var(x)), 1.0, delta=0.05)
        lag = int(round(tau / dt))
        acf = float(np.corrcoef(x[:-lag], x[lag:])[0, 1])
        self.assertAlmostEqual(acf, math.exp(-1.0), delta=0.03)

    def test_latent_series_are_unit_variance_and_region_series_share_a_factor(self) -> None:
        config = config_for(600.0, behavior="passive")
        _, _, latent = build_latent(config, make_neurons(3))
        self.assertAlmostEqual(float(np.var(latent.values["global"])), 1.0, delta=0.15)
        self.assertAlmostEqual(float(np.var(latent.values["osc"])), 1.0, delta=0.15)
        self.assertAlmostEqual(float(np.var(latent.values["region:LP"])), 1.0, delta=0.15)
        corr = float(np.corrcoef(latent.values["region:VISp"], latent.values["region:LP"])[0, 1])
        self.assertAlmostEqual(corr, 0.3, delta=0.05)
        self.assertEqual(latent.n, grid_times(config)[1])

    def test_osc_peaks_near_its_frequency(self) -> None:
        config = config_for(200.0, behavior="passive")
        _, _, latent = build_latent(config, make_neurons(1))
        y = latent.values["osc"] - latent.values["osc"].mean()
        spectrum = np.abs(np.fft.rfft(y * np.hanning(y.size))) ** 2
        freqs = np.fft.rfftfreq(y.size, d=latent.dt_s)
        band = (freqs > 1.0) & (freqs < 20.0)
        self.assertAlmostEqual(float(freqs[band][np.argmax(spectrum[band])]), 7.0, delta=0.5)

    def test_adding_a_region_does_not_change_other_series(self) -> None:
        config = config_for(10.0, behavior="passive")
        _, _, small = build_latent(config, make_neurons(3), regions=("VISp",))
        _, _, large = build_latent(config, make_neurons(3), regions=("VISp", "LP", "CP"))
        for name in ("global", "osc", "arousal", "region:VISp"):
            np.testing.assert_array_equal(small.values[name], large.values[name])

    def test_independent_mode_drops_all_latent_terms(self) -> None:
        neurons = make_neurons(20, loading_sd=0.5)
        config = config_for(10.0, mode="independent", behavior="passive")
        _, behavior, latent = build_latent(config, neurons)
        silent_series = replace(behavior.series, values={k: np.zeros_like(v) for k, v in
                                                         behavior.series.values.items()})
        silent = replace(behavior, series=silent_series)
        drive = log_rate_drive(config, neurons, latent, silent)
        np.testing.assert_array_equal(drive, np.zeros_like(drive))

    def test_drive_uses_the_loadings_in_the_table_and_no_further_gain(self) -> None:
        # The knobs are applied once, when the table is drawn. Applying them here again made shared_gain act squared.
        neurons = make_neurons(10)
        config = config_for(5.0, mode="task_glm")
        _, behavior, latent = build_latent(config, neurons)
        base = log_rate_drive(config, neurons, latent, behavior)
        knobs = config.with_updates({"dynamics.shared_gain": 2.0, "behavior.movement_gain": 3.0})
        np.testing.assert_array_equal(base, log_rate_drive(knobs, neurons, latent, behavior))

    def test_contralateral_helper_matches_the_right_hemisphere_convention(self) -> None:
        self.assertTrue(bool(contralateral_is_left(6000.0)))
        self.assertFalse(bool(contralateral_is_left(5000.0)))

    def test_movement_lag_positive_means_neural_activity_leads(self) -> None:
        config = config_for(80.0, mode="task_glm", behavior="ibl_wheel")
        neurons = zero_columns(make_neurons(1), movement_gain=1.0, movement_lag_s=0.1)
        _, behavior, latent = build_latent(config, neurons)
        drive = log_rate_drive(config, neurons, latent, behavior)[:, 0].astype(np.float64)
        move = behavior.series.values["movement_speed_norm"]
        shifts = np.arange(-40, 41)
        corr = []
        for k in shifts:
            a = drive[max(0, -k): len(drive) - max(0, k)]
            b = move[max(0, k): len(move) - max(0, -k)]
            corr.append(np.corrcoef(a, b)[0, 1])
        best_shift_s = shifts[int(np.nanargmax(corr))] * latent.dt_s
        self.assertAlmostEqual(best_shift_s, 0.1, delta=latent.dt_s)


class TestBehavior(unittest.TestCase):
    def test_all_modes_return_complete_finite_series(self) -> None:
        for mode in ("ibl_wheel", "paw", "reach", "passive"):
            for duration in (0.5, 12.0):
                with self.subTest(mode=mode, duration=duration):
                    config = config_for(duration, behavior=mode)
                    behavior = sample_behavior(config, PRIORS, SeedTree(7))
                    self.assertEqual(behavior.mode, mode)
                    self.assertEqual(behavior.series.n, grid_times(config)[1])
                    # reach and paw add the motor series (simfactory/motor.py); wheel and passive do not have them.
                    expected = set(BEHAVIOR_SERIES) | (set(MOTOR_SERIES) if mode in MOTOR_MODES else set())
                    self.assertEqual(set(behavior.series.values), expected)
                    self.assertEqual(set(behavior.series.units), expected)
                    for name, values in behavior.series.values.items():
                        self.assertTrue(np.isfinite(values).all(), name)
                    self.assertEqual(set(behavior.trials), set(TRIAL_COLUMNS))
                    self.assertTrue(np.all(np.diff(behavior.lick_times_s) >= 0))

    def test_short_session_can_have_no_trials(self) -> None:
        behavior = sample_behavior(config_for(0.5, behavior="ibl_wheel"), PRIORS, SeedTree(2))
        self.assertEqual(behavior.trials["start_s"].size, 0)
        self.assertEqual(behavior.lick_times_s.size, 0)

    def test_passive_has_no_trials_and_no_choice_drive(self) -> None:
        behavior = sample_behavior(config_for(20.0, behavior="passive"), PRIORS, SeedTree(4))
        self.assertEqual(behavior.trials["start_s"].size, 0)
        np.testing.assert_array_equal(behavior.series.values["choice_drive"], 0.0)
        self.assertGreater(float(np.abs(behavior.series.values["stim_left"]).sum()), 0.0)

    def test_trial_events_are_ordered_and_trials_end_inside_the_session(self) -> None:
        config = config_for(120.0, behavior="ibl_wheel")
        behavior = sample_behavior(config, PRIORS, SeedTree(5))
        tr = behavior.trials
        self.assertGreater(tr["start_s"].size, 20)
        chain = ["start_s", "stim_on_s", "go_cue_s", "first_move_s", "response_s", "feedback_s", "end_s"]
        for a, b in zip(chain, chain[1:]):
            self.assertTrue(np.all(tr[a] <= tr[b]), f"{a} <= {b}")
        self.assertTrue(np.all(np.diff(tr["start_s"]) > 0))
        self.assertTrue(np.all(tr["end_s"][:-1] <= tr["start_s"][1:]))
        self.assertTrue(np.all(tr["end_s"] <= config.duration_s))
        rt = tr["first_move_s"] - tr["stim_on_s"]
        self.assertTrue(np.all((rt >= 0.08 - 1e-12) & (rt <= 5.0 + 1e-12)))

    def test_wheel_sign_matches_choice(self) -> None:
        config = config_for(180.0, behavior="ibl_wheel")
        behavior = sample_behavior(config, PRIORS, SeedTree(6))
        tr = behavior.trials
        wheel = behavior.series.values["wheel_position_rad"]
        dt = behavior.series.dt_s
        k_first = np.rint(tr["first_move_s"] / dt).astype(int)
        k_resp = np.rint(tr["response_s"] / dt).astype(int)
        displacement = wheel[k_resp] - wheel[k_first]
        self.assertGreater(tr["choice"].size, 30)
        self.assertTrue(np.all(np.sign(displacement) == tr["choice"]))
        self.assertTrue(np.all(np.isin(tr["choice"], [-1.0, 1.0])))

    def test_choice_accuracy_follows_contrast(self) -> None:
        config = config_for(3000.0, behavior="ibl_wheel")
        tr = sample_behavior(config, PRIORS, SeedTree(8)).trials
        high = tr["contrast"] == 1.0
        self.assertGreater(int(high.sum()), 150)
        self.assertAlmostEqual(float(tr["correct"][high].mean()), 0.95, delta=0.04)

    def test_reach_targets_are_eight_radial_directions_with_side_sign(self) -> None:
        config = config_for(400.0, behavior="reach")
        behavior = sample_behavior(config, PRIORS, SeedTree(9))
        tr = behavior.trials
        self.assertTrue(np.all(tr["contrast"] == 1.0))
        self.assertTrue(np.all(np.isin(tr["side"], [-1.0, 0.0, 1.0])))
        self.assertTrue(np.all(tr["go_cue_s"] - tr["stim_on_s"] >= 0.5 - 1e-12))
        self.assertTrue(np.all(tr["go_cue_s"] - tr["stim_on_s"] <= 1.0 + 1e-12))
        self.assertTrue(np.all(behavior.series.values["wheel_position_rad"] == 0.0))
        self.assertTrue({-1.0, 1.0, 0.0} <= set(np.unique(tr["side"])))

    def test_determinism(self) -> None:
        config = config_for(30.0, behavior="paw")
        a = sample_behavior(config, PRIORS, SeedTree(11))
        b = sample_behavior(config, PRIORS, SeedTree(11))
        for name in a.series.values:
            np.testing.assert_array_equal(a.series.values[name], b.series.values[name])
        np.testing.assert_array_equal(a.lick_times_s, b.lick_times_s)


class TestSpikes(unittest.TestCase):
    def test_determinism_and_noise_seed_override_leaves_spikes_unchanged(self) -> None:
        config = config_for(3.0, behavior="ibl_wheel")
        neurons = make_neurons(30)
        seeds, behavior, latent = build_latent(config, neurons, seed=21)
        a = generate_spikes(config, neurons, latent, behavior, seeds)
        b = generate_spikes(config, neurons, latent, behavior, SeedTree(21))
        np.testing.assert_array_equal(a.times_s, b.times_s)
        np.testing.assert_array_equal(a.neuron_id, b.neuron_id)
        overridden = SeedTree(21, overrides={"noise": 999})
        c = generate_spikes(config, neurons, latent, behavior, overridden)
        np.testing.assert_array_equal(a.times_s, c.times_s)
        self.assertGreater(len(a), 100)

    def test_output_is_sorted_and_no_isi_below_refractory(self) -> None:
        config = config_for(5.0, behavior="ibl_wheel")
        neurons = make_neurons(40, base_hz=15.0)
        seeds, behavior, latent = build_latent(config, neurons, seed=3)
        spikes = generate_spikes(config, neurons, latent, behavior, seeds)
        order = np.lexsort((spikes.neuron_id, spikes.sample))
        np.testing.assert_array_equal(order, np.arange(len(spikes)))
        self.assertTrue(np.all(spikes.sample < config.n_samples))
        for nid in np.unique(spikes.neuron_id):
            t = np.sort(spikes.times_s[spikes.neuron_id == nid])
            self.assertTrue(np.all(np.diff(t) >= 1.5e-3 - 1e-12))
        self.assertTrue(np.all((spikes.amplitude_scale >= 0.2) & (spikes.amplitude_scale <= 2.0)))

    def test_population_mean_rate_matches_target(self) -> None:
        config = config_for(60.0, behavior="ibl_wheel")
        neurons = make_neurons(60, base_hz=3.0, loading_sd=0.2)
        seeds, behavior, latent = build_latent(config, neurons, seed=4)
        spikes = generate_spikes(config, neurons, latent, behavior, seeds)
        counts = np.bincount(spikes.neuron_id, minlength=len(neurons))
        ratio = (counts / config.duration_s) / neurons["base_rate_hz"]
        self.assertAlmostEqual(float(np.median(ratio)), 1.0, delta=0.1)

    def test_shared_loadings_raise_pairwise_count_correlation(self) -> None:
        def mean_pair_corr(shared: float) -> float:
            neurons = make_neurons(40, base_hz=8.0, loading_sd=0.4 * shared)
            cfg = config_for(30.0, mode="task_glm", behavior="passive",
                             **{"dynamics.coupling_probability": 0.0})
            seeds, behavior, latent = build_latent(cfg, neurons, seed=5)
            spikes = generate_spikes(cfg, neurons, latent, behavior, seeds)
            edges = np.arange(0.0, cfg.duration_s + 0.1, 0.1)
            counts = np.stack([np.histogram(spikes.times_s[spikes.neuron_id == i], edges)[0]
                               for i in range(len(neurons))]).astype(float)
            corr = np.corrcoef(counts)[np.triu_indices(len(neurons), 1)]
            # Mean of squares: zero-mean random loadings make the signed mean cancel, the squared mean does not.
            return float(np.mean(corr * corr))

        independent = mean_pair_corr(0.0)
        shared = mean_pair_corr(2.0)
        self.assertGreater(shared, independent + 0.005)

    def test_private_loading_raises_fano_but_not_pairwise_correlation(self) -> None:
        config = config_for(60.0, mode="independent", behavior="passive")
        base = make_neurons(24, base_hz=8.0)
        fano, corr = [], []
        for private in (0.0, 0.8):
            neurons = zero_columns(base, private_loading=private)
            seeds, behavior, latent = build_latent(config, neurons)
            spikes = generate_spikes(config, neurons, latent, behavior, seeds)
            counts = np.histogram2d(spikes.times_s, spikes.neuron_id,
                                    bins=[np.arange(0.0, 61.0), np.arange(25) - 0.5])[0]
            fano.append(np.median(counts.var(axis=0) / counts.mean(axis=0)))
            matrix = np.corrcoef(counts.T)
            corr.append(np.mean(matrix[np.triu_indices(24, k=1)]))
        self.assertGreater(fano[1], 1.8 * fano[0])
        self.assertLess(abs(corr[1] - corr[0]), 0.05)

    def test_positive_burst_gain_raises_short_isi_fraction(self) -> None:
        config = config_for(10.0, behavior="passive")
        base = make_neurons(40, base_hz=10.0, loading_sd=0.0)
        bursty = zero_columns(base, burst_gain=2.0)
        plain = zero_columns(base)

        def short_fraction(neurons: NeuronTable) -> float:
            seeds, behavior, latent = build_latent(config, neurons, seed=6)
            spikes = generate_spikes(config, neurons, latent, behavior, seeds)
            isis = []
            for nid in np.unique(spikes.neuron_id):
                isis.append(np.diff(spikes.times_s[spikes.neuron_id == nid]))
            isi = np.concatenate(isis)
            return float(np.mean(isi < 0.01))

        self.assertGreater(short_fraction(bursty), short_fraction(plain) + 0.02)

    def test_coupling_matrix_is_sparse_and_80_percent_positive_per_presynaptic(self) -> None:
        config = config_for(1.0, behavior="passive", **{"dynamics.coupling_probability": 0.1})
        w = coupling_matrix(config, 200, SeedTree(12)).toarray()
        self.assertEqual(w.shape, (200, 200))
        self.assertTrue(np.all(np.diag(w) == 0))
        density = float(np.mean(w != 0))
        self.assertAlmostEqual(density, 0.1, delta=0.02)
        presyn_sign = np.sign(w.sum(axis=0))
        nonzero_cols = np.abs(w).sum(axis=0) > 0
        positive_fraction = float(np.mean(presyn_sign[nonzero_cols] > 0))
        self.assertAlmostEqual(positive_fraction, 0.8, delta=0.12)
        off = coupling_matrix(config.with_updates({"dynamics.coupling_probability": 0.0}), 200, SeedTree(12))
        self.assertEqual(off.nnz, 0)

    def test_positive_coupling_weight_increases_target_rate(self) -> None:
        # Two neurons: neuron 1 drives neuron 0 with weight +1 through the same kernel generate_spikes uses.
        h, steps = 0.001, 10_000
        weights = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))

        def target_count(gain: float) -> int:
            pop = _Population(np.log(np.array([5.0, 20.0])), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2),
                              np.full(2, 3, dtype=np.int64), weights, gain)
            _, neuron, _ = _simulate(pop, h, steps, lambda start, length: np.zeros((length, 2)),
                                     lambda k: np.random.default_rng(100 + k))
            return int(np.sum(neuron == 0))

        self.assertGreater(target_count(1.5), 1.15 * target_count(0.0))


if __name__ == "__main__":
    unittest.main()
