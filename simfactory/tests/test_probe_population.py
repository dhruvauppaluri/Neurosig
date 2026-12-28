"""Probe geometry, placement and population sampling for the Brain Factory."""

from __future__ import annotations

import copy
import unittest
from dataclasses import replace

import numpy as np

from simfactory.config import BehaviorConfig, FactoryConfig, PopulationConfig, ProbeConfig
from simfactory.contracts import NEURON_COLUMNS, HashUnits, NeuronTable, ProbePlacement
from simfactory.prior_set import PriorSet, load_priors
from simfactory.probe import np1_sites, place_probe, probe_array
from simfactory.population import SHAPE_COLUMNS, sample_hash_units, sample_neurons
from simfactory.seeds import SeedTree

PRIORS = load_priors("placeholder")


def _config(kind: str = "np1_384", **population: object) -> FactoryConfig:
    base = FactoryConfig(duration_s=2.0, probe=ProbeConfig(kind=kind))
    if population:
        base = replace(base, population=replace(base.population, **population))
    return base


def _world(seed: int, **kwargs: object) -> tuple[FactoryConfig, ProbePlacement, SeedTree]:
    config = _config(**kwargs)
    seeds = SeedTree(seed)
    return config, place_probe(config, PRIORS, seeds), seeds


def _neurons(seed: int, **kwargs: object) -> NeuronTable:
    config, placement, seeds = _world(seed, **kwargs)
    return sample_neurons(config, PRIORS, placement, seeds)


class Np1GeometryTests(unittest.TestCase):
    def test_site_map_has_384_unique_sites_on_20um_rows(self) -> None:
        sites = np1_sites()
        self.assertEqual(sites.shape, (384, 3))
        self.assertEqual(len({tuple(row) for row in sites}), 384)
        self.assertTrue(np.array_equal(sites[:, 1], 20.0 * (np.arange(384) // 2)))
        self.assertTrue(np.all(sites[:, 2] == 0.0))

    def test_x_pattern_repeats_every_four_channels_and_centres_the_shank(self) -> None:
        x = np1_sites()[:, 0]
        self.assertTrue(np.array_equal(x[:4], [8.0, -24.0, 24.0, -8.0]))
        self.assertTrue(np.array_equal(x[4:8], x[:4]))
        self.assertEqual(sorted(set(x.tolist())), [-24.0, -8.0, 8.0, 24.0])
        self.assertAlmostEqual(float(x.mean()), 0.0)

    def test_np1_32_keeps_absolute_y_and_renumbers_channels(self) -> None:
        array = probe_array("np1_32", first_channel=64)
        self.assertEqual(array.n_channels, 32)
        self.assertEqual(array.channel_ids(), tuple(range(32)))
        self.assertAlmostEqual(float(array.xyz_um()[0, 1]), 640.0)
        self.assertIn("geometry model", array.description)

    def test_np1_32_rejects_out_of_range_bank(self) -> None:
        with self.assertRaises(ValueError):
            probe_array("np1_32", first_channel=353)

    def test_linear32_and_np1_384_sizes(self) -> None:
        linear = probe_array("linear32")
        self.assertTrue(np.allclose(linear.xyz_um()[:, 1], 20.0 * np.arange(32)))
        self.assertEqual(probe_array("np1_384").channel_ids(), tuple(range(384)))

    def test_unknown_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            probe_array("np2_384")


class PlacementTests(unittest.TestCase):
    def test_axes_are_orthonormal_and_right_handed(self) -> None:
        for seed in range(5):
            _, placement, _ = _world(seed)
            axes = placement.axes_ccf
            self.assertTrue(np.allclose(axes @ axes.T, np.eye(3), atol=1e-9))
            self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0, places=9)

    def test_to_ccf_round_trip_along_the_axis(self) -> None:
        _, placement, _ = _world(3)
        y_axis = placement.axes_ccf[1]
        for y in (0.0, 123.0, 2500.0):
            ccf = placement.to_ccf(np.array([0.0, y, 0.0]))
            self.assertTrue(np.allclose(ccf - placement.tip_ccf_um, y * y_axis))
        xyz = np.array([[10.0, 200.0, 30.0], [-5.0, 0.0, 0.0]])
        recovered = (placement.to_ccf(xyz) - placement.tip_ccf_um) @ placement.axes_ccf.T
        self.assertTrue(np.allclose(recovered, xyz, atol=1e-9))

    def test_segments_are_contiguous_and_cover_the_sites(self) -> None:
        for kind in ("linear32", "np1_32", "np1_384"):
            for seed in range(3):
                config, placement, seeds = _world_kind(kind, seed)
                ys = placement.array.xyz_um()[:, 1]
                segments = placement.segments
                self.assertAlmostEqual(segments[0].y_lo_um, min(0.0, ys.min() - 40.0))
                self.assertAlmostEqual(segments[-1].y_hi_um, ys.max() + 100.0)
                for seg in segments:
                    self.assertLess(seg.y_lo_um, seg.y_hi_um)
                for a, b in zip(segments, segments[1:]):
                    self.assertEqual(a.y_hi_um, b.y_lo_um)
                self.assertTrue(segments[0].y_lo_um <= ys.min() and segments[-1].y_hi_um >= ys.max())

    def test_linear_array_stays_at_0_to_620_after_tip_shift(self) -> None:
        _, placement, _ = _world_kind("linear32", 11)
        self.assertTrue(np.allclose(placement.array.xyz_um()[:, 1], 20.0 * np.arange(32)))
        self.assertEqual(placement.array.n_channels, 32)

    def test_np1_32_bank_starts_on_a_multiple_of_32(self) -> None:
        for seed in range(6):
            _, placement, _ = _world_kind("np1_32", seed)
            bottom = placement.array.xyz_um()[0, 1]
            self.assertEqual(bottom % 320.0, 0.0)
            self.assertIn(bottom, [320.0 * k for k in range(12)])

    def test_placement_is_deterministic(self) -> None:
        _, first, _ = _world(42)
        _, second, _ = _world(42)
        self.assertTrue(np.array_equal(first.tip_ccf_um, second.tip_ccf_um))
        self.assertTrue(np.array_equal(first.axes_ccf, second.axes_ccf))
        self.assertEqual(first.segments, second.segments)

    def test_named_trajectory_is_used_and_unknown_name_raises(self) -> None:
        config = replace(_config(), probe=ProbeConfig(kind="np1_384", trajectory="placeholder_motor"))
        placement = place_probe(config, PRIORS, SeedTree(1))
        self.assertEqual(placement.trajectory, "placeholder_motor")
        bad = replace(_config(), probe=ProbeConfig(kind="np1_384", trajectory="nope"))
        with self.assertRaises(ValueError):
            place_probe(bad, PRIORS, SeedTree(1))

    def test_provenance_names_status_and_source(self) -> None:
        _, placement, _ = _world(0)
        self.assertTrue(placement.provenance.startswith("placeholder:"))
        self.assertIn("hand-drawn", placement.provenance)

    def test_all_trajectories_are_sampled_over_seeds(self) -> None:
        names = {_world(seed)[1].trajectory for seed in range(60)}
        self.assertEqual(names, {item["name"] for item in PRIORS.trajectories})


def _world_kind(kind: str, seed: int) -> tuple[FactoryConfig, ProbePlacement, SeedTree]:
    config = _config(kind)
    seeds = SeedTree(seed)
    return config, place_probe(config, PRIORS, seeds), seeds


class NeuronTableTests(unittest.TestCase):
    def test_table_matches_the_contract(self) -> None:
        table = _neurons(5)
        self.assertEqual(set(table.columns), set(NEURON_COLUMNS))
        n = len(table)
        self.assertGreater(n, 0)
        self.assertTrue(np.array_equal(table.neuron_id, np.arange(n)))
        self.assertEqual(table.neuron_id.dtype, np.int32)
        self.assertTrue(np.all(np.diff(table.xyz_um[:, 1]) >= 0))
        self.assertTrue(np.all(np.abs(table.xyz_um[:, 0]) <= 60.0))
        self.assertTrue(np.all((table.xyz_um[:, 2] >= 8.0) & (table.xyz_um[:, 2] <= 120.0)))
        self.assertTrue(set(table.cell_class) <= {"broad", "narrow"})
        self.assertTrue(set(table.region) <= set(PRIORS.regions))

    def test_neurons_lie_inside_the_recorded_span(self) -> None:
        config, placement, seeds = _world(8)
        table = sample_neurons(config, PRIORS, placement, seeds)
        ys = placement.array.xyz_um()[:, 1]
        self.assertTrue(np.all(table.xyz_um[:, 1] >= ys.min() - 40.0))
        self.assertTrue(np.all(table.xyz_um[:, 1] <= ys.max() + 40.0))

    def test_regions_follow_the_segment_at_each_depth(self) -> None:
        config, placement, seeds = _world(9)
        table = sample_neurons(config, PRIORS, placement, seeds)
        for y, region in zip(table.xyz_um[:, 1], table.region):
            self.assertEqual(region, placement.region_at(y))

    def test_same_config_and_seed_give_identical_neurons(self) -> None:
        a, b = _neurons(21), _neurons(21)
        self.assertTrue(np.array_equal(a.xyz_um, b.xyz_um))
        self.assertEqual(a.region, b.region)
        for name in NEURON_COLUMNS:
            self.assertTrue(np.array_equal(a[name], b[name]), name)

    def test_noise_seed_override_does_not_change_neurons(self) -> None:
        config = _config()
        plain = SeedTree(33)
        overridden = SeedTree(33, overrides={"noise": 999})
        a = sample_neurons(config, PRIORS, place_probe(config, PRIORS, plain), plain)
        b = sample_neurons(config, PRIORS, place_probe(config, PRIORS, overridden), overridden)
        self.assertTrue(np.array_equal(a.xyz_um, b.xyz_um))
        for name in NEURON_COLUMNS:
            self.assertTrue(np.array_equal(a[name], b[name]), name)

    def test_density_scale_doubles_the_expected_count(self) -> None:
        totals = {1.0: 0, 2.0: 0}
        for seed in range(40):
            for scale in totals:
                totals[scale] += len(_neurons(seed, density_scale=scale))
        ratio = totals[2.0] / totals[1.0]
        self.assertGreater(ratio, 1.7)
        self.assertLess(ratio, 2.3)

    def test_neurons_per_mm_overrides_region_density(self) -> None:
        config, placement, seeds = _world(4, neurons_per_mm=2000.0, max_neurons=100_000)
        table = sample_neurons(config, PRIORS, placement, seeds)
        span_mm = (np.ptp(placement.array.xyz_um()[:, 1]) + 80.0) / 1000.0
        self.assertGreater(len(table), 0.5 * 2000.0 * span_mm)
        self.assertLess(len(table), 1.5 * 2000.0 * span_mm)

    def test_at_least_one_neuron_and_max_neurons_cap(self) -> None:
        self.assertEqual(len(_neurons(2, neurons_per_mm=1e-9)), 1)
        self.assertEqual(len(_neurons(2, max_neurons=10)), 10)

    def test_rate_log_mean_matches_the_region_prior(self) -> None:
        values: list[float] = []
        for seed in range(12):
            table = _neurons(seed, neurons_per_mm=200.0)
            mask = np.array([r == "VISp" for r in table.region])
            values.extend(np.log10(table["base_rate_hz"][mask]).tolist())
        expected = PRIORS.region_value("VISp", "log10_rate_mean")
        self.assertGreater(len(values), 300)
        self.assertLess(abs(np.mean(values) - expected), 0.08)

    def test_amplitude_scale_only_changes_amplitude(self) -> None:
        base = _neurons(6)
        scaled = _neurons(6, amplitude_scale=2.0)
        self.assertTrue(np.array_equal(base["base_rate_hz"], scaled["base_rate_hz"]))
        self.assertTrue(np.array_equal(base["trough_ms"], scaled["trough_ms"]))
        self.assertTrue(np.allclose(scaled["amplitude_uv"], 2.0 * base["amplitude_uv"]))
        self.assertTrue(np.all(base["amplitude_uv"] >= 25.0))
        self.assertTrue(np.all(base["amplitude_uv"] <= 800.0))

    def test_template_similarity_one_gives_identical_shapes(self) -> None:
        table = _neurons(12, template_similarity=1.0)
        for name in SHAPE_COLUMNS:
            if name != "decay_um":
                self.assertLess(np.ptp(table[name]), 1e-12, name)
        self.assertGreater(np.ptp(table["decay_um"]), 0.0)

    def test_template_similarity_zero_keeps_shapes_varied(self) -> None:
        table = _neurons(12, template_similarity=0.0)
        self.assertGreater(np.std(table["trough_ms"]), 0.01)

    def test_shape_draws_respect_clip_bounds(self) -> None:
        table = _neurons(14, template_similarity=0.0)
        narrow = np.array([c == "narrow" for c in table.cell_class])
        mean = np.where(narrow, PRIORS.shape("narrow", "trough_ms")[0], PRIORS.shape("broad", "trough_ms")[0])
        self.assertTrue(np.all(table["trough_ms"] >= 0.3 * mean - 1e-12))
        self.assertTrue(np.all(table["trough_ms"] <= 3.0 * mean + 1e-12))
        self.assertTrue(np.all(table["propagation_ms_per_mm"] >= 0.0))

    def test_gains_are_nonnegative_and_refractory_is_clipped(self) -> None:
        table = _neurons(15)
        self.assertTrue(np.all(table["burst_gain"] >= 0.0))
        self.assertTrue(np.all(table["adapt_gain"] >= 0.0))
        self.assertTrue(np.all(table["refractory_ms"] >= 1.0) and np.all(table["refractory_ms"] <= 4.0))


class DynamicsModeTests(unittest.TestCase):
    LATENT = ("global_loading", "region_loading", "osc_loading", "arousal_gain")
    TASK = ("stim_gain", "stim_ipsi_gain", "choice_gain", "movement_gain", "movement_dir_gain", "lick_gain",
            "reward_gain")

    def _table(self, mode: str, behavior_mode: str = "ibl_wheel") -> NeuronTable:
        config = _config()
        config = replace(config, dynamics=replace(config.dynamics, mode=mode),
                         behavior=BehaviorConfig(mode=behavior_mode))
        placement = place_probe(config, PRIORS, SeedTree(50))
        return sample_neurons(config, PRIORS, placement, SeedTree(50))

    def test_independent_zeroes_latent_and_task_gains(self) -> None:
        table = self._table("independent")
        for name in self.LATENT + self.TASK:
            self.assertTrue(np.all(table[name] == 0.0), name)
        self.assertGreater(np.std(table["movement_lag_s"]), 0.0)

    def test_global_ar1_keeps_only_the_global_loading(self) -> None:
        table = self._table("global_ar1")
        self.assertGreater(np.std(table["global_loading"]), 0.0)
        for name in self.LATENT[1:] + self.TASK:
            self.assertTrue(np.all(table[name] == 0.0), name)

    def test_region_ar1_keeps_global_and_region(self) -> None:
        table = self._table("region_ar1")
        self.assertGreater(np.std(table["region_loading"]), 0.0)
        self.assertTrue(np.all(table["osc_loading"] == 0.0))
        self.assertTrue(np.all(table["arousal_gain"] == 0.0))
        for name in self.TASK:
            self.assertTrue(np.all(table[name] == 0.0), name)

    def test_task_glm_keeps_everything(self) -> None:
        table = self._table("task_glm")
        for name in self.LATENT + ("stim_gain", "movement_gain", "lick_gain"):
            self.assertGreater(np.std(table[name]), 0.0, name)

    def test_dynamics_mode_applies_in_passive_sessions(self) -> None:
        table = self._table("independent", behavior_mode="passive")
        for name in ("stim_gain", "movement_gain", "arousal_gain"):
            self.assertTrue(np.all(table[name] == 0.0), name)
        self.assertGreater(np.std(self._table("task_glm", behavior_mode="passive")["movement_gain"]), 0.0)

    def test_shared_gain_scales_global_loadings(self) -> None:
        config = _config()
        doubled = replace(config, dynamics=replace(config.dynamics, shared_gain=2.0))
        a = sample_neurons(config, PRIORS, place_probe(config, PRIORS, SeedTree(60)), SeedTree(60))
        b = sample_neurons(doubled, PRIORS, place_probe(doubled, PRIORS, SeedTree(60)), SeedTree(60))
        self.assertTrue(np.allclose(b["global_loading"], 2.0 * a["global_loading"]))
        self.assertTrue(np.array_equal(a["stim_gain"], b["stim_gain"]))


class HashUnitTests(unittest.TestCase):
    def _hash(self, seed: int, n_samples: int = 60_000, **recording: object) -> HashUnits:
        config = _config()
        if recording:
            config = replace(config, recording=replace(config.recording, **recording))
        placement = place_probe(config, PRIORS, SeedTree(seed))
        return sample_hash_units(config, PRIORS, placement, SeedTree(seed), n_samples)

    def test_amplitudes_stay_below_the_resolved_floor(self) -> None:
        units = self._hash(1)
        self.assertGreater(len(units.amplitude_uv), 0)
        self.assertTrue(np.all(units.amplitude_uv >= 2.0))
        self.assertTrue(np.all(units.amplitude_uv < 25.0))

    def test_events_are_sorted_and_index_valid_units(self) -> None:
        units = self._hash(2)
        self.assertTrue(np.all(np.diff(units.sample) >= 0))
        self.assertTrue(np.all((units.sample >= 0) & (units.sample < 60_000)))
        self.assertTrue(np.all((units.unit >= 0) & (units.unit < len(units.amplitude_uv))))
        self.assertEqual(units.sample.dtype, np.int64)
        self.assertEqual(units.unit.dtype, np.int32)

    def test_hash_positions_and_shapes(self) -> None:
        units = self._hash(3)
        self.assertTrue(np.all(np.abs(units.xyz_um[:, 0]) <= 150.0))
        self.assertTrue(np.all((units.xyz_um[:, 2] >= 40.0) & (units.xyz_um[:, 2] <= 200.0)))
        self.assertTrue(np.all((units.decay_um >= 45.0) & (units.decay_um <= 70.0)))
        self.assertTrue(np.all((units.trough_ms >= 0.07) & (units.trough_ms <= 0.25)))

    def test_hash_scale_zero_gives_empty_arrays_with_correct_types(self) -> None:
        units = self._hash(4, hash_scale=0.0)
        self.assertEqual(units.xyz_um.shape, (0, 3))
        for name in ("amplitude_uv", "decay_um", "trough_ms"):
            self.assertEqual(getattr(units, name).shape, (0,))
            self.assertEqual(getattr(units, name).dtype, np.float64)
        self.assertEqual(units.sample.shape, (0,))
        self.assertEqual(units.sample.dtype, np.int64)
        self.assertEqual(units.unit.shape, (0,))
        self.assertEqual(units.unit.dtype, np.int32)

    def test_hash_is_deterministic(self) -> None:
        a, b = self._hash(5), self._hash(5)
        self.assertTrue(np.array_equal(a.sample, b.sample))
        self.assertTrue(np.array_equal(a.unit, b.unit))
        self.assertTrue(np.array_equal(a.amplitude_uv, b.amplitude_uv))


class MeasuredDensityTests(unittest.TestCase):
    """Trajectories that carry the units found on each stretch."""

    def priors(self) -> PriorSet:
        body = copy.deepcopy(PRIORS.payload)
        body["session"]["ln_density_scale_sd"] = 0.0
        body["trajectories"] = [{**body["trajectories"][0], "segments": [
            {"region": "VISp", "y_lo_um": 1000.0, "y_hi_um": 2000.0, "units_per_mm": 300.0},
            {"region": "CA1", "y_lo_um": 2000.0, "y_hi_um": 3000.0, "units_per_mm": 100.0}]}]
        return PriorSet(body, source="test")

    def table(self, seed: int, **updates: object) -> tuple:
        config = FactoryConfig(duration_s=1.0).with_updates({"probe.kind": "np1_384", **{k.replace("__", "."): v for k, v in updates.items()}})
        seeds, priors = SeedTree(seed, {}), self.priors()
        placement = place_probe(config, priors, seeds)
        return placement, sample_neurons(config, priors, placement, seeds).xyz_um[:, 1]

    def test_units_follow_the_profile_and_empty_stretches_stay_empty(self) -> None:
        for scale, updates in ((1.0, {}), (0.6, {"population__neurons_per_mm": 62.03})):
            low = high = 0
            for seed in range(20):
                placement, y = self.table(seed, **updates)
                self.assertGreaterEqual(y.min(), 1000.0)
                self.assertLessEqual(y.max(), 3000.0)
                self.assertLessEqual(placement.segments[0].y_lo_um, 0.0)
                low, high = low + (y < 2000).sum() / 20, high + (y >= 2000).sum() / 20
            self.assertAlmostEqual(low / high, 3.0, delta=0.3)
            self.assertAlmostEqual(low + high, 400.0 * scale, delta=25.0)

    def test_small_probes_land_where_units_are(self) -> None:
        for kind in ("np1_32", "linear32"):
            for seed in range(20):
                config = FactoryConfig(duration_s=1.0).with_updates({"probe.kind": kind})
                seeds, priors = SeedTree(seed, {}), self.priors()
                self.assertGreater(len(sample_neurons(config, priors, place_probe(config, priors, seeds), seeds)), 1)


if __name__ == "__main__":
    unittest.main()
