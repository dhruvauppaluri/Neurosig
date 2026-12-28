"""Units drawn whole from real ones: inversion, joint structure, and that older priors ignore the library."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from simfactory.calibrate import unit_library as L
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.population import UNIT_LIBRARY_COLUMNS, heavy_tailed
from simfactory.prior_set import PriorSet, load_priors


def window(n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    trough = np.clip(rng.normal(0.075, 0.015, n), 0.04, 0.12)
    return {"trough_ms": trough, "peak_to_trough_ms": np.round((0.2 + 4.0 * trough + rng.normal(0, 0.03, n)) * 30) / 30,
            "repol_ratio": rng.uniform(0.2, 0.5, n), "repol_ms": rng.uniform(0.12, 0.25, n),
            "prepeak_ratio": rng.uniform(0.0, 0.15, n), "amp_uv": np.exp(rng.normal(4.6, 0.5, n) - 5.0 * (trough - 0.075)),
            "L_exp_um": rng.normal(20, 4, n), "prop_ms_per_mm": rng.uniform(0, 1, n), "pid": np.repeat(["a", "b"], n // 2),
            "rate_hz": 10.0 ** (rng.normal(0.4, 0.4, n) + np.repeat([0.5, -0.5], n // 2)), "region": np.full(n, "CA1")}


class InversionTests(unittest.TestCase):
    def test_parameters_reproduce_the_measured_features(self) -> None:
        w = window(40)
        for i in range(40):
            measured = {k: float(w[k][i]) for k in L.SHAPE_KEYS}
            parameters, error = L.invert(measured)
            self.assertLess(error, 0.05)
            got = L.features_of(parameters)
            self.assertAlmostEqual(got["trough_ms"], measured["trough_ms"], delta=0.05 * measured["trough_ms"])

    def test_impossible_shapes_are_reported_not_hidden(self) -> None:
        _, error = L.invert({"trough_ms": 0.26, "peak_to_trough_ms": 0.9, "repol_ratio": 0.005, "repol_ms": 0.001,
                             "prepeak_ratio": 6.3})
        self.assertGreater(error, L.TOLERANCE)


class SamplingTests(unittest.TestCase):
    def test_sampled_units_keep_the_joint_structure(self) -> None:
        body = copy.deepcopy(load_priors("ibl_v2").payload)
        body["unit_library"] = L.build(window(), load_priors("ibl_v2"))
        self.assertEqual(tuple(body["unit_library"]["columns"]), UNIT_LIBRARY_COLUMNS)
        neurons = generate_session(FactoryConfig(duration_s=0.05).with_updates({"probe.kind": "np1_384"}), 3,
                                   priors=PriorSet(body, source="test")).neurons
        self.assertGreater(np.corrcoef(neurons["trough_ms"], neurons["peak_to_trough_ms"])[0, 1], 0.7)
        rows = {tuple(r[1:6]) for r in body["unit_library"]["rows"]}
        drawn = {tuple(neurons[k][i] for k in L.SHAPE_KEYS) for i in range(len(neurons))}
        self.assertTrue(drawn <= rows)
        narrow = np.array([c == "narrow" for c in neurons.cell_class])
        self.assertLess(neurons["peak_to_trough_ms"][narrow].max(), 0.4)

    def test_rates_come_from_the_same_real_unit(self) -> None:
        body = copy.deepcopy(load_priors("ibl_v2").payload)
        body["session"].update(rate_floor_hz=0.001, log10_rate_session_sd=0.0)
        body["unit_library"] = L.build(window(), load_priors("ibl_v2"))
        slow = max(body["unit_library"]["rows"], key=lambda r: r[1])
        slow[-1] = -2.0
        priors = PriorSet(body, source="test")
        neurons = generate_session(FactoryConfig(duration_s=0.05).with_updates({"probe.kind": "np1_384"}), 3, priors=priors).neurons
        table = {tuple(r[1:6]): r for r in body["unit_library"]["rows"]}
        for i in range(len(neurons)):
            row, region = table[tuple(neurons[k][i] for k in L.SHAPE_KEYS)], neurons.region[i]
            shift = np.log10(2.0) if row[0] else L.broad_log10_shift(priors.region_value(region, "narrow_fraction"))
            expected = priors.region_value(region, "log10_rate_mean") + shift + row[-1]
            self.assertAlmostEqual(np.log10(neurons["base_rate_hz"][i]), min(expected, 2.0), places=6)

    def test_level_of_the_animal_is_removed_only_as_far_as_animals_differ(self) -> None:
        w, body = window(), copy.deepcopy(load_priors("ibl_v2").payload)
        narrow = w["peak_to_trough_ms"] < 0.35
        gap = {}
        for sd in (0.0, 1.0):
            body["session"]["log10_rate_session_sd"] = sd
            rest = L.rate_offsets(w, PriorSet(copy.deepcopy(body), source="test"), narrow)
            gap[sd] = rest[w["pid"] == "a"].mean() - rest[w["pid"] == "b"].mean()
        self.assertGreater(gap[0.0], 0.8)
        self.assertLess(abs(gap[1.0]), 0.05)

class GainShapeTests(unittest.TestCase):
    def test_transform(self) -> None:
        z = np.random.default_rng(1).standard_normal(20000)
        np.testing.assert_allclose(heavy_tailed(z, 0.0), np.clip(z, -3.5, 3.5))
        self.assertGreater(np.percentile(heavy_tailed(z, 0.3), 99), 1.5 * np.percentile(z, 99))

    def test_gains_grow_with_rate_and_the_default_is_unchanged(self) -> None:
        plain = load_priors("ibl_v2")
        body = copy.deepcopy(plain.payload)
        config = FactoryConfig(duration_s=0.05).with_updates({"probe.kind": "np1_384"})
        old = generate_session(config, 3, priors=plain).neurons
        for slope in (0.0, 0.5):
            body["dynamics"]["tuning"] = {"tail": 0.0, "rate_slope": slope, "movement_rate_slope": 2 * slope,
                                          "peak_rate_hz": 1e300}
            new = generate_session(config, 3, priors=PriorSet(copy.deepcopy(body), source="test")).neurons
            np.testing.assert_allclose(new["choice_gain"], old["choice_gain"]
                                       * (new["base_rate_hz"] / 3.0) ** slope, rtol=1e-9)
            np.testing.assert_allclose(new["movement_gain"], old["movement_gain"]
                                       * (new["base_rate_hz"] / 3.0) ** (2 * slope), rtol=1e-9)

    def test_no_input_drives_a_neuron_beyond_the_peak_rate(self) -> None:
        body = copy.deepcopy(load_priors("ibl_v2").payload)
        body["dynamics"]["tuning"] = {"tail": 0.4, "rate_slope": 0.3, "movement_rate_slope": 0.6, "peak_rate_hz": 150.0}
        config = FactoryConfig(duration_s=0.05).with_updates({"probe.kind": "np1_384"})
        neurons = generate_session(config, 3, priors=PriorSet(body, source="test")).neurons
        for name in ("stim_gain", "choice_gain", "movement_gain"):
            self.assertLessEqual((neurons["base_rate_hz"] * np.exp(np.abs(neurons[name]))).max(), 150.0 * (1 + 1e-9))


if __name__ == "__main__":
    unittest.main()
