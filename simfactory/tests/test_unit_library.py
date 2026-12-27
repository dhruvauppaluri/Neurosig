"""Units drawn whole from real ones: inversion, joint structure, and that older priors ignore the library."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from simfactory.calibrate import unit_library as L
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.population import UNIT_LIBRARY_COLUMNS
from simfactory.prior_set import PriorSet, load_priors


def window(n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    trough = np.clip(rng.normal(0.075, 0.015, n), 0.04, 0.12)
    return {"trough_ms": trough, "peak_to_trough_ms": np.round((0.2 + 4.0 * trough + rng.normal(0, 0.03, n)) * 30) / 30,
            "repol_ratio": rng.uniform(0.2, 0.5, n), "repol_ms": rng.uniform(0.12, 0.25, n),
            "prepeak_ratio": rng.uniform(0.0, 0.15, n), "amp_uv": np.exp(rng.normal(4.6, 0.5, n) - 5.0 * (trough - 0.075)),
            "L_exp_um": rng.normal(20, 4, n), "prop_ms_per_mm": rng.uniform(0, 1, n), "pid": np.repeat(["a", "b"], n // 2)}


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
        body["unit_library"] = L.build(window())
        self.assertEqual(tuple(body["unit_library"]["columns"]), UNIT_LIBRARY_COLUMNS)
        neurons = generate_session(FactoryConfig(duration_s=0.05).with_updates({"probe.kind": "np1_384"}), 3,
                                   priors=PriorSet(body, source="test")).neurons
        self.assertGreater(np.corrcoef(neurons["trough_ms"], neurons["peak_to_trough_ms"])[0, 1], 0.7)
        rows = {tuple(r[1:6]) for r in body["unit_library"]["rows"]}
        drawn = {tuple(neurons[k][i] for k in L.SHAPE_KEYS) for i in range(len(neurons))}
        self.assertTrue(drawn <= rows)
        narrow = np.array([c == "narrow" for c in neurons.cell_class])
        self.assertLess(neurons["peak_to_trough_ms"][narrow].max(), 0.4)


if __name__ == "__main__":
    unittest.main()
