"""The joint fit: stacking equals the generator, parameters round-trip, and the solver finds a known optimum."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from simfactory.calibrate import joint, refine_v3 as V
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.prior_set import PriorSet, load_priors, validate_priors


class JointTests(unittest.TestCase):
    def test_stacked_sessions_equal_the_generator(self) -> None:
        base = load_priors("ibl_v2").payload
        x = V.start_values(base)
        bodies = [V.install(base, x), V.install(base, x + 0.5)]
        got = joint.simulate(bodies, 5, 40, 20.0)
        config = FactoryConfig(duration_s=20.0).with_updates(
            {"population.max_neurons": 40, "population.neurons_per_mm": 60.0, "recording.hash_scale": 0.0})
        for body, session in zip(bodies, got):
            truth = generate_session(config, 5, priors=PriorSet(body, source="test"))
            rate = np.bincount(truth.spikes.neuron_id, minlength=len(truth.neurons)) / 20.0
            np.testing.assert_allclose(session["units"]["rate_hz"], rate)
        self.assertEqual(joint.moments(got).size, len(joint.names()))


class ParameterTests(unittest.TestCase):
    def test_start_is_the_base(self) -> None:
        base = load_priors("ibl_v2").payload
        body = V.install(base, V.start_values(base))
        validate_priors(body)
        self.assertAlmostEqual(body["session"]["adapt_tau_ms"], base["session"]["adapt_tau_ms"], places=9)
        for region, block in base["regions"].items():
            if "log10_rate_mean" in block:
                self.assertAlmostEqual(body["regions"][region]["log10_rate_mean"], block["log10_rate_mean"], places=9)
        self.assertEqual(base, load_priors("ibl_v2").payload)

    def test_values_respect_the_limits(self) -> None:
        lo, hi = V.limits()
        for x in (lo - 50.0, hi + 50.0):
            for name, value in V.values_of(np.clip(x, -600, 600)).items():
                self.assertGreaterEqual(value, V.PARAMETERS[name][5] - 1e-12)
                self.assertLessEqual(value, V.PARAMETERS[name][6] + 1e-12)


class SolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = V.start_values(load_priors("ibl_v2").payload)
        rng = np.random.default_rng(2)
        self.jac = rng.normal(size=(300, self.x.size))
        self.w = np.full(300, 1.0 / 300)

    def test_linear_problem_is_solved(self) -> None:
        delta = np.random.default_rng(3).uniform(-0.05, 0.05, self.x.size)
        lo, hi = V.limits()
        delta = np.clip(self.x + delta, lo, hi) - self.x
        first = V.step_candidates(self.x, -self.jac @ delta, self.jac, self.w)[0]
        np.testing.assert_allclose(first - self.x, delta, atol=0.002)

    def test_steps_stay_inside_the_limits(self) -> None:
        lo, hi = V.limits()
        for c in V.step_candidates(self.x, np.full(300, 30.0), self.jac, self.w):
            self.assertTrue(np.all(c >= lo - 1e-9) and np.all(c <= hi + 1e-9))
            self.assertLessEqual(np.abs(c - self.x).max(), V.MAX_STEP + 1e-9)

    def test_loss_is_zero_only_at_the_target(self) -> None:
        n = len(joint.names())
        target, tol = np.linspace(0, 1, n), np.full(n, 0.1)
        self.assertEqual(V.loss(target, target, tol), 0.0)
        self.assertAlmostEqual(V.loss(target + 0.1, target, tol), 1.0, places=9)
        broken = copy.copy(target)
        broken[0] = np.nan                                  # a moment the simulator cannot produce is penalised
        self.assertGreater(V.loss(broken, target, tol), 0.0)


if __name__ == "__main__":
    unittest.main()
