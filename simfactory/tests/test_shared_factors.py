"""Two shared factors, private fluctuations with two time constants, and the shared-gain knob."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

import numpy as np

from simfactory.config import FactoryConfig
from simfactory.dynamics.shared_study import between_region_fraction, canonical_rotation
from simfactory.generate import generate_session
from simfactory.population import burst_gain_ceiling
from simfactory.prior_set import PriorSet, load_priors, validate_priors
from simfactory.spikes import solve_baseline

BASE = json.loads((Path(__file__).resolve().parents[1] / "priors" / "ibl_v1.json").read_text())
SHARED = {"tau_s": [2.0, 0.3], "loading_sd": [0.5, 0.25], "loading_mean_ratio": [0.4, 0.2], "region_fraction": [0.3, 0.1]}
PRIVATE = {"scale": 0.6, "ln_sd": 0.5, "fast_fraction": 0.7, "fast_tau_s": 0.2, "slow_tau_s": 6.0}


def payload(**shared: list[float]) -> dict:
    out = copy.deepcopy(BASE)
    out["latent_mode"] = "task_shared2"
    out["dynamics"]["shared"] = {**SHARED, **shared}
    out["dynamics"]["private"] = dict(PRIVATE)
    return out


def session(body: dict, seed: int = 3, **updates: object):
    config = FactoryConfig(duration_s=4.0, priors="ibl_v1").with_updates(
        {"population.max_neurons": 80, "recording.hash_scale": 0.0, **updates})
    template = load_priors("ibl_v1")
    priors = PriorSet(**{**template.__dict__, "payload": body})
    return generate_session(config, seed, priors=priors)


class SharedFactorTests(unittest.TestCase):
    def test_priors_choose_the_mode_and_old_priors_keep_theirs(self) -> None:
        self.assertEqual(session(payload()).config.dynamics.mode, "task_shared2")
        self.assertEqual(load_priors("ibl_v1").latent_mode, "task_glm")
        old = generate_session(FactoryConfig(duration_s=1.0, priors="ibl_v1"), 3)
        self.assertEqual(old.config.dynamics.mode, "task_glm")
        self.assertNotIn("shared1_loading", old.neurons.columns)

    def test_two_shared_series_replace_global_and_region_series(self) -> None:
        names = set(session(payload()).latent.values)
        self.assertEqual({n for n in names if n not in ("osc", "arousal")}, {"shared1", "shared2"})

    def test_mode_without_shared_priors_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            generate_session(FactoryConfig(duration_s=1.0, priors="ibl_v1").with_updates(
                {"dynamics.mode": "task_shared2"}), 3)

    def test_shared_gain_scales_loadings_once(self) -> None:
        one, two = session(payload()), session(payload(), **{"dynamics.shared_gain": 2.0})
        for name in ("shared1_loading", "shared2_loading"):
            np.testing.assert_allclose(two.neurons[name], 2.0 * one.neurons[name])
        zero = session(payload(), **{"dynamics.shared_gain": 0.0})
        self.assertTrue(np.all(zero.neurons["shared1_loading"] == 0.0))

    def test_region_fraction_one_gives_equal_loadings_within_a_region(self) -> None:
        s = session(payload(region_fraction=[1.0, 0.0]))
        regions, loading = np.array(s.neurons.region), s.neurons["shared1_loading"]
        for name in set(regions):
            self.assertLess(np.ptp(loading[regions == name]), 1e-12)
        largest = max(set(regions), key=lambda r: np.sum(regions == r))
        self.assertGreater(np.std(s.neurons["shared2_loading"][regions == largest]), 0.05)

    def test_private_power_splits_into_fast_and_slow(self) -> None:
        n = session(payload()).neurons
        total = n["private_loading"] ** 2 + n["private_fast_loading"] ** 2
        np.testing.assert_allclose(n["private_fast_loading"] ** 2 / total, 0.7)
        self.assertTrue(np.all(n["private_fast_tau_s"] == 0.2) and np.all(n["private_slow_tau_s"] == 6.0))

    def test_session_is_deterministic(self) -> None:
        a, b = session(payload()), session(payload())
        np.testing.assert_array_equal(a.spikes.sample, b.spikes.sample)

    def test_malformed_blocks_are_refused(self) -> None:
        for change in ({"dynamics": "shared"}, {"dynamics": "private"}):
            body = payload()
            body["dynamics"][change["dynamics"]].popitem()
            with self.assertRaises(ValueError):
                validate_priors(body)
        body = payload()
        del body["dynamics"]["shared"]
        with self.assertRaises(ValueError):
            validate_priors(body)


def lively(ceiling: float) -> dict:
    """Payload with the strong bursts, adaptation and private fluctuations that broke the first ibl_v2 fit."""
    body = payload()
    body["global"].update({"burst_gain_mean": 2.5, "adapt_gain_mean": 3.7})
    for block in (*body["regions"].values(), *body["divisions"].values()):
        block.pop("burst_gain_mean", None)
        block.pop("adapt_gain_mean", None)
    body["session"].update({"burst_gamma_shape": 0.5, "burst_tau_ms": 9.5, "adapt_tau_ms": 12.5,
                            "burst_offspring_max": ceiling})
    body["dynamics"]["private"] = {**PRIVATE, "scale": 0.8, "ln_sd": 1.1, "fast_fraction": 0.9}
    return body


class RateContractTests(unittest.TestCase):
    def test_burst_ceiling_solves_its_definition(self) -> None:
        rate, tau_ms = np.array([0.5, 5.0, 50.0]), np.array([10.0, 10.0, 10.0])
        gain = burst_gain_ceiling(rate, tau_ms, 0.5)
        t = np.linspace(0.0, 0.5, 200001)
        for r, g in zip(rate, gain):
            extra = r * np.trapezoid(np.expm1(g * np.exp(-t / 0.01)), t)
            self.assertAlmostEqual(extra, 0.5, delta=0.01)
        self.assertTrue(np.all(np.diff(gain) < 0))

    def test_realised_rates_match_targets_with_bursts_and_fluctuations(self) -> None:
        s = session(lively(0.5), seed=1, duration_s=60.0)
        target = s.neurons["base_rate_hz"]
        realised = np.bincount(s.spikes.neuron_id, minlength=len(target)) / 60.0
        for lo, hi in ((1.0, 5.0), (5.0, 200.0)):
            band = (target >= lo) & (target < hi)
            self.assertGreater(band.sum(), 8)
            self.assertAlmostEqual(float(np.median(realised[band] / target[band])), 1.0, delta=0.1)
        self.assertLess(float((realised / np.maximum(target, 1.0)).max()), 2.5)

    def test_baseline_solver_is_exact_for_a_linear_response(self) -> None:
        drive = np.random.default_rng(0).normal(size=(3000, 2)) * 0.5
        base = solve_baseline(np.array([1.0, 6.0]), drive, np.zeros((3, 2)))
        np.testing.assert_allclose(np.exp(base + drive).mean(axis=0), [1.0, 6.0], rtol=1e-6)


class SharedStudyTests(unittest.TestCase):
    def test_rotation_keeps_the_log_rates_and_orders_factors(self) -> None:
        rng = np.random.default_rng(0)
        loadings, latent = rng.normal(size=(40, 2)), rng.normal(size=(500, 2)) @ np.array([[1.0, 0.4], [0.0, 0.7]])
        rotation, turned = canonical_rotation(loadings, latent)
        x = latent - latent.mean(axis=0)
        z = x @ np.linalg.inv(rotation).T
        np.testing.assert_allclose(z @ turned.T, x @ loadings.T, atol=1e-9)
        np.testing.assert_allclose(z.T @ z / len(z), np.eye(2), atol=1e-9)
        gram = turned.T @ turned
        self.assertLess(abs(gram[0, 1]), 1e-9)
        self.assertGreater(gram[0, 0], gram[1, 1])

    def test_between_region_fraction_recovers_a_known_split(self) -> None:
        rng = np.random.default_rng(1)
        regions = np.repeat(np.arange(200).astype(str), 10).astype(object)
        truth = np.repeat(rng.normal(0, np.sqrt(0.3), 200), 10) + rng.normal(0, np.sqrt(0.7), 2000)
        halves = [truth + rng.normal(0, 0.8, 2000) for _ in range(2)]
        self.assertAlmostEqual(between_region_fraction(*halves, regions), 0.3, delta=0.07)


if __name__ == "__main__":
    unittest.main()
