"""Shared drive that falls off with distance: field statistics, estimator recovery, isolation of modes."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from simfactory.calibrate import covariance as C
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.latent import KNOT_UM, field_process, log_rate_drive
from simfactory.prior_set import PriorSet, load_priors, validate_priors
from simfactory.store import truth_arrays, truth_digest

LOCAL = {"tau_s": [0.03, 0.4], "loading_mean": [0.5, 0.35], "loading_cv": [0.6, 0.8], "wide_fraction": [0.2, 0.4],
         "length_um": [150.0, 300.0]}


def payload(**local: list) -> dict:
    body = copy.deepcopy(load_priors("ibl_v2").payload)
    body["latent_mode"] = "task_local"
    body["dynamics"]["local"] = {**LOCAL, **local}
    return body


def session(body: dict, seed: int = 3, duration_s: float = 2.0, **updates: object):
    return generate_session(FactoryConfig(duration_s=duration_s).with_updates(updates), seed,
                            priors=PriorSet(body, source="test"))


class FieldTests(unittest.TestCase):
    def test_variance_and_correlation(self) -> None:
        x = field_process(60000, 0.005, 0.05, 40, 200.0, np.random.default_rng(1))
        self.assertAlmostEqual(float(x.var()), 1.0, delta=0.03)
        lag = float(np.mean(x[:-10] * x[10:]))                       # 50 ms
        self.assertAlmostEqual(lag, np.exp(-1.0), delta=0.03)
        far = float(np.mean(x[:, :-5] * x[:, 5:]))                   # 200 um
        self.assertAlmostEqual(far, np.exp(-5 * KNOT_UM / 200.0), delta=0.03)

    def test_a_longer_field_starts_the_same(self) -> None:
        a = field_process(100, 0.005, 0.05, 10, 200.0, np.random.default_rng(1))
        b = field_process(300, 0.005, 0.05, 10, 200.0, np.random.default_rng(1))
        np.testing.assert_array_equal(a, b[:100])

    def test_drive_uses_the_field_at_the_neuron(self) -> None:
        s = session(payload())
        only = {k: (np.zeros_like(v) if k not in ("fast_loading", "slow_loading") else v) for k, v in s.neurons.columns.items()}
        neurons = type(s.neurons)(s.neurons.neuron_id, s.neurons.region, s.neurons.cell_class, s.neurons.xyz_um,
                                  s.neurons.ccf_um, only)
        drive = log_rate_drive(s.config, neurons, s.latent, s.behavior)
        i = len(neurons) // 2
        k = int(np.argmin(np.abs(s.latent.field_depth_um - neurons.xyz_um[i, 1])))
        expected = sum(neurons[f"{n}_loading"][i] * s.latent.fields[n][:, k] for n in ("fast", "slow"))
        np.testing.assert_allclose(drive[:, i], expected, atol=1e-5)

    def test_truth_contains_the_fields_and_is_reproducible(self) -> None:
        a, b = session(payload()), session(payload())
        self.assertEqual(truth_digest(a), truth_digest(b))
        self.assertIn("latent_field_fast", truth_arrays(a))
        self.assertNotIn("global", a.latent.values)

    def test_state_factor_has_loadings_of_both_signs(self) -> None:
        s = session(payload(state_tau_s=3.0, state_loading_sd=0.4))
        self.assertIn("state", s.latent.values)
        self.assertLess(s.neurons["state_loading"].min(), 0.0)
        self.assertGreater(s.neurons["state_loading"].max(), 0.0)
        np.testing.assert_array_equal(s.latent.fields["slow"], session(payload()).latent.fields["slow"])

    def test_private_fluctuations_can_shrink_with_rate(self) -> None:
        body, plain = payload(), payload()
        body["dynamics"]["private"]["rate_slope"] = 0.5
        a, b = (session(p).neurons for p in (body, plain))
        free = (a["private_loading"] < 0.5) & (b["private_loading"] < 0.5)      # away from the common upper limit
        np.testing.assert_allclose((a["private_loading"] / b["private_loading"])[free],
                                   (a["base_rate_hz"][free] / 3.0) ** -0.5, rtol=1e-9)

    def test_rate_floor_can_be_lowered(self) -> None:
        body = payload()
        body["session"]["rate_floor_hz"] = 0.005
        self.assertLess(session(body, **{"probe.kind": "np1_384"}).neurons["base_rate_hz"].min(), 0.05)

    def test_shared_gain_zero_removes_the_fields(self) -> None:
        s = session(payload(), **{"dynamics.shared_gain": 0.0})
        self.assertFalse(np.any(s.neurons["fast_loading"]) or np.any(s.neurons["slow_loading"]))

    def test_older_priors_have_no_fields(self) -> None:
        s = generate_session(FactoryConfig(duration_s=1.0, priors="ibl_v1"), 3)
        self.assertEqual(s.latent.fields, {})
        self.assertNotIn("fast_loading", s.neurons.columns)

    def test_priors_are_validated(self) -> None:
        body = payload()
        del body["dynamics"]["local"]
        with self.assertRaises(ValueError):
            validate_priors(body)
        with self.assertRaises(ValueError):
            validate_priors(payload(tau_s=[0.1]))


class CovarianceTests(unittest.TestCase):
    def test_estimator_recovers_a_known_covariance(self) -> None:
        rng = np.random.default_rng(5)
        n, dt = 60000, 0.005
        shared = field_process(n, dt, 0.4, 1, KNOT_UM, rng)[:, 0]
        rate = 8.0 * np.exp(0.4 * shared - 0.08)
        trains = []
        for _ in range(12):
            hit = np.flatnonzero(rng.random(n) < rate * dt)
            trains.append((hit + rng.random(hit.size)) * dt)
        out = C.covariance_sums(trains, np.arange(12) * 5.0, np.full(12, "A"), n * dt)
        cov = C.pooled([out])[1, 0]
        self.assertAlmostEqual(cov[0], np.exp(0.16) - 1.0, delta=0.05)
        self.assertLess(abs(cov[-1]), 0.05)

    def test_signed_sharing_sees_loadings_that_cancel_in_the_mean(self) -> None:
        rng = np.random.default_rng(7)
        n, dt = 60000, 0.005
        shared = field_process(n, dt, 2.0, 1, KNOT_UM, rng)[:, 0]
        def trains(gain: float) -> list[np.ndarray]:
            out = []
            for k in range(20):
                hit = np.flatnonzero(rng.random(n) < 8.0 * np.exp((-1) ** k * gain * shared) * dt)
                out.append((hit + rng.random(hit.size)) * dt)
            return out
        y = np.linspace(0, 3000, 20)
        with_state, without = (C.signed_sharing(trains(g), y, 300.0, 1.0) for g in (0.4, 0.0))
        self.assertGreater(with_state[1] / with_state[3], 0.05)
        self.assertLess(abs(without[1] / without[3]), 0.005)

    def test_independent_trains_give_zero(self) -> None:
        rng = np.random.default_rng(6)
        trains = [np.sort(rng.uniform(0, 300, 1500)) for _ in range(30)]
        out = C.covariance_sums(trains, np.linspace(0, 3000, 30), np.full(30, "A"), 300.0)
        self.assertLess(np.nanmax(np.abs(C.pooled([out])[1])), 0.03)


if __name__ == "__main__":
    unittest.main()
