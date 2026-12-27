"""Updates of refine_v2: direction, bounds and what they leave alone. No data files are needed."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from simfactory.calibrate import refine_v2 as R
from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.prior_set import PriorSet, load_priors

HISTORY = {"refractory_ms": 2.3, "refractory_ln_sd": 0.2, "burst_tau_ms": 9.0, "burst_gamma_shape": 0.5,
           "adapt_tau_ms": 12.0, "adapt_tau_ln_sd": 0.6, "adapt_gamma_shape": 2.8, "burst_offspring_max": 0.5,
           "burst_gain_mean": 1.3, "adapt_gain_mean": 3.7, "scale": 1.0, "ln_sd": 0.9, "fast_fraction": 0.9,
           "fast_tau_s": 0.13, "slow_tau_s": 6.0}
FACTOR = {"sd_loading": {"median": 0.14}, "mean_loading": {"median": 0.03}, "between_region_fraction": {"median": 0.08}}
SAME = {"pc1_var_fraction_median": 0.1, "pair_corr_mean": 0.02, "loading_region_median": 0.2, "tau_global_s_median": 1.0,
        "ln_fano1s": 1.0, "burst_frac_mean": 0.1, "refr_ms_median": 2.0, "log10_rate_median": 0.3, "log10_rate_p10": -0.7,
        "log10_rate_p90": 1.1, "glm_move_spread": 0.1, "glm_stim_spread": 0.1, "glm_choice_spread": 0.1,
        "ln_drift_um_mean": 1.0}


def start() -> dict:
    payload = copy.deepcopy(load_priors("ibl_v1").payload)
    R.install(payload, HISTORY, [FACTOR, FACTOR])
    return payload


class AdjustTests(unittest.TestCase):
    def moved(self, **got: float) -> tuple[dict, dict]:
        before = start()
        after = copy.deepcopy(before)
        R.adjust(after, SAME, {**SAME, **got}, HISTORY["burst_gain_mean"])
        return before, after

    def test_a_perfect_match_changes_nothing(self) -> None:
        before, after = self.moved()
        self.assertEqual(before["dynamics"]["private"], after["dynamics"]["private"])
        for key, value in before["dynamics"]["shared"].items():
            np.testing.assert_allclose(after["dynamics"]["shared"][key], value, rtol=1e-12)
        self.assertAlmostEqual(before["global"]["burst_gain_mean"], after["global"]["burst_gain_mean"])

    def test_updates_go_towards_the_target(self) -> None:
        shared = lambda p, k: p["dynamics"]["shared"][k][0]  # noqa: E731
        before, after = self.moved(pc1_var_fraction_median=0.05, loading_region_median=0.1, ln_fano1s=0.5, burst_frac_mean=0.05)
        self.assertGreater(shared(after, "loading_sd"), shared(before, "loading_sd"))
        self.assertGreater(shared(after, "region_fraction"), shared(before, "region_fraction"))
        self.assertGreater(after["dynamics"]["private"]["scale"], before["dynamics"]["private"]["scale"])
        self.assertGreater(after["global"]["burst_gain_mean"], before["global"]["burst_gain_mean"])

    def test_parameters_stay_inside_their_bounds(self) -> None:
        payload = start()
        for _ in range(40):
            R.adjust(payload, SAME, {**SAME, "loading_region_median": 0.01, "burst_frac_mean": 0.001, "ln_fano1s": -2.0,
                                     "tau_global_s_median": 0.01}, HISTORY["burst_gain_mean"])
        shared = payload["dynamics"]["shared"]
        self.assertLessEqual(max(shared["region_fraction"]), 0.25)
        self.assertLessEqual(max(shared["tau_s"]), 3.0)
        self.assertLessEqual(shared["loading_sd"][1], shared["loading_sd"][0])
        self.assertAlmostEqual(payload["global"]["burst_gain_mean"], 2.6)
        self.assertAlmostEqual(payload["dynamics"]["private"]["scale"], 2.0)

    def test_only_the_missing_lower_tail_is_stretched(self) -> None:
        before, after = self.moved(log10_rate_p10=-0.2)
        self.assertGreater(after["session"]["log10_rate_lower_ratio"], 1.0)
        self.assertAlmostEqual(before["global"]["log10_rate_sd"], after["global"]["log10_rate_sd"])

    def test_loss_is_zero_only_for_a_match(self) -> None:
        self.assertEqual(R.loss(SAME, SAME), 0.0)
        self.assertGreater(R.loss(SAME, {**SAME, "ln_fano1s": 1.2}), 0.0)


class LowerTailTests(unittest.TestCase):
    def test_ratio_stretches_rates_below_the_centre_only(self) -> None:
        def rates(ratio: float) -> np.ndarray:
            payload = start()
            payload["session"]["log10_rate_lower_ratio"] = ratio
            session = generate_session(FactoryConfig(duration_s=0.1), 3, priors=PriorSet(payload, source="test"))
            return np.log10(session.neurons["base_rate_hz"])
        one, two = rates(1.0), rates(2.0)
        same = np.isclose(one, two)
        self.assertGreater(same.mean(), 0.2)
        self.assertGreater((~same).mean(), 0.2)
        self.assertTrue(np.all(two[~same] < one[~same]))


if __name__ == "__main__":
    unittest.main()
