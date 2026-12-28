"""Poorly isolated clusters, gain shapes and background limits: present when the priors describe them, absent otherwise."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from simfactory.calibrate import refine_v4
from simfactory.config import FactoryConfig, ProbeConfig
from simfactory.generate import generate_session
from simfactory.population import HASH_AMPLITUDE_CLIP_UV, heavy_tailed
from simfactory.prior_set import PriorSet, load_priors, validate_priors

ROWS = [[0.0, float(np.log(40.0))], [1.0, float(np.log(90.0))]]        # 1 Hz with 40 uV, 10 Hz with 90 uV


def _payload(multiunit_per_mm: float = 150.0) -> dict:
    payload = copy.deepcopy(load_priors("ibl_v3").payload)
    payload["multiunit"] = {"rows": ROWS}
    for t in payload["trajectories"]:
        for s in t["segments"]:
            s.update(units_per_mm=30.0, multiunit_per_mm=multiunit_per_mm)
    return payload


def _session(payload: dict, seed: int = 5, **updates):
    config = FactoryConfig(duration_s=1.0, probe=ProbeConfig(kind="np1_384")).with_updates(updates)
    return generate_session(config, seed, priors=PriorSet(payload, source="test"))


class MultiunitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = _payload()
        cls.session = _session(cls.payload)

    def test_density_of_both_kinds(self) -> None:
        flag = self.session.neurons["multiunit"]
        self.assertTrue(set(flag.tolist()) == {0.0, 1.0})
        self.assertAlmostEqual(flag.sum() / (flag == 0).sum(), 5.0, delta=1.5)

    def test_rate_and_amplitude_come_from_the_same_cluster(self) -> None:
        n = self.session.neurons
        poor = n["multiunit"] == 1.0
        rate, amplitude = n["base_rate_hz"][poor], n["amplitude_uv"][poor]
        self.assertEqual(set(np.round(rate, 6)), {1.0, 10.0})
        np.testing.assert_allclose(amplitude, np.where(rate > 5, 90.0, 40.0))

    def test_well_isolated_neurons_do_not_depend_on_the_others(self) -> None:
        alone = _session(self.payload, **{"population.multiunit_scale": 0.0}).neurons
        keep = self.session.neurons["multiunit"] == 0.0
        self.assertEqual(len(alone), int(keep.sum()))
        for name in ("base_rate_hz", "amplitude_uv", "movement_gain", "fast_loading"):
            np.testing.assert_array_equal(alone[name], self.session.neurons[name][keep], err_msg=name)

    def test_older_priors_have_no_such_column(self) -> None:
        neurons = generate_session(FactoryConfig(duration_s=1.0), 5, priors=load_priors("ibl_v3")).neurons
        self.assertNotIn("multiunit", neurons.columns)
        self.assertFalse(neurons["multiunit"].any())

    def test_bad_blocks_are_refused(self) -> None:
        for change in ({"multiunit": {"rows": [[1.0]]}}, {"multiunit": {"rows": [[1.0, float("nan")]]}}):
            with self.assertRaises(ValueError):
                validate_priors({**self.payload, **change})
        wrong = copy.deepcopy(self.payload)
        wrong["dynamics"]["tuning"]["movment_tail"] = 0.1
        with self.assertRaises(ValueError):
            validate_priors(wrong)


class BackgroundTest(unittest.TestCase):
    def test_limits_of_background_amplitudes(self) -> None:
        payload = copy.deepcopy(load_priors("ibl_v3").payload)
        self.assertLessEqual(_session(payload).hash_units.amplitude_uv.max(), HASH_AMPLITUDE_CLIP_UV[1])
        payload["session"].update(hash_amplitude_min_uv=20.0, hash_amplitude_max_uv=60.0)
        amplitude = _session(payload).hash_units.amplitude_uv
        self.assertGreaterEqual(amplitude.min(), 20.0)
        self.assertGreater(amplitude.max(), HASH_AMPLITUDE_CLIP_UV[1])
        self.assertLessEqual(amplitude.max(), 60.0)


class GainShapeTest(unittest.TestCase):
    def test_skew(self) -> None:
        z = np.random.default_rng(1).standard_normal(20_000)
        np.testing.assert_array_equal(heavy_tailed(z, 0.1), heavy_tailed(z, 0.1, 0.0))
        np.testing.assert_allclose(heavy_tailed(z, 0.1, 1e-7), heavy_tailed(z, 0.1), rtol=1e-5, atol=1e-8)
        lo, hi = np.quantile(heavy_tailed(z, 0.1, 0.4), (0.1, 0.9))
        self.assertGreater(hi, -1.3 * lo)

    def test_each_gain_has_its_own_shape(self) -> None:
        base = load_priors("ibl_v3").payload
        start = refine_v4.gain_values(base, np.zeros(len(refine_v4.GAINS)))
        self.assertEqual(start["stim_tail"], base["dynamics"]["tuning"]["tail"])
        changed = refine_v4.install_gains(base, {**start, "movement_skew": 0.0, "stim_tail": 0.5})
        a, b = (_session(copy.deepcopy(p)).neurons for p in (base, changed))
        np.testing.assert_allclose(a["movement_gain"], b["movement_gain"], rtol=1e-9)
        np.testing.assert_allclose(a["choice_gain"], b["choice_gain"], rtol=1e-9)
        self.assertGreater(b["stim_gain"].std(), 1.05 * a["stim_gain"].std())    # the maximum is held by the peak rate


if __name__ == "__main__":
    unittest.main()
