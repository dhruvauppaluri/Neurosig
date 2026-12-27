from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from edge.simfactory.config import FactoryConfig
from edge.simfactory.dynamics.binning import bin_trains, train_test_split
from edge.simfactory.dynamics.cache import (
    assert_not_locked,
    iter_split_records,
    load_split_manifest,
    locked_identifiers,
)
from edge.simfactory.dynamics.metrics import poisson_loglik, ridge_decode
from edge.simfactory.dynamics.models import (
    fit_calibration_models,
    predict_model,
    simulate_model_counts,
)
from edge.simfactory.generate import generate_session
from edge.simfactory.latent import simulate_latent_model
from edge.simfactory.priors import placeholder_priors
from edge.simfactory.population import sample_neurons
from edge.simfactory.geometry import factory_probe
from edge.simfactory.seeds import rng_for


ROOT = Path(__file__).resolve().parents[2]


def _toy_session(n_units: int = 6, n_time: int = 80, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.4, size=(n_units, n_time)).astype(np.float64)
    t = (np.arange(n_time) + 0.5) * 0.05
    cov = {
        "stim": np.sin(t),
        "choice": np.sign(np.sin(t * 0.5)),
        "wheel_velocity": np.cos(t),
        "lick": (rng.random(n_time) < 0.1).astype(np.float64),
        "t_s": t,
    }
    regions = ["VISp" if i < 3 else "CA1" for i in range(n_units)]
    return {"counts": counts, "covariates": cov, "regions": regions}


class SplitGuardTests(unittest.TestCase):
    def test_locked_test_is_rejected(self) -> None:
        manifest = load_split_manifest()
        locked = manifest["locked_test"][0]
        with self.assertRaises(RuntimeError):
            assert_not_locked(locked, manifest)
        with self.assertRaises(RuntimeError):
            iter_split_records(manifest, "locked_test")
        ids = locked_identifiers(manifest)
        self.assertIn(locked["insertion_id"], ids)

    def test_validation_records_are_not_locked(self) -> None:
        manifest = load_split_manifest()
        rows = iter_split_records(manifest, "validation", loaded_only=True)
        self.assertGreaterEqual(len(rows), 5)
        locked = locked_identifiers(manifest)
        for row in rows:
            self.assertNotIn(row["insertion_id"], locked)
            self.assertEqual(row["split"], "validation")


class ModelOrderTests(unittest.TestCase):
    def test_required_models_run_in_order_on_toy_counts(self) -> None:
        sessions = [_toy_session(seed=1), _toy_session(seed=2)]
        fit = fit_calibration_models(sessions, bin_s=0.05)
        item = _toy_session(seed=9)
        train_end, _ = train_test_split(item["counts"].shape[1])
        names = [
            "independent_inhomogeneous_poisson",
            "shared_global_ar1",
            "global_region_ar1",
            "task_movement_glm",
        ]
        for name in names:
            pred = predict_model(
                name,
                item["counts"],
                item["regions"],
                item["covariates"],
                train_end,
                fit,
            )
            self.assertEqual(pred.shape, item["counts"].shape)
            held = item["counts"][:, train_end:]
            ll = poisson_loglik(held, pred[:, train_end:], 0.05)
            self.assertTrue(np.isfinite(ll["loglik"]))
            sim = simulate_model_counts(
                name,
                baseline_rates_hz=np.full(item["counts"].shape[0], 4.0),
                regions=item["regions"],
                n_time=item["counts"].shape[1],
                fit=fit,
                rng=np.random.default_rng(4),
                cov=item["covariates"],
            )
            self.assertEqual(sim.shape, item["counts"].shape)

    def test_independent_prediction_does_not_use_other_neurons(self) -> None:
        sessions = [_toy_session(seed=1)]
        fit = fit_calibration_models(sessions, bin_s=0.05)
        item = _toy_session(seed=5)
        train_end, _ = train_test_split(item["counts"].shape[1])
        pred_a = predict_model(
            "independent_inhomogeneous_poisson",
            item["counts"],
            item["regions"],
            item["covariates"],
            train_end,
            fit,
        )
        scrambled = item["counts"].copy()
        scrambled[1:] = scrambled[1:, ::-1]
        pred_b = predict_model(
            "independent_inhomogeneous_poisson",
            scrambled,
            item["regions"],
            item["covariates"],
            train_end,
            fit,
        )
        np.testing.assert_allclose(pred_a[0], pred_b[0])


class GeneratorBridgeTests(unittest.TestCase):
    def test_default_generator_still_runs(self) -> None:
        config = FactoryConfig(duration_s=0.12, n_neurons=4, n_background_units=1, chunk_samples=256)
        session = generate_session(config, seed=2)
        self.assertGreaterEqual(session.spikes.times_s.size, 0)
        self.assertEqual(session.provenance.get("dynamics_model"), "existing_generator")

    def test_each_required_model_keeps_neuron_identity(self) -> None:
        fit = {
            "independent_tau_s": 0.2,
            "independent_mod_scale": 0.3,
            "global_tau_s": 0.25,
            "region_tau_s": 0.25,
            "glm_beta_median": [0.0, 0.1, 0.1, 0.05, 0.02],
        }
        ids = None
        xyz = None
        for model in (
            "independent_inhomogeneous_poisson",
            "shared_global_ar1",
            "global_region_ar1",
            "task_movement_glm",
        ):
            config = FactoryConfig(
                duration_s=0.12,
                n_neurons=4,
                n_background_units=1,
                chunk_samples=256,
                extra={"dynamics_model": model, "dynamics_fit": fit},
            )
            session = generate_session(config, seed=2)
            current_ids = [neuron.neuron_id for neuron in session.neurons]
            current_xyz = [neuron.xyz_um for neuron in session.neurons]
            if ids is None:
                ids = current_ids
                xyz = current_xyz
            self.assertEqual(current_ids, ids)
            self.assertEqual(current_xyz, xyz)
            self.assertEqual(session.provenance.get("dynamics_model"), model)
            self.assertEqual(len(session.neurons), 5)

    def test_latent_model_shapes(self) -> None:
        rng = rng_for(7)
        probe = factory_probe(32, "linear32")
        neurons = sample_neurons(
            rng, probe, placeholder_priors(), n_neurons=4, n_background_units=1
        )
        latent = simulate_latent_model(
            rng,
            duration_s=0.1,
            latent_hz=200.0,
            neurons=neurons,
            table=placeholder_priors(),
            model="independent_inhomogeneous_poisson",
        )
        self.assertEqual(latent.dynamics_model, "independent_inhomogeneous_poisson")
        self.assertEqual(len(latent.neuron_factors), len(neurons))


class MetricHelperTests(unittest.TestCase):
    def test_ridge_decode_runs_without_sklearn(self) -> None:
        rng = np.random.default_rng(0)
        counts = rng.poisson(1.0, size=(5, 40)).astype(np.float64)
        target = counts[0] + 0.1 * rng.normal(size=40)
        result = ridge_decode(counts, target, 28)
        self.assertIsNotNone(result["r2"])

    def test_steinmetz_rate_attribute_below_one_is_a_period(self) -> None:
        rate_attr = 0.0004
        sample_rate_hz = rate_attr if rate_attr >= 1.0 else 1.0 / rate_attr
        self.assertAlmostEqual(sample_rate_hz, 2500.0)

    def test_bin_trains_counts_spikes(self) -> None:
        trains = [np.array([0.01, 0.06, 0.07]), np.array([0.02])]
        counts = bin_trains(trains, 0.10, 0.05)
        self.assertEqual(counts.shape, (2, 2))
        self.assertEqual(int(counts[0, 0]), 1)
        self.assertEqual(int(counts[0, 1]), 2)


if __name__ == "__main__":
    unittest.main()
