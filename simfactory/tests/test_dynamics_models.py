"""Tests for simfactory.dynamics: planted-structure recovery, leakage guard, split-half estimator. Synthetic data only."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.linalg import solve_banded

from simfactory.dynamics import data as D
from simfactory.dynamics import models as M


def _synthetic(seed: int, n_bins: int, n_units: int, factor_sd: float, n_regions: int = 2,
               rate_hz: float = 8.0) -> dict[str, object]:
    """Poisson counts with an optional shared AR(1) factor. Covariates are the drift basis only."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_bins) * D.BIN_S
    drift, names = D.drift_columns(n_bins)
    phi = 0.995
    x = np.zeros(n_bins)
    x[0] = rng.standard_normal()
    eps = rng.standard_normal(n_bins) * np.sqrt(1 - phi * phi)
    for i in range(1, n_bins):
        x[i] = phi * x[i - 1] + eps[i]
    loadings = rng.normal(0.0, 0.8, n_units) * factor_sd
    base = np.log(rate_hz * D.BIN_S) + rng.normal(0, 0.2, n_units)
    eta = base[None, :] + x[:, None] * loadings[None, :]
    counts = rng.poisson(np.exp(eta)).astype(np.int64)
    region = tuple(f"R{u % n_regions}" for u in range(n_units))
    block, test, train = D.block_split(n_bins)
    return {"counts": counts, "cov": drift, "names": names, "group": tuple([D.GROUP_DRIFT] * drift.shape[1]),
            "region": region, "test": test, "train": train, "t": t, "x": x, "loadings": loadings}


def _ho(n_units: int) -> np.ndarray:
    return np.arange(n_units) % 2 == 1


class TestBlockSplit(unittest.TestCase):
    def test_test_and_training_bins_are_disjoint_and_gapped(self) -> None:
        block, test, train = D.block_split(20_000)
        self.assertFalse(np.any(test & train))
        gap = int(round(D.GAP_S / D.BIN_S))
        idx = np.flatnonzero(test)
        starts = idx[np.r_[True, np.diff(idx) > 1]]
        for s in starts[starts >= gap]:
            self.assertFalse(np.any(train[s - gap: s]))

    def test_history_valid_excludes_windows_touching_held_out_bins(self) -> None:
        _, test, train = D.block_split(5_000)
        valid = M.history_valid(train)
        lags = D.HISTORY_LAGS_BINS
        for t in np.flatnonzero(valid):
            if t >= lags:
                self.assertTrue(np.all(train[t - lags: t]))
        self.assertFalse(np.any(valid & test))


class TestPoissonAndBanded(unittest.TestCase):
    def test_banded_solve_matches_dense_solve(self) -> None:
        rng = np.random.default_rng(3)
        n, k = 25, 3
        c = rng.normal(0, 0.5, (5, k))
        eta0 = rng.normal(-1, 0.3, (n, 5))
        phi = np.array([0.9, 0.6, 0.97])
        link = np.ones(n - 1, dtype=bool)
        link[7] = False
        lam = np.exp(eta0 + rng.normal(size=(n, k)) @ c.T)
        h_data = np.einsum("tu,uj,ul->tjl", lam, c, c)
        qd = M._prior_diag(phi, link, n)
        ab = M._banded_hessian(h_data, qd, phi, link)
        dense = np.zeros((n * k, n * k))
        for t in range(n):
            dense[t * k:(t + 1) * k, t * k:(t + 1) * k] = h_data[t]
        for t in range(n):
            for j in range(k):
                dense[t * k + j, t * k + j] += qd[t, j]
        off = -phi / (1 - phi * phi)
        for t in np.flatnonzero(link):
            for j in range(k):
                dense[t * k + j, (t + 1) * k + j] += off[j]
                dense[(t + 1) * k + j, t * k + j] += off[j]
        b = rng.normal(size=n * k)
        np.testing.assert_allclose(solve_banded((k, k), ab, b), np.linalg.solve(dense, b), atol=1e-9)

    def test_prior_gradient_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(4)
        n, k, units = 15, 2, 4
        c = rng.normal(0, 0.5, (units, k))
        eta0 = rng.normal(-1, 0.2, (n, units))
        y = rng.poisson(np.exp(eta0)).astype(float)
        phi = np.array([0.8, 0.95])
        link = np.ones(n - 1, dtype=bool)
        x = rng.normal(0, 0.5, (n, k))
        grad = (y - np.exp(eta0 + x @ c.T)) @ c - M.prior_precision_times(x, phi, link)
        h = 1e-6
        num = np.zeros_like(x)
        for t in range(n):
            for j in range(k):
                e = np.zeros_like(x)
                e[t, j] = h
                num[t, j] = (M._penalised_obj(y, eta0, c, x + e, phi, link)
                             - M._penalised_obj(y, eta0, c, x - e, phi, link)) / (2 * h)
        np.testing.assert_allclose(grad, num, atol=1e-5)


class TestBitsAndLeak(unittest.TestCase):
    def test_constant_model_scores_zero_bits_per_spike(self) -> None:
        rng = np.random.default_rng(5)
        y = rng.poisson(0.3, size=(400, 6)).astype(float)
        lam = np.broadcast_to(y.mean(axis=0), y.shape).copy()
        score = M._score(y, lam, lam, "const")
        self.assertEqual(score["bits_per_spike"], 0.0)

    def test_permuting_held_out_test_spikes_leaves_prediction_unchanged(self) -> None:
        syn = _synthetic(seed=11, n_bins=4000, n_units=12, factor_sd=1.0)
        counts, test, train = syn["counts"], syn["test"], syn["train"]
        ho = _ho(12)
        fit = M.fit_model(syn["cov"], counts, train, syn["region"], syn["names"], syn["group"],
                          M.specs()["M2"], 1.0)
        y_a, lam_a, _ = M.cosmooth_arrays(syn["cov"], counts, train, test, fit, syn["names"], ho)
        perturbed = counts.copy()
        rng = np.random.default_rng(99)
        test_idx = np.flatnonzero(test)
        for u in np.flatnonzero(ho):
            perturbed[test_idx, u] = rng.permutation(perturbed[test_idx, u])
        y_b, lam_b, _ = M.cosmooth_arrays(syn["cov"], perturbed, train, test, fit, syn["names"], ho)
        np.testing.assert_array_equal(lam_a, lam_b)
        self.assertFalse(np.array_equal(y_a, y_b))

    def test_held_in_spikes_do_affect_the_latent_prediction(self) -> None:
        syn = _synthetic(seed=12, n_bins=4000, n_units=12, factor_sd=1.0)
        counts, test, train = syn["counts"], syn["test"], syn["train"]
        ho = _ho(12)
        fit = M.fit_model(syn["cov"], counts, train, syn["region"], syn["names"], syn["group"],
                          M.specs()["M2"], 1.0)
        _, lam_a, _ = M.cosmooth_arrays(syn["cov"], counts, train, test, fit, syn["names"], ho)
        changed = counts.copy()
        test_idx = np.flatnonzero(test)
        changed[test_idx, np.flatnonzero(~ho)[0]] += 5
        _, lam_b, _ = M.cosmooth_arrays(syn["cov"], changed, train, test, fit, syn["names"], ho)
        self.assertGreater(float(np.max(np.abs(lam_a - lam_b))), 0.0)


class TestPlantedStructure(unittest.TestCase):
    def test_shared_factor_is_detected_by_M2_and_not_when_absent(self) -> None:
        with_factor = _synthetic(seed=21, n_bins=6000, n_units=20, factor_sd=1.0)
        no_factor = _synthetic(seed=22, n_bins=6000, n_units=20, factor_sd=0.0)
        gains = {}
        for label, syn in (("factor", with_factor), ("none", no_factor)):
            ho = _ho(20)
            bits = {}
            for name in ("M1", "M2"):
                fit = M.fit_model(syn["cov"], syn["counts"], syn["train"], syn["region"], syn["names"], syn["group"],
                                  M.specs()[name], 1.0)
                bits[name] = M.cosmooth(syn["cov"], syn["counts"], syn["train"], syn["test"], fit, syn["names"],
                                        ho)["bits_per_spike"]
            gains[label] = bits["M2"] - bits["M1"]
        self.assertGreater(gains["factor"], 0.05)
        self.assertLess(gains["none"], 0.01)

    def test_latent_path_recovers_planted_factor(self) -> None:
        syn = _synthetic(seed=31, n_bins=6000, n_units=24, factor_sd=1.0)
        fit = M.fit_model(syn["cov"], syn["counts"], syn["train"], syn["region"], syn["names"], syn["group"],
                          M.specs()["M2"], 1.0)
        truth = syn["x"][fit.fit_bins]
        r = abs(np.corrcoef(fit.latent_train[:, 0], truth)[0, 1])
        self.assertGreater(r, 0.8)

    def test_stationary_simulation_matches_mean_rate(self) -> None:
        syn = _synthetic(seed=41, n_bins=6000, n_units=10, factor_sd=0.0, rate_hz=5.0)
        fit = M.fit_model(syn["cov"], syn["counts"], syn["train"], syn["region"], syn["names"], syn["group"],
                          M.specs()["M1"], 1.0)
        sim, capped = M.simulate(fit, syn["cov"], syn["names"], np.random.default_rng(0))
        self.assertEqual(capped, 0.0)
        ratio = sim.mean() / syn["counts"].mean()
        self.assertAlmostEqual(ratio, 1.0, delta=0.05)


def _ar_path(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    x = np.zeros(n)
    x[0] = rng.standard_normal()
    eps = rng.standard_normal(n) * np.sqrt(1 - phi * phi)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def _planted(seed: int, n_bins: int, n_units: int, global_sd: float = 0.0, region_sd: float = 0.0,
             dense_sd: float = 0.0, task_gain: float = 0.0, n_regions: int = 2) -> dict[str, object]:
    """Counts from drift + optional task kernels + optional planted factors (global, per region, dense k=2)."""
    rng = np.random.default_rng(seed)
    drift, dnames = D.drift_columns(n_bins)
    n_ev = max(n_bins // 25, 4)
    impulses = np.zeros(n_bins)
    impulses[rng.integers(0, n_bins, n_ev)] = 1.0
    task = D.event_kernel_columns(impulses)
    tnames = [f"task_k{j}" for j in range(task.shape[1])]
    task_w = rng.normal(0, task_gain, (n_units, task.shape[1])) if task_gain else np.zeros((n_units, task.shape[1]))
    region = tuple(f"R{u % n_regions}" for u in range(n_units))
    eta = np.log(8.0 * D.BIN_S) + rng.normal(0, 0.2, n_units)[None, :] + task @ task_w.T
    eta = eta + _ar_path(rng, n_bins, 0.99)[:, None] * rng.normal(0, global_sd, n_units)[None, :]
    if region_sd:
        for r in range(n_regions):
            members = np.array([g == f"R{r}" for g in region])
            eta[:, members] += _ar_path(rng, n_bins, 0.99)[:, None] * rng.normal(0, region_sd, members.sum())[None, :]
    factors = np.zeros((n_bins, 2))
    if dense_sd:
        factors = np.column_stack([_ar_path(rng, n_bins, 0.99), _ar_path(rng, n_bins, 0.97)])
        eta += factors @ rng.normal(0, dense_sd, (n_units, 2)).T
    counts = rng.poisson(np.exp(eta)).astype(np.int64)
    cov = np.column_stack([drift, task])
    names = dnames + tuple(tnames)
    group = tuple([D.GROUP_DRIFT] * drift.shape[1] + [D.GROUP_TASK] * task.shape[1])
    _, test, train = D.block_split(n_bins)
    return {"counts": counts, "cov": cov, "names": names, "group": group, "region": region,
            "test": test, "train": train, "factors": factors}


class TestEachModelRecoversPlantedStructure(unittest.TestCase):
    def _bits(self, syn: dict[str, object], name: str, ridge_latent: float = 300.0) -> float:
        fit = M.fit_model(syn["cov"], syn["counts"], syn["train"], syn["region"], syn["names"], syn["group"],
                          M.specs((2,))[name], 10.0, ridge_latent=ridge_latent)
        return M.cosmooth(syn["cov"], syn["counts"], syn["train"], syn["test"], fit, syn["names"],
                          _ho(syn["counts"].shape[1]))["bits_per_spike"]

    def test_M4_beats_M1_when_task_gain_is_planted(self) -> None:
        syn = _planted(seed=61, n_bins=6000, n_units=20, task_gain=0.8)
        self.assertGreater(self._bits(syn, "M4") - self._bits(syn, "M1"), 0.05)

    def test_M3_region_factors_beat_M2_only_when_region_factors_exist(self) -> None:
        with_region = _planted(seed=62, n_bins=6000, n_units=20, region_sd=1.0)
        self.assertGreater(self._bits(with_region, "M3") - self._bits(with_region, "M2"), 0.03)
        global_only = _planted(seed=63, n_bins=6000, n_units=20, global_sd=1.0)
        self.assertLess(self._bits(global_only, "M3") - self._bits(global_only, "M2"), 0.01)

    def test_M5_k2_recovers_two_planted_dense_factors(self) -> None:
        syn = _planted(seed=64, n_bins=6000, n_units=24, dense_sd=0.8)
        fit = M.fit_model(syn["cov"], syn["counts"], syn["train"], syn["region"], syn["names"], syn["group"],
                          M.specs((2,))["M5_k2"], 10.0, ridge_latent=30.0)
        self.assertEqual(fit.latent_train.shape[1], 2)
        truth = syn["factors"][fit.fit_bins]
        corr = np.abs(np.corrcoef(np.column_stack([truth, fit.latent_train]).T)[:2, 2:])
        self.assertGreater(float(corr.max(axis=1).min()), 0.6)
        self.assertGreater(self._bits(syn, "M5_k2", ridge_latent=30.0) - self._bits(syn, "M1"), 0.02)


class TestSplitHalfEstimator(unittest.TestCase):
    def test_split_half_sd_is_unbiased_under_noise_while_naive_sd_is_inflated(self) -> None:
        from simfactory.dynamics.compare import _split_half_sd

        rng = np.random.default_rng(51)
        true_sd, noise_sd, n_units, reps = 0.4, 0.3, 400, 300
        est, naive = [], []
        for _ in range(reps):
            c = rng.normal(0, true_sd, n_units)
            a = c + rng.normal(0, noise_sd, n_units)
            b = c + rng.normal(0, noise_sd, n_units)
            est.append(_split_half_sd(a, b) ** 2)
            naive.append(np.std(a, ddof=1) ** 2)
        self.assertAlmostEqual(float(np.mean(est)), true_sd ** 2, delta=0.01)
        self.assertGreater(float(np.mean(naive)), true_sd ** 2 + 0.05)


if __name__ == "__main__":
    unittest.main()
