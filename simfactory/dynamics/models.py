"""Latent-dynamics count models: Poisson GLMs with optional shared latent factors and own-spike history.

Model ladder (see ``SPECS``):

* ``M1``  per-unit Poisson with the drift basis only (no coupling).
* ``M2``  M1 + one global AR(1) factor loaded by every unit.
* ``M3``  M1 + global factor + one AR(1) factor per region (units load on their own region only).
* ``M4``  per-unit Poisson with task covariates (stimulus, choice, movement onset, feedback, wheel) and optional
          own-spike history. No latent.
* ``M4b`` M4 + the M3 factors.
* ``M5k`` M4 covariates + k dense AR(1) factors shared by all units (linear dynamical system, k in {2, 5, 10}).

Latent fitting is alternating maximisation of the penalised Poisson log-likelihood, not EM:

1. given the latent path X, each unit's coefficients (shared design, own history, loadings on its allowed factors)
   are fitted by a few warm-started Newton steps on the Poisson log-likelihood with a ridge penalty;
2. given the coefficients, the latent path is the MAP estimate under independent stationary AR(1) priors (unit
   variance, time constant from ``phi``), found by Newton steps. The Hessian is block-tridiagonal in time with
   k x k blocks and is solved with ``scipy.linalg.solve_banded``;
3. ``phi`` is refreshed from the lag-1 autocorrelation of the MAP path.

Only training bins enter ``fit_model``. ``cosmooth`` infers the latent on held-out time blocks from the held-in
units only and predicts the held-out units; their spikes never enter their own prediction.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import solve_banded
from scipy.signal import lfilter

from simfactory.dynamics import data as D

LOG_RATE_CLIP = 30.0
RIDGE_DRIFT = 1e-3
RIDGE_HIST = 10.0
RIDGE_LATENT = 1.0             # default ridge on latent loadings; chosen on calibration insertions (see compare)
NEWTON_UNIT_STEPS = 3
NEWTON_LATENT_STEPS = 3
OUTER_ITERATIONS = 3
FINAL_UNIT_STEPS = 6
PHI_BOUNDS = (0.2, 0.999)
MIN_UNITS_REGION_FACTOR = 3
LN2 = math.log(2.0)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    use_task: bool
    factors: str                 # "none" | "global" | "global_region" | "dense"
    k_dense: int = 0
    use_history: bool = False

    @property
    def n_dense(self) -> int:
        return self.k_dense if self.factors == "dense" else 0


def specs(k_values: tuple[int, ...] = (2, 5, 10)) -> dict[str, ModelSpec]:
    out = {
        "M1": ModelSpec("M1", use_task=False, factors="none"),
        "M2": ModelSpec("M2", use_task=False, factors="global"),
        "M3": ModelSpec("M3", use_task=False, factors="global_region"),
        "M4": ModelSpec("M4", use_task=True, factors="none"),
        "M4b": ModelSpec("M4b", use_task=True, factors="global_region"),
    }
    for k in k_values:
        out[f"M5_k{k}"] = ModelSpec(f"M5_k{k}", use_task=True, factors="dense", k_dense=k)
    return out


def with_history(spec: ModelSpec) -> ModelSpec:
    return ModelSpec(spec.name + "_hist", spec.use_task, spec.factors, spec.k_dense, use_history=True)


@dataclass
class FitResult:
    name: str
    shared_names: tuple[str, ...]
    b_shared: np.ndarray            # [U, P]
    b_hist: np.ndarray | None       # [U, H]
    loadings: np.ndarray            # [U, K] (zero where the unit does not load on the factor)
    factor_names: tuple[str, ...]
    factor_mask: np.ndarray         # [U, K] bool
    phi: np.ndarray                 # [K]
    latent_train: np.ndarray        # [n_fit, K] MAP latent on the fitting bins
    fit_bins: np.ndarray            # [n_fit] indices of the fitting bins
    runtime_s: float
    params_per_unit: float
    ridge_task: float
    n_fit_bins: int
    converged_outer: int = 0
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ Poisson GLM


def _poisson_newton(y: np.ndarray, design: np.ndarray, ridge: np.ndarray, beta: np.ndarray, steps: int) -> np.ndarray:
    """Penalised Poisson IRLS (Newton) with step halving on the penalised log-likelihood."""
    beta = beta.astype(np.float64).copy()

    def pen_ll(b: np.ndarray) -> float:
        eta = np.clip(design @ b, -LOG_RATE_CLIP, LOG_RATE_CLIP)
        return float(np.sum(y * eta - np.exp(eta)) - 0.5 * np.sum(ridge * b * b))

    for _ in range(steps):
        eta = np.clip(design @ beta, -LOG_RATE_CLIP, LOG_RATE_CLIP)
        mu = np.exp(eta)
        grad = design.T @ (y - mu) - ridge * beta
        hess = (design * mu[:, None]).T @ design + np.diag(ridge + 1e-9)
        step = np.linalg.solve(hess, grad)
        base = pen_ll(beta)
        scale = 1.0
        while scale > 1.0 / 64.0:
            if pen_ll(beta + scale * step) >= base - 1e-10:
                break
            scale *= 0.5
        beta = beta + scale * step
    return beta


def poisson_ll(y: np.ndarray, lam: np.ndarray) -> float:
    """Poisson log-likelihood up to the log(y!) constant (same constant for every model)."""
    return float(np.sum(y * np.log(np.maximum(lam, 1e-300)) - lam))


# ------------------------------------------------------------------ AR(1) prior and banded MAP


def _prior_diag(phi: np.ndarray, link: np.ndarray, n: int) -> np.ndarray:
    """[n, K] precision diagonal of independent stationary AR(1) chains; ``link[t]`` joins bins t and t+1."""
    left = np.zeros(n, dtype=bool)
    right = np.zeros(n, dtype=bool)
    if n > 1:
        left[1:] = link
        right[:-1] = link
    p2 = phi * phi
    end = 1.0 / (1.0 - p2)
    interior = (1.0 + p2) / (1.0 - p2)
    out = np.where((left & right)[:, None], interior[None, :],
                   np.where((left | right)[:, None], end[None, :], 1.0))
    return out


def prior_precision_times(x: np.ndarray, phi: np.ndarray, link: np.ndarray) -> np.ndarray:
    """Q @ x for the stacked AR(1) precision (no data term)."""
    n = x.shape[0]
    qd = _prior_diag(phi, link, n)
    off = -phi / (1.0 - phi * phi)
    out = qd * x
    if n > 1:
        lk = link[:, None].astype(np.float64)
        out[:-1] += off[None, :] * lk * x[1:]
        out[1:] += off[None, :] * lk * x[:-1]
    return out


def prior_quadratic(x: np.ndarray, phi: np.ndarray, link: np.ndarray) -> float:
    qd = _prior_diag(phi, link, x.shape[0])
    off = -phi / (1.0 - phi * phi)
    quad = float(np.sum(qd * x * x))
    if x.shape[0] > 1:
        quad += 2.0 * float(np.sum(off[None, :] * link[:, None] * x[:-1] * x[1:]))
    return quad


def _banded_hessian(h_data: np.ndarray, qdiag: np.ndarray, phi: np.ndarray, link: np.ndarray) -> np.ndarray:
    """Banded storage (2K+1, n*K) of the block-tridiagonal Hessian; index = t*K + j."""
    n, k, _ = h_data.shape
    ab = np.zeros((2 * k + 1, n * k))
    t = np.arange(n)
    for j in range(k):
        for ell in range(k):
            diag = h_data[:, j, ell] + (qdiag[:, j] if j == ell else 0.0)
            ab[k + j - ell, t * k + ell] = diag
    off = -phi / (1.0 - phi * phi)
    links = np.flatnonzero(link)
    for j in range(k):
        ab[0, (links + 1) * k + j] = off[j]
        ab[2 * k, links * k + j] = off[j]
    return ab


def _penalised_obj(y: np.ndarray, eta0: np.ndarray, c: np.ndarray, x: np.ndarray, phi: np.ndarray,
                   link: np.ndarray) -> float:
    eta = np.clip(eta0 + x @ c.T, -LOG_RATE_CLIP, LOG_RATE_CLIP)
    lam = np.exp(eta)
    return poisson_ll(y, lam) - 0.5 * prior_quadratic(x, phi, link)


def map_latent(y: np.ndarray, eta0: np.ndarray, c: np.ndarray, x0: np.ndarray, phi: np.ndarray, link: np.ndarray,
               steps: int) -> np.ndarray:
    """MAP latent path [n, K] given counts y [n, U], fixed offsets eta0 [n, U] and loadings c [U, K].

    Newton with step halving on the penalised log-likelihood. ``link[t]`` couples bins t and t+1 (False breaks
    the chain, so each contiguous run gets its own stationary start).
    """
    x = x0.astype(np.float64).copy()
    n, k = x.shape
    if k == 0:
        return x
    for _ in range(steps):
        eta = np.clip(eta0 + x @ c.T, -LOG_RATE_CLIP, LOG_RATE_CLIP)
        lam = np.exp(eta)
        grad = (y - lam) @ c - prior_precision_times(x, phi, link)
        h_data = np.einsum("tu,uj,ul->tjl", lam, c, c, optimize=True)
        qdiag = _prior_diag(phi, link, n)
        ab = _banded_hessian(h_data, qdiag, phi, link)
        delta = solve_banded((k, k), ab, grad.reshape(-1)).reshape(n, k)
        base = _penalised_obj(y, eta0, c, x, phi, link)
        scale = 1.0
        while scale > 1.0 / 32.0:
            cand = x + scale * delta
            if _penalised_obj(y, eta0, c, cand, phi, link) >= base - 1e-10:
                break
            scale *= 0.5
        x = x + scale * delta
    return x


def _phi_from_latent(x: np.ndarray, link: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape[1])
    for j in range(x.shape[1]):
        a = x[:-1, j][link]
        b = x[1:, j][link]
        den = float(np.sum(x[:, j] ** 2))
        num = float(np.sum(a * b))
        val = num / den if den > 0 else PHI_BOUNDS[0]
        out[j] = min(max(val, PHI_BOUNDS[0]), PHI_BOUNDS[1])
    return out


def _initial_latent(z: np.ndarray, spec: ModelSpec, region: np.ndarray, factor_mask: np.ndarray) -> np.ndarray:
    """PCA scores of z-scored sqrt counts (global: all units; region: that region's units; dense: top-k PCs)."""
    n, k_total = z.shape[0], factor_mask.shape[1]
    x = np.zeros((n, k_total))
    col = 0
    if spec.factors == "dense":
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        k = min(spec.k_dense, vt.shape[0])
        x[:, :k] = z @ vt[:k].T
        return _unit_var(x)
    if spec.factors in ("global", "global_region"):
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        x[:, 0] = z @ vt[0]
        col = 1
    if spec.factors == "global_region":
        for reg in sorted(set(region)):
            members = np.array([r == reg for r in region])
            if members.sum() < MIN_UNITS_REGION_FACTOR:
                continue
            _, _, vt = np.linalg.svd(z[:, members], full_matrices=False)
            x[:, col] = z[:, members] @ vt[0]
            col += 1
    return _unit_var(x[:, :col]) if col else np.zeros((n, 0))


def _unit_var(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - x.mean(axis=0)) / sd


def factor_layout(spec: ModelSpec, region: tuple[str, ...], n_units: int) -> tuple[tuple[str, ...], np.ndarray]:
    """Factor names and the [U, K] allowed-factor mask for a spec (region factors only for regions with >= 3 units)."""
    if spec.factors == "none":
        return (), np.zeros((n_units, 0), dtype=bool)
    if spec.factors == "dense":
        names = tuple(f"dense{j}" for j in range(spec.k_dense))
        return names, np.ones((n_units, spec.k_dense), dtype=bool)
    names = ["global"]
    mask = [np.ones(n_units, dtype=bool)]
    if spec.factors == "global_region":
        arr = np.asarray(region, dtype=object)
        for reg in sorted(set(region)):
            members = arr == reg
            if members.sum() < MIN_UNITS_REGION_FACTOR:
                continue
            names.append(f"region:{reg}")
            mask.append(members)
    return tuple(names), np.column_stack(mask)


def _shared_columns(cov_group: tuple[str, ...], cov_names: tuple[str, ...], use_task: bool) -> np.ndarray:
    keep = [g == D.GROUP_DRIFT or (use_task and g == D.GROUP_TASK) for g in cov_group]
    return np.flatnonzero(np.asarray(keep))


def _shared_ridge(names: tuple[str, ...], ridge_task: float) -> np.ndarray:
    out = np.zeros(len(names))
    for i, name in enumerate(names):
        if name.startswith("drift_rbf"):
            out[i] = RIDGE_DRIFT
        elif name.startswith("drift"):
            out[i] = 0.0
        else:
            out[i] = ridge_task
    return out


def history_for_units(counts: np.ndarray) -> np.ndarray:
    """[T, U, H] causal own-spike history for all units (uses only bins before each t)."""
    t_len, n_units = counts.shape
    out = None
    for u in range(n_units):
        h = D.history_columns(counts[:, u])
        if out is None:
            out = np.empty((t_len, n_units, h.shape[1]))
        out[:, u, :] = h
    return out


def history_valid(train: np.ndarray) -> np.ndarray:
    """True where the whole history window (bins t-L..t-1) lies inside training bins, so that no history feature
    of a fitting bin reads a held-out or gap bin."""
    lags = D.HISTORY_LAGS_BINS
    bad = (~train).astype(np.float64)
    shifted = np.concatenate([[0.0], bad[:-1]]) if bad.size else bad
    prev_bad = np.convolve(shifted, np.ones(lags))[: bad.size] > 0.5
    return train & ~prev_bad


# ------------------------------------------------------------------ fitting


def fit_model(cov: np.ndarray, counts: np.ndarray, train: np.ndarray, region: tuple[str, ...],
              cov_names: tuple[str, ...], cov_group: tuple[str, ...], spec: ModelSpec, ridge_task: float,
              hist_all: np.ndarray | None = None, ridge_latent: float = RIDGE_LATENT) -> FitResult:
    """Fit one model on the training bins of one insertion. Parameters are per insertion."""
    t0 = time.perf_counter()
    shared_idx = _shared_columns(cov_group, cov_names, spec.use_task)
    shared_names = tuple(cov_names[i] for i in shared_idx)
    ridge_sh = _shared_ridge(shared_names, ridge_task)
    fit_bins = np.flatnonzero(history_valid(train) if spec.use_history else train)
    n_fit, n_units = fit_bins.size, counts.shape[1]
    if n_fit < 50:
        raise ValueError(f"{spec.name}: only {n_fit} fitting bins")
    y = counts[fit_bins].astype(np.float64)
    zs = cov[np.ix_(fit_bins, shared_idx)]
    link = np.diff(fit_bins) == 1
    h_all = hist_all[fit_bins] if spec.use_history else None
    n_hist = h_all.shape[2] if h_all is not None else 0
    names, mask = factor_layout(spec, region, n_units)
    k = mask.shape[1]

    b_sh = np.zeros((n_units, shared_idx.size))
    b_sh[:, 0] = np.log(np.maximum(y.mean(axis=0), 1e-3))
    b_h = np.zeros((n_units, n_hist)) if spec.use_history else None
    c = np.zeros((n_units, k))
    phi = np.full(k, 0.9)
    x = np.zeros((n_fit, k))
    if k:
        z = np.sqrt(y)
        z = (z - z.mean(axis=0)) / np.where(z.std(axis=0) > 0, z.std(axis=0), 1.0)
        x = _initial_latent(z, spec, region, mask)
        phi = np.full(k, 0.9)

    def unit_fit(u: int, steps: int) -> None:
        cols = [zs]
        ridge = [ridge_sh]
        if h_all is not None:
            cols.append(h_all[:, u, :])
            ridge.append(np.full(n_hist, RIDGE_HIST))
        allowed = np.flatnonzero(mask[u]) if k else np.zeros(0, dtype=np.int64)
        if allowed.size:
            cols.append(x[:, allowed])
            ridge.append(np.full(allowed.size, ridge_latent))
        design = np.column_stack(cols)
        parts = [b_sh[u]] + ([b_h[u]] if b_h is not None else []) + ([c[u, allowed]] if allowed.size else [])
        start = np.concatenate(parts)
        beta = _poisson_newton(y[:, u], design, np.concatenate(ridge), start, steps)
        b_sh[u] = beta[: shared_idx.size]
        pos = shared_idx.size
        if b_h is not None:
            b_h[u] = beta[pos: pos + n_hist]
            pos += n_hist
        if allowed.size:
            c[u, allowed] = beta[pos: pos + allowed.size]

    outer_done = 0
    if k == 0:
        for u in range(n_units):
            unit_fit(u, FINAL_UNIT_STEPS)
    else:
        for it in range(OUTER_ITERATIONS):
            for u in range(n_units):
                unit_fit(u, NEWTON_UNIT_STEPS)
            eta0 = _offsets(zs, b_sh, h_all, b_h)
            x = map_latent(y, eta0, c, x, phi, link, NEWTON_LATENT_STEPS)
            phi = _phi_from_latent(x, link)
            outer_done = it + 1
        for u in range(n_units):
            unit_fit(u, FINAL_UNIT_STEPS)
        eta0 = _offsets(zs, b_sh, h_all, b_h)
        x = map_latent(y, eta0, c, x, phi, link, 2 * NEWTON_LATENT_STEPS)
        phi = _phi_from_latent(x, link)

    n_params = shared_idx.size + n_hist + (int(mask[0].sum()) if k else 0)
    return FitResult(
        name=spec.name, shared_names=shared_names, b_shared=b_sh, b_hist=b_h, loadings=c, factor_names=names,
        factor_mask=mask, phi=phi, latent_train=x, fit_bins=fit_bins, runtime_s=time.perf_counter() - t0,
        params_per_unit=float(n_params), ridge_task=float(ridge_task), n_fit_bins=int(n_fit),
        notes=[f"ridge_latent={ridge_latent}"],
        converged_outer=outer_done,
    )


def _offsets(zs: np.ndarray, b_sh: np.ndarray, h_all: np.ndarray | None, b_h: np.ndarray | None) -> np.ndarray:
    eta = zs @ b_sh.T
    if h_all is not None and b_h is not None:
        eta = eta + np.einsum("tuh,uh->tu", h_all, b_h)
    return eta


# ------------------------------------------------------------------ prediction


def predict_log_rate(fit: FitResult, cov: np.ndarray, cov_names: tuple[str, ...], bins: np.ndarray,
                     units: np.ndarray, latent: np.ndarray | None, hist: np.ndarray | None = None) -> np.ndarray:
    """Log expected count per bin [len(bins), len(units)] from fitted coefficients and a latent path on ``bins``.

    Columns are matched by name to ``fit.shared_names``, so the design used here is the one that was fitted.
    """
    index = {n: i for i, n in enumerate(cov_names)}
    shared_idx = np.array([index[n] for n in fit.shared_names], dtype=np.int64)
    eta = cov[np.ix_(bins, shared_idx)] @ fit.b_shared[units].T
    if hist is not None and fit.b_hist is not None:
        eta = eta + np.einsum("tuh,uh->tu", hist[bins][:, units, :], fit.b_hist[units])
    if latent is not None and latent.shape[1]:
        eta = eta + latent @ fit.loadings[units].T
    return eta


def _links(bins: np.ndarray) -> np.ndarray:
    return np.diff(bins) == 1


def cosmooth_arrays(cov: np.ndarray, counts: np.ndarray, train: np.ndarray, test: np.ndarray, fit: FitResult,
                    cov_names: tuple[str, ...], heldout: np.ndarray, steps: int = 10
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(counts, predicted rate, constant rate) of the held-out units on held-out bins.

    The latent is inferred on held-out bins from the held-in units only; held-out units' own test counts are not
    read anywhere in this path. History-free fits only.
    """
    if fit.b_hist is not None:
        raise ValueError("co-smoothing is defined for history-free fits; use onestep_history for history fits")
    test_bins = np.flatnonzero(test)
    ho = np.flatnonzero(heldout)
    hi = np.flatnonzero(~heldout)
    y_ho = counts[np.ix_(test_bins, ho)].astype(np.float64)
    y_in = counts[np.ix_(test_bins, hi)].astype(np.float64)
    link = _links(test_bins)
    k = fit.loadings.shape[1]
    x_test = None
    if k:
        eta_in = predict_log_rate(fit, cov, cov_names, test_bins, hi, None)
        x_test = map_latent(y_in, eta_in, fit.loadings[hi], np.zeros((test_bins.size, k)), fit.phi, link, steps)
    eta_ho = predict_log_rate(fit, cov, cov_names, test_bins, ho, x_test)
    lam_ho = np.exp(np.clip(eta_ho, -LOG_RATE_CLIP, LOG_RATE_CLIP))
    rate = counts[np.ix_(np.flatnonzero(train), ho)].mean(axis=0)
    lam_const = np.broadcast_to(np.maximum(rate, 1e-6), y_ho.shape)
    return y_ho, lam_ho, lam_const


def cosmooth(cov: np.ndarray, counts: np.ndarray, train: np.ndarray, test: np.ndarray, fit: FitResult,
             cov_names: tuple[str, ...], heldout: np.ndarray, steps: int = 10) -> dict[str, Any]:
    """Co-smoothing score (bits/spike of held-out units relative to a constant rate on the same units and bins)."""
    y_ho, lam_ho, lam_const = cosmooth_arrays(cov, counts, train, test, fit, cov_names, heldout, steps)
    return _score(y_ho, lam_ho, lam_const, fit.name)


def onestep_history(cov: np.ndarray, counts: np.ndarray, train: np.ndarray, test: np.ndarray, fit: FitResult,
                    cov_names: tuple[str, ...], heldout: np.ndarray, hist_all: np.ndarray,
                    steps: int = 10) -> dict[str, Any]:
    """History-allowed one-step prediction for held-out units (own past counts enter; current bin does not).

    The latent is still the co-smoothing latent inferred from held-in units (non-causal over the test block).
    """
    test_bins = np.flatnonzero(test)
    ho = np.flatnonzero(heldout)
    hi = np.flatnonzero(~heldout)
    y_ho = counts[np.ix_(test_bins, ho)].astype(np.float64)
    y_in = counts[np.ix_(test_bins, hi)].astype(np.float64)
    link = _links(test_bins)
    k = fit.loadings.shape[1]
    x_test = None
    if k:
        eta_in = predict_log_rate(fit, cov, cov_names, test_bins, hi, None, hist=hist_all)
        x_test = map_latent(y_in, eta_in, fit.loadings[hi], np.zeros((test_bins.size, k)), fit.phi, link, steps)
    eta_ho = predict_log_rate(fit, cov, cov_names, test_bins, ho, x_test, hist=hist_all)
    lam_ho = np.exp(np.clip(eta_ho, -LOG_RATE_CLIP, LOG_RATE_CLIP))
    rate = counts[np.ix_(np.flatnonzero(train), ho)].mean(axis=0)
    lam_const = np.broadcast_to(np.maximum(rate, 1e-6), y_ho.shape)
    return _score(y_ho, lam_ho, lam_const, fit.name)


def _score(y: np.ndarray, lam: np.ndarray, lam_const: np.ndarray, name: str) -> dict[str, Any]:
    ll_model = poisson_ll(y, lam)
    ll_const = poisson_ll(y, lam_const)
    n_spk = float(y.sum())
    bits = (ll_model - ll_const) / (n_spk * LN2) if n_spk > 0 else float("nan")
    return {"model": name, "bits_per_spike": float(bits), "ll_model": ll_model, "ll_const": ll_const,
            "n_spikes": n_spk, "n_bins": int(y.shape[0]), "n_units": int(y.shape[1])}


# ------------------------------------------------------------------ simulation


MAX_SIM_COUNT_PER_BIN = 4.0     # 80 spikes/s: rate cap in simulation; the fraction of capped rates is reported


def simulate(fit: FitResult, cov: np.ndarray, cov_names: tuple[str, ...], rng: np.random.Generator
             ) -> tuple[np.ndarray, float]:
    """Counts [T, U] drawn from the fitted model over the whole analysed grid with the real covariates.

    Latent factors are drawn from their stationary AR(1) prior with the fitted ``phi``; own-spike history (if any)
    is generated sequentially from the synthetic counts. Expected counts per bin are capped at
    ``MAX_SIM_COUNT_PER_BIN``. Returns (counts, fraction of unit-bins at the cap).
    """
    t_len, n_units = cov.shape[0], fit.b_shared.shape[0]
    bins = np.arange(t_len)
    k = fit.loadings.shape[1]
    x = np.zeros((t_len, k))
    for j in range(k):
        phi = float(fit.phi[j])
        eps = rng.standard_normal(t_len)
        x0 = rng.standard_normal()
        x[:, j], _ = lfilter([math.sqrt(1.0 - phi * phi)], [1.0, -phi], eps, zi=[phi * x0])
        x[0, j] = x0
    base = predict_log_rate(fit, cov, cov_names, bins, np.arange(n_units), x if k else None)
    cap_log = math.log(MAX_SIM_COUNT_PER_BIN)
    out = np.zeros((t_len, n_units), dtype=np.int64)
    capped = 0
    if fit.b_hist is None:
        eta = np.minimum(base, cap_log)
        capped = int(np.sum(base > cap_log))
        out[:] = rng.poisson(np.exp(np.clip(eta, -LOG_RATE_CLIP, LOG_RATE_CLIP)))
        return out, capped / float(t_len * n_units)
    lags = D.HISTORY_LAGS_BINS
    basis = D.history_basis()
    ring = np.zeros((lags, n_units))
    for t in range(t_len):
        h = ring.T @ basis                       # [U, H]: sum_l y[t-l] basis[l-1]
        eta = base[t] + np.sum(h * fit.b_hist, axis=1)
        capped += int(np.sum(eta > cap_log))
        y_t = rng.poisson(np.exp(np.clip(np.minimum(eta, cap_log), -LOG_RATE_CLIP, LOG_RATE_CLIP)))
        out[t] = y_t
        ring = np.roll(ring, 1, axis=0)
        ring[0] = y_t
    return out, capped / float(t_len * n_units)


# ------------------------------------------------------------------ split-half refits (priors)


def refit_fixed_latent(cov: np.ndarray, counts: np.ndarray, bins: np.ndarray, spec: ModelSpec,
                       shared_names: tuple[str, ...], cov_names: tuple[str, ...], ridge_task: float,
                       latent: np.ndarray | None, mask: np.ndarray | None,
                       hist_all: np.ndarray | None = None, steps: int = 8,
                       ridge_latent: float = RIDGE_LATENT) -> dict[str, np.ndarray]:
    """Refit every unit's coefficients on ``bins`` with the latent path held fixed (used for split-half priors).

    ``latent`` is [len(bins), K] and ``mask`` [U, K]. Returns named coefficient arrays [U, ...].
    """
    index = {n: i for i, n in enumerate(cov_names)}
    shared_idx = np.array([index[n] for n in shared_names], dtype=np.int64)
    ridge_sh = _shared_ridge(shared_names, ridge_task)
    zs = cov[np.ix_(bins, shared_idx)]
    y_all = counts[bins].astype(np.float64)
    n_units = counts.shape[1]
    out_sh = np.zeros((n_units, shared_idx.size))
    out_c = np.zeros((n_units, 0 if mask is None else mask.shape[1]))
    out_h = np.zeros((n_units, hist_all.shape[2])) if (hist_all is not None and spec.use_history) else None
    for u in range(n_units):
        y = y_all[:, u]
        cols, ridge = [zs], [ridge_sh]
        start = [np.array([np.log(max(y.mean(), 1e-3))] + [0.0] * (shared_idx.size - 1))]
        if out_h is not None:
            cols.append(hist_all[bins][:, u, :])
            ridge.append(np.full(out_h.shape[1], RIDGE_HIST))
            start.append(np.zeros(out_h.shape[1]))
        allowed = np.flatnonzero(mask[u]) if (mask is not None and mask.shape[1]) else np.zeros(0, dtype=np.int64)
        if allowed.size:
            cols.append(latent[:, allowed])
            ridge.append(np.full(allowed.size, ridge_latent))
            start.append(np.zeros(allowed.size))
        beta = _poisson_newton(y, np.column_stack(cols), np.concatenate(ridge), np.concatenate(start), steps)
        out_sh[u] = beta[: shared_idx.size]
        pos = shared_idx.size
        if out_h is not None:
            out_h[u] = beta[pos: pos + out_h.shape[1]]
            pos += out_h.shape[1]
        if allowed.size:
            out_c[u, allowed] = beta[pos: pos + allowed.size]
    result: dict[str, np.ndarray] = {"shared": out_sh, "loadings": out_c}
    if out_h is not None:
        result["hist"] = out_h
    return result
