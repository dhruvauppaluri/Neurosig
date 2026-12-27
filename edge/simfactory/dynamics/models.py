"""Interpretable latent-dynamics models fit on calibration sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from edge.simfactory.dynamics import MODEL_ORDER


EPS = 1e-6
MAX_RATE_HZ = 400.0


def _clip_rate(rate: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(rate, dtype=np.float64), EPS, MAX_RATE_HZ)


def lag1_phi(series: np.ndarray) -> float | None:
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    if x.size < 8:
        return None
    x = x - np.mean(x)
    denom = float(np.dot(x[:-1], x[:-1]))
    if denom <= 1e-12:
        return None
    phi = float(np.dot(x[:-1], x[1:]) / denom)
    return float(np.clip(phi, -0.99, 0.99))


def _zscore_rows(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(counts, axis=1, keepdims=True)
    std = np.std(counts, axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (counts - mean) / std, mean[:, 0], std[:, 0]


def _region_index(regions: list[str]) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(regions):
        groups.setdefault(name, []).append(i)
    return {name: np.asarray(idx, dtype=np.int64) for name, idx in groups.items()}


def poisson_glm_irls(
    counts: np.ndarray,
    design: np.ndarray,
    *,
    ridge: float = 1e-2,
    n_iter: int = 12,
) -> np.ndarray:
    y = np.asarray(counts, dtype=np.float64).reshape(-1)
    x = np.asarray(design, dtype=np.float64)
    beta = np.zeros(x.shape[1], dtype=np.float64)
    mean_y = max(float(np.mean(y)), EPS)
    beta[0] = np.log(mean_y)
    eye = np.eye(x.shape[1], dtype=np.float64)
    eye[0, 0] = 0.0
    for _ in range(n_iter):
        eta = np.clip(x @ beta, -8.0, 8.0)
        mu = np.exp(eta)
        weight = np.clip(mu, 1e-4, None)
        working = eta + (y - mu) / weight
        xtw = x.T * weight
        hessian = xtw @ x + ridge * eye
        rhs = xtw @ working
        try:
            beta = np.linalg.solve(hessian, rhs)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(hessian, rhs, rcond=None)[0]
    return beta


def glm_design(cov: dict[str, np.ndarray], scales: dict[str, float] | None = None) -> np.ndarray:
    stim = np.asarray(cov["stim"], dtype=np.float64)
    choice = np.asarray(cov["choice"], dtype=np.float64)
    wheel = np.abs(np.asarray(cov["wheel_velocity"], dtype=np.float64))
    lick = np.asarray(cov["lick"], dtype=np.float64)
    if scales:
        stim = stim / max(scales.get("stim", 1.0), 1e-6)
        choice = choice / max(scales.get("choice", 1.0), 1e-6)
        wheel = wheel / max(scales.get("wheel", 1.0), 1e-6)
        lick = lick / max(scales.get("lick", 1.0), 1e-6)
    ones = np.ones(stim.shape[0], dtype=np.float64)
    return np.column_stack([ones, stim, choice, wheel, lick])


@dataclass
class CalibrationFit:
    bin_s: float
    independent_tau_s: float
    independent_mod_scale: float
    global_phi: float
    region_phi: float
    glm_beta_median: list[float]
    glm_scales: dict[str, float]
    gpfa_dim: int
    gpfa_phi: list[float]
    n_sessions: int
    n_units: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_s": self.bin_s,
            "independent_tau_s": self.independent_tau_s,
            "independent_mod_scale": self.independent_mod_scale,
            "global_phi": self.global_phi,
            "region_phi": self.region_phi,
            "glm_beta_median": self.glm_beta_median,
            "glm_scales": self.glm_scales,
            "gpfa_dim": self.gpfa_dim,
            "gpfa_phi": self.gpfa_phi,
            "n_sessions": self.n_sessions,
            "n_units": self.n_units,
            "notes": self.notes,
        }


def _acf_tau(counts: np.ndarray, bin_s: float) -> float:
    phis = []
    for row in counts:
        phi = lag1_phi(row)
        if phi is not None and 0.0 < phi < 0.999:
            phis.append(phi)
    if not phis:
        return 0.25
    phi = float(np.median(phis))
    tau = -bin_s / np.log(max(phi, 1e-3))
    return float(np.clip(tau, bin_s, 5.0))


def fit_calibration_models(
    sessions: list[dict[str, Any]],
    *,
    bin_s: float,
) -> CalibrationFit:
    """Fit transferable hyperparameters from calibration sessions only."""
    if not sessions:
        raise RuntimeError("no calibration sessions were loaded")
    unit_phis: list[float] = []
    global_phis: list[float] = []
    region_phis: list[float] = []
    mod_scales: list[float] = []
    glm_betas: list[np.ndarray] = []
    stim_vals: list[np.ndarray] = []
    choice_vals: list[np.ndarray] = []
    wheel_vals: list[np.ndarray] = []
    lick_vals: list[np.ndarray] = []
    part_ratios: list[float] = []
    n_units = 0
    notes = [
        "Hyperparameters were estimated on the calibration split only.",
        "Per-neuron intercepts on validation sessions are inferred from the validation train window; that is evaluation, not factory fitting.",
    ]

    for session in sessions:
        counts = np.asarray(session["counts"], dtype=np.float64)
        cov = session["covariates"]
        regions = session["regions"]
        if counts.shape[0] == 0:
            continue
        n_units += int(counts.shape[0])
        tau_session = _acf_tau(counts, bin_s)
        unit_phis.append(float(np.exp(-bin_s / tau_session)))
        z, _, _ = _zscore_rows(counts)
        global_factor = np.mean(z, axis=0)
        phi_g = lag1_phi(global_factor)
        if phi_g is not None:
            global_phis.append(phi_g)
        for idx in _region_index(regions).values():
            if idx.size < 2:
                continue
            phi_r = lag1_phi(np.mean(z[idx], axis=0))
            if phi_r is not None:
                region_phis.append(phi_r)
        slow = np.mean(counts, axis=0)
        if np.mean(slow) > 0:
            mod_scales.append(float(np.std(slow) / (np.mean(slow) + EPS)))
        stim_vals.append(np.asarray(cov["stim"], dtype=np.float64))
        choice_vals.append(np.asarray(cov["choice"], dtype=np.float64))
        wheel_vals.append(np.abs(np.asarray(cov["wheel_velocity"], dtype=np.float64)))
        lick_vals.append(np.asarray(cov["lick"], dtype=np.float64))
        if counts.shape[0] >= 3:
            centered = counts - np.mean(counts, axis=1, keepdims=True)
            cov_m = centered @ centered.T / max(counts.shape[1] - 1, 1)
            eig = np.clip(np.linalg.eigvalsh(cov_m), 0.0, None)
            denom = float(np.sum(eig * eig))
            if denom > 0:
                part_ratios.append(float((np.sum(eig) ** 2) / denom))

    scales = {
        "stim": float(np.std(np.concatenate(stim_vals))) if stim_vals else 1.0,
        "choice": float(np.std(np.concatenate(choice_vals))) if choice_vals else 1.0,
        "wheel": float(np.std(np.concatenate(wheel_vals))) if wheel_vals else 1.0,
        "lick": float(np.std(np.concatenate(lick_vals))) if lick_vals else 1.0,
    }
    for key, value in list(scales.items()):
        if value < 1e-6:
            scales[key] = 1.0

    for session in sessions:
        counts = np.asarray(session["counts"], dtype=np.float64)
        design = glm_design(session["covariates"], scales)
        # Cap units per session so Steinmetz sessions do not dominate the median.
        n_fit = min(counts.shape[0], 48)
        if n_fit == 0:
            continue
        pick = np.linspace(0, counts.shape[0] - 1, n_fit).astype(int)
        for unit in pick:
            if float(np.sum(counts[unit])) < 8:
                continue
            glm_betas.append(poisson_glm_irls(counts[unit], design))

    if glm_betas:
        beta_med = np.median(np.stack(glm_betas, axis=0), axis=0)
    else:
        beta_med = np.array([np.log(0.1), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        notes.append("GLM coefficients fell back to a constant rate because no calibration unit had enough spikes.")

    independent_tau = 0.25
    if unit_phis:
        phi = float(np.clip(np.median(unit_phis), 1e-3, 0.999))
        independent_tau = float(np.clip(-bin_s / np.log(phi), bin_s, 5.0))

    gpfa_dim = 3
    if part_ratios:
        gpfa_dim = int(np.clip(round(float(np.median(part_ratios))), 2, 6))

    return CalibrationFit(
        bin_s=bin_s,
        independent_tau_s=independent_tau,
        independent_mod_scale=float(np.clip(np.median(mod_scales) if mod_scales else 0.4, 0.05, 1.5)),
        global_phi=float(np.median(global_phis) if global_phis else 0.8),
        region_phi=float(np.median(region_phis) if region_phis else 0.8),
        glm_beta_median=[float(v) for v in beta_med],
        glm_scales=scales,
        gpfa_dim=gpfa_dim,
        gpfa_phi=[float(np.median(global_phis) if global_phis else 0.8)] * gpfa_dim,
        n_sessions=len(sessions),
        n_units=n_units,
        notes=notes,
    )


def _homogeneous_rates(train_counts: np.ndarray, bin_s: float) -> np.ndarray:
    rates = np.mean(train_counts, axis=1) / bin_s
    return _clip_rate(rates)


def predict_independent(
    counts: np.ndarray,
    train_end: int,
    fit: CalibrationFit,
) -> np.ndarray:
    """Causal independent inhomogeneous rates from each neuron's own history."""
    n_units, n_time = counts.shape
    alpha = float(np.exp(-fit.bin_s / max(fit.independent_tau_s, fit.bin_s)))
    rates = np.zeros((n_units, n_time), dtype=np.float64)
    smooth = np.mean(counts[:, :train_end], axis=1)
    for t in range(n_time):
        rates[:, t] = _clip_rate(smooth / fit.bin_s)
        smooth = alpha * smooth + (1.0 - alpha) * counts[:, t]
    return rates


def _fit_loadings(train_counts: np.ndarray, factor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_units = train_counts.shape[0]
    mu = np.zeros(n_units, dtype=np.float64)
    weight = np.zeros(n_units, dtype=np.float64)
    f = np.asarray(factor, dtype=np.float64)
    f = f - np.mean(f)
    var = float(np.dot(f, f))
    log_rate = np.log(np.clip(train_counts / max(train_counts.shape[1], 1), EPS, None))
    # Use log mean-centered counts as a stable loading target.
    target = np.log(np.clip(train_counts + 0.1, EPS, None))
    for i in range(n_units):
        y = target[i] - np.mean(target[i])
        mu[i] = float(np.log(max(np.mean(train_counts[i]), EPS)))
        if var > 1e-12:
            weight[i] = float(np.dot(f, y) / var)
        else:
            weight[i] = 0.0
        _ = log_rate
    return mu, weight


def _project_factor(counts_t: np.ndarray, mean: np.ndarray, std: np.ndarray, members: np.ndarray | None = None) -> float:
    if members is None:
        z = (counts_t - mean) / std
        return float(np.mean(z))
    z = (counts_t[members] - mean[members]) / std[members]
    return float(np.mean(z))


def predict_global_ar1(
    counts: np.ndarray,
    train_end: int,
    fit: CalibrationFit,
) -> np.ndarray:
    n_units, n_time = counts.shape
    train = counts[:, :train_end]
    _, mean, std = _zscore_rows(train)
    factor_train = np.array(
        [_project_factor(train[:, t], mean, std) for t in range(train_end)],
        dtype=np.float64,
    )
    mu, weight = _fit_loadings(train, factor_train)
    rates = np.zeros((n_units, n_time), dtype=np.float64)
    rates[:, :train_end] = _homogeneous_rates(train, fit.bin_s)[:, None]
    prev = factor_train[-1]
    phi = float(fit.global_phi)
    for t in range(train_end, n_time):
        pred = phi * prev
        log_rate = mu + weight * pred
        rates[:, t] = _clip_rate(np.exp(np.clip(log_rate, -8.0, 6.0)) / fit.bin_s)
        # Observe bin t only after the one-step prediction is stored.
        prev = _project_factor(counts[:, t], mean, std)
    return rates


def predict_global_region_ar1(
    counts: np.ndarray,
    regions: list[str],
    train_end: int,
    fit: CalibrationFit,
) -> np.ndarray:
    n_units, n_time = counts.shape
    train = counts[:, :train_end]
    _, mean, std = _zscore_rows(train)
    groups = _region_index(regions)
    global_train = np.array(
        [_project_factor(train[:, t], mean, std) for t in range(train_end)],
        dtype=np.float64,
    )
    mu_g, w_g = _fit_loadings(train, global_train)
    region_train = {}
    mu_r = np.zeros(n_units, dtype=np.float64)
    w_r = np.zeros(n_units, dtype=np.float64)
    for name, idx in groups.items():
        series = np.array(
            [_project_factor(train[:, t], mean, std, idx) for t in range(train_end)],
            dtype=np.float64,
        )
        region_train[name] = series
        _, wr = _fit_loadings(train[idx], series)
        w_r[idx] = wr
        mu_r[idx] = 0.0
    rates = np.zeros((n_units, n_time), dtype=np.float64)
    rates[:, :train_end] = _homogeneous_rates(train, fit.bin_s)[:, None]
    prev_g = global_train[-1]
    prev_r = {name: series[-1] for name, series in region_train.items()}
    for t in range(train_end, n_time):
        pred_g = fit.global_phi * prev_g
        log_rate = mu_g + w_g * pred_g
        for name, idx in groups.items():
            pred_r = fit.region_phi * prev_r[name]
            log_rate[idx] = log_rate[idx] + w_r[idx] * pred_r
        rates[:, t] = _clip_rate(np.exp(np.clip(log_rate, -8.0, 6.0)) / fit.bin_s)
        prev_g = _project_factor(counts[:, t], mean, std)
        for name, idx in groups.items():
            prev_r[name] = _project_factor(counts[:, t], mean, std, idx)
    return rates


def predict_glm(
    counts: np.ndarray,
    cov: dict[str, np.ndarray],
    train_end: int,
    fit: CalibrationFit,
) -> np.ndarray:
    n_units, n_time = counts.shape
    design = glm_design(cov, fit.glm_scales)
    beta = np.asarray(fit.glm_beta_median, dtype=np.float64)
    rates = np.zeros((n_units, n_time), dtype=np.float64)
    train_design = design[:train_end]
    rel = np.exp(np.clip(train_design[:, 1:] @ beta[1:], -4.0, 4.0))
    rel_mean = float(np.mean(rel)) if rel.size else 1.0
    for i in range(n_units):
        base = max(float(np.mean(counts[i, :train_end])), EPS)
        intercept = np.log(base) - np.log(max(rel_mean, EPS))
        eta = intercept + design[:, 1:] @ beta[1:]
        rates[i] = _clip_rate(np.exp(np.clip(eta, -8.0, 6.0)) / fit.bin_s)
    return rates


def predict_gpfa(
    counts: np.ndarray,
    train_end: int,
    fit: CalibrationFit,
) -> np.ndarray:
    """Linear FA latents with AR(1) one-step prediction. Numpy/SciPy only."""
    n_units, n_time = counts.shape
    train = counts[:, :train_end]
    mean = np.mean(train, axis=1, keepdims=True)
    centered = train - mean
    k = int(min(fit.gpfa_dim, max(1, n_units - 1), train_end - 1))
    # Economy SVD on units x time.
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    loadings = u[:, :k] * s[:k]
    factors = vt[:k]
    phi = np.asarray(fit.gpfa_phi[:k], dtype=np.float64)
    if phi.size < k:
        phi = np.pad(phi, (0, k - phi.size), constant_values=0.8)
    mu, _ = _fit_loadings(train, factors[0])
    rates = np.zeros((n_units, n_time), dtype=np.float64)
    rates[:, :train_end] = _homogeneous_rates(train, fit.bin_s)[:, None]
    prev = factors[:, -1]
    # Map latent back to a population prediction, then to per-neuron rates by train mean.
    scale = np.std(train, axis=1)
    scale = np.where(scale < 1e-6, 1.0, scale)
    for t in range(train_end, n_time):
        pred = phi * prev
        recon = mean[:, 0] + loadings @ pred
        rates[:, t] = _clip_rate(recon / fit.bin_s)
        obs = counts[:, t] - mean[:, 0]
        # Causal update uses current counts only after the prediction is stored.
        try:
            prev = np.linalg.lstsq(loadings, obs, rcond=None)[0]
        except np.linalg.LinAlgError:
            prev = pred
        _ = (mu, scale)
    return rates


def predict_model(
    name: str,
    counts: np.ndarray,
    regions: list[str],
    cov: dict[str, np.ndarray],
    train_end: int,
    fit: CalibrationFit,
) -> np.ndarray:
    if name == "independent_inhomogeneous_poisson":
        return predict_independent(counts, train_end, fit)
    if name == "shared_global_ar1":
        return predict_global_ar1(counts, train_end, fit)
    if name == "global_region_ar1":
        return predict_global_region_ar1(counts, regions, train_end, fit)
    if name == "task_movement_glm":
        return predict_glm(counts, cov, train_end, fit)
    if name == "gpfa_ar1":
        return predict_gpfa(counts, train_end, fit)
    raise ValueError(f"unknown model: {name}")


def _ar1_series(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    phi = float(np.clip(phi, -0.99, 0.99))
    noise = rng.normal(0.0, np.sqrt(max(1e-12, 1.0 - phi * phi)), size=n)
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, 1.0)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + noise[i]
    return out


def simulate_model_counts(
    name: str,
    *,
    baseline_rates_hz: np.ndarray,
    regions: list[str],
    n_time: int,
    fit: CalibrationFit,
    rng: np.random.Generator,
    cov: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    n_units = int(baseline_rates_hz.size)
    rates = np.zeros((n_units, n_time), dtype=np.float64)
    base = _clip_rate(baseline_rates_hz)
    if name == "independent_inhomogeneous_poisson":
        phi = float(np.exp(-fit.bin_s / max(fit.independent_tau_s, fit.bin_s)))
        for i in range(n_units):
            factor = _ar1_series(rng, n_time, phi)
            rates[i] = _clip_rate(base[i] * np.exp(np.clip(fit.independent_mod_scale * factor, -2.5, 2.5)))
    elif name == "shared_global_ar1":
        factor = _ar1_series(rng, n_time, fit.global_phi)
        weights = rng.normal(0.35, 0.15, size=n_units)
        for i in range(n_units):
            rates[i] = _clip_rate(base[i] * np.exp(np.clip(weights[i] * factor, -2.5, 2.5)))
    elif name == "global_region_ar1":
        g = _ar1_series(rng, n_time, fit.global_phi)
        region_f = {region: _ar1_series(rng, n_time, fit.region_phi) for region in sorted(set(regions))}
        gw = rng.normal(0.30, 0.12, size=n_units)
        rw = rng.normal(0.30, 0.12, size=n_units)
        for i, region in enumerate(regions):
            drive = gw[i] * g + rw[i] * region_f[region]
            rates[i] = _clip_rate(base[i] * np.exp(np.clip(drive, -2.5, 2.5)))
    elif name == "task_movement_glm":
        if cov is None:
            raise ValueError("GLM simulation needs covariates")
        design = glm_design(cov, fit.glm_scales)
        beta = np.asarray(fit.glm_beta_median, dtype=np.float64)
        rel = np.exp(np.clip(design[:, 1:] @ beta[1:], -3.0, 3.0))
        rel = rel / max(float(np.mean(rel)), EPS)
        for i in range(n_units):
            rates[i] = _clip_rate(base[i] * rel)
    elif name == "gpfa_ar1":
        k = fit.gpfa_dim
        factors = np.stack([_ar1_series(rng, n_time, fit.gpfa_phi[min(j, len(fit.gpfa_phi) - 1)]) for j in range(k)])
        loadings = rng.normal(0.0, 0.25, size=(n_units, k))
        drive = loadings @ factors
        for i in range(n_units):
            rates[i] = _clip_rate(base[i] * np.exp(np.clip(drive[i], -2.5, 2.5)))
    else:
        raise ValueError(f"unknown model: {name}")
    counts = rng.poisson(rates * fit.bin_s)
    return counts.astype(np.float64)


def counts_to_trains(counts: np.ndarray, bin_s: float, rng: np.random.Generator) -> list[np.ndarray]:
    trains = []
    n_units, n_time = counts.shape
    for i in range(n_units):
        times = []
        for t in range(n_time):
            n = int(counts[i, t])
            if n <= 0:
                continue
            offsets = rng.random(n) * bin_s
            times.extend((t * bin_s + offsets).tolist())
        trains.append(np.sort(np.asarray(times, dtype=np.float64)))
    return trains


# Keep MODEL_ORDER imported for callers that check the required sequence.
_ = MODEL_ORDER
