"""What the two shared latent factors look like on calibration insertions, for the generator's priors.

For each calibration insertion the selected model of compare.py (task covariates plus two dense AR(1) factors) is
fitted. A two-factor fit is only defined up to rotation, so factors are rotated until the loadings are uncorrelated
and the latents have unit variance: factor 1 is the one that explains most log-rate variance. Loadings are estimated
twice, on even and odd 10 s blocks, and every variance is the covariance between the two halves, so estimation noise
does not count as spread.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.dynamics.shared_study
writes reports/simfactory/shared_factors.json. Validation and locked insertions are not read.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from typing import Any

import numpy as np

from simfactory.dynamics import compare as C, data as D, models as M

OUT_PATH = D.REPO / "reports" / "simfactory" / "shared_factors.json"
MIN_REGION_UNITS = 5
ACF_LAGS_S = (0.02, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
WORKERS = 2


def canonical_rotation(loadings: np.ndarray, latent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A, sd) such that latent @ inv(A).T has unit variance and loadings @ A has uncorrelated, sorted columns."""
    x = latent - latent.mean(axis=0)
    cov = x.T @ x / len(x)
    root = np.linalg.cholesky(cov)                      # loadings @ root belongs to whitened latents
    white = loadings @ root
    _, _, vt = np.linalg.svd(white, full_matrices=False)
    return root @ vt.T, white @ vt.T


def between_region_fraction(a: np.ndarray, b: np.ndarray, regions: np.ndarray) -> float:
    """Share of loading variance that lies between region means, from two half estimates (noise-free covariances)."""
    names = [r for r in np.unique(regions) if np.sum(regions == r) >= MIN_REGION_UNITS]
    if len(names) < 2:
        return float("nan")
    keep = np.isin(regions, names)
    a, b, regions = a[keep] - a[keep].mean(), b[keep] - b[keep].mean(), regions[keep]
    within = between = 0.0
    dof_within = 0
    for name in names:
        m = regions == name
        within += float(np.sum((a[m] - a[m].mean()) * (b[m] - b[m].mean())))
        dof_within += int(m.sum()) - 1
        between += float(m.sum() * a[m].mean() * b[m].mean())
    var_within = within / dof_within
    sizes = np.array([np.sum(regions == n) for n in names], dtype=float)
    n0 = (sizes.sum() - np.sum(sizes ** 2) / sizes.sum()) / (len(names) - 1)
    var_between = (between / (len(names) - 1) - var_within) / n0
    total = var_between + var_within
    return float(np.clip(var_between / total, 0.0, 1.0)) if total > 0 else float("nan")


def autocorrelation(x: np.ndarray, bins: np.ndarray, lag: int) -> float:
    """Correlation of x with itself ``lag`` bins later, using only pairs that are really that far apart."""
    pos = np.full(int(bins.max()) + 1, -1, dtype=np.int64)
    pos[bins] = np.arange(bins.size)
    src = np.flatnonzero(bins + lag <= bins.max())
    dst = pos[bins[src] + lag]
    ok = dst >= 0
    return float(np.corrcoef(x[src[ok]], x[dst[ok]])[0, 1]) if ok.sum() > 100 else float("nan")


def study_one(args: tuple[str, float, float]) -> dict[str, Any]:
    pid, ridge_task, ridge_latent = args
    ins = D.load_insertion(pid)
    spec = M.specs((2,))["M5_k2"]
    fit = M.fit_model(ins.cov, ins.counts, ins.train, ins.region, ins.cov_names, ins.cov_group, spec, ridge_task,
                      ridge_latent=ridge_latent)
    rotation, loadings = canonical_rotation(fit.loadings, fit.latent_train)
    x = fit.latent_train - fit.latent_train.mean(axis=0)
    z = x @ np.linalg.inv(rotation).T
    halves = [M.refit_fixed_latent(ins.cov, ins.counts, bins, spec, fit.shared_names, ins.cov_names, ridge_task,
                                   fit.latent_train[rows], fit.factor_mask, ridge_latent=ridge_latent)["loadings"]
              @ rotation for bins, rows in C._half_bins(ins, fit).values()]
    regions = np.asarray(ins.region, dtype=object)
    factors = []
    for k in range(2):
        a, b = halves[0][:, k], halves[1][:, k]
        sign = 1.0 if (a + b).mean() >= 0 else -1.0
        second_moment = float(np.mean(a * b))
        sd = C._split_half_sd(a, b)
        factors.append({"rms_loading": float(np.sqrt(max(second_moment, 0.0))), "sd_loading": sd,
                        "mean_loading": float(sign * 0.5 * (a + b).mean()),
                        "half_correlation": float(np.corrcoef(a, b)[0, 1]),
                        "between_region_fraction": between_region_fraction(a, b, regions),
                        "acf": {str(s): autocorrelation(z[:, k], fit.fit_bins, int(round(s / D.BIN_S)))
                                for s in ACF_LAGS_S}})
    return {"pid": pid, "n_units": int(ins.n_units), "n_regions": int(len(set(ins.region))),
            "phi_tau_s": [float(-D.BIN_S / np.log(p)) for p in fit.phi], "factors": factors}


def main() -> None:
    hyper = json.loads(C._hyper_path().read_text())
    pids = [p for p, split in D.analysis_pids() if split == "calibration"]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(study_one, [(p, hyper["ridge_task"], hyper["ridge_latent"]) for p in pids]))
    summary = []
    for k in range(2):
        f = [r["factors"][k] for r in rows]
        summary.append({key: {"median": float(np.nanmedian([x[key] for x in f])),
                              "min": float(np.nanmin([x[key] for x in f])), "max": float(np.nanmax([x[key] for x in f]))}
                        for key in ("rms_loading", "sd_loading", "mean_loading", "half_correlation",
                                    "between_region_fraction")}
                       | {"acf_median": {s: float(np.nanmedian([x["acf"][s] for x in f])) for s in f[0]["acf"]}})
    OUT_PATH.write_text(json.dumps({"version": "shared-1", "command": "python -m simfactory.dynamics.shared_study",
                                    "split": "calibration", "ridge_task": hyper["ridge_task"],
                                    "ridge_latent": hyper["ridge_latent"], "summary": summary, "insertions": rows},
                                   indent=1) + "\n")
    for k, s in enumerate(summary):
        print("factor", k + 1, json.dumps(s))
    for r in rows:
        print(r["pid"][:8], r["n_units"], r["n_regions"], [round(t, 2) for t in r["phi_tau_s"]],
              [[round(f[k], 3) for k in ("rms_loading", "mean_loading", "between_region_fraction")] for f in r["factors"]])


if __name__ == "__main__":
    main()
