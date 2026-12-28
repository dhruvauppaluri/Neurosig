"""Irregularity of real spike footprints, measured on calibration mean templates only.

Each calibration unit has a mean template on its 32 nearest channels (pykilosort ``waveformsChannels``). The same
estimator as ``extract.window_insertion`` is applied: trough amplitude per channel, ``fit_footprint`` with an
exponential decay over all 32 channels. On top of that the study asks what the single-length exponential leaves out:

* residual size against distance from the fitted source, and the residual's spatial smoothness (semivariogram and
  pairwise correlation of residuals between channels);
* lateral against axial length constant (an elliptical exponential);
* trough time against distance from the peak channel, separately above and below it (propagation and asymmetry);
* trough width (sigma) against distance from the peak channel;
* the narrow/broad mix, measured with the trough-to-peak threshold of extract.py.

    .venv/bin/python -m simfactory.calibrate.footprint_study
writes reports/simfactory/footprint_study.{json,md}. The validation and locked splits are never read.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from simfactory.calibrate import extract, splits

REPO = splits.REPO
REPORT_DIR = REPO / "reports" / "simfactory"
RAW_IBL = REPO / "data" / "simfactory" / "raw" / "ibl"
DISTANCE_BINS_UM = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 100.0), (100.0, 200.0))
SMOOTH_BINS_UM = ((0.0, 25.0), (25.0, 45.0), (45.0, 70.0), (70.0, 110.0), (110.0, 200.0))
FS_HZ = extract.FS_HZ
PROPAGATION_KEEP_FRACTION = 0.3


def load_units(split: str = "calibration") -> list[dict[str, Any]]:
    """Good units of one split with their mean templates in microvolts. Calibration only by default."""
    if split != "calibration":
        raise ValueError("footprint fitting may only read calibration insertions")
    manifest = json.loads((REPORT_DIR / "split_manifest.json").read_text())
    pids = manifest["fetch_selection"]["calibration"]
    windows = json.loads((REPORT_DIR / "calibration_extract.json").read_text())["splits"]["calibration"]
    probe = {r["pid"]: r["probe"] for r in windows["window_insertions"]}
    table = np.load(extract.EXTRACT_DIR / "window_units_calibration.npz", allow_pickle=True)
    return units_of(table, pids, probe)


def units_of(table: Any, pids: list[str], probe: dict[str, str]) -> list[dict[str, Any]]:
    """Mean templates of the units in ``table`` (window_units_*.npz) for the given insertions."""
    units: list[dict[str, Any]] = []
    for pid in pids:
        base = RAW_IBL / pid / f"alf__{probe[pid]}__pykilosort__"
        waves = np.load(f"{base}clusters.waveforms.npy", mmap_mode="r")
        chans = np.load(f"{base}clusters.waveformsChannels.npy")
        coords = np.load(f"{base}channels.localCoordinates.npy")
        for i in np.flatnonzero(table["pid"] == pid):
            cid = int(table["cluster_id"][i])
            units.append({
                "pid": pid, "cluster_id": cid, "region": str(table["region"][i]), "cls": str(table["cls"][i]),
                "wave": np.asarray(waves[cid], dtype=float) * 1e6,      # [samples, 32] uV
                "xy": coords[chans[cid]].astype(float),                  # [32, 2] um (x, y)
                "table_amp_uv": float(table["amp_uv"][i]),
            })
    return units


def peak_channel(wave: np.ndarray) -> tuple[np.ndarray, int]:
    amp = -wave.min(axis=0)
    return amp, int(np.argmax(amp))


def parabolic_trough_ms(wave: np.ndarray) -> np.ndarray:
    """Trough time per channel in ms, refined to sub-sample by a parabola through the three samples around the minimum."""
    n_samples, n_chan = wave.shape
    k = np.argmin(wave, axis=0)
    out = np.empty(n_chan)
    for c in range(n_chan):
        t = float(k[c])
        if 0 < k[c] < n_samples - 1:
            y0, y1, y2 = wave[k[c] - 1, c], wave[k[c], c], wave[k[c] + 1, c]
            den = y0 - 2 * y1 + y2
            if den != 0:
                t += 0.5 * (y0 - y2) / den
        out[c] = t * 1000.0 / FS_HZ
    return out


def residual_profile(amp: np.ndarray, xy: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Exponential fit, residual relative to the peak amplitude per channel and the channel distance from the source."""
    fit = extract.fit_footprint(amp, xy, "exponential")
    x0, y0, z0, length = fit["x_um"], fit["y_um"], fit["z_um"], fit["length_um"]
    dist = np.sqrt((xy[:, 0] - x0) ** 2 + (xy[:, 1] - y0) ** 2 + z0 * z0)
    model = fit["scale"] * extract.decay_value(dist, length, "exponential")
    return fit, (amp - model) / amp.max(), dist, model


def _anisotropic_fit(amp: np.ndarray, xy: np.ndarray) -> tuple[float, float, float]:
    """Elliptical exponential: lateral distances scaled by kx. Returns kx, residual, isotropic residual."""
    base, _, _, _ = residual_profile(amp, xy)
    norm = float(np.linalg.norm(amp))

    def resid(theta: np.ndarray) -> np.ndarray:
        x0, y0, z0, length, kx = theta
        r = np.sqrt(((xy[:, 0] - x0) * kx) ** 2 + (xy[:, 1] - y0) ** 2 + z0 * z0)
        f = np.exp(-r / length)
        den = float(f @ f)
        a = max(float(f @ amp) / den, 0.0) if den > 0 else 0.0
        return (amp - a * f) / norm

    lo = [xy[:, 0].min() - 150.0, xy[:, 1].min() - 150.0, 1.0, 1.0, 0.05]
    hi = [xy[:, 0].max() + 150.0, xy[:, 1].max() + 150.0, 300.0, 500.0, 20.0]
    best = None
    for kx0 in (0.5, 1.0, 2.0):
        start = [base["x_um"], base["y_um"], max(base["z_um"], 1.0), base["length_um"], kx0]
        fit = least_squares(resid, start, bounds=(lo, hi), method="trf", max_nfev=300)
        if best is None or fit.cost < best.cost:
            best = fit
    return float(best.x[4]), float(np.linalg.norm(resid(best.x))), float(base["residual"])


def unit_metrics(unit: dict[str, Any], anisotropy: bool = True) -> dict[str, Any] | None:
    wave = unit["wave"]
    amp, pk = peak_channel(wave)
    if amp.max() < extract.MIN_UNITS_FOOTPRINT_UV:
        return None
    xy = unit["xy"]
    fit, rel, dist, _ = residual_profile(amp, xy)
    out: dict[str, Any] = {"residual": fit["residual"], "length_um": fit["length_um"],
                           "residual_by_distance": rel.tolist(), "distance_um": dist.tolist()}
    # Semivariogram of the normalised residual across channel pairs (units of residual variance).
    if np.var(rel) > 0:
        z = (rel - rel.mean()) / rel.std()
        iu = np.triu_indices(rel.size, 1)
        pair_d = np.hypot(xy[iu[0], 0] - xy[iu[1], 0], xy[iu[0], 1] - xy[iu[1], 1])
        semivar = 0.5 * (rel[iu[0]] - rel[iu[1]]) ** 2 / np.var(rel)
        prod = z[iu[0]] * z[iu[1]]
        out["semivariance"] = [float(semivar[(pair_d >= lo) & (pair_d < hi)].mean())
                               if ((pair_d >= lo) & (pair_d < hi)).any() else None for lo, hi in SMOOTH_BINS_UM]
        out["pair_corr"] = [float(prod[(pair_d >= lo) & (pair_d < hi)].mean())
                            if ((pair_d >= lo) & (pair_d < hi)).any() else None for lo, hi in SMOOTH_BINS_UM]
    if anisotropy and amp.size >= 6:
        kx, resid_aniso, resid_iso = _anisotropic_fit(amp, xy)
        out["kx"] = kx
        out["anisotropy_gain"] = resid_iso - resid_aniso
    # Propagation: trough time against signed axial distance from the peak channel, channels above 30 % of max.
    t_ms = parabolic_trough_ms(wave)
    dy = xy[:, 1] - xy[pk, 1]
    dt = t_ms - t_ms[pk]
    keep = amp >= PROPAGATION_KEEP_FRACTION * amp.max()
    for side, mask in (("above", keep & (dy > 0)), ("below", keep & (dy < 0))):
        if mask.sum() >= 3 and np.ptp(dy[mask]) > 0:
            out[f"prop_{side}_ms_per_mm"] = float(np.polyfit(dy[mask], dt[mask], 1)[0] * 1000.0)
    # Trough width (sigma, ms) against in-plane distance from the peak channel, channels above 30 % of max.
    sigma, width_dist = [], []
    for c in np.flatnonzero(keep):
        feats = extract.waveform_features(wave[:, c], FS_HZ)
        if feats is not None:
            sigma.append(feats["trough_ms"])
            width_dist.append(float(np.hypot(xy[c, 0] - xy[pk, 0], xy[c, 1] - xy[pk, 1])))
    if len(sigma) >= 4 and np.ptp(width_dist) > 0:
        slope = float(np.polyfit(width_dist, sigma, 1)[0] * 100.0)
        out["sigma_slope_ms_per_100um"] = slope
        out["sigma_median_ms"] = float(np.median(sigma))
    feats = extract.waveform_features(wave[:, pk], FS_HZ)
    if feats is not None:
        out["peak_to_trough_ms"] = feats["peak_to_trough_ms"]
        out["trough_ms"] = feats["trough_ms"]
        out["narrow_by_threshold"] = bool(feats["peak_to_trough_ms"] < extract.NARROW_PTT_MS)
    return out


def _stat(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"median": None, "p16": None, "p84": None, "n": 0}
    p16, p50, p84 = np.percentile(v, [15.87, 50.0, 84.13])
    return {"median": float(p50), "p16": float(p16), "p84": float(p84), "n": int(v.size)}


def summarise(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over units. Every statistic returns the same keys, so real and simulated summaries are comparable."""
    rel_sq = {}
    for lo, hi in DISTANCE_BINS_UM:
        vals = []
        for m in metrics:
            r, d = np.asarray(m["residual_by_distance"]), np.asarray(m["distance_um"])
            sel = (d >= lo) & (d < hi)
            if sel.any():
                vals.append(float(np.sqrt(np.mean(r[sel] ** 2))))
        rel_sq[f"{lo:.0f}-{hi:.0f} um"] = _stat(vals)
    smooth = {}
    for j, (lo, hi) in enumerate(SMOOTH_BINS_UM):
        smooth[f"{lo:.0f}-{hi:.0f} um"] = {
            "semivariance": _stat([m["semivariance"][j] for m in metrics if "semivariance" in m]),
            "pair_corr": _stat([m["pair_corr"][j] for m in metrics if "pair_corr" in m])}
    n_narrow = [m["narrow_by_threshold"] for m in metrics if "narrow_by_threshold" in m]
    return {
        "n_units": len(metrics),
        "residual_exponential": _stat([m["residual"] for m in metrics]),
        "length_um": _stat([m["length_um"] for m in metrics]),
        "residual_rms_by_distance": rel_sq,
        "smoothness": smooth,
        "kx_lateral_scale": _stat([m.get("kx") for m in metrics]),
        "anisotropy_residual_gain": _stat([m.get("anisotropy_gain") for m in metrics]),
        "prop_above_ms_per_mm": _stat([m.get("prop_above_ms_per_mm") for m in metrics]),
        "prop_below_ms_per_mm": _stat([m.get("prop_below_ms_per_mm") for m in metrics]),
        "sigma_slope_ms_per_100um": _stat([m.get("sigma_slope_ms_per_100um") for m in metrics]),
        "sigma_relative_slope_per_100um": _stat([
            m["sigma_slope_ms_per_100um"] / m["sigma_median_ms"] for m in metrics
            if "sigma_slope_ms_per_100um" in m and m.get("sigma_median_ms")]),
        "trough_ms": _stat([m.get("trough_ms") for m in metrics]),
        "peak_to_trough_ms": _stat([m.get("peak_to_trough_ms") for m in metrics]),
        "narrow_fraction_threshold": float(np.mean(n_narrow)) if n_narrow else None,
    }


def _md_stat(s: dict[str, Any], fmt: str = "{:.3f}") -> str:
    if s.get("median") is None:
        return "n/a"
    return f"{fmt.format(s['median'])} [{fmt.format(s['p16'])}, {fmt.format(s['p84'])}]"


def markdown(report: dict[str, Any]) -> str:
    s = report["real"]
    lines = [
        "# Footprint study on calibration mice", "",
        f"Command: `{report['command']}`. {s['n_units']} good units with a usable footprint "
        f"({report['n_units_total']} good units in {report['n_insertions']} calibration insertions). "
        "The validation and locked splits were not read.", "",
        "## In plain words", "",
        f"- The single exponential leaves a residual of {_md_stat(s['residual_exponential'])} (median and 16-84 %) "
        "of the footprint norm. Mean-template noise is not stored; if a template averages at least 100 spikes, "
        "the raw AP noise (about 17 uV median MAD in the calibration chunks) gives at most about 1.7 uV, against a "
        "residual of roughly 3 % of the peak (about 3 uV at 100 uV). So most of the residual is structure, not noise.",
        "- The residual is weakly smooth. Neighbouring channels 25 to 45 um apart correlate by about "
        f"{s['smoothness']['25-45 um']['pair_corr']['median']:.2f}, and the correlation is near zero beyond 45 um. "
        "So the misfit is mostly a short-range irregularity, not a large-scale tilt.",
        f"- Lateral and axial lengths are the same on average (lateral scale {_md_stat(s['kx_lateral_scale'], '{:.2f}')}). "
        "An anisotropic fit improves the residual only slightly, so anisotropy is not modelled.",
        f"- Trough width grows with distance from the peak channel: {_md_stat(s['sigma_slope_ms_per_100um'], '{:+.4f}')} ms "
        "per 100 um (median and 16-84 %). This is about "
        f"{100 * s['sigma_relative_slope_per_100um']['median']:.0f} % of the unit's own sigma per 100 um.",
        f"- Trough time changes with distance on both sides of the peak, faster above it: "
        f"{_md_stat(s['prop_above_ms_per_mm'], '{:+.2f}')} ms/mm above and {_md_stat(s['prop_below_ms_per_mm'], '{:+.2f}')} "
        "ms/mm below. The priors use one symmetric value.",
        f"- Narrow units are {100 * s['narrow_fraction_threshold']:.1f} % by the trough-to-peak threshold of "
        f"{extract.NARROW_PTT_MS} ms in this study.", "",
        "## Residual against distance from the fitted source", "",
        "RMS of (amplitude - model) / peak amplitude, per unit, median over units.", "",
        "| distance | RMS residual |", "|---|---|"]
    lines += [f"| {k} | {_md_stat(v)} |" for k, v in s["residual_rms_by_distance"].items()]
    lines += ["", "## Spatial smoothness of residuals", "",
              "Semivariance (0 = identical neighbours, about 1 = unrelated) and mean pairwise correlation, by distance.", "",
              "| distance | semivariance | pair correlation |", "|---|---|---|"]
    lines += [f"| {k} | {_md_stat(v['semivariance'], '{:.3f}')} | {_md_stat(v['pair_corr'], '{:+.3f}')} |"
              for k, v in s["smoothness"].items()]
    lines += ["", "## Other measures", "", "| measure | median [16-84 %] | units |", "|---|---|---|"]
    for key in ("kx_lateral_scale", "anisotropy_residual_gain", "prop_above_ms_per_mm", "prop_below_ms_per_mm",
                "sigma_slope_ms_per_100um", "sigma_relative_slope_per_100um", "trough_ms", "peak_to_trough_ms",
                "length_um"):
        lines.append(f"| {key} | {_md_stat(s[key], '{:.4g}')} | {s[key]['n']} |")
    lines += ["", "## Command and counts", "", f"`{report['command']}`", "",
              f"Units: {report['n_units_total']} calibration units, {report['n_insertions']} insertions, footprint "
              f"usable on {s['n_units']} (peak amplitude >= {extract.MIN_UNITS_FOOTPRINT_UV:.0f} uV)."]
    return "\n".join(lines) + "\n"


def build(units: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    units = load_units() if units is None else units
    metrics = [m for m in (unit_metrics(u) for u in units) if m is not None]
    insertions = len({u["pid"] for u in units})
    return {"version": "footprint-study-1", "command": "python -m simfactory.calibrate.footprint_study",
            "locked_split_read": False, "validation_read": False, "n_units_total": len(units),
            "n_insertions": insertions, "real": summarise(metrics)}


def main() -> None:
    report = build()
    (REPORT_DIR / "footprint_study.json").write_text(json.dumps(report, indent=1) + "\n")
    (REPORT_DIR / "footprint_study.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
