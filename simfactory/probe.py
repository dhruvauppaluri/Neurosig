"""Probe geometry (probe_um frame) and its placement in Allen CCFv3 coordinates.

The Neuropixels 1.0 map here is the site layout given in the factory brief. It is a geometry model,
not a measured device. The probe-frame origin is the trajectory tip; region segments are in probe-frame y.
"""

from __future__ import annotations

import numpy as np

from edge.geometry import linear_probe_um
from edge.types import ElectrodeArray, ElectrodeSite
from simfactory.config import FactoryConfig
from simfactory.contracts import ProbePlacement, RegionSegment
from simfactory.prior_set import PriorSet
from simfactory.seeds import SeedTree

NP1_N_SITES = 384
NP1_ROW_PITCH_UM = 20.0
NP1_X_UM = (43.0, 11.0, 59.0, 27.0)     # repeats every 4 channels
NP1_X_CENTRE_UM = 35.0                  # shifts the shank so its centre is x = 0
LINEAR_N_SITES = 32
BANK_SIZE = 32
SPAN_MARGIN_UM = 40.0                   # recorded span extends this far beyond the outermost sites
TISSUE_BEYOND_TOP_UM = 100.0            # tissue is modelled this far above the topmost site
TIP_JITTER_UM = 50.0                    # SD of tip position jitter per CCF axis
TILT_RMS_DEG = 2.0                      # RMS angle of the axis tilt
CCF_AP_AXIS = np.array([1.0, 0.0, 0.0])
CCF_ML_AXIS = np.array([0.0, 0.0, 1.0])

_LINEAR_DESCRIPTION = "Linear 32-site geometry model, 20 um pitch (geometry model, not a device)"
_NP1_384_DESCRIPTION = "Neuropixels 1.0 staggered-site geometry model, 384 sites (geometry model, not a device)"


def np1_sites() -> np.ndarray:
    """Staggered Neuropixels 1.0 site layout, float64 [384, 3]; row i//2 sits at y = 20 * (i//2)."""
    idx = np.arange(NP1_N_SITES)
    x = np.asarray(NP1_X_UM)[idx % 4] - NP1_X_CENTRE_UM
    y = NP1_ROW_PITCH_UM * (idx // 2)
    return np.column_stack([x, y, np.zeros(NP1_N_SITES)])


def _array(xyz: np.ndarray, description: str) -> ElectrodeArray:
    sites = tuple(
        ElectrodeSite(channel_id=i, xyz_um=(float(x), float(y), float(z)), label=f"ch{i:03d}")
        for i, (x, y, z) in enumerate(xyz)
    )
    return ElectrodeArray(sites=sites, description=description, frame="probe_um")


def probe_array(kind: str, first_channel: int = 0) -> ElectrodeArray:
    """Recorded-channel geometry. ``first_channel`` is used only by ``np1_32``; y stays on the full shank."""
    if kind == "linear32":
        return linear_probe_um(LINEAR_N_SITES, description=_LINEAR_DESCRIPTION)
    if kind == "np1_384":
        return _array(np1_sites(), _NP1_384_DESCRIPTION)
    if kind == "np1_32":
        if not 0 <= first_channel <= NP1_N_SITES - BANK_SIZE:
            raise ValueError(f"np1_32 first_channel must be in [0, {NP1_N_SITES - BANK_SIZE}]")
        xyz = np1_sites()[first_channel:first_channel + BANK_SIZE]
        return _array(xyz, f"Neuropixels 1.0 staggered-site geometry model, 32 sites from site {first_channel} "
                           "(geometry model, not a device)")
    raise ValueError(f"unknown probe kind {kind!r}")


def axes_from_y(axis_y_ccf: np.ndarray) -> np.ndarray:
    """Rows x, y, z in CCF coordinates; y is the given unit axis, x follows the ap direction, z = x cross y."""
    y = np.asarray(axis_y_ccf, dtype=np.float64)
    y = y / np.linalg.norm(y)
    x = _project_off(CCF_AP_AXIS, y)
    if np.linalg.norm(x) < 1e-6:  # axis parallel to ap: fall back to ml
        x = _project_off(CCF_ML_AXIS, y)
    x = x / np.linalg.norm(x)
    return np.vstack([x, y, np.cross(x, y)])


def _project_off(vector: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return vector - vector.dot(axis) * axis


def _perpendicular_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _project_off(helper, axis)
    e1 = e1 / np.linalg.norm(e1)
    return e1, np.cross(axis, e1)


def _tilted_axis(axis_y_ccf: list[float], rng: np.random.Generator) -> np.ndarray:
    axis = np.asarray(axis_y_ccf, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    e1, e2 = _perpendicular_basis(axis)
    # Two orthogonal tilt components with SD sigma give an RMS tilt angle of sqrt(2) * sigma.
    sigma = np.deg2rad(TILT_RMS_DEG) / np.sqrt(2.0)
    a, b = rng.normal(0.0, sigma, 2)
    tilted = axis + a * e1 + b * e2
    return tilted / np.linalg.norm(tilted)


def _choose_trajectory(config: FactoryConfig, priors: PriorSet, seeds: SeedTree) -> dict:
    if config.probe.trajectory is None:
        index = int(seeds.rng("probe", "trajectory").integers(len(priors.trajectories)))
        return priors.trajectories[index]
    for item in priors.trajectories:
        if item["name"] == config.probe.trajectory:
            return item
    names = [item["name"] for item in priors.trajectories]
    raise ValueError(f"no trajectory {config.probe.trajectory!r} in priors {priors.name!r}; available {names}")


MIN_COVERED_UM = 100.0                  # a bank of 32 sites reaches at least this far into the stretch with units


def _sample_bank(total_um: float, seeds: SeedTree, bottom_um: float = 0.0) -> int:
    """Bank start (a multiple of 32 on the 384-site map) whose top site lies inside the trajectory."""
    sites = np1_sites()
    starts = np.arange(0, NP1_N_SITES - BANK_SIZE + 1, BANK_SIZE)
    tops = sites[starts + BANK_SIZE - 1, 1]
    inside = starts[(tops <= total_um) & (tops >= bottom_um + MIN_COVERED_UM)]
    candidates = inside if inside.size else starts[:1]  # no bank fits: use bank 0 and extend the tissue
    return int(candidates[seeds.rng("probe", "bank").integers(candidates.size)])


def _sample_linear_shift(total_um: float, seeds: SeedTree, bottom_um: float = 0.0) -> float:
    """Distance (um) to move the tip up the axis, so the 32-site array stays at y = 0..620 in the probe frame."""
    top_um = float(linear_probe_um(LINEAR_N_SITES).xyz_um()[:, 1].max())
    max_shift = max(0.0, total_um - (top_um + TISSUE_BEYOND_TOP_UM))
    if max_shift == 0.0:
        return 0.0
    return float(seeds.rng("probe", "offset").uniform(min(bottom_um, max_shift), max_shift))


def _fit_segments(spans: list[tuple[str, float, float, float | None, float]], lo_um: float,
                  hi_um: float) -> tuple[RegionSegment, ...]:
    """Clip to [lo_um, hi_um]; extend the first segment down to lo_um and the last one up to hi_um.

    Where the density was measured, the extension is a stretch without units: none were found beyond the outermost ones.
    """
    if spans[0][3] is not None:
        spans = [(spans[0][0], -np.inf, spans[0][1], 0.0, 0.0), *spans,
                 (spans[-1][0], spans[-1][2], np.inf, 0.0, 0.0)]
    kept = []
    for region, y_lo, y_hi, density, multiunit in spans:
        a, b = max(y_lo, lo_um), min(y_hi, hi_um)
        if b > a:
            kept.append([region, a, b, density, multiunit])
    if not kept:
        raise ValueError("no trajectory segment overlaps the recorded probe extent")
    kept[0][1] = lo_um
    kept[-1][2] = hi_um
    return tuple(RegionSegment(region=str(r), y_lo_um=float(a), y_hi_um=float(b), units_per_mm=d, multiunit_per_mm=m)
                 for r, a, b, d, m in kept)


def place_probe(config: FactoryConfig, priors: PriorSet, seeds: SeedTree) -> ProbePlacement:
    trajectory = _choose_trajectory(config, priors, seeds)
    rng = seeds.rng("probe", "jitter")
    tip = np.asarray(trajectory["tip_ccf_um"], dtype=np.float64) + rng.normal(0.0, TIP_JITTER_UM, 3)
    axis = _tilted_axis(trajectory["axis_y_ccf"], rng)
    spans = [(s["region"], float(s["y_lo_um"]), float(s["y_hi_um"]), s.get("units_per_mm"),
              float(s.get("multiunit_per_mm", 0.0))) for s in trajectory["segments"]]
    bottom_um, total_um = spans[0][1], spans[-1][2]

    kind = config.probe.kind
    first = config.probe.first_channel
    if kind == "np1_32" and first is None:
        first = _sample_bank(total_um, seeds, bottom_um)
    if kind == "linear32":
        shift_um = _sample_linear_shift(total_um, seeds, bottom_um)
        tip = tip + shift_um * axis
        spans = [(region, lo - shift_um, hi - shift_um, *rest) for region, lo, hi, *rest in spans]

    array = probe_array(kind, first_channel=first if first is not None else 0)
    ys = array.xyz_um()[:, 1]
    segments = _fit_segments(spans, min(0.0, float(ys.min()) - SPAN_MARGIN_UM),
                             float(ys.max()) + TISSUE_BEYOND_TOP_UM)
    return ProbePlacement(
        array=array,
        segments=segments,
        tip_ccf_um=tip,
        axes_ccf=axes_from_y(axis),
        trajectory=str(trajectory["name"]),
        provenance=f"{priors.status}:{trajectory.get('source', 'unknown')}",
    )
