"""Resolved neurons and unresolved background units for one virtual session.

Positions are in the probe frame at zero drift. Every column draws from its own rng path,
``seeds.rng("neurons", segment_index, column)``, so changing one scale never reshuffles the other columns.
Assumption: resolved amplitudes are defined at the closest site at zero drift and do not depend on position,
because the priors carry no position-dependent amplitude model.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from simfactory.config import FactoryConfig
from simfactory.contracts import NEURON_COLUMNS, OPTIONAL_COLUMNS, HashUnits, NeuronTable, ProbePlacement
from simfactory.footprint import field_columns
from simfactory.motor import motor_columns
from simfactory.prior_set import PriorSet
from simfactory.seeds import SeedTree

SPAN_MARGIN_UM = 40.0
X_HALF_WIDTH_UM = 60.0
Z_MIN_UM, Z_SD_UM, Z_MAX_UM = 8.0, 30.0, 120.0
RATE_CLIP_HZ = (0.05, 100.0)
AMPLITUDE_CLIP_UV = (25.0, 800.0)
REFRACTORY_CLIP_MS = (1.0, 4.0)
REFRACTORY_LN_SD = 0.15
TAU_LN_SD = 0.2
NARROW_RATE_FACTOR = 2.0
NARROW_GAIN_FACTOR = 0.5
GAIN_GAMMA_SHAPE = 2.0
SHAPE_COLUMNS = ("trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio", "decay_um",
                 "propagation_ms_per_mm")
SHAPE_REL_BOUNDS = (0.3, 3.0)           # shape draws are clipped to [0.3 mean, 3 mean]
UNIT_LIBRARY_COLUMNS = ("narrow", "trough_ms", "peak_to_trough_ms", "repol_ratio", "repol_ms", "prepeak_ratio",
                        "propagation_ms_per_mm", "amplitude_z", "decay_z", "log10_rate_offset")
SHAPE_NOT_SHRUNK = ("decay_um",)        # template_similarity leaves the length constant alone
STIM_IPSI_RATIO = 0.3
SHARED_LOADINGS = ("shared1_loading", "shared2_loading")
PRIVATE_SCALE_MAX = 2.5
PRIVATE_RATE_HZ = 3.0                   # rate at which private.scale and the gains apply when a rate_slope is set
HEAVY_Z_MAX = 3.5                       # heavy_tailed holds draws beyond this
LATENT_LOADINGS = ("global_loading", "region_loading", "osc_loading", "arousal_gain")
TASK_GAINS = ("stim_gain", "stim_ipsi_gain", "choice_gain", "movement_gain", "movement_dir_gain", "lick_gain",
              "reward_gain")
KEPT_LATENT = {
    "independent": (),
    "global_ar1": ("global_loading",),
    "region_ar1": ("global_loading", "region_loading"),
    "task_glm": LATENT_LOADINGS,
    "task_shared2": ("osc_loading", "arousal_gain"),
    "task_local": ("osc_loading", "arousal_gain"),
}
HASH_X_HALF_WIDTH_UM = 150.0
HASH_Z_RANGE_UM = (40.0, 200.0)
HASH_DECAY_RANGE_UM = (45.0, 70.0)
HASH_TROUGH_MS = (0.15, 0.03, 0.07, 0.25)   # mean, sd, lower and upper clip
HASH_RATE_LN_SD = 0.7
HASH_AMPLITUDE_CLIP_UV = (2.0, 24.9)        # below the 25 uV resolved-unit floor; priors can raise the upper end
MULTIUNIT_AMPLITUDE_CLIP_UV = (15.0, 800.0)


def recorded_span_um(placement: ProbePlacement) -> tuple[float, float]:
    y = placement.array.xyz_um()[:, 1]
    return float(y.min()) - SPAN_MARGIN_UM, float(y.max()) + SPAN_MARGIN_UM


def session_log10_rate_shift(priors: PriorSet, seeds: SeedTree) -> float:
    """Firing level of this animal relative to the average one. Zero, without a draw, for priors that do not have it."""
    sd = priors.history_spread("log10_rate_session_sd", 0.0)
    return sd * float(seeds.rng("neurons", "session_rate").standard_normal()) if sd > 0.0 else 0.0


def session_density_factor(priors: PriorSet, seeds: SeedTree) -> float:
    sd = priors.session("ln_density_scale_sd")
    return float(np.exp(seeds.rng("animal", "density").normal(0.0, sd)))


def _units_per_mm(config: FactoryConfig, priors: PriorSet, region: str) -> float:
    if config.population.neurons_per_mm is not None:
        return float(config.population.neurons_per_mm)
    return priors.region_value(region, "units_per_mm")


def broad_log10_shift(narrow_fraction: float) -> float:
    """Log10 shift for broad units that keeps the expected region log10 rate unchanged after the narrow doubling."""
    if narrow_fraction >= 1.0:
        return 0.0
    return -narrow_fraction * np.log10(NARROW_RATE_FACTOR) / (1.0 - narrow_fraction)


def _gamma_gain(gen: np.random.Generator, mean: float, narrow: np.ndarray,
                shape: float = GAIN_GAMMA_SHAPE) -> np.ndarray:
    if mean <= 0.0:
        return np.zeros(narrow.size)
    gain = gen.gamma(shape, mean / shape, size=narrow.size)
    return np.where(narrow, NARROW_GAIN_FACTOR * gain, gain)


def burst_gain_ceiling(rate_hz: np.ndarray, tau_ms: np.ndarray, limit: float) -> np.ndarray:
    """Largest burst gain at which one spike triggers on average ``limit`` further spikes within its burst.

    After a spike the rate is r exp(g exp(-t / tau)), so the surplus is r tau Ein(g), Ein(g) = int_0^g (e^u - 1) / u du.
    Without a ceiling the tail of the gain distribution gives neurons that fire hundreds of spikes per burst.
    """
    gain = np.linspace(0.0, 12.0, 2401)
    slope = np.r_[1.0, np.expm1(gain[1:]) / gain[1:]]
    ein = np.r_[0.0, np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(gain))]
    return np.interp(limit / np.maximum(rate_hz * tau_ms / 1000.0, 1e-12), ein, gain)


def _firing_columns(config: FactoryConfig, priors: PriorSet, rng: Callable[[str], np.random.Generator],
                    region: str, narrow: np.ndarray, session_shift: float = 0.0,
                    rate_offset: np.ndarray | None = None,
                    measured_log10_rate: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n = narrow.size
    narrow_fraction = priors.region_value(region, "narrow_fraction")
    shift = np.where(narrow, np.log10(NARROW_RATE_FACTOR), broad_log10_shift(narrow_fraction))
    log10_rate = rng("base_rate_hz").normal(priors.region_value(region, "log10_rate_mean"),
                                            priors.region_value(region, "log10_rate_sd"), n)
    centre = priors.region_value(region, "log10_rate_mean")
    log10_rate = np.where(log10_rate < centre, centre + priors.history_spread("log10_rate_lower_ratio", 1.0)
                          * (log10_rate - centre), log10_rate)     # real rates have a longer tail towards silence
    if rate_offset is not None:
        log10_rate = centre + rate_offset
    if measured_log10_rate is not None:                              # the rate of a real cluster, taken as it is
        log10_rate, shift, session_shift = measured_log10_rate, np.zeros(n), 0.0
    amplitude = np.clip(np.exp(rng("amplitude_uv").normal(priors.region_value(region, "ln_amplitude_mean"),
                                                          priors.region_value(region, "ln_amplitude_sd"), n)),
                        *AMPLITUDE_CLIP_UV) * config.population.amplitude_scale
    refractory = priors.session("refractory_ms") * np.exp(
        rng("refractory_ms").normal(0.0, priors.history_spread("refractory_ln_sd", REFRACTORY_LN_SD), n))
    out = {
        "base_rate_hz": np.clip(10.0 ** (log10_rate + shift + session_shift),
                                priors.history_spread("rate_floor_hz", RATE_CLIP_HZ[0]), RATE_CLIP_HZ[1]),
        "refractory_ms": np.clip(refractory, *REFRACTORY_CLIP_MS),
        "burst_gain": _gamma_gain(rng("burst_gain"), priors.region_value(region, "burst_gain_mean"), narrow,
                                  priors.history_spread("burst_gamma_shape", GAIN_GAMMA_SHAPE)),
        "burst_tau_ms": priors.session("burst_tau_ms") * np.exp(rng("burst_tau_ms").normal(0.0, TAU_LN_SD, n)),
        "adapt_gain": _gamma_gain(rng("adapt_gain"), priors.region_value(region, "adapt_gain_mean"), narrow,
                                  priors.history_spread("adapt_gamma_shape", GAIN_GAMMA_SHAPE)),
        "adapt_tau_ms": priors.session("adapt_tau_ms") * np.exp(rng("adapt_tau_ms").normal(
            0.0, priors.history_spread("adapt_tau_ln_sd", TAU_LN_SD), n)),
        "amplitude_uv": amplitude,
        "amplitude_cv": np.full(n, config.population.amplitude_jitter_cv),
    }
    limit = priors.history_spread("burst_offspring_max", 0.0)
    if limit > 0.0:
        out["burst_gain"] = np.minimum(out["burst_gain"], burst_gain_ceiling(
            out["base_rate_hz"] * config.population.rate_scale, out["burst_tau_ms"], limit))
    ceiling = priors.history_spread("adapt_suppression_max", 0.0)
    if ceiling > 0.0:        # gain * rate * tau is the mean suppression; beyond this limit a fast unit cannot reach its rate
        out["adapt_gain"] = np.minimum(out["adapt_gain"], ceiling / (
            out["base_rate_hz"] * config.population.rate_scale * out["adapt_tau_ms"] / 1000.0))
    return out


def _shape_columns(priors: PriorSet, rng: Callable[[str], np.random.Generator],
                   narrow: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in SHAPE_COLUMNS:
        mean_b, sd_b = priors.shape("broad", key)
        mean_n, sd_n = priors.shape("narrow", key)
        mean = np.where(narrow, mean_n, mean_b)
        sd = np.where(narrow, sd_n, sd_b)
        draw = mean + sd * rng(key).standard_normal(narrow.size)
        if key == "propagation_ms_per_mm":
            out[key] = np.maximum(draw, 0.0)
        else:
            bound_a, bound_b = SHAPE_REL_BOUNDS[0] * mean, SHAPE_REL_BOUNDS[1] * mean
            out[key] = np.clip(draw, np.minimum(bound_a, bound_b), np.maximum(bound_a, bound_b))
    block = priors.payload.get("footprint_field")
    if block is not None:   # optional: footprint irregularity; absent from the table when the priors lack it
        out.update(field_columns(block, rng, narrow.size))
    return out


def _library_units(priors: PriorSet, rng: Callable[[str], np.random.Generator],
                   narrow: np.ndarray) -> dict[str, np.ndarray] | None:
    """One real unit of the same waveform class per neuron: the columns of calibrate/unit_library.py."""
    library = priors.unit_library
    if library is None:
        return None
    table = {name: library[:, k] for k, name in enumerate(UNIT_LIBRARY_COLUMNS)}
    u = rng("unit_library").uniform(size=narrow.size)
    row = np.empty(narrow.size, dtype=np.int64)
    for flag in (False, True):
        pool = np.flatnonzero(table["narrow"] == flag)
        mask = narrow == flag
        row[mask] = pool[(u[mask] * pool.size).astype(np.int64)]
    return {key: values[row] for key, values in table.items()}


def _library_columns(config: FactoryConfig, priors: PriorSet, units: dict[str, np.ndarray] | None, region: str,
                     narrow: np.ndarray) -> dict[str, np.ndarray]:
    """Shape, amplitude and decay of whole real units instead of independent draws."""
    if units is None:
        return {}
    out = {key: units[key] for key in SHAPE_COLUMNS if key != "decay_um"}
    out["amplitude_uv"] = config.population.amplitude_scale * np.clip(np.exp(
        priors.region_value(region, "ln_amplitude_mean") + priors.region_value(region, "ln_amplitude_sd")
        * units["amplitude_z"]), *AMPLITUDE_CLIP_UV)
    decay = [priors.shape("narrow" if flag else "broad", "decay_um") for flag in narrow]
    mean, sd = np.array(decay, dtype=np.float64).reshape(-1, 2).T
    out["decay_um"] = np.clip(mean + sd * units["decay_z"], SHAPE_REL_BOUNDS[0] * mean, SHAPE_REL_BOUNDS[1] * mean)
    return out


def heavy_tailed(z: np.ndarray, tail: float, skew: float = 0.0) -> np.ndarray:
    """Tukey's g-and-h transform of standard-normal draws. ``tail`` stretches both ends, ``skew`` the upper one."""
    z = np.clip(z, -HEAVY_Z_MAX, HEAVY_Z_MAX)
    core = z if skew == 0.0 else np.expm1(skew * z) / skew
    return core * np.exp(0.5 * tail * z * z)


def _loading_columns(config: FactoryConfig, priors: PriorSet, rng: Callable[[str], np.random.Generator],
                     region: str, rate_hz: np.ndarray) -> dict[str, np.ndarray]:
    n, tuning = rate_hz.size, priors.tuning

    def gain(name: str, mean: float, sd: float, kind: str, slope: str = "rate_slope") -> np.ndarray:
        """Normal over neurons, or heavy-tailed and growing with the rate: adaptation shrinks the effect of any input
        in fast neurons, and real fast neurons do not respond less."""
        if tuning is None:
            return rng(name).normal(mean, sd, n)
        value = (mean + sd * heavy_tailed(rng(name).standard_normal(n), tuning.get(f"{kind}_tail", tuning["tail"]),
                                          tuning.get(f"{kind}_skew", 0.0))) * (rate_hz / PRIVATE_RATE_HZ) ** tuning[slope]
        limit = np.log(np.maximum(tuning["peak_rate_hz"] / rate_hz, 1.0))      # full input takes no neuron beyond this rate
        return np.clip(value, -limit, limit)

    shared = config.dynamics.shared_gain
    move = config.behavior.movement_gain
    stim_sd = priors.region_value(region, "stim_gain_sd")
    region_sd = priors.region_value(region, "region_loading_sd")
    stim = gain("stim_gain", 0.0, stim_sd, "stim")
    stim_ipsi = STIM_IPSI_RATIO * stim + rng("stim_ipsi_gain").normal(0.0, STIM_IPSI_RATIO * stim_sd, n)
    return {
        "global_loading": rng("global_loading").normal(0.0, priors.region_value(region, "global_loading_sd"), n)
        * shared,
        "region_loading": region_sd * rng("region_loading").normal(priors.region_loading_mean_ratio, 1.0, n) * shared,
        "osc_loading": rng("osc_loading").normal(0.0, priors.dynamics("osc_loading_sd"), n) * shared,
        "private_loading": np.abs(rng("private_loading").normal(0.0, priors.private_loading_sd, n)),
        "stim_gain": stim,
        "stim_ipsi_gain": stim_ipsi,
        "choice_gain": gain("choice_gain", 0.0, priors.region_value(region, "choice_gain_sd"), "choice"),
        "movement_gain": move * gain("movement_gain", priors.region_value(region, "movement_gain_mean"),
                                     priors.region_value(region, "movement_gain_sd"), "movement",
                                     "movement_rate_slope"),
        "movement_dir_gain": rng("movement_dir_gain").normal(0.0, priors.dynamics("movement_dir_gain_sd"), n) * move,
        "lick_gain": rng("lick_gain").normal(0.0, priors.dynamics("lick_gain_sd"), n),
        "reward_gain": rng("reward_gain").normal(0.0, priors.dynamics("reward_gain_sd"), n),
        "arousal_gain": rng("arousal_gain").normal(0.0, priors.dynamics("arousal_gain_sd"), n),
        "movement_lag_s": rng("movement_lag_s").normal(priors.dynamics("movement_lag_s_mean"),
                                                       priors.dynamics("movement_lag_s_sd"), n),
    }


def _shared_columns(config: FactoryConfig, priors: PriorSet, seeds: SeedTree, rng: Callable[[str], np.random.Generator],
                    region: str, n: int) -> dict[str, np.ndarray]:
    """Loadings on the two shared factors. A region has no factor of its own, only a tendency to load alike."""
    shared = priors.shared
    if (config.dynamics.mode or priors.latent_mode) != "task_shared2":
        return {}
    if shared is None:
        raise ValueError(f"priors {priors.name!r} do not describe shared factors; use another dynamics.mode")
    out = {}
    for k, name in enumerate(SHARED_LOADINGS):
        fraction = shared["region_fraction"][k]
        regional = seeds.rng("neurons", "region_mean", region, name).normal()
        unit = np.sqrt(fraction) * regional + np.sqrt(1.0 - fraction) * rng(name).standard_normal(n)
        out[name] = shared["loading_sd"][k] * (shared["loading_mean_ratio"][k] + unit) * config.dynamics.shared_gain
    return out


def _field_loading_columns(config: FactoryConfig, priors: PriorSet, rng: Callable[[str], np.random.Generator],
                           rate_hz: np.ndarray) -> dict[str, np.ndarray]:
    """Loadings on the fast and the slow field, normal at a given rate. A minority is negative, as in the data."""
    if (config.dynamics.mode or priors.latent_mode) != "task_local" or priors.local is None:
        return {}
    p, n = priors.local, rate_hz.size
    scale = config.dynamics.shared_gain * (rate_hz / PRIVATE_RATE_HZ) ** p.get("loading_rate_slope", 0.0)
    out = {f"{name}_loading": scale * p["loading_mean"][k]
           * (1.0 + p["loading_cv"][k] * rng(f"{name}_loading").standard_normal(n))
           for k, name in enumerate(("fast", "slow"))}
    if p.get("state_loading_sd"):
        out["state_loading"] = scale * p["state_loading_sd"] * rng("state_loading").standard_normal(n)
    return out


def _private_columns(priors: PriorSet, rng: Callable[[str], np.random.Generator], n: int,
                     rate_hz: np.ndarray) -> dict[str, np.ndarray]:
    private = priors.private
    if private is None:
        return {}
    scale = private["scale"] * np.exp(private["ln_sd"] * rng("private_scale").standard_normal(n))
    if private.get("rate_slope"):          # units with low rates fluctuate more
        scale = scale * (rate_hz / PRIVATE_RATE_HZ) ** -private["rate_slope"]
    scale = np.minimum(scale, PRIVATE_SCALE_MAX)
    return {"private_loading": scale * np.sqrt(1.0 - private["fast_fraction"]),
            "private_fast_loading": scale * np.sqrt(private["fast_fraction"]),
            "private_fast_tau_s": np.full(n, float(private["fast_tau_s"])),
            "private_slow_tau_s": np.full(n, float(private["slow_tau_s"]))}


def _draw_segment(config: FactoryConfig, priors: PriorSet, seeds: SeedTree, index: int, region: str,
                  y_lo_um: float, y_hi_um: float, n: int, isolated: bool = True) -> dict[str, np.ndarray]:
    """Neurons of one stretch. Poorly isolated clusters take rate and amplitude together from one real cluster; the rest
    of their parameters follow the same rules as well isolated neurons, for lack of measurements."""
    def rng(column: str) -> np.random.Generator:
        return seeds.rng("neurons", *(() if isolated else ("multiunit",)), index, column)

    narrow = rng("cell_class").uniform(size=n) < priors.region_value(region, "narrow_fraction")
    x = rng("x").uniform(-X_HALF_WIDTH_UM, X_HALF_WIDTH_UM, n)
    y = rng("y").uniform(y_lo_um, y_hi_um, n)
    z = np.minimum(Z_MIN_UM + np.abs(rng("z").normal(0.0, Z_SD_UM, n)), Z_MAX_UM)
    block: dict[str, np.ndarray] = {
        "region": np.full(n, region, dtype=object),
        "narrow": narrow,
        "xyz": np.column_stack([x, y, z]),
    }
    units = _library_units(priors, rng, narrow)
    cluster = None if isolated else priors.multiunit[rng("cluster").integers(len(priors.multiunit), size=n)]
    block.update(_firing_columns(config, priors, rng, region, narrow, session_log10_rate_shift(priors, seeds),
                                 None if units is None else units["log10_rate_offset"],
                                 None if cluster is None else cluster[:, 0]))
    block.update(_shape_columns(priors, rng, narrow))
    block.update(_library_columns(config, priors, units, region, narrow))
    if cluster is not None:
        block["amplitude_uv"] = config.population.amplitude_scale * np.clip(np.exp(cluster[:, 1]), *MULTIUNIT_AMPLITUDE_CLIP_UV)
    if priors.multiunit is not None:
        block["multiunit"] = np.full(n, float(not isolated))
    block.update(_loading_columns(config, priors, rng, region, block["base_rate_hz"]))
    block.update(_shared_columns(config, priors, seeds, rng, region, n))
    block.update(_field_loading_columns(config, priors, rng, block["base_rate_hz"]))
    block.update(_private_columns(priors, rng, n, block["base_rate_hz"]))
    block.update(motor_columns(config, rng, n))
    return block


def _densities(config: FactoryConfig, priors: PriorSet, overlaps: list[tuple[int, str, float, float]],
               measured: list[float | None]) -> list[float]:
    """Units per mm of every stretch. A configured density sets the mean; a measured profile keeps its shape."""
    if None in measured:
        return [_units_per_mm(config, priors, region) for _, region, *_ in overlaps]
    if config.population.neurons_per_mm is None:
        return measured
    length = np.array([hi - lo for *_, lo, hi in overlaps])
    mean = float(np.dot(measured, length) / length.sum())
    return [config.population.neurons_per_mm * (d / mean if mean > 0 else 1.0) for d in measured]


def _segment_counts(config: FactoryConfig, priors: PriorSet, seeds: SeedTree,
                    overlaps: list[tuple[int, str, float, float]], measured: list[float | None]) -> np.ndarray:
    density = session_density_factor(priors, seeds) * config.population.density_scale
    counts = np.array([
        seeds.rng("neurons", index, "count").poisson(per_mm * density * (hi - lo) / 1000.0)
        for (index, _, lo, hi), per_mm in zip(overlaps, _densities(config, priors, overlaps, measured))
    ], dtype=np.int64)
    if counts.sum() == 0:
        counts[seeds.rng("neurons", "fallback").integers(len(overlaps))] = 1
    return counts


def _take(arrays: dict[str, np.ndarray], index: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[index] for key, value in arrays.items()}


def _apply_dynamics_mode(columns: dict[str, np.ndarray], mode: str) -> None:
    keep = KEPT_LATENT[mode]
    for name in LATENT_LOADINGS:
        if name not in keep:
            columns[name] = np.zeros_like(columns[name])
    if not mode.startswith("task"):
        for name in TASK_GAINS:
            columns[name] = np.zeros_like(columns[name])


def sample_neurons(config: FactoryConfig, priors: PriorSet, placement: ProbePlacement,
                   seeds: SeedTree) -> NeuronTable:
    lo, hi = recorded_span_um(placement)
    overlaps = [(index, seg.region, max(seg.y_lo_um, lo), min(seg.y_hi_um, hi))
                for index, seg in enumerate(placement.segments)
                if min(seg.y_hi_um, hi) > max(seg.y_lo_um, lo)]
    counts = _segment_counts(config, priors, seeds, overlaps,
                             [placement.segments[index].units_per_mm for index, *_ in overlaps])
    blocks = [_draw_segment(config, priors, seeds, index, region, a, b, int(n))
              for (index, region, a, b), n in zip(overlaps, counts) if n > 0]
    if priors.multiunit is not None and config.population.multiunit_scale > 0:
        scale = config.population.multiunit_scale * config.population.density_scale * session_density_factor(priors, seeds)
        for index, region, a, b in overlaps:
            expected = scale * placement.segments[index].multiunit_per_mm * (b - a) / 1000.0
            n = int(seeds.rng("neurons", "multiunit", index, "count").poisson(expected))
            if n > 0:
                blocks.append(_draw_segment(config, priors, seeds, index, region, a, b, n, isolated=False))
    merged = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}

    total = merged["narrow"].size
    cap = config.population.max_neurons
    if total > cap:
        keep = np.sort(seeds.rng("neurons", "subset").choice(total, size=cap, replace=False))
        merged = _take(merged, keep)
    merged = _take(merged, np.argsort(merged["xyz"][:, 1], kind="stable"))

    similarity = config.population.template_similarity
    for key in SHAPE_COLUMNS:
        if key not in SHAPE_NOT_SHRUNK:
            merged[key] = (1.0 - similarity) * merged[key] + similarity * merged[key].mean()

    columns = {name: merged[name] for name in (*NEURON_COLUMNS, *OPTIONAL_COLUMNS) if name in merged}
    _apply_dynamics_mode(columns, config.dynamics.mode or priors.latent_mode)
    narrow = merged["narrow"]
    xyz = merged["xyz"]
    return NeuronTable(
        neuron_id=np.arange(xyz.shape[0], dtype=np.int32),
        region=tuple(str(r) for r in merged["region"]),
        cell_class=tuple("narrow" if flag else "broad" for flag in narrow),
        xyz_um=xyz.astype(np.float64),
        ccf_um=placement.to_ccf(xyz),
        columns={name: np.asarray(values, dtype=np.float64) for name, values in columns.items()},
    )


def _empty_hash_units() -> HashUnits:
    return HashUnits(
        xyz_um=np.zeros((0, 3)), amplitude_uv=np.zeros(0), decay_um=np.zeros(0), trough_ms=np.zeros(0),
        sample=np.zeros(0, dtype=np.int64), unit=np.zeros(0, dtype=np.int32),
    )


def sample_hash_units(config: FactoryConfig, priors: PriorSet, placement: ProbePlacement, seeds: SeedTree,
                      n_samples: int) -> HashUnits:
    lo, hi = recorded_span_um(placement)
    rate_units = priors.session("hash_units_per_mm") * config.recording.hash_scale * (hi - lo) / 1000.0
    n_units = int(seeds.rng("hash", "count").poisson(rate_units)) if rate_units > 0 else 0
    if n_units == 0:
        return _empty_hash_units()

    xyz = np.column_stack([
        seeds.rng("hash", "x").uniform(-HASH_X_HALF_WIDTH_UM, HASH_X_HALF_WIDTH_UM, n_units),
        seeds.rng("hash", "y").uniform(lo, hi, n_units),
        seeds.rng("hash", "z").uniform(*HASH_Z_RANGE_UM, n_units),
    ])
    amplitude = np.clip(priors.history_spread("hash_amplitude_min_uv", 0.0)
                        + seeds.rng("hash", "amplitude").exponential(priors.session("hash_amplitude_uv"), n_units),
                        HASH_AMPLITUDE_CLIP_UV[0], priors.history_spread("hash_amplitude_max_uv", HASH_AMPLITUDE_CLIP_UV[1]))
    decay = seeds.rng("hash", "decay").uniform(*HASH_DECAY_RANGE_UM, n_units)
    trough_mean, trough_sd, trough_lo, trough_hi = HASH_TROUGH_MS
    trough = np.clip(seeds.rng("hash", "trough").normal(trough_mean, trough_sd, n_units), trough_lo, trough_hi)
    rate_hz = priors.session("hash_rate_hz") * np.exp(seeds.rng("hash", "rate").normal(0.0, HASH_RATE_LN_SD, n_units))

    duration_s = n_samples / config.probe.sample_rate_hz
    events_per_unit = seeds.rng("hash", "event_count").poisson(rate_hz * duration_s)
    total = int(events_per_unit.sum())
    sample = seeds.rng("hash", "event_sample").integers(0, n_samples, total).astype(np.int64)
    unit = np.repeat(np.arange(n_units, dtype=np.int32), events_per_unit)
    order = np.argsort(sample, kind="stable")
    return HashUnits(
        xyz_um=xyz,
        amplitude_uv=amplitude,
        decay_um=decay,
        trough_ms=trough,
        sample=sample[order],
        unit=unit[order],
    )
