"""Discrete-time conditional-intensity spike generator.

Per step h = spike_dt_s and neuron i:

    log lambda_i = log(rate_scale * base_i) + drive_i(t) + private_i(t) - normaliser_i - correction_i
                   + burst_gain_i * B_i(t) - adapt_gain_i * A_i(t) + coupling_gain * (W @ C)(t)

with the rate clipped at 400 Hz and P(spike in step) = 1 - exp(-lambda h). ``normaliser_i`` is the log time-mean of
exp(drive_i). ``correction_i`` is found by short pre-simulations so that the realised mean rate matches the target
despite refractoriness, burst and adaptation: for older priors at constant drive, for priors with a two-part private
fluctuation by measuring the response to constant rates and solving for the baseline over the drive itself. Coupling is not part of the pre-simulation, so switching it on
changes mean rates. Spikes are jittered uniformly inside their step;
the integer refractory window guarantees consecutive same-neuron spikes differ by at least refractory_ms.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from simfactory.config import FactoryConfig
from simfactory.contracts import Behavior, NeuronTable, SpikeTrains, StateSeries
from simfactory.latent import log_rate_drive, nearest_knot, ou_process
from simfactory.seeds import SeedTree

LOG_MAX_RATE = math.log(400.0)
BLOCK_S = 1.0                        # uniforms are drawn in fixed 1 s blocks, independent of total duration
CALIBRATION_S = 3.0
CALIBRATION_REPLICATES = 4
CALIBRATION_ITERATIONS = 3
CORRECTION_LIMIT = 4.0
RESPONSE_LEVELS_HZ = (1.0, 3.0, 8.0, 16.0, 30.0, 55.0, 100.0, 180.0, 300.0, 400.0)
RESPONSE_S = 4.0
RESPONSE_FAST_S = 32.0                 # long enough that a strongly fluctuating unit shows its rare peaks
RESPONSE_POINTS = 4000
COUPLING_TAU_S = 0.01
PRIVATE_TAU_S = 5.0                  # used when the priors give no time constant for private fluctuations
POSITIVE_SYNAPSE_FRACTION = 0.8
ATTENUATION_DEPTH = 0.25
ATTENUATION_TAU_S = 0.01
AMPLITUDE_RANGE = (0.3, 2.0)
_NEVER = -(1 << 40)


@dataclass(frozen=True)
class _Population:
    log_mu: np.ndarray                   # [M] baseline log-rate, normaliser and correction included
    burst_gain: np.ndarray
    burst_decay: np.ndarray              # exp(-h / burst_tau)
    adapt_gain: np.ndarray
    adapt_decay: np.ndarray
    refr_steps: np.ndarray               # int64 [M] = ceil(refractory / h) + 1
    coupling: sp.csr_matrix | None
    coupling_gain: float


def coupling_matrix(config: FactoryConfig, n: int, seeds: SeedTree) -> sp.csr_matrix:
    """Sparse signed matrix W[i, j]: effect of presynaptic j on target i. Sign is per presynaptic neuron (80% +)."""
    p = float(config.dynamics.coupling_probability)
    if p <= 0.0 or n == 0:
        return sp.csr_matrix((n, n))
    rng = seeds.rng("spikes", "coupling")
    mask = rng.random((n, n)) < p
    np.fill_diagonal(mask, False)
    sign = np.where(rng.random(n) < POSITIVE_SYNAPSE_FRACTION, 1.0, -1.0)
    return sp.csr_matrix(mask * sign[None, :])


def _simulate(pop: _Population, h: float, n_steps: int, drive_block: Callable[[int, int], np.ndarray],
              rng_block: Callable[[int], np.random.Generator]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the point process. Returns (step, neuron, jitter in [0, 1)) for every spike."""
    m = pop.log_mu.size
    block_steps = int(round(BLOCK_S / h))
    burst = np.zeros(m)
    adapt = np.zeros(m)
    refr_end = np.full(m, _NEVER, dtype=np.int64)
    pre = np.zeros(m)                    # coupling trace C
    decay_pre = math.exp(-h / COUPLING_TAU_S)
    has_coupling = pop.coupling is not None
    out_step, out_neuron, out_jitter = [], [], []
    for b0 in range(0, n_steps, block_steps):
        length = min(block_steps, n_steps - b0)
        rng = rng_block(b0 // block_steps)
        u_fire = rng.random((block_steps, m))
        u_jitter = rng.random((block_steps, m))
        drive = drive_block(b0, length)
        for j in range(length):
            s = b0 + j
            burst = np.where(s < refr_end, 0.0, np.where(s == refr_end, 1.0, burst * pop.burst_decay))
            lam = pop.log_mu + drive[j] + pop.burst_gain * burst - pop.adapt_gain * adapt
            if has_coupling:
                lam += pop.coupling_gain * (pop.coupling @ pre)
            np.minimum(lam, LOG_MAX_RATE, out=lam)
            p_step = -np.expm1(-np.exp(lam) * h)
            fire = np.flatnonzero((s >= refr_end) & (u_fire[j] < p_step))
            adapt *= pop.adapt_decay
            if has_coupling:
                pre *= decay_pre
            if fire.size:
                refr_end[fire] = s + pop.refr_steps[fire]
                adapt[fire] += 1.0
                if has_coupling:
                    pre[fire] += 1.0
                out_step.append(np.full(fire.size, s, dtype=np.int64))
                out_neuron.append(fire)
                out_jitter.append(u_jitter[j, fire])
    if not out_step:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(out_step), np.concatenate(out_neuron), np.concatenate(out_jitter)


def _tile(x: np.ndarray, reps: int) -> np.ndarray:
    return np.tile(x, reps)


def _calibrate_correction(target_hz: np.ndarray, neurons: NeuronTable, h: float, seeds: SeedTree) -> np.ndarray:
    """Per-neuron log-rate correction so that a zero-drive pre-simulation realises the target mean rate."""
    n = target_hz.size
    reps = CALIBRATION_REPLICATES
    steps = int(round(CALIBRATION_S / h))
    burst_gain = _tile(neurons["burst_gain"], reps)
    adapt_gain = _tile(neurons["adapt_gain"], reps)
    burst_decay = _tile(np.exp(-h / (neurons["burst_tau_ms"] / 1000.0)), reps)
    adapt_decay = _tile(np.exp(-h / (neurons["adapt_tau_ms"] / 1000.0)), reps)
    refr = _tile(_refractory_steps(neurons, h), reps)
    correction = np.zeros(n)
    zero_drive = lambda start, length: np.zeros((length, n * reps))  # noqa: E731
    for it in range(CALIBRATION_ITERATIONS):
        pop = _Population(_tile(np.log(target_hz) - correction, reps), burst_gain, burst_decay, adapt_gain,
                          adapt_decay, refr, None, 0.0)
        _, neuron, _ = _simulate(pop, h, steps, zero_drive,
                                 lambda k, it=it: seeds.rng("spikes", "calibration", it, k))
        counts = np.bincount(neuron, minlength=n * reps).reshape(reps, n).sum(axis=0)
        realised = (counts + 0.5) / (reps * CALIBRATION_S)   # +0.5 keeps the log finite at zero spikes
        correction = np.clip(correction + np.log(realised / target_hz), -CORRECTION_LIMIT, CORRECTION_LIMIT)
    return correction


def interpolate(drive: np.ndarray, b0: int, length: int, h: float, dt: float) -> np.ndarray:
    """Drive [T, N] on the grid ``dt`` at point-process steps b0 .. b0 + length - 1."""
    grid_pos = np.arange(b0, b0 + length) * h / dt
    i0 = np.minimum(np.floor(grid_pos).astype(np.int64), drive.shape[0] - 2)
    frac = np.clip(grid_pos - i0, 0.0, 1.0)[:, None]
    return drive[i0] * (1.0 - frac) + drive[i0 + 1] * frac


def log_mean_exp(drive: np.ndarray, h: float, dt: float) -> np.ndarray:
    """Log of the mean rate factor over all point-process steps. Interpolation makes a fast drive smoother than its grid."""
    fractions, total = np.arange(0.0, 1.0 - 1e-9, h / dt), 0.0
    for f in fractions:
        total = total + np.mean(np.exp(drive[:-1] * (1.0 - f) + drive[1:] * f), axis=0)
    return np.log(total / fractions.size)


def response_curve(neurons: NeuronTable | dict[str, np.ndarray], h: float,
                   rng_block: Callable[[int], np.random.Generator], fast: np.ndarray | None = None,
                   grid_dt_s: float = 0.005) -> np.ndarray:
    """Coefficients [3, N] of ln(realised / nominal rate) against ln(1 + r / 10 Hz), from runs at constant rates.

    ``fast`` [T, N] is a log-rate drive with time constants near those of the spike history. It is then part of the runs,
    normalised so that the nominal rate stays the mean rate, and the curve applies to the remaining slow drive. Spikes then
    cluster at any mean rate, so the curve gets a fourth coefficient, its value at r = 0.

    The curve passes through zero at r = 0, where refractoriness, bursts and adaptation have nothing to act on.
    """
    n, levels = neurons["burst_gain"].size, len(RESPONSE_LEVELS_HZ)
    nominal = np.repeat(np.asarray(RESPONSE_LEVELS_HZ), n)
    pop = _Population(np.log(nominal), _tile(neurons["burst_gain"], levels),
                      _tile(np.exp(-h / (neurons["burst_tau_ms"] / 1000.0)), levels), _tile(neurons["adapt_gain"], levels),
                      _tile(np.exp(-h / (neurons["adapt_tau_ms"] / 1000.0)), levels),
                      _tile(_refractory_steps(neurons, h), levels), None, 0.0)
    seconds = RESPONSE_S
    block = lambda start, length: np.zeros((length, n * levels))  # noqa: E731
    if fast is not None:
        seconds = min(RESPONSE_FAST_S, (fast.shape[0] - 1) * grid_dt_s)
        part = fast[: int(math.ceil(seconds / grid_dt_s)) + 1]
        part = part - log_mean_exp(part, h, grid_dt_s)
        block = lambda start, length: np.tile(interpolate(part, start, length, h, grid_dt_s), (1, levels))  # noqa: E731
    _, neuron, _ = _simulate(pop, h, int(round(seconds / h)), block, rng_block)
    counts = np.bincount(neuron, minlength=n * levels).reshape(levels, n)
    gain = np.log((counts + 1.0) / (np.asarray(RESPONSE_LEVELS_HZ)[:, None] * seconds + 1.0))
    basis = _response_basis(np.asarray(RESPONSE_LEVELS_HZ))                          # [levels, 3 or 4]
    if fast is not None:
        basis = np.column_stack([basis, np.ones(levels)])
    normal = np.einsum("li,ln,lj->nij", basis, counts + 1.0, basis) + 1e-3 * np.eye(basis.shape[1])
    return np.linalg.solve(normal, np.einsum("li,ln,ln->ni", basis, counts + 1.0, gain)[:, :, None])[:, :, 0].T


def _response_basis(rate_hz: np.ndarray) -> np.ndarray:
    u = np.log1p(rate_hz / 10.0)
    return np.stack([u, u ** 2, u ** 3], axis=-1)


def solve_baseline(target_hz: np.ndarray, drive: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Log baseline per neuron such that the time mean of the response to baseline + drive [T, N] equals the target.

    Uses that the drive changes slowly (0.1 s and more) compared with the spike history (about 0.01 s).
    """
    points = drive[np.linspace(0, drive.shape[0] - 1, min(drive.shape[0], RESPONSE_POINTS)).astype(np.int64)]
    base = np.log(target_hz)
    offset = curve[3] if curve.shape[0] == 4 else 0.0
    shift = np.log(np.mean(np.exp(points - points.max(axis=0)), axis=0)) + points.max(axis=0)
    low, high = base - shift - CORRECTION_LIMIT, base - shift + CORRECTION_LIMIT
    for _ in range(40):
        middle = 0.5 * (low + high)
        log_rate = np.minimum(middle + points, LOG_MAX_RATE)
        u = np.log1p(np.exp(log_rate) / 10.0)
        mean = np.exp(log_rate + offset + u * (curve[0] + u * (curve[1] + u * curve[2]))).mean(axis=0)
        low, high = np.where(mean < target_hz, middle, low), np.where(mean < target_hz, high, middle)
    return 0.5 * (low + high)


def _refractory_steps(neurons: NeuronTable | dict[str, np.ndarray], h: float) -> np.ndarray:
    return (np.ceil(neurons["refractory_ms"] / 1000.0 / h - 1e-9) + 1).astype(np.int64)


def private_drive(neurons: NeuronTable, n_steps: int, dt: float, seeds: SeedTree, slow: bool = True) -> np.ndarray:
    """Log-rate fluctuation of each neuron that no other neuron shares, [T, N]. Not a latent factor.

    ``slow=False`` gives the fast part alone.
    """
    out = np.zeros((n_steps, len(neurons)))
    slow_tau = np.where(neurons["private_slow_tau_s"] > 0, neurons["private_slow_tau_s"], PRIVATE_TAU_S)
    for i in np.flatnonzero(neurons["private_loading"] > 0) if slow else ():
        out[:, i] = neurons["private_loading"][i] * ou_process(n_steps, dt, slow_tau[i],
                                                               seeds.rng("spikes", "private", int(i)))
    for i in np.flatnonzero(neurons["private_fast_loading"] > 0):
        out[:, i] += neurons["private_fast_loading"][i] * ou_process(n_steps, dt, neurons["private_fast_tau_s"][i],
                                                                     seeds.rng("spikes", "private_fast", int(i)))
    return out


def prepare(config: FactoryConfig, neurons: NeuronTable, latent: StateSeries, behavior: Behavior,
            seeds: SeedTree) -> tuple[_Population, np.ndarray]:
    """Everything the point process needs: parameters with solved baselines, and the log-rate drive [T, N]."""
    n, h = len(neurons), float(config.dynamics.spike_dt_s)
    drive = log_rate_drive(config, neurons, latent, behavior).astype(np.float64)
    drive += private_drive(neurons, latent.n, latent.dt_s, seeds)
    drive_max = drive.max(axis=0)
    normaliser = drive_max + np.log(np.mean(np.exp(drive - drive_max), axis=0))
    target = float(config.population.rate_scale) * np.asarray(neurons["base_rate_hz"], dtype=np.float64)
    if latent.fields:
        fast = latent.fields["fast"][:, nearest_knot(neurons.xyz_um[:, 1], latent.field_depth_um)] \
            * neurons["fast_loading"] + private_drive(neurons, latent.n, latent.dt_s, seeds, slow=False)
        curve = response_curve(neurons, h, lambda k: seeds.rng("spikes", "response", k), fast, latent.dt_s)
        log_mu = solve_baseline(target, drive - fast, curve) - log_mean_exp(fast, h, latent.dt_s)
    elif "private_slow_tau_s" in neurons.columns:
        log_mu = solve_baseline(target, drive, response_curve(
            neurons, h, lambda k: seeds.rng("spikes", "response", k)))
    else:
        log_mu = np.log(target) - normaliser - _calibrate_correction(target, neurons, h, seeds)
    coupling = coupling_matrix(config, n, seeds) if config.dynamics.coupling_probability > 0 else None
    pop = _Population(log_mu, neurons["burst_gain"],
                      np.exp(-h / (neurons["burst_tau_ms"] / 1000.0)), neurons["adapt_gain"],
                      np.exp(-h / (neurons["adapt_tau_ms"] / 1000.0)), _refractory_steps(neurons, h),
                      coupling, float(config.dynamics.coupling_gain))
    return pop, drive


def generate_spikes(config: FactoryConfig, neurons: NeuronTable, latent: StateSeries, behavior: Behavior,
                    seeds: SeedTree) -> SpikeTrains:
    n = len(neurons)
    h = float(config.dynamics.spike_dt_s)
    fs = float(config.probe.sample_rate_hz)
    empty = SpikeTrains(np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0))
    if n == 0:
        return empty

    pop, drive = prepare(config, neurons, latent, behavior, seeds)
    n_steps = int(math.ceil(round(config.duration_s / h, 9)))
    step, neuron, jitter = _simulate(pop, h, n_steps, lambda b0, length: interpolate(drive, b0, length, h, latent.dt_s),
                                     lambda k: seeds.rng("spikes", "block", k))
    times = (step + jitter) * h
    sample = np.rint(times * fs).astype(np.int64)
    keep = sample < config.n_samples
    times, sample, neuron = times[keep], sample[keep], neuron[keep]
    order = np.lexsort((neuron, sample))
    times, sample, neuron = times[order], sample[order], neuron[order]
    neuron_id = np.asarray(neurons.neuron_id)[neuron].astype(np.int32)

    amplitude = _amplitude_scale(times, neuron, np.asarray(neurons["amplitude_cv"]), seeds)
    return SpikeTrains(times_s=times, sample=sample, neuron_id=neuron_id, amplitude_scale=amplitude)


def _amplitude_scale(times: np.ndarray, neuron: np.ndarray, cv: np.ndarray, seeds: SeedTree) -> np.ndarray:
    """Per-spike multiplicative jitter, clipped, then mildly attenuated right after a previous spike."""
    z = seeds.rng("waveforms", "amplitude").standard_normal(times.size)
    scale = np.clip(1.0 + cv[neuron] * z, *AMPLITUDE_RANGE)
    if times.size == 0:
        return scale
    by_neuron = np.lexsort((times, neuron))
    same = np.r_[False, neuron[by_neuron][1:] == neuron[by_neuron][:-1]]
    isi = np.full(times.size, np.inf)
    isi[by_neuron] = np.where(same, np.r_[np.inf, np.diff(times[by_neuron])], np.inf)
    return scale * (1.0 - ATTENUATION_DEPTH * np.exp(-isi / ATTENUATION_TAU_S))
