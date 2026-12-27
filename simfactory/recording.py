"""Virtual recorder: renders the voltage trace of a VirtualSession as a pure function of the session.

Output is computed on fixed 1 s blocks (block k covers samples [k*fs, (k+1)*fs)), so any chunking of
``render`` gives bit-identical samples. Components are summed in the canonical order of COMPONENTS.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from scipy.linalg import cholesky
from scipy.signal import firwin2, lfilter, oaconvolve

from scripts.quantize_adc import round_half_away_from_zero
from simfactory.contracts import (CHANNEL_DEAD, CHANNEL_GOOD, CHANNEL_NOISY, Artifacts, ChannelState,
                                  DriftTrace, VirtualSession)
from simfactory.footprint import field_coefficients, field_ratio, width_scale
from simfactory.prior_set import PriorSet
from simfactory.waveforms import (ALWAYS_INCLUDE_RADIUS_UM, HASH_RADIUS_UM, MAX_FOOTPRINT_RADIUS_UM, MIN_SPIKE_UV,
                                  TemplateShape, closest_site_index, decay_gain,
                                  hash_shape, kernel_length, kernel_trough_index, neuron_shape, reference_gain,
                                  site_delays_ms, template_kernel)

COMPONENTS = ("spikes", "hash", "noise", "artifacts", "offset")
DRIFT_DT_S = 0.1
DRIFT_TAU_S = 60.0
DRIFT_MARGIN_S = 5.0
DRIFT_DEPTHS = 5
DRIFT_GRADIENT = 0.2
CHANNEL_LOGNORMAL_SD = 0.08
NOISY_NOISE_FACTOR = 4.0
DEAD_NOISE_UV = 1.0
GAIN_BOUNDS = (0.5, 1.5)
ARTIFACT_GAIN_SD = 0.05
ARTIFACT_LOGNORMAL_SD = 0.3
ARTIFACT_DURATION_MS = (1.0, 4.0)
NOISE_FIR_TAPS = 129
NOISE_BAND_HZ = (300.0, 5000.0)
NOISE_BAND_POWER_DROP_DB = 6.0
NOISE_BAND_EDGES_HZ = tuple(float(v) for v in np.geomspace(300.0, 15000.0, 9))
NOISE_SPATIAL_UM = 60.0            # used when neither the config nor the priors set them
NOISE_SHARED_FRACTION = 0.3
_TEMPLATE_CACHE_SIZE = 4096


class _LRU:
    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._data: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: Any, value: Any) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._capacity:
            self._data.popitem(last=False)


def drift_at(drift: DriftTrace, t_s: np.ndarray | float, y_um: np.ndarray | float) -> np.ndarray:
    """Bilinear interpolation of the displacement at time(s) t_s and depth(s) y_um (clamped to the grid)."""
    times, depths, disp = drift.t_s, drift.depths_um, drift.displacement_um
    t = np.clip(np.asarray(t_s, dtype=np.float64), times[0], times[-1])
    y = np.clip(np.asarray(y_um, dtype=np.float64), depths[0], depths[-1])
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    j = np.clip(np.searchsorted(depths, y, side="right") - 1, 0, len(depths) - 2)
    wt = (t - times[i]) / (times[i + 1] - times[i])
    wy = (y - depths[j]) / (depths[j + 1] - depths[j])
    lower = (1.0 - wy) * disp[i, j] + wy * disp[i, j + 1]
    upper = (1.0 - wy) * disp[i + 1, j] + wy * disp[i + 1, j + 1]
    return (1.0 - wt) * lower + wt * upper


def _ou_path(rng: np.random.Generator, n: int, dt_s: float, tau_s: float, rms: float) -> np.ndarray:
    """Ornstein-Uhlenbeck path with stationary RMS ``rms`` that starts at exactly 0."""
    a = float(np.exp(-dt_s / tau_s))
    innovations = rng.standard_normal(n)
    innovations[0] = 0.0
    return lfilter([rms * np.sqrt(1.0 - a * a)], [1.0, -a], innovations)


def sample_channels(config: Any, priors: PriorSet, placement: Any, seeds: Any) -> ChannelState:
    rec = config.recording
    n_ch = placement.array.n_channels
    rng = seeds.rng("channels")
    if rec.noise_uv is None:
        session_noise = float(np.exp(priors.session("ln_noise_uv_mean")
                                     + priors.session("ln_noise_uv_sd") * rng.standard_normal()))
    else:
        session_noise = float(rec.noise_uv)
    session_noise *= rec.noise_scale
    noise_uv = session_noise * np.exp(CHANNEL_LOGNORMAL_SD * rng.standard_normal(n_ch))

    dead = np.zeros(n_ch, dtype=bool)
    if rec.dead_fraction is not None:
        dead[rng.permutation(n_ch)[: int(round(rec.dead_fraction * n_ch))]] = True
    else:
        dead = rng.random(n_ch) < priors.session("dead_fraction_mean")
    noisy = np.zeros(n_ch, dtype=bool)
    if rec.noisy_fraction is not None:
        candidates = rng.permutation(np.flatnonzero(~dead))
        noisy[candidates[: int(round(rec.noisy_fraction * n_ch))]] = True
    else:
        noisy = (~dead) & (rng.random(n_ch) < priors.session("noisy_fraction_mean"))

    noise_uv = np.where(noisy, noise_uv * NOISY_NOISE_FACTOR, noise_uv)
    noise_uv = np.where(dead, DEAD_NOISE_UV, noise_uv)
    gain = np.clip(1.0 + rec.gain_sd * rng.standard_normal(n_ch), *GAIN_BOUNDS)
    offset = rec.offset_sd_uv * rng.standard_normal(n_ch)
    status = np.where(dead, CHANNEL_DEAD, np.where(noisy, CHANNEL_NOISY, CHANNEL_GOOD)).astype(np.int8)
    if rec.common_noise_uv is not None:
        common = float(rec.common_noise_uv)
    else:
        prior = priors.common_noise_ln()
        common = 0.0 if prior is None else \
            float(np.exp(prior[0] + prior[1] * seeds.rng("channels", "common_noise").standard_normal()))
    return ChannelState(gain=gain, offset_uv=offset, noise_uv=noise_uv, status=status,
                        common_noise_uv=common * rec.noise_scale)


def sample_drift(config: Any, priors: PriorSet, placement: Any, seeds: Any) -> DriftTrace:
    rec = config.recording
    rng = seeds.rng("drift")
    n_steps = int(np.ceil((config.duration_s + DRIFT_MARGIN_S) / DRIFT_DT_S)) + 1
    t_s = np.arange(n_steps) * DRIFT_DT_S
    if rec.drift_um is None:
        rms = float(np.exp(priors.session("ln_drift_um_mean") + priors.session("ln_drift_um_sd")
                           * rng.standard_normal()))
    else:
        rms = float(rec.drift_um)
    slow = _ou_path(rng, n_steps, DRIFT_DT_S, DRIFT_TAU_S, rms)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    site_y = placement.array.xyz_um()[:, 1]
    depths = np.linspace(site_y.min(), site_y.max(), DRIFT_DEPTHS)
    ramp = np.linspace(-1.0, 1.0, DRIFT_DEPTHS)
    gradient = 1.0 + DRIFT_GRADIENT * sign * ramp
    displacement = slow[:, None] * gradient[None, :] + rec.drift_speed_um_per_s * t_s[:, None]
    return DriftTrace(t_s=t_s, depths_um=depths, displacement_um=displacement)


def sample_artifacts(config: Any, placement: Any, seeds: Any) -> Artifacts:
    rec = config.recording
    fs = float(config.probe.sample_rate_hz)
    rng = seeds.rng("artifacts")
    n_ch = placement.array.n_channels
    count = int(rng.poisson(rec.artifact_rate_hz * config.duration_s))
    times = np.sort(rng.uniform(0.0, config.duration_s, count))
    sample = np.minimum(np.rint(times * fs).astype(np.int64), config.n_samples - 1)
    sign = np.where(rng.random(count) < 0.5, -1.0, 1.0)
    amplitude = sign * rec.artifact_uv * np.exp(ARTIFACT_LOGNORMAL_SD * rng.standard_normal(count))
    duration = rng.uniform(*ARTIFACT_DURATION_MS, size=count)
    channel_gain = 1.0 + ARTIFACT_GAIN_SD * rng.standard_normal((count, n_ch))
    return Artifacts(sample=sample, amplitude_uv=amplitude, duration_ms=duration, channel_gain=channel_gain)


def _noise_fir(fs: float, band_db: tuple[float, ...] | None = None) -> np.ndarray:
    """Noise colouring filter with unit output variance.

    ``band_db`` is the power in each band of NOISE_BAND_EDGES_HZ, interpolated between band centres. Without it, a
    mild low-pass: power falls by NOISE_BAND_POWER_DROP_DB between the edges of NOISE_BAND_HZ.
    """
    if band_db is None:
        low, high = NOISE_BAND_HZ
        ratio = 10.0 ** (-NOISE_BAND_POWER_DROP_DB / 20.0)
        freqs, gains = [0.0, low, high, fs / 2.0], [1.0, 1.0, ratio, ratio]
    else:
        centres = np.sqrt(np.multiply(NOISE_BAND_EDGES_HZ[:-1], NOISE_BAND_EDGES_HZ[1:]))
        keep = centres < fs / 2.0
        amplitude = 10.0 ** (np.asarray(band_db)[keep] / 20.0)
        freqs = [0.0, *centres[keep], fs / 2.0]
        gains = [amplitude[0], *amplitude, amplitude[-1]]
    taps = firwin2(NOISE_FIR_TAPS, freqs, gains, fs=fs)
    return (taps / np.sqrt(np.sum(taps**2))).astype(np.float32)


class Recorder:
    """Renders ``session`` in microvolts. ``render`` is pure: any chunking gives identical samples."""

    def __init__(self, session: VirtualSession) -> None:
        self.session = session
        fs = float(session.sample_rate_hz)
        self.fs = fs
        self.block_len = int(round(fs))
        if abs(self.block_len - fs) > 1e-9:
            raise ValueError("sample rate must be an integer number of samples per block")
        self.n_samples = int(session.n_samples)
        self.rec = session.config.recording
        if self.rec.decay_model is None:
            raise ValueError("the session config has no decay model; build sessions with generate_session")
        self.site_xyz = session.placement.array.xyz_um()
        self.n_channels = self.site_xyz.shape[0]
        self.site_y = self.site_xyz[:, 1]

        channels = session.channels
        self.dead = channels.status == CHANNEL_DEAD
        live = (~self.dead).astype(np.float32)
        self.gain_any = channels.gain.astype(np.float32)
        self.gain_live = self.gain_any * live
        self.offset_live = channels.offset_uv.astype(np.float32) * live
        self.noise_uv = channels.noise_uv.astype(np.float64)

        neurons = session.neurons
        self.neuron_xyz = neurons.xyz_um
        self.neuron_decay = neurons["decay_um"]
        self.neuron_amp = neurons["amplitude_uv"]
        self.neuron_prop = neurons["propagation_ms_per_mm"]
        # Optional footprint irregularity (simfactory/footprint.py). All zero unless the priors carry it.
        self.neuron_field_sd = neurons["footprint_field_sd"]
        self.neuron_field_length = neurons["footprint_length_um"]
        self.neuron_width = neurons["footprint_width_per_100um"]
        self._field_coefficients: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.hash_units = session.hash_units
        hash_prop = float(np.median(self.neuron_prop)) if len(neurons) else 0.0
        self.hash_prop = hash_prop

        self.spike_sample = session.spikes.sample.astype(np.int64)
        self.spike_neuron = session.spikes.neuron_id.astype(np.int64)
        self.spike_scale = session.spikes.amplitude_scale.astype(np.float64)
        self.pre_samples = kernel_trough_index(fs)
        nearest = closest_site_index(self.neuron_xyz, self.site_xyz) if len(neurons) else np.zeros(0, int)
        far_gap = (float(np.max(np.linalg.norm(self.neuron_xyz - self.site_xyz[nearest], axis=1)))
                   if len(neurons) else 0.0)
        max_prop = max(float(np.max(self.neuron_prop)) if len(neurons) else 0.0, hash_prop)
        reach_mm = (max(MAX_FOOTPRINT_RADIUS_UM, far_gap)) / 1000.0
        self.max_span = kernel_length(fs, max_prop * reach_mm)

        self._templates = _LRU(_TEMPLATE_CACHE_SIZE)
        self._blocks = _LRU(2)
        self._mixed = _LRU(3)
        self._noise_chol = self._cholesky_mixing()
        self._fir = _noise_fir(fs, self.rec.noise_band_db)

    # ----- public API -------------------------------------------------------------------------------------

    @property
    def adc_range_uv(self) -> tuple[float, float]:
        lsb = self.rec.adc_lsb_uv
        return (-(1 << (self.rec.adc_bits - 1)) * lsb, ((1 << (self.rec.adc_bits - 1)) - 1) * lsb)

    def render(self, start: int, stop: int, components: Sequence[str] = COMPONENTS,
               dtype: type = np.float32) -> np.ndarray:
        """Voltage in microvolts, shape [stop - start, C]."""
        start, stop = self._check_range(start, stop)
        comps = self._canonical(components)
        out = np.empty((stop - start, self.n_channels), dtype=dtype)
        if stop == start:
            return out
        for k in range(start // self.block_len, (stop - 1) // self.block_len + 1):
            b0 = k * self.block_len
            block = self._block(k, comps)
            lo = max(start, b0)
            hi = min(stop, b0 + block.shape[0])
            out[lo - start : hi - start] = block[lo - b0 : hi - b0]
        return out

    def render_adc(self, start: int, stop: int) -> np.ndarray:
        """Signed ADC codes (int16): round half away from zero, then saturate to the adc_bits range."""
        lsb = self.rec.adc_lsb_uv
        volts = self.render(start, stop, COMPONENTS, dtype=np.float64)
        codes = round_half_away_from_zero(volts / lsb)
        code_min = -(1 << (self.rec.adc_bits - 1))
        code_max = (1 << (self.rec.adc_bits - 1)) - 1
        return np.clip(codes, code_min, code_max).astype(np.int16)

    def iter_chunks(self, chunk_s: float | None = None) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield (start, stop, codes) when adc is enabled in the config, otherwise (start, stop, uv)."""
        length = int(round((self.rec.chunk_s if chunk_s is None else chunk_s) * self.fs))
        if length <= 0:
            raise ValueError("chunk length must be positive")
        for start in range(0, self.n_samples, length):
            stop = min(start + length, self.n_samples)
            if self.rec.adc:
                yield start, stop, self.render_adc(start, stop)
            else:
                yield start, stop, self.render(start, stop)

    # ----- validation -------------------------------------------------------------------------------------

    def _check_range(self, start: int, stop: int) -> tuple[int, int]:
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self.n_samples:
            raise ValueError(f"range [{start}, {stop}) is outside the session [0, {self.n_samples})")
        return start, stop

    @staticmethod
    def _canonical(components: Sequence[str]) -> tuple[str, ...]:
        unknown = set(components) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown components {sorted(unknown)}; choose from {COMPONENTS}")
        return tuple(name for name in COMPONENTS if name in set(components))

    # ----- block assembly ---------------------------------------------------------------------------------

    def _block(self, k: int, comps: tuple[str, ...]) -> np.ndarray:
        cached = self._blocks.get((k, comps))
        if cached is not None:
            return cached
        b0 = k * self.block_len
        length = min(self.block_len, self.n_samples - b0)
        out = np.zeros((length, self.n_channels), dtype=np.float32)
        for name in comps:
            out += self._component(k, name, length)
        self._blocks.put((k, comps), out)
        return out

    def _component(self, k: int, name: str, length: int) -> np.ndarray:
        if name == "spikes":
            return self._spike_component(k, length) * self.gain_live
        if name == "hash":
            return self._hash_component(k, length) * self.gain_live
        if name == "artifacts":
            return self._artifact_component(k, length) * self.gain_live
        if name == "noise":
            return self._noise_component(k, length)
        return np.broadcast_to(self.offset_live, (length, self.n_channels)).astype(np.float32)

    # ----- spikes and hash --------------------------------------------------------------------------------

    def _spike_component(self, k: int, length: int) -> np.ndarray:
        b0 = k * self.block_len
        b1 = b0 + length
        out = np.zeros((length, self.n_channels), dtype=np.float32)
        samples = self.spike_sample
        lo = int(np.searchsorted(samples, b0 + self.pre_samples - self.max_span, side="left"))
        hi = int(np.searchsorted(samples, b1 + self.pre_samples, side="left"))
        if hi <= lo:
            return out
        idx = np.arange(lo, hi)
        neuron = self.spike_neuron[idx]
        disp = drift_at(self.session.drift, samples[idx] / self.fs, self.neuron_xyz[neuron, 1])
        disp_q = np.rint(disp).astype(np.int64)
        for i, n in zip(idx, neuron):
            sites, template = self._neuron_template(int(n), int(disp_q[i - lo]))
            start = int(samples[i]) - self.pre_samples
            self._add(out, sites, template, start, b0, b1, float(self.spike_scale[i]))
        return out

    def _hash_component(self, k: int, length: int) -> np.ndarray:
        units = self.hash_units
        b0 = k * self.block_len
        b1 = b0 + length
        out = np.zeros((length, self.n_channels), dtype=np.float32)
        if len(units.sample) == 0:
            return out
        lo = int(np.searchsorted(units.sample, b0 + self.pre_samples - self.max_span, side="left"))
        hi = int(np.searchsorted(units.sample, b1 + self.pre_samples, side="left"))
        if hi <= lo:
            return out
        idx = np.arange(lo, hi)
        unit = units.unit[idx].astype(np.int64)
        disp = drift_at(self.session.drift, units.sample[idx] / self.fs, units.xyz_um[unit, 1])
        disp_q = np.rint(disp).astype(np.int64)
        for j, (i, u) in enumerate(zip(idx, unit)):
            sites, template = self._hash_template(int(u), int(disp_q[j]))
            start = int(units.sample[i]) - self.pre_samples
            self._add(out, sites, template, start, b0, b1, 1.0)
        return out

    def _add(self, out: np.ndarray, sites: np.ndarray, template: np.ndarray, start: int, b0: int, b1: int,
             scale: float) -> None:
        lo = max(start, b0)
        hi = min(start + template.shape[0], b1)
        if hi <= lo:
            return
        rows = template[lo - start : hi - start] * np.float32(scale)
        out[lo - b0 : hi - b0, sites] += rows

    def _neuron_template(self, neuron: int, displacement_um: int) -> tuple[np.ndarray, np.ndarray]:
        key = ("neuron", neuron, displacement_um)
        cached = self._templates.get(key)
        if cached is not None:
            return cached
        rest = self.neuron_xyz[neuron]
        current = rest + np.array([0.0, float(displacement_um), 0.0])
        decay = np.array([self.neuron_decay[neuron]])
        footprint = decay_gain(current[None, :], self.site_xyz, decay, self.rec.decay_model)[0]
        footprint = footprint / reference_gain(rest[None, :], self.site_xyz, decay, self.rec.decay_model)[0]
        field_sd, width = float(self.neuron_field_sd[neuron]), float(self.neuron_width[neuron])
        if field_sd != 0.0:
            freq, phase = self._field(neuron)
            reference = int(closest_site_index(rest[None, :], self.site_xyz)[0])
            footprint = footprint * field_ratio(self.site_xyz, current, reference, rest, freq, phase, field_sd)
        amplitude = self.neuron_amp[neuron] * footprint
        result = self._select_and_render(current, amplitude, neuron_shape(self.session.neurons, neuron),
                                         self.neuron_prop[neuron], use_radius=False, width_per_100um=width)
        self._templates.put(key, result)
        return result

    def _hash_template(self, unit: int, displacement_um: int) -> tuple[np.ndarray, np.ndarray]:
        key = ("hash", unit, displacement_um)
        cached = self._templates.get(key)
        if cached is not None:
            return cached
        units = self.hash_units
        rest = units.xyz_um[unit]
        current = rest + np.array([0.0, float(displacement_um), 0.0])
        decay = np.array([units.decay_um[unit]])
        footprint = decay_gain(current[None, :], self.site_xyz, decay, self.rec.decay_model)[0]
        footprint = footprint / reference_gain(rest[None, :], self.site_xyz, decay, self.rec.decay_model)[0]
        amplitude = units.amplitude_uv[unit] * footprint
        result = self._select_and_render(current, amplitude, hash_shape(units.trough_ms[unit]), self.hash_prop,
                                         use_radius=True)
        self._templates.put(key, result)
        return result

    def _field(self, neuron: int) -> tuple[np.ndarray, np.ndarray]:
        if neuron not in self._field_coefficients:
            self._field_coefficients[neuron] = field_coefficients(
                self.session.seeds, neuron, float(self.neuron_field_length[neuron]))
        return self._field_coefficients[neuron]

    def _select_and_render(self, position: np.ndarray, amplitude: np.ndarray, shape: TemplateShape,
                           ms_per_mm: float, use_radius: bool,
                           width_per_100um: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        distance = np.linalg.norm(self.site_xyz - position, axis=1)
        closest = int(np.argmin(distance))
        dy_closest = np.abs(self.site_y - self.site_y[closest])
        if use_radius:
            keep = distance <= HASH_RADIUS_UM
        else:
            keep = (distance <= MAX_FOOTPRINT_RADIUS_UM) & (
                (np.abs(amplitude) > MIN_SPIKE_UV) | (dy_closest <= ALWAYS_INCLUDE_RADIUS_UM))
        keep[closest] = True
        sites = np.flatnonzero(keep)
        delays = site_delays_ms(self.site_y[sites], float(position[1]), ms_per_mm)
        if width_per_100um != 0.0:
            in_plane = np.linalg.norm(self.site_xyz[sites, :2] - position[:2], axis=1)
            kernel = template_kernel(shape, delays, self.fs, width_scale=width_scale(in_plane, width_per_100um))
        else:
            kernel = template_kernel(shape, delays, self.fs)
        return sites, kernel * amplitude[sites].astype(np.float32)[None, :]

    # ----- artifacts and noise ----------------------------------------------------------------------------

    def _artifact_component(self, k: int, length: int) -> np.ndarray:
        art = self.session.artifacts
        b0 = k * self.block_len
        b1 = b0 + length
        out = np.zeros((length, self.n_channels), dtype=np.float32)
        if len(art.sample) == 0:
            return out
        margin = int(np.ceil(max(ARTIFACT_DURATION_MS) * self.fs / 1000.0)) + 2
        lo = int(np.searchsorted(art.sample, b0 - margin, side="left"))
        hi = int(np.searchsorted(art.sample, b1, side="left"))
        for a in range(lo, hi):
            n_pulse = max(1, int(round(float(art.duration_ms[a]) * self.fs / 1000.0)))
            start = int(art.sample[a])
            phase = np.arange(n_pulse) / n_pulse
            pulse = np.sin(2.0 * np.pi * phase) * float(art.amplitude_uv[a])
            lo_s, hi_s = max(start, b0), min(start + n_pulse, b1)
            if hi_s <= lo_s:
                continue
            values = pulse[lo_s - start : hi_s - start, None] * art.channel_gain[a][None, :]
            out[lo_s - b0 : hi_s - b0] += values.astype(np.float32)
        return out

    def _cholesky_mixing(self) -> np.ndarray:
        """Lower-triangular L with L L^T = (1 - f) I + f exp(-d / lambda): f is the correlated variance fraction."""
        shared, length = self.rec.noise_shared_fraction, self.rec.noise_spatial_um
        frac = NOISE_SHARED_FRACTION if shared is None else float(shared)
        length = NOISE_SPATIAL_UM if length is None else float(length)
        dist = np.linalg.norm(self.site_xyz[:, None, :] - self.site_xyz[None, :, :], axis=2)
        kernel = np.exp(-dist / length)
        corr = frac * kernel + (1.0 - frac) * np.eye(self.n_channels)
        jitter = 1e-9
        while True:
            try:
                return cholesky(corr + jitter * np.eye(self.n_channels), lower=True).astype(np.float32)
            except np.linalg.LinAlgError:
                jitter *= 10.0
                if jitter > 1e-3:
                    raise

    def _mixed_block(self, k: int) -> np.ndarray:
        """Spatially mixed unit-variance white noise for block k, shape [block_len, C]."""
        cached = self._mixed.get(k)
        if cached is not None:
            return cached
        white = self.session.seeds.rng("noise", "block", k).standard_normal((self.block_len, self.n_channels),
                                                                           dtype=np.float32)
        mixed = white @ self._noise_chol.T
        self._mixed.put(k, mixed)
        return mixed

    def _filtered_noise(self, k: int) -> np.ndarray:
        """Temporally coloured block k; the FIR state comes from the last taps of block k-1 (k=-1 is valid)."""
        tail_len = NOISE_FIR_TAPS - 1
        previous = self._mixed_block(k - 1)[-tail_len:]
        extended = np.concatenate([previous, self._mixed_block(k)], axis=0)
        return oaconvolve(extended, self._fir[:, None], mode="valid", axes=0)

    def _common_noise(self, k: int) -> np.ndarray:
        """Unit-variance series shared by every live channel, coloured like the channel noise, [block_len]."""
        def white(block: int) -> np.ndarray:
            return self.session.seeds.rng("noise", "common", block).standard_normal(self.block_len, dtype=np.float32)
        extended = np.concatenate([white(k - 1)[-(NOISE_FIR_TAPS - 1):], white(k)])
        return oaconvolve(extended, self._fir, mode="valid")

    def _noise_component(self, k: int, length: int) -> np.ndarray:
        coloured = self._filtered_noise(k)[:length]
        out = (coloured * self.noise_uv.astype(np.float32)[None, :]) * self.gain_any[None, :]
        common = float(self.session.channels.common_noise_uv)
        if common > 0:
            out += (common * self._common_noise(k)[:length, None]) * self.gain_live[None, :]
        dead_idx = np.flatnonzero(self.dead)
        if dead_idx.size:
            dead_rng = self.session.seeds.rng("noise", "dead", k)
            dead_white = dead_rng.standard_normal((length, dead_idx.size), dtype=np.float32)
            out[:, dead_idx] = dead_white * np.float32(DEAD_NOISE_UV)
        return out.astype(np.float32)
