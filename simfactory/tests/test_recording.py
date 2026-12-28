"""Tests for simfactory.waveforms and simfactory.recording on tiny hand-built sessions (no other agents' modules)."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from edge.forward import predicted_amplitude_patterns
from edge.geometry import linear_probe_um
from simfactory.config import FactoryConfig, ProbeConfig, RecordingConfig
from simfactory.generate import generate_session
from simfactory.contracts import (CHANNEL_DEAD, CHANNEL_GOOD, NEURON_COLUMNS, Artifacts, Behavior, ChannelState,
                                  DriftTrace, HashUnits, NeuronTable, ProbePlacement, RegionSegment, SpikeTrains,
                                  StateSeries, VirtualSession)
from simfactory.prior_set import load_priors
from simfactory.recording import (
    NOISE_BAND_EDGES_HZ,COMPONENTS, Recorder, _ou_path, drift_at, sample_artifacts, sample_channels,
                                  sample_drift)
from simfactory.seeds import SeedTree
from simfactory.waveforms import (KERNEL_PRE_MS, TemplateShape, decay_gain, kernel_trough_index, reference_gain,
                                  site_delays_ms, template_kernel)

FS = 30_000.0
N_CH = 32
PITCH_UM = 20.0
TEMPLATE = TemplateShape(trough_ms=0.15, peak_to_trough_ms=0.4, repol_ratio=0.4, repol_ms=0.3, prepeak_ratio=0.1)


def _neuron_table(xyz: np.ndarray, amplitude_uv: np.ndarray, decay_um: float = 60.0) -> NeuronTable:
    n = len(xyz)
    columns = {name: np.zeros(n) for name in NEURON_COLUMNS}
    columns["base_rate_hz"][:] = 5.0
    columns["amplitude_uv"] = np.asarray(amplitude_uv, dtype=np.float64)
    columns["trough_ms"][:] = TEMPLATE.trough_ms
    columns["peak_to_trough_ms"][:] = TEMPLATE.peak_to_trough_ms
    columns["repol_ratio"][:] = TEMPLATE.repol_ratio
    columns["repol_ms"][:] = TEMPLATE.repol_ms
    columns["prepeak_ratio"][:] = TEMPLATE.prepeak_ratio
    columns["decay_um"][:] = decay_um
    columns["propagation_ms_per_mm"][:] = 0.3
    columns["amplitude_cv"][:] = 0.0
    return NeuronTable(neuron_id=np.arange(n, dtype=np.int32), region=("CA1",) * n, cell_class=("broad",) * n,
                       xyz_um=np.asarray(xyz, dtype=np.float64), ccf_um=np.zeros((n, 3)), columns=columns)


def make_session(
    spikes: list[tuple[int, int, float]] | None = None,
    neuron_xyz: np.ndarray | None = None,
    amplitude_uv: float = 100.0,
    duration_s: float = 2.0,
    recording: RecordingConfig | None = None,
    noise_uv: float = 0.0,
    seed: int = 1,
    overrides: dict[str, int] | None = None,
    channels: ChannelState | None = None,
    drift: DriftTrace | None = None,
    hash_units: HashUnits | None = None,
    artifacts: Artifacts | None = None,
) -> VirtualSession:
    """Hand-built session: linear 32-site probe at 20 um pitch, 0 at the lowest site."""
    array = linear_probe_um(N_CH, pitch_um=PITCH_UM)
    placement = ProbePlacement(array=array, segments=(RegionSegment("CA1", 0.0, 1e4),),
                               tip_ccf_um=np.zeros(3), axes_ccf=np.eye(3), trajectory="test", provenance="test")
    if neuron_xyz is None:
        neuron_xyz = np.array([[0.0, 10 * PITCH_UM + 3.0, 20.0]])
    neuron_xyz = np.asarray(neuron_xyz, dtype=np.float64)
    neurons = _neuron_table(neuron_xyz, np.full(len(neuron_xyz), amplitude_uv))
    spikes = sorted(spikes or [], key=lambda s: s[0])
    spike_table = SpikeTrains(
        times_s=np.array([s[0] for s in spikes], dtype=np.float64) / FS,
        sample=np.array([s[0] for s in spikes], dtype=np.int64),
        neuron_id=np.array([s[1] for s in spikes], dtype=np.int32),
        amplitude_scale=np.array([s[2] for s in spikes], dtype=np.float64),
    )
    recording = recording or RecordingConfig(noise_uv=noise_uv)
    recording = replace(recording, decay_model=recording.decay_model or "offset_reciprocal")
    config = FactoryConfig(duration_s=duration_s, probe=ProbeConfig(kind="np1_32"), recording=recording)
    if channels is None:
        channels = ChannelState(gain=np.ones(N_CH), offset_uv=np.zeros(N_CH), noise_uv=np.full(N_CH, noise_uv),
                                status=np.zeros(N_CH, dtype=np.int8))
    if drift is None:
        drift = DriftTrace(t_s=np.array([0.0, 10.0]), depths_um=np.array([0.0, 1000.0]),
                           displacement_um=np.zeros((2, 2)))
    if hash_units is None:
        hash_units = HashUnits(xyz_um=np.zeros((0, 3)), amplitude_uv=np.zeros(0), decay_um=np.zeros(0),
                               trough_ms=np.zeros(0), sample=np.zeros(0, dtype=np.int64),
                               unit=np.zeros(0, dtype=np.int32))
    if artifacts is None:
        artifacts = Artifacts(sample=np.zeros(0, dtype=np.int64), amplitude_uv=np.zeros(0),
                              duration_ms=np.zeros(0), channel_gain=np.zeros((0, N_CH)))
    latent = StateSeries(dt_s=0.005, values={"global": np.zeros(4)}, units={"global": "z"})
    behavior = Behavior(mode="passive", series=latent, trials={}, lick_times_s=np.zeros(0))
    return VirtualSession(config=config, seeds=SeedTree(seed, overrides or {}), placement=placement,
                          neurons=neurons, latent=latent, behavior=behavior, spikes=spike_table, drift=drift,
                          channels=channels, hash_units=hash_units, artifacts=artifacts)


def _render(session: VirtualSession, components=COMPONENTS, start: int = 0, stop: int | None = None) -> np.ndarray:
    return Recorder(session).render(start, session.n_samples if stop is None else stop, components)


class DecayAndTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(4)
        self.sources = rng.uniform(-50, 50, size=(6, 3)) + np.array([0.0, 300.0, 15.0])
        self.electrodes = linear_probe_um(N_CH, pitch_um=PITCH_UM).xyz_um()

    def test_offset_reciprocal_and_line_source_match_edge_forward(self) -> None:
        for model in ("offset_reciprocal", "line_source"):
            ours = decay_gain(self.sources, self.electrodes, np.full(6, 60.0), model)
            oracle = predicted_amplitude_patterns(self.sources, self.electrodes, lambda_um=60.0, model=model)
            np.testing.assert_allclose(ours, oracle, rtol=1e-12)

    def test_per_source_length_matches_edge_forward_row_by_row(self) -> None:
        lengths = np.linspace(30.0, 120.0, 6)
        for model in ("offset_reciprocal", "line_source"):
            ours = decay_gain(self.sources, self.electrodes, lengths, model)
            for row in range(6):
                oracle = predicted_amplitude_patterns(self.sources[row : row + 1], self.electrodes,
                                                      lambda_um=float(lengths[row]), model=model)[0]
                np.testing.assert_allclose(ours[row], oracle, rtol=1e-12)

    def test_exponential_is_exp_of_distance_over_length(self) -> None:
        ours = decay_gain(self.sources, self.electrodes, np.full(6, 60.0), "exponential")
        r = np.linalg.norm(self.sources[:, None] - self.electrodes[None], axis=2)
        np.testing.assert_allclose(ours, np.exp(-r / 60.0), rtol=1e-12)

    def test_three_decay_models_differ(self) -> None:
        gains = {m: decay_gain(self.sources, self.electrodes, np.full(6, 60.0), m)
                 for m in ("offset_reciprocal", "line_source", "exponential")}
        self.assertFalse(np.allclose(gains["offset_reciprocal"], gains["line_source"]))
        self.assertFalse(np.allclose(gains["line_source"], gains["exponential"]))
        self.assertFalse(np.allclose(gains["offset_reciprocal"], gains["exponential"]))

    def test_reference_gain_is_gain_at_nearest_site(self) -> None:
        ref = reference_gain(self.sources, self.electrodes, np.full(6, 60.0), "line_source")
        gains = decay_gain(self.sources, self.electrodes, np.full(6, 60.0), "line_source")
        nearest = np.argmin(np.linalg.norm(self.sources[:, None] - self.electrodes[None], axis=2), axis=1)
        np.testing.assert_allclose(ref, gains[np.arange(6), nearest], rtol=1e-12)

    def test_kernel_trough_is_minus_one_and_sits_at_its_delay(self) -> None:
        kernel = template_kernel(TEMPLATE, np.array([0.0, 0.5]), FS)
        self.assertEqual(kernel.dtype, np.float32)
        self.assertAlmostEqual(float(kernel[:, 0].min()), -1.0, delta=0.02)
        zero_index = kernel_trough_index(FS)
        self.assertLessEqual(abs(int(np.argmin(kernel[:, 0])) - zero_index), 1)
        self.assertLessEqual(abs(int(np.argmin(kernel[:, 1])) - (zero_index + 15)), 1)

    def test_kernel_tapers_to_zero_at_end_of_each_column_window(self) -> None:
        kernel = template_kernel(TEMPLATE, np.array([0.0, 0.3, 0.9]), FS)
        np.testing.assert_allclose(kernel[-1], 0.0, atol=1e-6)
        self.assertGreater(kernel.shape[0], int(round(3.0 * FS / 1000)))

    def test_propagation_delay_is_linear_in_distance(self) -> None:
        delays = site_delays_ms(np.array([100.0, 1100.0]), 100.0, 0.3)
        np.testing.assert_allclose(delays, [0.0, 0.3], atol=1e-12)
        self.assertGreater(KERNEL_PRE_MS, 0)


class CommonNoiseTests(unittest.TestCase):
    def _render(self, common_uv: float, seed_overrides: dict[str, int] | None = None) -> np.ndarray:
        config = FactoryConfig(duration_s=1.0, probe=ProbeConfig(kind="np1_32")).with_updates(
            {"recording.common_noise_uv": common_uv, "recording.noise_shared_fraction": 0.0,
             "recording.dead_fraction": 0.0, "recording.noisy_fraction": 0.0, "recording.gain_sd": 0.0})
        session = generate_session(config, 3, seed_overrides)
        return Recorder(session).render(0, session.n_samples, components=("noise",))

    def test_common_noise_is_shared_and_removed_by_car(self) -> None:
        difference = self._render(12.0) - self._render(0.0)
        self.assertLess(np.ptp(difference, axis=1).max(), 1e-3)
        self.assertAlmostEqual(float(difference[:, 0].std()), 12.0, delta=0.6)

    def test_common_noise_follows_the_noise_seed(self) -> None:
        self.assertFalse(np.array_equal(self._render(12.0), self._render(12.0, {"noise": 99})))


class RecorderPhysicsTests(unittest.TestCase):
    def test_trough_on_closest_site_equals_amplitude_times_scale_for_every_decay_model(self) -> None:
        for model in ("offset_reciprocal", "line_source", "exponential"):
            session = make_session(spikes=[(20_000, 0, 1.5)], amplitude_uv=80.0,
                                   recording=RecordingConfig(decay_model=model, noise_uv=0.0))
            trace = _render(session, ("spikes",))
            self.assertAlmostEqual(float(trace[:, 10].min()), -80.0 * 1.5, delta=0.02 * 80.0 * 1.5, msg=model)
            self.assertEqual(int(np.argmin(np.min(trace, axis=0))), 10, msg=model)

    def test_overlapping_spikes_superpose_linearly(self) -> None:
        xyz = np.array([[0.0, 203.0, 20.0], [5.0, 230.0, 15.0]])
        a = make_session(spikes=[(20_000, 0, 1.0)], neuron_xyz=xyz)
        b = make_session(spikes=[(20_012, 1, 1.0)], neuron_xyz=xyz)
        both = make_session(spikes=[(20_000, 0, 1.0), (20_012, 1, 1.0)], neuron_xyz=xyz)
        np.testing.assert_allclose(_render(both, ("spikes",)),
                                   _render(a, ("spikes",)) + _render(b, ("spikes",)), atol=1e-3)

    def test_drift_moves_peak_channel_toward_higher_y(self) -> None:
        xyz = np.array([[0.0, 200.0, 20.0]])
        up = DriftTrace(t_s=np.array([0.0, 10.0]), depths_um=np.array([0.0, 1000.0]),
                        displacement_um=np.full((2, 2), 25.0))
        down = replace(up, displacement_um=np.full((2, 2), -25.0))
        base = _render(make_session(spikes=[(20_000, 0, 1.0)], neuron_xyz=xyz), ("spikes",))
        moved_up = _render(make_session(spikes=[(20_000, 0, 1.0)], neuron_xyz=xyz, drift=up), ("spikes",))
        moved_down = _render(make_session(spikes=[(20_000, 0, 1.0)], neuron_xyz=xyz, drift=down), ("spikes",))
        peak = lambda trace: int(np.argmin(trace.min(axis=0)))  # noqa: E731
        self.assertEqual(peak(base), 10)
        self.assertEqual(peak(moved_up), 11)
        self.assertEqual(peak(moved_down), 9)

    def test_dead_channel_has_no_spikes_and_one_microvolt_noise(self) -> None:
        status = np.zeros(N_CH, dtype=np.int8)
        status[5] = CHANNEL_DEAD
        channels = ChannelState(gain=np.ones(N_CH), offset_uv=np.zeros(N_CH), noise_uv=np.full(N_CH, 20.0),
                                status=status)
        xyz = np.array([[0.0, 103.0, 20.0]])
        session = make_session(spikes=[(10_000 + 3000 * i, 0, 1.0) for i in range(5)], neuron_xyz=xyz,
                               channels=channels, duration_s=4.0)
        recorder = Recorder(session)
        spikes = recorder.render(0, session.n_samples, ("spikes", "hash", "artifacts", "offset"))
        self.assertTrue(np.all(spikes[:, 5] == 0.0))
        self.assertGreater(np.abs(spikes[:, 4]).max(), 10.0)
        dead_noise = recorder.render(0, session.n_samples, ("noise",))[:, 5]
        self.assertAlmostEqual(float(np.std(dead_noise)), 1.0, delta=0.05)

    def test_hash_units_contribute_only_to_the_hash_component(self) -> None:
        hash_units = HashUnits(xyz_um=np.array([[0.0, 60.0, 15.0]]), amplitude_uv=np.array([30.0]),
                               decay_um=np.array([60.0]), trough_ms=np.array([0.15]),
                               sample=np.array([15_000], dtype=np.int64), unit=np.array([0], dtype=np.int32))
        session = make_session(hash_units=hash_units)
        hash_trace = _render(session, ("hash",))
        self.assertAlmostEqual(float(hash_trace[:, 3].min()), -30.0, delta=1.0)
        self.assertTrue(np.all(_render(session, ("spikes",)) == 0.0))

    def test_artifact_is_biphasic_and_common_mode(self) -> None:
        artifacts = Artifacts(sample=np.array([12_000], dtype=np.int64), amplitude_uv=np.array([50.0]),
                              duration_ms=np.array([2.0]), channel_gain=np.ones((1, N_CH)))
        trace = _render(make_session(artifacts=artifacts), ("artifacts",))
        n_pulse = 60
        expected = 50.0 * np.sin(2 * np.pi * np.arange(n_pulse) / n_pulse)
        np.testing.assert_allclose(trace[12_000 : 12_000 + n_pulse, 7], expected, atol=1e-3)
        np.testing.assert_allclose(trace[12_000 : 12_000 + n_pulse, 0], trace[12_000 : 12_000 + n_pulse, 31],
                                   atol=1e-4)
        self.assertGreater(trace.max(), 45.0)
        self.assertLess(trace.min(), -45.0)


class RecorderPurityTests(unittest.TestCase):
    def _session(self, seed: int = 2, overrides: dict[str, int] | None = None) -> VirtualSession:
        channels = ChannelState(gain=np.linspace(0.9, 1.1, N_CH), offset_uv=np.linspace(-5, 5, N_CH),
                                noise_uv=np.full(N_CH, 6.0), status=np.zeros(N_CH, dtype=np.int8))
        xyz = np.array([[0.0, 103.0, 20.0], [4.0, 150.0, 30.0], [2.0, 25.0, 12.0]])
        spikes = [(29_980, 0, 1.0), (30_000, 1, 1.2), (30_010, 2, 0.9), (45_000, 0, 1.1), (59_900, 1, 1.0)]
        artifacts = Artifacts(sample=np.array([29_990], dtype=np.int64), amplitude_uv=np.array([40.0]),
                              duration_ms=np.array([3.0]), channel_gain=np.ones((1, N_CH)))
        return make_session(spikes=spikes, neuron_xyz=xyz, channels=channels, seed=seed, overrides=overrides,
                            artifacts=artifacts, noise_uv=6.0)

    def test_chunking_is_bit_identical_across_block_edges(self) -> None:
        session = self._session()
        whole = Recorder(session).render(0, session.n_samples)
        recorder = Recorder(session)
        bounds = [0, 7_777, 29_999, 30_001, 45_123, 59_999, 60_000]
        pieces = [recorder.render(a, b) for a, b in zip(bounds, bounds[1:])]
        self.assertTrue(np.array_equal(whole, np.concatenate(pieces, axis=0)))

    def test_chunking_is_bit_identical_across_fresh_recorders(self) -> None:
        session = self._session()
        first = Recorder(session).render(29_000, 31_500)
        second = Recorder(session).render(29_000, 31_500)
        self.assertTrue(np.array_equal(first, second))

    def test_out_of_range_requests_raise(self) -> None:
        recorder = Recorder(self._session())
        with self.assertRaises(ValueError):
            recorder.render(-1, 10)
        with self.assertRaises(ValueError):
            recorder.render(0, recorder.n_samples + 1)
        with self.assertRaises(ValueError):
            recorder.render(0, 10, components=("spikes", "bogus"))

    def test_noise_seed_override_changes_only_the_noise_component(self) -> None:
        base = Recorder(self._session())
        other = Recorder(self._session(overrides={"noise": 99}))
        n = self._session().n_samples
        for name in ("spikes", "hash", "artifacts", "offset"):
            np.testing.assert_array_equal(base.render(0, n, (name,)), other.render(0, n, (name,)), err_msg=name)
        self.assertFalse(np.array_equal(base.render(0, n, ("noise",)), other.render(0, n, ("noise",))))


class RecorderNoiseAndAdcTests(unittest.TestCase):
    def test_noise_sd_and_spatial_correlation_match_specification(self) -> None:
        session = make_session(duration_s=10.0, noise_uv=10.0,
                               recording=RecordingConfig(noise_uv=10.0, noise_shared_fraction=0.3,
                                                         noise_spatial_um=60.0))
        noise = Recorder(session).render(0, session.n_samples, ("noise",), dtype=np.float64)
        sd = noise.std(axis=0)
        self.assertLess(float(np.max(np.abs(sd / 10.0 - 1.0))), 0.05)
        z = (noise - noise.mean(axis=0)) / noise.std(axis=0)
        adjacent = float(np.mean(np.sum(z[:, :-1] * z[:, 1:], axis=0) / len(z)))
        expected_adjacent = 0.3 * np.exp(-PITCH_UM / 60.0)
        self.assertAlmostEqual(adjacent, expected_adjacent, delta=0.03)
        distant = float(np.mean(np.sum(z[:, :-9] * z[:, 9:], axis=0) / len(z)))
        self.assertLess(distant, 0.05)

    def test_noise_is_mildly_coloured(self) -> None:
        session = make_session(duration_s=4.0, noise_uv=10.0,
                               recording=RecordingConfig(noise_uv=10.0, noise_shared_fraction=0.0))
        noise = Recorder(session).render(0, session.n_samples, ("noise",), dtype=np.float64)[:, 2]
        spectrum = np.abs(np.fft.rfft(noise)) ** 2
        freqs = np.fft.rfftfreq(len(noise), 1.0 / FS)
        low = spectrum[(freqs > 500) & (freqs < 1000)].mean()
        high = spectrum[(freqs > 4000) & (freqs < 5000)].mean()
        drop_db = 10.0 * np.log10(high / low)
        self.assertLess(drop_db, -3.0)
        self.assertGreater(drop_db, -9.0)

    def test_band_powers_set_the_noise_spectrum(self) -> None:
        band_db = (0.0, -1.0, -2.0, -4.0, -6.0, -9.0, -12.0, -15.0)
        session = make_session(duration_s=4.0, noise_uv=10.0, recording=RecordingConfig(
            noise_uv=10.0, noise_shared_fraction=0.0, noise_band_db=band_db))
        noise = Recorder(session).render(0, session.n_samples, ("noise",), dtype=np.float64)[:, 2]
        self.assertAlmostEqual(float(noise.std()), 10.0, delta=0.3)
        spectrum, freqs = np.abs(np.fft.rfft(noise)) ** 2, np.fft.rfftfreq(len(noise), 1.0 / FS)
        edges = NOISE_BAND_EDGES_HZ
        got = [10 * np.log10(spectrum[(freqs >= a) & (freqs < b)].mean()) for a, b in zip(edges[2:-1], edges[3:])]
        np.testing.assert_allclose(np.subtract(got, got[0]), np.subtract(band_db[2:], band_db[2]), atol=1.0)

    def test_adc_rounds_half_away_from_zero_and_saturates(self) -> None:
        recording = RecordingConfig(adc_bits=10, adc_lsb_uv=2.34375)
        lsb = recording.adc_lsb_uv
        offsets = np.zeros(N_CH)
        offsets[0], offsets[1], offsets[2], offsets[3], offsets[4] = 2.5 * lsb, -2.5 * lsb, 1e6, -1e6, 3 * lsb
        channels = ChannelState(gain=np.ones(N_CH), offset_uv=offsets, noise_uv=np.zeros(N_CH),
                                status=np.zeros(N_CH, dtype=np.int8))
        session = make_session(recording=recording, channels=channels)
        codes = Recorder(session).render_adc(0, 10)
        self.assertEqual(codes.dtype, np.int16)
        np.testing.assert_array_equal(codes[0, :5], [3, -3, 511, -512, 3])
        low, high = Recorder(session).adc_range_uv
        self.assertAlmostEqual(low, -512 * lsb)
        self.assertAlmostEqual(high, 511 * lsb)

    def test_iter_chunks_yields_codes_that_match_render_adc(self) -> None:
        session = make_session(duration_s=0.5, recording=RecordingConfig(noise_uv=0.0, chunk_s=0.1))
        recorder = Recorder(session)
        starts = [(a, b) for a, b, _ in recorder.iter_chunks()]
        self.assertEqual(starts[0][0], 0)
        self.assertEqual(starts[-1][1], session.n_samples)
        for a, b, codes in recorder.iter_chunks():
            np.testing.assert_array_equal(codes, recorder.render_adc(a, b))


class SamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = load_priors("placeholder")
        self.placement = make_session().placement

    def _config(self, **recording: object) -> FactoryConfig:
        return FactoryConfig(duration_s=2.0, probe=ProbeConfig(kind="np1_32"), recording=RecordingConfig(**recording))

    def test_explicit_fractions_give_exact_channel_counts_and_gain_bounds(self) -> None:
        config = self._config(dead_fraction=0.25, noisy_fraction=0.125)
        state = sample_channels(config, self.priors, self.placement, SeedTree(5))
        self.assertEqual(int(np.sum(state.status == CHANNEL_DEAD)), 8)
        self.assertEqual(int(np.sum(state.status == 2)), 4)
        self.assertTrue(np.all((state.gain >= 0.5) & (state.gain <= 1.5)))
        np.testing.assert_array_equal(state.noise_uv[state.status == CHANNEL_DEAD], 1.0)
        again = sample_channels(config, self.priors, self.placement, SeedTree(5))
        np.testing.assert_array_equal(state.gain, again.gain)
        other = sample_channels(config, self.priors, self.placement, SeedTree(6))
        self.assertFalse(np.array_equal(state.gain, other.gain))

    def test_channel_status_is_good_when_all_fractions_are_zero(self) -> None:
        config = self._config(dead_fraction=0.0, noisy_fraction=0.0, noise_uv=8.0)
        state = sample_channels(config, self.priors, self.placement, SeedTree(1))
        self.assertTrue(np.all(state.status == CHANNEL_GOOD))
        self.assertTrue(np.allclose(state.noise_uv, 8.0, rtol=0.4))

    def test_zero_drift_is_exactly_zero(self) -> None:
        trace = sample_drift(self._config(drift_um=0.0), self.priors, self.placement, SeedTree(2))
        self.assertTrue(np.all(trace.displacement_um == 0.0))
        self.assertTrue(np.all(np.diff(trace.t_s) > 0))

    def test_drift_starts_at_zero_and_has_depth_gradient_of_twenty_percent(self) -> None:
        trace = sample_drift(self._config(drift_um=20.0), self.priors, self.placement, SeedTree(3))
        self.assertTrue(np.all(trace.displacement_um[0] == 0.0))
        # (1 - 0.2) / (1 + 0.2) = 2/3 for one gradient sign and 3/2 for the other
        ratio = trace.displacement_um[1:, 0] / trace.displacement_um[1:, -1]
        self.assertTrue(np.allclose(ratio, 2.0 / 3.0, rtol=1e-6) or np.allclose(ratio, 1.5, rtol=1e-6))
        self.assertEqual(len(trace.depths_um), 5)

    def test_ou_path_has_the_requested_stationary_rms(self) -> None:
        rng = np.random.default_rng(12)
        ends = np.array([_ou_path(rng, 6000, 0.1, 60.0, 20.0)[-1] for _ in range(300)])
        self.assertAlmostEqual(float(np.sqrt(np.mean(ends**2))), 20.0, delta=20.0 * 0.12)

    def test_drift_speed_adds_a_linear_ramp(self) -> None:
        config = self._config(drift_um=0.0, drift_speed_um_per_s=2.0)
        trace = sample_drift(config, self.priors, self.placement, SeedTree(4))
        np.testing.assert_allclose(trace.displacement_um[:, 2], 2.0 * trace.t_s, atol=1e-9)

    def test_drift_at_interpolates_bilinearly(self) -> None:
        trace = DriftTrace(t_s=np.array([0.0, 1.0]), depths_um=np.array([0.0, 100.0]),
                           displacement_um=np.array([[0.0, 10.0], [20.0, 30.0]]))
        self.assertAlmostEqual(float(drift_at(trace, 0.5, 50.0)), 15.0)
        self.assertAlmostEqual(float(drift_at(trace, 0.0, 100.0)), 10.0)

    def test_artifact_sampler_shapes_and_amplitudes(self) -> None:
        config = FactoryConfig(duration_s=20.0, probe=ProbeConfig(kind="np1_32"),
                               recording=RecordingConfig(artifact_rate_hz=50.0, artifact_uv=120.0))
        art = sample_artifacts(config, self.placement, SeedTree(8))
        n = len(art.sample)
        self.assertGreater(n, 800)
        self.assertEqual(art.channel_gain.shape, (n, N_CH))
        self.assertTrue(np.all((art.duration_ms >= 1.0) & (art.duration_ms <= 4.0)))
        self.assertAlmostEqual(float(np.median(np.abs(art.amplitude_uv))), 120.0, delta=12.0)
        self.assertTrue(np.all(np.diff(art.sample) >= 0))
        empty = sample_artifacts(self._config(artifact_rate_hz=0.0), self.placement, SeedTree(8))
        self.assertEqual(len(empty.sample), 0)


if __name__ == "__main__":
    unittest.main()
