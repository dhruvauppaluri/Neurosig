"""Footprint irregularity: default output unchanged, field normalisation, chunk invariance, width, recorded checksums.

The checksum test compares with values recorded from the committed HEAD of simfactory/ before the footprint change
(``fixtures/footprint_baseline_checksums.json``). It reads the priors files of the working tree, so it fails when other
uncommitted edits change the truth or the trace of those priors.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import unittest
from pathlib import Path

import numpy as np

from simfactory.calibrate.extract import waveform_features
from simfactory.config import FactoryConfig, ProbeConfig
from simfactory.contracts import NeuronTable
from simfactory.footprint import (FIELD_FEATURES, field_coefficients, field_log_gain, field_ratio, site_amplitudes,
                                  width_scale)
from simfactory.generate import generate_session
from simfactory.prior_set import PriorSet, load_priors
from simfactory.recording import Recorder
from simfactory.report import neuron_snr, spike_channels
from simfactory.seeds import SeedTree
from simfactory.store import trace_digest, truth_digest
from simfactory.waveforms import TemplateShape, closest_site_index, decay_gain, reference_gain, template_kernel

CHECKSUMS = Path(__file__).resolve().parent / "fixtures" / "footprint_baseline_checksums.json"
FIELD_KEYS = ("footprint_field_sd", "footprint_length_um", "footprint_width_per_100um")
FS = 30_000.0


def _field_payload(sd: float = 0.3, length: float = 20.0, width: float = 0.25) -> dict:
    payload = copy.deepcopy(load_priors("ibl_v1").payload)
    payload["footprint_field"] = {"log_gain_sd": sd, "length_um": length, "width_per_100um_mean": width,
                                  "width_per_100um_sd": 0.1}
    return payload


def _session(payload: dict | None = None, seed: int = 5, duration_s: float = 1.0):
    priors = PriorSet(payload, source="test") if payload is not None else load_priors("ibl_v1")
    config = FactoryConfig(duration_s=duration_s, priors=priors.name, probe=ProbeConfig(kind="np1_32"))
    return generate_session(config, seed, priors=priors)


class DefaultOutputTests(unittest.TestCase):
    def test_absent_block_gives_no_footprint_columns(self) -> None:
        session = _session()
        for key in FIELD_KEYS:
            self.assertNotIn(key, session.neurons.columns)
        self.assertTrue(np.all(session.neurons["footprint_field_sd"] == 0.0))

    def test_zero_valued_columns_render_identically_to_absent_columns(self) -> None:
        session = _session()
        ref = Recorder(session).render(0, session.n_samples)
        n = len(session.neurons)
        columns = dict(session.neurons.columns)
        columns.update({"footprint_field_sd": np.zeros(n), "footprint_length_um": np.full(n, 20.0),
                        "footprint_width_per_100um": np.zeros(n)})
        neurons = NeuronTable(neuron_id=session.neurons.neuron_id, region=session.neurons.region,
                              cell_class=session.neurons.cell_class, xyz_um=session.neurons.xyz_um,
                              ccf_um=session.neurons.ccf_um, columns=columns)
        zero = dataclasses.replace(session, neurons=neurons)
        np.testing.assert_array_equal(Recorder(zero).render(0, zero.n_samples), ref)


class FieldTests(unittest.TestCase):
    def test_reference_site_keeps_amplitude_at_rest(self) -> None:
        session = _session(_field_payload())
        sites = session.placement.array.xyz_um()
        model = session.config.recording.decay_model
        for i in range(min(10, len(session.neurons))):
            rest = session.neurons.xyz_um[i]
            decay = np.array([session.neurons["decay_um"][i]])
            footprint = decay_gain(rest[None], sites, decay, model)[0] / reference_gain(rest[None], sites, decay,
                                                                                       model)[0]
            freq, phase = field_coefficients(session.seeds, i, session.neurons["footprint_length_um"][i])
            ref = int(closest_site_index(rest[None], sites)[0])
            ratio = field_ratio(sites, rest, ref, rest, freq, phase, session.neurons["footprint_field_sd"][i])
            self.assertAlmostEqual(float((footprint * ratio)[ref]), 1.0, places=12)

    def test_field_is_continuous_in_space(self) -> None:
        freq, phase = field_coefficients(SeedTree(3), 0, 20.0)
        offsets = np.linspace(0.0, 1.0, 201)[:, None] * np.array([[30.0, 10.0]])
        values = field_log_gain(offsets, freq, phase, 0.3)
        self.assertLess(np.max(np.abs(np.diff(values))), 0.01)

    def test_coefficients_are_deterministic_and_per_neuron(self) -> None:
        a = field_coefficients(SeedTree(7), 4, 20.0)
        b = field_coefficients(SeedTree(7), 4, 20.0)
        c = field_coefficients(SeedTree(7), 5, 20.0)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[0].shape, (FIELD_FEATURES, 2))
        self.assertFalse(np.allclose(a[0], c[0]))

    def test_chunked_render_matches_whole_render(self) -> None:
        session = _session(_field_payload(), duration_s=1.5)
        rec = Recorder(session)
        whole = rec.render(0, session.n_samples)
        pieces = [rec.render(0, 7000), rec.render(7000, 20000), rec.render(20000, session.n_samples)]
        np.testing.assert_array_equal(np.vstack(pieces), whole)

    def test_field_changes_the_trace(self) -> None:
        plain = Recorder(_session()).render(0, 15000)
        field = Recorder(_session(_field_payload())).render(0, 15000)
        self.assertFalse(np.array_equal(plain, field))


class TruthTests(unittest.TestCase):
    """The ground truth used for scoring must describe the rendered footprint, not the smooth one underneath it."""

    def setUp(self) -> None:
        self.session = _session(_field_payload(sd=0.6, length=30.0))
        self.recorder = Recorder(self.session)

    def test_site_amplitudes_equal_the_rendered_template(self) -> None:
        s, sites = self.session, self.session.placement.array.xyz_um()
        for i in range(0, len(s.neurons), 7):
            for shift in (0, 15):
                kernel, kept = self.recorder._neuron_template(i, shift)
                kernel, kept = (kernel, kept) if np.ndim(kernel) == 2 else (kept, kernel)
                amplitude = site_amplitudes(s.neurons, s.seeds, sites, s.config.recording.decay_model, i, shift)
                ratio = -kernel.min(axis=0) / amplitude[kept]
                self.assertLessEqual(float(ratio.max()), 1.001)      # 30 kHz sampling can only miss the trough
                self.assertGreater(float(ratio.min()), 0.9)

    def test_snr_uses_the_largest_rendered_site(self) -> None:
        s, sites = self.session, self.session.placement.array.xyz_um()
        amplitude = np.stack([site_amplitudes(s.neurons, s.seeds, sites, s.config.recording.decay_model, i)
                              for i in range(len(s.neurons))])
        live = s.channels.status != 1
        np.testing.assert_allclose(neuron_snr(s), (amplitude[:, live] / s.channels.noise_uv[live]).max(axis=1))
        nominal = s.neurons["amplitude_uv"] / np.median(s.channels.noise_uv)
        self.assertGreater(float((neuron_snr(s) / nominal).max()), 1.2)

    def test_truth_channel_is_the_largest_site(self) -> None:
        s, sites = self.session, self.session.placement.array.xyz_um()
        found = spike_channels(s, s.neurons.xyz_um[s.spikes.neuron_id])
        for i in np.unique(s.spikes.neuron_id)[:12]:
            amplitude = site_amplitudes(s.neurons, s.seeds, sites, s.config.recording.decay_model, i)
            self.assertEqual(set(found[s.spikes.neuron_id == i]), {int(np.argmax(amplitude))})

    def test_field_has_faded_out_at_the_recorder_radius(self) -> None:
        freq, phase = field_coefficients(SeedTree(3), 4, 30.0)
        edge = np.array([[0.0, 200.0], [30.0, 199.9], [0.0, 260.0]])
        self.assertLess(float(np.abs(field_log_gain(edge, freq, phase, 1.0)).max()), 0.02)

    def test_widening_is_bounded(self) -> None:
        self.assertEqual(float(width_scale(np.array([500.0]), 1.5)[0]), 2.0)


class WidthTests(unittest.TestCase):
    SHAPE = TemplateShape(trough_ms=0.08, peak_to_trough_ms=0.5, repol_ratio=0.3, repol_ms=0.2, prepeak_ratio=0.05)

    def test_unit_width_scale_reproduces_the_uniform_kernel(self) -> None:
        delays = np.array([0.0, 0.1, 0.25])
        plain = template_kernel(self.SHAPE, delays, FS)
        scaled = template_kernel(self.SHAPE, delays, FS, width_scale=np.ones(3))
        np.testing.assert_allclose(scaled, plain, atol=2e-3)

    def test_wider_columns_have_wider_troughs_and_the_same_amplitude(self) -> None:
        kernel = template_kernel(self.SHAPE, np.zeros(2), FS, width_scale=np.array([1.0, 1.5]))
        narrow = waveform_features(kernel[:, 0].astype(float), FS)
        wide = waveform_features(kernel[:, 1].astype(float), FS)
        self.assertGreater(wide["trough_ms"], 1.3 * narrow["trough_ms"])
        self.assertAlmostEqual(-float(kernel[:, 0].min()), -float(kernel[:, 1].min()), delta=0.02)

    def test_width_scale_grows_with_distance(self) -> None:
        np.testing.assert_allclose(width_scale(np.array([0.0, 100.0]), 0.25), [1.0, 1.25])


class ChecksumTests(unittest.TestCase):
    def test_default_priors_reproduce_recorded_checksums(self) -> None:
        recorded = json.loads(CHECKSUMS.read_text())
        for key, entry in recorded.items():
            if not isinstance(entry, dict):
                continue
            prior, label = key.split("/")
            config = FactoryConfig(duration_s=entry["duration_s"], priors=prior,
                                   probe=ProbeConfig(kind=entry["probe"]))
            session = generate_session(config, entry["seed"], priors=load_priors(prior))
            self.assertEqual(truth_digest(session), entry["truth_sha256"], key)
            self.assertEqual(trace_digest(session), entry["trace_sha256"], key)


if __name__ == "__main__":
    unittest.main()
