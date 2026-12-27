from __future__ import annotations

import json
from pathlib import Path
import unittest

from viz.sim.factory_engine import (
    BEHAVIOR_MODES,
    DEFAULT_GENERATOR_GT_CHECKSUM,
    DEFAULT_GENERATOR_TRACE_CHECKSUM,
    FactoryDashboardEngine,
    default_generator_checksums,
)
from viz.sim.factory_schema import SCHEMA_VERSION, validate_message
from viz.sim.factory_ws import accept_key, encode_json


SCHEMA = json.loads(
    (Path(__file__).resolve().parents[1] / "schema" / "factory_dashboard.v1.json").read_text()
)
V1 = json.loads((Path(__file__).resolve().parents[1] / "schema" / "neural_event.v1.json").read_text())


class FactorySchemaTests(unittest.TestCase):
    def test_schema_version_and_existing_v1_untouched(self) -> None:
        self.assertEqual(SCHEMA["properties"]["schema_version"]["const"], SCHEMA_VERSION)
        self.assertEqual(V1["properties"]["schema_version"]["const"], 1)
        self.assertIn("xyz_mm", V1["required"])
        self.assertNotIn("xyz_um", V1["required"])

    def test_validate_message(self) -> None:
        message = {
            "schema_version": SCHEMA_VERSION,
            "type": "manifest",
            "seq": 1,
            "t_s": 0.0,
            "coordinate_frame": "probe_um",
            "units": "micrometer",
        }
        self.assertEqual(validate_message(message)["type"], "manifest")
        with self.assertRaises(ValueError):
            validate_message({**message, "coordinate_frame": "stylized_human"})

    def test_websocket_accept_key_rfc_example(self) -> None:
        self.assertEqual(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
        frame = encode_json({"ok": True})
        self.assertEqual(frame[0], 0x81)


class DefaultGeneratorTests(unittest.TestCase):
    def test_default_generator_matches_1df0d8a_checksums(self) -> None:
        measured = default_generator_checksums(seed=1)
        self.assertEqual(measured["ground_truth_checksum"], DEFAULT_GENERATOR_GT_CHECKSUM)
        self.assertEqual(measured["trace_checksum"], DEFAULT_GENERATOR_TRACE_CHECKSUM)
        self.assertEqual(measured["duration_s"], 0.5)


class FactoryEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FactoryDashboardEngine()

    def test_generate_seed_reproduces_and_new_seed_changes(self) -> None:
        first = self.engine.control(
            {"generate": True, "seed": 3, "duration_s": 0.4, "live_generation": False}
        )
        checksum = first["checksums"]["ground_truth_checksum"]
        neurons = [row["xyz_um"] for row in first["neurons"]]
        again = self.engine.control(
            {"generate": True, "seed": 3, "duration_s": 0.4, "live_generation": False}
        )
        self.assertEqual(again["checksums"]["ground_truth_checksum"], checksum)
        self.assertEqual([row["xyz_um"] for row in again["neurons"]], neurons)
        other = self.engine.control(
            {"generate": True, "seed": 4, "duration_s": 0.4, "live_generation": False}
        )
        self.assertNotEqual(other["checksums"]["ground_truth_checksum"], checksum)

    def test_pause_and_scrub_do_not_change_ground_truth(self) -> None:
        snap = self.engine.control(
            {"generate": True, "seed": 5, "duration_s": 0.5, "live_generation": False}
        )
        checksum = snap["checksums"]["ground_truth_checksum"]
        metrics = snap["metrics"]
        self.engine.control({"play": True})
        self.engine.step_wall(0.05)
        paused = self.engine.control({"pause": True})
        t_paused = paused["playback"]["t_s"]
        self.engine.step_wall(0.2)
        still = self.engine.snapshot()
        self.assertAlmostEqual(still["playback"]["t_s"], t_paused)
        scrubbed = self.engine.control({"seek_s": 0.12})
        self.assertAlmostEqual(scrubbed["playback"]["t_s"], 0.12)
        self.assertEqual(scrubbed["checksums"]["ground_truth_checksum"], checksum)
        self.assertEqual(scrubbed["metrics"]["generated_spikes"], metrics["generated_spikes"])
        self.assertEqual(scrubbed["metrics"]["f1"], metrics["f1"])

    def test_reaching_latent_is_unavailable(self) -> None:
        self.assertFalse(BEHAVIOR_MODES["reaching_latent"]["available"])
        with self.assertRaises(ValueError) as ctx:
            self.engine.control({"behavior_mode": "reaching_latent"})
        self.assertIn("does not produce a reaching-latent", str(ctx.exception))

    def test_inspect_neuron_matches_generated_table(self) -> None:
        snap = self.engine.control(
            {"generate": True, "seed": 7, "duration_s": 0.4, "live_generation": False}
        )
        neuron = snap["neurons"][0]
        inspected = self.engine.inspect_neuron(neuron["neuron_id"])
        self.assertEqual(inspected["region"], neuron["region"])
        self.assertEqual(inspected["xyz_um"], neuron["xyz_um"])
        self.assertEqual(inspected["waveform_class"], neuron["waveform_class"])
        self.assertEqual(inspected["coordinate_frame"], "probe_um")

    def test_manifest_labels_simplified_anatomy(self) -> None:
        snap = self.engine.control(
            {"generate": True, "seed": 1, "duration_s": 0.3, "live_generation": False}
        )
        self.assertFalse(snap["anatomy"]["registered_allen_meshes"])
        self.assertFalse(snap["anatomy"]["human_mesh_used"])
        self.assertEqual(snap["anatomy"]["coordinate_frame"], "probe_um")
        self.assertTrue(snap["regions"])
        for region in snap["regions"]:
            self.assertFalse(region["registered"])
            self.assertIn("simplified", region["label"])
        self.assertEqual(snap["calibration_status"], "placeholder")
        self.assertEqual(snap["neuron_budget"], 256)
        self.assertEqual(snap["event_budget"], 4000)
        self.assertLessEqual(len(snap["neurons"]), snap["neuron_budget"])

    def test_stream_batch_is_bounded_and_versioned(self) -> None:
        self.engine.control(
            {"generate": True, "seed": 2, "duration_s": 0.4, "live_generation": True, "play": True}
        )
        batch = self.engine.step_wall(0.05)
        validate_message(batch)
        self.assertEqual(batch["type"], "batch")
        payload = batch["payload"]
        self.assertLessEqual(len(payload["flash_events"]), payload["flash_cap"])
        self.assertIn("channel_preview", payload["frames"])
        self.assertNotIn("full_trace", payload["frames"])
        preview = payload["frames"]["channel_preview"]["voltages_uv"]
        self.assertLessEqual(len(preview), 240)

    def test_slow_client_queue_is_bounded(self) -> None:
        client = self.engine.register_client()
        for i in range(20):
            self.engine.enqueue_for_clients({"seq": i})
        self.assertLessEqual(self.engine.client_queue_size(client), 8)
        self.assertGreater(self.engine.playback.dropped_frames, 0)
        self.engine.unregister_client(client)

    def test_kinematics_modes_expose_wheel_or_paw(self) -> None:
        wheel = self.engine.control(
            {
                "generate": True,
                "seed": 8,
                "duration_s": 0.4,
                "behavior_mode": "ibl_wheel",
                "live_generation": False,
            }
        )
        self.assertEqual(wheel["controls"]["behavior_mode"], "ibl_wheel")
        frames = self.engine.window(0.0, 0.4)["frames"]
        self.assertIn("wheel_velocity", frames["behavior"])
        paw = self.engine.control(
            {
                "generate": True,
                "seed": 8,
                "duration_s": 0.4,
                "behavior_mode": "paw_movement",
                "live_generation": False,
            }
        )
        frames = self.engine.window(0.0, 0.4)["frames"]
        self.assertIn("paw_speed", frames["behavior"])
        self.assertEqual(paw["controls"]["behavior_mode"], "paw_movement")

    def test_views_share_one_session(self) -> None:
        snap = self.engine.control(
            {"generate": True, "seed": 9, "duration_s": 0.4, "live_generation": False}
        )
        checksum = snap["checksums"]["ground_truth_checksum"]
        truth = self.engine.control({"view": "truth"})
        detector = self.engine.control({"view": "detector"})
        compare = self.engine.control({"view": "compare"})
        self.assertEqual(truth["checksums"]["ground_truth_checksum"], checksum)
        self.assertEqual(detector["checksums"]["ground_truth_checksum"], checksum)
        self.assertEqual(compare["checksums"]["ground_truth_checksum"], checksum)
        window_truth = self.engine.control({"view": "truth"})
        payload = self.engine.window(0.0, 0.4)
        self.assertEqual(payload["view"], "truth")
        self.assertEqual(payload["detector_events"], [])
        self.engine.control({"view": "detector"})
        payload = self.engine.window(0.0, 0.4)
        self.assertEqual(payload["truth_events"], [])
        self.assertEqual(window_truth["session_id"], compare["session_id"])


class FactoryScoringTests(unittest.TestCase):
    def test_snr_or_drift_changes_pipeline_metrics_or_trace(self) -> None:
        try:
            import scipy  # noqa: F401
            from scripts.real_detector import detect_real  # noqa: F401
        except ImportError as exc:
            self.fail(f"scoring check could not run: {exc}")
        engine = FactoryDashboardEngine()
        baseline = engine.control(
            {"generate": True, "seed": 11, "duration_s": 0.5, "live_generation": False}
        )
        self.assertIsNone(baseline["score_error"], baseline["score_error"])
        noisy = engine.control(
            {
                "generate": True,
                "seed": 11,
                "duration_s": 0.5,
                "snr_scale": 0.25,
                "live_generation": False,
            }
        )
        drifted = engine.control(
            {
                "generate": True,
                "seed": 11,
                "duration_s": 0.5,
                "drift_speed_um_per_s": 80.0,
                "live_generation": False,
            }
        )
        self.assertNotEqual(
            baseline["checksums"]["trace_checksum"],
            noisy["checksums"]["trace_checksum"],
        )
        self.assertNotEqual(
            baseline["checksums"]["trace_checksum"],
            drifted["checksums"]["trace_checksum"],
        )
        self.assertEqual(
            baseline["checksums"]["ground_truth_checksum"],
            noisy["checksums"]["ground_truth_checksum"],
        )
        changed = (
            baseline["metrics"]["f1"] != noisy["metrics"]["f1"]
            or baseline["metrics"]["localization_median_um"] != noisy["metrics"]["localization_median_um"]
            or baseline["metrics"]["f1"] != drifted["metrics"]["f1"]
            or baseline["metrics"]["localization_median_um"]
            != drifted["metrics"]["localization_median_um"]
        )
        self.assertTrue(changed, "SNR or drift should affect detector or localizer metrics")
        self.assertTrue(baseline["metrics"]["localization_baseline_subtraction"])
        self.assertIsNotNone(baseline["metrics"]["localization_null_spread_um"])
        self.assertEqual(baseline["metrics"]["metric_reference"], "simulator_ground_truth")

    def test_page_like_snr_with_noise_uv_changes_trace(self) -> None:
        try:
            import scipy  # noqa: F401
            from scripts.real_detector import detect_real  # noqa: F401
        except ImportError as exc:
            self.fail(f"scoring check could not run: {exc}")
        engine = FactoryDashboardEngine()
        baseline = engine.control(
            {
                "generate": True,
                "seed": 11,
                "duration_s": 0.5,
                "snr_scale": 1.0,
                "noise_uv": 7.5,
                "live_generation": False,
            }
        )
        noisy = engine.control(
            {
                "generate": True,
                "seed": 11,
                "duration_s": 0.5,
                "snr_scale": 0.25,
                "noise_uv": 7.5,
                "live_generation": False,
            }
        )
        self.assertNotEqual(
            baseline["checksums"]["trace_checksum"],
            noisy["checksums"]["trace_checksum"],
        )
        self.assertEqual(
            baseline["checksums"]["ground_truth_checksum"],
            noisy["checksums"]["ground_truth_checksum"],
        )
        changed = (
            baseline["metrics"]["f1"] != noisy["metrics"]["f1"]
            or baseline["metrics"]["localization_median_um"]
            != noisy["metrics"]["localization_median_um"]
        )
        self.assertTrue(changed, "SNR from a page-like payload should affect detector or localizer metrics")

    def test_event_inspector_matches_backend_truth(self) -> None:
        try:
            import scipy  # noqa: F401
        except ImportError as exc:
            self.fail(f"inspector scoring check could not run: {exc}")
        engine = FactoryDashboardEngine()
        engine.control({"generate": True, "seed": 1, "duration_s": 0.5, "live_generation": False})
        event = engine.truth_events[0]
        inspected = engine.inspect_event(event["event_id"])
        self.assertEqual(inspected["event"]["xyz_um"], event["xyz_um"])
        self.assertEqual(inspected["event"]["t_s"], event["t_s"])
        self.assertIn("snippet", inspected)
        self.assertTrue(inspected["localization"]["baseline_subtraction"])


if __name__ == "__main__":
    unittest.main()
