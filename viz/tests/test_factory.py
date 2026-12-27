"""Brain Factory API: contract, determinism, playback invariants and backpressure. Uses short 2 s sessions."""

from __future__ import annotations

import json
import math
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from viz.factory import api
from viz.factory.session import SessionStore
from viz.sim import server

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "schema" / "factory_stream.v1.json").read_text())
BASE = "/api/factory/v1"


def validate(instance: Any, schema: dict[str, Any], root: dict[str, Any] = SCHEMA, path: str = "$") -> list[str]:
    """Small JSON Schema subset validator (jsonschema is not installed): $ref, type, enum, const, bounds, items."""
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            target = target[part]
        return validate(instance, target, root, path)
    errors: list[str] = []
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in {schema['enum']}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(instance, t) for t in types):
            return [f"{path}: expected {types}, got {type(instance).__name__}"]
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        for key, bad in (("minimum", lambda v: instance < v), ("maximum", lambda v: instance > v),
                         ("exclusiveMinimum", lambda v: instance <= v), ("exclusiveMaximum", lambda v: instance >= v)):
            if key in schema and bad(schema[key]):
                errors.append(f"{path}: {instance} violates {key} {schema[key]}")
        if isinstance(instance, float) and not math.isfinite(instance):
            errors.append(f"{path}: non-finite number")
    if isinstance(instance, str):
        if len(instance) < schema.get("minLength", 0):
            errors.append(f"{path}: too short")
        if "pattern" in schema:
            import re

            if not re.search(schema["pattern"], instance):
                errors.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing {key!r}")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, value in instance.items():
            if key in props:
                errors += validate(value, props[key], root, f"{path}.{key}")
            elif extra is False:
                errors.append(f"{path}: unexpected {key!r}")
            elif isinstance(extra, dict):
                errors += validate(value, extra, root, f"{path}.{key}")
    if isinstance(instance, list):
        if len(instance) < schema.get("minItems", 0) or len(instance) > schema.get("maxItems", 10**9):
            errors.append(f"{path}: length {len(instance)} outside bounds")
        if "items" in schema:
            for i, value in enumerate(instance):
                errors += validate(value, schema["items"], root, f"{path}[{i}]")
    return errors


def _is_type(value: Any, name: str) -> bool:
    return {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool), "boolean": isinstance(value, bool),
            "null": value is None}[name]


def assert_valid(test: unittest.TestCase, instance: Any, definition: str) -> None:
    errors = validate(instance, {"$ref": f"#/$defs/{definition}"})
    test.assertEqual(errors, [], f"{definition} schema violations")


def stream_until_end(ws: Any, ack: bool = True) -> tuple[list[dict], list[dict]]:
    frames: list[dict] = []
    states: list[dict] = []
    while True:
        message = ws.receive_json()
        if message["type"] == "frame":
            frames.append(message)
            if ack:
                ws.send_json({"type": "ack", "seq": message["seq"]})
        elif message["type"] == "state":
            states.append(message)
            if message["reason"] == "end of session":
                return frames, states
        elif message["type"] == "error":
            raise AssertionError(message["message"])


def wait_ready(client: TestClient, session_id: str, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        status = client.get(f"{BASE}/sessions/{session_id}").json()
        if status["state"] in ("ready", "failed"):
            return status
        if time.monotonic() > deadline:
            raise AssertionError(f"session still {status['state']} after {timeout_s} s")
        time.sleep(0.05)


def create(client: TestClient, **controls: Any) -> str:
    response = client.post(f"{BASE}/sessions", json={"duration_s": 2.0, **controls})
    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    status = wait_ready(client, session_id)
    assert status["state"] == "ready", status
    return session_id


class FactoryApiTests(unittest.TestCase):
    """Shared 2 s sessions; each is generated once for the whole class."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_store = api.store
        api.store = SessionStore(max_held=8)
        cls.client = TestClient(server.app)
        cls.client.__enter__()
        cls.a = create(cls.client, seed=3)
        cls.b = create(cls.client, seed=3)
        cls.c = create(cls.client, seed=4)
        cls.d = create(cls.client, seed=5, drift_um=0.0, dead_fraction=0.3)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        api.store.clear()
        api.store = cls._saved_store

    # ------------------------------------------------------------------ REST contract

    def test_options_and_controls_schema(self) -> None:
        body = self.client.get(f"{BASE}/options").json()
        for key in ("priors", "probes", "trajectories", "behavior_modes", "decay_models", "detectors",
                    "localizers", "limits", "defaults"):
            self.assertIn(key, body)
        self.assertEqual(body["limits"]["max_duration_s"], 60)
        self.assertIn("placeholder", [p["name"] for p in body["priors"]])
        assert_valid(self, body["defaults"], "Controls")

    def test_placeholder_priors_are_labelled_as_placeholders(self) -> None:
        response = self.client.post(f"{BASE}/sessions", json={"duration_s": 1.0, "seed": 3, "priors": "placeholder"})
        session_id = response.json()["session_id"]
        wait_ready(self.client, session_id)
        manifest = self.client.get(f"{BASE}/sessions/{session_id}/manifest").json()
        self.assertEqual(manifest["priors"]["status"], "placeholder")
        self.assertIn("not fitted to any recording", manifest["labels"]["priors"])

    def test_post_then_poll_reaches_ready(self) -> None:
        response = self.client.post(f"{BASE}/sessions", json={"duration_s": 2.0, "seed": 11})
        self.assertEqual(response.status_code, 200)
        session_id = response.json()["session_id"]
        status = wait_ready(self.client, session_id)
        self.assertEqual(status["state"], "ready")
        self.assertAlmostEqual(status["processed_until_s"], 2.0)
        self.assertAlmostEqual(status["final_until_s"], 2.0)
        self.assertEqual(validate(status, {"$ref": "#/$defs/Status"}), [])

    def test_manifest_validates_and_positions_are_viewer_millimetres(self) -> None:
        manifest = self.client.get(f"{BASE}/sessions/{self.a}/manifest").json()
        assert_valid(self, manifest, "Manifest")
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["labels"]["metrics"], "Metrics are against simulator ground truth.")
        self.assertIn("Allen CCFv3", manifest["labels"]["anatomy"])
        self.assertEqual(manifest["priors"]["status"], "ibl-calibrated")
        self.assertIn("not a validation", manifest["labels"]["priors"])
        self.assertIsNone(manifest["trace"]["sha256"])
        # viewer mapping: ml 5739 um is x = 0; the probe tip is inside the 0.6 mm box around the origin
        sites = manifest["probe"]["sites"]
        self.assertEqual(len(sites), 32)
        xyz = np.array([s["xyz_um"] for s in sites])
        self.assertTrue(np.all(xyz[:, 2] == 0.0))
        self.assertAlmostEqual(float(np.linalg.norm(manifest["probe"]["up_mm"])), 1.0, places=6)

    def test_metrics_validate_and_are_truth_based(self) -> None:
        body = self.client.get(f"{BASE}/sessions/{self.a}/metrics").json()
        assert_valid(self, body, "Metrics")
        self.assertEqual(body["reference"], "simulator ground truth")
        self.assertEqual(body["detector"]["n_detected"],
                         body["detector"]["tp"] + body["detector"]["fp"])
        self.assertTrue(body["detector"]["n_true"] == body["detector"]["tp"] + body["detector"]["fn"])
        self.assertGreaterEqual(body["localization"]["n"], 0)

    def test_same_seed_same_truth_and_different_seed_differs(self) -> None:
        sha = lambda sid: self.client.get(f"{BASE}/sessions/{sid}/manifest").json()["truth_sha256"]  # noqa: E731
        self.assertEqual(sha(self.a), sha(self.b))
        self.assertNotEqual(sha(self.a), sha(self.c))

    def test_pause_and_seek_do_not_change_metrics(self) -> None:
        before = self.client.get(f"{BASE}/sessions/{self.a}/metrics").json()
        with self.client.websocket_connect(f"{BASE}/stream?session={self.a}") as ws:
            ws.receive_json()
            ws.send_json({"type": "play"})
            ws.send_json({"type": "pause"})
            ws.send_json({"type": "seek", "t": 1.25})
            ws.send_json({"type": "step", "dt": 0.1})
            ws.send_json({"type": "seek", "t": 0.2})
        after = self.client.get(f"{BASE}/sessions/{self.a}/metrics").json()
        self.assertEqual(before, after)
        t1_metrics = self.client.get(f"{BASE}/sessions/{self.a}/metrics", params={"t1": 1.0}).json()
        self.assertEqual(t1_metrics["t1"], 1.0)
        self.assertLessEqual(t1_metrics["detector"]["n_true"], before["detector"]["n_true"])

    def test_event_detail_truth_is_the_neuron_true_position(self) -> None:
        manifest = self.client.get(f"{BASE}/sessions/{self.d}/manifest").json()
        raster = self.client.get(f"{BASE}/sessions/{self.d}/raster", params={"t1": 2.0}).json()
        checked = 0
        for k in range(raster["detections_total"]):
            event = self.client.get(f"{BASE}/sessions/{self.d}/events/{k}").json()
            if event["cls"] != "tp":
                self.assertIsNone(event["truth_xyz_um"])
                continue
            neuron = event["neuron_id"]
            # drift_um=0 means the displacement is zero, so the true position is the zero-drift position
            np.testing.assert_allclose(event["truth_xyz_um"], manifest["neurons"]["xyz_um"][neuron], atol=1e-9)
            self.assertEqual(manifest["neurons"]["region"][neuron], event["region"])
            checked += 1
        self.assertGreater(checked, 0)

    def test_dead_channels_do_not_crash_the_session(self) -> None:
        status = self.client.get(f"{BASE}/sessions/{self.d}").json()
        self.assertEqual(status["state"], "ready")
        self.assertIsNone(status["error"])
        manifest = self.client.get(f"{BASE}/sessions/{self.d}/manifest").json()
        self.assertGreater(sum(s["status"] == "dead" for s in manifest["probe"]["sites"]), 0)
        self.assertEqual(self.client.get(f"{BASE}/sessions/{self.d}/metrics").status_code, 200)

    def test_snr_follows_the_report_definition_on_a_dead_channel_session(self) -> None:
        from simfactory.report import neuron_snr

        factory_session = api.store.get(self.d)
        session = factory_session.session
        expected = neuron_snr(session)
        manifest = self.client.get(f"{BASE}/sessions/{self.d}/manifest").json()
        np.testing.assert_allclose(manifest["neurons"]["snr"], expected)
        np.testing.assert_allclose(factory_session._spike_snr,
                                   expected[session.spikes.neuron_id] * session.spikes.amplitude_scale)
        self.assertTrue(np.all(np.isfinite(expected)))

    def test_json_has_no_nan_or_infinity(self) -> None:
        for path in (f"/sessions/{self.d}/metrics", f"/sessions/{self.d}/manifest",
                     f"/sessions/{self.d}/timeline?bins=50"):
            text = self.client.get(f"{BASE}{path}").text
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
            json.loads(text, parse_constant=lambda name: self.fail(f"non-JSON constant {name} in {path}"))

    def test_bad_controls_are_422(self) -> None:
        bad_bodies = [{"duration_s": 120.0}, {"probe": "bogus"}, {"detector": "nope"}, {"unknown_field": 1},
                      {"dead_fraction": 1.5}, {"priors": "no-such-priors"}, {"trajectory": "no-such-trajectory"},
                      {"behavior_mode": "flying"}, {"speed_scale": 2}]
        for body in bad_bodies:
            response = self.client.post(f"{BASE}/sessions", json=body)
            self.assertEqual(response.status_code, 422, body)

    def test_unknown_session_and_out_of_range_queries(self) -> None:
        self.assertEqual(self.client.get(f"{BASE}/sessions/nope").status_code, 404)
        self.assertEqual(self.client.get(f"{BASE}/sessions/{self.a}/events/999999").status_code, 404)
        self.assertEqual(self.client.get(f"{BASE}/sessions/{self.a}/timeline", params={"bins": 2001}).status_code,
                         422)
        self.assertEqual(self.client.get(f"{BASE}/sessions/{self.a}/heatmap",
                                         params={"t0": 0, "t1": 1, "bins": 601}).status_code, 422)

    def test_heatmap_and_timeline_shapes(self) -> None:
        heat = self.client.get(f"{BASE}/sessions/{self.a}/heatmap",
                               params={"t0": 0.0, "t1": 1.0, "bins": 20, "view": "filtered"}).json()
        self.assertEqual(len(heat["values_uv"]), 32)
        self.assertEqual(len(heat["values_uv"][0]), 20)
        timeline = self.client.get(f"{BASE}/sessions/{self.a}/timeline", params={"bins": 40}).json()
        self.assertEqual(len(timeline["t"]), 40)
        self.assertEqual(len(next(iter(timeline["region_rates_hz"].values()))), 40)

    def test_legacy_viewer_endpoints_still_respond(self) -> None:
        self.assertEqual(self.client.get("/api/v1/session").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/research").status_code, 200)

    # ------------------------------------------------------------------ WebSocket playback

    def test_frame_validates_and_hello_is_sent(self) -> None:
        with self.client.websocket_connect(f"{BASE}/stream?session={self.a}") as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["type"], "hello")
            self.assertEqual(hello["v"], 1)
            self.assertEqual(hello["session_id"], self.a)
            ws.send_json({"type": "play"})
            frames: list[dict] = []
            while not frames:
                message = ws.receive_json()
                if message["type"] == "frame":
                    frames.append(message)
            ws.send_json({"type": "pause"})
        assert_valid(self, frames[0], "Frame")
        self.assertEqual(frames[0]["spikes_dropped"], 0)

    def test_streamed_spikes_equal_ground_truth_at_speed_4(self) -> None:
        raster = self.client.get(f"{BASE}/sessions/{self.a}/raster",
                                 params={"t0": 0.0, "t1": 2.0, "max_spikes": 20000}).json()
        self.assertEqual(raster["total_spikes"], raster["shown_spikes"])
        self.assertEqual(raster["missed_total"] + raster["detections"]["cls"].count("tp"), raster["total_spikes"])
        for k, cls in list(zip(raster["detections"]["k"], raster["detections"]["cls"]))[:3]:
            event = self.client.get(f"{BASE}/sessions/{self.a}/events/{k}").json()
            self.assertEqual(event["cls"], cls)
        streamed_i: list[int] = []
        streamed_n: list[int] = []
        streamed_t: list[float] = []
        dropped = 0
        with self.client.websocket_connect(f"{BASE}/stream?session={self.a}") as ws:
            ws.receive_json()
            ws.send_json({"type": "speed", "value": 4.0})
            ws.receive_json()
            ws.send_json({"type": "play"})
            frames, states = stream_until_end(ws)
        self.assertEqual(states[-1]["reason"], "end of session")
        for frame in frames:
            streamed_i += frame["spikes"]["i"]
            streamed_n += frame["spikes"]["n"]
            streamed_t += frame["spikes"]["t"]
            dropped += frame["spikes_dropped"]
            assert_valid(self, frame, "Frame")
        self.assertEqual(dropped, 0)
        self.assertEqual(streamed_i, list(range(raster["total_spikes"])))
        self.assertEqual(streamed_n, raster["spikes"]["n"])
        np.testing.assert_allclose(streamed_t, raster["spikes"]["t"], atol=0)
        self.assertEqual(frames[-1]["t1"], 2.0)

    def test_client_that_never_acks_gets_at_most_four_frames(self) -> None:
        with self.client.websocket_connect(f"{BASE}/stream?session={self.c}") as ws:
            ws.receive_json()
            ws.send_json({"type": "play"})
            time.sleep(0.8)
            ws.send_json({"type": "pause"})
            frames = 0
            while True:
                message = ws.receive_json()
                if message["type"] == "frame":
                    frames += 1
                elif message["type"] == "state" and message["reason"] == "pause":
                    break
        self.assertGreaterEqual(frames, 1)
        self.assertLessEqual(frames, 4)

    def test_bad_stream_messages_get_error_replies(self) -> None:
        with self.client.websocket_connect(f"{BASE}/stream?session={self.a}") as ws:
            ws.receive_json()
            ws.send_json({"type": "speed", "value": 9.0})
            self.assertEqual(ws.receive_json()["type"], "error")
            ws.send_text("not json")
            self.assertEqual(ws.receive_json()["type"], "error")
            ws.send_json({"type": "warp"})
            self.assertEqual(ws.receive_json()["type"], "error")

    def test_unknown_stream_session_is_refused(self) -> None:
        with self.client.websocket_connect(f"{BASE}/stream?session=missing") as ws:
            message = ws.receive_json()
            self.assertEqual(message["type"], "error")


class StreamConsistencyTests(unittest.TestCase):
    """The streamed detection and missed lists must agree with the metrics computed from the stored arrays."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_store = api.store
        api.store = SessionStore(max_held=3)
        cls.client = TestClient(server.app)
        cls.client.__enter__()
        cls.sid = create(cls.client, seed=3)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        api.store.clear()
        api.store = cls._saved_store

    def test_streamed_true_positives_and_missed_match_metrics(self) -> None:
        metrics = self.client.get(f"{BASE}/sessions/{self.sid}/metrics").json()
        with self.client.websocket_connect(f"{BASE}/stream?session={self.sid}") as ws:
            ws.receive_json()
            ws.send_json({"type": "speed", "value": 4.0})
            ws.receive_json()
            ws.send_json({"type": "play"})
            frames, _ = stream_until_end(ws)
        tp = sum(c == "tp" for f in frames for c in f["detections"]["cls"])
        fp = sum(c == "fp" for f in frames for c in f["detections"]["cls"])
        missed = [s for f in frames for s in f["missed"]["s"]]
        self.assertEqual(sum(f["detections_dropped"] for f in frames), 0)
        self.assertEqual(sum(f["missed_dropped"] for f in frames), 0)
        self.assertEqual(tp, metrics["detector"]["tp"])
        self.assertEqual(fp, metrics["detector"]["fp"])
        self.assertEqual(len(missed), metrics["detector"]["fn"])
        self.assertEqual(missed, sorted(set(missed)))
        if missed:
            detail = self.client.get(f"{BASE}/sessions/{self.sid}/missed/{missed[0]}")
            self.assertEqual(detail.status_code, 200)
            body = detail.json()
            self.assertEqual(body["cls"], "fn")
            self.assertIsNone(body["estimate_xyz_um"])
            snippet = body["snippet"]
            self.assertTrue(snippet["baseline_subtracted"])
            self.assertTrue(all(len(row) == len(snippet["channels"]) for row in snippet["uv"]))

    def test_missed_spike_for_a_detected_spike_is_404(self) -> None:
        with self.client.websocket_connect(f"{BASE}/stream?session={self.sid}") as ws:
            ws.receive_json()
            ws.send_json({"type": "speed", "value": 4.0})
            ws.receive_json()
            ws.send_json({"type": "play"})
            frames, _ = stream_until_end(ws)
        missed = {s for f in frames for s in f["missed"]["s"]}
        spikes = {i for f in frames for i in f["spikes"]["i"]}
        detected_spike = next(iter(spikes - missed))
        self.assertEqual(self.client.get(f"{BASE}/sessions/{self.sid}/missed/{detected_spike}").status_code, 404)


class FrameCapTests(unittest.TestCase):
    def test_frames_cap_spikes_at_400_and_keep_exact_totals(self) -> None:
        store = SessionStore(max_held=1)
        session = store.create({"duration_s": 1.0, "seed": 9, "rate_scale": 20.0, "probe": "np1_32"})
        deadline = time.monotonic() + 60
        while not session.finished and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(session.state, "ready", session.error)
        frame = session.frame(0.0, 1.0)
        self.assertGreater(frame["spikes_total"], api.MAX_SPIKES_PER_FRAME)
        self.assertEqual(len(frame["spikes"]["i"]), api.MAX_SPIKES_PER_FRAME)
        self.assertEqual(frame["spikes_dropped"], frame["spikes_total"] - api.MAX_SPIKES_PER_FRAME)
        indices = frame["spikes"]["i"]
        self.assertEqual(indices, sorted(set(indices)))
        self.assertTrue(all(0 <= i for i in indices))
        region_total = sum(frame["region_rates_hz"].values()) * frame["rate_window_s"]
        self.assertAlmostEqual(region_total, frame["spikes_total"], places=6)
        store.clear()


class SessionStoreTests(unittest.TestCase):
    def test_lru_evicts_only_finished_sessions_and_stops_the_worker(self) -> None:
        store = SessionStore(max_held=2)
        first = store.create({**_short(), "seed": 1})
        second = store.create({**_short(), "seed": 2})
        for session in (first, second):
            deadline = time.monotonic() + 30
            while not session.finished and time.monotonic() < deadline:
                time.sleep(0.05)
        third = store.create({**_short(), "seed": 3})
        self.assertIsNone(store.get(first.session_id))
        self.assertIsNotNone(store.get(second.session_id))
        self.assertTrue(first.stop_event.is_set())
        store.clear()
        self.assertIsNotNone(third)


def _short() -> dict[str, Any]:
    return {"duration_s": 0.5, "probe": "np1_32"}


if __name__ == "__main__":
    unittest.main()
