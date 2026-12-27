from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from viz.sim.factory_engine import ENGINE
from viz.sim.factory_server import FactoryHandler, ThreadingHTTPServer

FACTORY_HTML = Path(__file__).resolve().parents[1] / "web" / "factory" / "index.html"


class FactoryServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ENGINE.control({"generate": True, "seed": 1, "duration_s": 0.4, "live_generation": False})
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FactoryHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def test_session_and_static_dashboard(self) -> None:
        with urlopen(self._url("/api/factory/v1/session")) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(body["anatomy"]["coordinate_frame"], "probe_um")
        self.assertFalse(body["anatomy"]["human_mesh_used"])
        with urlopen(self._url("/")) as response:
            html = response.read().decode("utf-8")
        self.assertIn("NeuroSig Brain Factory", html)
        self.assertIn("not Allen CCF registration", html)

    def test_control_and_window_stream_payload(self) -> None:
        request = Request(
            self._url("/api/factory/v1/control"),
            data=json.dumps({"seek_s": 0.1, "view": "compare"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertAlmostEqual(body["playback"]["t_s"], 0.1)
        with urlopen(self._url("/api/factory/v1/window?t0=0&t1=0.4")) as response:
            window = json.loads(response.read().decode("utf-8"))
        self.assertIn("channel_preview", window["frames"])
        self.assertLessEqual(len(window["flash_events"]), window["flash_cap"])
        self.assertNotIn("trace_uv", window)

    def test_factory_html_ids_are_unique(self) -> None:
        html = FACTORY_HTML.read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([^"]+)"', html)
        repeated = [item for item, count in Counter(ids).items() if count > 1]
        self.assertEqual(repeated, [], f"repeated ids in factory index.html: {repeated}")
        self.assertIn("behavior", ids)
        self.assertIn("behavior-trace", ids)

    def test_encoded_event_id_matches_unencoded(self) -> None:
        with urlopen(self._url("/api/factory/v1/event/gt:0")) as response:
            plain = json.loads(response.read().decode("utf-8"))
        with urlopen(self._url("/api/factory/v1/event/gt%3A0")) as response:
            encoded = json.loads(response.read().decode("utf-8"))
        self.assertEqual(encoded["event"]["event_id"], "gt:0")
        self.assertEqual(encoded["event"]["event_id"], plain["event"]["event_id"])
        self.assertEqual(encoded["event"]["t_s"], plain["event"]["t_s"])
        self.assertEqual(encoded["event"]["xyz_um"], plain["event"]["xyz_um"])
        self.assertEqual(encoded["event"]["neuron_id"], plain["event"]["neuron_id"])

    def test_encoded_snippet_id_matches_unencoded(self) -> None:
        try:
            with urlopen(self._url("/api/factory/v1/snippet/gt:0")) as response:
                plain = json.loads(response.read().decode("utf-8"))
                plain_status = response.status
        except HTTPError as exc:
            self.fail(f"unencoded snippet route rejected gt:0: {exc}")
        try:
            with urlopen(self._url("/api/factory/v1/snippet/gt%3A0")) as response:
                encoded = json.loads(response.read().decode("utf-8"))
                encoded_status = response.status
        except HTTPError as exc:
            self.fail(
                "snippet route rejected encoded id gt%3A0 while unencoded "
                f"gt:0 returned {plain_status}: {exc}"
            )
        self.assertEqual(plain_status, 200)
        self.assertEqual(encoded_status, 200)
        self.assertEqual(encoded.get("event_id"), plain.get("event_id"))
        self.assertEqual(encoded, plain)


if __name__ == "__main__":
    unittest.main()
