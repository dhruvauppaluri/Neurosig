from __future__ import annotations

import json
import threading
import unittest
from urllib.request import Request, urlopen

from viz.sim.factory_engine import ENGINE
from viz.sim.factory_server import FactoryHandler, ThreadingHTTPServer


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


if __name__ == "__main__":
    unittest.main()
