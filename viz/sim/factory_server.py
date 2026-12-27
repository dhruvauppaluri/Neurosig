"""Stdlib HTTP and WebSocket server for the Brain Factory dashboard.

The existing viz FastAPI server is unchanged for synthetic, neuropixels, and
hybrid modes. This process serves the factory dashboard without requiring
fastapi, uvicorn, or the websockets package.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import select
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from viz.sim.factory_engine import ENGINE, DISPLAY_HZ
from viz.sim.factory_schema import make_message
from viz.sim.factory_ws import accept_key, encode_json, read_frame

ROOT = Path(__file__).resolve().parents[1]
FACTORY_WEB = ROOT / "web" / "factory"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload).encode("utf-8")


class FactoryHandler(BaseHTTPRequestHandler):
    server_version = "NeuroSigFactoryDashboard/1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: Any) -> None:
        self._send(code, _json_bytes(payload), "application/json; charset=utf-8")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/api/factory/v1/stream" and self.headers.get("Upgrade", "").lower() == "websocket":
            self._websocket()
            return
        try:
            if path == "/api/factory/v1/session":
                self._send_json(200, ENGINE.snapshot())
                return
            if path == "/api/factory/v1/manifest":
                self._send_json(200, ENGINE.manifest())
                return
            if path == "/api/factory/v1/window":
                t0 = float(query.get("t0", ["0"])[0])
                t1 = float(query.get("t1", ["0"])[0])
                self._send_json(200, ENGINE.window(t0, t1))
                return
            if path.startswith("/api/factory/v1/neuron/"):
                neuron_id = int(path.rsplit("/", 1)[-1])
                self._send_json(200, ENGINE.inspect_neuron(neuron_id))
                return
            if path.startswith("/api/factory/v1/event/"):
                event_id = unquote(path.split("/api/factory/v1/event/", 1)[1])
                self._send_json(200, ENGINE.inspect_event(event_id))
                return
            if path.startswith("/api/factory/v1/snippet/"):
                event_id = unquote(path.split("/api/factory/v1/snippet/", 1)[1])
                payload = ENGINE.get_snippet(event_id)
                if payload is None:
                    self._send_json(404, {"error": "snippet not found"})
                    return
                self._send_json(200, payload)
                return
        except KeyError as exc:
            self._send_json(404, {"error": str(exc)})
            return
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self._static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/factory/v1/control":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
            snapshot = ENGINE.control(payload)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self._send_json(200, snapshot)

    def _static(self, path: str) -> None:
        if path in {"/", "/index.html", "/factory", "/factory/"}:
            target = FACTORY_WEB / "index.html"
        else:
            relative = path[len("/factory/") :] if path.startswith("/factory/") else path.lstrip("/")
            target = (FACTORY_WEB / relative).resolve()
            if FACTORY_WEB.resolve() not in target.parents and target != FACTORY_WEB.resolve():
                self._send_json(403, {"error": "forbidden"})
                return
        if not target.exists() or not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        suffix = target.suffix.lower()
        types = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
        }
        self._send(200, target.read_bytes(), types.get(suffix, "application/octet-stream"))

    def _websocket(self) -> None:
        key = self.headers.get("Sec-WebSocket-Key")
        if not key:
            self._send_json(400, {"error": "missing websocket key"})
            return
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key(key))
        self.end_headers()
        client_id = ENGINE.register_client()
        try:
            self.wfile.write(encode_json(ENGINE.manifest()))
            self.wfile.flush()
            last = time.monotonic()
            sock = self.connection
            sock.setblocking(True)
            while True:
                now = time.monotonic()
                wait = max(0.0, (1.0 / DISPLAY_HZ) - (now - last))
                readable, _, _ = select.select([sock], [], [], wait)
                if readable:
                    frame = read_frame(self.rfile)
                    if frame is None:
                        break
                    opcode, data = frame
                    if opcode == 0x8:
                        break
                    if opcode == 0x9:
                        self.wfile.write(bytes([0x8A, len(data)]) + data)
                        self.wfile.flush()
                        continue
                    if opcode == 0x1 and data:
                        try:
                            payload = json.loads(data.decode("utf-8"))
                        except json.JSONDecodeError:
                            continue
                        if payload.get("type") == "control":
                            try:
                                ENGINE.control(payload.get("payload") or {})
                                self.wfile.write(encode_json(ENGINE.manifest()))
                                self.wfile.flush()
                            except ValueError as exc:
                                err = make_message("error", seq=0, t_s=0.0, payload={"error": str(exc)})
                                self.wfile.write(encode_json(err))
                                self.wfile.flush()
                now = time.monotonic()
                if now - last >= 1.0 / DISPLAY_HZ:
                    message = ENGINE.step_wall()
                    ENGINE.enqueue_for_clients(message)
                    self.wfile.write(encode_json(message))
                    self.wfile.flush()
                    last = now
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            return
        finally:
            ENGINE.unregister_client(client_id)


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), FactoryHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroSig Brain Factory dashboard server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    if ENGINE.session is None:
        ENGINE.control({"generate": True, "seed": 1, "live_generation": True})
    httpd = ThreadingHTTPServer((args.host, args.port), FactoryHandler)
    print(f"Brain Factory dashboard: http://{args.host}:{args.port}/", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
