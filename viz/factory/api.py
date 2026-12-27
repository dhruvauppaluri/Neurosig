"""REST and WebSocket API for the Brain Factory dashboard. Contract: docs/brain-factory-stream.md (v1)."""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from simfactory import evaluate
from simfactory.config import BEHAVIOR_MODES, DECAY_MODELS, PROBES
from viz.factory.session import (
    DEFAULT_CONTROLS,
    LOCALIZERS,
    MAX_DURATION_S,
    MAX_SPIKES_PER_FRAME,
    CapacityError,
    ControlError,
    FactorySession,
    NotReady,
    SessionStore,
    list_priors,
    resolve_controls,
)

router = APIRouter(prefix="/api/factory/v1", tags=["brain-factory"])
store = SessionStore()

FRAME_PERIOD_S = 1.0 / 30.0
MAX_UNACKED_FRAMES = 4
SPEED_RANGE = (0.01, 4.0)
MAX_HEATMAP_BINS = 600
MAX_TIMELINE_BINS = 2000
MAX_CHANNELS = 384


class Controls(BaseModel):
    """Every field is optional; omitted fields take the defaults from GET /options."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    duration_s: float | None = Field(default=None, gt=0, le=MAX_DURATION_S)
    priors: str | None = Field(default=None, min_length=1, max_length=200)
    probe: str | None = None
    trajectory: str | None = Field(default=None, max_length=200)
    density_scale: float | None = Field(default=None, gt=0, le=20)
    rate_scale: float | None = Field(default=None, gt=0, le=20)
    amplitude_scale: float | None = Field(default=None, gt=0, le=20)
    noise_scale: float | None = Field(default=None, ge=0, le=20)
    hash_scale: float | None = Field(default=None, ge=0, le=20)
    shared_gain: float | None = Field(default=None, ge=0, le=10)
    movement_gain: float | None = Field(default=None, ge=0, le=10)
    drift_um: float | None = Field(default=None, ge=0, le=500)
    drift_speed_um_per_s: float | None = Field(default=None, ge=-100, le=100)
    dead_fraction: float | None = Field(default=None, ge=0, lt=1)
    behavior_mode: str | None = None
    decay_model: str | None = None
    detector: str | None = None
    localizer: str | None = None


def _clean(value: Any) -> Any:
    """Recursively convert to JSON-safe Python: NaN and inf become null, numpy becomes lists and scalars."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(payload: Any) -> JSONResponse:
    return JSONResponse(content=_clean(payload))


def _session(session_id: str) -> FactorySession:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="no such session")
    return session


def _call(fn: Any, *args: Any) -> Any:
    """Map the session's exceptions onto HTTP status codes."""
    try:
        return fn(*args)
    except NotReady as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/options")
def get_options() -> JSONResponse:
    priors = list_priors()
    trajectories = {}
    for item in priors:
        entries = []
        for traj in item.trajectories:
            regions = list(dict.fromkeys(str(s["region"]) for s in traj["segments"]))
            entries.append({"name": traj["name"], "regions": regions})
        trajectories[item.name] = entries
    return _json({
        "priors": [{"name": p.name, "status": p.status, "evidence": p.payload["evidence"]} for p in priors],
        "probes": list(PROBES),
        "trajectories": trajectories,
        "behavior_modes": list(BEHAVIOR_MODES),
        "decay_models": list(DECAY_MODELS),
        "detectors": list(evaluate.DETECTORS),
        "localizers": list(LOCALIZERS),
        "limits": {"max_duration_s": MAX_DURATION_S, "max_channels": MAX_CHANNELS,
                   "max_timeline_bins": MAX_TIMELINE_BINS, "max_heatmap_bins": MAX_HEATMAP_BINS,
                   "max_spikes_per_frame": MAX_SPIKES_PER_FRAME},
        "defaults": dict(DEFAULT_CONTROLS),
    })


@router.post("/sessions")
def create_session(body: Controls | None = Body(default=None)) -> JSONResponse:
    given = body.model_dump() if body is not None else {}
    try:
        controls = resolve_controls(given)
        session = store.create(controls)
    except ControlError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return _json({"session_id": session.session_id})


@router.get("/sessions/{session_id}")
def get_status(session_id: str) -> JSONResponse:
    return _json(_session(session_id).status())


@router.get("/sessions/{session_id}/manifest")
def get_manifest(session_id: str) -> JSONResponse:
    return _json(_call(_session(session_id).manifest))


@router.get("/sessions/{session_id}/timeline")
def get_timeline(session_id: str, bins: int = Query(200, ge=1, le=MAX_TIMELINE_BINS)) -> JSONResponse:
    return _json(_call(_session(session_id).timeline, bins))


@router.get("/sessions/{session_id}/raster")
def get_raster(session_id: str, t0: float = Query(0.0, ge=0), t1: float | None = Query(None, ge=0),
               max_spikes: int = Query(2000, ge=1, le=20000)) -> JSONResponse:
    session = _session(session_id)
    end = session.duration_s if t1 is None else t1
    if end <= t0 or end > session.duration_s:
        raise HTTPException(status_code=422, detail="need 0 <= t0 < t1 <= duration")
    if end > session.final_until_s():
        raise HTTPException(status_code=409, detail="processing has not reached t1")
    return _json(_call(session.raster, t0, end, max_spikes))


@router.get("/sessions/{session_id}/neurons/{neuron}")
def get_neuron(session_id: str, neuron: int, t: float = Query(0.0, ge=0)) -> JSONResponse:
    return _json(_call(_session(session_id).neuron_detail, neuron, t))


@router.get("/sessions/{session_id}/events/{event}")
def get_event(session_id: str, event: int) -> JSONResponse:
    return _json(_call(_session(session_id).event_detail, event))


@router.get("/sessions/{session_id}/missed/{spike}")
def get_missed(session_id: str, spike: int) -> JSONResponse:
    return _json(_call(_session(session_id).missed_detail, spike))


@router.get("/sessions/{session_id}/heatmap")
def get_heatmap(session_id: str, t0: float = Query(..., ge=0), t1: float = Query(..., gt=0),
                bins: int = Query(..., ge=1, le=MAX_HEATMAP_BINS),
                view: Literal["raw", "filtered"] = "raw") -> JSONResponse:
    session = _session(session_id)
    if t1 <= t0 or t1 > session.duration_s:
        raise HTTPException(status_code=422, detail="need 0 <= t0 < t1 <= duration")
    return _json(_call(session.heatmap, t0, t1, bins, view))


@router.get("/sessions/{session_id}/metrics")
def get_metrics(session_id: str, t1: float | None = Query(None, ge=0)) -> JSONResponse:
    return _json(_call(_session(session_id).metrics, t1))


# ---------------------------------------------------------------- WebSocket playback


class _Connection:
    """Playback clock and frame bookkeeping for one WebSocket. Nothing here is shared between connections."""

    def __init__(self, session: FactorySession, now: float) -> None:
        self.session = session
        self.started = now
        self.playing = False
        self.speed = 1.0
        self.base_t = 0.0
        self.base_wall = now
        self.cursor = 0.0
        self.seq = 0
        self.outstanding: set[int] = set()
        self.waiting = False
        self.last_frame_wall = -math.inf

    def clock_t(self, now: float) -> float:
        if not self.playing:
            return self.base_t
        return self.base_t + self.speed * (now - self.base_wall)

    def rebase(self, now: float, t: float | None = None) -> None:
        self.base_t = self.clock_t(now) if t is None else float(t)
        self.base_wall = now


async def _send(socket: WebSocket, lock: asyncio.Lock, payload: dict[str, Any]) -> None:
    async with lock:
        await socket.send_text(json.dumps(_clean(payload), allow_nan=False))


def _state(conn: _Connection, now: float, reason: str) -> dict[str, Any]:
    return {"type": "state", "playing": conn.playing, "speed": conn.speed, "t": conn.clock_t(now),
            "reason": reason}


async def _sender(socket: WebSocket, lock: asyncio.Lock, conn: _Connection) -> None:
    session = conn.session
    duration = session.duration_s
    while True:
        await asyncio.sleep(FRAME_PERIOD_S / 4)
        now = time.monotonic()
        if not conn.playing or len(conn.outstanding) >= MAX_UNACKED_FRAMES:
            continue
        if now - conn.last_frame_wall < FRAME_PERIOD_S:
            continue
        final = session.final_until_s()
        target = min(conn.clock_t(now), duration)
        if target > final and final < duration:
            # Playback cannot pass the processing frontier: stop the clock there and say so once.
            conn.rebase(now, t=final)
            target = final
            if not conn.waiting:
                conn.waiting = True
                await _send(socket, lock, _state(conn, now, "waiting for processing"))
        if target <= conn.cursor:
            if conn.cursor >= duration:
                conn.playing = False
                conn.rebase(now, t=duration)
                await _send(socket, lock, _state(conn, now, "end of session"))
            continue
        try:
            body = session.frame(conn.cursor, target)
        except NotReady:
            conn.rebase(now, t=conn.cursor)
            continue
        conn.seq += 1
        conn.outstanding.add(conn.seq)
        conn.waiting = False
        conn.last_frame_wall = now
        frame = {"type": "frame", "v": 1, "seq": conn.seq, "t0": conn.cursor, "t1": target,
                 "wall_ms": int((now - conn.started) * 1000), **body,
                 "processed_until_s": session.progress()[0], "playing": conn.playing, "speed": conn.speed}
        conn.cursor = target
        await _send(socket, lock, frame)
        if conn.cursor >= duration:
            conn.playing = False
            conn.rebase(now, t=duration)
            await _send(socket, lock, _state(conn, now, "end of session"))


async def _apply(message: dict[str, Any], conn: _Connection, socket: WebSocket, lock: asyncio.Lock) -> None:
    now = time.monotonic()
    duration = conn.session.duration_s
    kind = message.get("type")
    if kind == "ack":
        conn.outstanding.discard(int(message.get("seq", -1)))
        return
    if kind == "play":
        if conn.cursor >= duration:
            conn.rebase(now, t=0.0)
            conn.cursor = 0.0
        conn.rebase(now)
        conn.playing = True
        reason = "play"
    elif kind == "pause":
        conn.rebase(now)
        conn.playing = False
        reason = "pause"
    elif kind == "seek":
        t = min(max(float(message["t"]), 0.0), duration)
        conn.rebase(now, t=t)
        conn.cursor = t
        conn.waiting = False
        reason = "seek"
    elif kind == "speed":
        value = float(message["value"])
        if not SPEED_RANGE[0] <= value <= SPEED_RANGE[1]:
            raise ValueError(f"speed must be in [{SPEED_RANGE[0]}, {SPEED_RANGE[1]}]")
        conn.rebase(now)
        conn.speed = value
        reason = "speed"
    elif kind == "step":
        t = min(max(conn.clock_t(now) + float(message["dt"]), 0.0), duration)
        conn.rebase(now, t=t)
        conn.cursor = t
        conn.waiting = False
        reason = "step"
    else:
        raise ValueError(f"unknown message type {kind!r}")
    await _send(socket, lock, _state(conn, now, reason))


async def _reader(socket: WebSocket, lock: asyncio.Lock, conn: _Connection) -> None:
    while True:
        raw = await socket.receive_text()
        try:
            message = json.loads(raw)
            if not isinstance(message, dict):
                raise ValueError("message must be a JSON object")
            await _apply(message, conn, socket, lock)
        except (ValueError, KeyError, TypeError) as exc:
            await _send(socket, lock, {"type": "error", "message": str(exc)})


@router.websocket("/stream")
async def stream(socket: WebSocket, session: str = Query("")) -> None:
    await socket.accept()
    target = store.get(session) if session else None
    if target is None:
        await socket.send_text(json.dumps({"type": "error", "message": "no such session"}))
        await socket.close(code=4404)
        return
    lock = asyncio.Lock()
    conn = _Connection(target, time.monotonic())
    await _send(socket, lock, {"type": "hello", "v": 1, "session_id": target.session_id,
                               "duration_s": target.duration_s, "t": conn.clock_t(time.monotonic()),
                               "speed": conn.speed, "playing": conn.playing})
    tasks = [asyncio.create_task(_sender(socket, lock, conn)),
             asyncio.create_task(_reader(socket, lock, conn))]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if not task.cancelled() and task.exception() is not None and \
                    not isinstance(task.exception(), WebSocketDisconnect):
                await _send(socket, lock, {"type": "error", "message": str(task.exception())})
    except WebSocketDisconnect:
        pass
    finally:
        # No await here: a client that disconnects may cancel this handler at once, and the cancelled tasks
        # finish on their own (their exceptions are retrieved above or never raised).
        for task in tasks:
            task.cancel()
