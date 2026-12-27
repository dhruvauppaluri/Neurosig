"""Brain Factory dashboard backend: generated sessions, chunked processing, REST and WebSocket playback.

The Python factory is the source of truth. ``api.router`` is mounted by ``viz.sim.server``.
"""

from __future__ import annotations

from viz.factory.api import router
from viz.factory.session import FactorySession, SessionStore

__all__ = ["router", "FactorySession", "SessionStore"]
