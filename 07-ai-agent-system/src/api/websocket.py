"""WebSocket handler for real-time task progress streaming."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class ConnectionManager:
    """Manages active WebSocket connections, grouped by task_id."""

    def __init__(self) -> None:
        # task_id -> list of connected websockets
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, task_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        if task_id not in self._connections:
            self._connections[task_id] = []
        self._connections[task_id].append(websocket)
        logger.debug("ws_connected", task_id=task_id)

    def disconnect(self, task_id: str, websocket: WebSocket) -> None:
        if task_id in self._connections:
            try:
                self._connections[task_id].remove(websocket)
            except ValueError:
                pass
            if not self._connections[task_id]:
                del self._connections[task_id]
        logger.debug("ws_disconnected", task_id=task_id)

    async def broadcast(self, task_id: str, message: dict[str, Any]) -> None:
        """Send a JSON message to all clients watching the given task."""
        conns = self._connections.get(task_id, [])
        if not conns:
            return
        payload = json.dumps(message, default=str)
        dead: list[WebSocket] = []
        for ws in list(conns):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(task_id, ws)

    def make_progress_callback(self, task_id: str) -> Any:
        """Return a sync callback that schedules a broadcast on the event loop."""

        def callback(event: dict[str, Any]) -> None:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.ensure_future(self.broadcast(task_id, event))
            except Exception:
                pass

        return callback


# ── Global manager shared by the FastAPI app ─────────────────────────────────
ws_manager = ConnectionManager()


async def task_websocket_endpoint(websocket: WebSocket, task_id: str) -> None:
    """WebSocket endpoint handler for /ws/tasks/{task_id}."""
    await ws_manager.connect(task_id, websocket)
    try:
        # Keep connection alive until client disconnects
        while True:
            data = await websocket.receive_text()
            # Echo ping/pong for keep-alive
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect(task_id, websocket)
