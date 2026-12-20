"""Thread-safe WebSocket broadcast hub for zero-lag live telemetry and predictions."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any
from fastapi import WebSocket


class LiveBroadcastHub:
    """Manages active WebSocket clients and recent live telemetry ring buffer."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.recent_samples: deque[dict[str, Any]] = deque(maxlen=150)  # 3s @ 50Hz
        self.latest_prediction: dict[str, Any] | None = None
        self.latest_status: dict[str, Any] = {}
        self.recent_alerts: deque[dict[str, Any]] = deque(maxlen=25)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    async def register(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)
        # Send immediate snapshot so UI populates instantaneously on load
        await ws.send_json(
            {
                "type": "snapshot",
                "status": self.latest_status,
                "samples": list(self.recent_samples),
                "prediction": self.latest_prediction,
                "alerts": list(self.recent_alerts),
            }
        )

    def unregister(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def _broadcast_coro(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def publish_from_any_thread(self, message: dict[str, Any]) -> None:
        """Broadcast JSON message safely from either the serial thread or async FastAPI handlers."""
        mtype = message.get("type")
        if mtype == "telemetry":
            sample = message.get("sample")
            if sample is not None:
                self.recent_samples.append(sample)
            if message.get("prediction") is not None:
                self.latest_prediction = message["prediction"]
            if message.get("alert") is not None:
                self.recent_alerts.appendleft(message["alert"])
            if message.get("status") is not None:
                self.latest_status = message["status"]
        elif mtype == "status":
            self.latest_status = message.get("status", {})

        if self.loop is None or not self.clients:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is self.loop:
            asyncio.create_task(self._broadcast_coro(message))
        else:
            asyncio.run_coroutine_threadsafe(self._broadcast_coro(message), self.loop)


live_hub = LiveBroadcastHub()
