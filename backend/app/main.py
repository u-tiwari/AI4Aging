"""FastAPI Application Entrypoint for the Unified AI4Aging Live System."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.config import settings
from app.db import init_db
from app.live_hub import live_hub
from app.ml.inference import inference_engine
from app.routers import ingest, results
from app.serial_manager import serial_manager

TEMPLATE_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    inference_engine.load_artifacts()
    live_hub.bind_loop(asyncio.get_running_loop())
    serial_manager.start()
    try:
        yield
    finally:
        serial_manager.stop()


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Live ESP32 (MPU6050 + MAX30102) Monitoring & Hybrid CfC-KAN Fall Prediction.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router)
app.include_router(results.router)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_live_dashboard() -> HTMLResponse:
    """Serve the simplified live monitoring & prediction dashboard."""
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    """Push real-time ESP32 sensor samples, connection checks, and CfC-KAN predictions."""
    await live_hub.register(ws)
    try:
        while True:
            # Keep socket alive; client may send ping or control messages
            await ws.receive_text()
    except WebSocketDisconnect:
        live_hub.unregister(ws)
    except Exception:
        live_hub.unregister(ws)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "version": settings.VERSION,
        "model_loaded": inference_engine.model_loaded_from_disk,
        "window_size": settings.WINDOW_SIZE,
        "window_stride": settings.WINDOW_STRIDE,
        "device": serial_manager.get_status(),
    }
