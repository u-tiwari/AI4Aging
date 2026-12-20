"""Endpoints for device connection health, calibration, predictions, and alerts."""

import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.db import AlertRecord, PredictionRecord, get_db
from app.live_hub import live_hub
from app.ml.inference import inference_engine
from app.serial_manager import serial_manager
from app.visualization.plots import render_diagnostic_plot_png

router = APIRouter(prefix="/api/v1", tags=["Live Device & Predictions"])


class PortSelectRequest(BaseModel):
    port: Optional[str] = None


@router.get("/device/status")
def get_device_status():
    """Return ESP32 USB serial link, MPU6050, MAX30102, and sampling rate diagnostics."""
    return serial_manager.get_status()


@router.post("/device/port")
def select_serial_port(req: PortSelectRequest):
    """Select a specific COM port (or pass null for auto-detection)."""
    serial_manager.select_port(req.port)
    return serial_manager.get_status()


@router.post("/device/calibrate")
def calibrate_upright(device_id: str = "esp32_wrist_01", ambient_temp_c: Optional[float] = None):
    """Set the current MPU6050 posture as 0-degree upright reference and zero stationary biases."""
    inference_engine.calibrate_upright(device_id, ambient_temp_c=ambient_temp_c)
    status = serial_manager.get_status()
    live_hub.publish_from_any_thread({"type": "status", "status": status})
    return {"status": "calibrated", "device": status}


@router.post("/device/reset")
def reset_device_stream(device_id: str = "esp32_wrist_01"):
    """Clear sliding buffers and live telemetry history."""
    inference_engine.reset_device(device_id)
    live_hub.recent_samples.clear()
    live_hub.latest_prediction = None
    live_hub.recent_alerts.clear()
    status = serial_manager.get_status()
    live_hub.publish_from_any_thread({"type": "status", "status": status})
    return {"status": "reset", "device": status}


@router.get("/results/latest")
def get_latest_result(device_id: str = "esp32_wrist_01", db: Session = Depends(get_db)):
    if live_hub.latest_prediction:
        return live_hub.latest_prediction
    rec = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.device_id == device_id)
        .order_by(PredictionRecord.id.desc())
        .first()
    )
    if not rec:
        return {
            "device_id": device_id,
            "status": "waiting_for_packets",
            "model_loaded_from_disk": inference_engine.model_loaded_from_disk,
        }
    return rec.to_dict()


@router.get("/results/history")
def get_prediction_history(
    device_id: str = "esp32_wrist_01", limit: int = 30, db: Session = Depends(get_db)
):
    recs = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.device_id == device_id)
        .order_by(PredictionRecord.id.desc())
        .limit(limit)
        .all()
    )
    return [r.to_dict() for r in recs]


@router.get("/results/alerts")
def get_recent_alerts(
    device_id: str = "esp32_wrist_01", limit: int = 20, db: Session = Depends(get_db)
):
    recs = (
        db.query(AlertRecord)
        .filter(AlertRecord.device_id == device_id)
        .order_by(AlertRecord.id.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "device_id": r.device_id,
            "timestamp_ms": r.timestamp_ms,
            "created_at": r.created_at.isoformat() if r.created_at else "",
            "alert_type": r.alert_type,
            "severity": r.severity,
            "message": r.message,
            "fall_risk_score": r.fall_risk_score,
            "xai_summary": r.xai_summary,
        }
        for r in recs
    ]


@router.get("/results/metrics")
def get_benchmark_evaluation_metrics():
    if not settings.METRICS_REPORT_PATH.exists():
        return {"status": "not_trained_yet"}
    return json.loads(settings.METRICS_REPORT_PATH.read_text())


@router.get("/plot/latest.png")
def get_latest_diagnostic_plot(
    device_id: str = "esp32_wrist_01", db: Session = Depends(get_db)
) -> Response:
    png_bytes = render_diagnostic_plot_png(db=db, device_id=device_id)
    return Response(content=png_bytes, media_type="image/png")


@router.get("/plot/benchmark.png")
def get_benchmark_comparison_plot() -> Response:
    if not settings.TRAINING_PLOT_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark plot not generated yet.")
    return Response(content=settings.TRAINING_PLOT_PATH.read_bytes(), media_type="image/png")
