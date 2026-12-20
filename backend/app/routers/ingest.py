"""Hardware ingestion endpoints: HTTP packet/batch, CSV replay, and 50 Hz live scenario tester."""

import asyncio
import csv
import io
import json
import math
import time
from typing import Union
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.db import AlertRecord, PredictionRecord, RawPacketRecord, SessionLocal, get_db
from app.live_hub import live_hub
from app.ml.inference import inference_engine
from app.schemas import IngestBatchResponse, PredictionResponse, RawSensorBatch, RawSensorPacket
from app.serial_manager import serial_manager

router = APIRouter(prefix="/api/v1/ingest", tags=["Hardware Ingestion"])


def _persist_packet_and_prediction(
    db: Session,
    packet: RawSensorPacket,
    diagnostics: dict,
    pred: PredictionResponse | None,
    store_raw: bool = True,
) -> PredictionResponse | None:
    if store_raw:
        raw_rec = RawPacketRecord(
            device_id=packet.device_id,
            timestamp_ms=packet.timestamp_ms,
            ax_ms2=diagnostics["ax_ms2"],
            ay_ms2=diagnostics["ay_ms2"],
            az_ms2=diagnostics["az_ms2"],
            gx_rads=diagnostics["gx_rads"],
            gy_rads=diagnostics["gy_rads"],
            gz_rads=diagnostics["gz_rads"],
            temp_c=packet.temp_c,
            accel_dyn_norm=diagnostics["accel_dyn_norm"],
            linear_jerk=diagnostics["linear_jerk"],
            tilt_angle_deg=diagnostics["tilt_angle_deg"],
            hr_bpm=diagnostics["hr_bpm"] or 0.0,
            rmssd_ms=diagnostics["rmssd_ms"] or 0.0,
            spo2_pct=diagnostics["spo2_pct"] or 0.0,
            ppg_valid_mask=diagnostics["ppg_valid_mask"],
            sos_pressed=packet.sos_pressed,
        )
        db.add(raw_rec)

    if pred is not None:
        pred_rec = PredictionRecord(
            device_id=pred.device_id,
            timestamp_ms=pred.timestamp_ms,
            predicted_activity=pred.predicted_activity,
            activity_probs_json=json.dumps(pred.activity_probabilities),
            raw_fall_prob=pred.raw_fall_prob,
            ema_fall_prob=pred.ema_fall_prob,
            fall_risk_score=pred.fall_risk_score,
            risk_tier=pred.risk_tier,
            alert_triggered=pred.alert_triggered,
            alert_reason=pred.alert_reason,
            xai_summary=pred.xai_summary,
            top_attributions_json=json.dumps([a.model_dump() for a in pred.top_attributions]),
            inference_latency_ms=pred.inference_latency_ms,
        )
        db.add(pred_rec)
        db.flush()
        pred.id = pred_rec.id

        if pred.alert_triggered:
            alert_type = (
                "SOS_BUTTON"
                if packet.sos_pressed
                else ("FALL_DETECTED" if pred.predicted_activity == "Fall" else "HIGH_RISK")
            )
            severity = "CRITICAL" if alert_type in ("SOS_BUTTON", "FALL_DETECTED") else "WARNING"
            alert_rec = AlertRecord(
                device_id=pred.device_id,
                timestamp_ms=pred.timestamp_ms,
                alert_type=alert_type,
                severity=severity,
                message=pred.alert_reason or f"{alert_type} triggered",
                fall_risk_score=pred.fall_risk_score,
                xai_summary=pred.xai_summary,
            )
            db.add(alert_rec)

    return pred


def _publish_ws_frame(pkt: RawSensorPacket, diagnostics: dict, pred: PredictionResponse | None) -> None:
    sample_msg = {
        "t": pkt.timestamp_ms,
        "ax": round(diagnostics["ax_ms2"] / settings.GRAVITY_MS2, 3),
        "ay": round(diagnostics["ay_ms2"] / settings.GRAVITY_MS2, 3),
        "az": round(diagnostics["az_ms2"] / settings.GRAVITY_MS2, 3),
        "gx": round(math.degrees(diagnostics["gx_rads"]), 2),
        "gy": round(math.degrees(diagnostics["gy_rads"]), 2),
        "gz": round(math.degrees(diagnostics["gz_rads"]), 2),
        "accel_g": diagnostics["total_accel_g"],
        "accel_dyn": diagnostics["accel_dyn_norm"],
        "tilt": diagnostics["tilt_angle_deg"],
        "temp": diagnostics["temp_c"],
        "ppg_pulse": diagnostics["ppg_pulse"],
        "hr": diagnostics["hr_bpm"],
        "spo2": diagnostics["spo2_pct"],
        "rmssd": diagnostics["rmssd_ms"],
        "finger": diagnostics["finger_detected"],
    }
    alert_dict = None
    if pred is not None and pred.alert_triggered:
        alert_dict = {
            "id": pred.id or int(time.time() * 1000),
            "alert_type": "SOS_BUTTON" if pkt.sos_pressed else ("FALL_DETECTED" if pred.predicted_activity == "Fall" else "HIGH_RISK"),
            "severity": "CRITICAL" if (pkt.sos_pressed or pred.predicted_activity == "Fall") else "WARNING",
            "message": pred.alert_reason or "Alert triggered",
            "fall_risk_score": pred.fall_risk_score,
            "created_at": "",
        }

    live_hub.publish_from_any_thread(
        {
            "type": "telemetry",
            "status": serial_manager.get_status(),
            "sample": sample_msg,
            "prediction": pred.model_dump() if pred is not None else None,
            "alert": alert_dict,
        }
    )


@router.post("", response_model=IngestBatchResponse)
def ingest_hardware_payload(
    payload: Union[RawSensorBatch, RawSensorPacket],
    db: Session = Depends(get_db),
) -> IngestBatchResponse:
    """Primary HTTP endpoint: accepts a single RawSensorPacket or a RawSensorBatch."""
    if isinstance(payload, RawSensorPacket):
        packets = [payload]
        unit_mode = payload.unit_mode
        device_id = payload.device_id
    else:
        packets = payload.packets
        unit_mode = payload.unit_mode
        device_id = payload.device_id

    preds_count = 0
    latest_pred: PredictionResponse | None = None

    for idx, pkt in enumerate(packets):
        if not pkt.device_id:
            pkt.device_id = device_id
        diagnostics, pred = inference_engine.ingest_packet(pkt, unit_mode_override=unit_mode)
        store_raw = (len(packets) <= 50) or (idx % 2 == 0) or (pred is not None) or (diagnostics["ppg_valid_mask"] == 1)
        persisted = _persist_packet_and_prediction(db, pkt, diagnostics, pred, store_raw=store_raw)
        if persisted is not None:
            preds_count += 1
            latest_pred = persisted
        if idx == len(packets) - 1 or pred is not None or len(packets) <= 10:
            _publish_ws_frame(pkt, diagnostics, persisted)

    db.commit()
    state = inference_engine.get_device_state(device_id)
    return IngestBatchResponse(
        ingested_count=len(packets),
        buffer_fill=len(state.feature_buffer),
        window_size=settings.WINDOW_SIZE,
        predictions_generated=preds_count,
        latest_prediction=latest_pred,
    )


@router.post("/csv", response_model=IngestBatchResponse)
async def ingest_csv_file(
    file: UploadFile = File(...),
    device_id: str = "esp32_wrist_01",
    unit_mode: str = "g_deg",
    db: Session = Depends(get_db),
) -> IngestBatchResponse:
    content = (await file.read()).decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(content))
    packets: list[RawSensorPacket] = []
    base_ts = int(time.time() * 1000)

    for idx, row in enumerate(reader):
        ts = int(float(row.get("timestamp_ms", base_ts + idx * 20)))
        hr_str = row.get("hr_bpm", "")
        spo2_str = row.get("spo2_pct", "")
        packets.append(
            RawSensorPacket(
                device_id=row.get("device_id", device_id),
                timestamp_ms=ts,
                ax=float(row.get("ax", 0.0)),
                ay=float(row.get("ay", 0.0)),
                az=float(row.get("az", 1.0)),
                gx=float(row.get("gx", 0.0)),
                gy=float(row.get("gy", 0.0)),
                gz=float(row.get("gz", 0.0)),
                temp_c=float(row.get("temp_c", 34.5)),
                hr_bpm=float(hr_str) if hr_str not in ("", None, "None", "null") else None,
                spo2_pct=float(spo2_str) if spo2_str not in ("", None, "None", "null") else None,
                sos_pressed=str(row.get("sos_pressed", "false")).lower() in ("1", "true", "yes"),
                unit_mode=unit_mode,
            )
        )

    if not packets:
        raise HTTPException(status_code=400, detail="CSV contained no valid sensor rows.")

    batch = RawSensorBatch(device_id=device_id, unit_mode=unit_mode, packets=packets)
    return ingest_hardware_payload(batch, db=db)


def generate_scenario_packets(
    scenario: str, device_id: str = "esp32_wrist_01", start_ts_ms: int | None = None
) -> list[RawSensorPacket]:
    """Generate a realistic 50 Hz (100-sample, 2.0s) hardware stream."""
    rng = np.random.default_rng(int(time.time() * 1000) % 100000)
    if start_ts_ms is None:
        start_ts_ms = int(time.time() * 1000)

    packets: list[RawSensorPacket] = []
    g = settings.GRAVITY_MS2

    for i in range(settings.WINDOW_SIZE):
        t = i * settings.DEFAULT_DT_SEC
        ts = start_ts_ms + i * 20
        is_ppg_tick = (i % 25 == 0) or (i == settings.WINDOW_SIZE - 1)
        sos = False

        if scenario == "walking":
            ax = 2.2 * math.sin(2 * math.pi * 1.9 * t) + rng.normal(0, 0.20)
            ay = 1.6 * math.cos(2 * math.pi * 1.9 * t) + rng.normal(0, 0.20)
            az = 9.4 + 2.4 * math.sin(2 * math.pi * 3.8 * t) + rng.normal(0, 0.25)
            gx = 42.0 * math.cos(2 * math.pi * 1.9 * t)
            gy = 32.0 * math.sin(2 * math.pi * 1.9 * t)
            gz = 16.0 * math.sin(2 * math.pi * 1.9 * t)
            hr = 84.0 + rng.normal(0, 1.2) if is_ppg_tick else None
            spo2 = 98.0 if is_ppg_tick else None
            rr = 714.0 + rng.normal(0, 18.0) if is_ppg_tick else None

        elif scenario == "sitting":
            ax = 0.4 + rng.normal(0, 0.12)
            ay = 0.2 + rng.normal(0, 0.12)
            az = 9.78 + rng.normal(0, 0.15)
            gx, gy, gz = rng.normal(0, 2.5), rng.normal(0, 2.5), rng.normal(0, 2.0)
            hr = 72.0 + rng.normal(0, 1.0) if is_ppg_tick else None
            spo2 = 98.2 if is_ppg_tick else None
            rr = 833.0 + rng.normal(0, 22.0) if is_ppg_tick else None

        elif scenario == "wrist_wave":
            ax = 8.0 * math.sin(2 * math.pi * 4.5 * t) * math.exp(-((t - 0.9) ** 2) / 0.25)
            ay = 6.5 * math.cos(2 * math.pi * 4.5 * t) * math.exp(-((t - 0.9) ** 2) / 0.25)
            az = 9.4 + 1.8 * math.sin(2 * math.pi * 4.5 * t)
            gx = 150.0 * math.cos(2 * math.pi * 4.5 * t) * math.exp(-((t - 0.9) ** 2) / 0.25)
            gy = 120.0 * math.sin(2 * math.pi * 4.5 * t) * math.exp(-((t - 0.9) ** 2) / 0.25)
            gz = 35.0 * math.sin(2 * math.pi * 4.5 * t)
            hr = 78.0 + rng.normal(0, 1.0) if is_ppg_tick else None
            spo2 = 98.0 if is_ppg_tick else None
            rr = 770.0 + rng.normal(0, 20.0) if is_ppg_tick else None

        elif scenario == "pre_fall_sway":
            ax = 3.2 * math.sin(2 * math.pi * 1.4 * t) + rng.normal(0, 0.25)
            ay = 2.8 * math.cos(2 * math.pi * 1.1 * t) + rng.normal(0, 0.25)
            az = 8.2 + 1.5 * math.cos(2 * math.pi * 2.0 * t)
            gx = 45.0 * math.sin(2 * math.pi * 1.6 * t)
            gy = 38.0 * math.cos(2 * math.pi * 1.4 * t)
            gz = 20.0 * math.sin(2 * math.pi * 1.2 * t)
            hr = 114.0 + rng.normal(0, 1.5) if is_ppg_tick else None
            spo2 = 94.5 if is_ppg_tick else None
            rr = 526.0 + rng.normal(0, 4.0) if is_ppg_tick else None

        elif scenario == "acute_fall":
            if t < 0.45:
                ax, ay, az = 0.5 + rng.normal(0, 0.2), 0.4 + rng.normal(0, 0.2), g + rng.normal(0, 0.2)
                gx, gy, gz = 8.0, 5.0, 3.0
            elif t < 0.72:
                ax, ay, az = 2.0, 2.2, 2.0
                gx, gy, gz = 230.0, 190.0, 75.0
            elif t < 0.95:
                spike = 24.0 * math.exp(-((t - 0.80) ** 2) / 0.003)
                ax = 9.4 + spike + rng.normal(0, 0.7)
                ay = 2.5 + 0.4 * spike + rng.normal(0, 0.7)
                az = 1.2 + rng.normal(0, 0.5)
                gx, gy, gz = 210.0 * math.sin(20 * t), -170.0 * math.cos(18 * t), 80.0
            else:
                ax = 9.6 + rng.normal(0, 0.1)
                ay = 1.3 + rng.normal(0, 0.1)
                az = 0.9 + rng.normal(0, 0.1)
                gx, gy, gz = rng.normal(0, 1.2), rng.normal(0, 1.2), rng.normal(0, 1.0)
            hr = 120.0 if is_ppg_tick else None
            spo2 = 94.0 if is_ppg_tick else None
            rr = 500.0 + rng.normal(0, 3.0) if is_ppg_tick else None

        elif scenario == "sos_button":
            ax, ay, az = 0.3, 0.2, g
            gx, gy, gz = 0.0, 0.0, 0.0
            hr = 96.0 if is_ppg_tick else None
            spo2 = 96.5 if is_ppg_tick else None
            rr = 625.0 if is_ppg_tick else None
            sos = (i == settings.WINDOW_SIZE - 1)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown scenario '{scenario}'")

        packets.append(
            RawSensorPacket(
                device_id=device_id,
                timestamp_ms=ts,
                ax=round(float(ax), 4),
                ay=round(float(ay), 4),
                az=round(float(az), 4),
                gx=round(float(gx), 4),
                gy=round(float(gy), 4),
                gz=round(float(gz), 4),
                temp_c=35.0,
                hr_bpm=round(float(hr), 1) if hr is not None else None,
                spo2_pct=round(float(spo2), 1) if spo2 is not None else None,
                rr_interval_ms=round(float(rr), 1) if rr is not None else None,
                sos_pressed=sos,
                unit_mode="ms2_deg",
            )
        )

    return packets


async def _stream_packets_live(packets: list[RawSensorPacket]) -> None:
    """Stream scenario packets at 50 Hz (20 ms interval) so browser displays true live motion."""
    db = SessionLocal()
    try:
        for idx, pkt in enumerate(packets):
            diagnostics, pred = inference_engine.ingest_packet(pkt, unit_mode_override="ms2_deg")
            if pred is not None:
                _persist_packet_and_prediction(db, pkt, diagnostics, pred, store_raw=(idx % 2 == 0))
                db.commit()
            _publish_ws_frame(pkt, diagnostics, pred)
            await asyncio.sleep(settings.DEFAULT_DT_SEC)
    finally:
        db.close()


@router.post("/simulate/{scenario}", response_model=IngestBatchResponse)
async def simulate_hardware_scenario(
    scenario: str,
    background_tasks: BackgroundTasks,
    device_id: str = "esp32_wrist_01",
    live: bool = False,
    db: Session = Depends(get_db),
):
    """Stream a 50 Hz scenario (either live at 20 ms/sample for UI, or instant batch for API/tests)."""
    state = inference_engine.get_device_state(device_id)
    start_ts = (state.prev_timestamp_ms + 20) if state.prev_timestamp_ms else int(time.time() * 1000)
    packets = generate_scenario_packets(scenario=scenario, device_id=device_id, start_ts_ms=start_ts)
    if live:
        background_tasks.add_task(_stream_packets_live, packets)
        return IngestBatchResponse(
            ingested_count=len(packets),
            buffer_fill=len(state.feature_buffer),
            window_size=settings.WINDOW_SIZE,
            predictions_generated=0,
            latest_prediction=None,
        )
    batch = RawSensorBatch(device_id=device_id, unit_mode="ms2_deg", packets=packets)
    return ingest_hardware_payload(batch, db=db)
