"""Auto-detecting USB Serial manager for ESP32 (MPU6050 + MAX30102).

Checks COM ports every 2 seconds, auto-connects to the ESP32, parses live 50 Hz
JSON lines (and falls back cleanly to legacy text blocks if older firmware is flashed),
runs real-time ML inference, and pushes frames immediately to `live_hub`.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from typing import Any, Optional

import serial
import serial.tools.list_ports

from app.config import settings
from app.db import AlertRecord, PredictionRecord, SessionLocal
from app.live_hub import live_hub
from app.ml.inference import inference_engine
from app.schemas import RawSensorPacket

ESP32_KEYWORDS = ("cp210", "silicon labs", "ch340", "ch341", "ftdi", "esp32", "jtag", "usb serial", "uart")
ACCEL_RE = re.compile(r"X:\s*([+-]?\d+(?:\.\d+)?)\s*\|\s*Y:\s*([+-]?\d+(?:\.\d+)?)\s*\|\s*Z:\s*([+-]?\d+(?:\.\d+)?)")
TEMP_RE = re.compile(r"Temperature:\s*([+-]?\d+(?:\.\d+)?)\s*C")


class SerialConnectionManager:
    """Background daemon managing ESP32 USB serial link & sensor health telemetry."""

    def __init__(self, device_id: str = "esp32_wrist_01") -> None:
        self.device_id = device_id
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self.preferred_port: Optional[str] = None
        self.active_port: Optional[str] = None
        self.esp32_connected: bool = False
        self.mpu_ok: bool = False
        self.max_ok: bool = False
        self.finger_detected: bool = False
        self.sample_rate_hz: float = 0.0
        self.packets_received: int = 0
        self.last_packet_monotonic: float = 0.0
        self.last_red: Optional[float] = None
        self.last_ir: Optional[float] = None
        self.ppg_packets: int = 0
        self.last_error: Optional[str] = None
        self.firmware_format: str = "none"

        # Optional legacy block accumulator
        self._legacy_lines: list[str] = []
        self._rate_window_start: float = time.monotonic()
        self._rate_window_count: int = 0
        self._last_alert_persist_time: float = 0.0
        self._db_queue: queue.Queue = queue.Queue(maxsize=64)
        self._db_thread: Optional[threading.Thread] = None
        self._infer_thread: Optional[threading.Thread] = None

    def list_ports(self) -> list[dict[str, str]]:
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append(
                {
                    "port": p.device,
                    "description": p.description or p.device,
                    "manufacturer": p.manufacturer or "",
                }
            )
        return ports

    def select_port(self, port: Optional[str]) -> None:
        with self._lock:
            self.preferred_port = port if port else None
            # Force reconnect on next loop if port changed
            if self.active_port != self.preferred_port:
                self.active_port = None

    def _pick_port(self) -> Optional[str]:
        ports = list(serial.tools.list_ports.comports())
        if not ports:
            return None
        with self._lock:
            pref = self.preferred_port
        if pref:
            for p in ports:
                if p.device.upper() == pref.upper():
                    return p.device
            return None
        for p in ports:
            desc = f"{p.description} {p.manufacturer or ''}".lower()
            if any(k in desc for k in ESP32_KEYWORDS):
                return p.device
        return ports[0].device

    def get_status(self) -> dict[str, Any]:
        now = time.monotonic()
        age_ms = int((now - self.last_packet_monotonic) * 1000) if self.last_packet_monotonic > 0 else None
        streaming_fresh = self.esp32_connected and age_ms is not None and age_ms < 2500
        if not streaming_fresh and self.esp32_connected:
            # Port open, but stream stalled
            hz = 0.0
        else:
            hz = round(self.sample_rate_hz, 1)

        state = inference_engine.get_device_state(self.device_id)
        return {
            "device_id": self.device_id,
            "esp32_connected": self.esp32_connected,
            "streaming": streaming_fresh,
            "port": self.active_port,
            "preferred_port": self.preferred_port,
            "available_ports": self.list_ports(),
            "mpu_ok": bool(self.mpu_ok and streaming_fresh),
            "max_ok": bool(self.max_ok and streaming_fresh),
            "finger_detected": bool(self.finger_detected and streaming_fresh),
            "last_red": self.last_red if streaming_fresh else None,
            "last_ir": self.last_ir if streaming_fresh else None,
            "ppg_packets": self.ppg_packets,
            "sample_rate_hz": hz,
            "packets_received": self.packets_received,
            "last_packet_age_ms": age_ms,
            "buffer_fill": len(state.feature_buffer),
            "window_size": settings.WINDOW_SIZE,
            "calibrated_upright": state.madgwick.is_calibrated,
            "firmware_format": self.firmware_format,
            "error": self.last_error,
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._db_thread = threading.Thread(target=self._db_worker, name="esp32-db-writer", daemon=True)
        self._db_thread.start()
        self._infer_thread = threading.Thread(target=self._infer_worker, name="esp32-infer-worker", daemon=True)
        self._infer_thread.start()
        self._thread = threading.Thread(target=self._run_loop, name="esp32-serial-mgr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=1.0)
        if self._db_thread is not None:
            self._db_thread.join(timeout=1.0)

    def _infer_worker(self) -> None:
        """Run CfC-KAN inference asynchronously every 100ms so serial RX never lags."""
        while not self._stop_event.is_set():
            self._stop_event.wait(0.10)
            if self._stop_event.is_set() or not self.esp32_connected or not self.mpu_ok:
                continue
            try:
                pred = inference_engine.run_latest_inference_if_ready(self.device_id)
                if pred is None:
                    continue
                now = time.monotonic()
                alert_dict = None
                if pred.alert_triggered and (now - self._last_alert_persist_time >= 2.5):
                    self._last_alert_persist_time = now
                    alert_type = "FALL_DETECTED" if pred.predicted_activity == "Fall" else "HIGH_RISK"
                    severity = "CRITICAL" if alert_type == "FALL_DETECTED" else "WARNING"
                    alert_dict = {
                        "id": int(time.time() * 1000),
                        "alert_type": alert_type,
                        "severity": severity,
                        "message": pred.alert_reason or alert_type,
                        "fall_risk_score": pred.fall_risk_score,
                        "created_at": "",
                    }
                    try:
                        self._db_queue.put_nowait((False, pred))
                    except queue.Full:
                        pass
                live_hub.publish_from_any_thread(
                    {
                        "type": "telemetry",
                        "status": self.get_status(),
                        "sample": None,
                        "prediction": pred.model_dump(),
                        "alert": alert_dict,
                    }
                )
            except Exception:
                pass

    def _db_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                sos_pressed, pred = self._db_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._persist_prediction_and_alert_sync(sos_pressed, pred)
            except Exception:
                pass

    def _parse_line(self, line: str) -> Optional[RawSensorPacket]:
        s = line.strip()
        if not s:
            return None

        # Preferred 50 Hz JSON format from upgraded firmware
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                return None
            if "ax" not in obj or "ay" not in obj or "az" not in obj:
                return None
            self.firmware_format = "json_50hz"
            ts_ms = int(time.time() * 1000)
            return RawSensorPacket(
                device_id=self.device_id,
                timestamp_ms=ts_ms,
                ax=float(obj["ax"]),
                ay=float(obj["ay"]),
                az=float(obj["az"]),
                gx=float(obj.get("gx", 0.0)),
                gy=float(obj.get("gy", 0.0)),
                gz=float(obj.get("gz", 0.0)),
                temp_c=float(obj.get("temp", 34.5)),
                red=float(obj["red"]) if obj.get("ppg", 1) and obj.get("red") is not None else None,
                ir=float(obj["ir"]) if obj.get("ppg", 1) and obj.get("ir") is not None else None,
                sos_pressed=bool(obj.get("sos", False)),
                mpu_ok=bool(obj.get("mpu", 1)),
                max_ok=bool(obj.get("max", 1)),
                unit_mode="g_deg",
            )

        # Fallback: parse legacy multi-line '--- ... ---' serial output
        if s.startswith("--------"):
            lines = self._legacy_lines
            self._legacy_lines = []
            if not lines:
                return None
            return self._parse_legacy_block(lines)
        self._legacy_lines.append(s)
        if len(self._legacy_lines) > 30:
            self._legacy_lines.clear()
        return None

    def _parse_legacy_block(self, lines: list[str]) -> Optional[RawSensorPacket]:
        section = None
        ax = ay = az = None
        gx = gy = gz = 0.0
        temp_c = 34.5
        mpu_ok = True
        max_ok = False
        red = ir = None
        for line in lines:
            if line.startswith("MPU6050 ACCEL"):
                section = "accel"
            elif line.startswith("MPU6050 GYRO"):
                section = "gyro"
            elif line.startswith("MPU6050 read error"):
                mpu_ok = False
            elif line.startswith("Temperature:"):
                m = TEMP_RE.search(line)
                if m:
                    temp_c = float(m.group(1))
            elif line.startswith("RED:"):
                max_ok = True
                m = re.search(r"RED:\s*(\d+)\s*\|\s*IR:\s*(\d+)", line)
                if m:
                    red, ir = float(m.group(1)), float(m.group(2))
            elif "Waiting for new sample" in line:
                max_ok = True
            else:
                m = ACCEL_RE.search(line)
                if m:
                    x, y, z = float(m.group(1)), float(m.group(2)), float(m.group(3))
                    if section == "accel":
                        ax, ay, az = x, y, z
                    elif section == "gyro":
                        gx, gy, gz = x, y, z
        if ax is None or ay is None or az is None:
            return None
        self.firmware_format = "legacy_text"
        return RawSensorPacket(
            device_id=self.device_id,
            timestamp_ms=int(time.time() * 1000),
            ax=ax,
            ay=ay,
            az=az,
            gx=gx,
            gy=gy,
            gz=gz,
            temp_c=temp_c,
            red=red,
            ir=ir,
            mpu_ok=mpu_ok,
            max_ok=max_ok,
            unit_mode="g_deg",
        )

    def _handle_packet(self, pkt: RawSensorPacket) -> None:
        now = time.monotonic()
        self.packets_received += 1
        self._rate_window_count += 1
        elapsed = now - self._rate_window_start
        if elapsed >= 1.0:
            self.sample_rate_hz = self._rate_window_count / elapsed
            self._rate_window_count = 0
            self._rate_window_start = now

        self.last_packet_monotonic = now
        was_mpu_ok = self.mpu_ok
        self.mpu_ok = pkt.mpu_ok
        self.max_ok = pkt.max_ok
        if pkt.red is not None and pkt.ir is not None:
            self.last_red = pkt.red
            self.last_ir = pkt.ir
            self.ppg_packets += 1
        elif not pkt.max_ok:
            self.last_red = None
            self.last_ir = None

        if not pkt.mpu_ok:
            if was_mpu_ok:
                inference_engine.reset_device(self.device_id)
                live_hub.recent_samples.clear()
            live_hub.latest_prediction = None
            state = inference_engine.get_device_state(self.device_id)
            with state.lock:
                ppg_diag = state.process_ppg_only(pkt)
            self.finger_detected = bool(ppg_diag["finger_detected"])
            sample_msg = None
            if pkt.max_ok:
                sample_msg = {
                    "t": pkt.timestamp_ms,
                    "ax": None,
                    "ay": None,
                    "az": None,
                    "gx": None,
                    "gy": None,
                    "gz": None,
                    "accel_g": None,
                    "accel_dyn": None,
                    "tilt": None,
                    "temp": None,
                    "ppg_pulse": ppg_diag["ppg_pulse"],
                    "hr": ppg_diag["hr_bpm"],
                    "spo2": ppg_diag["spo2_pct"],
                    "rmssd": ppg_diag["rmssd_ms"],
                    "finger": ppg_diag["finger_detected"],
                }
            live_hub.publish_from_any_thread(
                {
                    "type": "telemetry",
                    "status": self.get_status(),
                    "sample": sample_msg,
                    "prediction": None,
                    "alert": None,
                }
            )
            return

        diagnostics = inference_engine.ingest_packet_fast(pkt, unit_mode_override="g_deg")
        self.finger_detected = bool(diagnostics["finger_detected"])

        g = settings.GRAVITY_MS2
        sample_msg = {
            "t": pkt.timestamp_ms,
            "ax": round(diagnostics["ax_ms2"] / g, 3),
            "ay": round(diagnostics["ay_ms2"] / g, 3),
            "az": round(diagnostics["az_ms2"] / g, 3),
            "gx": round(pkt.gx, 2),
            "gy": round(pkt.gy, 2),
            "gz": round(pkt.gz, 2),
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

        live_hub.publish_from_any_thread(
            {
                "type": "telemetry",
                "status": self.get_status(),
                "sample": sample_msg,
                "prediction": None,
                "alert": None,
            }
        )

    def _persist_prediction_and_alert_sync(self, sos_pressed: bool, pred) -> None:
        db = SessionLocal()
        try:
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
            alert_type = (
                "SOS_BUTTON"
                if sos_pressed
                else ("FALL_DETECTED" if pred.predicted_activity == "Fall" else "HIGH_RISK")
            )
            severity = "CRITICAL" if alert_type in ("SOS_BUTTON", "FALL_DETECTED") else "WARNING"
            alert_rec = AlertRecord(
                device_id=pred.device_id,
                timestamp_ms=pred.timestamp_ms,
                alert_type=alert_type,
                severity=severity,
                message=pred.alert_reason or alert_type,
                fall_risk_score=pred.fall_risk_score,
                xai_summary=pred.xai_summary,
            )
            db.add(alert_rec)
            db.commit()
        finally:
            db.close()

    def _run_loop(self) -> None:
        last_status_push = 0.0
        while not self._stop_event.is_set():
            port = self._pick_port()
            if not port:
                self.esp32_connected = False
                self.active_port = None
                self.mpu_ok = False
                self.max_ok = False
                self.finger_detected = False
                self.sample_rate_hz = 0.0
                self.last_error = "No ESP32 USB serial port detected"
                inference_engine.reset_device(self.device_id)
                live_hub.latest_prediction = None
                live_hub.recent_samples.clear()
                now = time.monotonic()
                if now - last_status_push >= settings.SERIAL_POLL_SEC:
                    last_status_push = now
                    live_hub.publish_from_any_thread({"type": "status", "status": self.get_status()})
                self._stop_event.wait(settings.SERIAL_POLL_SEC)
                continue

            try:
                with serial.Serial(port, baudrate=settings.SERIAL_BAUD, timeout=0.25) as ser:
                    ser.reset_input_buffer()
                    self.esp32_connected = True
                    self.active_port = port
                    self.last_error = None
                    self._rate_window_start = time.monotonic()
                    self._rate_window_count = 0
                    live_hub.publish_from_any_thread({"type": "status", "status": self.get_status()})

                    while not self._stop_event.is_set():
                        # Break if user changed preferred port
                        with self._lock:
                            if self.preferred_port and self.preferred_port.upper() != port.upper():
                                break

                        # Never allow OS serial RX buffer to build a multi-second backlog
                        if ser.in_waiting > 2048:
                            ser.reset_input_buffer()

                        raw = ser.readline()
                        if raw:
                            line = raw.decode("utf-8", errors="replace")
                            pkt = self._parse_line(line)
                            if pkt is not None:
                                self._handle_packet(pkt)

                        now = time.monotonic()
                        if now - last_status_push >= settings.SERIAL_POLL_SEC:
                            last_status_push = now
                            live_hub.publish_from_any_thread({"type": "status", "status": self.get_status()})
            except serial.SerialException as exc:
                self.esp32_connected = False
                self.active_port = None
                self.mpu_ok = False
                self.max_ok = False
                self.finger_detected = False
                self.sample_rate_hz = 0.0
                self.last_error = f"Serial connection error on {port}: {exc}"
                inference_engine.reset_device(self.device_id)
                live_hub.latest_prediction = None
                live_hub.recent_samples.clear()
                live_hub.publish_from_any_thread({"type": "status", "status": self.get_status()})
                self._stop_event.wait(settings.SERIAL_POLL_SEC)
            except Exception as exc:
                self.last_error = str(exc)
                self._stop_event.wait(settings.SERIAL_POLL_SEC)


serial_manager = SerialConnectionManager()
