"""Multi-rate asynchronous feature extraction (14 channels + delta_t) for AI4Aging."""

from collections import deque
import json
import math
from pathlib import Path
import threading
from typing import Optional
import numpy as np

from app.config import settings
from app.preprocessing.madgwick import MadgwickIMUFilter
from app.preprocessing.ppg import Max30102Processor
from app.schemas import RawSensorPacket


def convert_raw_imu_to_si(
    ax: float,
    ay: float,
    az: float,
    gx: float,
    gy: float,
    gz: float,
    unit_mode: str = settings.DEFAULT_UNIT_MODE,
) -> tuple[float, float, float, float, float, float]:
    """Convert incoming IMU measurements into (ax_ms2, ay_ms2, az_ms2, gx_rads, gy_rads, gz_rads)."""
    mode = (unit_mode or settings.DEFAULT_UNIT_MODE).lower()
    deg2rad = math.pi / 180.0

    if mode == "lsb_2g":
        scale_a = settings.GRAVITY_MS2 / settings.MPU6050_ACCEL_LSB_2G
        scale_g = deg2rad / settings.MPU6050_GYRO_LSB_250DPS
        return ax * scale_a, ay * scale_a, az * scale_a, gx * scale_g, gy * scale_g, gz * scale_g
    if mode == "g_deg":
        scale_a = settings.GRAVITY_MS2
        return ax * scale_a, ay * scale_a, az * scale_a, gx * deg2rad, gy * deg2rad, gz * deg2rad
    if mode == "ms2_rad":
        return float(ax), float(ay), float(az), float(gx), float(gy), float(gz)
    # "ms2_deg"
    return float(ax), float(ay), float(az), gx * deg2rad, gy * deg2rad, gz * deg2rad


class DeviceStreamPreprocessor:
    """Stateful per-device preprocessor tracking Madgwick quaternion, jerk, and MAX30102 PPG/HRV."""

    def __init__(self, device_id: str):
        self.device_id = device_id
        self.lock = threading.Lock()
        self.madgwick = MadgwickIMUFilter(beta=settings.MADGWICK_BETA)
        self.ppg = Max30102Processor()
        self.prev_timestamp_ms: Optional[int] = None
        self.prev_a_dyn: Optional[np.ndarray] = None
        self.prev_a_dyn_smooth: Optional[np.ndarray] = None
        self.temp_offset_c: float = 0.0
        self.last_raw_temp_c: Optional[float] = None

        # Physiological state
        self.last_hr_bpm: float = 74.0
        self.last_spo2_pct: float = 97.5
        self.last_rmssd_ms: float = 32.0
        self.has_live_hr: bool = False
        self.has_live_spo2: bool = False
        self.has_live_rmssd: bool = False
        self.finger_detected: bool = False
        self.last_ppg_pulse: float = 0.0
        self.rr_buffer_ms: deque[tuple[int, float]] = deque(maxlen=32)

        # Sliding window buffer of (x_t[14], dt_t, timestamp_ms)
        self.feature_buffer: deque[np.ndarray] = deque(maxlen=settings.WINDOW_SIZE)
        self.dt_buffer: deque[float] = deque(maxlen=settings.WINDOW_SIZE)
        self.ts_buffer: deque[int] = deque(maxlen=settings.WINDOW_SIZE)
        self.steps_since_last_inference: int = 0

        # Exponential Moving Average (EMA) state
        self.ema_fall_prob: Optional[float] = None

    def calibrate_upright(self, ambient_temp_c: Optional[float] = None) -> None:
        self.madgwick.calibrate_upright()
        if ambient_temp_c is not None and self.last_raw_temp_c is not None:
            self.temp_offset_c = self.last_raw_temp_c - float(ambient_temp_c)

    def _update_hrv_rmssd(self, timestamp_ms: int, hr_bpm: float, rr_interval_ms: Optional[float]) -> float:
        """Compute rolling ultra-short-term RMSSD (ms) over a 10-second physiological window."""
        hr_clamped = float(np.clip(hr_bpm, 35.0, 220.0))
        rr_ms = float(rr_interval_ms) if rr_interval_ms is not None and rr_interval_ms > 250.0 else (60000.0 / hr_clamped)
        self.rr_buffer_ms.append((timestamp_ms, rr_ms))

        cutoff_ms = timestamp_ms - int(settings.HRV_ROLLING_SEC * 1500)
        while len(self.rr_buffer_ms) > 2 and self.rr_buffer_ms[0][0] < cutoff_ms:
            self.rr_buffer_ms.popleft()

        if len(self.rr_buffer_ms) >= 2:
            rr_vals = np.array([item[1] for item in self.rr_buffer_ms], dtype=np.float64)
            diffs = np.diff(rr_vals)
            # Ignore abrupt step transitions (>180ms) from activity/state switches
            valid_diffs = diffs[np.abs(diffs) < 180.0]
            if len(valid_diffs) == 0:
                valid_diffs = diffs[-1:]
            rmssd = float(np.sqrt(np.mean(valid_diffs * valid_diffs)))
            if rmssd < 1.0:
                rmssd = max(8.0, 42.0 - 0.32 * max(0.0, hr_clamped - 70.0))
            self.last_rmssd_ms = float(np.clip(rmssd, 4.0, 120.0))
        return self.last_rmssd_ms

    def _update_ppg_state(self, packet: RawSensorPacket) -> float:
        """Update MAX30102/MAX30100 PPG, HR, SpO2, and HRV state; returns ppg_valid_mask."""
        ppg_valid_mask = 0.0
        hr_in = packet.hr_bpm
        spo2_in = packet.spo2_pct
        rr_in = packet.rr_interval_ms

        if not packet.max_ok:
            self.ppg.reset()
            self.finger_detected = False
            self.last_ppg_pulse = 0.0
            self.has_live_hr = False
            self.has_live_spo2 = False
            self.has_live_rmssd = False
        elif packet.red is not None and packet.ir is not None:
            est = self.ppg.update(packet.timestamp_ms, packet.red, packet.ir)
            self.finger_detected = est.finger_detected
            self.last_ppg_pulse = est.ppg_pulse
            if not est.finger_detected:
                self.has_live_hr = False
                self.has_live_spo2 = False
                self.has_live_rmssd = False
            else:
                if est.hr_bpm is not None:
                    hr_in = est.hr_bpm
                    rr_in = est.rr_ms
                    self.has_live_hr = True
                if est.spo2_pct is not None:
                    spo2_in = est.spo2_pct
                    self.has_live_spo2 = True
        elif hr_in is not None:
            self.finger_detected = True
            self.has_live_hr = True
            if spo2_in is not None:
                self.has_live_spo2 = True

        if hr_in is not None and not math.isnan(hr_in):
            self.last_hr_bpm = float(np.clip(hr_in, 35.0, 220.0))
            self._update_hrv_rmssd(packet.timestamp_ms, self.last_hr_bpm, rr_in)
            if len(self.rr_buffer_ms) >= 2:
                self.has_live_rmssd = True
            ppg_valid_mask = 1.0
        if spo2_in is not None and not math.isnan(spo2_in):
            self.last_spo2_pct = float(np.clip(spo2_in, 70.0, 100.0))
            ppg_valid_mask = 1.0
        return ppg_valid_mask

    def process_ppg_only(self, packet: RawSensorPacket) -> dict:
        """Update PPG vitals without polluting IMU sliding window when MPU6050 is offline."""
        ppg_valid_mask = self._update_ppg_state(packet)
        return {
            "hr_bpm": round(self.last_hr_bpm, 1) if (self.finger_detected and self.has_live_hr) else None,
            "rmssd_ms": round(self.last_rmssd_ms, 1) if (self.finger_detected and self.has_live_rmssd) else None,
            "spo2_pct": round(self.last_spo2_pct, 1) if (self.finger_detected and self.has_live_spo2) else None,
            "finger_detected": self.finger_detected,
            "ppg_pulse": self.last_ppg_pulse,
            "ppg_valid_mask": int(ppg_valid_mask),
        }

    def process_packet(
        self, packet: RawSensorPacket, unit_mode_override: Optional[str] = None
    ) -> tuple[np.ndarray, float, dict]:
        """Process a single RawSensorPacket into (x_t[14], dt_t, diagnostics_dict)."""
        mode = packet.unit_mode or unit_mode_override or settings.DEFAULT_UNIT_MODE
        ax_ms2, ay_ms2, az_ms2, gx_rads, gy_rads, gz_rads = convert_raw_imu_to_si(
            packet.ax, packet.ay, packet.az, packet.gx, packet.gy, packet.gz, mode
        )

        if self.prev_timestamp_ms is None:
            dt = settings.DEFAULT_DT_SEC
        else:
            delta_ms = packet.timestamp_ms - self.prev_timestamp_ms
            dt = float(np.clip(delta_ms / 1000.0, 0.004, 0.25)) if delta_ms > 0 else settings.DEFAULT_DT_SEC
        self.prev_timestamp_ms = packet.timestamp_ms

        # 1. Gravity decoupling & calibrated relative posture tilt
        a_dyn, _g_vec, tilt_deg = self.madgwick.update(
            ax_ms2, ay_ms2, az_ms2, gx_rads, gy_rads, gz_rads, dt
        )

        # 2. L2 Kinematic norms & smoothed linear jerk invariant
        accel_dyn_norm = float(np.linalg.norm(a_dyn))
        gyro_norm = float(math.sqrt(gx_rads * gx_rads + gy_rads * gy_rads + gz_rads * gz_rads))

        if self.prev_a_dyn_smooth is None:
            a_dyn_smooth = a_dyn.copy()
            linear_jerk = 0.0
        else:
            a_dyn_smooth = 0.40 * a_dyn + 0.60 * self.prev_a_dyn_smooth
            linear_jerk = float(
                np.clip(
                    np.linalg.norm((a_dyn_smooth - self.prev_a_dyn_smooth) / max(dt, 0.01)),
                    0.0,
                    600.0,
                )
            )
        self.prev_a_dyn = a_dyn.copy()
        self.prev_a_dyn_smooth = a_dyn_smooth

        self.last_raw_temp_c = float(packet.temp_c)
        calibrated_temp_c = float(packet.temp_c) - self.temp_offset_c

        # 3. Real MAX30102 PPG processing (raw RED/IR or precomputed HR/SpO2)
        ppg_valid_mask = self._update_ppg_state(packet)

        x_t = np.array(
            [
                a_dyn[0],
                a_dyn[1],
                a_dyn[2],
                gx_rads,
                gy_rads,
                gz_rads,
                accel_dyn_norm,
                gyro_norm,
                linear_jerk,
                tilt_deg,
                self.last_hr_bpm,
                self.last_rmssd_ms,
                self.last_spo2_pct,
                ppg_valid_mask,
            ],
            dtype=np.float32,
        )

        self.feature_buffer.append(x_t)
        self.dt_buffer.append(float(dt))
        self.ts_buffer.append(packet.timestamp_ms)
        self.steps_since_last_inference += 1

        ax_cal = ax_ms2 - float(self.madgwick.accel_bias[0])
        ay_cal = ay_ms2 - float(self.madgwick.accel_bias[1])
        az_cal = az_ms2 - float(self.madgwick.accel_bias[2])
        total_accel_g = math.sqrt(ax_cal * ax_cal + ay_cal * ay_cal + az_cal * az_cal) / settings.GRAVITY_MS2
        diagnostics = {
            "ax_ms2": ax_cal,
            "ay_ms2": ay_cal,
            "az_ms2": az_cal,
            "gx_rads": gx_rads,
            "gy_rads": gy_rads,
            "gz_rads": gz_rads,
            "total_accel_g": round(total_accel_g, 3),
            "accel_dyn_norm": round(accel_dyn_norm, 3),
            "gyro_norm": round(gyro_norm, 3),
            "linear_jerk": round(linear_jerk, 2),
            "tilt_angle_deg": round(tilt_deg, 1),
            "temp_c": round(calibrated_temp_c, 1),
            "hr_bpm": round(self.last_hr_bpm, 1) if (self.finger_detected and self.has_live_hr) else None,
            "rmssd_ms": round(self.last_rmssd_ms, 1) if (self.finger_detected and self.has_live_rmssd) else None,
            "spo2_pct": round(self.last_spo2_pct, 1) if (self.finger_detected and self.has_live_spo2) else None,
            "finger_detected": self.finger_detected,
            "ppg_pulse": self.last_ppg_pulse,
            "ppg_valid_mask": int(ppg_valid_mask),
        }
        return x_t, float(dt), diagnostics

    def ready_for_inference(self, force: bool = False) -> bool:
        # Allow quick warmup after 30 samples (~0.6s @ 50Hz) and full sliding window up to WINDOW_SIZE
        if len(self.feature_buffer) < 30:
            return False
        if force or self.steps_since_last_inference >= settings.WINDOW_STRIDE:
            return True
        return False

    def get_current_window(self) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (window_x[WINDOW_SIZE, 14], window_dt[WINDOW_SIZE], latest_timestamp_ms)."""
        self.steps_since_last_inference = 0
        x_win = np.stack(list(self.feature_buffer), axis=0).astype(np.float32)
        dt_win = np.array(list(self.dt_buffer), dtype=np.float32)
        if x_win.shape[0] < settings.WINDOW_SIZE:
            pad_len = settings.WINDOW_SIZE - x_win.shape[0]
            x_win = np.pad(x_win, ((pad_len, 0), (0, 0)), mode="edge")
            dt_win = np.pad(dt_win, (pad_len, 0), mode="edge")
        latest_ts = int(self.ts_buffer[-1])
        return x_win, dt_win, latest_ts


class FeatureStandardScaler:
    """Standardizes continuous channels [0..12] while leaving binary mask channel [13] untouched."""

    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
        if mean is not None and std is not None:
            self.mean = np.asarray(mean, dtype=np.float32)
            self.std = np.asarray(std, dtype=np.float32)
        else:
            self.mean = np.array(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.4, 8.0, 25.0, 78.0, 28.0, 97.0, 0.0],
                dtype=np.float32,
            )
            self.std = np.array(
                [3.0, 3.0, 3.0, 1.2, 1.2, 1.2, 3.0, 1.2, 20.0, 30.0, 14.0, 14.0, 1.8, 1.0],
                dtype=np.float32,
            )

    def fit(self, windows_x: np.ndarray) -> "FeatureStandardScaler":
        flat = windows_x.reshape(-1, windows_x.shape[-1]).astype(np.float64)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-4, 1.0, std)
        mean[13] = 0.0
        std[13] = 1.0
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.mean) / (self.std + 1e-6)
        out[..., 13] = x[..., 13]
        return np.clip(out, -8.0, 8.0).astype(np.float32)

    def save(self, path: Path = settings.SCALER_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"mean": self.mean.tolist(), "std": self.std.tolist()}
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: Path = settings.SCALER_PATH) -> "FeatureStandardScaler":
        if path.exists():
            data = json.loads(path.read_text())
            return cls(mean=np.array(data["mean"]), std=np.array(data["std"]))
        return cls()
