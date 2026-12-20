"""Configuration settings for the unified AI4Aging Backend."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    PROJECT_NAME: str = "AI4Aging — Live Elderly Monitoring & Fall Detection"
    VERSION: str = "2.0.0"

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'ai4aging.db'}"
    )

    # Sensor & Sliding-Window Parameters (aligned to 50 Hz ESP32 USB Serial stream)
    TARGET_IMU_HZ: float = 50.0
    DEFAULT_DT_SEC: float = 0.02  # 50 Hz nominal step
    WINDOW_SIZE: int = 100        # 2.0 seconds @ 50 Hz
    WINDOW_STRIDE: int = 5        # Predict every 0.1s (10 Hz live prediction rate)
    HRV_ROLLING_SEC: float = 10.0

    # IMU Unit Conversion Defaults
    DEFAULT_UNIT_MODE: str = os.getenv("IMU_UNIT_MODE", "g_deg")
    GRAVITY_MS2: float = 9.80665
    MPU6050_ACCEL_LSB_2G: float = 16384.0
    MPU6050_GYRO_LSB_250DPS: float = 131.0

    # Madgwick Filter Gain
    MADGWICK_BETA: float = 0.28

    # Risk Stratification & EMA Episode Smoothing
    EMA_ALPHA: float = 0.35
    RISK_LOW_THRESHOLD: float = 0.35
    RISK_HIGH_THRESHOLD: float = 0.70

    # Serial Connection Monitor
    SERIAL_BAUD: int = int(os.getenv("ESP32_BAUD", "115200"))
    SERIAL_POLL_SEC: float = 2.0

    # Model & Calibration Artifact Paths
    MODEL_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "cfc_kan_best.pt"
    SCALER_PATH: Path = ARTIFACTS_DIR / "scaler.json"
    METRICS_REPORT_PATH: Path = ARTIFACTS_DIR / "evaluation_metrics.json"
    TRAINING_PLOT_PATH: Path = ARTIFACTS_DIR / "benchmark_comparison.png"

    # Target Classes (5 Activity Classes + 1 Calibrated Risk Logit = 6 KAN outputs)
    ACTIVITY_CLASSES: tuple[str, ...] = (
        "Sitting",
        "Standing",
        "Walking",
        "Lying",
        "Fall",
    )

    # 14 Feature Names for XAI Attribution
    FEATURE_NAMES: tuple[str, ...] = (
        "a_dyn_x",
        "a_dyn_y",
        "a_dyn_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "accel_dyn_norm",
        "gyro_norm",
        "linear_jerk",
        "tilt_angle_deg",
        "hr_bpm",
        "hrv_rmssd_ms",
        "spo2_pct",
        "ppg_valid_mask",
    )

    FEATURE_LABELS: dict[str, str] = {
        "a_dyn_x": "Dynamic Accel X (m/s²)",
        "a_dyn_y": "Dynamic Accel Y (m/s²)",
        "a_dyn_z": "Dynamic Accel Z (m/s²)",
        "gyro_x": "Angular Vel X (rad/s)",
        "gyro_y": "Angular Vel Y (rad/s)",
        "gyro_z": "Angular Vel Z (rad/s)",
        "accel_dyn_norm": "Dynamic Accel ||a_dyn|| (m/s²)",
        "gyro_norm": "Rotational Speed ||ω|| (rad/s)",
        "linear_jerk": "Linear Jerk (m/s³)",
        "tilt_angle_deg": "Relative Tilt Angle (°)",
        "hr_bpm": "Heart Rate (BPM)",
        "hrv_rmssd_ms": "HRV RMSSD (ms)",
        "spo2_pct": "Blood Oxygen SpO₂ (%)",
        "ppg_valid_mask": "PPG Valid Mask",
    }


settings = Settings()
