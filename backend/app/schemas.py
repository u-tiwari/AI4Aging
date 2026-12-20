"""Pydantic schemas for raw ESP32 sensor ingestion, predictions, XAI, and alerts."""

from typing import Optional
from pydantic import BaseModel, Field


class RawSensorPacket(BaseModel):
    """Single sensor sample from ESP32 (MPU6050 + MAX30102 + Emergency Button)."""

    device_id: str = Field(default="esp32_wrist_01", description="Unique wearable identifier")
    timestamp_ms: int = Field(..., description="Monotonic device or epoch timestamp in milliseconds")

    # MPU6050 6-axis IMU + Die/Skin Temperature
    ax: float = Field(..., description="Accelerometer X-axis")
    ay: float = Field(..., description="Accelerometer Y-axis")
    az: float = Field(..., description="Accelerometer Z-axis")
    gx: float = Field(default=0.0, description="Gyroscope X-axis")
    gy: float = Field(default=0.0, description="Gyroscope Y-axis")
    gz: float = Field(default=0.0, description="Gyroscope Z-axis")
    temp_c: float = Field(default=34.5, description="MPU6050 temperature in Celsius")

    # MAX30102 PPG Sensor (raw RED/IR or derived HR/SpO2)
    red: Optional[float] = Field(default=None, description="Raw MAX30102 Red ADC count")
    ir: Optional[float] = Field(default=None, description="Raw MAX30102 IR ADC count")
    hr_bpm: Optional[float] = Field(default=None, description="Heart rate in BPM (when updated)")
    spo2_pct: Optional[float] = Field(default=None, description="Blood oxygen saturation % (when updated)")
    rr_interval_ms: Optional[float] = Field(default=None, description="Optional beat-to-beat RR interval in ms")

    # Hardware Emergency SOS Button & Sensor Status
    sos_pressed: bool = Field(default=False, description="True if wearable emergency button was pressed")
    mpu_ok: bool = Field(default=True, description="True if MPU6050 responded on I2C")
    max_ok: bool = Field(default=True, description="True if MAX30102 responded on I2C")

    # Optional unit mode override ("ms2_deg", "g_deg", "lsb_2g")
    unit_mode: Optional[str] = Field(default=None, description="IMU unit format override")


class RawSensorBatch(BaseModel):
    """Batch of raw sensor readings from ESP32."""

    device_id: str = Field(default="esp32_wrist_01")
    unit_mode: Optional[str] = Field(default=None, description="ms2_deg | g_deg | lsb_2g")
    packets: list[RawSensorPacket] = Field(..., min_length=1)


class XaiAttributionItem(BaseModel):
    """Single KAN spline feature attribution for white-box clinical interpretability."""

    feature_key: str
    feature_label: str
    spline_importance: float = Field(..., description="Normalized KAN spline attribution weight (0-1)")
    window_peak_or_mean: float = Field(..., description="Observed signal value in the window")


class PredictionResponse(BaseModel):
    """Output of the Hybrid CfC-KAN inference pipeline."""

    id: Optional[int] = None
    device_id: str
    timestamp_ms: int
    predicted_activity: str
    activity_probabilities: dict[str, float]
    raw_fall_prob: float
    ema_fall_prob: float
    fall_risk_score: float
    risk_tier: str  # LOW | MEDIUM | HIGH
    alert_triggered: bool
    alert_reason: Optional[str] = None
    xai_summary: str
    top_attributions: list[XaiAttributionItem]
    inference_latency_ms: float


class IngestBatchResponse(BaseModel):
    """Response returned after ingesting one or more raw hardware packets."""

    ingested_count: int
    buffer_fill: int
    window_size: int
    predictions_generated: int
    latest_prediction: Optional[PredictionResponse] = None


class AlertItem(BaseModel):
    id: int
    device_id: str
    timestamp_ms: int
    created_at: str
    alert_type: str
    severity: str
    message: str
    fall_risk_score: float
    xai_summary: str
