"""SQLAlchemy database setup and ORM models (SQLite default, PostgreSQL-compatible)."""

import json
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class RawPacketRecord(Base):
    """Stores raw incoming sensor packets (or downsampled diagnostic history)."""

    __tablename__ = "raw_packets"

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), index=True, nullable=False)
    timestamp_ms = Column(Integer, index=True, nullable=False)

    # Physical calibrated IMU + physiological values
    ax_ms2 = Column(Float, nullable=False)
    ay_ms2 = Column(Float, nullable=False)
    az_ms2 = Column(Float, nullable=False)
    gx_rads = Column(Float, nullable=False)
    gy_rads = Column(Float, nullable=False)
    gz_rads = Column(Float, nullable=False)
    temp_c = Column(Float, nullable=False)

    # Derived gravity-decoupled invariants for fast plotting
    accel_dyn_norm = Column(Float, nullable=False)
    linear_jerk = Column(Float, nullable=False)
    tilt_angle_deg = Column(Float, nullable=False)

    hr_bpm = Column(Float, nullable=True)
    rmssd_ms = Column(Float, nullable=True)
    spo2_pct = Column(Float, nullable=True)
    ppg_valid_mask = Column(Integer, nullable=False, default=0)
    sos_pressed = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class PredictionRecord(Base):
    """Stores sliding-window predictions from the Hybrid CfC-KAN model."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), index=True, nullable=False)
    timestamp_ms = Column(Integer, index=True, nullable=False)
    predicted_activity = Column(String(32), nullable=False)
    activity_probs_json = Column(Text, nullable=False)
    raw_fall_prob = Column(Float, nullable=False)
    ema_fall_prob = Column(Float, nullable=False)
    fall_risk_score = Column(Float, nullable=False)
    risk_tier = Column(String(16), nullable=False)
    alert_triggered = Column(Boolean, default=False)
    alert_reason = Column(String(256), nullable=True)
    xai_summary = Column(Text, nullable=False)
    top_attributions_json = Column(Text, nullable=False)
    inference_latency_ms = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "device_id": self.device_id,
            "timestamp_ms": self.timestamp_ms,
            "predicted_activity": self.predicted_activity,
            "activity_probabilities": json.loads(self.activity_probs_json),
            "raw_fall_prob": self.raw_fall_prob,
            "ema_fall_prob": self.ema_fall_prob,
            "fall_risk_score": self.fall_risk_score,
            "risk_tier": self.risk_tier,
            "alert_triggered": self.alert_triggered,
            "alert_reason": self.alert_reason,
            "xai_summary": self.xai_summary,
            "top_attributions": json.loads(self.top_attributions_json),
            "inference_latency_ms": self.inference_latency_ms,
        }


class AlertRecord(Base):
    """Stores automatic Fall, High-Risk, and manual SOS button alerts."""

    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), index=True, nullable=False)
    timestamp_ms = Column(Integer, index=True, nullable=False)
    alert_type = Column(String(32), nullable=False)  # FALL_DETECTED | HIGH_RISK | SOS_BUTTON
    severity = Column(String(16), nullable=False)    # CRITICAL | WARNING
    message = Column(Text, nullable=False)
    fall_risk_score = Column(Float, nullable=False)
    xai_summary = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

