"""End-to-end unit and integration tests for the unified AI4Aging system."""

from pathlib import Path
import sys
import math
from fastapi.testclient import TestClient
import numpy as np
import torch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.main import app
from app.ml.cfc_kan import HybridCfCKAN
from app.ml.losses import AI4AgingCompositeLoss
from app.preprocessing.features import DeviceStreamPreprocessor
from app.preprocessing.madgwick import MadgwickIMUFilter
from app.preprocessing.ppg import Max30102Processor
from app.schemas import RawSensorPacket


def test_madgwick_calibrated_upright_and_tilt():
    """Verify upright calibration zeroes arbitrary mounting tilt and detects 90-deg fall."""
    f = MadgwickIMUFilter()
    # Mount sensor tilted ~30 deg when upright
    ax0, ay0, az0 = 9.80665 * math.sin(0.5), 0.0, 9.80665 * math.cos(0.5)
    for _ in range(40):
        a_dyn, _g, _tilt = f.update(ax0, ay0, az0, 0.0, 0.0, 0.0, 0.02)
    f.calibrate_upright()
    a_dyn, _g, tilt_deg = f.update(ax0, ay0, az0, 0.0, 0.0, 0.0, 0.02)
    assert np.linalg.norm(a_dyn) < 0.25
    assert tilt_deg < 3.0

    # Rotate onto horizontal orientation
    for _ in range(120):
        a_dyn, _g, tilt_deg = f.update(0.0, 9.80665, 0.0, 1.2, 0.0, 0.0, 0.02)
    assert tilt_deg > 55.0

    # Verify 180-deg flip converges cleanly and does not get stuck near 0 deg
    f_flip = MadgwickIMUFilter()
    for _ in range(50):
        f_flip.update(0.0, 0.0, 9.80665, math.radians(-1.8), math.radians(2.5), 0.0, 0.02)
    f_flip.calibrate_upright()
    for _ in range(120):
        _a, _g, tilt_flip = f_flip.update(0.0, 0.0, -9.80665, 0.0, 0.0, 0.0, 0.02)
    assert tilt_flip > 155.0


def test_stationary_accel_bias_and_temp_calibration():
    """Verify static accel bias (+0.067g), smoothed resting jerk, and temp offset are zeroed."""
    prep = DeviceStreamPreprocessor("test_bias")
    for i in range(60):
        # Simulate biased stationary MPU6050 (~1.067g, ~43.7 C raw, gyro offset)
        pkt = RawSensorPacket(
            device_id="test_bias",
            timestamp_ms=1000 + i * 20,
            ax=0.245 + (0.003 if i % 2 == 0 else -0.003),
            ay=0.008,
            az=1.038 + (0.003 if i % 3 == 0 else -0.003),
            gx=-2.0,
            gy=2.3,
            gz=0.4,
            temp_c=43.7,
            unit_mode="g_deg",
        )
        _x, _dt, diag = prep.process_packet(pkt)

    prep.calibrate_upright(ambient_temp_c=20.0)
    pkt_after = RawSensorPacket(
        device_id="test_bias",
        timestamp_ms=3000,
        ax=0.245,
        ay=0.008,
        az=1.038,
        gx=-2.0,
        gy=2.3,
        gz=0.4,
        temp_c=43.7,
        unit_mode="g_deg",
    )
    _x, _dt, diag = prep.process_packet(pkt_after)
    assert diag["accel_dyn_norm"] < 0.15
    assert diag["tilt_angle_deg"] < 1.0
    assert diag["temp_c"] == 20.0
    assert diag["linear_jerk"] < 5.0


def test_max30102_ppg_hr_and_spo2():
    """Verify synthetic 75 BPM pulsatile IR/RED produces finger detection, HR, and SpO2."""
    ppg = Max30102Processor()
    # Open air (no finger)
    est_air = ppg.update(0, 1200, 1500)
    assert est_air.finger_detected is False
    assert est_air.hr_bpm is None

    # 4 seconds @ 25 Hz (40 ms/step), 75 BPM = 1.25 Hz pulse
    est = None
    for i in range(100):
        t = i * 0.04
        pulse = math.sin(2 * math.pi * 1.25 * t)
        ir = 85000.0 - 900.0 * pulse
        red = 65000.0 - 450.0 * pulse
        est = ppg.update(i * 40, red, ir)
    assert est is not None
    assert est.finger_detected is True
    assert est.hr_bpm is not None and 65.0 <= est.hr_bpm <= 85.0
    assert est.spo2_pct is not None and 90.0 <= est.spo2_pct <= 100.0

    # Verify dicrotic notch does not double-count 70 BPM into ~140 BPM and warmup stays None initially
    prep = DeviceStreamPreprocessor("ppg_dicrotic")
    hr_early = []
    hr_settled = []
    for i in range(150):  # 6 seconds @ 25 Hz
        t = i * 0.04
        # 70 BPM (1.167 Hz) + strong dicrotic notch harmonic (2.333 Hz)
        pulse = math.sin(2 * math.pi * (70.0 / 60.0) * t) + 0.45 * math.sin(4 * math.pi * (70.0 / 60.0) * t - 0.6)
        pkt = RawSensorPacket(
            device_id="ppg_dicrotic",
            timestamp_ms=i * 40,
            ax=0.0, ay=0.0, az=1.0, gx=0.0, gy=0.0, gz=0.0,
            red=65000.0 - 400.0 * pulse,
            ir=85000.0 - 900.0 * pulse,
            max_ok=True,
            unit_mode="g_deg",
        )
        _x, _dt, diag = prep.process_packet(pkt)
        if t < 2.0:
            hr_early.append(diag["hr_bpm"])
        elif t >= 4.5 and diag["hr_bpm"] is not None:
            hr_settled.append(diag["hr_bpm"])
    assert all(v is None for v in hr_early)
    assert hr_settled and 60.0 <= hr_settled[-1] <= 82.0


def test_cfc_kan_forward_and_composite_loss():
    model = HybridCfCKAN(in_features=14, hidden_size=48, num_classes=5)
    loss_fn = AI4AgingCompositeLoss()

    x = torch.randn(4, 100, 14)
    dt = torch.full((4, 100), 0.02)
    y_cls = torch.tensor([0, 2, 3, 4], dtype=torch.long)
    y_risk = torch.tensor([0.05, 0.10, 0.05, 0.95], dtype=torch.float32)

    out = model(x, dt)
    assert out["activity_logits"].shape == (4, 5)
    assert out["risk_logit"].shape == (4,)

    loss, metrics = loss_fn(out, y_cls, y_risk, x, kan_reg_loss=model.kan_regularization_loss())
    loss.backward()
    assert loss.item() > 0.0
    assert "loss_phys" in metrics


def test_api_device_status_websocket_and_ingest():
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["window_size"] == 100

        r_status = client.get("/api/v1/device/status")
        assert r_status.status_code == 200
        assert "esp32_connected" in r_status.json()

        r_sim = client.post("/api/v1/ingest/simulate/acute_fall")
        assert r_sim.status_code == 200
        body = r_sim.json()
        assert body["ingested_count"] == 100
        assert body["latest_prediction"] is not None
        assert body["latest_prediction"]["risk_tier"] in ("MEDIUM", "HIGH")

        with client.websocket_connect("/ws/live") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert snap["prediction"] is not None
