"""Hardware Stream Simulator & Optional USB-Serial Bridge for ESP32 -> FastAPI Backend.

Usage:
  1. Direct HTTP simulation against running FastAPI server:
       python scripts/simulate_esp32.py --url http://127.0.0.1:8000
  2. In-process verification (no separate server process required):
       python scripts/simulate_esp32.py --in-process
"""

import argparse
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient
import httpx

from app.main import app
from app.routers.ingest import generate_scenario_packets


SCENARIO_SEQUENCE = [
    ("walking", "Normal Walking ADL (100Hz IMU + 1Hz PPG)"),
    ("wrist_wave", "Rapid Wrist Gesture — Hard Negative (Should NOT Trigger Fall)"),
    ("pre_fall_sway", "Pre-Fall Postural Instability + +30 BPM HR Surge"),
    ("acute_fall", "Acute Fall Impact + Horizontal Posture Transition"),
]


def run_simulation(base_url: str = "http://127.0.0.1:8000", in_process: bool = False) -> None:
    if in_process:
        client_ctx = TestClient(app)
    else:
        client_ctx = httpx.Client(base_url=base_url, timeout=15.0)

    with client_ctx as client:
        print("=" * 82)
        print("AI4Aging ESP32 Raw Hardware Stream Simulator (MPU6050 @ 50Hz + MAX30102 PPG)")
        print("=" * 82)
        ts_cursor = 1_700_000_000_000

        for scenario_key, desc in SCENARIO_SEQUENCE:
            packets = generate_scenario_packets(
                scenario=scenario_key,
                device_id="esp32_wrist_01",
                start_ts_ms=ts_cursor,
            )
            ts_cursor = packets[-1].timestamp_ms + 10
            payload = {
                "device_id": "esp32_wrist_01",
                "unit_mode": "ms2_deg",
                "packets": [p.model_dump() for p in packets],
            }
            resp = client.post("/api/v1/ingest", json=payload)
            resp.raise_for_status()
            data = resp.json()
            pred = data["latest_prediction"]

            print(f"\n>>> Scenario: {desc}")
            print(
                f"    Predicted Activity : {pred['predicted_activity']} "
                f"| Risk Tier: {pred['risk_tier']} ({pred['fall_risk_score']*100:.1f}%)"
            )
            print(
                f"    Alert Triggered    : {pred['alert_triggered']} "
                f"{'(' + str(pred['alert_reason']) + ')' if pred['alert_reason'] else ''}"
            )
            print(f"    KAN XAI Rationale  : {pred['xai_summary']}")
            print(f"    Inference Latency  : {pred['inference_latency_ms']:.2f} ms")

        # Save a copy of the rendered diagnostic PNG to backend/artifacts/latest_demo_plot.png
        plot_resp = client.get("/api/v1/plot/latest.png")
        plot_resp.raise_for_status()
        demo_plot_path = BACKEND_ROOT / "artifacts" / "latest_demo_plot.png"
        demo_plot_path.write_bytes(plot_resp.content)
        print(f"\nSaved 4-panel diagnostic telemetry PNG -> {demo_plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--in-process", action="store_true")
    args = parser.parse_args()
    run_simulation(base_url=args.url, in_process=args.in_process)

