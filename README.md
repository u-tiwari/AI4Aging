# AI4Aging — Elderly Fall Detection & Physiological Monitoring System

This is a Real-time elderly fall-detection and vital-sign monitoring prototype, consisting of an ESP32 wrist sensor node (MPU6050 + MAX30102), FastAPI WebSocket backend, PyTorch Hybrid CfC-KAN sequence model and a Flutter caregiver dashboard.

> **Disclaimer:** This repository contains an academic/research prototype developed for bench testing and evaluation. It is not a certified medical device and is not intended for clinical use.

---

## Key Features

- **Dual-Sensor Acquisition (50 Hz):** Captures 6-axis motion (accelerometer & gyroscope) via **MPU6050** and optical PPG signals (heart rate & SpO₂) via **MAX30102** over dedicated I2C buses (`I2C_NUM_0` and `I2C_NUM_1`).
- **Real-Time Signal Processing:** Performs 6-DOF Madgwick quaternion orientation fusion and PPG digital signal processing (with warmup stabilization) on incoming 50 Hz JSON telemetry frames.
- **Hybrid CfC-KAN Sequence Modeling:** Classifies motion windows (100-sample / 2.0 s window, 5-sample / 0.1 s stride) using a lightweight PyTorch Hybrid Closed-form Continuous-time + Kolmogorov-Arnold Network (`HybridCfCKAN`) with interpretable attributions.
- **Live Alerting & Caregiver Dashboards:** Streams live sensor telemetry, model predictions, and fall alerts over WebSockets (`/ws/live`) to a browser interface and a Flutter Android caregiver app, backed by persistent SQLite storage.

---

## System Architecture

1. **ESP-IDF Firmware (Wrist Node):** Reads MPU6050 and MAX30102 on dual I2C buses and transmits 20 ms JSON frames over UART0 at 115200 baud.
2. **ML & DSP Pipeline (Python / PyTorch):** Runs Madgwick fusion, PPG heart-rate/SpO₂ extraction, sliding-window segmentation, and `HybridCfCKAN` inference.
3. **Backend & Database (FastAPI / SQLite):** Ingests serial/live telemetry, manages inference and alert triggers, persists session and alert logs in `ai4aging.db`, and broadcasts updates via `/ws/live`.
4. **Live Web Monitor (`index.html`):** Browser-based dashboard for real-time waveform visualization, vitals readout, and fall-risk monitoring.
5. **Caregiver Mobile App (Flutter / Android):** Displays live patient status and pushes timely fall alerts to caregivers.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Hardware & Firmware** | ESP32, MPU6050, MAX30102, ESP-IDF (C) |
| **Signal Processing & ML** | Python, PyTorch, Hybrid CfC-KAN, Madgwick 6-DOF Filter, PPG DSP |
| **Backend & Storage** | FastAPI, WebSockets (`/ws/live`), SQLite (`ai4aging.db`), ORM |
| **Frontend & Mobile** | HTML/CSS/JS (`index.html`), Flutter (Android) |

---

## Evaluation Snapshot

Evaluated on subject-disjoint synthetic test data in a wired bench-test setup:

- **Accuracy:** 95.30%
- **Macro-F1:** 95.34%
- **Fall Precision:** 98.71%
- **CPU Inference Latency:** ~0.508 ms per inference loop

---

## Future Roadmap

- Benchmark and fine-tune on public real-world fall datasets (**SisFall** and **UP-Fall**).
- Apply `INT8` quantization to the CfC weights (2,975 parameters) for direct on-device ESP32 edge inference.
- Transition from the wired bench setup to a 3D-printed, battery-powered (Li-Po / TP4056) BLE wristband enclosure.

---

## Repository Structure

```text
.
├── backend/            # FastAPI + WebSocket (/ws/live) backend, DSP, Hybrid CfC-KAN ML, and live web UI
├── firmware/           # ESP-IDF firmware for ESP32 (dual I2C buses, 50 Hz JSON stream over UART0)
├── hardware_test/      # Standalone single-I2C bring-up test for MPU6050 & MAX30102
├── flash_firmware.ps1  # Windows helper to build and flash firmware/ via ESP-IDF
└── start.ps1           # Windows helper to start the backend and open the live dashboard
```

---

## Quick Start

### 1. Run the Backend & Live Web Dashboard

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows, you can also run `.\start.ps1` from the repository root once `.venv` is set up. Then open `http://127.0.0.1:8000/` in your browser (Swagger API docs are at `/docs`).

### 2. Flash the ESP32 Firmware

Open an ESP-IDF terminal in `firmware/` (or run `.\flash_firmware.ps1` on Windows):

```bash
cd firmware
idf.py set-target esp32
idf.py build flash monitor
```

For quick standalone sensor verification on a single I2C bus before running the full pipeline, see [`hardware_test/`](hardware_test/).

### 3. Run Tests & Retraining

```bash
cd backend
pytest tests/test_backend.py -v
python training/train.py --epochs 20
```

---

## Author

**Utkarsh Tiwari** — B.Tech CSE (Cybersecurity & Networking)
