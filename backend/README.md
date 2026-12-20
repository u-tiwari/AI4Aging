# AI4Aging — Split-Computing Hybrid CfC-KAN Prototype Backend

Self-contained **Python FastAPI + PyTorch** prototype backend for **AI4Aging**:
- **Raw Hardware Input (`POST /api/v1/ingest`)**: Accepts 100 Hz MPU6050 (3-axis accel, 3-axis gyro, temperature) + asynchronous ~1 Hz MAX30102 PPG (HR, SpO₂, RR-interval) + SOS emergency button.
- **Gravity-Decoupled Multi-Rate Preprocessing**: 6-DOF **Madgwick Quaternion Filter** separates static gravity $\mathbf{g}_t$ from dynamic acceleration $\mathbf{a}_{\text{dyn}, t}$, preserving 0 Hz body orientation ($\theta_{\text{tilt}}$) alongside rotational/linear jerk invariants and a binary PPG validity mask $m_t \in \{0, 1\}$.
- **Hybrid CfC-KAN Architecture**:
  - **Stage A**: 48-neuron sparse **AutoNCP-wired Closed-form Continuous-depth (CfC) Liquid Neural Network** (`< 8,000` parameters) accepting exact step time-deltas $\Delta t_t$.
  - **Stage B**: **Cubic B-Spline Kolmogorov-Arnold Network (`KAN([48, 16, 6])`)** outputting 5 activity classes (`Sitting`, `Standing`, `Walking`, `Lying`, `Fall`), a calibrated Fall Risk score (`LOW` / `MEDIUM` / `HIGH`), and **top-3 white-box KAN spline attributions (XAI)**.
- **Composite Loss (`L_AI4Aging`)**: Combines Asymmetric Focal-Tversky Loss (`L_AFT`), Post-Fall Posture Physics Consistency (`L_Phys`), and KAN L1/Entropy Sparsity Regularization (`L_KAN_Reg`).

---

## 1. Setup & Install Dependencies

```bash
cd backend
.venv/bin/pip install -r requirements.txt
```

## 2. Train Model & Generate Benchmark Figures

```bash
cd backend
.venv/bin/python training/train.py
```
This trains **Hybrid CfC-KAN (`L_AI4Aging`)** and benchmarks it head-to-head against **1D-CNN**, **CNN-LSTM+Attention**, and a **CE-only ablation** on a strict subject-disjoint split, saving:
- `artifacts/cfc_kan_best.pt`
- `artifacts/scaler.json`
- `artifacts/evaluation_metrics.json`
- `artifacts/benchmark_comparison.png`

*(To train on a downloaded SisFall folder, pass `--sisfall-dir /path/to/SisFall`.)*

## 3. Run the Prototype Backend Server

```bash
cd backend
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open in your browser:
- **1-Page Prototype Result Webpage**: `http://127.0.0.1:8000/`
- **Live 4-Panel Diagnostic Graph (PNG)**: `http://127.0.0.1:8000/api/v1/plot/latest.png`
- **Benchmark Comparison Graph (PNG)**: `http://127.0.0.1:8000/api/v1/plot/benchmark.png`
- **Interactive Swagger API Docs**: `http://127.0.0.1:8000/docs`

## 4. Simulate ESP32 Hardware Streams (CLI or Webpage)

You can click the scenario buttons directly on `http://127.0.0.1:8000/`, or run:
```bash
cd backend
.venv/bin/python scripts/simulate_esp32.py --in-process
```

## 5. Raw ESP32 Hardware Payload Format (`POST /api/v1/ingest`)

Your ESP32 can send a single sample or a micro-batch over Wi-Fi HTTP `POST`:
```json
{
  "device_id": "esp32_wrist_01",
  "unit_mode": "ms2_deg",
  "packets": [
    {
      "timestamp_ms": 1700000000010,
      "ax": 0.42,
      "ay": -0.18,
      "az": 9.76,
      "gx": 4.2,
      "gy": -1.5,
      "gz": 0.8,
      "temp_c": 34.8,
      "hr_bpm": 76.0,
      "spo2_pct": 98.0,
      "sos_pressed": false
    }
  ]
}
```
*(Set `"unit_mode": "lsb_2g"` if sending raw 16-bit MPU6050 integers, or `"g_deg"` if sending accelerometer values in $g$.)*

