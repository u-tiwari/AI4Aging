"""Matplotlib 4-panel diagnostic waveform, posture, vitals, and CfC-KAN risk graph generator."""

import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.db import PredictionRecord, RawPacketRecord


def render_diagnostic_plot_png(
    db: Session, device_id: str = "esp32_wrist_01", max_packets: int = 1200
) -> bytes:
    """Render a 4-panel publication-grade PNG showing recent sensor streams & CfC-KAN outputs."""
    packets = (
        db.query(RawPacketRecord)
        .filter(RawPacketRecord.device_id == device_id)
        .order_by(RawPacketRecord.id.desc())
        .limit(max_packets)
        .all()
    )[::-1]

    preds = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.device_id == device_id)
        .order_by(PredictionRecord.id.desc())
        .limit(40)
        .all()
    )[::-1]

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.2), sharex=False, dpi=125)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, color="#334155", linestyle="--", alpha=0.5)

    if not packets:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "Waiting for ESP32 Raw Sensor Packets (POST /api/v1/ingest)...",
                ha="center",
                va="center",
                color="#94a3b8",
                fontsize=11,
                transform=ax.transAxes,
            )
        fig.suptitle(
            f"AI4Aging Prototype Telemetry — Device: {device_id} (No Data Yet)",
            color="#f8fafc",
            fontsize=12,
            fontweight="bold",
        )
        buf = io.BytesIO()
        plt.tight_layout()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        return buf.getvalue()

    # Keep only the latest contiguous recording session (ignore large epoch jumps > 60s)
    if len(packets) > 1:
        session_start_idx = 0
        for idx in range(len(packets) - 1, 0, -1):
            if abs(packets[idx].timestamp_ms - packets[idx - 1].timestamp_ms) > 60_000:
                session_start_idx = idx
                break
        packets = packets[session_start_idx:]

    t0 = packets[0].timestamp_ms
    t_end = packets[-1].timestamp_ms
    preds = [pr for pr in preds if t0 - 2000 <= pr.timestamp_ms <= t_end + 2000]

    t_sec = np.array([(p.timestamp_ms - t0) / 1000.0 for p in packets], dtype=np.float64)
    if len(t_sec) > 1 and np.max(t_sec) <= 0:
        t_sec = np.arange(len(packets)) * 0.01

    a_dyn = np.array([p.accel_dyn_norm for p in packets])
    jerk = np.array([p.linear_jerk for p in packets])
    tilt = np.array([p.tilt_angle_deg for p in packets])
    hr = np.array([p.hr_bpm if p.hr_bpm is not None else np.nan for p in packets])
    rmssd = np.array([p.rmssd_ms if p.rmssd_ms is not None else np.nan for p in packets])
    ppg_mask = np.array([p.ppg_valid_mask for p in packets])

    # Panel 1: Gravity-Decoupled Dynamic Acceleration & Jerk
    ax1 = axes[0]
    ax1.plot(t_sec, a_dyn, color="#38bdf8", linewidth=1.4, label=r"Dynamic Accel $\|\mathbf{a}_{dyn}\|_2$ (m/s²)")
    ax1.plot(t_sec, jerk / 10.0, color="#f472b6", linewidth=1.0, alpha=0.85, label=r"Linear Jerk $J_t / 10$ (m/s³)")
    ax1.set_ylabel("Kinematics", color="#e2e8f0", fontsize=9)
    ax1.set_title(
        f"AI4Aging Split-Computing Hybrid CfC-KAN — Live Hardware Telemetry ({device_id})",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 2: Madgwick Quaternion Postural Tilt Angle
    ax2 = axes[1]
    ax2.plot(t_sec, tilt, color="#fbbf24", linewidth=1.6, label=r"Postural Tilt $\theta_{tilt}$ (°)")
    ax2.axhline(45.0, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.8, label="Fall Posture Threshold (45°)")
    ax2.set_ylabel("Tilt (°)", color="#e2e8f0", fontsize=9)
    ax2.set_ylim(-5, 115)
    ax2.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 3: Asynchronous MAX30102 Heart Rate & HRV RMSSD
    ax3 = axes[2]
    ax3.plot(t_sec, hr, color="#f87171", linewidth=1.5, label="Heart Rate (BPM)")
    ax3.plot(t_sec, rmssd, color="#34d399", linewidth=1.3, label="Autonomic HRV RMSSD (ms)")
    sync_idx = np.where(ppg_mask > 0)[0]
    if len(sync_idx) > 0:
        ax3.scatter(
            t_sec[sync_idx],
            hr[sync_idx],
            color="#fef08a",
            s=18,
            zorder=5,
            label="Async 1Hz PPG Packet ($m_t=1$)",
        )
    ax3.set_ylabel("PPG Vitals", color="#e2e8f0", fontsize=9)
    ax3.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 4: CfC-KAN Calibrated Fall Risk Timeline & Activity Classification
    ax4 = axes[3]
    ax4.axhspan(0.0, settings.RISK_LOW_THRESHOLD, color="#10b981", alpha=0.12)
    ax4.axhspan(settings.RISK_LOW_THRESHOLD, settings.RISK_HIGH_THRESHOLD, color="#f59e0b", alpha=0.12)
    ax4.axhspan(settings.RISK_HIGH_THRESHOLD, 1.05, color="#ef4444", alpha=0.16)
    ax4.axhline(settings.RISK_LOW_THRESHOLD, color="#f59e0b", linestyle=":", linewidth=1.0, label="Medium Risk (0.35)")
    ax4.axhline(settings.RISK_HIGH_THRESHOLD, color="#ef4444", linestyle="--", linewidth=1.1, label="High Risk / Fall (0.70)")

    if preds:
        p_t = np.array([(pr.timestamp_ms - t0) / 1000.0 for pr in preds], dtype=np.float64)
        if np.max(p_t) <= 0 or len(p_t) == 1:
            p_t = np.linspace(t_sec[0], t_sec[-1], len(preds))
        risk_scores = np.array([pr.fall_risk_score for pr in preds])
        ema_scores = np.array([pr.ema_fall_prob for pr in preds])

        ax4.plot(p_t, risk_scores, color="#a855f7", marker="o", markersize=4, linewidth=2.0, label="Calibrated Risk Score")
        ax4.plot(p_t, ema_scores, color="#22d3ee", linestyle="-.", linewidth=1.4, label="EMA Episode Prob (α=0.3)")

        for idx_p, pr in enumerate(preds):
            if pr.alert_triggered or pr.predicted_activity == "Fall":
                ax4.scatter([p_t[idx_p]], [pr.fall_risk_score], color="#ef4444", s=55, zorder=6)
                ax4.annotate(
                    f"{pr.predicted_activity} ({int(pr.fall_risk_score*100)}%)",
                    (p_t[idx_p], min(0.95, pr.fall_risk_score + 0.06)),
                    color="#fecaca",
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                )
            elif idx_p == len(preds) - 1:
                ax4.annotate(
                    f"{pr.predicted_activity}",
                    (p_t[idx_p], min(0.92, pr.fall_risk_score + 0.05)),
                    color="#e2e8f0",
                    fontsize=8,
                    ha="center",
                )

    ax4.set_ylim(0.0, 1.05)
    ax4.set_ylabel("Fall Risk", color="#e2e8f0", fontsize=9)
    ax4.set_xlabel("Elapsed Time (seconds)", color="#e2e8f0", fontsize=9)
    ax4.legend(loc="upper left", fontsize=8, ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()

