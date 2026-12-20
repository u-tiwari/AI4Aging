"""Real-time sliding-window inference engine & EMA episode aggregator for AI4Aging."""

import time
from typing import Optional
import numpy as np
import torch

from app.config import settings
from app.ml.cfc_kan import HybridCfCKAN
from app.ml.xai import extract_kan_xai_attributions
from app.preprocessing.features import DeviceStreamPreprocessor, FeatureStandardScaler
from app.schemas import PredictionResponse, RawSensorPacket


class InferenceEngine:
    """Manages model weights, scaler, per-device stream states, and EMA episode smoothing."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.model = HybridCfCKAN(in_features=14, hidden_size=48, num_classes=5).to(self.device)
        self.scaler = FeatureStandardScaler.load(settings.SCALER_PATH)
        self.device_states: dict[str, DeviceStreamPreprocessor] = {}
        self.model_loaded_from_disk: bool = False
        self.load_artifacts()

    def load_artifacts(self) -> bool:
        """Load trained Hybrid CfC-KAN checkpoint and feature scaler if available."""
        self.scaler = FeatureStandardScaler.load(settings.SCALER_PATH)
        if settings.MODEL_CHECKPOINT_PATH.exists():
            ckpt = torch.load(settings.MODEL_CHECKPOINT_PATH, map_location=self.device, weights_only=True)
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.model.load_state_dict(state_dict, strict=False)
            self.model.eval()
            self.model_loaded_from_disk = True
            return True
        self.model.eval()
        self.model_loaded_from_disk = False
        return False

    def get_device_state(self, device_id: str) -> DeviceStreamPreprocessor:
        if device_id not in self.device_states:
            self.device_states[device_id] = DeviceStreamPreprocessor(device_id=device_id)
        return self.device_states[device_id]

    def calibrate_upright(
        self, device_id: str = "esp32_wrist_01", ambient_temp_c: Optional[float] = None
    ) -> None:
        state = self.get_device_state(device_id)
        with state.lock:
            state.calibrate_upright(ambient_temp_c=ambient_temp_c)

    def reset_device(self, device_id: str) -> None:
        if device_id in self.device_states:
            del self.device_states[device_id]

    def ingest_packet_fast(
        self, packet: RawSensorPacket, unit_mode_override: Optional[str] = None
    ) -> dict:
        """Process one raw sensor packet in <0.2ms without running PyTorch inference."""
        state = self.get_device_state(packet.device_id)
        with state.lock:
            _x_t, _dt_t, diagnostics = state.process_packet(packet, unit_mode_override=unit_mode_override)
        return diagnostics

    def run_latest_inference_if_ready(
        self, device_id: str = "esp32_wrist_01", force: bool = False
    ) -> Optional[PredictionResponse]:
        """Snapshot sliding window under lock and execute CfC-KAN without blocking serial RX."""
        state = self.get_device_state(device_id)
        with state.lock:
            if not state.ready_for_inference(force=force):
                return None
            raw_x_win, dt_win, latest_ts = state.get_current_window()
        return self._infer_from_window(state, raw_x_win, dt_win, latest_ts, sos_pressed=False)

    def ingest_packet(
        self, packet: RawSensorPacket, unit_mode_override: Optional[str] = None
    ) -> tuple[dict, Optional[PredictionResponse]]:
        """Process one raw sensor packet; run CfC-KAN inference if window stride is reached."""
        state = self.get_device_state(packet.device_id)
        with state.lock:
            _x_t, _dt_t, diagnostics = state.process_packet(packet, unit_mode_override=unit_mode_override)
            if packet.sos_pressed and len(state.feature_buffer) >= 10:
                raw_x_win, dt_win, latest_ts = state.get_current_window()
                do_infer, sos = True, True
            elif state.ready_for_inference():
                raw_x_win, dt_win, latest_ts = state.get_current_window()
                do_infer, sos = True, packet.sos_pressed
            else:
                do_infer, sos = False, False

        if do_infer:
            return diagnostics, self._infer_from_window(state, raw_x_win, dt_win, latest_ts, sos_pressed=sos)
        return diagnostics, None

    def run_window_inference(
        self, state: DeviceStreamPreprocessor, sos_pressed: bool = False
    ) -> PredictionResponse:
        with state.lock:
            raw_x_win, dt_win, latest_ts = state.get_current_window()
        return self._infer_from_window(state, raw_x_win, dt_win, latest_ts, sos_pressed=sos_pressed)

    def _infer_from_window(
        self,
        state: DeviceStreamPreprocessor,
        raw_x_win: np.ndarray,
        dt_win: np.ndarray,
        latest_ts: int,
        sos_pressed: bool = False,
    ) -> PredictionResponse:
        """Execute Hybrid CfC-KAN on the provided 2-second 50 Hz sliding window."""
        t0 = time.perf_counter()
        norm_x_win = self.scaler.transform(raw_x_win)

        x_tensor = torch.from_numpy(norm_x_win).unsqueeze(0).to(self.device)  # [1, T, 14]
        dt_tensor = torch.from_numpy(dt_win).unsqueeze(0).to(self.device)     # [1, T]

        with torch.no_grad():
            outputs = self.model(x_tensor, dt_tensor)
            act_logits = outputs["activity_logits"].squeeze(0)
            act_probs = torch.softmax(act_logits, dim=-1).cpu().numpy()
            risk_prob = float(torch.sigmoid(outputs["risk_logit"]).cpu().item())

        raw_fall_prob = float(act_probs[4])

        peak_jerk = float(np.max(raw_x_win[:, 8]))
        peak_dyn_accel = float(np.max(raw_x_win[:, 6]))
        q = max(10, settings.WINDOW_SIZE // 5)
        delta_tilt = float(abs(np.mean(raw_x_win[-q:, 9]) - np.mean(raw_x_win[:q, 9])))
        max_tilt = float(np.max(raw_x_win[:, 9]))
        hr_latest = float(raw_x_win[-1, 10])
        rmssd_latest = float(raw_x_win[-1, 11])

        combined_instant_risk = 0.60 * risk_prob + 0.40 * raw_fall_prob

        # Suppress isolated gesture spikes when posture stayed upright and dynamic acceleration stayed moderate
        if max_tilt < 35.0 and delta_tilt < 22.0 and peak_dyn_accel < 18.0:
            combined_instant_risk *= 0.40

        if state.ema_fall_prob is None:
            state.ema_fall_prob = combined_instant_risk
        else:
            state.ema_fall_prob = (
                settings.EMA_ALPHA * combined_instant_risk
                + (1.0 - settings.EMA_ALPHA) * state.ema_fall_prob
            )

        fall_risk_score = float(
            np.clip(max(state.ema_fall_prob, 0.85 * combined_instant_risk), 0.0, 1.0)
        )

        pred_idx = int(np.argmax(act_probs))
        if fall_risk_score >= settings.RISK_HIGH_THRESHOLD and (delta_tilt >= 35.0 or max_tilt >= 55.0):
            pred_idx = 4
        elif pred_idx == 4 and fall_risk_score < 0.45:
            pred_idx = int(np.argmax(act_probs[:4]))

        predicted_activity = settings.ACTIVITY_CLASSES[pred_idx]

        # Only consider autonomic tachycardia risk when MAX30102 finger is actually present
        autonomic_stress = state.finger_detected and hr_latest > 105.0 and (rmssd_latest < 22.0 or peak_dyn_accel > 2.0)

        if sos_pressed or fall_risk_score >= settings.RISK_HIGH_THRESHOLD or predicted_activity == "Fall":
            risk_tier = "HIGH"
            if sos_pressed or predicted_activity == "Fall":
                fall_risk_score = max(fall_risk_score, 0.75)
        elif fall_risk_score >= settings.RISK_LOW_THRESHOLD or autonomic_stress:
            risk_tier = "MEDIUM"
            fall_risk_score = max(fall_risk_score, 0.42)
        else:
            risk_tier = "LOW"

        xai_summary, top_attributions = extract_kan_xai_attributions(
            model=self.model,
            x_norm_window=x_tensor,
            raw_x_window=raw_x_win,
            predicted_class_idx=pred_idx,
            risk_tier=risk_tier,
            fall_risk_score=fall_risk_score,
        )

        alert_triggered = False
        alert_reason = None
        if sos_pressed:
            alert_triggered = True
            alert_reason = "Manual SOS Emergency Button Pressed"
        elif predicted_activity == "Fall":
            alert_triggered = True
            alert_reason = f"Fall Detected (Risk={fall_risk_score:.2f}, ΔTilt={delta_tilt:.1f}°, PeakAccel={peak_dyn_accel:.1f} m/s²)"
        elif risk_tier == "HIGH":
            alert_triggered = True
            alert_reason = f"High Instability / Fall Risk ({fall_risk_score:.2f})"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs_dict = {
            cls_name: round(float(act_probs[i]), 4)
            for i, cls_name in enumerate(settings.ACTIVITY_CLASSES)
        }

        return PredictionResponse(
            device_id=state.device_id,
            timestamp_ms=latest_ts,
            predicted_activity=predicted_activity,
            activity_probabilities=probs_dict,
            raw_fall_prob=round(raw_fall_prob, 4),
            ema_fall_prob=round(float(state.ema_fall_prob), 4),
            fall_risk_score=round(fall_risk_score, 4),
            risk_tier=risk_tier,
            alert_triggered=alert_triggered,
            alert_reason=alert_reason,
            xai_summary=xai_summary,
            top_attributions=top_attributions,
            inference_latency_ms=round(latency_ms, 2),
        )


inference_engine = InferenceEngine()
