"""Real-time MAX30102 PPG Signal Processor (Finger Detect, Heart Rate BPM, HRV, SpO2)."""

from collections import deque
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class PpgEstimate:
    finger_detected: bool
    ppg_pulse: float
    hr_bpm: Optional[float]
    spo2_pct: Optional[float]
    rr_ms: Optional[float]
    beat_detected: bool


class Max30102Processor:
    """Converts raw MAX30102 RED & IR counts into live pulse waveform, HR, HRV, and SpO2."""

    FINGER_IR_THRESHOLD = 8000.0
    FINGER_RED_THRESHOLD = 3000.0
    MAX_BUFFER = 250  # ~10 seconds @ 25 Hz effective FIFO rate
    WARMUP_SEC = 3.0  # Minimum settled finger contact before reporting HR/SpO2
    SETTLE_SEC = 0.4  # Ignore initial finger-press transient

    def __init__(self) -> None:
        self.ts_buf: deque[int] = deque(maxlen=self.MAX_BUFFER)
        self.red_buf: deque[float] = deque(maxlen=self.MAX_BUFFER)
        self.ir_buf: deque[float] = deque(maxlen=self.MAX_BUFFER)
        self.last_hr_bpm: Optional[float] = None
        self.last_spo2_pct: Optional[float] = None
        self.last_rr_ms: Optional[float] = None
        self._last_compute_ts: int = 0

    def reset(self) -> None:
        self.ts_buf.clear()
        self.red_buf.clear()
        self.ir_buf.clear()
        self.last_hr_bpm = None
        self.last_spo2_pct = None
        self.last_rr_ms = None
        self._last_compute_ts = 0

    def update(self, timestamp_ms: int, red: float, ir: float) -> PpgEstimate:
        """Process one MAX30102 sample and return live pulse + vitals estimates."""
        if ir < self.FINGER_IR_THRESHOLD or red < self.FINGER_RED_THRESHOLD:
            # No finger on sensor — clear stale waveform buffers gradually
            if self.ir_buf:
                self.reset()
            return PpgEstimate(
                finger_detected=False,
                ppg_pulse=0.0,
                hr_bpm=None,
                spo2_pct=None,
                rr_ms=None,
                beat_detected=False,
            )

        self.ts_buf.append(int(timestamp_ms))
        self.red_buf.append(float(red))
        self.ir_buf.append(float(ir))

        n = len(self.ir_buf)
        if n < 20:
            return PpgEstimate(
                finger_detected=True,
                ppg_pulse=0.0,
                hr_bpm=None,
                spo2_pct=None,
                rr_ms=None,
                beat_detected=False,
            )

        ir_arr = np.array(self.ir_buf, dtype=np.float64)
        red_arr = np.array(self.red_buf, dtype=np.float64)
        ts_arr = np.array(self.ts_buf, dtype=np.float64)

        # Skip initial finger-touch settling transient once we have > 1.5s of data
        total_span_s = max(0.2, (ts_arr[-1] - ts_arr[0]) / 1000.0)
        if total_span_s > 1.5:
            settle_cutoff = ts_arr[0] + self.SETTLE_SEC * 1000.0
            keep = ts_arr >= settle_cutoff
            if int(np.sum(keep)) >= 20:
                ir_arr = ir_arr[keep]
                red_arr = red_arr[keep]
                ts_arr = ts_arr[keep]

        n = len(ir_arr)
        dt_span_s = max(0.2, (ts_arr[-1] - ts_arr[0]) / 1000.0)
        fs = (n - 1) / dt_span_s

        # Remove DC baseline (~0.75s moving average) and smooth high-freq noise (~0.16s window)
        dc_win = max(5, min(n // 2, int(round(0.75 * fs))))
        lp_win = max(2, min(6, int(round(0.16 * fs))))

        ir_dc_curve = np.convolve(ir_arr, np.ones(dc_win) / dc_win, mode="same")
        red_dc_curve = np.convolve(red_arr, np.ones(dc_win) / dc_win, mode="same")

        # Invert IR AC so systolic pulse peaks are positive
        ir_ac = -(ir_arr - ir_dc_curve)
        red_ac = -(red_arr - red_dc_curve)

        ir_smooth = np.convolve(ir_ac, np.ones(lp_win) / lp_win, mode="same")
        pulse_val = float(ir_smooth[-lp_win] if len(ir_smooth) > lp_win else ir_smooth[-1])

        # Recompute HR & SpO2 every ~400 ms once we have >= 3.5s of settled PPG
        beat_detected = False
        if dt_span_s >= self.WARMUP_SEC and (timestamp_ms - self._last_compute_ts >= 400 or self.last_hr_bpm is None):
            self._last_compute_ts = timestamp_ms
            # Trim full dc_win edges so convolution boundary distortion never creates fake peaks
            pad = min(dc_win, max(4, n // 6))
            sig = ir_smooth[pad:-pad] if len(ir_smooth) > 2 * pad + 15 else ir_smooth
            ts_sig = ts_arr[pad:-pad] if len(ir_smooth) > 2 * pad + 15 else ts_arr

            std_sig = float(np.std(sig))
            if std_sig > 8.0:
                thresh = 0.45 * std_sig
                peaks_ts: list[float] = []
                # Require signal to cross below zero (baseline valley) between beats so dicrotic notches cannot double-count
                armed = True
                for idx in range(1, len(sig) - 1):
                    if sig[idx] <= 0.0:
                        armed = True
                    elif armed and sig[idx] > thresh and sig[idx] >= sig[idx - 1] and sig[idx] > sig[idx + 1]:
                        if not peaks_ts or (ts_sig[idx] - peaks_ts[-1]) >= 380.0:
                            peaks_ts.append(float(ts_sig[idx]))
                            armed = False

                if len(peaks_ts) >= 3:
                    rr_intervals = np.diff(np.array(peaks_ts))
                    valid_rr = rr_intervals[(rr_intervals >= 380.0) & (rr_intervals <= 1500.0)]
                    if len(valid_rr) >= 2:
                        med_rr = float(np.median(valid_rr))
                        inliers = valid_rr[np.abs(valid_rr - med_rr) <= 0.35 * med_rr]
                        if len(inliers) >= 1:
                            med_rr = float(np.median(inliers))
                        inst_hr = float(np.clip(60000.0 / med_rr, 40.0, 165.0))
                        if self.last_hr_bpm is None:
                            self.last_hr_bpm = inst_hr
                        else:
                            self.last_hr_bpm = 0.25 * inst_hr + 0.75 * self.last_hr_bpm
                        self.last_rr_ms = med_rr
                        beat_detected = True

            # SpO2 via Ratio of Ratios R = (AC_red/DC_red) / (AC_ir/DC_ir)
            ir_dc_mean = float(np.mean(ir_arr[pad:-pad])) if len(ir_arr) > 2 * pad + 5 else float(np.mean(ir_arr))
            red_dc_mean = float(np.mean(red_arr[pad:-pad])) if len(red_arr) > 2 * pad + 5 else float(np.mean(red_arr))
            ir_ac_rms = float(np.sqrt(np.mean(ir_ac[pad:-pad] ** 2))) if len(ir_ac) > 2 * pad + 5 else float(np.std(ir_ac))
            red_ac_rms = float(np.sqrt(np.mean(red_ac[pad:-pad] ** 2))) if len(red_ac) > 2 * pad + 5 else float(np.std(red_ac))

            if ir_dc_mean > 1000.0 and red_dc_mean > 1000.0 and ir_ac_rms > 1.0:
                r_ratio = (red_ac_rms / red_dc_mean) / (ir_ac_rms / ir_dc_mean)
                if 0.3 <= r_ratio <= 1.6:
                    spo2_raw = float(np.clip(110.0 - 25.0 * r_ratio, 75.0, 100.0))
                    if self.last_spo2_pct is None:
                        self.last_spo2_pct = spo2_raw
                    else:
                        self.last_spo2_pct = 0.25 * spo2_raw + 0.75 * self.last_spo2_pct

        return PpgEstimate(
            finger_detected=True,
            ppg_pulse=round(pulse_val, 2),
            hr_bpm=round(self.last_hr_bpm, 1) if self.last_hr_bpm is not None else None,
            spo2_pct=round(self.last_spo2_pct, 1) if self.last_spo2_pct is not None else None,
            rr_ms=round(self.last_rr_ms, 1) if self.last_rr_ms is not None else None,
            beat_detected=beat_detected,
        )
