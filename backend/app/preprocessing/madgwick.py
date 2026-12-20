"""Madgwick 6-DOF IMU Quaternion Filter with Gyro Bias Tracking & Upright Calibration."""

import math
import numpy as np
from app.config import settings


class MadgwickIMUFilter:
    """Stateful 6-axis (Accelerometer + Gyroscope) Madgwick Quaternion Filter.

    Improvements over vanilla Madgwick:
      - Automatic online gyro zero-rate bias estimation when stationary.
      - Adaptive accelerometer trust (fast convergence near 1g, gyro-dominated during impacts).
      - Antipodal (180-deg) saddle-point escape so 180-deg flips always converge.
      - Arbitrary mounting support via `calibrate_upright()`.
    """

    def __init__(self, beta: float = settings.MADGWICK_BETA, gravity_ms2: float = settings.GRAVITY_MS2):
        self.beta = float(beta)
        self.gravity_ms2 = float(gravity_ms2)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._initialized_from_accel = False
        self.upright_ref_g = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.is_calibrated = False
        self._last_g_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._last_a_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.accel_bias = np.zeros(3, dtype=np.float64)
        self._a_raw_ema: np.ndarray | None = None
        self._samples_seen = 0

    def reset(self) -> None:
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._initialized_from_accel = False
        self.upright_ref_g = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.is_calibrated = False
        self._last_g_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._last_a_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.accel_bias = np.zeros(3, dtype=np.float64)
        self._a_raw_ema = None
        self._samples_seen = 0

    @staticmethod
    def _quat_from_gravity_unit(nx: float, ny: float, nz: float) -> np.ndarray:
        """Shortest-arc quaternion aligning sensor Z-axis gravity to [nx, ny, nz]."""
        if nz < -0.9999:
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        q = np.array([1.0 + nz, ny, -nx, 0.0], dtype=np.float64)
        q /= np.linalg.norm(q) + 1e-12
        return q

    @staticmethod
    def _gravity_unit_from_quat(q: np.ndarray) -> np.ndarray:
        q0, q1, q2, q3 = q
        g = np.array(
            [
                2.0 * (q1 * q3 - q0 * q2),
                2.0 * (q0 * q1 + q2 * q3),
                q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
            ],
            dtype=np.float64,
        )
        return g / (np.linalg.norm(g) + 1e-12)

    def calibrate_upright(self) -> None:
        """Snap orientation to current accelerometer gravity, zero stationary accel offset, and set 0-deg reference."""
        if self._a_raw_ema is not None:
            raw_norm = float(np.linalg.norm(self._a_raw_ema))
            if raw_norm > 1e-4 and abs(raw_norm - self.gravity_ms2) < 1.8:
                bias = self._a_raw_ema - (self._a_raw_ema / raw_norm) * self.gravity_ms2
                if float(np.linalg.norm(bias)) <= 1.8:
                    self.accel_bias = bias
            a_corr = self._a_raw_ema - self.accel_bias
            c_norm = float(np.linalg.norm(a_corr))
            if c_norm > 1e-6:
                self._last_a_unit = a_corr / c_norm

        a_u = self._last_a_unit
        norm = float(np.linalg.norm(a_u))
        if norm > 1e-6:
            a_u = a_u / norm
            self.q = self._quat_from_gravity_unit(float(a_u[0]), float(a_u[1]), float(a_u[2]))
            g_unit = self._gravity_unit_from_quat(self.q)
            self._last_g_unit = g_unit
            self.upright_ref_g = g_unit.copy()
            self.is_calibrated = True

    def _init_from_first_accel(self, ax: float, ay: float, az: float) -> None:
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm < 1e-6:
            return
        nx, ny, nz = ax / norm, ay / norm, az / norm
        self._last_a_unit = np.array([nx, ny, nz], dtype=np.float64)
        self.q = self._quat_from_gravity_unit(nx, ny, nz)
        self._initialized_from_accel = True

        g_unit = self._gravity_unit_from_quat(self.q)
        self._last_g_unit = g_unit
        if not self.is_calibrated:
            self.upright_ref_g = g_unit.copy()
            self.is_calibrated = True

    def update(
        self,
        ax_ms2: float,
        ay_ms2: float,
        az_ms2: float,
        gx_rads: float,
        gy_rads: float,
        gz_rads: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Update quaternion state and return (a_dyn_ms2[3], g_vec_ms2[3], tilt_angle_deg)."""
        dt = float(np.clip(dt, 1e-4, 0.25))
        self._samples_seen += 1

        # Track smoothed raw accel & online stationary zero-g / zero-rate biases
        a_raw = np.array([ax_ms2, ay_ms2, az_ms2], dtype=np.float64)
        if self._a_raw_ema is None:
            self._a_raw_ema = a_raw.copy()
        else:
            self._a_raw_ema = 0.15 * a_raw + 0.85 * self._a_raw_ema

        raw_norm = float(np.linalg.norm(a_raw))
        gyro_raw = np.array([gx_rads, gy_rads, gz_rads], dtype=np.float64)
        gyro_calm = float(np.linalg.norm(gyro_raw - self.gyro_bias)) < 0.12  # < ~7 deg/s
        if abs(raw_norm - self.gravity_ms2) < 1.2 and gyro_calm:
            alpha_bias = 0.08 if self._samples_seen < 60 else 0.015
            self.gyro_bias = (1.0 - alpha_bias) * self.gyro_bias + alpha_bias * gyro_raw
            if self._samples_seen >= 10:
                ema_norm = float(np.linalg.norm(self._a_raw_ema))
                if ema_norm > 1e-4:
                    target_a_bias = self._a_raw_ema - (self._a_raw_ema / ema_norm) * self.gravity_ms2
                    if float(np.linalg.norm(target_a_bias)) <= 1.8:
                        alpha_a = 0.06 if self._samples_seen < 80 else 0.01
                        self.accel_bias = (1.0 - alpha_a) * self.accel_bias + alpha_a * target_a_bias

        a_corr = a_raw - self.accel_bias
        ax_c, ay_c, az_c = float(a_corr[0]), float(a_corr[1]), float(a_corr[2])
        a_norm = math.sqrt(ax_c * ax_c + ay_c * ay_c + az_c * az_c)
        near_1g = abs(a_norm - self.gravity_ms2) < 1.2
        if not self._initialized_from_accel:
            self._init_from_first_accel(ax_c, ay_c, az_c)

        gx_c, gy_c, gz_c = gyro_raw - self.gyro_bias

        q0, q1, q2, q3 = self.q
        q_dot0 = 0.5 * (-q1 * gx_c - q2 * gy_c - q3 * gz_c)
        q_dot1 = 0.5 * (q0 * gx_c + q2 * gz_c - q3 * gy_c)
        q_dot2 = 0.5 * (q0 * gy_c - q1 * gz_c + q3 * gx_c)
        q_dot3 = 0.5 * (q0 * gz_c + q1 * gy_c - q2 * gx_c)

        if a_norm > 1e-4:
            ax, ay, az = ax_c / a_norm, ay_c / a_norm, az_c / a_norm
            self._last_a_unit = np.array([ax, ay, az], dtype=np.float64)

            # Adaptive gain: calm steady-state (0.06), fast catch-up for large discrepancies (>25°), low during impacts
            g_curr = self._gravity_unit_from_quat(self.q)
            dot_ga = float(np.dot(g_curr, self._last_a_unit))
            if near_1g:
                eff_beta = 0.60 if dot_ga < 0.90 else 0.06
            else:
                eff_beta = 0.03

            # Antipodal saddle-point escape: if estimated gravity is >150° away while calm, re-align toward accel
            if near_1g and dot_ga < -0.86:
                q_acc = self._quat_from_gravity_unit(ax, ay, az)
                if float(np.dot(self.q, q_acc)) < 0.0:
                    q_acc = -q_acc
                self.q = 0.70 * self.q + 0.30 * q_acc
                self.q /= np.linalg.norm(self.q) + 1e-12
                q0, q1, q2, q3 = self.q

            _2q0, _2q1, _2q2, _2q3 = 2.0 * q0, 2.0 * q1, 2.0 * q2, 2.0 * q3
            _4q0, _4q1, _4q2 = 4.0 * q0, 4.0 * q1, 4.0 * q2
            _8q1, _8q2 = 8.0 * q1, 8.0 * q2
            q0q0, q1q1, q2q2, q3q3 = q0 * q0, q1 * q1, q2 * q2, q3 * q3

            s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay
            s1 = _4q1 * q3q3 - _2q3 * ax + 4.0 * q0q0 * q1 - _2q0 * ay - _4q1 + _8q1 * q1q1 + _8q1 * q2q2 + _4q1 * az
            s2 = 4.0 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2 + _8q2 * q1q1 + _8q2 * q2q2 + _4q2 * az
            s3 = 4.0 * q1q1 * q3 - _2q1 * ax + 4.0 * q2q2 * q3 - _2q2 * ay

            s_norm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
            if s_norm > 1e-9:
                # Prevent discrete-time overshoot / limit-cycle jitter when error is smaller than eff_beta * dt
                max_step = 0.25 * s_norm / max(dt, 1e-4)
                gain = min(eff_beta, max_step)
                q_dot0 -= gain * (s0 / s_norm)
                q_dot1 -= gain * (s1 / s_norm)
                q_dot2 -= gain * (s2 / s_norm)
                q_dot3 -= gain * (s3 / s_norm)

        q0 += q_dot0 * dt
        q1 += q_dot1 * dt
        q2 += q_dot2 * dt
        q3 += q_dot3 * dt

        q_norm = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-12
        self.q[:] = (q0 / q_norm, q1 / q_norm, q2 / q_norm, q3 / q_norm)

        g_unit = self._gravity_unit_from_quat(self.q)
        self._last_g_unit = g_unit

        g_vec = g_unit * self.gravity_ms2
        a_dyn = a_corr - g_vec

        # Postural tilt angle relative to calibrated upright orientation [0, 180]
        cos_tilt = float(np.clip(np.dot(g_unit, self.upright_ref_g), -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_tilt))

        return a_dyn, g_vec, tilt_deg
