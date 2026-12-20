"""Dataset loaders & realistic 50 Hz Wrist-Worn Subject-Disjoint Generator for AI4Aging.

Aligned to the real 50 Hz ESP32 + MPU6050 + MAX30102 hardware stream (WINDOW_SIZE = 100, dt ~ 0.02s)
with calibrated upright baseline orientation so arbitrary sensor mounting still yields 0 deg upright.
"""

import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from app.config import settings
from app.preprocessing.features import DeviceStreamPreprocessor
from app.schemas import RawSensorPacket


def random_so3_rotation_matrix(rng: np.random.Generator, max_angle_rad: float = 0.50) -> np.ndarray:
    """Sample a 3D rotation matrix R in SO(3) to simulate arbitrary wrist/breadboard mounting."""
    axis = rng.normal(0.0, 1.0, size=3)
    axis /= np.linalg.norm(axis) + 1e-9
    theta = rng.uniform(-max_angle_rad, max_angle_rad)
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _calibrate_upright_pose(preproc: DeviceStreamPreprocessor, rot_R: np.ndarray) -> None:
    """Prime Madgwick filter with a brief upright stationary pose before recording a trial."""
    g_upright = rot_R @ np.array([0.0, 0.0, settings.GRAVITY_MS2], dtype=np.float64)
    for k in range(15):
        preproc.madgwick.update(
            float(g_upright[0]),
            float(g_upright[1]),
            float(g_upright[2]),
            0.0,
            0.0,
            0.0,
            settings.DEFAULT_DT_SEC,
        )
    preproc.madgwick.calibrate_upright()
    preproc.prev_timestamp_ms = None
    preproc.prev_a_dyn = None
    preproc.feature_buffer.clear()
    preproc.dt_buffer.clear()
    preproc.ts_buffer.clear()


def synthesize_trial_window(
    class_idx: int,
    subject_id: int,
    rng: np.random.Generator,
    apply_so3_aug: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Synthesize a realistic 50 Hz (100-sample, 2.0s) IMU+PPG window.

    Classes:
      0: Sitting
      1: Standing
      2: Walking
      3: Lying
      4: Fall
    """
    seq_len = settings.WINDOW_SIZE
    preproc = DeviceStreamPreprocessor(device_id=f"subj_{subject_id}")

    subj_rng = np.random.default_rng(subject_id * 9973 + 17)
    hr_base = float(subj_rng.uniform(62.0, 86.0)) + float(rng.normal(0, 4.0))
    spo2_base = float(subj_rng.uniform(95.5, 99.0))
    gait_freq = float(subj_rng.uniform(1.3, 2.2))
    tremor_amp = float(subj_rng.uniform(0.05, 0.45))

    base_angle = 0.55 if apply_so3_aug else 0.40
    rot_R = random_so3_rotation_matrix(rng, max_angle_rad=base_angle)
    _calibrate_upright_pose(preproc, rot_R)

    is_hard_negative_gesture = (class_idx in (0, 1, 2)) and (rng.random() < 0.22)
    is_pre_fall_instability = (class_idx in (1, 2)) and (rng.random() < 0.18)
    is_slump_slow_fall = (class_idx == 4) and (rng.random() < 0.25)
    is_restless_lying = (class_idx == 3) and (rng.random() < 0.20)
    impact_t = float(rng.uniform(0.55, 0.95))

    # Orientation for horizontal lying (90 deg rotation around random horizontal axis)
    lie_angle = float(rng.uniform(1.25, 1.57))
    lie_phi = float(rng.uniform(0.0, 2.0 * math.pi))
    lie_g = np.array(
        [
            settings.GRAVITY_MS2 * math.sin(lie_angle) * math.cos(lie_phi),
            settings.GRAVITY_MS2 * math.sin(lie_angle) * math.sin(lie_phi),
            settings.GRAVITY_MS2 * math.cos(lie_angle),
        ],
        dtype=np.float64,
    )

    risk_target = 0.06
    if class_idx == 4:
        risk_target = 0.94
    elif is_pre_fall_instability:
        risk_target = 0.56
    elif is_hard_negative_gesture:
        risk_target = 0.16

    elapsed_ms = 0
    for i in range(seq_len):
        # 50 Hz USB serial timing with realistic jitter (15ms - 32ms)
        if rng.random() < 0.10:
            dt = float(rng.uniform(0.025, 0.036))
        else:
            dt = float(np.clip(rng.normal(0.020, 0.0025), 0.014, 0.028))
        elapsed_ms += int(round(dt * 1000.0))
        t = elapsed_ms / 1000.0

        # PPG updates (~2 Hz smoothed vitals tick or 1 Hz beat)
        is_ppg_tick = (i % 25 == 0) or (i == seq_len - 1)

        noise_a = rng.normal(0, 0.18, size=3)
        noise_g = rng.normal(0, 3.5, size=3)
        tremor_x = tremor_amp * math.sin(2 * math.pi * 4.8 * t + 0.3)
        tremor_y = tremor_amp * math.cos(2 * math.pi * 4.8 * t - 0.5)
        tremor_z = 0.7 * tremor_amp * math.sin(2 * math.pi * 4.3 * t)

        if class_idx == 0:  # Sitting (calm upright / slight lean)
            lean_x = float(rng.uniform(-1.6, 1.6))
            lean_y = float(rng.uniform(-1.2, 1.2))
            sit_dip = float(rng.uniform(-2.2, 0.0)) * math.exp(-((t - 0.7) ** 2) / 0.05) if rng.random() < 0.3 else 0.0
            ax = lean_x + 0.25 * math.sin(2 * math.pi * 0.6 * t) + tremor_x + noise_a[0]
            ay = lean_y + 0.20 * math.cos(2 * math.pi * 0.5 * t) + tremor_y + noise_a[1]
            az = math.sqrt(max(2.0, settings.GRAVITY_MS2**2 - lean_x**2 - lean_y**2)) + sit_dip + tremor_z + noise_a[2]
            gx, gy, gz = noise_g[0], noise_g[1], noise_g[2]
            hr = hr_base + float(rng.uniform(-2.0, 10.0)) + rng.normal(0, 2.0)
            spo2 = spo2_base + rng.normal(0, 0.4)
            rr = 60000.0 / max(45.0, hr) + rng.normal(0, 18.0)

        elif class_idx == 1:  # Standing (upright + sway or pre-fall instability)
            sway = float(rng.uniform(1.6, 3.4)) if is_pre_fall_instability else float(rng.uniform(0.15, 0.9))
            lean = float(rng.uniform(-1.5, 1.5))
            ax = lean + sway * math.sin(2 * math.pi * 1.1 * t) + tremor_x + noise_a[0]
            ay = sway * math.cos(2 * math.pi * 0.9 * t) + tremor_y + noise_a[1]
            az = math.sqrt(max(4.0, settings.GRAVITY_MS2**2 - lean**2)) + 0.5 * sway * math.sin(2 * math.pi * 1.4 * t) + tremor_z + noise_a[2]
            g_scale = 38.0 if is_pre_fall_instability else 8.0
            gx = g_scale * math.sin(2 * math.pi * 1.2 * t) + noise_g[0]
            gy = g_scale * 0.7 * math.cos(2 * math.pi * 1.0 * t) + noise_g[1]
            gz = noise_g[2]
            hr = (hr_base + 24.0 if is_pre_fall_instability else hr_base + float(rng.uniform(2.0, 14.0))) + rng.normal(0, 2.5)
            spo2 = (spo2_base - 1.5 if is_pre_fall_instability else spo2_base) + rng.normal(0, 0.4)
            rr = 60000.0 / max(45.0, hr) + rng.normal(0, 7.0 if is_pre_fall_instability else 16.0)

        elif class_idx == 2:  # Walking (rhythmic gait)
            f = gait_freq
            amp = float(rng.uniform(1.6, 4.2))
            ax = amp * math.sin(2 * math.pi * f * t) + tremor_x + noise_a[0]
            ay = 0.8 * amp * math.cos(2 * math.pi * f * t) + tremor_y + noise_a[1]
            az = settings.GRAVITY_MS2 * 0.94 + 2.2 * math.sin(4 * math.pi * f * t) + tremor_z + noise_a[2]
            gx = 45.0 * math.cos(2 * math.pi * f * t) + noise_g[0]
            gy = 35.0 * math.sin(2 * math.pi * f * t) + noise_g[1]
            gz = 20.0 * math.sin(2 * math.pi * f * t) + noise_g[2]
            hr = hr_base + float(rng.uniform(10.0, 28.0)) + rng.normal(0, 3.0)
            spo2 = spo2_base + rng.normal(0, 0.4)
            rr = 60000.0 / max(45.0, hr) + rng.normal(0, 12.0)

        elif class_idx == 3:  # Lying (already horizontal; calm or gentle turn)
            # Prime horizontal quaternion gently or smoothly settle
            roll_m = 1.8 * math.sin(2 * math.pi * 1.2 * t) if (is_restless_lying and 0.4 < t < 1.2) else 0.0
            ax = lie_g[0] + roll_m + noise_a[0]
            ay = lie_g[1] - 0.5 * roll_m + noise_a[1]
            az = lie_g[2] + noise_a[2]
            if i == 0:
                # Simulate prior transition into lying so Madgwick tracks horizontal orientation cleanly
                for _ in range(45):
                    preproc.madgwick.update(
                        float((rot_R @ lie_g)[0]),
                        float((rot_R @ lie_g)[1]),
                        float((rot_R @ lie_g)[2]),
                        0.0, 0.0, 0.0, 0.02,
                    )
            gx = (35.0 if is_restless_lying else 2.0) * math.sin(2 * math.pi * 1.2 * t) + noise_g[0]
            gy = noise_g[1]
            gz = noise_g[2]
            hr = hr_base + float(rng.uniform(-4.0, 8.0)) + rng.normal(0, 2.0)
            spo2 = spo2_base + rng.normal(0, 0.4)
            rr = 60000.0 / max(45.0, hr) + rng.normal(0, 20.0)

        else:  # class_idx == 4: Fall (upright -> freefall/rotation -> impact -> horizontal stillness)
            if t < impact_t - 0.25:
                ax, ay, az = 0.6 + noise_a[0], 0.4 + noise_a[1], settings.GRAVITY_MS2 + noise_a[2]
                gx, gy, gz = noise_g[0], noise_g[1], noise_g[2]
            elif t < impact_t:
                # Rapid drop / rotation onto side (90 deg in ~0.25s -> ~360 deg/s peak)
                ax, ay, az = 2.0 + noise_a[0], 1.5 + noise_a[1], 2.5 + noise_a[2]
                gx, gy, gz = 210.0, 175.0, 65.0
            elif t < impact_t + 0.22:
                peak_mag = float(rng.uniform(11.0, 17.5)) if is_slump_slow_fall else float(rng.uniform(16.0, 28.0))
                spike = peak_mag * math.exp(-((t - (impact_t + 0.07)) ** 2) / 0.004)
                dir_vec = lie_g / (np.linalg.norm(lie_g) + 1e-9)
                ax = lie_g[0] + dir_vec[0] * spike + noise_a[0]
                ay = lie_g[1] + dir_vec[1] * spike + noise_a[1]
                az = lie_g[2] + dir_vec[2] * spike + noise_a[2]
                gx = 190.0 * math.sin(18.0 * t) + noise_g[0]
                gy = -150.0 * math.cos(16.0 * t) + noise_g[1]
                gz = 70.0 + noise_g[2]
            else:
                # Post-impact horizontal stillness
                ax = lie_g[0] + noise_a[0] * 0.5
                ay = lie_g[1] + noise_a[1] * 0.5
                az = lie_g[2] + noise_a[2] * 0.5
                gx, gy, gz = noise_g[0] * 0.4, noise_g[1] * 0.4, noise_g[2] * 0.4

            hr = hr_base + float(rng.uniform(12.0, 32.0)) + rng.normal(0, 3.0)
            spo2 = spo2_base - float(rng.uniform(0.0, 1.5)) + rng.normal(0, 0.4)
            rr = 60000.0 / max(45.0, hr) + rng.normal(0, 12.0)

        # Hard-negative wrist gesture (high accel spike + upright recovery)
        if is_hard_negative_gesture:
            if 0.60 < t < 0.95:
                spike_hn = float(rng.uniform(14.0, 24.0)) * math.exp(-((t - 0.78) ** 2) / 0.004)
                ax += spike_hn
                ay += 0.5 * spike_hn
                gx += 220.0 * math.sin(20.0 * t)
                gy += -170.0 * math.cos(18.0 * t)
            elif t >= 0.95:
                ax += 3.0 * math.sin(2 * math.pi * 3.2 * t)
                ay += 2.6 * math.cos(2 * math.pi * 3.2 * t)

        a_vec = rot_R @ np.array([ax, ay, az], dtype=np.float64)
        g_vec = rot_R @ np.array([gx, gy, gz], dtype=np.float64)

        pkt = RawSensorPacket(
            device_id=f"subj_{subject_id}",
            timestamp_ms=elapsed_ms,
            ax=float(a_vec[0]),
            ay=float(a_vec[1]),
            az=float(a_vec[2]),
            gx=float(g_vec[0]),
            gy=float(g_vec[1]),
            gz=float(g_vec[2]),
            temp_c=34.8,
            hr_bpm=float(hr) if is_ppg_tick else None,
            spo2_pct=float(spo2) if is_ppg_tick else None,
            rr_interval_ms=float(rr) if is_ppg_tick else None,
            sos_pressed=False,
            unit_mode="ms2_deg",
        )
        preproc.process_packet(pkt)

    x_win, dt_win, _ = preproc.get_current_window()
    return x_win, dt_win, float(risk_target)


def generate_subject_disjoint_dataset(
    train_subjects: list[int] | None = None,
    val_subjects: list[int] | None = None,
    test_subjects: list[int] | None = None,
    windows_per_subject_per_class: int = 16,
    seed: int = 2026,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Generate a strict Subject-Disjoint 50 Hz multi-rate dataset."""
    if train_subjects is None:
        train_subjects = list(range(1, 13))
    if val_subjects is None:
        val_subjects = [13, 14, 15]
    if test_subjects is None:
        test_subjects = [16, 17, 18, 19, 20]

    rng = np.random.default_rng(seed)
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for split_name, subj_list in [
        ("train", train_subjects),
        ("val", val_subjects),
        ("test", test_subjects),
    ]:
        xs, dts, ys, risks = [], [], [], []
        is_train = split_name == "train"
        for sid in subj_list:
            for c_idx in range(5):
                count = (6 if c_idx == 4 else 18) if split_name == "test" else windows_per_subject_per_class
                for _ in range(count):
                    x_w, dt_w, r_t = synthesize_trial_window(
                        class_idx=c_idx,
                        subject_id=sid,
                        rng=rng,
                        apply_so3_aug=is_train,
                    )
                    xs.append(x_w)
                    dts.append(dt_w)
                    ys.append(c_idx)
                    risks.append(r_t)

        splits[split_name] = (
            np.stack(xs, axis=0).astype(np.float32),
            np.stack(dts, axis=0).astype(np.float32),
            np.array(ys, dtype=np.int64),
            np.array(risks, dtype=np.float32),
        )

    return splits


def load_sisfall_directory(
    sisfall_root: Path, max_files: int = 300
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Adapter for the public SisFall dataset directory (downsampled 200Hz -> 50Hz)."""
    txt_files = sorted(sisfall_root.rglob("*.txt"))[:max_files]
    if not txt_files:
        raise FileNotFoundError(f"No SisFall .txt files found under {sisfall_root}")

    rng = np.random.default_rng(42)
    subj_map: dict[str, list[tuple[np.ndarray, np.ndarray, int, float]]] = {}

    accel_scale = (2.0 * 16.0 * settings.GRAVITY_MS2) / (2**13)
    gyro_scale = (2.0 * 2000.0) / (2**16)

    for fpath in txt_files:
        parts = fpath.stem.split("_")
        if len(parts) < 2:
            continue
        code, subj = parts[0].upper(), parts[1].upper()
        if code.startswith("F"):
            c_idx, risk_t = 4, 0.95
        elif code in ("D01", "D02", "D03", "D04"):
            c_idx, risk_t = 2, 0.08
        elif code in ("D07", "D08", "D09", "D10"):
            c_idx, risk_t = 0, 0.05
        elif code in ("D11", "D12", "D13"):
            c_idx, risk_t = 3, 0.05
        else:
            c_idx, risk_t = 1, 0.05

        raw_lines = []
        for line in fpath.read_text(errors="ignore").splitlines():
            line = line.strip().rstrip(";")
            if not line:
                continue
            vals = [float(v.strip()) for v in line.split(",")[:6] if v.strip()]
            if len(vals) == 6:
                raw_lines.append(vals)
        if len(raw_lines) < 400:
            continue

        arr = np.array(raw_lines, dtype=np.float64)[::4]  # 200Hz -> 50Hz
        preproc = DeviceStreamPreprocessor(device_id=subj)
        for i in range(min(len(arr), settings.WINDOW_SIZE)):
            is_ppg = (i % 25 == 0)
            hr = (112.0 if c_idx == 4 else 76.0) + rng.normal(0, 2.0) if is_ppg else None
            pkt = RawSensorPacket(
                device_id=subj,
                timestamp_ms=i * 20,
                ax=float(arr[i, 0] * accel_scale),
                ay=float(arr[i, 1] * accel_scale),
                az=float(arr[i, 2] * accel_scale),
                gx=float(arr[i, 3] * gyro_scale),
                gy=float(arr[i, 4] * gyro_scale),
                gz=float(arr[i, 5] * gyro_scale),
                hr_bpm=hr,
                spo2_pct=97.5 if is_ppg else None,
                unit_mode="ms2_deg",
            )
            preproc.process_packet(pkt)

        if len(preproc.feature_buffer) == settings.WINDOW_SIZE:
            x_w, dt_w, _ = preproc.get_current_window()
            subj_map.setdefault(subj, []).append((x_w, dt_w, c_idx, risk_t))

    subjects = sorted(subj_map.keys())
    n = len(subjects)
    n_train = max(1, int(0.7 * n))
    n_val = max(1, int(0.15 * n))
    split_subjs = {
        "train": subjects[:n_train],
        "val": subjects[n_train : n_train + n_val],
        "test": subjects[n_train + n_val :] or subjects[-1:],
    }

    out = {}
    for sname, slist in split_subjs.items():
        items = [item for s in slist for item in subj_map.get(s, [])]
        out[sname] = (
            np.stack([it[0] for it in items]).astype(np.float32),
            np.stack([it[1] for it in items]).astype(np.float32),
            np.array([it[2] for it in items], dtype=np.int64),
            np.array([it[3] for it in items], dtype=np.float32),
        )
    return out


class MultiRateWearableDataset(Dataset):
    """PyTorch Dataset wrapping (x_norm, dt, y_class, y_risk, x_raw)."""

    def __init__(
        self,
        x_norm: np.ndarray,
        dt: np.ndarray,
        y_class: np.ndarray,
        y_risk: np.ndarray,
        x_raw: np.ndarray,
    ):
        self.x_norm = torch.from_numpy(x_norm).float()
        self.dt = torch.from_numpy(dt).float()
        self.y_class = torch.from_numpy(y_class).long()
        self.y_risk = torch.from_numpy(y_risk).float()
        self.x_raw = torch.from_numpy(x_raw).float()

    def __len__(self) -> int:
        return len(self.y_class)

    def __getitem__(self, idx: int):
        return (
            self.x_norm[idx],
            self.dt[idx],
            self.y_class[idx],
            self.y_risk[idx],
            self.x_raw[idx],
        )
