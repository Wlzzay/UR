"""
HMOG motion-only：读取 Accelerometer.csv / Gyroscope.csv / Magnetometer.csv，
对齐、滑窗、重采样为固定长度。三传感器原始时序直接送入深度模型，不做人工特征工程。
- 9 通道（ax,ay,az, gx,gy,gz, mx,my,mz）；若 Magnetometer.csv 缺失则退回 6 通道。
- 兼容两种 HMOG 目录结构：root/uid/session/ 与 root/uid/uid/session/。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# CSV 无表头；列: 0=时间戳(ms), 3,4,5 = x,y,z
def _read_motion_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """返回 (timestamps_ms, values Nx3)。"""
    ts_list: list[float] = []
    vals: list[list[float]] = []
    with open(path, "r", newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                t = float(row[0])
                x, y, z = float(row[3]), float(row[4]), float(row[5])
            except ValueError:
                continue
            ts_list.append(t)
            vals.append([x, y, z])
    if not ts_list:
        return np.array([], dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    ts = np.array(ts_list, dtype=np.float64)
    v = np.array(vals, dtype=np.float64)
    return ts, v


def _dedupe_time_average(t: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """同一时间戳多行时取均值（便于插值）。"""
    if len(t) == 0:
        return t, v
    order = np.argsort(t)
    t, v = t[order], v[order]
    uniq_t: list[float] = []
    sums = []
    counts = []
    cur_t = t[0]
    s = v[0].copy()
    c = 1
    for i in range(1, len(t)):
        if t[i] == cur_t:
            s += v[i]
            c += 1
        else:
            uniq_t.append(cur_t)
            sums.append(s / c)
            cur_t = t[i]
            s = v[i].copy()
            c = 1
    uniq_t.append(cur_t)
    sums.append(s / c)
    return np.array(uniq_t, dtype=np.float64), np.stack(sums, axis=0)


def _interp3(t_ref: np.ndarray, t_src: np.ndarray, v_src: np.ndarray) -> np.ndarray:
    """将 v_src (N,3) 在 t_ref 上三轴线性插值，返回 (len(t_ref), 3)。"""
    t_src, v_src = _dedupe_time_average(t_src, v_src)
    cols = [np.interp(t_ref, t_src, v_src[:, i]) for i in range(3)]
    return np.stack(cols, axis=1)


def align_sensors(
    acc_path: Path,
    gyro_path: Path,
    mag_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    以 Acc 时间戳为主轴，对 Gyro（必选）和 Mag（可选）做线性插值对齐。
    - 三传感器均存在 → 返回 (t, (N,9))：ax,ay,az, gx,gy,gz, mx,my,mz
    - Mag 缺失/无数据 → 返回 (t, (N,6))：ax,ay,az, gx,gy,gz
    - Acc/Gyro 无重叠 → 返回 None
    """
    t_a, v_a = _read_motion_csv(acc_path)
    t_g, v_g = _read_motion_csv(gyro_path)
    if len(t_a) < 2 or len(t_g) < 2:
        return None
    t_g, v_g = _dedupe_time_average(t_g, v_g)

    # 确定 Acc+Gyro 共同时间范围
    t_min = max(t_a.min(), t_g.min())
    t_max = min(t_a.max(), t_g.max())
    if t_max - t_min < 100:
        return None
    mask = (t_a >= t_min) & (t_a <= t_max)
    t_a = t_a[mask]
    v_a = v_a[mask]
    if len(t_a) < 2:
        return None

    gyro_interp = _interp3(t_a, t_g, v_g)

    # 尝试读取磁力计
    use_mag = False
    if mag_path is not None and mag_path.is_file():
        t_m, v_m = _read_motion_csv(mag_path)
        if len(t_m) >= 2:
            # 进一步缩小到 Mag 覆盖范围
            t_min2 = max(t_a.min(), t_m.min())
            t_max2 = min(t_a.max(), t_m.max())
            if t_max2 - t_min2 >= 100:
                mask2 = (t_a >= t_min2) & (t_a <= t_max2)
                t_a2 = t_a[mask2]
                if len(t_a2) >= 2:
                    mag_interp = _interp3(t_a2, t_m, v_m)
                    v_a = v_a[mask2]
                    gyro_interp = gyro_interp[mask2]
                    t_a = t_a2
                    merged = np.concatenate([v_a, gyro_interp, mag_interp], axis=1)
                    use_mag = True

    if not use_mag:
        merged = np.concatenate([v_a, gyro_interp], axis=1)

    return t_a, merged.astype(np.float32)


def align_acc_gyro(acc_path: Path, gyro_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """向后兼容别名，等价于 align_sensors(acc, gyro, mag=None)，固定返回 6ch。"""
    return align_sensors(acc_path, gyro_path, mag_path=None)


def resample_window(values: np.ndarray, target_len: int) -> np.ndarray:
    """
    values: (n, C)，C 可为 6 或 9，按均匀时间轴重采样到 target_len 个点。
    返回 (C, target_len) 供 Conv1d 消费。
    """
    n, c = values.shape
    if n == 0:
        return np.zeros((c, target_len), dtype=np.float32)
    if n == 1:
        return np.repeat(values.T, target_len, axis=1).astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=n)
    x_new = np.linspace(0.0, 1.0, num=target_len)
    out = np.empty((c, target_len), dtype=np.float32)
    for ch in range(c):
        out[ch] = np.interp(x_new, x_old, values[:, ch]).astype(np.float32)
    return out


def sliding_windows(
    times: np.ndarray,
    values: np.ndarray,
    window_ms: float = 2000.0,
    step_ms: float = 1000.0,
    min_points: int = 4,
) -> list[np.ndarray]:
    """返回每个窗的 (n_i, C) 原始采样（可变长度），C 为实际通道数（6 或 9）。"""
    if len(times) < min_points:
        return []
    t0 = times.min()
    t1 = times.max()
    windows: list[np.ndarray] = []
    start = t0
    while start + window_ms <= t1 + 1e-6:
        end = start + window_ms
        m = (times >= start) & (times < end)
        seg = values[m]
        if seg.shape[0] >= min_points:
            windows.append(seg)
        start += step_ms
    return windows


def _session_dirs_under(base: Path, uid: str) -> list[Path]:
    """
    在 base 下枚举 session 子目录：优先 {uid}_session_*；若无则退回任意 *_session_*
    （兼容个别用户目录名与 session 前缀不一致，如 207969/207696_session_*）。
    """
    prefix = f"{uid}_session_"
    dirs = [d for d in base.iterdir() if d.is_dir()]
    standard = sorted(d for d in dirs if d.name.startswith(prefix))
    if standard:
        return list(standard)
    return sorted(d for d in dirs if "_session_" in d.name)


def list_sessions_for_user(data_root: Path, uid: str) -> list[Path]:
    """
    兼容两种 HMOG 目录结构，自动识别 session 文件夹：
    - root/uid/uid/uid_session_*/   (原始 HMOG 双层结构)
    - root/uid/uid_session_*/       (扁平结构)
    """
    user_dir = data_root / uid
    if not user_dir.is_dir():
        return []
    inner = user_dir / uid
    if inner.is_dir():
        sessions = _session_dirs_under(inner, uid)
        if sessions:
            return sessions
    return _session_dirs_under(user_dir, uid)


def discover_user_ids(data_root: Path) -> list[str]:
    """枚举 data_root 下所有有效用户 ID（目录名为纯数字且能找到至少一个 session）。"""
    ids: list[str] = []
    for p in sorted(data_root.iterdir()):
        if not p.is_dir() or not p.name.isdigit():
            continue
        if list_sessions_for_user(data_root, p.name):
            ids.append(p.name)
    return ids


def session_to_windows(
    session_dir: Path,
    window_ms: float,
    step_ms: float,
    fixed_len: int,
) -> list[np.ndarray]:
    """
    返回该 session 下所有窗，形状均为 (9, fixed_len)。
    Magnetometer.csv 缺失或无效时，磁力计三个通道补零，保证同一批次
    不会因 6/9 通道混用而无法堆叠。
    """
    acc = session_dir / "Accelerometer.csv"
    gyro = session_dir / "Gyroscope.csv"
    mag = session_dir / "Magnetometer.csv"
    if not acc.is_file() or not gyro.is_file():
        return []
    aligned = align_sensors(acc, gyro, mag_path=mag if mag.is_file() else None)
    if aligned is None:
        return []
    times, vals = aligned
    if vals.shape[1] == 6:
        vals = np.pad(vals, ((0, 0), (0, 3)), mode="constant")
    raw_wins = sliding_windows(times, vals, window_ms=window_ms, step_ms=step_ms)
    out: list[np.ndarray] = []
    for w in raw_wins:
        out.append(resample_window(w, fixed_len))
    return out


@dataclass
class WindowItem:
    x: np.ndarray  # (9, L)；缺失磁力计时末三个通道为 0
    y: int  # 0 genuine, 1 impostor


class HmogWindowDataset(Dataset):
    def __init__(self, items: list[WindowItem]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        it = self.items[idx]
        x = torch.from_numpy(it.x.copy())
        y = torch.tensor(it.y, dtype=torch.long)
        return x, y


def build_window_items(
    data_root: Path,
    target_user: str,
    impostor_users: list[str],
    window_ms: float = 2000.0,
    step_ms: float = 1000.0,
    fixed_len: int = 64,
    max_windows_per_session: int | None = 200,
) -> tuple[list[WindowItem], list[WindowItem]]:
    """
    从目标用户 session 收集 genuine，从其他用户 session 收集 impostor。
    可选限制每 session 最大窗数以控制规模。
    划分：优先按 session 切 train/val；若仅 1 个 session，则按窗口顺序 80/20 切分（最小演示用）。
    """
    train_items: list[WindowItem] = []
    val_items: list[WindowItem] = []

    def append_windows(wins: list[np.ndarray], label: int, bucket: list[WindowItem]) -> None:
        for w in wins:
            bucket.append(WindowItem(x=w, y=label))

    def add_user(uid: str, label: int, train_ratio: float = 0.8) -> None:
        sessions = list_sessions_for_user(data_root, uid)
        if not sessions:
            return
        n = len(sessions)
        if n == 1:
            sd = sessions[0]
            wins = session_to_windows(sd, window_ms, step_ms, fixed_len)
            if max_windows_per_session is not None and len(wins) > max_windows_per_session:
                wins = wins[: max_windows_per_session]
            if not wins:
                return
            if len(wins) == 1:
                # 仅 1 窗时 train/val 无法划分，放入 train 并复制 1 条到 val 以保证可训练（演示用）
                append_windows(wins, label, train_items)
                append_windows(wins, label, val_items)
                return
            split_i = max(1, int(len(wins) * train_ratio))
            append_windows(wins[:split_i], label, train_items)
            append_windows(wins[split_i:], label, val_items)
            return

        split = max(1, int(n * train_ratio))
        train_sess = sessions[:split]
        val_sess = sessions[split:] if split < n else []

        for sd in train_sess:
            wins = session_to_windows(sd, window_ms, step_ms, fixed_len)
            if max_windows_per_session is not None and len(wins) > max_windows_per_session:
                wins = wins[: max_windows_per_session]
            append_windows(wins, label, train_items)
        for sd in val_sess:
            wins = session_to_windows(sd, window_ms, step_ms, fixed_len)
            if max_windows_per_session is not None and len(wins) > max_windows_per_session:
                wins = wins[: max_windows_per_session]
            append_windows(wins, label, val_items)

    add_user(target_user, label=0, train_ratio=0.8)
    for u in impostor_users:
        if u == target_user:
            continue
        add_user(u, label=1, train_ratio=0.8)

    return train_items, val_items
