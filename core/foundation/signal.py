# -*- coding: utf-8 -*-
"""一维信号：移动平均、局部中值滤波、短暂缺失插值、最长连续段、连续段切分、截尾均值、运动能量与活动区间的唯一实现。

数值口径沿用合并前各调用方的实现；调用方之间的差异（窗口奇数化、输出 dtype）写成参数。
"""

from __future__ import annotations

import numpy as np


def smooth_1d(x: np.ndarray, k: int, *, odd: bool = True, dtype=np.float32) -> np.ndarray:
    """``mode="same"`` 的移动平均。

    - ``odd=True``：偶数窗口加 1；``k <= 1``、空输入或样本少于窗口时原样返回副本。
    - ``dtype=np.float32``：输入与输出都转成 float32（比对、技术指标的切分用）。
    - ``dtype=None``：不转换 dtype，样本不足时返回输入本身（考试裁剪的能量平滑用）。
    """
    k = int(k)
    if dtype is None:
        if k < 2 or x.size < k:
            return x
        kernel = np.ones(k, dtype=np.float32) / float(k)
        return np.convolve(x, kernel, mode="same")
    if k <= 1 or x.size == 0:
        return x.astype(dtype, copy=True)
    if odd and k % 2 == 0:
        k += 1
    if x.size < k:
        return x.astype(dtype, copy=True)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(x.astype(dtype), kernel, mode="same").astype(dtype)


def median_filter_1d(arr: np.ndarray, k: int = 3) -> np.ndarray:
    """对有限值做局部中值滤波以抑制单帧抖动；窗口内至少有 2 个有限值时取中位数。"""
    n = len(arr)
    out = arr.copy()
    half = k // 2
    for i in range(n):
        win = arr[max(0, i - half) : min(n, i + half + 1)]
        fin = win[np.isfinite(win)]
        if len(fin) >= 2:
            out[i] = float(np.median(fin))
    return out


def interpolate_short_gaps(arr: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """仅对不超过 max_gap 帧的短暂缺失做线性插值，长缺口保留 NaN。"""
    out = arr.copy()
    n = len(out)
    fin = np.isfinite(out)
    if fin.sum() < 2:
        return out
    i = 0
    while i < n:
        if fin[i]:
            i += 1
            continue
        j = i
        while j < n and not fin[j]:
            j += 1
        gap = j - i
        if i > 0 and j < n and gap <= max_gap:
            out[i:j] = np.linspace(out[i - 1], out[j], gap + 2)[1:-1]
        i = j
    return out


def longest_segment(mask: np.ndarray) -> tuple[int, int] | None:
    """最长的连续 True 段 ``(start, end)``，两端都含；等长时取最早的一段；没有 True 返回 None。"""
    if mask.size == 0:
        return None

    best_s: int | None = None
    best_e: int | None = None
    i = 0
    n = int(mask.size)
    while i < n:
        if not bool(mask[i]):
            i += 1
            continue
        s = i
        i += 1
        while i < n and bool(mask[i]):
            i += 1
        e = i - 1
        if best_s is None or (e - s) > (best_e - best_s):  # type: ignore[operator]
            best_s, best_e = s, e
    if best_s is None or best_e is None:
        return None
    return int(best_s), int(best_e)


def contiguous_runs(indices) -> list[np.ndarray]:
    """把升序帧号切成相邻差为 1 的若干段。"""
    if len(indices) == 0:
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def trimmed_mean(scores: list[float]) -> float:
    """均值；不少于 3 个样本时去掉一个最小值和一个最大值。空列表为 0。"""
    if not scores:
        return 0.0
    if len(scores) >= 3:
        xs = sorted(float(s) for s in scores)
        xs = xs[1:-1]  # drop min/max
        return float(sum(xs) / max(1, len(xs)))
    return float(sum(scores) / len(scores))


def motion_energy(seq: np.ndarray) -> np.ndarray:
    """相邻帧的 RMS 位移，``(T, D)`` → ``(T-1,)``；输入须为有限值。"""
    d = np.diff(seq, axis=0)
    return np.sqrt(np.mean(d * d, axis=1))


def masked_motion_energy(features: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """相邻帧共同可见关节的 RMS 位移，``(T, J, D)`` → ``(T-1,)``；无掩码时与 ``motion_energy`` 一致。"""
    raw = np.asarray(features)
    t = int(raw.shape[0]) if raw.ndim >= 1 else 0
    if t <= 1:
        return np.zeros((0,), dtype=np.float32)
    if valid_mask is None:
        return motion_energy(raw.reshape(t, -1))
    vm = np.asarray(valid_mask)
    if vm.dtype != np.bool_:
        raise ValueError(f"valid_mask 必须为 bool 布尔掩码，实际 dtype={vm.dtype}")
    if raw.ndim != 3:
        raise ValueError(f"传入 valid_mask 时特征必须为 (T, J, D)，实际 {raw.shape}")
    if vm.shape != raw.shape[:2]:
        raise ValueError(f"valid_mask 形状 {vm.shape} 与特征 {raw.shape[:2]} 不一致")
    feat = raw.astype(np.float32, copy=False)
    both = vm[:-1] & vm[1:]
    diff = feat[1:] - feat[:-1]
    sq_joint = np.sum(diff * diff, axis=2, dtype=np.float32)
    both_cnt = np.count_nonzero(both, axis=1)
    sq_sum = np.sum(np.where(both, sq_joint, np.float32(0.0)), axis=1, dtype=np.float32)
    denom = np.where(both_cnt > 0, both_cnt * int(feat.shape[2]), 1).astype(np.float32)
    return np.where(both_cnt > 0, np.sqrt(sq_sum / denom), np.float32(0.0)).astype(
        np.float32, copy=False
    )


def frame_pair_motion_energy(
    prev: np.ndarray,
    curr: np.ndarray,
    prev_mask: np.ndarray | None = None,
    curr_mask: np.ndarray | None = None,
) -> float:
    """相邻单帧对 ``(J, D)`` 的共同可见关节 RMS 位移（复用 ``masked_motion_energy`` 同一定义）。"""
    pair = np.stack(
        (np.asarray(prev, dtype=np.float32), np.asarray(curr, dtype=np.float32)), axis=0
    )
    if prev_mask is None and curr_mask is None:
        return float(masked_motion_energy(pair, None)[0])
    n_joints = int(pair.shape[1])
    pm = (
        np.ones((n_joints,), dtype=bool)
        if prev_mask is None
        else np.asarray(prev_mask, dtype=bool).reshape(n_joints)
    )
    cm = (
        np.ones((n_joints,), dtype=bool)
        if curr_mask is None
        else np.asarray(curr_mask, dtype=bool).reshape(n_joints)
    )
    return float(masked_motion_energy(pair, np.stack((pm, cm), axis=0))[0])


def find_active_range(energy: np.ndarray, pad: int = 10) -> tuple[int, int]:
    """按运动能量取最活跃的连续段，返回原始帧号 ``(start, end)``。

    能量先做 9 点移动平均（样本不足 9 个时不平滑），高于 70 分位的帧算活跃；
    能量第 i 项对应帧 i→i+1 的变化，结果两端各外扩 ``pad`` 帧。
    """
    if energy.size == 0:
        return 0, 0

    k = 9
    if energy.size >= k:
        kernel = np.ones(k, dtype=np.float32) / k
        e = np.convolve(energy, kernel, mode="same")
    else:
        e = energy

    thr = float(np.percentile(e, 70))
    active = e > thr
    if not active.any():
        return 0, int(energy.size)  # energy is T-1

    best_s = best_e = 0
    cur_s = None
    for i, on in enumerate(active.tolist()):
        if on and cur_s is None:
            cur_s = i
        if (not on) and cur_s is not None:
            cur_e = i - 1
            if (cur_e - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, cur_e
            cur_s = None
    if cur_s is not None:
        cur_e = int(active.size - 1)
        if (cur_e - cur_s) > (best_e - best_s):
            best_s, best_e = cur_s, cur_e

    start = max(0, best_s - pad)
    end = min(int(active.size), best_e + 1 + pad)
    return start, end
