"""从肢体离开和返回信号识别有明确边界的运动事件。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

PEAK_LEADING_SECONDS = 0.25
PEAK_PLATEAU_RATIO = 0.85


class EventConfig(Protocol):
    min_valid: int
    min_motion_seconds: float
    max_gap_seconds: float
    return_distance: float


@dataclass(frozen=True)
class MotionEvent:
    """一次观测到的运动；held 表示尚未观察到返回。"""

    start: int
    peak: int
    end: int
    ending: str


@dataclass(frozen=True)
class EventPolicy:
    """区分已批准的起点和返回边界，不改变姿势质量标准。"""

    start_at_rest: bool = False
    inclusive_return: bool = False
    allow_held: bool = True
    hold_seconds: float = 0.3
    max_gap_seconds: float | None = None
    rearm_after_gap: bool = True
    max_onset_seconds: float | None = None
    leading_peak_seconds: float | None = None
    peak_plateau_ratio: float = PEAK_PLATEAU_RATIO


def leading_arc_mask(
    indices: np.ndarray,
    values: np.ndarray,
    thresh: float,
    times: np.ndarray,
    *,
    leading_seconds: float = PEAK_LEADING_SECONDS,
) -> np.ndarray:
    """返回首次到达峰值平台带后前沿区间内的布尔掩码，隔离长滞留尾端微抖。"""
    if len(indices) == 0:
        return np.zeros(0, dtype=bool)
    plateau = indices[values >= thresh]
    t_plateau = float(times[plateau[0]]) if plateau.size else float(times[indices[0]])
    keep = times[indices] <= t_plateau + leading_seconds + 1e-9
    if not keep.any():
        keep[0] = True
    return keep


def leading_plateau_peak(
    signal: np.ndarray,
    times: np.ndarray,
    indices: np.ndarray,
    *,
    base: float = 0.0,
    plateau_ratio: float = PEAK_PLATEAU_RATIO,
    leading_seconds: float = PEAK_LEADING_SECONDS,
) -> int:
    """在首次到达峰值平台的前沿区间内定峰，防止长滞留尾端微抖将峰值拉向收手初期。"""
    raw_peak = int(indices[int(np.argmax(signal[indices]))])
    peak_val = float(signal[raw_peak])
    if not np.isfinite(peak_val) or peak_val <= base:
        return raw_peak
    plateau_thresh = base + plateau_ratio * (peak_val - base)
    keep = leading_arc_mask(
        indices,
        signal[indices],
        plateau_thresh,
        times,
        leading_seconds=leading_seconds,
    )
    leading = indices[keep]
    return int(leading[int(np.argmax(signal[leading]))])


def _onset_index(
    signal: np.ndarray,
    times: np.ndarray,
    index: int,
    rest: int,
    fall: float,
    policy: EventPolicy,
) -> int:
    """按策略确定事件起点：起动回溯仅追到离开回落阈值后的有限连续起动段，不跨长停顿。"""
    if not policy.start_at_rest:
        return index
    if policy.max_onset_seconds is None:
        return rest
    k = index
    while k > rest + 1:
        prev = k - 1
        if times[index] - times[prev] > policy.max_onset_seconds + 1e-9:
            break
        val = signal[prev]
        if not np.isfinite(val):
            break
        if val <= fall if policy.inclusive_return else val < fall:
            break
        k = prev
    return k


def _observed_event(
    signal: np.ndarray,
    times: np.ndarray,
    start: int,
    end: int,
    ending: str,
    cfg: EventConfig,
    forward: np.ndarray | None,
    downward: np.ndarray | None,
    *,
    base: float = 0.0,
    policy: EventPolicy | None = None,
) -> MotionEvent | None:
    observed = np.arange(start, end + 1)
    observed = observed[np.isfinite(signal[observed])]
    if len(observed) < cfg.min_valid or times[end] - times[start] < cfg.min_motion_seconds:
        return None
    if policy is not None and policy.leading_peak_seconds is not None:
        peak = leading_plateau_peak(
            signal,
            times,
            observed,
            base=base,
            plateau_ratio=policy.peak_plateau_ratio,
            leading_seconds=policy.leading_peak_seconds,
        )
    else:
        peak = int(observed[np.argmax(signal[observed])])
    if forward is not None and downward is not None:
        if not np.isfinite(downward[peak]) or downward[peak] > forward[peak]:
            return None
    return MotionEvent(start, peak, end, ending)


def _held_end(
    signal: np.ndarray,
    times: np.ndarray,
    start: int,
    last: int,
    rise: float,
    cfg: EventConfig,
    policy: EventPolicy,
) -> int | None:
    for first in range(start, last):
        end = int(np.searchsorted(times, times[first] + policy.hold_seconds))
        if end > last:
            break
        window = signal[first : end + 1]
        if (
            np.isfinite(window).all()
            and np.min(window) > rise
            and np.ptp(window) <= cfg.return_distance / 2
        ):
            # 外层扫描已保证 start..last 全程未回落至 fall 且无超 max_gap 断档；
            # 确认持续停住后直接延伸至 last，避免单帧缺检或 (fall, rise] 缓松提前截断滞留时长。
            return last
    return None


def _baseline_level(signal: np.ndarray, baseline: np.ndarray, base: float | None) -> float:
    if base is not None:
        return float(base)
    if len(baseline) and np.isfinite(signal[baseline]).any():
        return float(np.nanmedian(signal[baseline]))
    return 0.0


@dataclass(frozen=True)
class _EventTarget:
    signal: np.ndarray
    times: np.ndarray
    cfg: EventConfig
    forward: np.ndarray | None
    downward: np.ndarray | None
    base: float
    policy: EventPolicy


def _append_observed(
    events: list[MotionEvent], ctx: _EventTarget, start: int, end: int, ending: str
) -> None:
    event = _observed_event(
        ctx.signal,
        ctx.times,
        start,
        end,
        ending,
        ctx.cfg,
        ctx.forward,
        ctx.downward,
        base=ctx.base,
        policy=ctx.policy,
    )
    if event is not None:
        events.append(event)


def _has_ret_rise(
    return_signal: np.ndarray | None, start: int, end: int, settle_mid: float
) -> bool:
    if return_signal is None:
        return False
    seg_ret = return_signal[start : end + 1]
    return bool(np.isfinite(seg_ret).any() and np.nanmax(seg_ret) > settle_mid)


def excursion_events(
    signal: np.ndarray,
    times: np.ndarray,
    baseline: np.ndarray,
    cfg: EventConfig,
    *,
    rise: float,
    fall: float,
    policy: EventPolicy,
    forward: np.ndarray | None = None,
    downward: np.ndarray | None = None,
    return_signal: np.ndarray | None = None,
    base: float | None = None,
    drift_mask: np.ndarray | None = None,
) -> list[MotionEvent]:
    """识别往返与末尾保持，缺帧后的起点按明确的既有策略处理。

    forward/downward 为相对初始护位的位移；直拳用二者排除向下放手，
    其他动作不提供方向约束。起止阈值由使用方的明确策略提供。
    """
    events: list[MotionEvent] = []
    last = rest = int(baseline[-1])
    ctx = _EventTarget(
        signal, times, cfg, forward, downward, _baseline_level(signal, baseline, base), policy
    )
    settle_mid = 0.5 * (rise + fall)
    start: int | None = None
    armed, need_ret_rise, ret_risen, drift_gap_only = True, False, False, False
    max_gap = cfg.max_gap_seconds if policy.max_gap_seconds is None else policy.max_gap_seconds
    for index in range(last + 1, len(signal)):
        value = signal[index]
        if not np.isfinite(value):
            if drift_mask is None or not bool(drift_mask[index]):
                drift_gap_only = False
            if times[index] - times[last] > max_gap:
                if (
                    start is not None
                    and drift_gap_only
                    and np.isfinite(signal[last])
                    and signal[last] < rise
                ):
                    _append_observed(events, ctx, start, last, "returned")
                start, ret_risen, need_ret_rise = None, False, False
                armed = not policy.rearm_after_gap
            continue
        drift_gap_only = True
        sig_returned = value <= fall if policy.inclusive_return else value < fall
        ret_val = float(return_signal[index]) if return_signal is not None else float("nan")
        has_ret = np.isfinite(ret_val)
        ret_returned = has_ret and (ret_val <= fall if policy.inclusive_return else ret_val < fall)
        if start is None:
            if sig_returned:
                armed, rest, need_ret_rise = True, index, False
            elif ret_returned:
                need_ret_rise = bool(need_ret_rise or not armed or value > rise)
                armed, rest = True, index
            elif need_ret_rise and not (has_ret and ret_val > rise):
                rest = index
            elif value > rise and armed:
                start = _onset_index(signal, times, index, rest, fall, policy)
                armed, need_ret_rise = False, False
                ret_risen = _has_ret_rise(return_signal, start, index, settle_mid)
        else:
            if has_ret and ret_val > settle_mid:
                ret_risen = True
            closed_by_ret = ret_risen and ret_returned
            if sig_returned or closed_by_ret:
                _append_observed(events, ctx, start, index, "returned")
                start, armed, rest, ret_risen = None, True, index, False
                need_ret_rise = bool(closed_by_ret and not sig_returned)
        last = index
    if start is not None and policy.allow_held:
        end = _held_end(signal, times, start, last, rise, cfg, policy)
        if end is not None:
            _append_observed(events, ctx, start, end, "held")
    return events


def nearest_valid_index(
    valid_mask: np.ndarray,
    idx: int,
    step: int,
    times: np.ndarray,
    max_gap_s: float = 0.15,
) -> int | None:
    """在有限时间窗内沿指定步长寻找最近的有效帧下标。"""
    j, n = idx + step, len(times)
    while 0 <= j < n and abs(float(times[j]) - float(times[idx])) <= max_gap_s:
        if bool(valid_mask[j]):
            return j
        j += step
    return None


def point_to_segment_ratio(
    points: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    scale: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """计算二维点到线段（按身体尺度归一化）的距离；无效帧返回 inf。"""
    dist = np.full(len(points), np.inf, dtype=float)
    if not valid.any():
        return dist
    a = seg_a[valid].astype(float)
    b = seg_b[valid].astype(float)
    p = points[valid].astype(float)
    ab = b - a
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    proj = np.clip(np.sum((p - a) * ab, axis=1) / ab2, 0.0, 1.0)
    dist[valid] = np.linalg.norm(p - (a + proj[:, None] * ab), axis=1) / scale[valid]
    return dist


def _independent_frames(
    ext: np.ndarray, fall: float, start: int, end: int, overlap_any: np.ndarray
) -> int:
    span = np.arange(start, end + 1)
    return int((np.isfinite(ext[span]) & (ext[span] > fall) & ~overlap_any[span]).sum())


def is_nested_overlap_event(
    ev: MotionEvent,
    opp_events: list[MotionEvent],
    ext: np.ndarray,
    opp_ext: np.ndarray,
    *,
    rise: float,
    fall: float,
    near_opp: np.ndarray,
    overlap_any: np.ndarray,
    drift: np.ndarray,
) -> bool:
    """判定事件是否完全嵌套或峰值重叠于占优对侧事件内（用于过滤遮挡漂移假事件）。"""
    ev_span = np.arange(ev.start, ev.end + 1)
    active = ev_span[np.isfinite(ext[ev_span]) & (ext[ev_span] >= rise)]
    if active.size == 0:
        active = np.array([ev.peak])
    if not (near_opp[ev.peak] or drift[ev_span].any() or float(np.mean(near_opp[active])) >= 0.5):
        return False
    this_indep = _independent_frames(ext, fall, ev.start, ev.end, overlap_any)
    for opp_ev in opp_events:
        if not (opp_ev.start <= ev.peak <= opp_ev.end):
            continue
        opp_indep = _independent_frames(opp_ext, fall, opp_ev.start, opp_ev.end, overlap_any)
        nested = opp_ev.start <= ev.start and ev.end <= opp_ev.end
        if opp_indep > this_indep and (nested or opp_indep >= 2 * max(1, this_indep)):
            return True
    return False


def trim_event_before_peak(
    ev: MotionEvent,
    opp_events: list[MotionEvent],
    signal: np.ndarray,
    initial: float,
    ret_signal: np.ndarray | None,
    times: np.ndarray,
    cfg: EventConfig,
    *,
    rise: float,
    fall: float,
) -> MotionEvent:
    """防止已进入回撤的事件尾段在对侧动作出峰时继续拖尾横跨对侧峰值。"""
    if ev.ending != "returned":
        return ev
    opp_peaks = [opp_ev.peak for opp_ev in opp_events if ev.peak < opp_ev.peak <= ev.end]
    if not opp_peaks:
        return ev
    first_opp_peak = min(opp_peaks)
    ext = signal - initial
    ret_ext = (ret_signal - initial) if ret_signal is not None else ext
    eff_ext = np.where(np.isfinite(ret_ext), ret_ext, ext)
    settle_cap, min_drop = 0.5 * (rise + fall), 0.5 * (rise - fall)
    best_k, best_val = None, float("inf")
    for k in range(ev.peak + 1, first_opp_peak):
        val_k = float(eff_ext[k])
        if not np.isfinite(val_k) or val_k > settle_cap or float(ext[ev.peak]) - val_k <= min_drop:
            continue
        if (
            int(np.isfinite(signal[ev.start : k + 1]).sum()) < cfg.min_valid
            or float(times[k]) - float(times[ev.start]) < cfg.min_motion_seconds
        ):
            continue
        tail = eff_ext[k + 1 : first_opp_peak + 1]
        if not (np.isfinite(tail) & (tail > rise)).any() and val_k < best_val:
            best_val, best_k = val_k, k
    return ev if best_k is None else MotionEvent(ev.start, ev.peak, best_k, ev.ending)
