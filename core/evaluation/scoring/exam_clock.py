# -*- coding: utf-8 -*-
"""双摄考试同步物理时钟解析、按秒投影与覆盖核对，以及多动作统一物理时序分割。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluation.phase_alignment import TIME_BOUNDARY_TOLERANCE_SECONDS
from core.media import DEFAULT_FPS, VideoOpenError, probe_video
from core.pose.extract import current_pose_cache, file_cache_key
from core.pose.validity import DEFAULT_VALID_CONF_THR, derive_valid_mask

MIN_OVERLAP_TO_SHORTER = 0.5
MIN_OVERLAP_IOU = 0.25
MIN_TIME_COVERAGE = 0.8
MIN_DETECTED_RATIO = 0.5
MS_QUANTIZATION_SECONDS = 0.001


@dataclass(frozen=True)
class ViewClock:
    """单个机位的物理时钟：帧率、帧数、逐帧秒时间戳及可选的解码/检出掩码。"""

    fps: float
    n_frames: int | None
    times: np.ndarray | None = None
    decoded: np.ndarray | None = None
    detected: np.ndarray | None = None
    from_ms: bool = False


@dataclass(frozen=True)
class ProjectedWindow:
    """物理秒区间投影到目标机位后的帧窗口与覆盖核对结论。"""

    frame_window: tuple[int, int] | None
    covered: bool
    time_coverage: float
    detected_ratio: float
    reason: str = ""


@dataclass(frozen=True)
class PhysicalPartition:
    """多动作连打在统一物理时间轴上的排序与分割点（秒）。"""

    order: tuple[str, ...]
    splits_seconds: tuple[float, ...]
    source: str


def valid_fps(value: Any) -> float | None:
    """校验并返回有限正帧率，否则返回 None。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fps = float(value)
        if math.isfinite(fps) and fps > 0.0:
            return fps
    return None


def _fps_hint(matches: Mapping[str, Any] | Sequence[Any] | None) -> float | None:
    if not matches:
        return None
    if isinstance(matches, Mapping):
        direct = valid_fps(matches.get("fps"))
        if direct is not None:
            return direct
        values: Sequence[Any] | Any = matches.values()
    else:
        values = matches
    for item in values:
        raw_fps = item.get("fps") if isinstance(item, Mapping) else getattr(item, "fps", None)
        fps = valid_fps(raw_fps)
        if fps is not None:
            return fps
    return None


def _clock_from_pose_sequence(seq: Any, fps_hint: float | None, fallback_fps: float) -> ViewClock:
    n_frames = len(seq.landmarks)
    meta = getattr(seq, "meta", None)
    fps = valid_fps(getattr(meta, "fps", None)) or fps_hint or fallback_fps
    t_ms_raw = getattr(seq, "t_ms", None)
    from_ms = False
    times: np.ndarray | None = None
    if t_ms_raw is not None and len(t_ms_raw) == n_frames:
        t_ms = np.asarray(t_ms_raw, dtype=np.float64)
        if np.all(np.isfinite(t_ms)):
            if (n_frames > 1 and np.all(np.diff(t_ms) >= 0.0) and t_ms[-1] > t_ms[0]) or (
                n_frames == 1 and t_ms[0] > 0.0
            ):
                times = t_ms / 1000.0
                from_ms = True
    if times is None:
        frame_idx = getattr(seq, "frame_index", None)
        if frame_idx is not None and len(frame_idx) == n_frames:
            times = np.asarray(frame_idx, dtype=np.float64) / fps
        else:
            times = np.arange(n_frames, dtype=np.float64) / fps
    decoded_raw = getattr(seq, "decoded", None)
    decoded = (
        np.asarray(decoded_raw, dtype=bool)
        if decoded_raw is not None and len(decoded_raw) == n_frames
        else None
    )
    detected_raw = getattr(seq, "detected", None)
    detected = (
        np.asarray(detected_raw, dtype=bool)
        if detected_raw is not None and len(detected_raw) == n_frames
        else None
    )
    return ViewClock(
        fps=fps, n_frames=n_frames, times=times, decoded=decoded, detected=detected, from_ms=from_ms
    )


def cached_pose_sequence(video: Path | None) -> Any | None:
    """从当前 ``pose_cache`` 命中指定视频的完整 ``PoseSequence``（不触发新推理）。"""
    if video is None:
        return None
    store = current_pose_cache()
    if not store:
        return None
    file_key = file_cache_key(video)
    for key, entries in store.items():
        if not key or key[0] != file_key:
            continue
        for cached_end, reached_eof, seq in entries:
            if (
                (reached_eof or cached_end is None)
                and hasattr(seq, "landmarks")
                and len(seq.landmarks) > 0
            ):
                return seq
    return None


def raw_valid_mask(raw: Any) -> np.ndarray | None:
    """复用已有 ``meta["valid_mask"]``，缺失时统一经 ``derive_valid_mask`` 推导，绝不私自比较第 4 通道。"""
    if raw is None or not hasattr(raw, "landmarks") or len(raw.landmarks) == 0:
        return None
    lm = np.asarray(raw.landmarks)
    if lm.ndim != 3 or lm.shape[0] == 0:
        return None
    meta = getattr(raw, "meta", {}) or {}
    vm = meta.get("valid_mask")
    if vm is not None:
        arr = np.asarray(vm, dtype=bool)
        if arr.ndim >= 2 and arr.shape[0] == lm.shape[0]:
            return arr
    if lm.shape[-1] >= 4:
        raw_thr = meta.get("valid_conf_thr")
        thr = DEFAULT_VALID_CONF_THR if raw_thr is None else float(raw_thr)
        return derive_valid_mask(lm, thr)
    return None


def _detected_from_raw(raw: Any, _meta: Mapping[str, Any], n_frames: int) -> np.ndarray | None:
    vm = raw_valid_mask(raw)
    if vm is None or vm.shape[0] != n_frames:
        return None
    return vm.any(axis=tuple(range(1, vm.ndim)))


def resolve_view_clock(
    raw: Any,
    video: Path | None,
    matches: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    fallback_fps: float = DEFAULT_FPS,
) -> ViewClock:
    """按 ``pose_cache -> raw -> probe_video -> fps_hint`` 优先级解析机位真实物理时钟。"""
    hint = _fps_hint(matches)
    cached_seq = cached_pose_sequence(video)
    if cached_seq is not None:
        return _clock_from_pose_sequence(cached_seq, hint, fallback_fps)
    if raw is not None and hasattr(raw, "landmarks") and len(raw.landmarks) > 0:
        n_frames = len(raw.landmarks)
        meta = getattr(raw, "meta", {}) or {}
        fps = valid_fps(meta.get("fps")) or hint or fallback_fps
        start_frame = int(meta.get("start_frame") or 0)
        times = (start_frame + np.arange(n_frames, dtype=np.float64)) / fps
        detected = _detected_from_raw(raw, meta, n_frames)
        return ViewClock(fps=fps, n_frames=n_frames, times=times, detected=detected)
    if video is not None:
        try:
            meta = probe_video(video)
        except VideoOpenError:
            meta = None
        if meta is not None and meta.frame_count > 0:
            n_frames = int(meta.frame_count)
            fps = hint or valid_fps(meta.fps) or fallback_fps
            times = np.arange(n_frames, dtype=np.float64) / fps
            return ViewClock(fps=fps, n_frames=n_frames, times=times)
    return ViewClock(fps=hint or fallback_fps, n_frames=None, times=None)


def match_frame_span(match: Any) -> tuple[int, int]:
    """统一读取比对结果或明细字典的有序帧区间 ``(start, end)``（不要求携带分数）。"""
    if isinstance(match, Mapping):
        start_f, end_f = int(match["start"]), int(match["end"])
    else:
        start_f, end_f = int(match.start_frame), int(match.end_frame)
    return (start_f, end_f) if start_f <= end_f else (end_f, start_f)


def match_is_available(match: Any) -> bool:
    """判断比对结果或明细字典具备可用有效观测与非空分数（兼容 #98 掩码覆盖不足返回）。"""
    if match is None:
        return False
    if isinstance(match, Mapping):
        if match.get("available") is False:
            return False
        return ("score" not in match) or (match["score"] is not None)
    if not getattr(match, "available", True):
        return False
    return (not hasattr(match, "score")) or (match.score is not None)


def match_bounds(match: Any) -> tuple[int, int, float]:
    """统一读取比对结果或明细字典的有序帧区间与分数 ``(start, end, score)``。"""
    start_f, end_f = match_frame_span(match)
    raw = match.get("score") if isinstance(match, Mapping) else getattr(match, "score", None)
    return start_f, end_f, (0.0 if raw is None else float(raw))


def frame_to_seconds(clock: ViewClock, frame: int) -> float:
    """将本机位帧号换算为物理时钟秒数。"""
    if clock.times is not None and len(clock.times) > 0:
        idx = max(0, min(len(clock.times) - 1, int(frame)))
        return float(clock.times[idx])
    return float(frame) / clock.fps


def span_to_seconds(clock: ViewClock, start_frame: int, end_frame: int) -> tuple[float, float]:
    """将帧区间换算为有序物理秒区间 ``(start_s, end_s)``。"""
    start_s = frame_to_seconds(clock, start_frame)
    end_s = frame_to_seconds(clock, end_frame)
    return (start_s, end_s) if start_s <= end_s else (end_s, start_s)


def clock_tol(clock_a: ViewClock, clock_b: ViewClock) -> float:
    """跨机位时钟比较容差（含毫秒整数截断容差）。"""
    if clock_a.from_ms or clock_b.from_ms:
        return MS_QUANTIZATION_SECONDS + TIME_BOUNDARY_TOLERANCE_SECONDS
    return TIME_BOUNDARY_TOLERANCE_SECONDS


def clock_time_bounds(
    clock: ViewClock, bounds_frames: tuple[int, int] | None = None
) -> tuple[float, float] | None:
    """返回机位（可选限定帧子窗内）已解码帧覆盖的起止秒数。"""
    if clock.times is None or len(clock.times) == 0:
        return None
    indices = np.arange(len(clock.times), dtype=np.int64)
    if bounds_frames is not None:
        lo, hi = bounds_frames
        indices = indices[(indices >= lo) & (indices <= hi)]
    if clock.decoded is not None:
        indices = indices[clock.decoded[indices]]
    if len(indices) == 0:
        return None
    return float(clock.times[indices[0]]), float(clock.times[indices[-1]])


def spans_agree(
    span_a: tuple[float, float],
    span_b: tuple[float, float],
    *,
    tol: float = TIME_BOUNDARY_TOLERANCE_SECONDS,
) -> bool:
    """判断两个物理秒区间是否指向同一次动作实例（允许不同帧率与 DTW 起止微差，拒绝跨轮）。"""
    a_s, a_e = span_a
    b_s, b_e = span_b
    overlap = min(a_e, b_e) - max(a_s, b_s)
    if overlap < -tol:
        return False
    min_dur = min(max(0.0, a_e - a_s), max(0.0, b_e - b_s))
    if min_dur <= tol:
        return overlap >= -tol
    if overlap <= tol:
        return False
    union_dur = max(a_e, b_e) - min(a_s, b_s)
    return (
        overlap / min_dur >= MIN_OVERLAP_TO_SHORTER - TIME_BOUNDARY_TOLERANCE_SECONDS
        and overlap / max(union_dur, tol) >= MIN_OVERLAP_IOU - TIME_BOUNDARY_TOLERANCE_SECONDS
    )


def spans_overlap(
    span_a: tuple[float, float],
    span_b: tuple[float, float],
    *,
    tol: float = TIME_BOUNDARY_TOLERANCE_SECONDS,
) -> bool:
    """判断两个物理秒区间是否存在时间重叠或包含关系（允许零长点落在另一区间内，不要求高 IoU）。"""
    ov = min(span_a[1], span_b[1]) - max(span_a[0], span_b[0])
    if span_a[1] <= span_a[0] + tol or span_b[1] <= span_b[0] + tol:
        return ov >= -tol
    return ov > 0.0


def span_focus(
    span_a: tuple[float, float], span_b: tuple[float, float], tol: float
) -> tuple[float, float]:
    """返回两区间的有效交集；交集过窄时回落两区间并集，供同时覆盖核对共用。"""
    lo, hi = max(span_a[0], span_b[0]), min(span_a[1], span_b[1])
    if hi <= lo + tol:
        return min(span_a[0], span_b[0]), max(span_a[1], span_b[1])
    return lo, hi


def _expand_single_frame_window(
    times: np.ndarray,
    win_s: int,
    win_e: int,
    start_s: float,
    end_s: float,
    step_limit: float,
    bounds_frames: tuple[int, int] | None,
) -> tuple[int, int]:
    lo_lim = 0 if bounds_frames is None else max(0, bounds_frames[0])
    hi_lim = len(times) - 1 if bounds_frames is None else min(len(times) - 1, bounds_frames[1])
    if win_e + 1 <= hi_lim and float(times[win_e + 1]) - end_s <= step_limit:
        return win_s, win_e + 1
    if win_s - 1 >= lo_lim and start_s - float(times[win_s - 1]) <= step_limit:
        return win_s - 1, win_e
    return win_s, win_e


def project_seconds_to_view(
    start_s: float,
    end_s: float,
    dst_clock: ViewClock,
    *,
    src_from_ms: bool = False,
    bounds_frames: tuple[int, int] | None = None,
    view_label: str = "对侧",
) -> ProjectedWindow:
    """按物理秒将 ``[start_s, end_s]`` 投影到目标机位并核对时间覆盖率与姿态有效覆盖。"""
    tol = (
        MS_QUANTIZATION_SECONDS + TIME_BOUNDARY_TOLERANCE_SECONDS
        if (src_from_ms or dst_clock.from_ms)
        else TIME_BOUNDARY_TOLERANCE_SECONDS
    )
    if dst_clock.times is None or len(dst_clock.times) == 0:
        win_s = max(0, int(round(start_s * dst_clock.fps)))
        win_e = max(win_s, int(round(end_s * dst_clock.fps)))
        if bounds_frames is not None:
            win_s = max(bounds_frames[0], min(bounds_frames[1], win_s))
            win_e = max(win_s, min(bounds_frames[1], win_e))
        if win_e <= win_s:
            return ProjectedWindow(None, False, 0.0, 0.0, f"{view_label}投影帧范围不足 2 帧")
        return ProjectedWindow((win_s, win_e), True, 1.0, 1.0)

    times = dst_clock.times
    in_range = np.flatnonzero((times >= start_s - tol) & (times <= end_s + tol))
    if bounds_frames is not None:
        in_range = in_range[(in_range >= bounds_frames[0]) & (in_range <= bounds_frames[1])]
    if dst_clock.decoded is not None:
        in_range = in_range[dst_clock.decoded[in_range]]
    if len(in_range) == 0:
        return ProjectedWindow(
            None,
            False,
            0.0,
            0.0,
            f"{view_label}机位在 {start_s:.2f}–{end_s:.2f} 秒区间内无有效帧覆盖",
        )

    samples = times[in_range]
    dt = 1.0 / dst_clock.fps
    step_limit = dt + tol
    duration = max(0.0, end_s - start_s)
    total_miss = (
        max(0.0, (float(samples[0]) - start_s) - step_limit)
        + max(0.0, (end_s - float(samples[-1])) - step_limit)
        + (
            float(np.sum(np.maximum(0.0, np.diff(samples) - step_limit)))
            if len(samples) > 1
            else 0.0
        )
    )
    time_cov = max(0.0, min(1.0, 1.0 - total_miss / max(duration, dt)))
    det_ratio = (
        float(dst_clock.detected[in_range].mean()) if dst_clock.detected is not None else 1.0
    )
    win_s, win_e = int(in_range[0]), int(in_range[-1])
    if win_e <= win_s and duration <= step_limit:
        win_s, win_e = _expand_single_frame_window(
            times, win_s, win_e, start_s, end_s, step_limit, bounds_frames
        )
    win = (win_s, win_e) if win_e > win_s else None
    if time_cov < MIN_TIME_COVERAGE - TIME_BOUNDARY_TOLERANCE_SECONDS:
        return ProjectedWindow(
            win,
            False,
            time_cov,
            det_ratio,
            f"{view_label}机位在 {start_s:.2f}–{end_s:.2f} 秒时间覆盖仅 {time_cov * 100:.0f}%",
        )
    if det_ratio < MIN_DETECTED_RATIO - TIME_BOUNDARY_TOLERANCE_SECONDS:
        return ProjectedWindow(
            win,
            False,
            time_cov,
            det_ratio,
            f"{view_label}机位在 {start_s:.2f}–{end_s:.2f} 秒姿态检出率仅 {det_ratio * 100:.0f}%",
        )
    if win is None:
        return ProjectedWindow(
            None,
            False,
            time_cov,
            det_ratio,
            f"{view_label}机位在 {start_s:.2f}–{end_s:.2f} 秒内不足 2 帧",
        )
    return ProjectedWindow(win, True, time_cov, det_ratio)


def build_equal_partition(
    actions: Sequence[str],
    front_clock: ViewClock,
    side_clock: ViewClock,
) -> PhysicalPartition:
    """冲突或缺少锚点时的统一物理时间等分方案，正侧共享相同秒级边界。"""
    order = tuple(actions)
    k = len(order)
    if k <= 1:
        return PhysicalPartition(order=order, splits_seconds=(), source="equal_fallback")
    spans = [
        (float(clk.times[0]), float(clk.times[-1]) + 1.0 / clk.fps)
        for clk in (front_clock, side_clock)
        if clk.times is not None and len(clk.times) > 0
    ]
    if len(spans) == 2:
        start_s, end_s = max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1])
        if end_s <= start_s:
            start_s, end_s = min(spans[0][0], spans[1][0]), max(spans[0][1], spans[1][1])
    elif len(spans) == 1:
        start_s, end_s = spans[0]
    else:
        start_s, end_s = 0.0, float(k)
    duration = max(0.0, end_s - start_s)
    splits = tuple(start_s + (i * duration) / k for i in range(1, k))
    return PhysicalPartition(order=order, splits_seconds=splits, source="equal_fallback")


def build_view_partition(
    actions: Sequence[str],
    primary: Mapping[str, Any],
    partner: Mapping[str, Any],
    primary_clock: ViewClock,
    partner_clock: ViewClock,
    *,
    source: str,
) -> PhysicalPartition | None:
    """按单个视角的物理秒锚点构造非重叠动作排序与分割点；缺失锚点或重叠返回 None。"""
    if len(actions) < 2:
        return None
    timed: list[tuple[float, float, int, str]] = []
    tol = clock_tol(primary_clock, partner_clock)
    for idx, act in enumerate(actions):
        if act in primary and match_is_available(primary[act]):
            s_f, e_f = match_frame_span(primary[act])
            s_s, e_s = span_to_seconds(primary_clock, s_f, e_f)
        elif act in partner and match_is_available(partner[act]):
            s_f, e_f = match_frame_span(partner[act])
            s_s, e_s = span_to_seconds(partner_clock, s_f, e_f)
        else:
            return None
        timed.append((s_s, e_s, idx, act))
    timed.sort()
    if not all(prev[1] <= nxt[0] + tol for prev, nxt in zip(timed, timed[1:])):
        return None
    order = tuple(item[3] for item in timed)
    splits = tuple(0.5 * (prev[1] + nxt[0]) for prev, nxt in zip(timed, timed[1:]))
    return PhysicalPartition(order=order, splits_seconds=splits, source=source)


def project_partition_to_clock(
    actions: Sequence[str],
    partition: PhysicalPartition,
    clock: ViewClock,
) -> dict[str, tuple[int, int]]:
    """将统一物理时间分割方案投影到单个机位，返回互不重叠的动作帧子窗。"""
    if clock.n_frames is None or clock.n_frames <= 0 or not actions:
        return {}
    n_frames, last = clock.n_frames, clock.n_frames - 1
    order, k = partition.order, len(partition.order)
    if k == 1:
        return {order[0]: (0, last)}
    times = (
        clock.times
        if clock.times is not None
        else np.arange(n_frames, dtype=np.float64) / clock.fps
    )
    bounds: dict[str, tuple[int, int]] = {}
    lo = 0
    for j, act in enumerate(order):
        if j == k - 1:
            bounds[act] = (min(lo, last), last)
            break
        split_s = partition.splits_seconds[j]
        idx = int(np.searchsorted(times, split_s - TIME_BOUNDARY_TOLERANCE_SECONDS, side="left"))
        if n_frames >= k:
            split = max(lo + 1, min(last - (k - 2 - j), idx))
            hi = split - 1
        else:
            split = max(lo, min(last, idx))
            hi = min(last, max(lo, split - 1))
        bounds[act] = (lo, hi)
        lo = split
    return {act: bounds[act] for act in actions if act in bounds}


def unify_multi_action_partitions(
    actions: Sequence[str],
    front_matches: Mapping[str, Any],
    side_matches: Mapping[str, Any],
    front_clock: ViewClock,
    side_clock: ViewClock,
) -> tuple[PhysicalPartition | None, list[PhysicalPartition], dict[str, Any]]:
    """统一正侧多动作物理时序：一致时返回唯一共识分割，冲突时返回候选分割及冲突元数据。"""
    part_f = build_view_partition(
        actions, front_matches, side_matches, front_clock, side_clock, source="front"
    )
    part_s = build_view_partition(
        actions, side_matches, front_matches, side_clock, front_clock, source="side"
    )
    tol = clock_tol(front_clock, side_clock)
    dual_disagreements = [
        act
        for act in actions
        if act in front_matches
        and act in side_matches
        and match_is_available(front_matches[act])
        and match_is_available(side_matches[act])
        and not spans_agree(
            span_to_seconds(front_clock, *match_frame_span(front_matches[act])),
            span_to_seconds(side_clock, *match_frame_span(side_matches[act])),
            tol=tol,
        )
    ]
    order_conflict = bool(
        part_f is not None and part_s is not None and part_f.order != part_s.order
    )
    meta: dict[str, Any] = {
        "order_conflict": order_conflict,
        "dual_disagreements": tuple(dual_disagreements),
    }
    if part_f is not None:
        meta["independent_front_order"] = part_f.order
    if part_s is not None:
        meta["independent_side_order"] = part_s.order
    if part_f is not None and part_s is not None and not order_conflict and not dual_disagreements:
        avg_splits = tuple(
            0.5 * (a + b) for a, b in zip(part_f.splits_seconds, part_s.splits_seconds)
        )
        agreed = PhysicalPartition(order=part_f.order, splits_seconds=avg_splits, source="agreed")
        meta["unified_order"] = agreed.order
        return agreed, [agreed], meta

    candidates: list[PhysicalPartition] = []
    for cand in (part_f, part_s):
        if cand is None:
            continue
        if not any(
            existing.order == cand.order
            and all(abs(a - b) <= tol for a, b in zip(existing.splits_seconds, cand.splits_seconds))
            for existing in candidates
        ):
            candidates.append(cand)
    if not candidates:
        candidates.append(build_equal_partition(actions, front_clock, side_clock))
    return None, candidates, meta
