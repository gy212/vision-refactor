# -*- coding: utf-8 -*-
"""模板特征读取、DTW 发力段路径回溯与单/双机位目标肢体运动簇聚类。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluation.matching.dtw import subsequence_dtw_with_path
from core.evaluation.scoring.exam_action_phases import (
    DEFAULT_MERGE_GAP_SECONDS,
    MIN_DYNAMIC_DISP,
    MIN_DYNAMIC_VEL,
    action_motion_profile,
    recover_missing_segment_cores,
    template_segment_cores,
)
from core.evaluation.scoring.exam_clock import (
    ViewClock,
    cached_pose_sequence,
    clock_tol,
    raw_valid_mask,
    spans_overlap,
)
from core.evaluation.templates import (
    COMPARE,
    Template,
    TemplateError,
    canonical_feature_layout,
    load_template,
    normalizer_for,
)
from core.pose.normalize import mirror_pose_features

__all__ = [
    "detect_view_motion_bursts",
    "envelope_seconds",
    "envelope_span",
    "extract_dual_template_cores",
    "features_from_cached_or_raw",
    "load_template_safe",
    "matched_active_span",
    "matched_segment_spans",
    "merge_dual_bursts",
    "template_stance",
]


def envelope_span(spans: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """计算整数帧区间的最小包络 ``(min_start, max_end)``。"""
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


def envelope_seconds(spans: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """计算物理秒区间的最小包络 ``(min_start, max_end)``。"""
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


def template_stance(template: Template) -> str:
    """提取模板原生架势（默认 ``left``）。"""
    meta = template.meta if isinstance(template.meta, Mapping) else {}
    stance = str(meta.get("stance") or "left").strip().lower()
    return stance if stance in ("left", "right") else "left"


def extract_dual_template_cores(
    f_tpl: Template,
    s_tpl: Template,
    *,
    action: str | None,
    f_fps: float,
    s_fps: float,
) -> tuple[
    str,
    str,
    dict[str, tuple[int, int]],
    dict[str, tuple[int, int]],
    dict[str, str],
    dict[str, str],
    float,
    dict[str, tuple[float, float, bool]],
    dict[str, tuple[float, float, bool]],
]:
    """提取正侧双模板各发力段核心，并对伙伴已确认动态的小投影或反手伴随视角补定位核心与阈值。"""
    f_stance, s_stance = template_stance(f_tpl), template_stance(s_tpl)
    f_cores, f_ch, f_gap = template_segment_cores(
        f_tpl.features, action=action, stance=f_stance, layout=f_tpl.layout, view="front", fps=f_fps
    )
    s_cores, s_ch, s_gap = template_segment_cores(
        s_tpl.features, action=action, stance=s_stance, layout=s_tpl.layout, view="side", fps=s_fps
    )
    if not f_cores and not s_cores:
        return f_stance, s_stance, {}, {}, {}, {}, 0.0, {}, {}
    f_miss = {k: ch for k, ch in s_ch.items() if k not in f_cores and ch != "_whole"}
    s_miss = {k: ch for k, ch in f_ch.items() if k not in s_cores and ch != "_whole"}
    f_cores, f_ch, f_gap, f_thrs = recover_missing_segment_cores(
        f_tpl.features,
        f_cores,
        f_ch,
        f_miss,
        stance=f_stance,
        layout=f_tpl.layout,
        view="front",
        fps=f_fps,
        prev_gap_s=f_gap,
    )
    s_cores, s_ch, s_gap, s_thrs = recover_missing_segment_cores(
        s_tpl.features,
        s_cores,
        s_ch,
        s_miss,
        stance=s_stance,
        layout=s_tpl.layout,
        view="side",
        fps=s_fps,
        prev_gap_s=s_gap,
    )
    return f_stance, s_stance, f_cores, s_cores, f_ch, s_ch, max(f_gap, s_gap), f_thrs, s_thrs


def load_template_safe(path: Path | None) -> Template | None:
    """安全加载比对模板，缺失或格式异常时返回 None。"""
    if path is None:
        return None
    try:
        return load_template(path, COMPARE)
    except (OSError, ValueError, TemplateError):
        return None


def features_from_cached_or_raw(
    tpl: Template,
    video: Path | None,
    raw: Any,
    *,
    view: str,
    target_stance: str | None,
) -> np.ndarray | None:
    """从姿态缓存或原始关键点生成与模板同坐标系（含跨架势镜像/互换）的归一化特征序列。"""
    need_cross = target_stance is not None and template_stance(tpl) != target_stance
    base_norm = normalizer_for(tpl.normalizer_version)
    if need_cross and view == "side":
        from core.evaluation.matching.engine import swap_raw_landmarks_lr

        def _norm_swapped(lm: Any) -> Any:
            return base_norm(swap_raw_landmarks_lr(lm))

        norm = _norm_swapped
    else:
        norm = base_norm
    zero_shape = tuple(int(x) for x in tpl.features.shape[1:])

    cached_seq = cached_pose_sequence(video)
    if cached_seq is not None:
        feats = cached_seq.features(norm, zero_shape).copy()
    elif raw is not None and hasattr(raw, "landmarks") and len(raw.landmarks) > 0:
        lm_arr = np.asarray(raw.landmarks)
        if lm_arr.ndim != 3 or lm_arr.shape[1] < 33:
            return None
        vm = raw_valid_mask(raw)
        if vm is not None and not bool(vm.any()):
            return None
        out = np.zeros((len(lm_arr), *zero_shape), dtype=np.float32)
        last: np.ndarray | None = None
        for i, frame_lm in enumerate(lm_arr):
            feat = norm(frame_lm)
            if feat is not None and tuple(feat.shape) == zero_shape:
                last = np.asarray(feat, dtype=np.float32)
                out[i] = last
            elif last is not None:
                out[i] = last
        feats = out
    else:
        return None

    if need_cross and view == "front":
        feats = mirror_pose_features(feats, layout=canonical_feature_layout(tpl.layout))
    if feats.ndim != 3 or tuple(feats.shape[1:]) != zero_shape:
        return None
    return feats


def matched_segment_spans(
    tpl_feats: np.ndarray,
    seq_feats: np.ndarray,
    start_frame: int,
    end_frame: int,
    seg_cores: Mapping[str, tuple[int, int]],
) -> dict[str, tuple[int, int]]:
    """一次 ``subsequence_dtw_with_path`` 回溯模板全部发力段实际映射到的学生帧区间。"""
    if len(seq_feats) == 0 or not seg_cores:
        return {}
    lo = max(0, min(len(seq_feats) - 1, int(start_frame)))
    hi = max(lo, min(len(seq_feats) - 1, int(end_frame)))
    _, _, _, path = subsequence_dtw_with_path(tpl_feats, seq_feats[lo : hi + 1])
    out: dict[str, tuple[int, int]] = {}
    for seg, (q_lo, q_hi) in seg_cores.items():
        mapped = [lo + s_j for q_i, s_j in path if q_lo <= q_i <= q_hi]
        out[seg] = (min(mapped), max(mapped)) if mapped else (lo, hi)
    return out


def matched_active_span(
    tpl_feats: np.ndarray,
    seq_feats: np.ndarray,
    start_frame: int,
    end_frame: int,
    core_bounds: tuple[int, int],
) -> tuple[int, int] | None:
    """复用 ``subsequence_dtw_with_path`` 回溯模板动态核心段实际映射到的学生帧区间。"""
    return matched_segment_spans(
        tpl_feats, seq_feats, start_frame, end_frame, {"_": core_bounds}
    ).get("_")


def detect_view_motion_bursts(
    seq_feats: np.ndarray,
    clock: ViewClock,
    *,
    bounds_frames: tuple[int, int] | None = None,
    merge_gap_s: float = DEFAULT_MERGE_GAP_SECONDS,
    channels: Sequence[str] | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
    min_disp: float = MIN_DYNAMIC_DISP,
    min_vel: float = MIN_DYNAMIC_VEL,
    suppress_mirror: bool = True,
) -> list[tuple[float, float]]:
    """在单机位已检出帧上识别目标肢体离开护位的独立运动簇（物理秒区间），不跨未检出空洞合并。"""
    n = len(seq_feats)
    if n < 4 or clock.times is None or len(clock.times) != n:
        return []
    idx = np.arange(n, dtype=np.int64)
    if bounds_frames is not None:
        idx = idx[(idx >= bounds_frames[0]) & (idx <= bounds_frames[1])]
    if clock.decoded is not None:
        idx = idx[clock.decoded[idx]]
    if clock.detected is not None:
        idx = idx[clock.detected[idx]]
    if len(idx) < 4:
        return []

    sub = np.asarray(seq_feats[idx], dtype=np.float32)
    times = clock.times[idx]
    dt_lim = 2.5 / clock.fps + clock_tol(clock, clock)
    d_rest, vel = action_motion_profile(
        sub,
        channels=channels,
        stance=stance,
        layout=layout,
        view=view,
        valid_step=(np.diff(times) <= dt_lim),
        suppress_mirror=suppress_mirror,
    )
    d_max, v_max = float(d_rest.max()), float(vel.max())
    if d_max < min_disp and v_max < min_vel:
        return []
    thr_d = max(min(0.05, 0.5 * min_disp), 0.25 * d_max)
    thr_v = max(min(0.01, 0.5 * min_vel), 0.20 * v_max)
    active = np.flatnonzero((d_rest >= thr_d) | (vel >= thr_v))
    if len(active) == 0:
        return []

    raw_spans: list[tuple[float, float]] = []
    run_s = prev = int(active[0])
    for cur in active[1:]:
        ci = int(cur)
        if ci == prev + 1 and float(times[ci] - times[prev]) <= dt_lim:
            prev = ci
        else:
            raw_spans.append((float(times[run_s]), float(times[prev])))
            run_s = prev = ci
    raw_spans.append((float(times[run_s]), float(times[prev])))
    merged: list[tuple[float, float]] = [raw_spans[0]]
    for s_t, e_t in raw_spans[1:]:
        p_s, p_e = merged[-1]
        if s_t - p_e <= merge_gap_s:
            merged[-1] = (p_s, max(p_e, e_t))
        else:
            merged.append((s_t, e_t))
    return merged


def merge_dual_bursts(
    bursts: Sequence[tuple[float, float]],
    *,
    merge_gap_s: float,
    forbidden_split: tuple[tuple[float, float], tuple[float, float]] | None,
    tol: float,
) -> list[tuple[float, float]]:
    """按间隔合并正侧运动簇，遇不相交核心对时禁止跨核心合并。"""
    if not bursts:
        return []
    ordered = sorted(bursts)
    merged: list[tuple[float, float]] = [ordered[0]]
    for s_t, e_t in ordered[1:]:
        p_s, p_e = merged[-1]
        can_merge = s_t - p_e <= merge_gap_s
        if can_merge and forbidden_split is not None:
            a, b = forbidden_split
            cand = (p_s, max(p_e, e_t))
            if spans_overlap(cand, a, tol=tol) and spans_overlap(cand, b, tol=tol):
                can_merge = False
        if can_merge:
            merged[-1] = (p_s, max(p_e, e_t))
        else:
            merged.append((s_t, e_t))
    return merged
