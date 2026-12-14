# -*- coding: utf-8 -*-
"""模板特征读取、DTW 发力段路径回溯与单/双机位目标肢体运动簇聚类。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluation.scoring.exam_action_phases import (
    DEFAULT_MERGE_GAP_SECONDS,
    MIN_DYNAMIC_DISP,
    MIN_DYNAMIC_VEL,
    action_motion_profile,
    recover_missing_segment_cores,
    segments_respect_catalog_order,
    slice_has_action_motion,
    template_segment_cores,
)
from core.evaluation.scoring.exam_clock import (
    ViewClock,
    cached_pose_sequence,
    clock_tol,
    match_bounds,
    project_seconds_to_view,
    raw_valid_mask,
    span_to_seconds,
    spans_agree,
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
    "DynamicMatchEvidence",
    "complementary_segments_agree",
    "detect_view_motion_bursts",
    "dual_motion_bursts",
    "dynamic_seg_map",
    "envelope_seconds",
    "envelope_span",
    "extract_dual_template_cores",
    "features_from_cached_or_raw",
    "load_template_safe",
    "matched_active_span",
    "matched_segment_spans",
    "merge_dual_bursts",
    "partner_stays_at_endpoint_during_core",
    "span_crosses_extra_burst",
    "template_stance",
]


@dataclass(frozen=True)
class DynamicMatchEvidence:
    """双面动态动作的模板分阶段核心、学生特征与 DTW 实际命中核心时段。"""

    is_dynamic: bool
    front_feats: np.ndarray | None = None
    side_feats: np.ndarray | None = None
    front_tpl_feats: np.ndarray | None = None
    side_tpl_feats: np.ndarray | None = None
    front_core: tuple[int, int] | None = None
    side_core: tuple[int, int] | None = None
    front_active_sec: tuple[float, float] | None = None
    side_active_sec: tuple[float, float] | None = None
    merge_gap_s: float = DEFAULT_MERGE_GAP_SECONDS
    front_seg_cores: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    side_seg_cores: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    front_seg_channels: Mapping[str, str] = field(default_factory=dict)
    side_seg_channels: Mapping[str, str] = field(default_factory=dict)
    front_seg_active_sec: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    side_seg_active_sec: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    front_stance: str = "left"
    side_stance: str = "left"
    front_layout: str | None = None
    side_layout: str | None = None
    action: str | None = None
    front_match_sec: tuple[float, float] | None = None
    side_match_sec: tuple[float, float] | None = None
    max_tpl_dur_s: float = 0.0
    front_seg_thresholds: Mapping[str, tuple[float, float, bool]] = field(default_factory=dict)
    side_seg_thresholds: Mapping[str, tuple[float, float, bool]] = field(default_factory=dict)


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
    from core.evaluation.matching.dtw import subsequence_dtw_with_path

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


def dynamic_seg_map(
    tpl_feats: np.ndarray,
    seq_feats: np.ndarray,
    match: Any,
    clock: ViewClock,
    seg_cores: Mapping[str, tuple[int, int]],
    channels: Mapping[str, str],
    thrs: Mapping[str, tuple[float, float, bool]],
    *,
    stance: str,
    layout: str | None,
    view: str,
) -> dict[str, tuple[float, float]]:
    """回溯匹配结果中具备真实目标肢体动态发力的各分段物理秒区间。"""
    s_f, e_f = match_bounds(match)[:2]
    mapped = matched_segment_spans(tpl_feats, seq_feats, s_f, e_f, seg_cores)
    out: dict[str, tuple[float, float]] = {}
    for seg, sp in mapped.items():
        md, mv, sup_m = thrs.get(seg, (MIN_DYNAMIC_DISP, MIN_DYNAMIC_VEL, True))
        if slice_has_action_motion(
            seq_feats,
            sp[0],
            sp[1],
            channel=channels.get(seg),
            stance=stance,
            layout=layout,
            view=view,
            min_disp=md,
            min_vel=mv,
            suppress_mirror=sup_m,
        ):
            out[seg] = span_to_seconds(clock, sp[0], sp[1])
    return out


def partner_stays_at_endpoint_during_core(
    other_feats: np.ndarray,
    other_clock: ViewClock,
    other_match: Any,
    other_sec: tuple[float, float],
    core_env: tuple[float, float],
    other_thrs: Mapping[str, tuple[float, float, bool]],
    *,
    src_from_ms: bool,
    other_bounds: tuple[int, int] | None,
) -> bool:
    """判断因恒定护位提前停帧的对侧机位在发力核心期内是否全程维持同一护位（而非躲避错姿/偏离）。"""
    if len(other_feats) == 0:
        return False
    proj = project_seconds_to_view(
        core_env[0], core_env[1], other_clock, src_from_ms=src_from_ms, bounds_frames=other_bounds
    )
    if not proj.covered or proj.frame_window is None:
        return False
    o_s, o_e = match_bounds(other_match)[:2]
    ref_i = max(0, min(len(other_feats) - 1, o_e if other_sec[1] < core_env[0] else o_s))
    lo = max(0, min(len(other_feats) - 1, proj.frame_window[0]))
    hi = max(lo, min(len(other_feats) - 1, proj.frame_window[1]))
    min_d = min((t[0] for t in other_thrs.values()), default=MIN_DYNAMIC_DISP)
    stay_thr = min(0.02, 0.5 * min_d)
    dist = np.linalg.norm(other_feats[lo : hi + 1] - other_feats[ref_i], axis=(1, 2))
    return float(dist.max()) < stay_thr


def _view_burst_params(
    thrs: Mapping[str, tuple[float, float, bool]],
) -> tuple[float, float, bool]:
    if not thrs:
        return MIN_DYNAMIC_DISP, MIN_DYNAMIC_VEL, True
    return (
        min(t[0] for t in thrs.values()),
        min(t[1] for t in thrs.values()),
        all(t[2] for t in thrs.values()),
    )


def dual_motion_bursts(
    evidence: DynamicMatchEvidence,
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
    """合并提取正侧两视角中目标肢体的全部运动簇。"""
    if not evidence.is_dynamic or evidence.front_feats is None or evidence.side_feats is None:
        return []
    chans = tuple(
        dict.fromkeys([*evidence.front_seg_channels.values(), *evidence.side_seg_channels.values()])
    )
    out: list[tuple[float, float]] = []
    for view, feats, clk, bnds, thrs, stance, layout in (
        (
            "front",
            evidence.front_feats,
            front_clock,
            front_bounds,
            evidence.front_seg_thresholds,
            evidence.front_stance,
            evidence.front_layout,
        ),
        (
            "side",
            evidence.side_feats,
            side_clock,
            side_bounds,
            evidence.side_seg_thresholds,
            evidence.side_stance,
            evidence.side_layout,
        ),
    ):
        md, mv, sup_m = _view_burst_params(thrs)
        out.extend(
            detect_view_motion_bursts(
                feats,
                clk,
                bounds_frames=bnds,
                merge_gap_s=evidence.merge_gap_s,
                channels=chans,
                stance=stance,
                layout=layout,
                view=view,
                min_disp=md,
                min_vel=mv,
                suppress_mirror=sup_m,
            )
        )
    return out


def span_crosses_extra_burst(
    evidence: DynamicMatchEvidence,
    span_s: tuple[float, float],
    covered_spans: Sequence[tuple[float, float]],
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
) -> bool:
    """判断给定匹配区间是否跨入了已覆盖动作核心之外的另一轮运动簇。"""
    tol = clock_tol(front_clock, side_clock)
    merged = merge_dual_bursts(
        dual_motion_bursts(
            evidence, front_clock, side_clock, front_bounds=front_bounds, side_bounds=side_bounds
        ),
        merge_gap_s=evidence.merge_gap_s,
        forbidden_split=None,
        tol=tol,
    )
    return any(
        spans_overlap(span_s, b, tol=tol)
        and not any(spans_overlap(cov_sp, b, tol=tol) for cov_sp in covered_spans)
        for b in merged
    )


def complementary_segments_agree(
    evidence: DynamicMatchEvidence,
    f_segs: Mapping[str, tuple[float, float]],
    s_segs: Mapping[str, tuple[float, float]],
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
) -> tuple[bool, list[tuple[float, float]]]:
    """核对两视角各自看清组合内不同发力段时是否同属单轮完整组合且未跨多余轮次。"""
    tol = clock_tol(front_clock, side_clock)
    all_sp = [*f_segs.values(), *s_segs.values()]
    env = envelope_seconds(all_sp) or all_sp[0]
    dur_ok = evidence.max_tpl_dur_s <= 0.0 or (env[1] - env[0]) <= evidence.max_tpl_dur_s + tol
    no_extra = not any(
        span_crosses_extra_burst(
            evidence,
            sp,
            all_sp,
            front_clock,
            side_clock,
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        )
        for sp in (f_sec, s_sec)
    )
    ok = (
        spans_agree(f_sec, s_sec, tol=tol)
        and dur_ok
        and no_extra
        and segments_respect_catalog_order(evidence.action, f_segs, s_segs, tol=tol)
    )
    return (True, all_sp) if ok else (False, [])
