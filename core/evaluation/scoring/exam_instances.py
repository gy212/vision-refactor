# -*- coding: utf-8 -*-
"""动态动作有效核心段、DTW 回溯实际命中阶段与双机位共同动作实例边界推导。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluation.action_catalog import ACTION_DEFINITIONS, is_static_action
from core.evaluation.matching.dtw import subsequence_dtw_with_path
from core.evaluation.rule_checks import ACTION_BY_NAME
from core.evaluation.scoring.exam_alignment_meta import (
    SimultaneousCoverage,
    check_simultaneous_coverage,
)
from core.evaluation.scoring.exam_clock import (
    ViewClock,
    cached_pose_sequence,
    clock_time_bounds,
    clock_tol,
    match_bounds,
    project_seconds_to_view,
    span_focus,
    span_to_seconds,
    spans_agree,
    spans_overlap,
)
from core.evaluation.templates import (
    COMPARE,
    Template,
    TemplateError,
    base_action_name,
    canonical_feature_layout,
    load_template,
    normalizer_for,
)
from core.pose.normalize import mirror_pose_features

_MIN_DYNAMIC_DISP = 0.08
_MIN_DYNAMIC_VEL = 0.02
_DEFAULT_MERGE_GAP_SECONDS = 0.25


@dataclass(frozen=True)
class ActionInstance:
    """双机位统一物理时间轴上的单个候选动作实例（整轮窗口 + 核心动作段）。"""

    window_s: tuple[float, float]
    active_s: tuple[float, float]
    source: str


@dataclass(frozen=True)
class DynamicMatchEvidence:
    """双面动态动作的模板核心段、学生特征与 DTW 实际命中核心阶段。"""

    is_dynamic: bool
    front_feats: np.ndarray | None = None
    side_feats: np.ndarray | None = None
    front_tpl_feats: np.ndarray | None = None
    side_tpl_feats: np.ndarray | None = None
    front_core: tuple[int, int] | None = None
    side_core: tuple[int, int] | None = None
    front_active_sec: tuple[float, float] | None = None
    side_active_sec: tuple[float, float] | None = None
    merge_gap_s: float = _DEFAULT_MERGE_GAP_SECONDS


def slice_has_dynamic_motion(seq_feats: np.ndarray, start_frame: int, end_frame: int) -> bool:
    """判断给定特征切片内是否存在超过护位抖动阈值的真实动态动作。"""
    if len(seq_feats) < 2:
        return False
    lo = max(0, min(len(seq_feats) - 1, int(start_frame)))
    hi = max(lo, min(len(seq_feats) - 1, int(end_frame)))
    if hi <= lo:
        return False
    sub = np.asarray(seq_feats[lo : hi + 1], dtype=np.float32)
    d0 = np.linalg.norm(sub - sub[0], axis=(1, 2))
    step = np.linalg.norm(np.diff(sub, axis=0), axis=(1, 2))
    return float(d0.max()) >= _MIN_DYNAMIC_DISP or float(step.max()) >= _MIN_DYNAMIC_VEL


__all__ = [
    "ActionInstance",
    "DynamicMatchEvidence",
    "SimultaneousCoverage",
    "check_simultaneous_coverage",
    "detect_view_motion_bursts",
    "discover_action_instances",
    "inspect_dynamic_match_evidence",
    "is_known_static_action",
    "matched_active_span",
    "project_instance_windows",
    "slice_has_dynamic_motion",
    "template_active_core",
    "verify_matched_pair",
]


def is_known_static_action(action: str | None) -> bool:
    """判断动作标识（规则目录 ID 或模板名）是否为静态定型动作（如实战式）。"""
    if not action:
        return False
    if action in ACTION_DEFINITIONS:
        return is_static_action(action)
    mapped = ACTION_BY_NAME.get(base_action_name(action))
    return bool(mapped is not None and is_static_action(mapped))


def template_active_core(features: np.ndarray) -> tuple[int, int, int] | None:
    """识别模板中偏离起始护位的动态动作核心帧区间 ``(lo, hi, max_internal_gap_frames)``；静态模板返回 None。"""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 3 or len(arr) < 4:
        return None
    d0 = np.linalg.norm(arr - arr[0], axis=(1, 2))
    vel = np.zeros(len(arr), dtype=np.float64)
    step = np.linalg.norm(np.diff(arr, axis=0), axis=(1, 2))
    vel[:-1] = np.maximum(vel[:-1], step)
    vel[1:] = np.maximum(vel[1:], step)
    d_max, v_max = float(d0.max()), float(vel.max())
    if d_max < _MIN_DYNAMIC_DISP and v_max < _MIN_DYNAMIC_VEL:
        return None
    thr_d = max(0.05, 0.20 * d_max)
    thr_v = max(0.01, 0.15 * v_max)
    idx = np.flatnonzero((d0 >= thr_d) | (vel >= thr_v))
    if len(idx) == 0:
        return None
    lo, hi = int(idx[0]), int(idx[-1])
    gaps = np.diff(idx) - 1
    max_gap = int(gaps.max()) if len(gaps) > 0 else 0
    return lo, hi, max_gap


def _template_stance(template: Template) -> str:
    meta = template.meta if isinstance(template.meta, Mapping) else {}
    stance = str(meta.get("stance") or "left").strip().lower()
    return stance if stance in ("left", "right") else "left"


def _load_template_safe(path: Path | None) -> Template | None:
    if path is None:
        return None
    try:
        return load_template(path, COMPARE)
    except (OSError, ValueError, TemplateError):
        return None


def _features_from_cached_or_raw(
    tpl: Template,
    video: Path | None,
    raw: Any,
    *,
    view: str,
    target_stance: str | None,
) -> np.ndarray | None:
    need_cross = target_stance is not None and _template_stance(tpl) != target_stance
    base_norm = normalizer_for(tpl.normalizer_version)
    use_side_swap = need_cross and view == "side"
    if use_side_swap:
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
        vis = lm_arr[:, :, 3] if lm_arr.shape[-1] >= 4 else None
        if vis is not None and not bool((np.isfinite(vis) & (vis > 0.0)).any()):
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


def matched_active_span(
    tpl_feats: np.ndarray,
    seq_feats: np.ndarray,
    start_frame: int,
    end_frame: int,
    core_bounds: tuple[int, int],
) -> tuple[int, int] | None:
    """复用 ``subsequence_dtw_with_path`` 回溯模板动态核心段实际映射到的学生帧区间。"""
    if len(seq_feats) == 0:
        return None
    lo = max(0, min(len(seq_feats) - 1, int(start_frame)))
    hi = max(lo, min(len(seq_feats) - 1, int(end_frame)))
    _, _, _, path = subsequence_dtw_with_path(tpl_feats, seq_feats[lo : hi + 1])
    q_lo, q_hi = core_bounds
    mapped = [lo + s_j for q_i, s_j in path if q_lo <= q_i <= q_hi]
    if not mapped:
        return lo, hi
    return min(mapped), max(mapped)


def inspect_dynamic_match_evidence(
    *,
    action: str | None,
    front_tpl: Path | None,
    side_tpl: Path | None,
    front_video: Path | None,
    side_video: Path | None,
    front_raw: Any,
    side_raw: Any,
    front_clock: ViewClock,
    side_clock: ViewClock,
    front_span_frames: tuple[int, int],
    side_span_frames: tuple[int, int],
    target_stance: str | None = None,
) -> DynamicMatchEvidence:
    """提取动态动作双面特征与实际命中的动作核心物理时段；静态动作或缺少特征时返回非动态标记。"""
    if is_known_static_action(action):
        return DynamicMatchEvidence(is_dynamic=False)
    f_tpl = _load_template_safe(front_tpl)
    s_tpl = _load_template_safe(side_tpl)
    if f_tpl is None or s_tpl is None:
        return DynamicMatchEvidence(is_dynamic=False)
    f_core = template_active_core(f_tpl.features)
    s_core = template_active_core(s_tpl.features)
    if f_core is None and s_core is None:
        return DynamicMatchEvidence(is_dynamic=False)
    f_feats = _features_from_cached_or_raw(
        f_tpl, front_video, front_raw, view="front", target_stance=target_stance
    )
    s_feats = _features_from_cached_or_raw(
        s_tpl, side_video, side_raw, view="side", target_stance=target_stance
    )
    if f_feats is None or s_feats is None:
        return DynamicMatchEvidence(is_dynamic=False)

    f_active_sec: tuple[float, float] | None = None
    if f_core is not None:
        f_act_f = matched_active_span(
            f_tpl.features, f_feats, front_span_frames[0], front_span_frames[1], f_core[:2]
        )
        if f_act_f is not None:
            f_active_sec = span_to_seconds(front_clock, f_act_f[0], f_act_f[1])
    s_active_sec: tuple[float, float] | None = None
    if s_core is not None:
        s_act_f = matched_active_span(
            s_tpl.features, s_feats, side_span_frames[0], side_span_frames[1], s_core[:2]
        )
        if s_act_f is not None:
            s_active_sec = span_to_seconds(side_clock, s_act_f[0], s_act_f[1])

    f_tpl_fps = float(f_tpl.meta.get("fps") or front_clock.fps or 30.0)
    s_tpl_fps = float(s_tpl.meta.get("fps") or side_clock.fps or 30.0)
    internal_gaps = [
        (f_core[2] / f_tpl_fps if f_core is not None else 0.0),
        (s_core[2] / s_tpl_fps if s_core is not None else 0.0),
    ]
    merge_gap_s = max(_DEFAULT_MERGE_GAP_SECONDS, max(internal_gaps) + 0.10)
    return DynamicMatchEvidence(
        is_dynamic=True,
        front_feats=f_feats,
        side_feats=s_feats,
        front_tpl_feats=f_tpl.features,
        side_tpl_feats=s_tpl.features,
        front_core=f_core[:2] if f_core is not None else None,
        side_core=s_core[:2] if s_core is not None else None,
        front_active_sec=f_active_sec,
        side_active_sec=s_active_sec,
        merge_gap_s=merge_gap_s,
    )


def detect_view_motion_bursts(
    seq_feats: np.ndarray,
    clock: ViewClock,
    *,
    bounds_frames: tuple[int, int] | None = None,
    merge_gap_s: float = _DEFAULT_MERGE_GAP_SECONDS,
) -> list[tuple[float, float]]:
    """在单机位已检出帧上识别离开护位的独立运动簇（物理秒区间），不跨未检出空洞合并。"""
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
    vel = np.zeros(len(idx), dtype=np.float64)
    dt_lim = 2.5 / clock.fps + clock_tol(clock, clock)
    step = np.linalg.norm(np.diff(sub, axis=0), axis=(1, 2))
    valid_step = np.diff(times) <= dt_lim
    step = np.where(valid_step, step, 0.0)
    vel[:-1] = np.maximum(vel[:-1], step)
    vel[1:] = np.maximum(vel[1:], step)

    quiet_n = max(1, len(idx) // 4)
    quiet_idx = np.argsort(vel)[:quiet_n]
    rest_pose = np.median(sub[quiet_idx], axis=0)
    d_rest = np.linalg.norm(sub - rest_pose, axis=(1, 2))
    d_max, v_max = float(d_rest.max()), float(vel.max())
    if d_max < _MIN_DYNAMIC_DISP and v_max < _MIN_DYNAMIC_VEL:
        return []
    thr_d = max(0.05, 0.25 * d_max)
    thr_v = max(0.01, 0.20 * v_max)
    active = np.flatnonzero((d_rest >= thr_d) | (vel >= thr_v))
    if len(active) == 0:
        return []

    raw_spans: list[tuple[float, float]] = []
    run_s = int(active[0])
    prev = run_s
    for cur in active[1:]:
        cur_i = int(cur)
        if cur_i == prev + 1 and float(times[cur_i] - times[prev]) <= dt_lim:
            prev = cur_i
            continue
        raw_spans.append((float(times[run_s]), float(times[prev])))
        run_s = prev = cur_i
    raw_spans.append((float(times[run_s]), float(times[prev])))

    merged: list[tuple[float, float]] = [raw_spans[0]]
    for s_t, e_t in raw_spans[1:]:
        p_s, p_e = merged[-1]
        if s_t - p_e <= merge_gap_s:
            merged[-1] = (p_s, max(p_e, e_t))
        else:
            merged.append((s_t, e_t))
    return merged


def _merge_dual_bursts(
    bursts: Sequence[tuple[float, float]],
    *,
    merge_gap_s: float,
    forbidden_split: tuple[tuple[float, float], tuple[float, float]] | None,
    tol: float,
) -> list[tuple[float, float]]:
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


def project_instance_windows(
    inst: ActionInstance,
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
    anchor_span_s: tuple[float, float] | None = None,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[float, float], str]:
    """核对动作实例核心段的同时有效覆盖并把单轮边界投影至正/侧帧窗口。"""
    active_cov = check_simultaneous_coverage(
        front_clock,
        side_clock,
        inst.active_s[0],
        inst.active_s[1],
        front_bounds=front_bounds,
        side_bounds=side_bounds,
    )
    if not active_cov.covered:
        return None, None, inst.active_s, active_cov.reason
    f_tb = clock_time_bounds(front_clock, front_bounds)
    s_tb = clock_time_bounds(side_clock, side_bounds)
    tol = clock_tol(front_clock, side_clock)
    eval_s, eval_e = inst.window_s
    if (
        anchor_span_s is not None
        and anchor_span_s[0] >= inst.window_s[0] - tol
        and anchor_span_s[1] <= inst.window_s[1] + tol
        and anchor_span_s[0] <= inst.active_s[0] + tol
        and anchor_span_s[1] >= inst.active_s[1] - tol
    ):
        eval_s, eval_e = anchor_span_s
    if f_tb is not None and s_tb is not None:
        eval_s = max(eval_s, f_tb[0], s_tb[0])
        eval_e = min(eval_e, f_tb[1], s_tb[1])
    if eval_e < eval_s:
        eval_s, eval_e = inst.active_s
    f_proj = project_seconds_to_view(
        eval_s, eval_e, front_clock, src_from_ms=side_clock.from_ms, bounds_frames=front_bounds
    )
    s_proj = project_seconds_to_view(
        eval_s, eval_e, side_clock, src_from_ms=front_clock.from_ms, bounds_frames=side_bounds
    )
    f_win = f_proj.frame_window or active_cov.front_window
    s_win = s_proj.frame_window or active_cov.side_window
    if f_win is None or s_win is None:
        err = f"双机位在 {inst.active_s[0]:.2f}–{inst.active_s[1]:.2f} 秒动作实例窗口内帧数不足"
        return None, None, inst.active_s, err
    return f_win, s_win, (eval_s, eval_e), ""


def discover_action_instances(
    evidence: DynamicMatchEvidence,
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
) -> list[ActionInstance]:
    """合并正侧运动簇并按相邻簇中点切分共同动作实例边界，使每个实例仅包含单轮动作。"""
    if not evidence.is_dynamic or evidence.front_feats is None or evidence.side_feats is None:
        return []
    tol = clock_tol(front_clock, side_clock)
    f_act, s_act = evidence.front_active_sec, evidence.side_active_sec
    disjoint_cores = (
        (f_act, s_act)
        if (f_act is not None and s_act is not None and not spans_agree(f_act, s_act, tol=tol))
        else None
    )
    bursts = [
        *detect_view_motion_bursts(
            evidence.front_feats,
            front_clock,
            bounds_frames=front_bounds,
            merge_gap_s=evidence.merge_gap_s,
        ),
        *detect_view_motion_bursts(
            evidence.side_feats,
            side_clock,
            bounds_frames=side_bounds,
            merge_gap_s=evidence.merge_gap_s,
        ),
    ]
    merged = _merge_dual_bursts(
        bursts, merge_gap_s=evidence.merge_gap_s, forbidden_split=disjoint_cores, tol=tol
    )
    if disjoint_cores is not None:
        a_c, b_c = disjoint_cores
        spans_both = any(
            spans_overlap(m, a_c, tol=tol) and spans_overlap(m, b_c, tol=tol) for m in merged
        )
        if len(merged) < 2 or spans_both:
            others = [
                m
                for m in merged
                if not spans_overlap(m, a_c, tol=tol) and not spans_overlap(m, b_c, tol=tol)
            ]
            merged = sorted([*others, a_c, b_c])
    if not merged:
        return []

    tb_list = [
        tb
        for tb in (
            clock_time_bounds(front_clock, front_bounds),
            clock_time_bounds(side_clock, side_bounds),
        )
        if tb is not None
    ]
    if not tb_list:
        return []
    clip_s = min(tb[0] for tb in tb_list)
    clip_e = max(tb[1] for tb in tb_list)
    half_step = 0.5 / max(front_clock.fps, side_clock.fps)

    instances: list[ActionInstance] = []
    for k, burst in enumerate(merged):
        win_s = clip_s if k == 0 else 0.5 * (merged[k - 1][1] + burst[0])
        win_e = (
            clip_e if k == len(merged) - 1 else (0.5 * (burst[1] + merged[k + 1][0]) - half_step)
        )
        win_e = max(win_s, win_e)
        hit_f = f_act is not None and spans_agree(burst, f_act, tol=tol)
        hit_s = s_act is not None and spans_agree(burst, s_act, tol=tol)
        if hit_f and not hit_s:
            src = "front"
        elif hit_s and not hit_f:
            src = "side"
        else:
            src = "shared_overlap"
        instances.append(ActionInstance(window_s=(win_s, win_e), active_s=burst, source=src))
    return instances


def _matched_active_or_span(
    match: Any,
    clock: ViewClock,
    seq_feats: Any,
    tpl_feats: Any,
    core: tuple[int, int] | None,
) -> tuple[tuple[float, float], bool]:
    s_f, e_f, _ = match_bounds(match)
    raw_sec = span_to_seconds(clock, s_f, e_f)
    if seq_feats is None:
        return raw_sec, False
    is_dyn = slice_has_dynamic_motion(seq_feats, s_f, e_f)
    if is_dyn and tpl_feats is not None and core is not None:
        act_f = matched_active_span(tpl_feats, seq_feats, s_f, e_f, core)
        if act_f is not None:
            return span_to_seconds(clock, act_f[0], act_f[1]), True
    return raw_sec, is_dyn


def _pair_mismatch(label: str, f_sp: tuple[float, float], s_sp: tuple[float, float]) -> str:
    return (
        f"双机位子窗重匹配后{label}"
        f"（正面 {f_sp[0]:.2f}–{f_sp[1]:.2f} 秒，侧面 {s_sp[0]:.2f}–{s_sp[1]:.2f} 秒）"
    )


def verify_matched_pair(
    f_res: Any,
    s_res: Any,
    front_clock: ViewClock,
    side_clock: ViewClock,
    evidence: DynamicMatchEvidence,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
) -> tuple[bool, tuple[float, float], str]:
    """硬不变式：核对正侧匹配结果指向同一次动作实例且具备双机位同时有效人体检出覆盖。"""
    f_sec = span_to_seconds(front_clock, *match_bounds(f_res)[:2])
    s_sec = span_to_seconds(side_clock, *match_bounds(s_res)[:2])
    tol = clock_tol(front_clock, side_clock)
    f_cmp, s_cmp, f_dyn, s_dyn = f_sec, s_sec, False, False
    if evidence.is_dynamic and evidence.front_feats is not None and evidence.side_feats is not None:
        f_cmp, f_dyn = _matched_active_or_span(
            f_res, front_clock, evidence.front_feats, evidence.front_tpl_feats, evidence.front_core
        )
        s_cmp, s_dyn = _matched_active_or_span(
            s_res, side_clock, evidence.side_feats, evidence.side_tpl_feats, evidence.side_core
        )
    if f_dyn and s_dyn:
        if not spans_agree(f_cmp, s_cmp, tol=tol):
            return False, f_cmp, _pair_mismatch("实际动作阶段仍不一致", f_cmp, s_cmp)
        v_span = span_focus(f_cmp, s_cmp, tol)
    elif f_dyn != s_dyn:
        v_span = f_cmp if f_dyn else s_cmp
        if not spans_overlap(f_sec, s_sec, tol=tol):
            return False, v_span, _pair_mismatch("区间不重叠", f_sec, s_sec)
    else:
        if not spans_agree(f_sec, s_sec, tol=tol):
            return False, f_sec, _pair_mismatch("区间不一致", f_sec, s_sec)
        v_span = span_focus(f_sec, s_sec, tol)
    cov = check_simultaneous_coverage(
        front_clock,
        side_clock,
        v_span[0],
        v_span[1],
        front_bounds=front_bounds,
        side_bounds=side_bounds,
    )
    return (True, v_span, "") if cov.covered else (False, v_span, cov.reason)
