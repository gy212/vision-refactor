# -*- coding: utf-8 -*-
"""动态动作有效核心段、DTW 回溯实际命中阶段与双机位共同动作实例边界推导。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluation.scoring.exam_action_phases import (
    DEFAULT_MERGE_GAP_SECONDS,
    is_known_static_action,
    slice_has_action_motion,
    template_active_core,
)
from core.evaluation.scoring.exam_alignment_meta import (
    ActionInstance,
    SimultaneousCoverage,
    check_simultaneous_coverage,
    project_instance_windows,
)
from core.evaluation.scoring.exam_clock import (
    ViewClock,
    clock_time_bounds,
    clock_tol,
    match_bounds,
    span_focus,
    span_to_seconds,
    spans_agree,
    spans_overlap,
)
from core.evaluation.scoring.exam_motion_bursts import (
    DynamicMatchEvidence,
    complementary_segments_agree,
    detect_view_motion_bursts,
    dual_motion_bursts,
    dynamic_seg_map,
    envelope_seconds,
    envelope_span,
    extract_dual_template_cores,
    features_from_cached_or_raw,
    load_template_safe,
    matched_active_span,
    matched_segment_spans,
    merge_dual_bursts,
    partner_stays_at_endpoint_during_core,
    span_crosses_extra_burst,
)


def slice_has_dynamic_motion(seq_feats: np.ndarray, start_frame: int, end_frame: int) -> bool:
    """判断给定特征切片内是否存在超过护位抖动阈值的真实动态动作。"""
    return slice_has_action_motion(seq_feats, start_frame, end_frame)


__all__ = [
    "ActionInstance",
    "DynamicMatchEvidence",
    "SimultaneousCoverage",
    "check_simultaneous_coverage",
    "complementary_segments_agree",
    "detect_view_motion_bursts",
    "discover_action_instances",
    "inspect_dynamic_match_evidence",
    "is_known_static_action",
    "matched_active_span",
    "matched_segment_spans",
    "project_instance_windows",
    "slice_has_dynamic_motion",
    "span_crosses_extra_burst",
    "template_active_core",
    "verify_matched_pair",
    "verify_segment_spans",
]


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
    """提取动态动作双面特征与各发力段实际命中的物理时段；静态动作或缺少特征时返回非动态标记。"""
    if is_known_static_action(action):
        return DynamicMatchEvidence(is_dynamic=False)
    f_tpl = load_template_safe(front_tpl)
    s_tpl = load_template_safe(side_tpl)
    if f_tpl is None or s_tpl is None:
        return DynamicMatchEvidence(is_dynamic=False)
    f_tpl_fps = float(f_tpl.meta.get("fps") or front_clock.fps or 30.0)
    s_tpl_fps = float(s_tpl.meta.get("fps") or side_clock.fps or 30.0)
    (
        f_stance,
        s_stance,
        f_seg_cores,
        s_seg_cores,
        f_seg_ch,
        s_seg_ch,
        max_gap_s,
        f_thrs,
        s_thrs,
    ) = extract_dual_template_cores(f_tpl, s_tpl, action=action, f_fps=f_tpl_fps, s_fps=s_tpl_fps)
    if not f_seg_cores and not s_seg_cores:
        return DynamicMatchEvidence(is_dynamic=False)
    f_feats = features_from_cached_or_raw(
        f_tpl, front_video, front_raw, view="front", target_stance=target_stance
    )
    s_feats = features_from_cached_or_raw(
        s_tpl, side_video, side_raw, view="side", target_stance=target_stance
    )
    if f_feats is None or s_feats is None:
        return DynamicMatchEvidence(is_dynamic=False)
    f_seg_sec = dynamic_seg_map(
        f_tpl.features,
        f_feats,
        {"start": front_span_frames[0], "end": front_span_frames[1]},
        front_clock,
        f_seg_cores,
        f_seg_ch,
        f_thrs,
        stance=f_stance,
        layout=f_tpl.layout,
        view="front",
    )
    s_seg_sec = dynamic_seg_map(
        s_tpl.features,
        s_feats,
        {"start": side_span_frames[0], "end": side_span_frames[1]},
        side_clock,
        s_seg_cores,
        s_seg_ch,
        s_thrs,
        stance=s_stance,
        layout=s_tpl.layout,
        view="side",
    )
    max_tpl_dur_s = max(
        len(f_tpl.features) / max(f_tpl_fps, 1.0), len(s_tpl.features) / max(s_tpl_fps, 1.0)
    )
    return DynamicMatchEvidence(
        is_dynamic=True,
        front_feats=f_feats,
        side_feats=s_feats,
        front_tpl_feats=f_tpl.features,
        side_tpl_feats=s_tpl.features,
        front_core=envelope_span(list(f_seg_cores.values())),
        side_core=envelope_span(list(s_seg_cores.values())),
        front_active_sec=envelope_seconds(list(f_seg_sec.values())),
        side_active_sec=envelope_seconds(list(s_seg_sec.values())),
        merge_gap_s=max(DEFAULT_MERGE_GAP_SECONDS, max_gap_s + 0.10),
        front_seg_cores=f_seg_cores,
        side_seg_cores=s_seg_cores,
        front_seg_channels=f_seg_ch,
        side_seg_channels=s_seg_ch,
        front_seg_active_sec=f_seg_sec,
        side_seg_active_sec=s_seg_sec,
        front_stance=f_stance,
        side_stance=s_stance,
        front_layout=f_tpl.layout,
        side_layout=s_tpl.layout,
        action=action,
        front_match_sec=span_to_seconds(front_clock, front_span_frames[0], front_span_frames[1]),
        side_match_sec=span_to_seconds(side_clock, side_span_frames[0], side_span_frames[1]),
        max_tpl_dur_s=max_tpl_dur_s,
        front_seg_thresholds=f_thrs,
        side_seg_thresholds=s_thrs,
    )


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
    shared = [k for k in evidence.front_seg_active_sec if k in evidence.side_seg_active_sec]
    complementary_same = (
        not shared
        and f_act is not None
        and s_act is not None
        and evidence.front_match_sec is not None
        and evidence.side_match_sec is not None
        and spans_agree(evidence.front_match_sec, evidence.side_match_sec, tol=tol)
    )
    disjoint_cores = (
        (f_act, s_act)
        if (
            not complementary_same
            and f_act is not None
            and s_act is not None
            and not spans_agree(f_act, s_act, tol=tol)
        )
        else None
    )
    bursts = dual_motion_bursts(
        evidence, front_clock, side_clock, front_bounds=front_bounds, side_bounds=side_bounds
    )
    merged = merge_dual_bursts(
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
    clip_s, clip_e = min(tb[0] for tb in tb_list), max(tb[1] for tb in tb_list)
    half_step = 0.5 / max(front_clock.fps, side_clock.fps)

    instances: list[ActionInstance] = []
    for k, burst in enumerate(merged):
        win_s = clip_s if k == 0 else min(burst[0], 0.5 * (merged[k - 1][1] + burst[0]))
        win_e = (
            clip_e
            if k == len(merged) - 1
            else max(burst[1], 0.5 * (burst[1] + merged[k + 1][0]) - half_step)
        )
        win_s = max(clip_s, win_s)
        win_e = min(clip_e, max(win_s, win_e))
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


def _pair_mismatch(label: str, f_sp: tuple[float, float], s_sp: tuple[float, float]) -> str:
    return (
        f"双机位子窗重匹配后{label}"
        f"（正面 {f_sp[0]:.2f}–{f_sp[1]:.2f} 秒，侧面 {s_sp[0]:.2f}–{s_sp[1]:.2f} 秒）"
    )


def _single_side_spans_ok(
    one: Sequence[tuple[float, float]],
    *,
    f_is_dyn: bool,
    f_res: Any | None,
    s_res: Any | None,
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    tol: float,
    front_clock: ViewClock,
    side_clock: ViewClock,
    evidence: DynamicMatchEvidence,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
    allow_guard_endpoint: bool,
) -> bool:
    other_sec = s_sec if f_is_dyn else f_sec
    if span_crosses_extra_burst(
        evidence,
        other_sec,
        one,
        front_clock,
        side_clock,
        front_bounds=front_bounds,
        side_bounds=side_bounds,
    ):
        return False
    other_match = s_res if f_is_dyn else f_res
    other_feats = evidence.side_feats if f_is_dyn else evidence.front_feats
    can_stay = (
        allow_guard_endpoint
        and other_match is not None
        and other_feats is not None
        and spans_overlap(f_sec, s_sec, tol=tol)
    )
    for sp in one:
        if spans_overlap(sp, other_sec, tol=tol):
            continue
        if not can_stay or not partner_stays_at_endpoint_during_core(
            other_feats,
            side_clock if f_is_dyn else front_clock,
            other_match,
            other_sec,
            sp,
            evidence.side_seg_thresholds if f_is_dyn else evidence.front_seg_thresholds,
            src_from_ms=front_clock.from_ms if f_is_dyn else side_clock.from_ms,
            other_bounds=side_bounds if f_is_dyn else front_bounds,
        ):
            return False
    return True


def verify_segment_spans(
    f_dyn_map: Mapping[str, tuple[float, float]],
    s_dyn_map: Mapping[str, tuple[float, float]],
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    tol: float,
    front_clock: ViewClock,
    side_clock: ViewClock,
    evidence: DynamicMatchEvidence,
    *,
    f_res: Any | None = None,
    s_res: Any | None = None,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
    required_active_s: tuple[float, float] | None = None,
    allow_guard_endpoint: bool = True,
) -> tuple[bool, list[tuple[float, float]], str]:
    """统一核对双机位各发力段（双见、互补、单见、静态）的同次时序一致性与候选核心覆盖。"""
    both_spans: list[tuple[float, float]] = []
    for seg in (k for k in f_dyn_map if k in s_dyn_map):
        if not spans_agree(f_dyn_map[seg], s_dyn_map[seg], tol=tol):
            return (
                False,
                [f_dyn_map[seg]],
                _pair_mismatch("实际动作阶段仍不一致", f_dyn_map[seg], s_dyn_map[seg]),
            )
        both_spans.append(span_focus(f_dyn_map[seg], s_dyn_map[seg], tol))
    f_only = [sp for k, sp in f_dyn_map.items() if k not in s_dyn_map]
    s_only = [sp for k, sp in s_dyn_map.items() if k not in f_dyn_map]
    focus_spans: list[tuple[float, float]]
    if both_spans:
        focus_spans = [*both_spans, *f_only, *s_only]
    elif f_only and s_only:
        ok_c, spans_c = complementary_segments_agree(
            evidence,
            f_dyn_map,
            s_dyn_map,
            f_sec,
            s_sec,
            front_clock,
            side_clock,
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        )
        if not ok_c:
            return False, [f_only[0]], _pair_mismatch("实际动作阶段仍不一致", f_only[0], s_only[0])
        focus_spans = spans_c
    elif f_only or s_only:
        one = f_only or s_only
        core_env = envelope_seconds(one) or one[0]
        if not _single_side_spans_ok(
            one,
            f_is_dyn=bool(f_only),
            f_res=f_res,
            s_res=s_res,
            f_sec=f_sec,
            s_sec=s_sec,
            tol=tol,
            front_clock=front_clock,
            side_clock=side_clock,
            evidence=evidence,
            front_bounds=front_bounds,
            side_bounds=side_bounds,
            allow_guard_endpoint=allow_guard_endpoint,
        ):
            return False, [core_env], _pair_mismatch("未覆盖真实发力阶段", f_sec, s_sec)
        focus_spans = one
    else:
        if required_active_s is not None:
            return False, [required_active_s], "双机位子窗重匹配后均无目标肢体真实发力"
        if not spans_agree(f_sec, s_sec, tol=tol):
            return False, [f_sec], _pair_mismatch("区间不一致", f_sec, s_sec)
        return True, [span_focus(f_sec, s_sec, tol)], ""
    req_segs = set(evidence.front_seg_cores) & set(evidence.side_seg_cores)
    if evidence.is_dynamic and len(req_segs) > 1:
        covered_segs = set(f_dyn_map) | set(s_dyn_map)
        if not req_segs.issubset(covered_segs):
            fallback_sp = next(iter(focus_spans), required_active_s or f_sec)
            return False, [fallback_sp], "双机位匹配未完整覆盖组合动作全部发力段"
    if required_active_s is not None and not any(
        spans_overlap(sp, required_active_s, tol=tol) for sp in focus_spans
    ):
        return False, [required_active_s], "双机位子窗重匹配后未覆盖候选动作核心阶段"
    return True, focus_spans, ""


def verify_matched_pair(
    f_res: Any,
    s_res: Any,
    front_clock: ViewClock,
    side_clock: ViewClock,
    evidence: DynamicMatchEvidence,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
    required_active_s: tuple[float, float] | None = None,
) -> tuple[bool, tuple[float, float], str]:
    """硬不变式：核对正侧匹配结果指向同一次动作实例且全部发力段具备双机位同时有效人体检出覆盖。"""
    f_sec = span_to_seconds(front_clock, *match_bounds(f_res)[:2])
    s_sec = span_to_seconds(side_clock, *match_bounds(s_res)[:2])
    tol = clock_tol(front_clock, side_clock)
    has_dyn = (
        evidence.is_dynamic
        and evidence.front_feats is not None
        and evidence.side_feats is not None
        and evidence.front_tpl_feats is not None
        and evidence.side_tpl_feats is not None
    )
    if has_dyn:
        assert evidence.front_tpl_feats is not None and evidence.front_feats is not None
        assert evidence.side_tpl_feats is not None and evidence.side_feats is not None
        f_dyn = dynamic_seg_map(
            evidence.front_tpl_feats,
            evidence.front_feats,
            f_res,
            front_clock,
            evidence.front_seg_cores,
            evidence.front_seg_channels,
            evidence.front_seg_thresholds,
            stance=evidence.front_stance,
            layout=evidence.front_layout,
            view="front",
        )
        s_dyn = dynamic_seg_map(
            evidence.side_tpl_feats,
            evidence.side_feats,
            s_res,
            side_clock,
            evidence.side_seg_cores,
            evidence.side_seg_channels,
            evidence.side_seg_thresholds,
            stance=evidence.side_stance,
            layout=evidence.side_layout,
            view="side",
        )
    else:
        f_dyn, s_dyn = {}, {}
    ok, focus_spans, err = verify_segment_spans(
        f_dyn,
        s_dyn,
        f_sec,
        s_sec,
        tol,
        front_clock,
        side_clock,
        evidence,
        f_res=f_res,
        s_res=s_res,
        front_bounds=front_bounds,
        side_bounds=side_bounds,
        required_active_s=required_active_s if has_dyn else None,
        allow_guard_endpoint=True,
    )
    if not ok:
        return False, focus_spans[0], err
    for v_span in focus_spans:
        cov = check_simultaneous_coverage(
            front_clock,
            side_clock,
            v_span[0],
            v_span[1],
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        )
        if not cov.covered:
            return False, v_span, cov.reason
    env = envelope_seconds(focus_spans)
    return True, env if env is not None else focus_spans[0], ""
