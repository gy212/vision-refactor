# -*- coding: utf-8 -*-
"""动态动作有效核心段、DTW 回溯实际命中阶段与双机位共同动作实例边界推导。"""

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
    is_known_static_action,
    segments_respect_catalog_order,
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
    detect_view_motion_bursts,
    envelope_seconds,
    envelope_span,
    extract_dual_template_cores,
    features_from_cached_or_raw,
    load_template_safe,
    matched_active_span,
    matched_segment_spans,
    merge_dual_bursts,
)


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
    f_map = matched_segment_spans(
        f_tpl.features, f_feats, front_span_frames[0], front_span_frames[1], f_seg_cores
    )
    s_map = matched_segment_spans(
        s_tpl.features, s_feats, side_span_frames[0], side_span_frames[1], s_seg_cores
    )
    f_seg_sec = {k: span_to_seconds(front_clock, sp[0], sp[1]) for k, sp in f_map.items()}
    s_seg_sec = {k: span_to_seconds(side_clock, sp[0], sp[1]) for k, sp in s_map.items()}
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


def _dual_motion_bursts(
    evidence: DynamicMatchEvidence,
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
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
        _dual_motion_bursts(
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
    bursts = _dual_motion_bursts(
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


def _dynamic_seg_map(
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


def _verify_segment_spans(
    f_res: Any,
    s_res: Any,
    front_clock: ViewClock,
    side_clock: ViewClock,
    evidence: DynamicMatchEvidence,
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    tol: float,
) -> tuple[bool, list[tuple[float, float]], str]:
    if not (
        evidence.is_dynamic
        and evidence.front_feats is not None
        and evidence.side_feats is not None
        and evidence.front_tpl_feats is not None
        and evidence.side_tpl_feats is not None
    ):
        if not spans_agree(f_sec, s_sec, tol=tol):
            return False, [f_sec], _pair_mismatch("区间不一致", f_sec, s_sec)
        return True, [span_focus(f_sec, s_sec, tol)], ""
    f_dyn_map = _dynamic_seg_map(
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
    s_dyn_map = _dynamic_seg_map(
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
    if both_spans:
        return True, [*both_spans, *f_only, *s_only], ""
    if f_only and s_only:
        all_sp = [*f_only, *s_only]
        env = envelope_seconds(all_sp) or f_only[0]
        dur_ok = evidence.max_tpl_dur_s <= 0.0 or (env[1] - env[0]) <= evidence.max_tpl_dur_s + tol
        if not (
            spans_agree(f_sec, s_sec, tol=tol)
            and dur_ok
            and segments_respect_catalog_order(evidence.action, f_dyn_map, s_dyn_map, tol=tol)
        ):
            return False, [f_only[0]], _pair_mismatch("实际动作阶段仍不一致", f_only[0], s_only[0])
        return True, all_sp, ""
    if f_only or s_only:
        one = f_only or s_only
        if not spans_overlap(f_sec, s_sec, tol=tol):
            return False, one, _pair_mismatch("区间不重叠", f_sec, s_sec)
        return True, one, ""
    if not spans_agree(f_sec, s_sec, tol=tol):
        return False, [f_sec], _pair_mismatch("区间不一致", f_sec, s_sec)
    return True, [span_focus(f_sec, s_sec, tol)], ""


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
    """硬不变式：核对正侧匹配结果指向同一次动作实例且全部发力段具备双机位同时有效人体检出覆盖。"""
    f_sec = span_to_seconds(front_clock, *match_bounds(f_res)[:2])
    s_sec = span_to_seconds(side_clock, *match_bounds(s_res)[:2])
    tol = clock_tol(front_clock, side_clock)
    ok, focus_spans, err = _verify_segment_spans(
        f_res, s_res, front_clock, side_clock, evidence, f_sec, s_sec, tol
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
