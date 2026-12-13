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
    detect_view_motion_bursts,
    envelope_seconds,
    envelope_span,
    is_known_static_action,
    matched_active_span,
    matched_segment_spans,
    slice_has_action_motion,
    template_active_core,
    template_segment_cores,
)
from core.evaluation.scoring.exam_alignment_meta import (
    ActionInstance,
    SimultaneousCoverage,
    check_simultaneous_coverage,
    project_instance_windows,
)
from core.evaluation.scoring.exam_clock import (
    ViewClock,
    cached_pose_sequence,
    clock_time_bounds,
    clock_tol,
    match_bounds,
    raw_valid_mask,
    span_focus,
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


def slice_has_dynamic_motion(seq_feats: np.ndarray, start_frame: int, end_frame: int) -> bool:
    """判断给定特征切片内是否存在超过护位抖动阈值的真实动态动作。"""
    return slice_has_action_motion(seq_feats, start_frame, end_frame)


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
    "matched_segment_spans",
    "project_instance_windows",
    "slice_has_dynamic_motion",
    "template_active_core",
    "verify_matched_pair",
]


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
    f_tpl = _load_template_safe(front_tpl)
    s_tpl = _load_template_safe(side_tpl)
    if f_tpl is None or s_tpl is None:
        return DynamicMatchEvidence(is_dynamic=False)
    f_tpl_fps = float(f_tpl.meta.get("fps") or front_clock.fps or 30.0)
    s_tpl_fps = float(s_tpl.meta.get("fps") or side_clock.fps or 30.0)
    f_stance, s_stance = _template_stance(f_tpl), _template_stance(s_tpl)
    f_seg_cores, f_seg_ch, f_gap_s = template_segment_cores(
        f_tpl.features,
        action=action,
        stance=f_stance,
        layout=f_tpl.layout,
        view="front",
        fps=f_tpl_fps,
    )
    s_seg_cores, s_seg_ch, s_gap_s = template_segment_cores(
        s_tpl.features,
        action=action,
        stance=s_stance,
        layout=s_tpl.layout,
        view="side",
        fps=s_tpl_fps,
    )
    if not f_seg_cores and not s_seg_cores:
        return DynamicMatchEvidence(is_dynamic=False)
    f_feats = _features_from_cached_or_raw(
        f_tpl, front_video, front_raw, view="front", target_stance=target_stance
    )
    s_feats = _features_from_cached_or_raw(
        s_tpl, side_video, side_raw, view="side", target_stance=target_stance
    )
    if f_feats is None or s_feats is None:
        return DynamicMatchEvidence(is_dynamic=False)

    f_mapped = matched_segment_spans(
        f_tpl.features, f_feats, front_span_frames[0], front_span_frames[1], f_seg_cores
    )
    s_mapped = matched_segment_spans(
        s_tpl.features, s_feats, side_span_frames[0], side_span_frames[1], s_seg_cores
    )
    f_seg_sec = {k: span_to_seconds(front_clock, sp[0], sp[1]) for k, sp in f_mapped.items()}
    s_seg_sec = {k: span_to_seconds(side_clock, sp[0], sp[1]) for k, sp in s_mapped.items()}
    merge_gap_s = max(DEFAULT_MERGE_GAP_SECONDS, max(f_gap_s, s_gap_s) + 0.10)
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
        merge_gap_s=merge_gap_s,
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
    )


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
    chans = tuple(
        dict.fromkeys([*evidence.front_seg_channels.values(), *evidence.side_seg_channels.values()])
    )
    bursts = [
        *detect_view_motion_bursts(
            evidence.front_feats,
            front_clock,
            bounds_frames=front_bounds,
            merge_gap_s=evidence.merge_gap_s,
            channels=chans,
            stance=evidence.front_stance,
            layout=evidence.front_layout,
            view="front",
        ),
        *detect_view_motion_bursts(
            evidence.side_feats,
            side_clock,
            bounds_frames=side_bounds,
            merge_gap_s=evidence.merge_gap_s,
            channels=chans,
            stance=evidence.side_stance,
            layout=evidence.side_layout,
            view="side",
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
    *,
    channel: str | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
) -> tuple[tuple[float, float], bool]:
    s_f, e_f, _ = match_bounds(match)
    raw_sec = span_to_seconds(clock, s_f, e_f)
    if seq_feats is None:
        return raw_sec, False
    if tpl_feats is not None and core is not None:
        act_f = matched_active_span(tpl_feats, seq_feats, s_f, e_f, core)
        if act_f is not None:
            if slice_has_action_motion(
                seq_feats,
                act_f[0],
                act_f[1],
                channel=channel,
                stance=stance,
                layout=layout,
                view=view,
            ):
                return span_to_seconds(clock, act_f[0], act_f[1]), True
            return raw_sec, False
    return raw_sec, slice_has_action_motion(
        seq_feats, s_f, e_f, channel=channel, stance=stance, layout=layout, view=view
    )


def _pair_mismatch(label: str, f_sp: tuple[float, float], s_sp: tuple[float, float]) -> str:
    return (
        f"双机位子窗重匹配后{label}"
        f"（正面 {f_sp[0]:.2f}–{f_sp[1]:.2f} 秒，侧面 {s_sp[0]:.2f}–{s_sp[1]:.2f} 秒）"
    )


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
    shared = [k for k in evidence.front_seg_cores if k in evidence.side_seg_cores]
    if not (
        evidence.is_dynamic
        and shared
        and evidence.front_feats is not None
        and evidence.side_feats is not None
        and evidence.front_tpl_feats is not None
        and evidence.side_tpl_feats is not None
    ):
        return _verify_single_span(
            f_res, s_res, front_clock, side_clock, evidence, f_sec, s_sec, tol
        )
    f_s, f_e = match_bounds(f_res)[:2]
    s_s, s_e = match_bounds(s_res)[:2]
    f_mapped = matched_segment_spans(
        evidence.front_tpl_feats,
        evidence.front_feats,
        f_s,
        f_e,
        {k: evidence.front_seg_cores[k] for k in shared},
    )
    s_mapped = matched_segment_spans(
        evidence.side_tpl_feats,
        evidence.side_feats,
        s_s,
        s_e,
        {k: evidence.side_seg_cores[k] for k in shared},
    )
    both_spans: list[tuple[float, float]] = []
    f_only_spans: list[tuple[float, float]] = []
    s_only_spans: list[tuple[float, float]] = []
    for seg in shared:
        f_sp, s_sp = f_mapped[seg], s_mapped[seg]
        f_dyn = slice_has_action_motion(
            evidence.front_feats,
            f_sp[0],
            f_sp[1],
            channel=evidence.front_seg_channels.get(seg),
            stance=evidence.front_stance,
            layout=evidence.front_layout,
            view="front",
        )
        s_dyn = slice_has_action_motion(
            evidence.side_feats,
            s_sp[0],
            s_sp[1],
            channel=evidence.side_seg_channels.get(seg),
            stance=evidence.side_stance,
            layout=evidence.side_layout,
            view="side",
        )
        f_sp_sec = span_to_seconds(front_clock, f_sp[0], f_sp[1])
        s_sp_sec = span_to_seconds(side_clock, s_sp[0], s_sp[1])
        if f_dyn and s_dyn:
            if not spans_agree(f_sp_sec, s_sp_sec, tol=tol):
                return False, [f_sp_sec], _pair_mismatch("实际动作阶段仍不一致", f_sp_sec, s_sp_sec)
            both_spans.append(span_focus(f_sp_sec, s_sp_sec, tol))
        elif f_dyn:
            f_only_spans.append(f_sp_sec)
        elif s_dyn:
            s_only_spans.append(s_sp_sec)
    if both_spans:
        return True, [*both_spans, *f_only_spans, *s_only_spans], ""
    if f_only_spans and s_only_spans:
        f_env, s_env = envelope_seconds(f_only_spans), envelope_seconds(s_only_spans)
        assert f_env is not None and s_env is not None
        if not spans_agree(f_env, s_env, tol=tol):
            return False, [f_env], _pair_mismatch("实际动作阶段仍不一致", f_env, s_env)
        return True, [*f_only_spans, *s_only_spans], ""
    if f_only_spans or s_only_spans:
        one_spans = f_only_spans or s_only_spans
        if not spans_overlap(f_sec, s_sec, tol=tol):
            return False, one_spans, _pair_mismatch("区间不重叠", f_sec, s_sec)
        return True, one_spans, ""
    if not spans_agree(f_sec, s_sec, tol=tol):
        return False, [f_sec], _pair_mismatch("区间不一致", f_sec, s_sec)
    return True, [span_focus(f_sec, s_sec, tol)], ""


def _verify_single_span(
    f_res: Any,
    s_res: Any,
    front_clock: ViewClock,
    side_clock: ViewClock,
    evidence: DynamicMatchEvidence,
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    tol: float,
) -> tuple[bool, list[tuple[float, float]], str]:
    f_cmp, s_cmp, f_dyn, s_dyn = f_sec, s_sec, False, False
    if evidence.is_dynamic and evidence.front_feats is not None and evidence.side_feats is not None:
        f_ch = next(iter(evidence.front_seg_channels.values()), None)
        s_ch = next(iter(evidence.side_seg_channels.values()), None)
        f_cmp, f_dyn = _matched_active_or_span(
            f_res,
            front_clock,
            evidence.front_feats,
            evidence.front_tpl_feats,
            evidence.front_core,
            channel=f_ch,
            stance=evidence.front_stance,
            layout=evidence.front_layout,
            view="front",
        )
        s_cmp, s_dyn = _matched_active_or_span(
            s_res,
            side_clock,
            evidence.side_feats,
            evidence.side_tpl_feats,
            evidence.side_core,
            channel=s_ch,
            stance=evidence.side_stance,
            layout=evidence.side_layout,
            view="side",
        )
    if f_dyn and s_dyn:
        if not spans_agree(f_cmp, s_cmp, tol=tol):
            return False, [f_cmp], _pair_mismatch("实际动作阶段仍不一致", f_cmp, s_cmp)
        return True, [span_focus(f_cmp, s_cmp, tol)], ""
    if f_dyn != s_dyn:
        v_span = f_cmp if f_dyn else s_cmp
        if not spans_overlap(f_sec, s_sec, tol=tol):
            return False, [v_span], _pair_mismatch("区间不重叠", f_sec, s_sec)
        return True, [v_span], ""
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
