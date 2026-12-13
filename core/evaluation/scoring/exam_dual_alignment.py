# -*- coding: utf-8 -*-
"""双摄整段及子窗模板匹配的同次最佳成对对齐、冲突证据封装与双池明细回写。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from core.evaluation.action_catalog import ACTIONS
from core.evaluation.phase_alignment import TIME_BOUNDARY_TOLERANCE_SECONDS
from core.evaluation.scoring.exam_clock import (
    ViewClock,
    clock_time_bounds,
    clock_tol,
    match_bounds,
    project_seconds_to_view,
    resolve_view_clock,
    span_to_seconds,
    spans_agree,
)
from core.evaluation.templates import base_action_name

WindowMatcher = Callable[[Path, Path, str, tuple[int, int]], Any | None]
_PairCandidate = tuple[str, Any, Any, tuple[float, float], float]


@dataclass(frozen=True)
class DualAlignmentResult:
    """单个动作的双面同次对齐结果：最终双面匹配、同次双面均分及可追溯元数据。"""

    front_match: Any
    side_match: Any
    dual_score: float
    same_instance: bool
    conflict: bool
    conflict_reason: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _ViewTarget:
    tpl: Path
    video: Path
    clock: ViewClock
    bounds: tuple[int, int] | None


@dataclass(frozen=True)
class _PairContext:
    front_clock: ViewClock
    side_clock: ViewClock
    ind_front: Any
    ind_side: Any
    ind_f_sec: tuple[float, float]
    ind_s_sec: tuple[float, float]
    order_meta: Mapping[str, Any] | None


def _format_action_order(order: Sequence[str]) -> str:
    return "→".join(ACTIONS.get(act, act) for act in order)


def _round_span(span: tuple[float, float]) -> list[float]:
    return [round(float(span[0]), 4), round(float(span[1]), 4)]


def _view_entry(match: Any, ind_match: Any, clock: ViewClock) -> dict[str, Any]:
    s_f, e_f, score = match_bounds(match)
    is_f, ie_f, ind_score = match_bounds(ind_match)
    return {
        "segment": [int(s_f), int(e_f)],
        "seconds": _round_span(span_to_seconds(clock, s_f, e_f)),
        "score": float(score),
        "independent_segment": [int(is_f), int(ie_f)],
        "independent_seconds": _round_span(span_to_seconds(clock, is_f, ie_f)),
        "independent_score": float(ind_score),
    }


def _build_conflict_reason(
    ctx: _PairContext,
    *,
    anchor_view: str | None,
    interval_s: tuple[float, float] | None,
    ind_disagreed: bool,
    rejected: Sequence[Mapping[str, Any]],
    unresolved_cause: str = "",
) -> str:
    prefix = ""
    if ctx.order_meta and ctx.order_meta.get("order_conflict"):
        f_ord = _format_action_order(ctx.order_meta.get("independent_front_order", ()))
        s_ord = _format_action_order(ctx.order_meta.get("independent_side_order", ()))
        u_ord = _format_action_order(ctx.order_meta.get("unified_order", ()))
        prefix = f"正侧多动作时间顺序冲突（正面：{f_ord}；侧面：{s_ord}），已统一顺序为{u_ord}"
    head = f"{prefix}；" if prefix else ""
    span_desc = (
        f"正面 {ctx.ind_f_sec[0]:.2f}–{ctx.ind_f_sec[1]:.2f} 秒，"
        f"侧面 {ctx.ind_s_sec[0]:.2f}–{ctx.ind_s_sec[1]:.2f} 秒"
    )
    if unresolved_cause:
        return f"{head}正侧独立最佳匹配区间不相交（{span_desc}），{unresolved_cause}"
    if not ind_disagreed:
        return prefix
    view_label = {"front": "正面", "side": "侧面", "shared_overlap": "双机位共同覆盖"}.get(
        anchor_view or "", "同次"
    )
    rej_parts = [str(r["reason"]) for r in rejected if r.get("reason")]
    rej_note = f"（{'；'.join(rej_parts)}）" if rej_parts else ""
    span_txt = (
        f"{interval_s[0]:.2f}–{interval_s[1]:.2f} 秒" if interval_s is not None else "同一物理区间"
    )
    return (
        f"{head}正侧独立最佳匹配区间不相交（{span_desc}）{rej_note}，"
        f"已按{view_label}区间 {span_txt} 对齐至同一次动作"
    )


def _candidate_rank(cand: _PairCandidate) -> tuple[float, ...]:
    _anchor, f_m, s_m, interval_s, dual_score = cand
    f_score = match_bounds(f_m)[2]
    s_score = match_bounds(s_m)[2]
    return (round(dual_score, 12), round(min(f_score, s_score), 12), -round(interval_s[0], 6))


def _evaluate_candidate_pair(
    anchor_view: str,
    anchor_match: Any,
    anchor_clock: ViewClock,
    partner: _ViewTarget,
    partner_view: str,
    window_matcher: WindowMatcher,
) -> tuple[_PairCandidate | None, dict[str, Any] | None]:
    a_s_f, a_e_f, a_score = match_bounds(anchor_match)
    interval_s = span_to_seconds(anchor_clock, a_s_f, a_e_f)
    proj = project_seconds_to_view(
        interval_s[0],
        interval_s[1],
        partner.clock,
        src_from_ms=anchor_clock.from_ms,
        bounds_frames=partner.bounds,
    )
    if not proj.covered or proj.frame_window is None:
        return None, {
            "anchor_view": anchor_view,
            "interval_seconds": _round_span(interval_s),
            "reason": proj.reason,
        }
    partner_match = window_matcher(partner.tpl, partner.video, partner_view, proj.frame_window)
    if partner_match is None:
        return None, {
            "anchor_view": anchor_view,
            "interval_seconds": _round_span(interval_s),
            "reason": f"对侧机位在 {interval_s[0]:.2f}–{interval_s[1]:.2f} 秒子窗内未返回匹配",
        }
    dual_score = 0.5 * (a_score + match_bounds(partner_match)[2])
    pair = (
        (anchor_match, partner_match) if anchor_view == "front" else (partner_match, anchor_match)
    )
    return (anchor_view, pair[0], pair[1], interval_s, dual_score), None


def _try_shared_overlap_pair(
    front: _ViewTarget, side: _ViewTarget, window_matcher: WindowMatcher
) -> _PairCandidate | None:
    f_tb = clock_time_bounds(front.clock, front.bounds)
    s_tb = clock_time_bounds(side.clock, side.bounds)
    if f_tb is None or s_tb is None:
        return None
    shared_s, shared_e = max(f_tb[0], s_tb[0]), min(f_tb[1], s_tb[1])
    if shared_e <= shared_s + TIME_BOUNDARY_TOLERANCE_SECONDS:
        return None
    f_proj = project_seconds_to_view(
        shared_s, shared_e, front.clock, src_from_ms=side.clock.from_ms, bounds_frames=front.bounds
    )
    s_proj = project_seconds_to_view(
        shared_s, shared_e, side.clock, src_from_ms=front.clock.from_ms, bounds_frames=side.bounds
    )
    if not (f_proj.covered and s_proj.covered and f_proj.frame_window and s_proj.frame_window):
        return None
    f_sub = window_matcher(front.tpl, front.video, "front", f_proj.frame_window)
    s_sub = window_matcher(side.tpl, side.video, "side", s_proj.frame_window)
    if f_sub is None or s_sub is None:
        return None
    f_sub_s, f_sub_e, f_sub_sc = match_bounds(f_sub)
    s_sub_s, s_sub_e, s_sub_sc = match_bounds(s_sub)
    f_sec = span_to_seconds(front.clock, f_sub_s, f_sub_e)
    s_sec = span_to_seconds(side.clock, s_sub_s, s_sub_e)
    if spans_agree(f_sec, s_sec, tol=clock_tol(front.clock, side.clock)):
        return (
            "shared_overlap",
            f_sub,
            s_sub,
            (min(f_sec[0], s_sec[0]), max(f_sec[1], s_sec[1])),
            0.5 * (f_sub_sc + s_sub_sc),
        )
    sub_f = _ViewTarget(front.tpl, front.video, front.clock, f_proj.frame_window)
    sub_s = _ViewTarget(side.tpl, side.video, side.clock, s_proj.frame_window)
    inner_cands = []
    for a_view, a_m, a_clk, p_tgt, p_view in (
        ("front", f_sub, front.clock, sub_s, "side"),
        ("side", s_sub, side.clock, sub_f, "front"),
    ):
        cand, _ = _evaluate_candidate_pair(a_view, a_m, a_clk, p_tgt, p_view, window_matcher)
        if cand is not None:
            inner_cands.append(cand)
    if not inner_cands:
        return None
    best = max(inner_cands, key=_candidate_rank)
    return ("shared_overlap", best[1], best[2], best[3], best[4])


def _pack_result(
    ctx: _PairContext,
    front_match: Any,
    side_match: Any,
    *,
    status: str,
    same_instance: bool,
    conflict: bool,
    conflict_reason: str,
    anchor_view: str | None,
    interval_s: tuple[float, float] | None,
    dual_score: float,
    rejected: Sequence[dict[str, Any]] = (),
) -> DualAlignmentResult:
    meta: dict[str, Any] = {
        "status": status,
        "same_instance": same_instance,
        "conflict": conflict,
        "conflict_reason": conflict_reason,
        "anchor_view": anchor_view,
        "interval_seconds": None if interval_s is None else _round_span(interval_s),
        "front": _view_entry(front_match, ctx.ind_front, ctx.front_clock),
        "side": _view_entry(side_match, ctx.ind_side, ctx.side_clock),
    }
    if ctx.order_meta and ctx.order_meta.get("order_conflict"):
        meta["order_conflict"] = True
        meta["independent_front_order"] = list(ctx.order_meta.get("independent_front_order", ()))
        meta["independent_side_order"] = list(ctx.order_meta.get("independent_side_order", ()))
        meta["unified_order"] = list(ctx.order_meta.get("unified_order", ()))
    if rejected:
        meta["rejected_candidates"] = list(rejected)
    return DualAlignmentResult(
        front_match=front_match,
        side_match=side_match,
        dual_score=float(dual_score),
        same_instance=same_instance,
        conflict=conflict,
        conflict_reason=conflict_reason,
        metadata=meta,
    )


def _search_best_pair(
    front_match: Any,
    side_match: Any,
    front: _ViewTarget,
    side: _ViewTarget,
    window_matcher: WindowMatcher,
) -> tuple[_PairCandidate | None, list[dict[str, Any]]]:
    candidates: list[_PairCandidate] = []
    rejected: list[dict[str, Any]] = []
    for a_view, a_m, a_clk, p_tgt, p_view in (
        ("front", front_match, front.clock, side, "side"),
        ("side", side_match, side.clock, front, "front"),
    ):
        cand, rej = _evaluate_candidate_pair(a_view, a_m, a_clk, p_tgt, p_view, window_matcher)
        if cand is not None:
            candidates.append(cand)
        if rej is not None:
            rejected.append(rej)
    if not candidates:
        shared = _try_shared_overlap_pair(front, side, window_matcher)
        if shared is not None:
            candidates.append(shared)
    return (max(candidates, key=_candidate_rank) if candidates else None), rejected


def _agreed_alignment(
    ctx: _PairContext,
    front_match: Any,
    side_match: Any,
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    ind_disagreed: bool,
) -> DualAlignmentResult:
    has_order_conflict = bool(ctx.order_meta and ctx.order_meta.get("order_conflict"))
    conflict = has_order_conflict or ind_disagreed
    if has_order_conflict:
        status = "order_conflict_realigned"
    elif ind_disagreed:
        status = "realigned"
    else:
        status = "agreed"
    anchor = (
        str(ctx.order_meta.get("anchor_view") or "agreed") if conflict and ctx.order_meta else None
    )
    interval_s = (min(f_sec[0], s_sec[0]), max(f_sec[1], s_sec[1]))
    reason = ""
    if conflict:
        reason = _build_conflict_reason(
            ctx, anchor_view=anchor, interval_s=interval_s, ind_disagreed=ind_disagreed, rejected=()
        )
    dual = 0.5 * (match_bounds(front_match)[2] + match_bounds(side_match)[2])
    return _pack_result(
        ctx,
        front_match,
        side_match,
        status=status,
        same_instance=True,
        conflict=conflict,
        conflict_reason=reason,
        anchor_view=anchor,
        interval_s=interval_s,
        dual_score=dual,
    )


def _unresolved_alignment(
    ctx: _PairContext,
    front_match: Any,
    side_match: Any,
    cause: str,
    rejected: Sequence[dict[str, Any]] = (),
) -> DualAlignmentResult:
    reason = _build_conflict_reason(
        ctx,
        anchor_view=None,
        interval_s=None,
        ind_disagreed=True,
        rejected=rejected,
        unresolved_cause=cause,
    )
    return _pack_result(
        ctx,
        front_match,
        side_match,
        status="unresolved",
        same_instance=False,
        conflict=True,
        conflict_reason=reason,
        anchor_view=None,
        interval_s=None,
        dual_score=0.0,
        rejected=rejected,
    )


def align_dual_action_match(
    front_match: Any,
    side_match: Any,
    *,
    front_tpl: Path | None,
    side_tpl: Path | None,
    front_video: Path | None,
    side_video: Path | None,
    front_clock: ViewClock,
    side_clock: ViewClock,
    window_matcher: WindowMatcher | None,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
    independent_front: Any | None = None,
    independent_side: Any | None = None,
    order_meta: Mapping[str, Any] | None = None,
) -> DualAlignmentResult:
    """对双面模板单次整段/子窗匹配执行同次最佳成对对齐，绝不跨轮拼接满分。"""
    ind_f = front_match if independent_front is None else independent_front
    ind_s = side_match if independent_side is None else independent_side
    f_sec = span_to_seconds(front_clock, *match_bounds(front_match)[:2])
    s_sec = span_to_seconds(side_clock, *match_bounds(side_match)[:2])
    ctx = _PairContext(
        front_clock=front_clock,
        side_clock=side_clock,
        ind_front=ind_f,
        ind_side=ind_s,
        ind_f_sec=span_to_seconds(front_clock, *match_bounds(ind_f)[:2]),
        ind_s_sec=span_to_seconds(side_clock, *match_bounds(ind_s)[:2]),
        order_meta=order_meta,
    )
    tol = clock_tol(front_clock, side_clock)
    ind_disagreed = not spans_agree(ctx.ind_f_sec, ctx.ind_s_sec, tol=tol)
    if spans_agree(f_sec, s_sec, tol=tol):
        return _agreed_alignment(ctx, front_match, side_match, f_sec, s_sec, ind_disagreed)
    if not (window_matcher and front_tpl and side_tpl and front_video and side_video):
        return _unresolved_alignment(
            ctx, front_match, side_match, "当前未启用子窗重匹配，拒绝跨轮合成双面分数"
        )
    best, rejected = _search_best_pair(
        front_match,
        side_match,
        _ViewTarget(front_tpl, front_video, front_clock, front_bounds),
        _ViewTarget(side_tpl, side_video, side_clock, side_bounds),
        window_matcher,
    )
    if best is None:
        rej_txt = "；".join(r["reason"] for r in rejected if r.get("reason"))
        cause = (
            f"双机位缺少共同有效覆盖（{rej_txt}），未跨轮合成双面分数"
            if rej_txt
            else "双机位无共同物理时间覆盖，未跨轮合成双面分数"
        )
        return _unresolved_alignment(ctx, front_match, side_match, cause, rejected)

    anchor, win_f, win_s, interval_s, dual_score = best
    has_order_conflict = bool(order_meta and order_meta.get("order_conflict"))
    status = "order_conflict_realigned" if has_order_conflict else "realigned"
    reason = _build_conflict_reason(
        ctx, anchor_view=anchor, interval_s=interval_s, ind_disagreed=True, rejected=rejected
    )
    return _pack_result(
        ctx,
        win_f,
        win_s,
        status=status,
        same_instance=True,
        conflict=True,
        conflict_reason=reason,
        anchor_view=anchor,
        interval_s=interval_s,
        dual_score=dual_score,
        rejected=rejected,
    )


def detail_effective_score(detail: Mapping[str, Any]) -> float:
    """读取明细有效分：存在未消解的跨轮冲突时贡献 0，杜绝跨轮合成高分。"""
    align = detail.get("dual_alignment")
    if isinstance(align, Mapping) and align.get("same_instance") is False:
        return 0.0
    return float(detail["score"])


def apply_alignment_to_details(
    front_detail: dict[str, Any],
    side_detail: dict[str, Any],
    result: DualAlignmentResult,
) -> bool:
    """将同次对齐结果回写至正侧明细字典，返回起止区间或分数是否发生变化。"""
    f_s, f_e, f_sc = match_bounds(result.front_match)
    s_s, s_e, s_sc = match_bounds(result.side_match)
    changed = (
        int(front_detail["start"]) != f_s
        or int(front_detail["end"]) != f_e
        or int(side_detail["start"]) != s_s
        or int(side_detail["end"]) != s_e
        or not math.isclose(float(front_detail["score"]), f_sc, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(float(side_detail["score"]), s_sc, rel_tol=0.0, abs_tol=1e-12)
    )
    if result.same_instance:
        front_detail["start"], front_detail["end"] = f_s, f_e
        front_detail["score"] = front_detail["dtw_score"] = f_sc
        side_detail["start"], side_detail["end"] = s_s, s_e
        side_detail["score"] = side_detail["dtw_score"] = s_sc
    front_detail["dual_alignment"] = result.metadata
    side_detail["dual_alignment"] = result.metadata
    if result.conflict and result.conflict_reason:
        front_detail["alignment_note"] = result.conflict_reason
        side_detail["alignment_note"] = result.conflict_reason
    return changed


def pair_pool_indices(
    front_details: Sequence[Mapping[str, Any]],
    side_details: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int, str]]:
    """按动作标识（优先 ``action``，其次去正/侧后缀的模板基名）一对一配对双池明细。"""
    pairs: list[tuple[int, int, str]] = []
    used_side: set[int] = set()
    for f_idx, f_det in enumerate(front_details):
        f_key = str(f_det.get("action") or base_action_name(str(f_det.get("name") or "")))
        if not f_key:
            continue
        for s_idx, s_det in enumerate(side_details):
            if s_idx in used_side:
                continue
            s_key = str(s_det.get("action") or base_action_name(str(s_det.get("name") or "")))
            if s_key == f_key:
                used_side.add(s_idx)
                pairs.append((f_idx, s_idx, f_key))
                break
    return pairs


def align_dual_pool_details(
    front_details: list[dict[str, Any]],
    side_details: list[dict[str, Any]],
    front_templates: Sequence[Path],
    side_templates: Sequence[Path],
    front_video: Path | None,
    side_video: Path | None,
    front_raw: Any,
    side_raw: Any,
    *,
    window_matcher: WindowMatcher | None,
    prealigned: Mapping[str, DualAlignmentResult] | None = None,
    front_wins: Mapping[str, tuple[int, int]] | None = None,
    side_wins: Mapping[str, tuple[int, int]] | None = None,
    front_matches: Sequence[Any] | None = None,
    side_matches: Sequence[Any] | None = None,
) -> tuple[set[int], set[int]]:
    """对双池中非逐次配对动作执行同次对齐，返回区间或分数发生变动的正/侧明细下标集合。"""
    pairs = pair_pool_indices(front_details, side_details)
    if not pairs:
        return set(), set()
    front_clock = resolve_view_clock(front_raw, front_video, front_matches)
    side_clock = resolve_view_clock(side_raw, side_video, side_matches)
    changed_front: set[int] = set()
    changed_side: set[int] = set()
    for f_idx, s_idx, key in pairs:
        f_det, s_det = front_details[f_idx], side_details[s_idx]
        if "repetitions" in f_det and "repetitions" in s_det:
            continue
        if prealigned is not None and key in prealigned:
            aligned = prealigned[key]
        else:
            f_tpl = front_templates[f_idx] if f_idx < len(front_templates) else None
            s_tpl = side_templates[s_idx] if s_idx < len(side_templates) else None
            aligned = align_dual_action_match(
                f_det,
                s_det,
                front_tpl=f_tpl,
                side_tpl=s_tpl,
                front_video=front_video,
                side_video=side_video,
                front_clock=front_clock,
                side_clock=side_clock,
                window_matcher=window_matcher,
                front_bounds=front_wins.get(key) if front_wins else None,
                side_bounds=side_wins.get(key) if side_wins else None,
            )
        if apply_alignment_to_details(f_det, s_det, aligned):
            changed_front.add(f_idx)
            changed_side.add(s_idx)
    return changed_front, changed_side


def check_unaligned_pair(
    front_detail: Mapping[str, Any],
    side_detail: Mapping[str, Any],
    front_raw: Any,
    side_raw: Any,
) -> DualAlignmentResult:
    """直接调用 ``evaluate_exam_actions`` 且未预对齐时的兜底核对，杜绝跨轮直接平均。"""
    return align_dual_action_match(
        front_detail,
        side_detail,
        front_tpl=None,
        side_tpl=None,
        front_video=None,
        side_video=None,
        front_clock=resolve_view_clock(front_raw, None),
        side_clock=resolve_view_clock(side_raw, None),
        window_matcher=None,
    )
