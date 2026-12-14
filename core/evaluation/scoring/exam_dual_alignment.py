# -*- coding: utf-8 -*-
"""双摄整段及子窗模板单动作同次最佳成对对齐搜索与阶段核对。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.evaluation.phase_alignment import TIME_BOUNDARY_TOLERANCE_SECONDS
from core.evaluation.scoring.exam_alignment_meta import (
    DualAlignmentResult,
    PairContext,
    build_conflict_reason,
    build_pair_context,
    check_simultaneous_coverage,
    pack_alignment_result,
    round_span,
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
from core.evaluation.scoring.exam_instances import (
    ActionInstance,
    DynamicMatchEvidence,
    complementary_segments_agree,
    discover_action_instances,
    inspect_dynamic_match_evidence,
    project_instance_windows,
    span_crosses_extra_burst,
    verify_matched_pair,
)

WindowMatcher = Callable[[Path, Path, str, tuple[int, int]], Any | None]
_PairCandidate = tuple[str, Any, Any, tuple[float, float], float]


@dataclass(frozen=True)
class _ViewTarget:
    tpl: Path
    video: Path
    clock: ViewClock
    bounds: tuple[int, int] | None


def _candidate_rank(cand: _PairCandidate) -> tuple[float, ...]:
    _anchor, f_m, s_m, interval_s, dual_score = cand
    f_score = match_bounds(f_m)[2]
    s_score = match_bounds(s_m)[2]
    return (round(dual_score, 12), round(min(f_score, s_score), 12), -round(interval_s[0], 6))


def _verify_pair_match(
    f_res: Any,
    s_res: Any,
    front: _ViewTarget,
    side: _ViewTarget,
    evidence: DynamicMatchEvidence,
) -> tuple[bool, tuple[float, float], str]:
    return verify_matched_pair(
        f_res,
        s_res,
        front.clock,
        side.clock,
        evidence,
        front_bounds=front.bounds,
        side_bounds=side.bounds,
    )


def _evaluate_candidate_pair(
    anchor_view: str,
    anchor_match: Any,
    anchor: _ViewTarget,
    partner: _ViewTarget,
    partner_view: str,
    window_matcher: WindowMatcher,
    evidence: DynamicMatchEvidence,
) -> tuple[_PairCandidate | None, dict[str, Any] | None]:
    a_s_f, a_e_f, a_score = match_bounds(anchor_match)
    interval_s = span_to_seconds(anchor.clock, a_s_f, a_e_f)
    front_t, side_t = (anchor, partner) if anchor_view == "front" else (partner, anchor)
    cov = check_simultaneous_coverage(
        front_t.clock,
        side_t.clock,
        interval_s[0],
        interval_s[1],
        front_bounds=front_t.bounds,
        side_bounds=side_t.bounds,
    )
    partner_win = cov.side_window if anchor_view == "front" else cov.front_window
    if not cov.covered or partner_win is None:
        return None, {
            "anchor_view": anchor_view,
            "interval_seconds": round_span(interval_s),
            "reason": cov.reason,
        }
    partner_match = window_matcher(partner.tpl, partner.video, partner_view, partner_win)
    if partner_match is None:
        return None, {
            "anchor_view": anchor_view,
            "interval_seconds": round_span(interval_s),
            "reason": f"对侧机位在 {interval_s[0]:.2f}–{interval_s[1]:.2f} 秒子窗内未返回匹配",
        }
    pair = (
        (anchor_match, partner_match) if anchor_view == "front" else (partner_match, anchor_match)
    )
    ok, v_span, v_err = _verify_pair_match(pair[0], pair[1], front_t, side_t, evidence)
    if not ok:
        return None, {
            "anchor_view": anchor_view,
            "interval_seconds": round_span(v_span),
            "reason": v_err,
        }
    dual_score = 0.5 * (a_score + match_bounds(partner_match)[2])
    return (anchor_view, pair[0], pair[1], interval_s, dual_score), None


def _match_in_window(
    existing: Any, target: _ViewTarget, view: str, win: tuple[int, int], matcher: WindowMatcher
) -> Any | None:
    s_f, e_f, _ = match_bounds(existing)
    if win[0] <= s_f and e_f <= win[1]:
        return existing
    return matcher(target.tpl, target.video, view, win)


def _evaluate_instance_pair(
    inst: ActionInstance,
    front: _ViewTarget,
    side: _ViewTarget,
    front_match: Any,
    side_match: Any,
    window_matcher: WindowMatcher,
    evidence: DynamicMatchEvidence,
) -> tuple[_PairCandidate | None, dict[str, Any] | None]:
    anchor_span_s: tuple[float, float] | None = None
    if inst.source == "front":
        anchor_span_s = span_to_seconds(front.clock, *match_bounds(front_match)[:2])
    elif inst.source == "side":
        anchor_span_s = span_to_seconds(side.clock, *match_bounds(side_match)[:2])
    f_win, s_win, eval_span, err = project_instance_windows(
        inst,
        front.clock,
        side.clock,
        front_bounds=front.bounds,
        side_bounds=side.bounds,
        anchor_span_s=anchor_span_s,
    )
    if err or f_win is None or s_win is None:
        return None, {
            "anchor_view": inst.source,
            "interval_seconds": round_span(inst.active_s),
            "reason": err,
        }
    f_res = _match_in_window(front_match, front, "front", f_win, window_matcher)
    s_res = _match_in_window(side_match, side, "side", s_win, window_matcher)
    if f_res is None or s_res is None:
        return None, {
            "anchor_view": inst.source,
            "interval_seconds": round_span(inst.active_s),
            "reason": f"双机位在 {eval_span[0]:.2f}–{eval_span[1]:.2f} 秒动作实例内未返回匹配",
        }
    ok, v_span, v_err = _verify_pair_match(f_res, s_res, front, side, evidence)
    if ok:
        dual_score = 0.5 * (match_bounds(f_res)[2] + match_bounds(s_res)[2])
        return (inst.source, f_res, s_res, eval_span, dual_score), None
    sub_f = _ViewTarget(front.tpl, front.video, front.clock, f_win)
    sub_s = _ViewTarget(side.tpl, side.video, side.clock, s_win)
    tight_cands: list[_PairCandidate] = []
    for a_view, a_m, a_tgt, p_tgt, p_view in (
        ("front", f_res, sub_f, sub_s, "side"),
        ("side", s_res, sub_s, sub_f, "front"),
    ):
        cand, _ = _evaluate_candidate_pair(
            a_view, a_m, a_tgt, p_tgt, p_view, window_matcher, evidence
        )
        if cand is not None:
            tight_cands.append(cand)
    if tight_cands:
        best = max(tight_cands, key=_candidate_rank)
        return (inst.source, best[1], best[2], best[3], best[4]), None
    return None, {
        "anchor_view": inst.source,
        "interval_seconds": round_span(v_span),
        "reason": v_err,
    }


def _try_shared_overlap_pair(
    front: _ViewTarget,
    side: _ViewTarget,
    window_matcher: WindowMatcher,
    evidence: DynamicMatchEvidence,
) -> _PairCandidate | None:
    f_tb = clock_time_bounds(front.clock, front.bounds)
    s_tb = clock_time_bounds(side.clock, side.bounds)
    if f_tb is None or s_tb is None:
        return None
    shared_s, shared_e = max(f_tb[0], s_tb[0]), min(f_tb[1], s_tb[1])
    if shared_e <= shared_s + TIME_BOUNDARY_TOLERANCE_SECONDS:
        return None
    cov = check_simultaneous_coverage(
        front.clock,
        side.clock,
        shared_s,
        shared_e,
        front_bounds=front.bounds,
        side_bounds=side.bounds,
    )
    if not (cov.covered and cov.front_window and cov.side_window):
        return None
    f_sub = window_matcher(front.tpl, front.video, "front", cov.front_window)
    s_sub = window_matcher(side.tpl, side.video, "side", cov.side_window)
    if f_sub is None or s_sub is None:
        return None
    f_sub_s, f_sub_e, f_sub_sc = match_bounds(f_sub)
    s_sub_s, s_sub_e, s_sub_sc = match_bounds(s_sub)
    f_sec = span_to_seconds(front.clock, f_sub_s, f_sub_e)
    s_sec = span_to_seconds(side.clock, s_sub_s, s_sub_e)
    ok, _v_span, _v_err = _verify_pair_match(f_sub, s_sub, front, side, evidence)
    if ok:
        ov_s, ov_e = min(f_sec[0], s_sec[0]), max(f_sec[1], s_sec[1])
        return ("shared_overlap", f_sub, s_sub, (ov_s, ov_e), 0.5 * (f_sub_sc + s_sub_sc))
    sub_f = _ViewTarget(front.tpl, front.video, front.clock, cov.front_window)
    sub_s = _ViewTarget(side.tpl, side.video, side.clock, cov.side_window)
    inner_cands = []
    for a_view, a_m, a_tgt, p_tgt, p_view in (
        ("front", f_sub, sub_f, sub_s, "side"),
        ("side", s_sub, sub_s, sub_f, "front"),
    ):
        cand, _ = _evaluate_candidate_pair(
            a_view, a_m, a_tgt, p_tgt, p_view, window_matcher, evidence
        )
        if cand is not None:
            inner_cands.append(cand)
    if not inner_cands:
        return None
    best = max(inner_cands, key=_candidate_rank)
    return ("shared_overlap", best[1], best[2], best[3], best[4])


def _search_best_pair(
    front_match: Any,
    side_match: Any,
    front: _ViewTarget,
    side: _ViewTarget,
    window_matcher: WindowMatcher,
    evidence: DynamicMatchEvidence,
) -> tuple[_PairCandidate | None, list[dict[str, Any]]]:
    candidates: list[_PairCandidate] = []
    rejected: list[dict[str, Any]] = []
    instances = discover_action_instances(
        evidence,
        front.clock,
        side.clock,
        front_bounds=front.bounds,
        side_bounds=side.bounds,
    )
    if instances:
        for inst in instances:
            cand, rej = _evaluate_instance_pair(
                inst, front, side, front_match, side_match, window_matcher, evidence
            )
            if cand is not None:
                candidates.append(cand)
            if rej is not None:
                rejected.append(rej)
        return (max(candidates, key=_candidate_rank) if candidates else None), rejected

    for a_view, a_m, a_tgt, p_tgt, p_view in (
        ("front", front_match, front, side, "side"),
        ("side", side_match, side, front, "front"),
    ):
        cand, rej = _evaluate_candidate_pair(
            a_view, a_m, a_tgt, p_tgt, p_view, window_matcher, evidence
        )
        if cand is not None:
            candidates.append(cand)
        if rej is not None:
            rejected.append(rej)
    if not candidates:
        shared = _try_shared_overlap_pair(front, side, window_matcher, evidence)
        if shared is not None:
            candidates.append(shared)
    return (max(candidates, key=_candidate_rank) if candidates else None), rejected


def _agreed_alignment(
    ctx: PairContext,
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
        reason = build_conflict_reason(
            ctx, anchor_view=anchor, interval_s=interval_s, ind_disagreed=ind_disagreed, rejected=()
        )
    dual = 0.5 * (match_bounds(front_match)[2] + match_bounds(side_match)[2])
    return pack_alignment_result(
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
    ctx: PairContext,
    front_match: Any,
    side_match: Any,
    cause: str,
    *,
    ind_disagreed: bool = True,
    rejected: Sequence[dict[str, Any]] = (),
) -> DualAlignmentResult:
    reason = build_conflict_reason(
        ctx,
        anchor_view=None,
        interval_s=None,
        ind_disagreed=ind_disagreed,
        rejected=rejected,
        unresolved_cause=cause,
    )
    return pack_alignment_result(
        ctx,
        front_match,
        side_match,
        status="unresolved",
        same_instance=False,
        conflict=True,
        conflict_reason=reason,
        anchor_view=None,
        interval_s=None,
        dual_score=None,
        rejected=rejected,
    )


def _phase_focus_spans(
    ctx: PairContext,
    evidence: DynamicMatchEvidence,
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    tol: float,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
) -> tuple[bool, list[tuple[float, float]]]:
    f_segs = evidence.front_seg_active_sec if evidence.is_dynamic else {}
    s_segs = evidence.side_seg_active_sec if evidence.is_dynamic else {}
    shared = [k for k in f_segs if k in s_segs]
    if shared:
        pairs = [(f_segs[k], s_segs[k]) for k in shared]
        if not all(spans_agree(a, b, tol=tol) for a, b in pairs):
            return False, []
        return True, [
            *(span_focus(a, b, tol) for a, b in pairs),
            *(sp for k, sp in f_segs.items() if k not in s_segs),
            *(sp for k, sp in s_segs.items() if k not in f_segs),
        ]
    if f_segs and s_segs:
        return complementary_segments_agree(
            evidence,
            f_segs,
            s_segs,
            f_sec,
            s_sec,
            ctx.front_clock,
            ctx.side_clock,
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        )
    if f_segs or s_segs:
        act_spans, other_sec = list((f_segs or s_segs).values()), (s_sec if f_segs else f_sec)
        ok = not span_crosses_extra_burst(
            evidence,
            other_sec,
            act_spans,
            ctx.front_clock,
            ctx.side_clock,
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        ) and all(spans_overlap(sp, other_sec, tol=tol) for sp in act_spans)
        return (True, act_spans) if ok else (False, [])
    return (
        (True, [span_focus(f_sec, s_sec, tol)])
        if spans_agree(f_sec, s_sec, tol=tol)
        else (False, [])
    )


def _check_phase_agreement(
    ctx: PairContext,
    evidence: DynamicMatchEvidence,
    f_sec: tuple[float, float],
    s_sec: tuple[float, float],
    *,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
) -> tuple[bool, bool, dict[str, Any] | None]:
    tol = clock_tol(ctx.front_clock, ctx.side_clock)
    ind_raw_disagreed = not spans_agree(ctx.ind_f_sec, ctx.ind_s_sec, tol=tol)
    phase_agrees, focus_spans = _phase_focus_spans(
        ctx, evidence, f_sec, s_sec, tol, front_bounds, side_bounds
    )
    ind_disagreed = ind_raw_disagreed or (evidence.is_dynamic and not phase_agrees)
    if not phase_agrees:
        return False, ind_disagreed, None
    for v_s, v_e in focus_spans:
        sim_cov = check_simultaneous_coverage(
            ctx.front_clock,
            ctx.side_clock,
            v_s,
            v_e,
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        )
        if not sim_cov.covered:
            return (
                False,
                ind_disagreed,
                {
                    "anchor_view": "agreed",
                    "interval_seconds": round_span((v_s, v_e)),
                    "reason": sim_cov.reason,
                },
            )
    return True, ind_disagreed, None


def _finalize_searched_pair(
    ctx: PairContext,
    front_match: Any,
    side_match: Any,
    best: _PairCandidate | None,
    rejected: list[dict[str, Any]],
    *,
    ind_disagreed: bool,
    cov_reject: dict[str, Any] | None,
    order_meta: Mapping[str, Any] | None,
) -> DualAlignmentResult:
    if cov_reject is not None and not rejected:
        rejected.append(cov_reject)
    if best is None:
        rej_txt = "；".join(dict.fromkeys(r["reason"] for r in rejected if r.get("reason")))
        cause = (
            f"双机位缺少共同有效覆盖（{rej_txt}），未跨轮合成双面分数"
            if rej_txt
            else "双机位无共同物理时间覆盖，未跨轮合成双面分数"
        )
        return _unresolved_alignment(
            ctx, front_match, side_match, cause, ind_disagreed=ind_disagreed, rejected=rejected
        )
    anchor, win_f, win_s, interval_s, dual_score = best
    status = (
        "order_conflict_realigned"
        if bool(order_meta and order_meta.get("order_conflict"))
        else "realigned"
    )
    reason = build_conflict_reason(
        ctx, anchor_view=anchor, interval_s=interval_s, ind_disagreed=True, rejected=rejected
    )
    return pack_alignment_result(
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
    action: str | None = None,
    front_raw: Any = None,
    side_raw: Any = None,
    target_stance: str | None = None,
) -> DualAlignmentResult:
    """对双面模板单次整段/子窗匹配执行同次最佳成对对齐，核对动态动作阶段与双侧同时有效覆盖。"""
    f_span_f, s_span_f = match_bounds(front_match)[:2], match_bounds(side_match)[:2]
    f_sec = span_to_seconds(front_clock, *f_span_f)
    s_sec = span_to_seconds(side_clock, *s_span_f)
    evidence = inspect_dynamic_match_evidence(
        action=action,
        front_tpl=front_tpl,
        side_tpl=side_tpl,
        front_video=front_video,
        side_video=side_video,
        front_raw=front_raw,
        side_raw=side_raw,
        front_clock=front_clock,
        side_clock=side_clock,
        front_span_frames=f_span_f,
        side_span_frames=s_span_f,
        target_stance=target_stance,
    )
    ctx = build_pair_context(
        front_clock,
        side_clock,
        front_match if independent_front is None else independent_front,
        side_match if independent_side is None else independent_side,
        order_meta=order_meta,
        f_active_sec=evidence.front_active_sec,
        s_active_sec=evidence.side_active_sec,
    )
    agreed, ind_disagreed, cov_reject = _check_phase_agreement(
        ctx, evidence, f_sec, s_sec, front_bounds=front_bounds, side_bounds=side_bounds
    )
    if agreed:
        return _agreed_alignment(ctx, front_match, side_match, f_sec, s_sec, ind_disagreed)
    if not (window_matcher and front_tpl and side_tpl and front_video and side_video):
        cause = (
            f"{cov_reject['reason']}，未合成双面分数"
            if cov_reject is not None
            else "当前未启用子窗重匹配，拒绝跨轮合成双面分数"
        )
        return _unresolved_alignment(
            ctx,
            front_match,
            side_match,
            cause,
            ind_disagreed=ind_disagreed,
            rejected=[cov_reject] if cov_reject else (),
        )
    best, rejected = _search_best_pair(
        front_match,
        side_match,
        _ViewTarget(front_tpl, front_video, front_clock, front_bounds),
        _ViewTarget(side_tpl, side_video, side_clock, side_bounds),
        window_matcher,
        evidence,
    )
    return _finalize_searched_pair(
        ctx,
        front_match,
        side_match,
        best,
        rejected,
        ind_disagreed=ind_disagreed,
        cov_reject=cov_reject,
        order_meta=order_meta,
    )
