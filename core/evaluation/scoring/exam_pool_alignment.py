# -*- coding: utf-8 -*-
"""双摄模板单侧逐次保护、双池明细配对对齐与回写（依赖 ``exam_dual_alignment`` 单动作内核）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from core.evaluation.scoring.exam_clock import (
    ViewClock,
    clock_time_bounds,
    match_bounds,
    resolve_view_clock,
    span_to_seconds,
)
from core.evaluation.scoring.exam_alignment_meta import (
    DualAlignmentResult,
    build_pair_context,
    pack_alignment_result,
    round_span,
)
from core.evaluation.scoring.exam_dual_alignment import WindowMatcher, align_dual_action_match
from core.evaluation.scoring.exam_instances import check_simultaneous_coverage
from core.evaluation.templates import base_action_name


def _match_reps_on_partner(
    reps: Sequence[Mapping[str, Any]],
    rep_spans_s: Sequence[tuple[float, float]],
    *,
    rep_view: str,
    other_view: str,
    other_label: str,
    other_tpl: Path | None,
    other_video: Path | None,
    front_clock: ViewClock,
    side_clock: ViewClock,
    window_matcher: WindowMatcher | None,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
) -> tuple[list[Any], list[float], list[dict[str, Any]]]:
    matched_other: list[Any] = []
    paired_scores: list[float] = []
    rejected: list[dict[str, Any]] = []
    for rep_item, rep_s in zip(reps, rep_spans_s):
        cov = check_simultaneous_coverage(
            front_clock,
            side_clock,
            rep_s[0],
            rep_s[1],
            front_bounds=front_bounds,
            side_bounds=side_bounds,
        )
        other_win = cov.front_window if other_view == "front" else cov.side_window
        if not cov.covered or other_win is None:
            rejected.append(
                {
                    "anchor_view": rep_view,
                    "interval_seconds": round_span(rep_s),
                    "reason": cov.reason,
                }
            )
            continue
        if window_matcher and other_tpl and other_video:
            o_match = window_matcher(other_tpl, other_video, other_view, other_win)
            if o_match is not None:
                matched_other.append(o_match)
                paired_scores.append(0.5 * (float(rep_item["score"]) + match_bounds(o_match)[2]))
                continue
        rejected.append(
            {
                "anchor_view": rep_view,
                "interval_seconds": round_span(rep_s),
                "reason": f"{other_label}在 {rep_s[0]:.2f}–{rep_s[1]:.2f} 秒动作实例内未返回匹配",
            }
        )
    return matched_other, paired_scores, rejected


def _format_other_coverage(
    other_view: str,
    other_clock: ViewClock,
    other_bounds: tuple[int, int] | None,
    ind_f_sec: tuple[float, float],
    ind_s_sec: tuple[float, float],
) -> str:
    other_tb = clock_time_bounds(other_clock, other_bounds)
    if other_tb is not None:
        span = other_tb
    elif other_view == "front":
        span = ind_f_sec
    else:
        span = ind_s_sec
    return f"{span[0]:.2f}–{span[1]:.2f} 秒"


def _pack_one_sided_result(
    ctx: Any,
    f_det: Mapping[str, Any],
    s_det: Mapping[str, Any],
    *,
    rep_view: str,
    other_view: str,
    rep_label: str,
    other_label: str,
    other_det: Mapping[str, Any],
    reps: Sequence[Mapping[str, Any]],
    rep_spans_s: Sequence[tuple[float, float]],
    matched_other: Sequence[Any],
    paired_scores: Sequence[float],
    rejected: Sequence[dict[str, Any]],
    other_cov_txt: str,
) -> DualAlignmentResult:
    rep_txt = "、".join(f"{s:.2f}–{e:.2f} 秒" for s, e in rep_spans_s)
    extra_meta: dict[str, Any] = {
        "repetitions_source": rep_view,
        "repetitions_seconds": [round_span(sp) for sp in rep_spans_s],
        "covered_repetitions": len(matched_other),
        "total_repetitions": len(reps),
    }
    if not matched_other:
        reason = (
            f"{rep_label}已切出 {len(reps)} 次逐次动作区间（{rep_txt}），"
            f"{other_label}仅覆盖 {other_cov_txt}，未覆盖任何一次动作实例；"
            f"已保留{rep_label}逐次成绩，未跨轮合成双面模板分"
        )
        return pack_alignment_result(
            ctx,
            f_det,
            s_det,
            status="unresolved",
            same_instance=False,
            conflict=True,
            conflict_reason=reason,
            anchor_view=None,
            interval_s=None,
            dual_score=None,
            rejected=rejected,
            extra_meta=extra_meta,
            preserve_front=True,
            preserve_side=True,
        )
    o_starts = [match_bounds(m)[0] for m in matched_other]
    o_ends = [match_bounds(m)[1] for m in matched_other]
    o_mean = float(sum(match_bounds(m)[2] for m in matched_other) / len(matched_other))
    other_updated = {
        **other_det,
        "start": min(o_starts),
        "end": max(o_ends),
        "score": o_mean,
        "dtw_score": o_mean,
    }
    new_f, new_s = (other_updated, s_det) if other_view == "front" else (f_det, other_updated)
    dual_sc = float(sum(paired_scores) / len(paired_scores))
    extra_meta["paired_dual_score"] = dual_sc
    if len(matched_other) < len(reps):
        reason = (
            f"{rep_label}已切出 {len(reps)} 次逐次动作区间（{rep_txt}），"
            f"{other_label}仅覆盖其中 {len(matched_other)} 次，已按共同覆盖实例对齐并保留{rep_label}逐次成绩"
        )
    else:
        reason = (
            f"{other_label}已按{rep_label}的 {len(reps)} 次逐次动作区间（{rep_txt}）完成同次对齐"
        )
    return pack_alignment_result(
        ctx,
        new_f,
        new_s,
        status="realigned",
        same_instance=True,
        conflict=True,
        conflict_reason=reason,
        anchor_view=rep_view,
        interval_s=(rep_spans_s[0][0], rep_spans_s[-1][1]),
        dual_score=dual_sc,
        rejected=rejected,
        extra_meta=extra_meta,
        preserve_front=(rep_view == "front"),
        preserve_side=(rep_view == "side"),
    )


def align_one_sided_repetitions(
    f_det: Mapping[str, Any],
    s_det: Mapping[str, Any],
    *,
    front_tpl: Path | None,
    side_tpl: Path | None,
    front_video: Path | None,
    side_video: Path | None,
    front_clock: ViewClock,
    side_clock: ViewClock,
    window_matcher: WindowMatcher | None,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
) -> DualAlignmentResult:
    """任一侧已有可靠逐次窗时以其逐次实例核对对侧，严禁覆盖已测侧逐次分或区间。"""
    rep_view = "side" if "repetitions" in s_det else "front"
    other_view = "front" if rep_view == "side" else "side"
    rep_det, other_det = (s_det, f_det) if rep_view == "side" else (f_det, s_det)
    rep_clock, other_clock = (
        (side_clock, front_clock) if rep_view == "side" else (front_clock, side_clock)
    )
    other_tpl = front_tpl if other_view == "front" else side_tpl
    other_video = front_video if other_view == "front" else side_video
    rep_label = "侧面" if rep_view == "side" else "正面"
    other_label = "正面" if other_view == "front" else "侧面"

    ctx = build_pair_context(front_clock, side_clock, f_det, s_det)
    reps = list(rep_det.get("repetitions") or ())
    rep_spans_s = [span_to_seconds(rep_clock, int(r["start"]), int(r["end"])) for r in reps]
    matched_other, paired_scores, rejected = _match_reps_on_partner(
        reps,
        rep_spans_s,
        rep_view=rep_view,
        other_view=other_view,
        other_label=other_label,
        other_tpl=other_tpl,
        other_video=other_video,
        front_clock=front_clock,
        side_clock=side_clock,
        window_matcher=window_matcher,
        front_bounds=front_bounds,
        side_bounds=side_bounds,
    )
    other_bounds = front_bounds if other_view == "front" else side_bounds
    other_cov_txt = _format_other_coverage(
        other_view, other_clock, other_bounds, ctx.ind_f_sec, ctx.ind_s_sec
    )
    return _pack_one_sided_result(
        ctx,
        f_det,
        s_det,
        rep_view=rep_view,
        other_view=other_view,
        rep_label=rep_label,
        other_label=other_label,
        other_det=other_det,
        reps=reps,
        rep_spans_s=rep_spans_s,
        matched_other=matched_other,
        paired_scores=paired_scores,
        rejected=rejected,
        other_cov_txt=other_cov_txt,
    )


def summarize_pool_combined(
    action_scores: Sequence[Mapping[str, Any]],
) -> tuple[float | None, int | None]:
    """汇总双池有效动作均分与百分制分；全为未对齐冲突时返回 ``(None, None)``。"""
    all_scores = [s for d in action_scores if (s := detail_effective_score(d)) is not None]
    if all_scores:
        combined = float(sum(all_scores) / len(all_scores))
        return combined, max(0, min(100, int(round(combined * 100.0))))
    if action_scores:
        return None, None
    return 0.0, 0


def detail_effective_score(detail: Mapping[str, Any]) -> float | None:
    """读取明细有效分：存在未消解的跨轮/缺覆盖冲突时返回 None，杜绝跨轮合成高分或假 0 分。"""
    align = detail.get("dual_alignment")
    if isinstance(align, Mapping) and align.get("same_instance") is False:
        return None
    raw = detail.get("score")
    return None if raw is None else float(raw)


def apply_alignment_to_details(
    front_detail: dict[str, Any],
    side_detail: dict[str, Any],
    result: DualAlignmentResult,
) -> tuple[bool, bool]:
    """将同次对齐结果回写至正侧明细字典，返回 ``(正面是否变更, 侧面是否变更)``。"""
    f_s, f_e, f_sc = match_bounds(result.front_match)
    s_s, s_e, s_sc = match_bounds(result.side_match)
    changed_f = False
    changed_s = False
    if result.same_instance:
        if not result.preserve_front:
            changed_f = (
                int(front_detail["start"]) != f_s
                or int(front_detail["end"]) != f_e
                or not math.isclose(float(front_detail["score"]), f_sc, rel_tol=0.0, abs_tol=1e-12)
            )
            front_detail["start"], front_detail["end"] = f_s, f_e
            front_detail["score"] = front_detail["dtw_score"] = f_sc
        if not result.preserve_side:
            changed_s = (
                int(side_detail["start"]) != s_s
                or int(side_detail["end"]) != s_e
                or not math.isclose(float(side_detail["score"]), s_sc, rel_tol=0.0, abs_tol=1e-12)
            )
            side_detail["start"], side_detail["end"] = s_s, s_e
            side_detail["score"] = side_detail["dtw_score"] = s_sc
    front_detail["dual_alignment"] = result.metadata
    side_detail["dual_alignment"] = result.metadata
    if result.conflict and result.conflict_reason:
        front_detail["alignment_note"] = result.conflict_reason
        side_detail["alignment_note"] = result.conflict_reason
    return changed_f, changed_s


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
    target_stance: str | None = None,
) -> tuple[set[int], set[int]]:
    """对双池配对动作执行同次对齐与单侧逐次保护，返回区间或分数发生变动的正/侧明细下标集合。"""
    pairs = pair_pool_indices(front_details, side_details)
    if not pairs:
        return set(), set()
    front_clock = resolve_view_clock(front_raw, front_video, front_details)
    side_clock = resolve_view_clock(side_raw, side_video, side_details)
    changed_front: set[int] = set()
    changed_side: set[int] = set()
    for f_idx, s_idx, key in pairs:
        f_det, s_det = front_details[f_idx], side_details[s_idx]
        f_has_rep, s_has_rep = ("repetitions" in f_det), ("repetitions" in s_det)
        if f_has_rep and s_has_rep:
            continue
        f_tpl = front_templates[f_idx] if f_idx < len(front_templates) else None
        s_tpl = side_templates[s_idx] if s_idx < len(side_templates) else None
        f_b = front_wins.get(key) if front_wins else None
        s_b = side_wins.get(key) if side_wins else None
        if f_has_rep != s_has_rep:
            aligned = align_one_sided_repetitions(
                f_det,
                s_det,
                front_tpl=f_tpl,
                side_tpl=s_tpl,
                front_video=front_video,
                side_video=side_video,
                front_clock=front_clock,
                side_clock=side_clock,
                window_matcher=window_matcher,
                front_bounds=f_b,
                side_bounds=s_b,
            )
        elif prealigned is not None and key in prealigned:
            aligned = prealigned[key]
        else:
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
                front_bounds=f_b,
                side_bounds=s_b,
                action=str(f_det.get("action") or s_det.get("action") or key),
                front_raw=front_raw,
                side_raw=side_raw,
                target_stance=target_stance,
            )
        ch_f, ch_s = apply_alignment_to_details(f_det, s_det, aligned)
        if ch_f:
            changed_front.add(f_idx)
        if ch_s:
            changed_side.add(s_idx)
    return changed_front, changed_side


def check_unaligned_pair(
    front_detail: Mapping[str, Any],
    side_detail: Mapping[str, Any],
    front_raw: Any,
    side_raw: Any,
    *,
    action: str | None = None,
) -> DualAlignmentResult:
    """直接调用 ``evaluate_exam_actions`` 且未预对齐时的兜底核对，杜绝跨轮直接平均或覆盖逐次结果。"""
    f_clk = resolve_view_clock(front_raw, None, [front_detail])
    s_clk = resolve_view_clock(side_raw, None, [side_detail])
    if ("repetitions" in front_detail) != ("repetitions" in side_detail):
        return align_one_sided_repetitions(
            front_detail,
            side_detail,
            front_tpl=None,
            side_tpl=None,
            front_video=None,
            side_video=None,
            front_clock=f_clk,
            side_clock=s_clk,
            window_matcher=None,
            front_bounds=None,
            side_bounds=None,
        )
    return align_dual_action_match(
        front_detail,
        side_detail,
        front_tpl=None,
        side_tpl=None,
        front_video=None,
        side_video=None,
        front_clock=f_clk,
        side_clock=s_clk,
        window_matcher=None,
        action=action,
        front_raw=front_raw,
        side_raw=side_raw,
    )
