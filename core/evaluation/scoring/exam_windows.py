# -*- coding: utf-8 -*-
"""考试多动作连打的统一物理子窗推导、切片隔离与子窗重匹配编排。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from core.evaluation.scoring.exam_clock import (
    PhysicalPartition,
    ViewClock,
    build_equal_partition,
    match_bounds,
    match_is_available,
    project_partition_to_clock,
    resolve_view_clock,
    unify_multi_action_partitions,
)
from core.evaluation.scoring.exam_dual_alignment import (
    DualAlignmentResult,
    WindowMatcher,
    align_dual_action_match,
)
from core.evaluation.scoring.exam_pool_alignment import align_dual_pool_details
from core.evaluation.scoring.exam_targets import (
    POSE_VARIANT,
    call_compare,
    whole_clip_detail,
)
from core.pose.raw_series import Pose33RawSeries, slice_pose_raw_series
import numpy as np


def clamp_detail_to_subwindow(
    start_frame: int, end_frame: int, detail: Mapping[str, Any]
) -> tuple[int, int]:
    """多动作连打下将规则切片窗口严格钳制到动作独占子窗 ``[sub_start, sub_end]`` 内。"""
    sub_s_raw = detail.get("sub_start")
    sub_e_raw = detail.get("sub_end")
    if sub_s_raw is None or sub_e_raw is None:
        return start_frame, end_frame
    sub_s = max(0, int(sub_s_raw))
    sub_e = max(sub_s, int(sub_e_raw))
    d_start, d_end = int(detail["start"]), int(detail["end"])
    d_lo, d_hi = (d_start, d_end) if d_start <= d_end else (d_end, d_start)
    if d_hi < sub_s or d_lo > sub_e:
        return sub_s, sub_e
    clamped_s = max(sub_s, min(sub_e, start_frame))
    clamped_e = max(clamped_s, min(sub_e, end_frame))
    return clamped_s, clamped_e


def compute_multi_action_subwindows(
    actions: Sequence[str],
    front_matches: dict[str, Any],
    side_matches: dict[str, Any],
    front_raw: Any,
    side_raw: Any,
    *,
    front_video: Path | None = None,
    side_video: Path | None = None,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], bool, bool]:
    """为多动作连打推导正/侧统一的物理时间非重叠子窗，防止两路分配相反顺序。"""
    front_clock = resolve_view_clock(front_raw, front_video, front_matches)
    side_clock = resolve_view_clock(side_raw, side_video, side_matches)
    agreed, candidates, meta = unify_multi_action_partitions(
        actions, front_matches, side_matches, front_clock, side_clock
    )
    if agreed is not None:
        side_wins = project_partition_to_clock(actions, agreed, side_clock)
        front_wins = project_partition_to_clock(actions, agreed, front_clock)
        return side_wins, front_wins, False, False

    if (
        not meta["order_conflict"]
        and len(candidates) == 1
        and candidates[0].source in ("front", "side")
    ):
        unified = candidates[0]
        side_col = unified.source != "side" and bool(side_clock.n_frames)
        front_col = unified.source != "front" and bool(front_clock.n_frames)
    else:
        unified = build_equal_partition(actions, front_clock, side_clock)
        side_col = bool(side_clock.n_frames)
        front_col = bool(front_clock.n_frames)
    side_wins = project_partition_to_clock(actions, unified, side_clock)
    front_wins = project_partition_to_clock(actions, unified, front_clock)
    return side_wins, front_wins, side_col, front_col


def apply_subwindows_to_details(
    details: list[dict], windows_by_action: dict[str, tuple[int, int]]
) -> None:
    """把多动作隔离边界附着到各动作明细供 ``rule_target`` 限幅，不改变对外导出结构。"""
    if not windows_by_action:
        return
    for detail in details:
        act = detail.get("action")
        if act in windows_by_action:
            sub_start, sub_end = windows_by_action[act]
            detail["sub_start"] = int(sub_start)
            detail["sub_end"] = int(sub_end)


def memoized_raw(raw_series: Callable[..., Any], pose_variant: str) -> Callable[..., Any]:
    """在同一场考试评分过程中缓存整段原始序列，避免正侧/规则/逐次切分重复读取。"""
    memo: dict[tuple[str, str], Any] = {}

    def cached_raw(video: Path, *, pose_variant: str = pose_variant) -> Any:
        key = (str(video), pose_variant)
        if key not in memo:
            memo[key] = raw_series(video, pose_variant=pose_variant)
        return memo[key]

    return cached_raw


def slice_raw_for_action(side_raw: Any, bounds: tuple[int, int] | None) -> Any:
    """按动作帧子窗切片侧面原始关键点序列，用于多动作连打下隔离单动作切次。"""
    if bounds is None or not hasattr(side_raw, "landmarks") or len(side_raw.landmarks) == 0:
        return side_raw
    sub_lm, sub_meta = slice_pose_raw_series(
        side_raw, start_frame=int(bounds[0]), end_frame=int(bounds[1])
    )
    return Pose33RawSeries(landmarks=sub_lm, meta=sub_meta)


def make_window_matcher(
    compare_windows: Callable[..., list] | None,
    *,
    can_rematch: bool,
    builtin_fns: tuple[Callable[..., Any], ...],
    pose_variant: str,
    target_stance: str | None,
    stop_evt: Event,
) -> WindowMatcher | None:
    """构造带结果去重缓存的单子窗比对回调，供同次对齐与多动作重匹配共用。"""
    if not can_rematch or compare_windows is None:
        return None
    cache: dict[tuple[str, str, str, int, int], Any] = {}

    def _match(tpl: Path, video: Path, view: str, window: tuple[int, int]) -> Any | None:
        lo, hi = int(window[0]), int(window[1])
        if hi <= lo:
            return None
        key = (str(tpl), str(video), view, lo, hi)
        if key not in cache:
            per_tpl = call_compare(
                compare_windows,
                [tpl],
                video,
                [(lo, hi)],
                target_stance=target_stance,
                view=view,
                builtin_fns=builtin_fns,
                pose_variant=pose_variant,
                workers=1,
                stop_evt=stop_evt,
            )
            cache[key] = per_tpl[0][0] if (per_tpl and per_tpl[0]) else None
        return cache[key]

    return _match


def _match_view_pool(
    items: list[tuple[str, Path]],
    video: Path | None,
    view: str,
    *,
    compare: Callable[..., list],
    builtin_fns: tuple[Callable[..., Any], ...],
    pose_variant: str,
    target_stance: str,
    stop_evt: Event,
) -> dict[int, Any]:
    if not items or video is None:
        return {}
    results = call_compare(
        compare,
        [p for _, p in items],
        video,
        target_stance=target_stance,
        view=view,
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        workers=1,
        stop_evt=stop_evt,
    )
    if len(results) != len(items):
        return {}
    return dict(enumerate(results))


def _rematch_view_for_windows(
    items: list[tuple[str, Path]],
    init_map: Mapping[int, Any],
    video: Path | None,
    view: str,
    windows_by_action: Mapping[str, tuple[int, int]],
    window_matcher: WindowMatcher | None,
) -> dict[int, Any]:
    out = dict(init_map)
    if not items or video is None or not windows_by_action or window_matcher is None:
        return out
    for idx, (act, tpl) in enumerate(items):
        win = windows_by_action.get(act)
        if win is None or win[1] <= win[0]:
            continue
        existing = init_map.get(idx)
        if match_is_available(existing):
            s_f, e_f, _ = match_bounds(existing)
            if win[0] <= s_f and e_f <= win[1]:
                continue
        rematched = window_matcher(tpl, video, view, win)
        if rematched is not None:
            out[idx] = rematched
    return out


def _evaluate_partition_candidate(
    actions: Sequence[str],
    partition: PhysicalPartition,
    front_items: list[tuple[str, Path]],
    side_items: list[tuple[str, Path]],
    f_init: Mapping[int, Any],
    s_init: Mapping[int, Any],
    front_video: Path | None,
    side_video: Path | None,
    front_clock: ViewClock,
    side_clock: ViewClock,
    rematch_matcher: WindowMatcher | None,
    align_matcher: WindowMatcher | None,
    order_meta: Mapping[str, Any],
    *,
    front_raw: Any = None,
    side_raw: Any = None,
    target_stance: str | None = None,
) -> tuple[
    tuple[float, ...],
    dict[int, Any],
    dict[int, Any],
    dict[str, tuple[int, int]],
    dict[str, tuple[int, int]],
    dict[str, DualAlignmentResult],
]:
    f_wins = project_partition_to_clock(actions, partition, front_clock)
    s_wins = project_partition_to_clock(actions, partition, side_clock)
    f_cand = _rematch_view_for_windows(
        front_items, f_init, front_video, "front", f_wins, rematch_matcher
    )
    s_cand = _rematch_view_for_windows(
        side_items, s_init, side_video, "side", s_wins, rematch_matcher
    )
    f_idx_by_act = {act: i for i, (act, _) in enumerate(front_items)}
    s_idx_by_act = {act: i for i, (act, _) in enumerate(side_items)}
    cand_meta = {**order_meta, "unified_order": partition.order, "anchor_view": partition.source}
    alignments: dict[str, DualAlignmentResult] = {}
    scores: list[float] = []
    resolved_dual = 0
    for act in actions:
        fi, si = f_idx_by_act.get(act), s_idx_by_act.get(act)
        f_ok = fi is not None and fi in f_cand and match_is_available(f_cand[fi])
        s_ok = si is not None and si in s_cand and match_is_available(s_cand[si])
        if f_ok and s_ok:
            assert fi is not None and si is not None
            aligned = align_dual_action_match(
                f_cand[fi],
                s_cand[si],
                front_tpl=front_items[fi][1],
                side_tpl=side_items[si][1],
                front_video=front_video,
                side_video=side_video,
                front_clock=front_clock,
                side_clock=side_clock,
                window_matcher=align_matcher,
                front_bounds=f_wins.get(act),
                side_bounds=s_wins.get(act),
                independent_front=f_init.get(fi),
                independent_side=s_init.get(si),
                order_meta=cand_meta,
                action=act,
                front_raw=front_raw,
                side_raw=side_raw,
                target_stance=target_stance,
            )
            alignments[act] = aligned
            if aligned.same_instance:
                f_cand[fi] = aligned.front_match
                s_cand[si] = aligned.side_match
                resolved_dual += 1
            if aligned.dual_score is not None:
                scores.append(aligned.dual_score)
        elif f_ok:
            assert fi is not None
            scores.append(match_bounds(f_cand[fi])[2])
        elif s_ok:
            assert si is not None
            scores.append(match_bounds(s_cand[si])[2])
    mean_score = sum(scores) / len(scores) if scores else 0.0
    rank = (
        float(resolved_dual),
        round(mean_score, 12),
        1.0 if partition.order == tuple(actions) else 0.0,
        1.0 if partition.source == "front" else 0.0,
    )
    return rank, f_cand, s_cand, f_wins, s_wins, alignments


def _select_eval_partitions(
    actions: Sequence[str],
    agreed: PhysicalPartition | None,
    candidates: list[PhysicalPartition],
    order_meta: Mapping[str, Any],
    front_clock: ViewClock,
    side_clock: ViewClock,
    matcher: WindowMatcher | None,
) -> tuple[list[PhysicalPartition], WindowMatcher | None, WindowMatcher | None]:
    if agreed is not None:
        return [agreed], None, matcher
    if matcher is None:
        fallback = (
            candidates[0]
            if (
                not order_meta["order_conflict"]
                and len(candidates) == 1
                and candidates[0].source in ("front", "side")
            )
            else build_equal_partition(actions, front_clock, side_clock)
        )
        return [fallback], None, None
    return candidates, matcher, matcher


def can_rematch_windows(
    compare: Callable[..., Any],
    compare_windows: Callable[..., Any] | None,
    builtin_fns: tuple[Callable[..., Any], Callable[..., Any]],
) -> bool:
    """判断当前依赖组合是否可执行子窗重匹配（允许真实默认双函数或显式注入的子窗比对器）。"""
    default_match, default_windows = builtin_fns
    return compare_windows is not None and (
        compare is default_match or compare_windows is not default_windows
    )


@dataclass(frozen=True)
class ViewPoolAlignment:
    """正侧池对齐所需上下文：两路明细、模板、视频、可选原始序列与多动作子窗。"""

    front_details: list[dict]
    side_details: list[dict]
    front_score: float | None
    side_score: float | None
    front_tpls: Sequence[Path]
    side_tpls: Sequence[Path]
    front_video: Path | None
    side_video: Path | None
    front_raw: Any = None
    side_raw: Any = None
    prealigned: Mapping[str, DualAlignmentResult] | None = None
    front_wins: dict[str, tuple[int, int]] | None = None
    side_wins: dict[str, tuple[int, int]] | None = None


def align_exam_view_details(
    ctx: ViewPoolAlignment,
    *,
    compare: Callable[..., Any],
    compare_windows: Callable[..., list] | None,
    builtin_fns: tuple[Callable[..., Any], Callable[..., Any]],
    pose_variant: str,
    target_stance: str | None,
    stop_evt: Event,
) -> tuple[float | None, float | None, set[int], set[int]]:
    """附着多动作子窗、执行双面同次对齐并按变动重算池均值，供 ``score_exam`` 与 ``score_exam_pools`` 共用。"""
    if ctx.front_wins:
        apply_subwindows_to_details(ctx.front_details, ctx.front_wins)
    if ctx.side_wins:
        apply_subwindows_to_details(ctx.side_details, ctx.side_wins)
    matcher = make_window_matcher(
        compare_windows,
        can_rematch=can_rematch_windows(compare, compare_windows, builtin_fns),
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        target_stance=target_stance,
        stop_evt=stop_evt,
    )
    changed_f, changed_s = align_dual_pool_details(
        ctx.front_details,
        ctx.side_details,
        ctx.front_tpls,
        ctx.side_tpls,
        ctx.front_video,
        ctx.side_video,
        ctx.front_raw,
        ctx.side_raw,
        window_matcher=matcher,
        prealigned=ctx.prealigned or None,
        front_wins=ctx.front_wins or None,
        side_wins=ctx.side_wins or None,
        target_stance=target_stance,
    )
    front_score = ctx.front_score
    side_score = ctx.side_score
    if changed_f:
        f_vals = [float(d["score"]) for d in ctx.front_details if d.get("score") is not None]
        front_score = float(np.mean(f_vals)) if f_vals else None
    if changed_s:
        s_vals = [float(d["score"]) for d in ctx.side_details if d.get("score") is not None]
        side_score = float(np.mean(s_vals)) if s_vals else None
    return front_score, side_score, changed_f, changed_s


def prepare_multi_action_pools(
    actions: Sequence[str],
    front_items: list[tuple[str, Path]],
    side_items: list[tuple[str, Path]],
    front_video: Path | None,
    side_video: Path | None,
    front_raw: Any,
    side_raw: Any,
    *,
    compare: Callable[..., list],
    compare_windows: Callable[..., list] | None,
    builtin_fns: tuple[Callable[..., Any], ...],
    pose_variant: str,
    target_stance: str,
    stop_evt: Event,
    can_rematch: bool,
) -> tuple[
    dict[int, Any] | None,
    dict[int, Any] | None,
    dict[str, tuple[int, int]],
    dict[str, tuple[int, int]],
    dict[str, DualAlignmentResult],
]:
    """多动作连打：统一正侧物理时序，在冲突或碰撞时择优重匹配并确保每个动作双面同次对齐。"""
    if len(actions) < 2:
        return None, None, {}, {}, {}
    f_init = _match_view_pool(
        front_items,
        front_video,
        "front",
        compare=compare,
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        target_stance=target_stance,
        stop_evt=stop_evt,
    )
    s_init = _match_view_pool(
        side_items,
        side_video,
        "side",
        compare=compare,
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        target_stance=target_stance,
        stop_evt=stop_evt,
    )
    front_by_act = {front_items[i][0]: m for i, m in f_init.items()}
    side_by_act = {side_items[i][0]: m for i, m in s_init.items()}
    front_clock = resolve_view_clock(front_raw, front_video, front_by_act)
    side_clock = resolve_view_clock(side_raw, side_video, side_by_act)
    agreed, candidates, order_meta = unify_multi_action_partitions(
        actions, front_by_act, side_by_act, front_clock, side_clock
    )
    matcher = make_window_matcher(
        compare_windows,
        can_rematch=can_rematch,
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        target_stance=target_stance,
        stop_evt=stop_evt,
    )
    eval_parts, rematch_matcher, align_matcher = _select_eval_partitions(
        actions, agreed, candidates, order_meta, front_clock, side_clock, matcher
    )
    evaluated = [
        _evaluate_partition_candidate(
            actions,
            part,
            front_items,
            side_items,
            f_init,
            s_init,
            front_video,
            side_video,
            front_clock,
            side_clock,
            rematch_matcher,
            align_matcher,
            order_meta,
            front_raw=front_raw,
            side_raw=side_raw,
            target_stance=target_stance,
        )
        for part in eval_parts
    ]
    _, win_f, win_s, front_wins, side_wins, alignments = max(evaluated, key=lambda item: item[0])
    return (win_f or None), (win_s or None), front_wins, side_wins, alignments


def rebuild_rule_targets(
    details: Sequence[dict],
    video: Path,
    view: str,
    raw_series: Callable[..., Any],
    target_fn: Callable[..., dict],
) -> list[dict]:
    """当双面同次对齐更新了起止区间时，按新区间重建规则检查目标。"""
    actions = [d.get("action") for d in details]
    if not any(actions):
        return []
    series = raw_series(video, pose_variant=POSE_VARIANT)
    return [
        target_fn(series, d if match_is_available(d) else whole_clip_detail(series, act), act, view)
        for d, act in zip(details, actions)
        if act
    ]
