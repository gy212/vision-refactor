# -*- coding: utf-8 -*-
"""考试池计分方案 ``EXAM_POOL``：显式绑定动作与模板（或单动作纯规则免模板）、左右式镜像匹配、
多动作窗口切片、``action_timing`` 共享逐次切分、以及 ``exam_deductions`` 正侧融合与扣分计分。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from core.evaluation.action_catalog import action_definition
from core.evaluation.action_timing import side_action_repetitions
from core.evaluation.rule_checks import series_from_raw
from core.evaluation.rules.sanda_v5 import DEFAULT_STANCE, FeedbackConfig, load_feedback_config
from core.evaluation.scoring.exam_config import (
    TEMPLATE_LAYOUT,
    ExamScoringConfig,
    check_pair,
    check_template,
    collect_exam_template_items,
    exam_rule_snapshot_payload,
    load_rule_cfg_for_exam,
    per_rep_actions,
    rep_windows,
    resolve_exam_rule_config,
    resolve_pool_actions,
    rule_action_for,
    usable_pools,
    usable_template,
    validate_exam_scoring_config,
)
from core.evaluation.scoring.exam_alignment_meta import shift_reps_to_clock
from core.evaluation.scoring.exam_deductions import recalculate_exam_scores
from core.evaluation.scoring.exam_pool_alignment import summarize_pool_combined
from core.evaluation.scoring.exam_targets import (
    POSE_VARIANT,
    REP_MARGIN_SECONDS,
    RULE_MARGIN_SECONDS,
    ExamPoolResult,
    build_action_score_rows,
    build_pool_details,
    call_compare,
    evaluate_exam_actions,
    rule_reports,
    stepwise_detail,
    stepwise_pool_matches,
    whole_clip_detail,
)
from core.evaluation.scoring.exam_windows import (
    ViewPoolAlignment,
    align_exam_view_details,
    can_rematch_windows,
    clamp_detail_to_subwindow,
    memoized_raw,
    prepare_multi_action_pools,
    rebuild_rule_targets,
    slice_raw_for_action,
)
from core.foundation.tasks import Cancelled, from_stopped
from core.pose.extract import FORMAL, formal_engine, pose_cache
from core.pose.pair_extract import ParallelFlag, extract_pose_pair
from core.pose.raw_series import extract_pose_raw_series, slice_pose_raw_series

PoolCompare = Callable[..., list]
WindowCompare = Callable[..., list]
RawSeriesFn = Callable[..., Any]

_UNSET = object()

__all__ = [
    "POSE_VARIANT",
    "REP_MARGIN_SECONDS",
    "RULE_MARGIN_SECONDS",
    "TEMPLATE_LAYOUT",
    "ExamPoolResult",
    "action_side_repetitions",
    "check_pair",
    "check_template",
    "rep_windows",
    "rule_action_for",
    "rule_reports",
    "rule_target",
    "score_exam",
    "score_exam_pools",
    "score_pool",
    "side_repetitions",
    "stepwise_detail",
    "usable_pools",
    "usable_template",
]


def _default_match_video():
    from core.evaluation.matching.engine import match_video

    return match_video


def _default_match_windows():
    from core.evaluation.matching.engine import match_video_windows

    return match_video_windows


def action_side_repetitions(
    series, action: str, cfg: FeedbackConfig, stance: str = DEFAULT_STANCE
) -> list[tuple[float, float]]:
    """侧面整段或子窗原始序列上按 ``action_timing`` 共享切分每一次的 ``(起, 止)``（秒）；不支持或切不出时为空列表。"""
    landmarks, meta = slice_pose_raw_series(series)
    base_start = int(getattr(series, "meta", {}).get("start_frame") or 0)
    if base_start > 0:
        meta["start_frame"] = base_start
        meta["end_frame"] = base_start + len(landmarks) - 1
    return side_action_repetitions(series_from_raw(landmarks, meta), action, stance, cfg)


def side_repetitions(series, cfg: FeedbackConfig) -> list[tuple[float, float]]:
    """兼容旧双参调用：切分上步前后手直拳组合的侧面逐次区间。"""
    return action_side_repetitions(series, "step_straight_combo", cfg)


def rule_target(
    series, detail: dict, action: str, view: str, *, is_multi_action: bool = False
) -> dict:
    """一个规则目录动作的规则目标：单动作 ``whole_clip`` 看整段，多动作连打一律按匹配窗 ``± RULE_MARGIN_SECONDS`` 切片。"""
    if not is_multi_action and action_definition(action).rule_input == "whole_clip":
        landmarks, meta = slice_pose_raw_series(series)
    else:
        margin = int(round(RULE_MARGIN_SECONDS * float(series.meta.get("fps") or 30.0)))
        start_frame = max(0, int(detail["start"]) - margin)
        end_frame = int(detail["end"]) + margin
        if is_multi_action:
            start_frame, end_frame = clamp_detail_to_subwindow(start_frame, end_frame, detail)
        if hasattr(series, "landmarks") and len(series.landmarks) > 0:
            start_frame = min(start_frame, len(series.landmarks) - 1)
        landmarks, meta = slice_pose_raw_series(
            series, start_frame=start_frame, end_frame=end_frame
        )
    return {
        "name": detail["name"],
        "view": view,
        "action": action,
        "series": series_from_raw(landmarks, meta),
        "start": int(meta["start_frame"]),
        "end": int(meta["end_frame"]),
    }


def _check_stop(stop_evt: Event) -> None:
    if stop_evt.is_set():
        raise InterruptedError("后台比对已取消")


@pose_cache()
def score_pool(
    templates: list[Path],
    video: Path,
    view: str,
    *,
    compare: PoolCompare,
    raw_series: RawSeriesFn,
    stop_evt: Event,
    rule_cfg: FeedbackConfig | None = None,
    reps: list[tuple[float, float]] | None = None,
    reps_by_action: dict[str, list[tuple[float, float]]] | None = None,
    compare_windows: WindowCompare | None = None,
    action_overrides: Sequence[str | None] | None = None,
    target_stance: str | None = None,
    is_multi_action: bool = False,
    prematched: dict[int, Any] | None = None,
) -> tuple[list[dict], float | None, list[dict]]:
    """一个视角的池：视频姿态只提取一次复用给池内每个模板；含规则目录动作时取原始序列生成规则输入。"""
    if not templates:
        return [], None, []
    _check_stop(stop_evt)
    names, catalog_actions = resolve_pool_actions(templates, action_overrides)
    timed = [
        i
        for i, act in enumerate(catalog_actions)
        if act is not None and action_definition(act).scoring == "per_repetition"
    ]
    rule_actions = [act if rule_cfg is not None else None for act in catalog_actions]
    series, stepped = stepwise_pool_matches(
        templates,
        video,
        timed,
        catalog_actions,
        reps,
        reps_by_action,
        compare_windows,
        raw_series,
        stop_evt,
        pose_variant=POSE_VARIANT,
        target_stance=target_stance,
        view=view,
        builtin_fns=(_default_match_video(), _default_match_windows()),
    )
    plain = [i for i in range(len(templates)) if i not in stepped]
    _check_stop(stop_evt)
    if not plain:
        plain_map: dict[int, Any] = {}
    elif prematched is not None and all(i in prematched for i in plain):
        plain_map = {i: prematched[i] for i in plain}
    else:
        plain_results = call_compare(
            compare,
            [templates[i] for i in plain],
            video,
            target_stance=target_stance,
            view=view,
            builtin_fns=(_default_match_video(), _default_match_windows()),
            pose_variant=POSE_VARIANT,
            workers=1,
            stop_evt=stop_evt,
        )
        plain_map = dict(zip(plain, plain_results))
    if series is None and any(rule_actions):
        _check_stop(stop_evt)
        series = raw_series(video, pose_variant=POSE_VARIANT)
    details = build_pool_details(
        names,
        catalog_actions,
        view,
        stepped,
        plain_map,
        set(timed),
        compare_windows,
    )
    valid_scores = [float(d["score"]) for d in details if d.get("score") is not None]
    pool_mean = float(np.mean(valid_scores)) if valid_scores else None
    targets = [
        rule_target(
            series,
            d if d.get("score") is not None else whole_clip_detail(series, action),
            action,
            view,
            is_multi_action=is_multi_action and d.get("score") is not None,
        )
        for d, action in zip(details, rule_actions)
        if action
    ]
    return details, pool_mean, targets


def _warm_exam_pair(front: Path, side: Path, *, parallel: ParallelFlag, stop_evt: Event) -> None:
    _check_stop(stop_evt)
    try:
        extract_pose_pair(
            front,
            side,
            formal_engine(POSE_VARIANT),
            FORMAL,
            parallel=parallel,
            cancel=from_stopped(stop_evt.is_set),
        )
    except Cancelled:
        raise InterruptedError("后台比对已取消") from None


def _reps_for_actions(
    per_rep_actions: list[str],
    side_raw: Any,
    stop_evt: Event,
    rule_cfg: FeedbackConfig | None,
    stance: str,
    *,
    action_windows: dict[str, tuple[int, int]] | None = None,
    side_video: Path | None = None,
) -> dict[str, list[tuple[float, float]]]:
    _check_stop(stop_evt)
    cfg_rep = rule_cfg or FeedbackConfig()
    out: dict[str, list[tuple[float, float]]] = {}
    for act in per_rep_actions:
        src = (
            slice_raw_for_action(side_raw, action_windows.get(act)) if action_windows else side_raw
        )
        reps = (
            action_side_repetitions(src, act, cfg_rep)
            if stance == DEFAULT_STANCE
            else action_side_repetitions(src, act, cfg_rep, stance)
        )
        out[act] = shift_reps_to_clock(reps, side_raw, side_video)
    return out


def _can_warm_dual(
    front_video: Path | None,
    side_video: Path | None,
    compare: PoolCompare,
    raw_series: RawSeriesFn,
    compare_windows: WindowCompare | None,
) -> bool:
    return bool(
        front_video is not None
        and side_video is not None
        and raw_series is extract_pose_raw_series
        and compare is _default_match_video()
        and (compare_windows is None or compare_windows is _default_match_windows())
    )


def _score_aligned_pools(
    front_tpls: list[Path],
    side_tpls: list[Path],
    front_video: Path,
    side_video: Path,
    *,
    common: dict[str, Any],
    front_actions: Sequence[str | None] | None = None,
    side_actions: Sequence[str | None] | None = None,
    f_pre: dict[int, Any] | None = None,
    s_pre: dict[int, Any] | None = None,
    front_wins: dict[str, tuple[int, int]] | None = None,
    side_wins: dict[str, tuple[int, int]] | None = None,
    front_raw: Any = None,
    side_raw: Any = None,
    prealigned: dict[str, Any] | None = None,
) -> tuple[list[dict], float | None, list[dict], list[dict], float | None, list[dict]]:
    f_details, f_score, f_targets = score_pool(
        front_tpls, front_video, "front", action_overrides=front_actions, prematched=f_pre, **common
    )
    s_details, s_score, s_targets = score_pool(
        side_tpls, side_video, "side", action_overrides=side_actions, prematched=s_pre, **common
    )
    ctx = ViewPoolAlignment(
        f_details,
        s_details,
        f_score,
        s_score,
        front_tpls,
        side_tpls,
        front_video,
        side_video,
        front_raw,
        side_raw,
        prealigned,
        front_wins,
        side_wins,
    )
    f_score, s_score, changed_f, changed_s = align_exam_view_details(
        ctx,
        compare=common["compare"],
        compare_windows=common["compare_windows"],
        builtin_fns=(_default_match_video(), _default_match_windows()),
        pose_variant=POSE_VARIANT,
        target_stance=common.get("target_stance"),
        stop_evt=common["stop_evt"],
    )
    if common.get("rule_cfg") is not None:
        if changed_f:
            f_targets = rebuild_rule_targets(
                f_details, front_video, "front", common["raw_series"], rule_target
            )
        if changed_s:
            s_targets = rebuild_rule_targets(
                s_details, side_video, "side", common["raw_series"], rule_target
            )
    return f_details, f_score, f_targets, s_details, s_score, s_targets


def _run_exam_config_pools(
    front_video: Path,
    side_video: Path,
    front_items: list[tuple[str, Path]],
    side_items: list[tuple[str, Path]],
    *,
    compare: PoolCompare,
    raw_series: RawSeriesFn,
    stop_evt: Event,
    compare_windows: WindowCompare | None,
    parallel: ParallelFlag,
    rule_cfg: FeedbackConfig | None,
    exam_config: ExamScoringConfig,
) -> tuple[list[dict], float | None, list[dict], float | None, Any, Any]:
    per_rep = per_rep_actions([act for act, _ in [*front_items, *side_items]])
    is_multi = len(exam_config.actions) >= 2
    stepwise = compare_windows is not None and bool(per_rep)
    warm_dual = (
        (bool(front_items) or rule_cfg is not None)
        and (bool(side_items) or rule_cfg is not None or stepwise)
        and _can_warm_dual(front_video, side_video, compare, raw_series, compare_windows)
    )
    cached_raw = memoized_raw(raw_series, POSE_VARIANT)
    builtin_fns = (_default_match_video(), _default_match_windows())
    use_cache = (
        is_multi
        or stepwise
        or warm_dual
        or (bool(front_items and side_items) and compare is _default_match_video())
        or raw_series is extract_pose_raw_series
    )
    with pose_cache() if use_cache else nullcontext():
        if warm_dual:
            _warm_exam_pair(front_video, side_video, parallel=parallel, stop_evt=stop_evt)
        rep_cfg = rule_cfg
        if stepwise and rep_cfg is None:
            rep_cfg, _ = load_rule_cfg_for_exam(strict=False, loader=load_feedback_config)
        front_raw = cached_raw(front_video) if (rule_cfg is not None and front_video) else None
        side_raw = (
            cached_raw(side_video) if ((rule_cfg is not None or stepwise) and side_video) else None
        )
        f_pre, s_pre, front_wins, side_wins, prealigned = prepare_multi_action_pools(
            exam_config.actions,
            front_items,
            side_items,
            front_video,
            side_video,
            front_raw,
            side_raw,
            compare=compare,
            compare_windows=compare_windows,
            builtin_fns=builtin_fns,
            pose_variant=POSE_VARIANT,
            target_stance=exam_config.stance,
            stop_evt=stop_evt,
            can_rematch=can_rematch_windows(compare, compare_windows, builtin_fns),
        )
        reps_by_action = None
        if stepwise and side_raw is not None and rep_cfg is not None:
            reps_by_action = _reps_for_actions(
                per_rep,
                side_raw,
                stop_evt,
                rep_cfg,
                exam_config.stance,
                action_windows=(side_wins if is_multi else None),
                side_video=side_video,
            )
        common = {
            "compare": compare,
            "raw_series": cached_raw,
            "stop_evt": stop_evt,
            "rule_cfg": None,
            "reps_by_action": reps_by_action,
            "compare_windows": compare_windows,
            "target_stance": exam_config.stance,
            "is_multi_action": is_multi,
        }
        f_details, f_score, _, s_details, s_score, _ = _score_aligned_pools(
            [p for _, p in front_items],
            [p for _, p in side_items],
            front_video,
            side_video,
            common=common,
            front_actions=[a for a, _ in front_items],
            side_actions=[a for a, _ in side_items],
            f_pre=f_pre,
            s_pre=s_pre,
            front_wins=front_wins,
            side_wins=side_wins,
            front_raw=front_raw,
            side_raw=side_raw,
            prealigned=prealigned,
        )
    return f_details, f_score, s_details, s_score, front_raw, side_raw


def _first_valid_segment(details: list[dict]) -> tuple[int, int] | None:
    if details and details[0].get("score") is not None:
        return int(details[0]["start"]), int(details[0]["end"])
    return None


def score_exam(
    front_video: Path,
    side_video: Path,
    exam_config: ExamScoringConfig,
    *,
    compare: PoolCompare | None = None,
    raw_series: RawSeriesFn = extract_pose_raw_series,
    stop_evt: Event | None = None,
    compare_windows: Any = _UNSET,
    parallel: ParallelFlag = True,
) -> ExamPoolResult:
    """考试 v2 显式入口：按 ``exam_config`` 执行单动作纯规则/混合/纯模板或多动作连打评分。"""
    stop_evt = stop_evt or Event()
    compare_fn = _default_match_video() if compare is None else compare
    windows_fn = _default_match_windows() if compare_windows is _UNSET else compare_windows
    errors = validate_exam_scoring_config(exam_config)
    if errors:
        raise ValueError("；".join(errors))
    rule_cfg = resolve_exam_rule_config(
        exam_config, pose_variant=POSE_VARIANT, loader=load_feedback_config
    )
    rule_error = ""
    front_items, side_items = collect_exam_template_items(exam_config)
    front_details, front_score, side_details, side_score, front_raw, side_raw = (
        _run_exam_config_pools(
            front_video,
            side_video,
            front_items,
            side_items,
            compare=compare_fn,
            raw_series=raw_series,
            stop_evt=stop_evt,
            compare_windows=windows_fn,
            parallel=parallel,
            rule_cfg=rule_cfg,
            exam_config=exam_config,
        )
    )
    front_by = {d["action"]: d for d in front_details}
    side_by = {d["action"]: d for d in side_details}
    action_inputs, all_reports = evaluate_exam_actions(
        exam_config, front_by, side_by, front_raw, side_raw, rule_cfg, target_fn=rule_target
    )
    exam_scoring = recalculate_exam_scores(
        action_inputs,
        scoring_mode=exam_config.scoring_mode,
        similarity_weight=exam_config.similarity_weight,
        rule_weight=exam_config.rule_weight,
        default_deduction=exam_config.default_deduction,
        rule_deductions=exam_config.rule_deductions,
        stance=exam_config.stance,
    )
    rule_snapshot = exam_rule_snapshot_payload(exam_config, rule_cfg)
    if rule_snapshot is not None:
        exam_scoring["rule_config"] = rule_snapshot
    raw_c, raw_p = exam_scoring["combined_score"], exam_scoring["combined_percent"]
    return ExamPoolResult(
        front_score,
        side_score,
        None if raw_c is None else float(raw_c),
        None if raw_p is None else int(raw_p),
        front_segment=_first_valid_segment(front_details),
        side_segment=_first_valid_segment(side_details),
        action_scores=tuple(build_action_score_rows(exam_scoring, front_by, side_by)),
        rule_checks=tuple(all_reports),
        rule_error=rule_error,
        exam_scoring=exam_scoring,
    )


def score_exam_pools(
    front_tpls: list[Path],
    side_tpls: list[Path],
    front_video: Path,
    side_video: Path,
    *,
    compare: PoolCompare | None = None,
    raw_series: RawSeriesFn = extract_pose_raw_series,
    stop_evt: Event | None = None,
    compare_windows: WindowCompare | None = None,
    parallel: ParallelFlag = True,
) -> ExamPoolResult:
    """正对正池、侧对侧池逐模板评分后合并（录后自动比对与离线复算共用，不绑定考试 v2 配置）。"""
    stop_evt = stop_evt or Event()
    compare_fn = _default_match_video() if compare is None else compare
    rule_cfg, rule_error = load_rule_cfg_for_exam(strict=False, loader=load_feedback_config)
    per_rep = per_rep_actions([rule_action_for(Path(t).stem) for t in [*front_tpls, *side_tpls]])
    stepwise = compare_windows is not None and bool(per_rep)
    warm_dual = bool(front_tpls and side_tpls) and _can_warm_dual(
        front_video, side_video, compare_fn, raw_series, compare_windows
    )
    dual_cache = bool(front_tpls and side_tpls) and compare_fn is _default_match_video()
    cached_raw = memoized_raw(raw_series, POSE_VARIANT)
    with pose_cache() if (stepwise or warm_dual or dual_cache) else nullcontext():
        if warm_dual:
            _warm_exam_pair(front_video, side_video, parallel=parallel, stop_evt=stop_evt)
        reps_by_action = None
        if stepwise:
            side_raw = cached_raw(side_video, pose_variant=POSE_VARIANT)
            reps_by_action = _reps_for_actions(
                per_rep, side_raw, stop_evt, rule_cfg, DEFAULT_STANCE, side_video=side_video
            )
        pool_args = {
            "compare": compare_fn,
            "raw_series": cached_raw,
            "stop_evt": stop_evt,
            "rule_cfg": rule_cfg,
            "reps": reps_by_action.get("step_straight_combo") if reps_by_action else None,
            "reps_by_action": reps_by_action,
            "compare_windows": compare_windows,
        }
        f_details, f_score, f_targets, s_details, s_score, s_targets = _score_aligned_pools(
            front_tpls, side_tpls, front_video, side_video, common=pool_args
        )
    reports = rule_reports(f_targets, s_targets, rule_cfg) if rule_cfg is not None else []
    action_scores = f_details + s_details
    combined, pct = summarize_pool_combined(action_scores)
    return ExamPoolResult(
        f_score,
        s_score,
        combined,
        pct,
        front_segment=_first_valid_segment(f_details),
        side_segment=_first_valid_segment(s_details),
        action_scores=tuple(action_scores),
        rule_checks=tuple(reports),
        rule_error=rule_error,
    )
