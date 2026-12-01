# -*- coding: utf-8 -*-
"""考试池计分方案 ``EXAM_POOL``：显式绑定动作与模板（或单动作纯规则免模板）、左右式镜像匹配、
多动作窗口切片、``action_timing`` 共享逐次切分、以及 ``exam_deductions`` 正侧融合与扣分计分。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from core.evaluation.action_catalog import action_definition
from core.evaluation.action_timing import side_action_repetitions
from core.evaluation.rule_checks import judge_views, series_from_raw
from core.evaluation.rules.sanda_v5 import DEFAULT_STANCE, FeedbackConfig, load_feedback_config
from core.evaluation.scoring.exam_config import (
    TEMPLATE_LAYOUT,
    ExamScoringConfig,
    check_pair,
    check_template,
    usable_pools,
    usable_template,
    validate_exam_scoring_config,
)
from core.evaluation.scoring.exam_deductions import recalculate_exam_scores
from core.evaluation.scoring.exam_targets import (
    REP_MARGIN_SECONDS,
    RULE_MARGIN_SECONDS,
    ExamPoolResult,
    build_action_score_rows,
    build_pool_details,
    call_compare,
    collect_exam_template_items,
    evaluate_exam_actions,
    load_rule_cfg_for_exam,
    pack_rule_reports,
    rep_windows,
    resolve_pool_actions,
    rule_action_for,
    stepwise_detail,
    stepwise_pool_matches,
)
from core.foundation.tasks import Cancelled, from_stopped
from core.pose.extract import FORMAL, formal_engine, pose_cache
from core.pose.pair_extract import ParallelFlag, extract_pose_pair
from core.pose.raw_series import extract_pose_raw_series, slice_pose_raw_series

POSE_VARIANT = "heavy"  # 黑盒检测统一走精度最高的 heavy + pose33_v3 链路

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
    """侧面整段原始序列上按 ``action_timing`` 共享切分每一次的 ``(起, 止)``（秒）；不支持或切不出时为空列表。"""
    landmarks, meta = slice_pose_raw_series(series)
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


def rule_reports(
    front_targets: list[dict],
    side_targets: list[dict],
    cfg: FeedbackConfig,
    *,
    stance: str = DEFAULT_STANCE,
    disabled_checks: Iterable[str] | None = None,
) -> list[dict]:
    """两池的规则目录动作按指定左右式判定；同一动作的正侧匹配按出现顺序成对，经 ``judge_views`` 共用同步相位。"""
    cfg = replace(cfg, pose_variant=POSE_VARIANT)
    judged: dict[int, tuple] = {}
    unpaired = list(side_targets)
    for front in front_targets:
        side = next((t for t in unpaired if t["action"] == front["action"]), None)
        views = {"front": front["series"]}
        if side is not None:
            views["side"] = side["series"]
        result = judge_views(views, front["action"], stance, cfg, disabled_checks=disabled_checks)
        judged[id(front)] = result["front"]
        if side is not None:
            unpaired.remove(side)
            judged[id(side)] = result["side"]
    for side in unpaired:
        judged[id(side)] = judge_views(
            {"side": side["series"]}, side["action"], stance, cfg, disabled_checks=disabled_checks
        )["side"]
    return pack_rule_reports(front_targets + side_targets, judged, stance)


def _check_stop(stop_evt: Event) -> None:
    if stop_evt.is_set():
        raise InterruptedError("后台比对已取消")


def _call_compare(
    fn: Callable[..., Any], *args: Any, target_stance: str | None = None, **kwargs: Any
) -> Any:
    return call_compare(
        fn,
        *args,
        target_stance=target_stance,
        builtin_fns=(_default_match_video(), _default_match_windows()),
        **kwargs,
    )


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
        builtin_fns=(_default_match_video(), _default_match_windows()),
    )
    plain = [i for i in range(len(templates)) if i not in stepped]
    _check_stop(stop_evt)
    plain_results = (
        _call_compare(
            compare,
            [templates[i] for i in plain],
            video,
            target_stance=target_stance,
            pose_variant=POSE_VARIANT,
            workers=1,
            stop_evt=stop_evt,
        )
        if plain
        else []
    )
    if series is None and any(rule_actions):
        _check_stop(stop_evt)
        series = raw_series(video, pose_variant=POSE_VARIANT)
    details = build_pool_details(
        names,
        catalog_actions,
        view,
        stepped,
        dict(zip(plain, plain_results)),
        set(timed),
        compare_windows,
    )
    pool_mean = float(np.mean([d["score"] for d in details])) if details else None
    targets = [
        rule_target(series, d, action, view, is_multi_action=is_multi_action)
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


def _load_rule_cfg_for_exam(*, strict: bool) -> tuple[FeedbackConfig | None, str]:
    return load_rule_cfg_for_exam(strict=strict, loader=load_feedback_config)


def _reps_for_actions(
    per_rep_actions: list[str],
    side_video: Path,
    raw_series: RawSeriesFn,
    stop_evt: Event,
    rule_cfg: FeedbackConfig | None,
    stance: str,
) -> dict[str, list[tuple[float, float]]]:
    _check_stop(stop_evt)
    side_raw = raw_series(side_video, pose_variant=POSE_VARIANT)
    cfg_rep = rule_cfg or FeedbackConfig()
    if stance == DEFAULT_STANCE:
        return {act: action_side_repetitions(side_raw, act, cfg_rep) for act in per_rep_actions}
    return {act: action_side_repetitions(side_raw, act, cfg_rep, stance) for act in per_rep_actions}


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
    per_rep = list(
        dict.fromkeys(
            act
            for act, _ in [*front_items, *side_items]
            if action_definition(act).scoring == "per_repetition"
        )
    )
    stepwise = compare_windows is not None and bool(per_rep)
    warm_dual = _can_warm_dual(front_video, side_video, compare, raw_series, compare_windows)
    memo: dict[tuple[str, str], Any] = {}

    def cached_raw(video: Path, *, pose_variant: str = POSE_VARIANT) -> Any:
        key = (str(video), pose_variant)
        if key not in memo:
            memo[key] = raw_series(video, pose_variant=pose_variant)
        return memo[key]

    with (
        pose_cache()
        if (stepwise or warm_dual or raw_series is extract_pose_raw_series)
        else nullcontext()
    ):
        if warm_dual:
            _warm_exam_pair(front_video, side_video, parallel=parallel, stop_evt=stop_evt)
        rep_cfg = rule_cfg
        if stepwise and rep_cfg is None:
            rep_cfg, _ = _load_rule_cfg_for_exam(strict=False)
        reps_by_action = (
            _reps_for_actions(
                per_rep, side_video, cached_raw, stop_evt, rep_cfg, exam_config.stance
            )
            if stepwise and side_video is not None and rep_cfg is not None
            else None
        )
        front_raw = (
            cached_raw(front_video) if (rule_cfg is not None and front_video is not None) else None
        )
        side_raw = (
            cached_raw(side_video) if (rule_cfg is not None and side_video is not None) else None
        )
        common = {
            "compare": compare,
            "raw_series": cached_raw,
            "stop_evt": stop_evt,
            "rule_cfg": None,
            "reps_by_action": reps_by_action,
            "compare_windows": compare_windows,
            "target_stance": exam_config.stance if exam_config.stance == "right" else None,
            "is_multi_action": len(exam_config.actions) >= 2,
        }
        f_details, f_score, _ = score_pool(
            [p for _, p in front_items],
            front_video,
            "front",
            action_overrides=[a for a, _ in front_items],
            **common,
        )
        s_details, s_score, _ = score_pool(
            [p for _, p in side_items],
            side_video,
            "side",
            action_overrides=[a for a, _ in side_items],
            **common,
        )
    return f_details, f_score, s_details, s_score, front_raw, side_raw


def _score_with_exam_config(
    front_video: Path,
    side_video: Path,
    *,
    compare: PoolCompare,
    raw_series: RawSeriesFn,
    stop_evt: Event,
    compare_windows: WindowCompare | None,
    parallel: ParallelFlag,
    exam_config: ExamScoringConfig,
) -> ExamPoolResult:
    errors = validate_exam_scoring_config(exam_config)
    if errors:
        raise ValueError("；".join(errors))
    if exam_config.scoring_mode == "template_only":
        rule_cfg, rule_error = None, ""
    else:
        rule_cfg, rule_error = _load_rule_cfg_for_exam(strict=True)
        if rule_cfg is not None:
            rule_cfg = replace(rule_cfg, pose_variant=POSE_VARIANT)
    front_items, side_items = collect_exam_template_items(exam_config)
    front_details, front_score, side_details, side_score, front_raw, side_raw = (
        _run_exam_config_pools(
            front_video,
            side_video,
            front_items,
            side_items,
            compare=compare,
            raw_series=raw_series,
            stop_evt=stop_evt,
            compare_windows=compare_windows,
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
    return ExamPoolResult(
        front_score,
        side_score,
        float(exam_scoring["combined_score"]),
        int(exam_scoring["combined_percent"]),
        front_segment=(front_details[0]["start"], front_details[0]["end"])
        if front_details
        else None,
        side_segment=(side_details[0]["start"], side_details[0]["end"]) if side_details else None,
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
    exam_config: ExamScoringConfig | None = None,
) -> ExamPoolResult:
    """正对正池、侧对侧池逐模板评分后合并；传入 ``exam_config`` 时按考试 v2 配置显式编排动作、左右式与扣分计分。"""
    stop_evt = stop_evt or Event()
    compare_fn = _default_match_video() if compare is None else compare
    if exam_config is not None:
        return _score_with_exam_config(
            front_video,
            side_video,
            compare=compare_fn,
            raw_series=raw_series,
            stop_evt=stop_evt,
            compare_windows=compare_windows,
            parallel=parallel,
            exam_config=exam_config,
        )

    rule_cfg, rule_error = _load_rule_cfg_for_exam(strict=False)
    per_rep = list(
        dict.fromkeys(
            act
            for t in [*front_tpls, *side_tpls]
            if (act := rule_action_for(Path(t).stem)) is not None
            and action_definition(act).scoring == "per_repetition"
        )
    )
    stepwise = compare_windows is not None and bool(per_rep)
    warm_dual = bool(front_tpls and side_tpls) and _can_warm_dual(
        front_video, side_video, compare_fn, raw_series, compare_windows
    )
    with pose_cache() if (stepwise or warm_dual) else nullcontext():
        if warm_dual:
            _warm_exam_pair(front_video, side_video, parallel=parallel, stop_evt=stop_evt)
        reps = None
        reps_by_action = None
        if stepwise:
            reps_by_action = _reps_for_actions(
                per_rep, side_video, raw_series, stop_evt, rule_cfg, DEFAULT_STANCE
            )
            reps = reps_by_action.get("step_straight_combo")
        pool_args = {
            "compare": compare_fn,
            "raw_series": raw_series,
            "stop_evt": stop_evt,
            "rule_cfg": rule_cfg,
            "reps": reps,
            "reps_by_action": reps_by_action,
            "compare_windows": compare_windows,
        }
        front_details, front_score, front_targets = score_pool(
            front_tpls, front_video, "front", **pool_args
        )
        side_details, side_score, side_targets = score_pool(
            side_tpls, side_video, "side", **pool_args
        )
    reports = rule_reports(front_targets, side_targets, rule_cfg) if rule_cfg is not None else []
    action_scores = front_details + side_details
    all_scores = [d["score"] for d in action_scores]
    combined = float(np.mean(all_scores)) if all_scores else 0.0
    pct = int(np.clip(int(round(combined * 100.0)), 0, 100))
    return ExamPoolResult(
        front_score,
        side_score,
        combined,
        pct,
        front_segment=(front_details[0]["start"], front_details[0]["end"])
        if front_details
        else None,
        side_segment=(side_details[0]["start"], side_details[0]["end"]) if side_details else None,
        action_scores=tuple(action_scores),
        rule_checks=tuple(reports),
        rule_error=rule_error,
    )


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
    windows_fn = _default_match_windows() if compare_windows is _UNSET else compare_windows
    return score_exam_pools(
        [],
        [],
        front_video,
        side_video,
        compare=compare,
        raw_series=raw_series,
        stop_evt=stop_evt,
        compare_windows=windows_fn,
        parallel=parallel,
        exam_config=exam_config,
    )
