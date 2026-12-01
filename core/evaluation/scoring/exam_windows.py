# -*- coding: utf-8 -*-
"""考试多动作连打的动作区间定位、非重叠子窗划分与切片隔离。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Event
from typing import Any

from core.evaluation.scoring.exam_targets import call_compare
from core.pose.raw_series import Pose33RawSeries, slice_pose_raw_series


def _project_span(
    start: int, end: int, *, src_fps: float | None, dst_fps: float, max_frame: int
) -> tuple[int, int]:
    scale = 1.0 if src_fps is None or src_fps <= 0 else float(dst_fps) / float(src_fps)
    s = max(0, min(max_frame, int(round(float(start) * scale))))
    e = max(s, min(max_frame, int(round(float(end) * scale))))
    return s, e


def _partition_view_subwindows(
    actions: Sequence[str],
    anchors: list[tuple[int, int] | None],
    n_frames: int,
) -> tuple[dict[str, tuple[int, int]], bool]:
    """按模板定位锚点或顺序等分区间，返回互不重叠的动作帧子窗及是否发生重叠碰撞。"""
    if n_frames <= 0 or not actions:
        return {}, False
    last = n_frames - 1
    k = len(actions)
    ordered = all(a is not None for a in anchors) and all(
        anchors[i - 1][1] < anchors[i][0]  # type: ignore[index]
        for i in range(1, k)
    )
    if ordered:
        resolved: list[tuple[int, int]] = [a for a in anchors if a is not None]
        mids = [(resolved[i - 1][1] + resolved[i][0]) // 2 for i in range(1, k)]
        bounds: dict[str, tuple[int, int]] = {}
        for i, act in enumerate(actions):
            lo = 0 if i == 0 else mids[i - 1] + 1
            hi = last if i == k - 1 else mids[i]
            bounds[act] = (max(0, min(lo, resolved[i][0])), min(last, max(hi, resolved[i][1])))
        return bounds, False
    bounds = {}
    for i, act in enumerate(actions):
        lo = (i * n_frames) // k
        hi = max(lo, ((i + 1) * n_frames) // k - 1)
        bounds[act] = (lo, min(last, hi))
    return bounds, True


def compute_multi_action_subwindows(
    actions: Sequence[str],
    front_matches: dict[str, Any],
    side_matches: dict[str, Any],
    front_raw: Any,
    side_raw: Any,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], bool, bool]:
    """为多动作连打分别推导正/侧互不重叠动作子窗，供逐次切次与规则切片隔离。"""

    def _for_view(
        primary: dict[str, Any], partner: dict[str, Any], own_raw: Any, partner_raw: Any
    ) -> tuple[dict[str, tuple[int, int]], bool]:
        if own_raw is None or not hasattr(own_raw, "landmarks") or len(own_raw.landmarks) <= 0:
            return {}, False
        n_frames = len(own_raw.landmarks)
        own_fps = float(own_raw.meta.get("fps") or 30.0)
        partner_fps = (
            float(partner_raw.meta.get("fps") or 30.0) if partner_raw is not None else None
        )
        anchors: list[tuple[int, int] | None] = []
        for act in actions:
            if act in primary:
                m = primary[act]
                anchors.append(
                    _project_span(
                        int(m.start_frame),
                        int(m.end_frame),
                        src_fps=None,
                        dst_fps=own_fps,
                        max_frame=n_frames - 1,
                    )
                )
            elif act in partner:
                m = partner[act]
                src_fps = float(getattr(m, "fps", None) or partner_fps or own_fps)
                anchors.append(
                    _project_span(
                        int(m.start_frame),
                        int(m.end_frame),
                        src_fps=src_fps,
                        dst_fps=own_fps,
                        max_frame=n_frames - 1,
                    )
                )
            else:
                anchors.append(None)
        return _partition_view_subwindows(actions, anchors, n_frames)

    side_wins, side_collided = _for_view(side_matches, front_matches, side_raw, front_raw)
    front_wins, front_collided = _for_view(front_matches, side_matches, front_raw, side_raw)
    return side_wins, front_wins, side_collided, front_collided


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


def _rematch_collided_view(
    items: list[tuple[str, Path]],
    video: Path | None,
    view: str,
    windows_by_action: dict[str, tuple[int, int]],
    *,
    compare_windows: Callable[..., list],
    builtin_fns: tuple[Callable[..., Any], ...],
    pose_variant: str,
    target_stance: str,
    stop_evt: Event,
) -> dict[int, Any]:
    rematched: dict[int, Any] = {}
    if not items or video is None or not windows_by_action:
        return rematched
    for idx, (act, tpl) in enumerate(items):
        win = windows_by_action.get(act)
        if win is None or win[1] <= win[0]:
            continue
        per_tpl = call_compare(
            compare_windows,
            [tpl],
            video,
            [win],
            target_stance=target_stance,
            view=view,
            builtin_fns=builtin_fns,
            pose_variant=pose_variant,
            workers=1,
            stop_evt=stop_evt,
        )
        if per_tpl and per_tpl[0]:
            rematched[idx] = per_tpl[0][0]
    return rematched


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
]:
    """多动作连打：定位各动作粗区间，切分互不重叠子窗，并在碰撞时于子窗内重匹配。"""
    if len(actions) < 2:
        return None, None, {}, {}
    f_pre = _match_view_pool(
        front_items,
        front_video,
        "front",
        compare=compare,
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        target_stance=target_stance,
        stop_evt=stop_evt,
    )
    s_pre = _match_view_pool(
        side_items,
        side_video,
        "side",
        compare=compare,
        builtin_fns=builtin_fns,
        pose_variant=pose_variant,
        target_stance=target_stance,
        stop_evt=stop_evt,
    )
    side_wins, front_wins, side_col, front_col = compute_multi_action_subwindows(
        actions,
        {front_items[i][0]: m for i, m in f_pre.items()},
        {side_items[i][0]: m for i, m in s_pre.items()},
        front_raw,
        side_raw,
    )
    if can_rematch and compare_windows is not None:
        if front_col and front_wins:
            f_pre.update(
                _rematch_collided_view(
                    front_items,
                    front_video,
                    "front",
                    front_wins,
                    compare_windows=compare_windows,
                    builtin_fns=builtin_fns,
                    pose_variant=pose_variant,
                    target_stance=target_stance,
                    stop_evt=stop_evt,
                )
            )
        if side_col and side_wins:
            s_pre.update(
                _rematch_collided_view(
                    side_items,
                    side_video,
                    "side",
                    side_wins,
                    compare_windows=compare_windows,
                    builtin_fns=builtin_fns,
                    pose_variant=pose_variant,
                    target_stance=target_stance,
                    stop_evt=stop_evt,
                )
            )
    return (f_pre or None), (s_pre or None), front_wins, side_wins
