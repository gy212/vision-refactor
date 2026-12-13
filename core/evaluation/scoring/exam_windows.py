# -*- coding: utf-8 -*-
"""考试多动作连打的动作区间定位、非重叠子窗划分与切片隔离。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from pathlib import Path
from threading import Event
from typing import Any

from core.evaluation.scoring.exam_targets import call_compare
from core.media import DEFAULT_FPS, VideoOpenError, probe_video
from core.pose.extract import current_pose_cache, file_cache_key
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
    """按真实时间序模板锚点或顺序等分区间，返回互不重叠的动作帧子窗及是否发生重叠碰撞。"""
    if n_frames <= 0 or not actions:
        return {}, False
    last = n_frames - 1
    k = len(actions)
    if len(anchors) == k and all(a is not None for a in anchors):
        timed: list[tuple[int, int, int, str]] = []
        for idx, (act, anchor) in enumerate(zip(actions, anchors)):
            assert anchor is not None
            s = max(0, min(last, int(anchor[0])))
            e = max(s, min(last, int(anchor[1])))
            timed.append((s, e, idx, act))
        timed.sort()
        if all(prev[1] <= nxt[0] for prev, nxt in zip(timed, timed[1:])):
            bounds: dict[str, tuple[int, int]] = {}
            lo = 0
            for j, (_s, e, _idx, act) in enumerate(timed):
                if j == k - 1:
                    bounds[act] = (min(lo, last), last)
                    break
                next_s = timed[j + 1][0]
                split = (e + next_s + 1) // 2
                if n_frames >= k:
                    split = max(lo + 1, min(last - (k - 2 - j), split))
                    hi = split - 1
                else:
                    split = max(lo, min(last, split))
                    hi = min(last, max(lo, split - 1))
                bounds[act] = (lo, hi)
                lo = split
            return {act: bounds[act] for act in actions}, False
    bounds = {}
    for i, act in enumerate(actions):
        lo = (i * n_frames) // k
        hi = max(lo, ((i + 1) * n_frames) // k - 1)
        bounds[act] = (lo, min(last, hi))
    return bounds, True


def _valid_fps(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fps = float(value)
        if math.isfinite(fps) and fps > 0:
            return fps
    return None


def _cached_view_shape(video: Path | None) -> tuple[int, float] | None:
    if video is None:
        return None
    store = current_pose_cache()
    if not store:
        return None
    file_key = file_cache_key(video)
    for key, entries in store.items():
        if not key or key[0] != file_key:
            continue
        for cached_end, reached_eof, seq in entries:
            if (
                (reached_eof or cached_end is None)
                and hasattr(seq, "landmarks")
                and len(seq.landmarks) > 0
            ):
                fps = _valid_fps(getattr(seq.meta, "fps", None)) or DEFAULT_FPS
                return len(seq.landmarks), fps
    return None


def _resolve_view_shape(
    raw: Any,
    video: Path | None,
    matches: Mapping[str, Any],
) -> tuple[int, float] | None:
    if raw is not None and hasattr(raw, "landmarks") and len(raw.landmarks) > 0:
        fps = _valid_fps(getattr(raw, "meta", {}).get("fps")) or DEFAULT_FPS
        return len(raw.landmarks), fps
    fps_hint = next(
        (fps for m in matches.values() if (fps := _valid_fps(getattr(m, "fps", None))) is not None),
        None,
    )
    if video is not None:
        try:
            meta = probe_video(video)
        except VideoOpenError:
            meta = None
        if meta is not None and meta.frame_count > 0:
            return int(meta.frame_count), fps_hint or _valid_fps(meta.fps) or DEFAULT_FPS
        cached = _cached_view_shape(video)
        if cached is not None:
            return cached[0], fps_hint or cached[1]
    return None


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
    """为多动作连打分别推导正/侧互不重叠动作子窗，供逐次切次与规则切片隔离。"""
    front_shape = _resolve_view_shape(front_raw, front_video, front_matches)
    side_shape = _resolve_view_shape(side_raw, side_video, side_matches)

    def _for_view(
        primary: dict[str, Any],
        partner: dict[str, Any],
        own_shape: tuple[int, float] | None,
        partner_shape: tuple[int, float] | None,
    ) -> tuple[dict[str, tuple[int, int]], bool]:
        if own_shape is None or own_shape[0] <= 0:
            return {}, False
        n_frames, own_fps = own_shape
        partner_fps = partner_shape[1] if partner_shape is not None else None
        anchors: list[tuple[int, int] | None] = []

        def _anchor_usable(match: Any) -> bool:
            if match is None or not getattr(match, "available", True):
                return False
            return (not hasattr(match, "score")) or (match.score is not None)

        for act in actions:
            p_m = primary.get(act)
            q_m = partner.get(act)
            if _anchor_usable(p_m):
                anchors.append(
                    _project_span(
                        int(p_m.start_frame),
                        int(p_m.end_frame),
                        src_fps=None,
                        dst_fps=own_fps,
                        max_frame=n_frames - 1,
                    )
                )
            elif _anchor_usable(q_m):
                src_fps = float(getattr(q_m, "fps", None) or partner_fps or own_fps)
                anchors.append(
                    _project_span(
                        int(q_m.start_frame),
                        int(q_m.end_frame),
                        src_fps=src_fps,
                        dst_fps=own_fps,
                        max_frame=n_frames - 1,
                    )
                )
            else:
                anchors.append(None)
        return _partition_view_subwindows(actions, anchors, n_frames)

    side_wins, side_collided = _for_view(side_matches, front_matches, side_shape, front_shape)
    front_wins, front_collided = _for_view(front_matches, side_matches, front_shape, side_shape)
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
        front_video=front_video,
        side_video=side_video,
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
