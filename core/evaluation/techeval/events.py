# -*- coding: utf-8 -*-
"""侧面出拳事件检测：伸展—回收事件、伸展事件与区间合并/取子集，供回收速度、重心、腕角与发力顺序共用。"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.evaluation.body_sides import facing_direction
from core.evaluation.techeval.contract import all_valid, resolve_mask
from core.foundation import angle_deg, landmark_xy
from core.pose.landmarks import L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST


def _arm_joints(arm: str) -> tuple[int, int, int]:
    if arm.upper() == "L":
        return L_SHOULDER, L_ELBOW, L_WRIST
    return R_SHOULDER, R_ELBOW, R_WRIST


def _advance_consecutive_pair(
    prev_idx: int | None,
    idx: int,
    matched: bool,
) -> tuple[int | None, int | None]:
    """推进相邻两帧有效观测计数：仅当 ``idx - 1`` 与 ``idx`` 均满足条件时返回真实起点 ``idx - 1``。"""
    if not matched:
        return None, None
    if prev_idx is not None and prev_idx == idx - 1:
        return idx, prev_idx
    return idx, None


def _side_arm_series(
    landmarks: np.ndarray, mask: np.ndarray, arm: str
) -> tuple[np.ndarray, np.ndarray]:
    """一侧手臂逐帧的肘角与腕相对肩的朝向前伸量；朝向或肩肘腕点无效的帧为 NaN。"""
    sh, el, wr = _arm_joints(arm)
    ang = np.full((landmarks.shape[0],), np.nan, dtype=np.float32)
    dx = np.full_like(ang, np.nan)

    for i, lm in enumerate(landmarks):
        mask_row = mask[i]
        d = facing_direction(lm, mask_row)
        if d is None:
            continue
        if not all_valid(mask_row, (sh, el, wr)):
            continue
        a = angle_deg(landmark_xy(lm, sh), landmark_xy(lm, el), landmark_xy(lm, wr))
        ang[i] = float(a)
        dx[i] = (float(landmark_xy(lm, wr)[0]) - float(landmark_xy(lm, sh)[0])) * float(d)

    return ang, dx


def _missing_end_event(arm: str, start: int) -> dict[str, Any]:
    return {"arm": arm, "start": int(start), "end": None, "duration_sec": None, "slow": True}


def _arm_retract_events(
    ang: np.ndarray,
    dx: np.ndarray,
    arm: str,
    *,
    fps: float,
    ext_angle_thr: float,
    retract_angle_thr: float,
    ext_forward_dx: float,
    retract_sec_thr: float,
    max_window_frames: int,
) -> list[dict[str, Any]]:
    """一侧手臂的伸展—回收状态机：相邻 2 帧有效伸直前伸记为出拳，相邻 2 帧有效弯回记为回收；明显屈臂后重新形成独立伸展对、超时或到片尾未完成有效回收均按慢回收记。"""
    events: list[dict[str, Any]] = []
    state = "idle"
    ext_start: int | None = None
    ext_prev: int | None = None
    ret_prev: int | None = None
    saw_bend = False
    bend_thr = float(ext_angle_thr) - 20.0

    for i in range(int(ang.size)):
        if state == "extended" and ext_start is not None and (i - ext_start) > max_window_frames:
            events.append(_missing_end_event(arm, ext_start))
            ext_start = None
            ret_prev = None
            if saw_bend:
                state = "idle"
                saw_bend = False
            else:
                state = "cooldown"
                ext_prev = None
                continue

        a = float(ang[i])
        if not np.isfinite(a):
            ext_prev = None
            ret_prev = None
            continue

        forward_ok = np.isfinite(dx[i]) and (float(dx[i]) >= float(ext_forward_dx))
        ext_ok = (a >= float(ext_angle_thr)) and bool(forward_ok)
        ret_ok = a <= float(retract_angle_thr)

        if state == "idle":
            ext_prev, pair_start = _advance_consecutive_pair(ext_prev, i, ext_ok)
            if pair_start is not None:
                ext_start = int(pair_start)
                state = "extended"
                ext_prev = None
                ret_prev = None
                saw_bend = False
            continue

        if state == "extended":
            ret_prev, ret_pair_start = _advance_consecutive_pair(ret_prev, i, ret_ok)
            if ret_pair_start is not None and ext_start is not None:
                end = int(ret_pair_start)
                dur = float((end - ext_start) / max(1e-6, float(fps)))
                slow = bool(dur > float(retract_sec_thr))
                events.append(
                    {
                        "arm": arm,
                        "start": int(ext_start),
                        "end": int(end),
                        "duration_sec": dur,
                        "slow": slow,
                    }
                )
                state = "idle" if a < bend_thr else "cooldown"
                ext_start = None
                ext_prev = None
                ret_prev = None
                saw_bend = False
                continue

            if a < bend_thr:
                saw_bend = True

            if saw_bend:
                ext_prev, new_ext_start = _advance_consecutive_pair(ext_prev, i, ext_ok)
                if new_ext_start is not None and ext_start is not None:
                    events.append(_missing_end_event(arm, ext_start))
                    ext_start = int(new_ext_start)
                    ext_prev = None
                    ret_prev = None
                    saw_bend = False
            continue

        if a < bend_thr:
            state = "idle"

    if state == "extended" and ext_start is not None:
        events.append(_missing_end_event(arm, ext_start))

    return events


def detect_retract_events_side(
    landmarks: np.ndarray,
    *,
    fps: float,
    vis_thr: float,
    ext_angle_thr: float,
    retract_angle_thr: float,
    ext_forward_dx: float,
    retract_sec_thr: float,
    max_window_sec: float,
    valid_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    mask = resolve_mask(landmarks, valid_mask, vis_thr)
    max_window_frames = int(max(1, round(float(max_window_sec) * float(fps))))

    thresholds = dict(
        fps=fps,
        ext_angle_thr=ext_angle_thr,
        retract_angle_thr=retract_angle_thr,
        ext_forward_dx=ext_forward_dx,
        retract_sec_thr=retract_sec_thr,
        max_window_frames=max_window_frames,
    )
    events = [
        e
        for arm in ("L", "R")
        for e in _arm_retract_events(*_side_arm_series(landmarks, mask, arm), arm, **thresholds)
    ]
    return sorted(events, key=lambda d: int(d.get("start") or 0))


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(((int(s), int(e)) for s, e in intervals), key=lambda t: t[0])
    out: list[tuple[int, int]] = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = out[-1]
        if s <= pe + 1:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def subset_by_intervals(
    landmarks: np.ndarray,
    intervals: list[tuple[int, int]],
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray | None]:
    n = int(landmarks.shape[0])
    clipped: list[tuple[int, int]] = []
    for s, e in intervals:
        s2 = max(0, int(s))
        e2 = min(n - 1, int(e))
        if e2 >= s2:
            clipped.append((s2, e2))
    clipped = merge_intervals(clipped)
    if not clipped:
        empty_mask = None if valid_mask is None else np.zeros((0, 33), dtype=bool)
        return np.zeros((0, 33, 4), dtype=np.float32), [], empty_mask
    idxs: list[int] = []
    for s, e in clipped:
        idxs.extend(list(range(int(s), int(e) + 1)))
    sel = np.asarray(idxs, dtype=np.int32)
    sub_mask = None if valid_mask is None else valid_mask[sel]
    return landmarks[sel], clipped, sub_mask


def _arm_extension_series(landmarks: np.ndarray, mask: np.ndarray, arm: str) -> np.ndarray:
    """一侧手臂逐帧的肘角；肩肘腕任一点无效的帧为 NaN。"""
    sh, el, wr = _arm_joints(arm)
    ang = np.full((landmarks.shape[0],), np.nan, dtype=np.float32)
    for i, lm in enumerate(landmarks):
        if not all_valid(mask[i], (sh, el, wr)):
            continue
        ang[i] = float(angle_deg(landmark_xy(lm, sh), landmark_xy(lm, el), landmark_xy(lm, wr)))
    return ang


def _arm_extension_events(
    ang: np.ndarray, arm: str, *, ext_angle_thr: float
) -> list[dict[str, Any]]:
    """一侧手臂的伸展状态机：相邻 2 帧有效伸直记为伸展起点，峰值与结束均落于真实有效帧。"""
    out: list[dict[str, Any]] = []
    state = "idle"
    ext_prev: int | None = None
    start_i: int | None = None
    peak_i: int | None = None
    peak_a = -1.0
    last_valid_i: int | None = None

    for i in range(int(ang.size)):
        a = float(ang[i])
        if not np.isfinite(a):
            ext_prev = None
            continue

        last_valid_i = int(i)
        ext_ok = a >= float(ext_angle_thr)
        if state == "idle":
            ext_prev, pair_start = _advance_consecutive_pair(ext_prev, i, ext_ok)
            if pair_start is not None:
                start_i = int(pair_start)
                peak_i = int(i)
                peak_a = float(a)
                state = "extended"
                ext_prev = None
            continue

        if state == "extended":
            if a >= peak_a:
                peak_a = float(a)
                peak_i = int(i)
            if a < float(ext_angle_thr) - 20.0:
                if start_i is not None and peak_i is not None:
                    out.append(
                        {"arm": arm, "start": int(start_i), "peak": int(peak_i), "end": int(i)}
                    )
                state = "idle" if a < float(ext_angle_thr) - 30.0 else "cooldown"
                ext_prev = None
                start_i = None
                peak_i = None
                peak_a = -1.0
            continue

        if a < float(ext_angle_thr) - 30.0:
            state = "idle"

    if state == "extended" and start_i is not None and peak_i is not None:
        end_i = int(last_valid_i) if last_valid_i is not None else int(peak_i)
        out.append({"arm": arm, "start": int(start_i), "peak": int(peak_i), "end": end_i})

    return out


def detect_extension_events(
    landmarks: np.ndarray,
    *,
    fps: float,
    vis_thr: float = 0.5,
    ext_angle_thr: float = 160.0,
    valid_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    mask = resolve_mask(landmarks, valid_mask, vis_thr)
    events = [
        e
        for arm in ("L", "R")
        for e in _arm_extension_events(
            _arm_extension_series(landmarks, mask, arm), arm, ext_angle_thr=ext_angle_thr
        )
    ]
    return sorted(events, key=lambda d: int(d.get("start") or 0))
