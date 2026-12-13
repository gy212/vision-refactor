# -*- coding: utf-8 -*-
"""动态动作的目标肢体差分核心段与多段组合相位分解（按动作目录与特征布局屏蔽双侧同步准备动作）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from core.evaluation.action_catalog import ACTION_DEFINITIONS, is_static_action, motion_segments
from core.evaluation.matching.dtw import subsequence_dtw_with_path
from core.evaluation.rule_checks import ACTION_BY_NAME
from core.evaluation.scoring.exam_clock import ViewClock, clock_tol
from core.evaluation.templates import base_action_name, canonical_feature_layout
from core.pose.layouts import FeatureLayoutSpec, get_layout, has_layout, resolve_layout_by_shape

MIN_DYNAMIC_DISP = 0.08
MIN_DYNAMIC_VEL = 0.02
DEFAULT_MERGE_GAP_SECONDS = 0.25

_ARM_PARTS = ("ELBOW", "WRIST", "PINKY", "INDEX", "THUMB")
_LEG_PARTS = ("KNEE", "ANKLE", "HEEL", "FOOT_INDEX")
_SEGMENT_CHANNEL = {
    "front_straight": "front_arm",
    "rear_straight": "rear_arm",
    "front_hook": "front_arm",
    "rear_hook": "rear_arm",
    "front_low_kick": "front_leg",
    "rear_low_kick": "rear_leg",
}
_ALL_CHANNELS = ("front_arm", "rear_arm", "front_leg", "rear_leg")
_CHANNEL_META = {
    "front_arm": ("front", _ARM_PARTS),
    "rear_arm": ("rear", _ARM_PARTS),
    "front_leg": ("front", _LEG_PARTS),
    "rear_leg": ("rear", _LEG_PARTS),
}

__all__ = [
    "DEFAULT_MERGE_GAP_SECONDS",
    "MIN_DYNAMIC_DISP",
    "MIN_DYNAMIC_VEL",
    "action_limb_channels",
    "action_motion_profile",
    "channel_joint_pairs",
    "detect_view_motion_bursts",
    "envelope_seconds",
    "envelope_span",
    "extract_channel_core",
    "is_known_static_action",
    "limb_motion_profile",
    "matched_active_span",
    "matched_segment_spans",
    "resolve_action_id",
    "slice_has_action_motion",
    "template_active_core",
    "template_segment_cores",
    "whole_body_motion_profile",
]


def resolve_action_id(action: str | None) -> str | None:
    """将规则目录 ID 或模板名（含视角后缀）解析为标准动作目录键；未知动作返回 None。"""
    if not action:
        return None
    if action in ACTION_DEFINITIONS:
        return action
    base = base_action_name(action)
    if base in ACTION_DEFINITIONS:
        return base
    return ACTION_BY_NAME.get(base)


def is_known_static_action(action: str | None) -> bool:
    """判断动作标识（规则目录 ID 或模板名）是否为静态定型动作（如实战式）。"""
    act_id = resolve_action_id(action)
    return bool(act_id is not None and is_static_action(act_id))


def action_limb_channels(action: str | None) -> tuple[tuple[str, str], ...] | None:
    """返回已知动作各主要发力段的 ``(segment, channel)``；静态动作返回空元组，未知动作返回 None。"""
    act_id = resolve_action_id(action)
    if act_id is None:
        return None
    if is_static_action(act_id):
        return ()
    return tuple(
        (seg, _SEGMENT_CHANNEL[seg]) for seg in motion_segments(act_id) if seg in _SEGMENT_CHANNEL
    )


def _resolve_layout_spec(
    layout: str | None, frame_shape: tuple[int, ...]
) -> FeatureLayoutSpec | None:
    if layout:
        canon = canonical_feature_layout(layout)
        if has_layout(canon):
            spec = get_layout(canon)
            if tuple(spec.shape) == tuple(int(x) for x in frame_shape):
                return spec
    return resolve_layout_by_shape(frame_shape)


def channel_joint_pairs(
    channel: str,
    stance: str,
    layout: str | None,
    frame_shape: tuple[int, ...],
) -> tuple[list[int], list[int]] | None:
    """按模板原生架势与特征布局解析目标发力肢体及其对侧同名关节下标对。"""
    meta = _CHANNEL_META.get(channel)
    if meta is None:
        return None
    spec = _resolve_layout_spec(layout, frame_shape)
    if spec is None:
        return None
    role, parts = meta
    is_left = (stance != "right") if role == "front" else (stance == "right")
    t_prefix, o_prefix = ("L_", "R_") if is_left else ("R_", "L_")
    by_name = {name: i for i, name in enumerate(spec.joint_names)}
    t_idx: list[int] = []
    o_idx: list[int] = []
    for part in parts:
        ti, oi = by_name.get(f"{t_prefix}{part}"), by_name.get(f"{o_prefix}{part}")
        if ti is not None and oi is not None:
            t_idx.append(ti)
            o_idx.append(oi)
    return (t_idx, o_idx) if t_idx else None


def _pool_step_velocity(step: np.ndarray, n: int, valid_step: np.ndarray | None) -> np.ndarray:
    if valid_step is not None:
        step = np.where(valid_step, step, 0.0)
    vel = np.zeros(n, dtype=np.float64)
    vel[:-1] = np.maximum(vel[:-1], step)
    vel[1:] = np.maximum(vel[1:], step)
    return vel


def whole_body_motion_profile(
    sub: np.ndarray, *, valid_step: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """全关节相对静息护位位移 ``d_rest`` 与局部帧速 ``vel``（仅在未知双侧动作或无布局映射时回退使用）。"""
    step = np.linalg.norm(np.diff(sub, axis=0), axis=(1, 2))
    vel = _pool_step_velocity(step, len(sub), valid_step)
    quiet_n = max(1, len(sub) // 4)
    rest_pose = np.median(sub[np.argsort(vel)[:quiet_n]], axis=0)
    d_rest = np.linalg.norm(sub - rest_pose, axis=(1, 2))
    return d_rest, vel


def _asym_norm(t_vec: np.ndarray, o_vec: np.ndarray, *, mirror_x: bool) -> np.ndarray:
    n_t = np.linalg.norm(t_vec, axis=(1, 2))
    out = np.minimum(n_t, np.linalg.norm(t_vec - o_vec, axis=(1, 2)))
    if mirror_x:
        o_mx = o_vec.copy()
        o_mx[:, :, 0] = -o_mx[:, :, 0]
        out = np.minimum(out, np.linalg.norm(t_vec - o_mx, axis=(1, 2)))
    return np.where(out >= 0.35 * n_t, out, 0.0)


def limb_motion_profile(
    sub: np.ndarray,
    t_idx: Sequence[int],
    o_idx: Sequence[int],
    *,
    view: str | None = None,
    valid_step: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """计算目标发力肢体的差分位移与差分速度，剔除双侧平行起伏及正面左右镜像收展准备动作。"""
    mirror_x = view == "front"
    vt = np.diff(sub[:, t_idx, :], axis=0)
    vo = np.diff(sub[:, o_idx, :], axis=0)
    step_asym = _asym_norm(vt, vo, mirror_x=mirror_x)
    vel_asym = _pool_step_velocity(step_asym, len(sub), valid_step)

    body_step = np.linalg.norm(np.diff(sub, axis=0), axis=(1, 2))
    body_vel = _pool_step_velocity(body_step, len(sub), valid_step)
    quiet_n = max(1, len(sub) // 4)
    quiet_idx = np.lexsort((vel_asym, body_vel))[:quiet_n]
    rest_pose = np.median(sub[quiet_idx], axis=0)

    dt = sub[:, t_idx, :] - rest_pose[t_idx, :]
    do = sub[:, o_idx, :] - rest_pose[o_idx, :]
    d_asym = _asym_norm(dt, do, mirror_x=mirror_x)
    return d_asym, vel_asym


def action_motion_profile(
    sub: np.ndarray,
    *,
    channels: Sequence[str] | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
    valid_step: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """聚合动作全部目标发力通道的差分运动轮廓；无已知通道或布局未登记时回退全关节轮廓。"""
    if not channels or "_whole" in channels:
        return whole_body_motion_profile(sub, valid_step=valid_step)
    frame_shape = tuple(int(x) for x in sub.shape[1:])
    d_agg: np.ndarray | None = None
    v_agg: np.ndarray | None = None
    for ch in dict.fromkeys(channels):
        pairs = channel_joint_pairs(ch, stance, layout, frame_shape)
        if pairs is None:
            continue
        d_c, v_c = limb_motion_profile(sub, pairs[0], pairs[1], view=view, valid_step=valid_step)
        d_agg = d_c if d_agg is None else np.maximum(d_agg, d_c)
        v_agg = v_c if v_agg is None else np.maximum(v_agg, v_c)
    if d_agg is None or v_agg is None:
        return whole_body_motion_profile(sub, valid_step=valid_step)
    return d_agg, v_agg


def _is_edge_settle_run(s: int, e: int, n: int, d_rest: np.ndarray) -> bool:
    seg_max = float(d_rest[s : e + 1].max())
    if seg_max <= 0.0:
        return False
    if s == 0 and e < n - 1:
        return float(d_rest[s]) >= 0.7 * seg_max and float(d_rest[e]) < 0.5 * float(d_rest[s])
    if e == n - 1 and s > 0:
        return float(d_rest[e]) >= 0.7 * seg_max and float(d_rest[s]) < 0.5 * float(d_rest[e])
    return False


def _select_primary_runs(
    runs: list[tuple[int, int]],
    n: int,
    d_rest: np.ndarray,
    vel: np.ndarray,
    fps: float,
    *,
    allow_multi_run: bool,
) -> list[tuple[int, int]]:
    if len(runs) <= 1:
        return runs
    non_edge = [r for r in runs if not _is_edge_settle_run(r[0], r[1], n, d_rest)]
    if non_edge:
        runs = non_edge
    if len(runs) <= 1:
        return runs
    energies = [float(d_rest[s : e + 1].sum() + 2.0 * vel[s : e + 1].sum()) for s, e in runs]
    best_i = int(np.argmax(energies))
    if not allow_multi_run:
        return [runs[best_i]]
    max_en = energies[best_i]
    max_combo_gap = int(round(0.60 * fps))
    kept = {best_i}
    changed = True
    while changed:
        changed = False
        k_lo = min(runs[i][0] for i in kept)
        k_hi = max(runs[i][1] for i in kept)
        for i, (s, e) in enumerate(runs):
            if i in kept or energies[i] < 0.35 * max_en:
                continue
            if (s >= k_hi and s - k_hi <= max_combo_gap) or (
                e <= k_lo and k_lo - e <= max_combo_gap
            ):
                kept.add(i)
                changed = True
    return [runs[i] for i in sorted(kept)]


def extract_channel_core(
    d_rest: np.ndarray,
    vel: np.ndarray,
    *,
    fps: float = 30.0,
    allow_multi_run: bool = False,
) -> tuple[int, int, int] | None:
    """从单通道运动轮廓中提取主发力区间 ``(lo, hi, max_internal_gap_frames)``，过滤起手回位。"""
    d_max, v_max = float(d_rest.max()), float(vel.max())
    if d_max < MIN_DYNAMIC_DISP and v_max < MIN_DYNAMIC_VEL:
        return None
    thr_d = max(0.05, 0.20 * d_max)
    thr_v = max(0.01, 0.15 * v_max)
    active = np.flatnonzero((d_rest >= thr_d) | (vel >= thr_v))
    if len(active) == 0:
        return None
    safe_fps = max(float(fps), 1.0)
    gap_f = max(3, int(round(0.25 * safe_fps)))
    runs: list[tuple[int, int]] = []
    rs = prev = int(active[0])
    for cur in active[1:]:
        ci = int(cur)
        if ci - prev <= gap_f:
            prev = ci
        else:
            runs.append((rs, prev))
            rs = prev = ci
    runs.append((rs, prev))
    runs = _select_primary_runs(
        runs, len(d_rest), d_rest, vel, safe_fps, allow_multi_run=allow_multi_run
    )
    lo, hi = runs[0][0], runs[-1][1]
    in_core = active[(active >= lo) & (active <= hi)]
    gaps = np.diff(in_core) - 1
    max_gap = int(gaps.max()) if len(gaps) > 0 else 0
    return lo, hi, max_gap


def template_segment_cores(
    features: np.ndarray,
    *,
    action: str | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
    fps: float = 30.0,
) -> tuple[dict[str, tuple[int, int]], dict[str, str], float]:
    """按动作目录与目标肢体分解模板各发力段核心帧区间，返回 ``(seg_cores, seg_channels, max_gap_s)``。"""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 3 or len(arr) < 4:
        return {}, {}, 0.0
    safe_fps = max(float(fps), 1.0)
    spec = action_limb_channels(action)
    if spec == ():
        return {}, {}, 0.0

    frame_shape = tuple(int(x) for x in arr.shape[1:])
    probes = spec if spec is not None else tuple((ch, ch) for ch in _ALL_CHANNELS)
    seg_cores: dict[str, tuple[int, int]] = {}
    seg_channels: dict[str, str] = {}
    internal_gaps: list[int] = []
    resolved_any = False

    for seg, ch in probes:
        pairs = channel_joint_pairs(ch, stance, layout, frame_shape)
        if pairs is None:
            continue
        resolved_any = True
        d_asym, vel_asym = limb_motion_profile(arr, pairs[0], pairs[1], view=view)
        core = extract_channel_core(d_asym, vel_asym, fps=safe_fps, allow_multi_run=False)
        if core is not None:
            seg_cores[seg] = (core[0], core[1])
            seg_channels[seg] = ch
            internal_gaps.append(core[2])

    # 未知动作且四肢差分全静止（或非标准布局未解析）时回退全关节轮廓；已知发力动作不因双侧准备动作误判为发力
    if not seg_cores and (spec is None or not resolved_any):
        d_rest, vel = whole_body_motion_profile(arr)
        core = extract_channel_core(d_rest, vel, fps=safe_fps, allow_multi_run=True)
        if core is not None:
            seg_cores["_whole"] = (core[0], core[1])
            seg_channels["_whole"] = "_whole"
            internal_gaps.append(core[2])

    ordered = sorted(seg_cores.values())
    for prev_sp, next_sp in zip(ordered, ordered[1:]):
        if next_sp[0] > prev_sp[1]:
            internal_gaps.append(next_sp[0] - prev_sp[1])
    max_gap_s = (max(internal_gaps) / safe_fps) if internal_gaps else 0.0
    return seg_cores, seg_channels, max_gap_s


def template_active_core(
    features: np.ndarray,
    *,
    action: str | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
    fps: float = 30.0,
) -> tuple[int, int, int] | None:
    """识别模板主要发力核心包络区间 ``(lo, hi, max_internal_gap_frames)``。"""
    seg_cores, _, max_gap_s = template_segment_cores(
        features, action=action, stance=stance, layout=layout, view=view, fps=fps
    )
    if not seg_cores:
        return None
    lo = min(sp[0] for sp in seg_cores.values())
    hi = max(sp[1] for sp in seg_cores.values())
    return lo, hi, int(round(max_gap_s * max(float(fps), 1.0)))


def slice_has_action_motion(
    seq_feats: np.ndarray,
    start_frame: int,
    end_frame: int,
    *,
    channel: str | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
) -> bool:
    """判断给定特征切片内是否存在对应目标肢体的真实动态发力（过滤双侧同步准备动作）。"""
    if len(seq_feats) < 2:
        return False
    lo = max(0, min(len(seq_feats) - 1, int(start_frame)))
    hi = max(lo, min(len(seq_feats) - 1, int(end_frame)))
    if hi <= lo:
        return False
    sub = np.asarray(seq_feats[lo : hi + 1], dtype=np.float32)
    if channel and channel != "_whole":
        pairs = channel_joint_pairs(channel, stance, layout, tuple(int(x) for x in sub.shape[1:]))
        if pairs is not None:
            d_asym, vel_asym = limb_motion_profile(sub, pairs[0], pairs[1], view=view)
            return (
                float(d_asym.max()) >= MIN_DYNAMIC_DISP or float(vel_asym.max()) >= MIN_DYNAMIC_VEL
            )
    d0 = np.linalg.norm(sub - sub[0], axis=(1, 2))
    step = np.linalg.norm(np.diff(sub, axis=0), axis=(1, 2))
    return float(d0.max()) >= MIN_DYNAMIC_DISP or float(step.max()) >= MIN_DYNAMIC_VEL


def envelope_span(spans: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """计算整数帧区间的最小包络 ``(min_start, max_end)``。"""
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


def envelope_seconds(spans: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """计算物理秒区间的最小包络 ``(min_start, max_end)``。"""
    if not spans:
        return None
    return min(s for s, _ in spans), max(e for _, e in spans)


def matched_segment_spans(
    tpl_feats: np.ndarray,
    seq_feats: np.ndarray,
    start_frame: int,
    end_frame: int,
    seg_cores: Mapping[str, tuple[int, int]],
) -> dict[str, tuple[int, int]]:
    """一次 ``subsequence_dtw_with_path`` 回溯模板全部发力段实际映射到的学生帧区间。"""
    if len(seq_feats) == 0 or not seg_cores:
        return {}
    lo = max(0, min(len(seq_feats) - 1, int(start_frame)))
    hi = max(lo, min(len(seq_feats) - 1, int(end_frame)))
    _, _, _, path = subsequence_dtw_with_path(tpl_feats, seq_feats[lo : hi + 1])
    out: dict[str, tuple[int, int]] = {}
    for seg, (q_lo, q_hi) in seg_cores.items():
        mapped = [lo + s_j for q_i, s_j in path if q_lo <= q_i <= q_hi]
        out[seg] = (min(mapped), max(mapped)) if mapped else (lo, hi)
    return out


def matched_active_span(
    tpl_feats: np.ndarray,
    seq_feats: np.ndarray,
    start_frame: int,
    end_frame: int,
    core_bounds: tuple[int, int],
) -> tuple[int, int] | None:
    """复用 ``subsequence_dtw_with_path`` 回溯模板动态核心段实际映射到的学生帧区间。"""
    return matched_segment_spans(
        tpl_feats, seq_feats, start_frame, end_frame, {"_": core_bounds}
    ).get("_")


def detect_view_motion_bursts(
    seq_feats: np.ndarray,
    clock: ViewClock,
    *,
    bounds_frames: tuple[int, int] | None = None,
    merge_gap_s: float = DEFAULT_MERGE_GAP_SECONDS,
    channels: Sequence[str] | None = None,
    stance: str = "left",
    layout: str | None = None,
    view: str | None = None,
) -> list[tuple[float, float]]:
    """在单机位已检出帧上识别目标肢体离开护位的独立运动簇（物理秒区间），不跨未检出空洞合并。"""
    n = len(seq_feats)
    if n < 4 or clock.times is None or len(clock.times) != n:
        return []
    idx = np.arange(n, dtype=np.int64)
    if bounds_frames is not None:
        idx = idx[(idx >= bounds_frames[0]) & (idx <= bounds_frames[1])]
    if clock.decoded is not None:
        idx = idx[clock.decoded[idx]]
    if clock.detected is not None:
        idx = idx[clock.detected[idx]]
    if len(idx) < 4:
        return []

    sub = np.asarray(seq_feats[idx], dtype=np.float32)
    times = clock.times[idx]
    dt_lim = 2.5 / clock.fps + clock_tol(clock, clock)
    d_rest, vel = action_motion_profile(
        sub,
        channels=channels,
        stance=stance,
        layout=layout,
        view=view,
        valid_step=(np.diff(times) <= dt_lim),
    )
    d_max, v_max = float(d_rest.max()), float(vel.max())
    if d_max < MIN_DYNAMIC_DISP and v_max < MIN_DYNAMIC_VEL:
        return []
    thr_d = max(0.05, 0.25 * d_max)
    thr_v = max(0.01, 0.20 * v_max)
    active = np.flatnonzero((d_rest >= thr_d) | (vel >= thr_v))
    if len(active) == 0:
        return []

    raw_spans: list[tuple[float, float]] = []
    run_s = int(active[0])
    prev = run_s
    for cur in active[1:]:
        cur_i = int(cur)
        if cur_i == prev + 1 and float(times[cur_i] - times[prev]) <= dt_lim:
            prev = cur_i
            continue
        raw_spans.append((float(times[run_s]), float(times[prev])))
        run_s = prev = cur_i
    raw_spans.append((float(times[run_s]), float(times[prev])))

    merged: list[tuple[float, float]] = [raw_spans[0]]
    for s_t, e_t in raw_spans[1:]:
        p_s, p_e = merged[-1]
        if s_t - p_e <= merge_gap_s:
            merged[-1] = (p_s, max(p_e, e_t))
        else:
            merged.append((s_t, e_t))
    return merged
