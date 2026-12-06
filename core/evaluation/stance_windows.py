"""从已找到的站姿时段中选取稳定中段，供站姿与护位参照检查使用。"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from core.evaluation.rules.feedback_config import FeedbackConfig
from core.foundation.geometry import torso_length

_GUARD_ARMS = ((11, 15, 23), (12, 16, 24))
_EXTENDED_ARM_CHAINS = ((11, 13, 15), (12, 14, 16))
_EXTENDED_PUNCH_ELBOW_COS = math.cos(math.radians(145.0))
_EXTENDED_PUNCH_HORIZ_RATIO = 0.80
_HIP_STILLNESS_RATIO = 0.08
_BODY_STILLNESS_GROUPS: tuple[tuple[tuple[int, ...], float], ...] = (
    ((13, 14), 0.10),  # 左右肘
    ((25, 26), 0.12),  # 左右膝
    ((27, 28, 29, 30, 31, 32), 0.08),  # 左右踝、脚跟与脚尖
)


def _apply_joint_stillness(
    lm: np.ndarray,
    mask: np.ndarray,
    torso_w: np.ndarray,
    edge: int,
    keep: np.ndarray,
    joints: tuple[int, ...],
    ratio_limit: float,
) -> None:
    """对在整窗内均可见的关节点施加相对躯干尺度的静止约束，遮挡点不否决可见部位。"""
    for joint in joints:
        vis = keep & sliding_window_view(mask[:, joint], edge, axis=0).all(axis=1)
        if not vis.any():
            continue
        pts_w = sliding_window_view(lm[:, joint, :2], edge, axis=0)[vis]
        t_med = np.median(torso_w[vis], axis=1)
        dev = np.max(
            np.linalg.norm(pts_w - np.median(pts_w, axis=2, keepdims=True), axis=1),
            axis=1,
        )
        # 严格按德摩根律保留窗口，避免 NaN 比较翻转语义。
        keep[vis] &= ~(dev > ratio_limit * t_med)


def _reject_extended_arms(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    edge: int,
    keep: np.ndarray,
) -> None:
    """排除任意可见手臂处于平直前伸（出拳定格）状态的窗口，保留屈肘护位与遮挡/NaN 德摩根语义。"""
    torso_f = np.asarray(torso, dtype=np.float64)
    for sh, el, wr in _EXTENDED_ARM_CHAINS:
        if not keep.any():
            break
        sh_xy = np.asarray(lm[:, sh, :2], dtype=np.float64)
        el_xy = np.asarray(lm[:, el, :2], dtype=np.float64)
        wr_xy = np.asarray(lm[:, wr, :2], dtype=np.float64)
        ba = sh_xy - el_xy
        bc = wr_xy - el_xy
        norm_ba = np.hypot(ba[:, 0], ba[:, 1])
        norm_bc = np.hypot(bc[:, 0], bc[:, 1])
        cos_el = (ba[:, 0] * bc[:, 0] + ba[:, 1] * bc[:, 1]) / (norm_ba * norm_bc)
        # 严格按德摩根律拒绝伸直前伸帧，确保 NaN/遮挡不误杀正常窗口。
        extended_frame = (
            mask[:, sh]
            & mask[:, el]
            & mask[:, wr]
            & (torso_f > 1e-4)
            & (norm_ba > 1e-4)
            & (norm_bc > 1e-4)
            & (cos_el <= _EXTENDED_PUNCH_ELBOW_COS)
            & (np.abs(wr_xy[:, 0] - sh_xy[:, 0]) >= _EXTENDED_PUNCH_HORIZ_RATIO * torso_f)
        )
        keep &= ~sliding_window_view(extended_frame, edge, axis=0).any(axis=1)


def stance_window_edge(times: np.ndarray, cfg: FeedbackConfig) -> int | None:
    """按采样间隔计算稳定站姿滑窗长度；序列过短或时间戳异常时返回 ``None``。"""
    if len(times) < max(2, cfg.min_valid * 2 + 1):
        return None
    with np.errstate(all="ignore"):
        dt = float(np.median(np.diff(times)))
    if not math.isfinite(dt) or dt <= 0:
        return None
    span = cfg.stance_window_seconds / dt
    if not math.isfinite(span) or span > len(times):
        return None
    return max(cfg.min_valid, int(math.ceil(span)))


def stable_guard_windows(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    edge: int,
    cfg: FeedbackConfig,
) -> tuple[np.ndarray, ...]:
    """长度为 ``edge`` 的滑窗中，护位链保持稳定且手已抬到护位的只读窗口（按起点升序）。"""
    n = len(lm)
    if edge <= 0 or n < edge:
        return ()
    with np.errstate(all="ignore"):
        wrists = (lm[:, [15, 16], :2] - lm[:, [11, 12], :2]) / np.maximum(
            torso[:, None, None], 1e-4
        )
        torso_w = sliding_window_view(torso, edge, axis=0)
        all_arms_ok = (torso_w > 1e-4).all(axis=1)
        if not all_arms_ok.any():
            return ()
        # 每窗至少一条完整可见的护位链。远侧遮挡不否定近侧，但可见的移动手仍否定稳定。
        any_visible = np.zeros(n - edge + 1, dtype=bool)
        any_raised = np.zeros(n - edge + 1, dtype=bool)
        for arm, (sh, wr, hip) in enumerate(_GUARD_ARMS):
            arm_mask_w = sliding_window_view(mask[:, [sh, wr, hip]], edge, axis=0)
            vis = all_arms_ok & arm_mask_w.all(axis=(1, 2))
            if not vis.any():
                continue
            any_visible |= vis
            rel_w = sliding_window_view(wrists[:, arm, :], edge, axis=0)[vis]
            hip_w = sliding_window_view(lm[:, hip, :2], edge, axis=0)[vis]
            wr_y = sliding_window_view(lm[:, wr, 1], edge, axis=0)[vis]
            sh_y = sliding_window_view(lm[:, sh, 1], edge, axis=0)[vis]
            hip_y = sliding_window_view(lm[:, hip, 1], edge, axis=0)[vis]
            t_w = torso_w[vis]
            w_dev = np.max(
                np.linalg.norm(rel_w - np.median(rel_w, axis=2, keepdims=True), axis=1),
                axis=1,
            )
            h_dev = np.max(
                np.linalg.norm(hip_w - np.median(hip_w, axis=2, keepdims=True), axis=1),
                axis=1,
            )
            t_med = np.median(t_w, axis=1)
            # 严格按德摩根律保留窗口，避免 NaN 比较翻转语义。
            arm_ok = ~(
                (w_dev > cfg.return_distance / 2)
                | (h_dev > _HIP_STILLNESS_RATIO * t_med)
                | ~(wr_y < hip_y + 0.1 * t_w).all(axis=1)
            )
            all_arms_ok[vis] &= arm_ok
            any_raised[vis] |= arm_ok & (wr_y <= sh_y + cfg.guard_wrist_height * t_w).all(axis=1)
        # 至少一只手抬到护位：直立双手下垂不算实战式（D-3，考生先直立再摆实战式）；单手掉低仍算，交给检查项判定。
        keep = all_arms_ok & any_visible & any_raised
        _reject_extended_arms(lm, mask, torso, edge, keep)
        for joints, ratio_limit in _BODY_STILLNESS_GROUPS:
            if not keep.any():
                break
            _apply_joint_stillness(lm, mask, torso_w, edge, keep, joints, ratio_limit)
    stable = []
    for start in np.flatnonzero(keep):
        ix = np.arange(int(start), int(start) + edge)
        ix.setflags(write=False)
        stable.append(ix)
    return tuple(stable)


def select_settled_window(
    candidates: Sequence[np.ndarray],
    *,
    prefer: Literal["last", "first"] = "last",
) -> np.ndarray | None:
    """从候选稳定滑窗中选出收敛后的稳定段中段，不按嘴/腕可见数拉向边缘。

    相邻候选窗按时间重叠关系聚成连续稳定段（容忍单帧抖动，不合并彼此分离的姿态段）；
    若存在明显更长的定型段，过滤偶发的极短过渡停顿，再按 ``prefer`` 取首段或末段的时间居中滑窗。
    """
    if prefer not in ("first", "last"):
        raise ValueError(f"不支持的稳定段选取方向：{prefer!r}")
    if not candidates:
        return None
    ordered = sorted(candidates, key=lambda ix: (int(ix[0]), int(ix[-1])))
    edge = max(1, len(ordered[0]))
    groups: list[list[np.ndarray]] = [[ordered[0]]]
    cur_end = int(ordered[0][-1])
    for ix in ordered[1:]:
        if int(ix[0]) <= cur_end:
            groups[-1].append(ix)
            cur_end = max(cur_end, int(ix[-1]))
        else:
            groups.append([ix])
            cur_end = int(ix[-1])
    spans = [int(group[-1][-1]) - int(group[0][0]) + 1 for group in groups]
    max_span = max(spans)
    min_substantial = min(int(math.ceil(1.5 * edge)), max(edge, int(math.ceil(0.5 * max_span))))
    substantial = [group for group, span in zip(groups, spans) if span >= min_substantial]
    pool = substantial or groups
    chosen_group = pool[0] if prefer == "first" else pool[-1]
    run = np.unique(np.concatenate(chosen_group))
    middle = float(np.median(run))
    tie = 1 if prefer == "first" else -1
    return min(
        chosen_group,
        key=lambda ix: (abs(float(np.median(ix)) - middle), tie * int(ix[0])),
    )


def zero_event_stance_windows(
    stable: Sequence[np.ndarray], *, split: bool
) -> dict[tuple[str, str], np.ndarray]:
    """在未检测到运动事件时按动作静动态分配起止实战式窗口（静态同取末段，动态分置首末段）。"""
    if not stable:
        return {}
    end = select_settled_window(stable, prefer="last")
    assert end is not None
    start = select_settled_window(stable, prefer="first") if split else end
    assert start is not None
    return {("stance", "start"): start, ("stance", "end"): end}


def settled_stance_windows(
    series: dict,
    windows: dict,
    repetitions: list[dict],
    cfg: FeedbackConfig,
    stable: Sequence[np.ndarray] | None = None,
    *,
    start_before: float | None = None,
    split_zero_event_stance: bool = True,
) -> dict:
    """按本路画面的收敛稳定段选站姿，不读取任何检查项的对错。

    动作事件已有自己的起止时间；站姿检查在对应区间内选取最终收敛稳定段的中段，
    避免落入刚进框调整或刚收手时的早期过渡窗，也不按嘴/腕可见计数把窗口拉向边缘。
    """
    times = np.asarray(series["times"], dtype=float)
    if not windows or len(times) < cfg.min_valid * 2 + 1:
        return windows
    lm, mask = series["landmarks"], series["valid_mask"]
    if stable is None:
        edge = stance_window_edge(times, cfg)
        if edge is None:
            stable = ()
        else:
            stable = stable_guard_windows(
                lm, mask, torso_length(lm, mask, "visible_side_chain"), edge, cfg
            )
    revised = dict(windows)
    start_times = [float(r["start"]) for r in repetitions if "start" in r]
    if start_before is not None and math.isfinite(start_before):
        start_times.append(float(start_before))
    end_times = [float(r["end"]) for r in repetitions if "end" in r]
    for phase in ("start", "end"):
        key = ("stance", phase)
        if key not in windows:
            continue
        if not stable:
            revised.pop(key)
            continue
        prefer: Literal["first", "last"] = "last"
        if phase == "start":
            if start_times:
                ceiling = int(np.searchsorted(times, min(start_times)))
                candidates = [ix for ix in stable if int(ix[-1]) < ceiling]
            else:
                candidates = list(stable)
                if split_zero_event_stance:
                    prefer = "first"
        else:
            if end_times:
                floor = int(np.searchsorted(times, max(end_times)))
                candidates = [ix for ix in stable if int(ix[0]) >= floor]
            elif repetitions:
                floor = int(windows[key][0])
                candidates = [ix for ix in stable if int(ix[0]) >= floor]
            else:
                candidates = list(stable)
        chosen = select_settled_window(candidates, prefer=prefer)
        if chosen is None:
            revised.pop(key)
        else:
            revised[key] = chosen
    return revised
