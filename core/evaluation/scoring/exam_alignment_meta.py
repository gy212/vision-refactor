# -*- coding: utf-8 -*-
"""双摄同次对齐结果值对象、时段上下文与冲突说明格式化，供单动作与双池对齐共用。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluation.action_catalog import ACTIONS
from core.evaluation.phase_alignment import TIME_BOUNDARY_TOLERANCE_SECONDS
from core.evaluation.scoring.exam_config import unit_score_to_percent
from core.evaluation.scoring.exam_clock import (
    MIN_DETECTED_RATIO,
    MS_QUANTIZATION_SECONDS,
    ViewClock,
    clock_time_bounds,
    clock_tol,
    match_bounds,
    match_is_available,
    project_seconds_to_view,
    resolve_view_clock,
    span_to_seconds,
    spans_agree,
)
from core.evaluation.templates import base_action_name


@dataclass(frozen=True)
class ActionInstance:
    """双机位统一物理时间轴上的单个候选动作实例（整轮窗口 + 核心动作段）。"""

    window_s: tuple[float, float]
    active_s: tuple[float, float]
    source: str


@dataclass(frozen=True)
class SimultaneousCoverage:
    """双机位在同一物理时段内的同步时间覆盖与同时人体检出核对结论。"""

    covered: bool
    front_window: tuple[int, int] | None
    side_window: tuple[int, int] | None
    joint_detected_ratio: float
    reason: str = ""


@dataclass(frozen=True)
class DualAlignmentResult:
    """单个动作的双面同次对齐结果：最终双面匹配、同次双面均分及可追溯元数据。"""

    front_match: Any
    side_match: Any
    dual_score: float | None
    same_instance: bool
    conflict: bool
    conflict_reason: str
    metadata: dict[str, Any]
    preserve_front: bool = False
    preserve_side: bool = False


@dataclass(frozen=True)
class PairContext:
    """双面单动作对齐的时钟与独立匹配快照，供结果封装与冲突文案共用。"""

    front_clock: ViewClock
    side_clock: ViewClock
    ind_front: Any
    ind_side: Any
    ind_f_sec: tuple[float, float]
    ind_s_sec: tuple[float, float]
    order_meta: Mapping[str, Any] | None = None
    f_active_sec: tuple[float, float] | None = None
    s_active_sec: tuple[float, float] | None = None


def round_span(span: tuple[float, float]) -> list[float]:
    """将秒区间四舍五入为 4 位小数列表，供结构化元数据序列化。"""
    return [round(float(span[0]), 4), round(float(span[1]), 4)]


def build_pair_context(
    front_clock: ViewClock,
    side_clock: ViewClock,
    ind_front: Any,
    ind_side: Any,
    *,
    order_meta: Mapping[str, Any] | None = None,
    f_active_sec: tuple[float, float] | None = None,
    s_active_sec: tuple[float, float] | None = None,
) -> PairContext:
    """构造 ``PairContext``，统一换算独立匹配的物理秒区间。"""
    return PairContext(
        front_clock=front_clock,
        side_clock=side_clock,
        ind_front=ind_front,
        ind_side=ind_side,
        ind_f_sec=span_to_seconds(front_clock, *match_bounds(ind_front)[:2]),
        ind_s_sec=span_to_seconds(side_clock, *match_bounds(ind_side)[:2]),
        order_meta=order_meta,
        f_active_sec=f_active_sec,
        s_active_sec=s_active_sec,
    )


def _format_action_order(order: Sequence[str]) -> str:
    return "→".join(ACTIONS.get(act, act) for act in order)


def _view_entry(
    match: Any,
    ind_match: Any,
    clock: ViewClock,
    active_sec: tuple[float, float] | None = None,
) -> dict[str, Any]:
    s_f, e_f, score = match_bounds(match)
    is_f, ie_f, ind_score = match_bounds(ind_match)
    entry: dict[str, Any] = {
        "segment": [int(s_f), int(e_f)],
        "seconds": round_span(span_to_seconds(clock, s_f, e_f)),
        "score": float(score) if match_is_available(match) else None,
        "independent_segment": [int(is_f), int(ie_f)],
        "independent_seconds": round_span(span_to_seconds(clock, is_f, ie_f)),
        "independent_score": float(ind_score) if match_is_available(ind_match) else None,
    }
    if active_sec is not None:
        entry["independent_active_seconds"] = round_span(active_sec)
    return entry


def _conflict_span_summary(ctx: PairContext) -> tuple[str, str]:
    raw_desc = (
        f"正面 {ctx.ind_f_sec[0]:.2f}–{ctx.ind_f_sec[1]:.2f} 秒，"
        f"侧面 {ctx.ind_s_sec[0]:.2f}–{ctx.ind_s_sec[1]:.2f} 秒"
    )
    if ctx.f_active_sec is not None and ctx.s_active_sec is not None:
        tol = clock_tol(ctx.front_clock, ctx.side_clock)
        if not spans_agree(ctx.f_active_sec, ctx.s_active_sec, tol=tol) and spans_agree(
            ctx.ind_f_sec, ctx.ind_s_sec, tol=tol
        ):
            phase_desc = (
                f"正面动作核心 {ctx.f_active_sec[0]:.2f}–{ctx.f_active_sec[1]:.2f} 秒，"
                f"侧面动作核心 {ctx.s_active_sec[0]:.2f}–{ctx.s_active_sec[1]:.2f} 秒；"
                f"原始匹配区间{raw_desc}"
            )
            return "正侧独立最佳匹配动作阶段不相交", phase_desc
    return "正侧独立最佳匹配区间不相交", raw_desc


def build_conflict_reason(
    ctx: PairContext,
    *,
    anchor_view: str | None,
    interval_s: tuple[float, float] | None,
    ind_disagreed: bool,
    rejected: Sequence[Mapping[str, Any]],
    unresolved_cause: str = "",
) -> str:
    """生成带双侧实际物理时段与冲突原因的可读中文说明。"""
    prefix = ""
    if ctx.order_meta and ctx.order_meta.get("order_conflict"):
        f_ord = _format_action_order(ctx.order_meta.get("independent_front_order", ()))
        s_ord = _format_action_order(ctx.order_meta.get("independent_side_order", ()))
        u_ord = _format_action_order(ctx.order_meta.get("unified_order", ()))
        prefix = f"正侧多动作时间顺序冲突（正面：{f_ord}；侧面：{s_ord}），已统一顺序为{u_ord}"
    head = f"{prefix}；" if prefix else ""
    label, span_desc = _conflict_span_summary(ctx)
    if unresolved_cause:
        if not ind_disagreed:
            return f"{head}正侧匹配区间（{span_desc}）{unresolved_cause}"
        return f"{head}{label}（{span_desc}），{unresolved_cause}"
    if not ind_disagreed:
        return prefix
    view_label = {"front": "正面", "side": "侧面", "shared_overlap": "双机位共同覆盖"}.get(
        anchor_view or "", "同次"
    )
    rej_parts = [str(r["reason"]) for r in rejected if r.get("reason")]
    rej_note = f"（{'；'.join(rej_parts)}）" if rej_parts else ""
    span_txt = (
        f"{interval_s[0]:.2f}–{interval_s[1]:.2f} 秒" if interval_s is not None else "同一物理区间"
    )
    return (
        f"{head}{label}（{span_desc}）{rej_note}，已按{view_label}区间 {span_txt} 对齐至同一次动作"
    )


def pack_alignment_result(
    ctx: PairContext,
    front_match: Any,
    side_match: Any,
    *,
    status: str,
    same_instance: bool,
    conflict: bool,
    conflict_reason: str,
    anchor_view: str | None,
    interval_s: tuple[float, float] | None,
    dual_score: float | None,
    rejected: Sequence[dict[str, Any]] = (),
    extra_meta: Mapping[str, Any] | None = None,
    preserve_front: bool = False,
    preserve_side: bool = False,
) -> DualAlignmentResult:
    """将双面匹配、冲突说明与可追溯元数据打包为 ``DualAlignmentResult``。"""
    meta: dict[str, Any] = {
        "status": status,
        "same_instance": same_instance,
        "conflict": conflict,
        "conflict_reason": conflict_reason,
        "anchor_view": anchor_view,
        "interval_seconds": None if interval_s is None else round_span(interval_s),
        "front": _view_entry(front_match, ctx.ind_front, ctx.front_clock, ctx.f_active_sec),
        "side": _view_entry(side_match, ctx.ind_side, ctx.side_clock, ctx.s_active_sec),
    }
    if ctx.order_meta and ctx.order_meta.get("order_conflict"):
        meta["order_conflict"] = True
        meta["independent_front_order"] = list(ctx.order_meta.get("independent_front_order", ()))
        meta["independent_side_order"] = list(ctx.order_meta.get("independent_side_order", ()))
        meta["unified_order"] = list(ctx.order_meta.get("unified_order", ()))
    if rejected:
        meta["rejected_candidates"] = list(rejected)
    if extra_meta:
        meta.update(extra_meta)
    return DualAlignmentResult(
        front_match=front_match,
        side_match=side_match,
        dual_score=None if dual_score is None else float(dual_score),
        same_instance=same_instance,
        conflict=conflict,
        conflict_reason=conflict_reason,
        metadata=meta,
        preserve_front=preserve_front,
        preserve_side=preserve_side,
    )


def _decoded_samples_in_span(
    clock: ViewClock,
    start_s: float,
    end_s: float,
    bounds_frames: tuple[int, int] | None,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    assert clock.times is not None
    idx = np.flatnonzero((clock.times >= start_s - tol) & (clock.times <= end_s + tol))
    if bounds_frames is not None:
        idx = idx[(idx >= bounds_frames[0]) & (idx <= bounds_frames[1])]
    if clock.decoded is not None:
        idx = idx[clock.decoded[idx]]
    det = np.ones(len(idx), dtype=bool) if clock.detected is None else clock.detected[idx]
    return clock.times[idx], det


def _one_way_joint_detected(
    src_clock: ViewClock,
    dst_clock: ViewClock,
    start_s: float,
    end_s: float,
    *,
    src_bounds: tuple[int, int] | None,
    dst_bounds: tuple[int, int] | None,
    tol: float,
) -> tuple[float, int, int]:
    t_src, det_src = _decoded_samples_in_span(src_clock, start_s, end_s, src_bounds, tol)
    half_dst = 0.5 / dst_clock.fps + tol
    t_dst, det_dst = _decoded_samples_in_span(
        dst_clock, start_s - half_dst, end_s + half_dst, dst_bounds, tol
    )
    if len(t_src) == 0 or len(t_dst) == 0:
        return 0.0, 0, len(t_src)
    pos = np.searchsorted(t_dst, t_src, side="left")
    right_i = np.minimum(pos, len(t_dst) - 1)
    left_i = np.maximum(pos - 1, 0)
    use_left = np.abs(t_src - t_dst[left_i]) <= np.abs(t_dst[right_i] - t_src)
    nearest = np.where(use_left, left_i, right_i)
    near_ok = np.abs(t_src - t_dst[nearest]) <= half_dst
    both = det_src & near_ok & det_dst[nearest]
    return float(both.mean()), int(both.sum()), len(t_src)


def check_simultaneous_coverage(
    front_clock: ViewClock,
    side_clock: ViewClock,
    start_s: float,
    end_s: float,
    *,
    front_bounds: tuple[int, int] | None = None,
    side_bounds: tuple[int, int] | None = None,
) -> SimultaneousCoverage:
    """核对正侧在 ``[start_s, end_s]`` 内的同步时间覆盖与同时人体检出（排除互补遮挡）。"""
    f_proj = project_seconds_to_view(
        start_s,
        end_s,
        front_clock,
        src_from_ms=side_clock.from_ms,
        bounds_frames=front_bounds,
        view_label="正面",
    )
    s_proj = project_seconds_to_view(
        start_s,
        end_s,
        side_clock,
        src_from_ms=front_clock.from_ms,
        bounds_frames=side_bounds,
        view_label="侧面",
    )
    if not f_proj.covered or f_proj.frame_window is None:
        return SimultaneousCoverage(
            False, f_proj.frame_window, s_proj.frame_window, 0.0, f_proj.reason
        )
    if not s_proj.covered or s_proj.frame_window is None:
        return SimultaneousCoverage(
            False, f_proj.frame_window, s_proj.frame_window, 0.0, s_proj.reason
        )
    joint_ratio = 1.0
    if (
        front_clock.times is not None
        and side_clock.times is not None
        and (front_clock.detected is not None or side_clock.detected is not None)
    ):
        tol = clock_tol(front_clock, side_clock)
        r_f, cnt_f, n_f = _one_way_joint_detected(
            front_clock,
            side_clock,
            start_s,
            end_s,
            src_bounds=front_bounds,
            dst_bounds=side_bounds,
            tol=tol,
        )
        r_s, cnt_s, n_s = _one_way_joint_detected(
            side_clock,
            front_clock,
            start_s,
            end_s,
            src_bounds=side_bounds,
            dst_bounds=front_bounds,
            tol=tol,
        )
        joint_ratio = min(r_f, r_s)
        min_needed = min(2, n_f, n_s)
        if joint_ratio < MIN_DETECTED_RATIO - TIME_BOUNDARY_TOLERANCE_SECONDS or (
            min_needed > 0 and min(cnt_f, cnt_s) < min_needed
        ):
            msg = f"双机位在 {start_s:.2f}–{end_s:.2f} 秒缺少同时有效人体检出（共同检出率 {joint_ratio * 100:.0f}%）"
            return SimultaneousCoverage(
                False, f_proj.frame_window, s_proj.frame_window, joint_ratio, msg
            )
    return SimultaneousCoverage(True, f_proj.frame_window, s_proj.frame_window, joint_ratio)


def detail_effective_score(detail: Mapping[str, Any]) -> float | None:
    """读取明细有效分：存在未消解冲突或覆盖不足时返回 None，部分覆盖逐次动作优先用 ``paired_dual_score``。"""
    if detail.get("available") is False:
        return None
    align = detail.get("dual_alignment")
    if isinstance(align, Mapping):
        if align.get("same_instance") is False:
            return None
        paired = align.get("paired_dual_score")
        if paired is not None:
            return float(paired)
    raw = detail.get("score")
    return None if raw is None else float(raw)


def summarize_pool_combined(
    action_scores: Sequence[Mapping[str, Any]],
) -> tuple[float | None, int | None]:
    """汇总双池有效动作均分与百分制分；全为未对齐冲突或覆盖不足时返回 ``(None, None)``。"""
    all_scores = [s for d in action_scores if (s := detail_effective_score(d)) is not None]
    if all_scores:
        combined = float(sum(all_scores) / len(all_scores))
        return combined, unit_score_to_percent(combined)
    if action_scores:
        return None, None
    return 0.0, 0


def project_instance_windows(
    inst: ActionInstance,
    front_clock: ViewClock,
    side_clock: ViewClock,
    *,
    front_bounds: tuple[int, int] | None,
    side_bounds: tuple[int, int] | None,
    anchor_span_s: tuple[float, float] | None = None,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[float, float], str]:
    """核对动作实例核心段的同时有效覆盖并把单轮边界投影至正/侧帧窗口。"""
    active_cov = check_simultaneous_coverage(
        front_clock,
        side_clock,
        inst.active_s[0],
        inst.active_s[1],
        front_bounds=front_bounds,
        side_bounds=side_bounds,
    )
    if not active_cov.covered:
        return None, None, inst.active_s, active_cov.reason
    f_tb = clock_time_bounds(front_clock, front_bounds)
    s_tb = clock_time_bounds(side_clock, side_bounds)
    tol = clock_tol(front_clock, side_clock)
    eval_s, eval_e = inst.window_s
    if (
        anchor_span_s is not None
        and anchor_span_s[0] >= inst.window_s[0] - tol
        and anchor_span_s[1] <= inst.window_s[1] + tol
        and anchor_span_s[0] <= inst.active_s[0] + tol
        and anchor_span_s[1] >= inst.active_s[1] - tol
    ):
        eval_s, eval_e = anchor_span_s
    if f_tb is not None and s_tb is not None:
        eval_s = max(eval_s, f_tb[0], s_tb[0])
        eval_e = min(eval_e, f_tb[1], s_tb[1])
    if eval_e < eval_s:
        eval_s, eval_e = inst.active_s
    f_proj = project_seconds_to_view(
        eval_s, eval_e, front_clock, src_from_ms=side_clock.from_ms, bounds_frames=front_bounds
    )
    s_proj = project_seconds_to_view(
        eval_s, eval_e, side_clock, src_from_ms=front_clock.from_ms, bounds_frames=side_bounds
    )
    f_win = f_proj.frame_window or active_cov.front_window
    s_win = s_proj.frame_window or active_cov.side_window
    if f_win is None or s_win is None:
        err = f"双机位在 {inst.active_s[0]:.2f}–{inst.active_s[1]:.2f} 秒动作实例窗口内帧数不足"
        return None, None, inst.active_s, err
    return f_win, s_win, (eval_s, eval_e), ""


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
            prev_f = front_detail.get("score")
            changed_f = (
                prev_f is None
                or int(front_detail["start"]) != f_s
                or int(front_detail["end"]) != f_e
                or not math.isclose(float(prev_f), f_sc, rel_tol=0.0, abs_tol=1e-12)
            )
            front_detail["start"], front_detail["end"] = f_s, f_e
            front_detail["score"] = front_detail["dtw_score"] = f_sc
            front_detail["available"] = True
        if not result.preserve_side:
            prev_s = side_detail.get("score")
            changed_s = (
                prev_s is None
                or int(side_detail["start"]) != s_s
                or int(side_detail["end"]) != s_e
                or not math.isclose(float(prev_s), s_sc, rel_tol=0.0, abs_tol=1e-12)
            )
            side_detail["start"], side_detail["end"] = s_s, s_e
            side_detail["score"] = side_detail["dtw_score"] = s_sc
            side_detail["available"] = True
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


def shift_reps_to_clock(
    reps: list[tuple[float, float]], raw: Any, video: Path | None
) -> list[tuple[float, float]]:
    """把局部逐次时间区间平移到机位真实原始时钟（含非零 ``t_ms`` 起点），供跨视角投影复用。"""
    if not reps:
        return []
    clock = resolve_view_clock(raw, video)
    if not clock.from_ms or clock.times is None or len(clock.times) == 0:
        return list(reps)
    offset = float(clock.times[0])
    return [(s + offset, e + offset) for s, e in reps]


def rep_windows_for_clock(
    reps: Sequence[tuple[float, float]],
    clock: ViewClock,
    *,
    margin_s: float,
) -> list[tuple[int, int]] | None:
    """按机位真实时钟 ``t_ms`` 把物理秒逐次窗投影为本地帧区间；无原始时间戳时返回 None 由调用方走帧率换算。"""
    if not reps or not clock.from_ms or clock.times is None or len(clock.times) == 0:
        return None
    tol = MS_QUANTIZATION_SECONDS + TIME_BOUNDARY_TOLERANCE_SECONDS
    t_first, t_last = float(clock.times[0]), float(clock.times[-1])
    pad_s = [(s - margin_s, e + margin_s) for s, e in reps]
    half_step = 0.5 / clock.fps
    for i in range(1, len(pad_s)):
        mid_s = 0.5 * (reps[i - 1][1] + reps[i][0])
        pad_s[i - 1] = (pad_s[i - 1][0], min(pad_s[i - 1][1], mid_s - half_step))
        pad_s[i] = (max(pad_s[i][0], mid_s), pad_s[i][1])
    n_last = len(clock.times) - 1
    out: list[tuple[int, int]] = []
    for (rs, re), (ws, we) in zip(reps, pad_s):
        if re < t_first - tol or rs > t_last + tol:
            continue
        lo = max(0, min(n_last, int(np.searchsorted(clock.times, ws - tol, side="left"))))
        hi = max(0, min(n_last, int(np.searchsorted(clock.times, we + tol, side="right")) - 1))
        if hi > lo:
            out.append((lo, hi))
    return out
