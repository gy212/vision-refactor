# -*- coding: utf-8 -*-
"""重复动作的匹配与关节误差：贪心多次子序列 DTW、单视角打分（代表周期 → 活跃窗口 → 多次匹配 → 截尾均值）、逐关节误差统计。"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

import numpy as np

from core.evaluation.matching.dtw import (
    PrecomputedQueryCost,
    QueryMatch,
    evaluate_precomputed_slice,
    normalize_feature_mask,
    precompute_dtw_query,
)
from core.evaluation.matching.engine import match_query, raise_if_cancelled
from core.evaluation.scoring.cost import POSE33_BASELINE, score_from_avg_cost
from core.evaluation.segmentation import active_window, select_representative_cycle_range
from core.foundation.signal import trimmed_mean
from core.pose.layouts import FeatureLayoutSpec, resolve_layout_spec
from core.pose.normalize import mirror_joint_valid_mask, mirror_pose_features
from core.pose.validity import DEFAULT_VALID_CONF_THR, derive_valid_mask

RawSlice = Callable[[int | None, int | None], tuple[np.ndarray, dict]]


@dataclass(frozen=True)
class RepetitionMatch:
    start_frame: int
    end_frame: int
    avg_cost: float
    score: float


@dataclass(frozen=True)
class JointErrorStat:
    joint: str
    mean_dist: float | None
    p90_dist: float | None
    max_dist: float | None
    valid_frames: int


@dataclass(frozen=True)
class _AlignedMatch:
    avg_cost: float
    start_frame: int
    end_frame: int
    mirrored: bool
    path: tuple[tuple[int, int], ...]


def valid_mask_from_raw(landmarks: np.ndarray, meta: dict) -> np.ndarray:
    """原始提取带出的 ``(T,33)`` valid_mask；只有旧 meta 缺它时才按阈值现场推导。"""
    mask = meta.get("valid_mask")
    if mask is not None:
        return np.asarray(mask, dtype=bool)
    thr = float(meta.get("valid_conf_thr") or DEFAULT_VALID_CONF_THR)
    return derive_valid_mask(landmarks, thr)


def _mirror_query(
    query: np.ndarray,
    query_mask: np.ndarray | None,
    layout: FeatureLayoutSpec | str | None,
) -> tuple[FeatureLayoutSpec, np.ndarray, np.ndarray | None]:
    if query.ndim != 3:
        raise ValueError(f"Unsupported features shape: {query.shape}")
    spec = resolve_layout_spec(query.shape[1:], layout)
    q_m = mirror_pose_features(query, layout=spec)
    if query_mask is None:
        return spec, q_m, None
    norm_mask = normalize_feature_mask(query_mask, query, label="query")
    assert norm_mask is not None
    return spec, q_m, mirror_joint_valid_mask(norm_mask, layout=spec)


def _choose_mirror_match(
    q: np.ndarray,
    q_m: np.ndarray,
    sub: np.ndarray,
    stop_evt: Event | None,
    *,
    q_mask: np.ndarray | None = None,
    q_m_mask: np.ndarray | None = None,
    sub_mask: np.ndarray | None = None,
) -> tuple[QueryMatch, bool]:
    m1 = match_query(q, sub, query_mask=q_mask, seq_mask=sub_mask, stop_evt=stop_evt)
    m2 = match_query(q_m, sub, query_mask=q_m_mask, seq_mask=sub_mask, stop_evt=stop_evt)
    if m1.available and m2.available:
        return (m2, True) if m2.avg_cost < m1.avg_cost else (m1, False)
    if m1.available:
        return m1, False
    return m2, True


def _best_of_mirror(
    q: np.ndarray,
    q_m: np.ndarray,
    sub: np.ndarray,
    stop_evt: Event | None,
    *,
    q_mask: np.ndarray | None = None,
    q_m_mask: np.ndarray | None = None,
    sub_mask: np.ndarray | None = None,
) -> _AlignedMatch | None:
    chosen, mirrored = _choose_mirror_match(
        q, q_m, sub, stop_evt, q_mask=q_mask, q_m_mask=q_m_mask, sub_mask=sub_mask
    )
    if not chosen.available:
        return None
    return _AlignedMatch(
        avg_cost=float(chosen.avg_cost),
        start_frame=int(chosen.start_frame),
        end_frame=int(chosen.end_frame),
        mirrored=mirrored,
        path=chosen.path,
    )


def match_query_with_mirror(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    layout: FeatureLayoutSpec | str | None = None,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> QueryMatch:
    """单次整窗子序列 DTW（原向与镜像共同选优），供短窗兜底与离线剖析共用。"""
    if query.size == 0 or seq.size == 0:
        return match_query(query, seq, query_mask=query_mask, seq_mask=seq_mask, stop_evt=stop_evt)
    _spec, q_m, q_m_mask = _mirror_query(query, query_mask, layout)
    chosen, _mirrored = _choose_mirror_match(
        query, q_m, seq, stop_evt, q_mask=query_mask, q_m_mask=q_m_mask, sub_mask=seq_mask
    )
    return chosen


def _exclude(remaining: list[tuple[int, int]], exc_s: int, exc_e: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for seg_s, seg_e in remaining:
        if exc_e < seg_s or exc_s > seg_e:
            out.append((seg_s, seg_e))
            continue
        if seg_s < exc_s:
            out.append((seg_s, exc_s - 1))
        if exc_e < seg_e:
            out.append((exc_e + 1, seg_e))
    return out


def _best_of_precomputed_mirror(
    pre_orig: PrecomputedQueryCost,
    pre_mir: PrecomputedQueryCost,
    seg_s: int,
    seg_e: int,
    stop_evt: Event | None,
) -> _AlignedMatch | None:
    m1 = evaluate_precomputed_slice(pre_orig, seg_s, seg_e, stop_evt=stop_evt)
    m2 = evaluate_precomputed_slice(pre_mir, seg_s, seg_e, stop_evt=stop_evt)
    if m1.available and m2.available:
        chosen, mirrored = (m2, True) if m2.avg_cost < m1.avg_cost else (m1, False)
    elif m1.available:
        chosen, mirrored = m1, False
    else:
        chosen, mirrored = m2, True
    if not chosen.available:
        return None
    shift = int(seg_s)
    return _AlignedMatch(
        avg_cost=float(chosen.avg_cost),
        start_frame=int(chosen.start_frame) + shift,
        end_frame=int(chosen.end_frame) + shift,
        mirrored=mirrored,
        path=tuple((i, j + shift) for (i, j) in chosen.path),
    )


def _pop_best_active_segment(
    heap: list[tuple[float, int, int]],
    active: set[tuple[int, int]],
) -> tuple[int, int] | None:
    while heap:
        _cost, seg_s, seg_e = heapq.heappop(heap)
        if (seg_s, seg_e) in active:
            return (seg_s, seg_e)
    return None


def _multi_subsequence_matches_with_best(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    baseline: float = POSE33_BASELINE,
    max_matches: int = 30,
    exclusion: int = 5,
    offset: int = 0,
    layout: FeatureLayoutSpec | str | None = None,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> tuple[list[RepetitionMatch], _AlignedMatch | None]:
    """贪心多次匹配并返回窗口坐标下最佳合格匹配的对齐路径与镜像方向。"""
    raise_if_cancelled(stop_evt)
    if query.size == 0 or seq.size == 0:
        return [], None
    _spec, q_m, q_m_mask = _mirror_query(query, query_mask, layout)
    q_len, seq_len = int(query.shape[0]), int(seq.shape[0])
    min_seg_len, max_m = max(8, q_len // 2), int(max_matches)
    if q_len <= 0 or seq_len < min_seg_len or max_m <= 0:
        raise_if_cancelled(stop_evt)
        return [], None

    raise_if_cancelled(stop_evt)
    pre_orig = precompute_dtw_query(
        query, seq, query_mask=query_mask, seq_mask=seq_mask, stop_evt=stop_evt
    )
    raise_if_cancelled(stop_evt)
    pre_mir = precompute_dtw_query(
        q_m, seq, query_mask=q_m_mask, seq_mask=seq_mask, stop_evt=stop_evt
    )
    if pre_orig.unavailable is not None and pre_mir.unavailable is not None:
        raise_if_cancelled(stop_evt)
        return [], None

    remaining: list[tuple[int, int]] = [(0, seq_len - 1)]
    active: set[tuple[int, int]] = set(remaining)
    cache: dict[tuple[int, int], _AlignedMatch | None] = {}
    heap: list[tuple[float, int, int]] = []

    def _eval_and_push(seg_s: int, seg_e: int) -> None:
        if seg_e - seg_s + 1 < min_seg_len or (seg_s, seg_e) in cache:
            return
        raise_if_cancelled(stop_evt)
        cand = _best_of_precomputed_mirror(pre_orig, pre_mir, seg_s, seg_e, stop_evt)
        cache[(seg_s, seg_e)] = cand
        if cand is not None:
            heapq.heappush(heap, (cand.avg_cost, seg_s, seg_e))

    _eval_and_push(0, seq_len - 1)
    out: list[RepetitionMatch] = []
    best_alignment: _AlignedMatch | None = None
    ref_avg: float | None = None
    while heap and len(out) < max_m:
        raise_if_cancelled(stop_evt)
        best_seg = _pop_best_active_segment(heap, active)
        if best_seg is None:
            break
        best = cache[best_seg]
        assert best is not None
        if ref_avg is None:
            ref_avg = float(best.avg_cost)
        elif (
            float(best.avg_cost) > float(ref_avg) * 2.5 + 0.5
        ):  # 比最好的一次差太多就停，避免收进随机匹配
            break
        if best_alignment is None or best.avg_cost < best_alignment.avg_cost:
            best_alignment = best
        out.append(
            RepetitionMatch(
                int(offset + best.start_frame),
                int(offset + best.end_frame),
                float(best.avg_cost),
                float(score_from_avg_cost(float(best.avg_cost), baseline)),
            )
        )
        new_remaining = _exclude(
            remaining,
            max(0, int(best.start_frame - exclusion)),
            min(seq_len - 1, int(best.end_frame + exclusion)),
        )
        new_active = set(new_remaining)
        for old_seg in active - new_active:
            cache.pop(old_seg, None)
        if len(out) < max_m:
            for seg_s, seg_e in new_remaining:
                if (seg_s, seg_e) not in active:
                    _eval_and_push(seg_s, seg_e)
        remaining, active = new_remaining, new_active

    raise_if_cancelled(stop_evt)
    return out, best_alignment


def multi_subsequence_matches(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    baseline: float = POSE33_BASELINE,
    max_matches: int = 30,
    exclusion: int = 5,
    offset: int = 0,
    layout: FeatureLayoutSpec | str | None = None,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> list[RepetitionMatch]:
    """贪心多次匹配：反复取剩余区间里最好的子序列（原查询与镜像取优），排除其邻域后再找；不按时间排序。"""
    matches, _best = _multi_subsequence_matches_with_best(
        query,
        seq,
        baseline=baseline,
        max_matches=max_matches,
        exclusion=exclusion,
        offset=offset,
        layout=layout,
        query_mask=query_mask,
        seq_mask=seq_mask,
        stop_evt=stop_evt,
    )
    return matches


def _repeated_matches_with_best(
    query: np.ndarray,
    window: np.ndarray,
    offset: int,
    *,
    baseline: float,
    layout: FeatureLayoutSpec | str | None = None,
    query_mask: np.ndarray | None = None,
    window_mask: np.ndarray | None = None,
    stop_evt: Event | None,
) -> tuple[list[RepetitionMatch], _AlignedMatch | None]:
    """窗口内多次匹配及最佳合格对齐；短窗被多次匹配跳过时用整窗原向/镜像共同选优兜底。"""
    exclusion = max(3, int(round(0.2 * float(query.shape[0]))))
    max_matches = int(
        min(30, max(1, round(float(window.shape[0]) / max(1.0, float(query.shape[0])))))
    )
    matches, best_alignment = _multi_subsequence_matches_with_best(
        query,
        window,
        baseline=float(baseline),
        max_matches=max_matches,
        exclusion=exclusion,
        offset=offset,
        layout=layout,
        query_mask=query_mask,
        seq_mask=window_mask,
        stop_evt=stop_evt,
    )
    raise_if_cancelled(stop_evt)
    if (
        not matches
        and window.size > 0
        and query.size > 0
        and int(window.shape[0]) < max(8, int(query.shape[0]) // 2)
    ):
        _spec, q_m, q_m_mask = _mirror_query(query, query_mask, layout)
        cand = _best_of_mirror(
            query,
            q_m,
            window,
            stop_evt,
            q_mask=query_mask,
            q_m_mask=q_m_mask,
            sub_mask=window_mask,
        )
        if cand is not None:
            matches = [
                RepetitionMatch(
                    int(offset + cand.start_frame),
                    int(offset + cand.end_frame),
                    float(cand.avg_cost),
                    float(score_from_avg_cost(float(cand.avg_cost), float(baseline))),
                )
            ]
            best_alignment = cand
    return matches, best_alignment


def repeated_matches(
    query: np.ndarray,
    window: np.ndarray,
    offset: int,
    *,
    baseline: float,
    layout: FeatureLayoutSpec | str | None = None,
    query_mask: np.ndarray | None = None,
    window_mask: np.ndarray | None = None,
    stop_evt: Event | None,
) -> list[RepetitionMatch]:
    """窗口内的多次匹配；一次也没匹配上时用整窗单次 DTW 兜底（有效覆盖不足时返回空列表）。"""
    matches, _best = _repeated_matches_with_best(
        query,
        window,
        offset,
        baseline=baseline,
        layout=layout,
        query_mask=query_mask,
        window_mask=window_mask,
        stop_evt=stop_evt,
    )
    return matches


def _swap_lr(name: str) -> str:
    if name.startswith("L_"):
        return "R_" + name[2:]
    if name.startswith("R_"):
        return "L_" + name[2:]
    return name


def _joint_stat(name: str, arr: np.ndarray) -> JointErrorStat:
    if arr.size == 0:
        return JointErrorStat(
            joint=str(name), mean_dist=None, p90_dist=None, max_dist=None, valid_frames=0
        )
    return JointErrorStat(
        joint=str(name),
        mean_dist=float(np.mean(arr)),
        p90_dist=float(np.percentile(arr, 90)),
        max_dist=float(np.max(arr)),
        valid_frames=int(arr.size),
    )


def joint_error_stats(
    query: np.ndarray,
    window: np.ndarray,
    offset: int,
    raw_slice: RawSlice,
    *,
    layout: FeatureLayoutSpec | str | None = None,
    query_mask: np.ndarray | None = None,
    window_mask: np.ndarray | None = None,
    alignment: _AlignedMatch | None = None,
    stop_evt: Event | None = None,
) -> list[JointErrorStat] | None:
    """最佳合格对齐路径（原查询与镜像取优）上逐关节的距离统计，只计双方有效点；路径为空或不可观测时为 None。"""
    spec = resolve_layout_spec(query.shape[1:], layout)
    resolved = alignment
    q_m: np.ndarray | None = None
    q_m_mask: np.ndarray | None = None
    if resolved is None:
        spec, q_m, q_m_mask = _mirror_query(query, query_mask, spec)
        resolved = _best_of_mirror(
            query,
            q_m,
            window,
            stop_evt,
            q_mask=query_mask,
            q_m_mask=q_m_mask,
            sub_mask=window_mask,
        )
    if resolved is None or not (resolved.start_frame <= resolved.end_frame and resolved.path):
        return None
    mirrored = resolved.mirrored
    if mirrored:
        if q_m is None:
            spec, q_m, q_m_mask = _mirror_query(query, query_mask, spec)
        q_eff, q_mask_eff = q_m, q_m_mask
    else:
        q_eff, q_mask_eff = query, query_mask
    path = resolved.path

    raw, raw_meta = raw_slice(int(offset), int(offset + int(window.shape[0]) - 1))
    raw_mask = valid_mask_from_raw(raw, raw_meta)
    path_arr = np.asarray(path, dtype=np.int64)
    if path_arr.size:
        keep = (
            (path_arr[:, 0] >= 0)
            & (path_arr[:, 0] < int(q_eff.shape[0]))
            & (path_arr[:, 1] >= 0)
            & (path_arr[:, 1] < int(window.shape[0]))
        )
        path_arr = path_arr[keep]
    names = list(spec.joint_names)
    names = names if not mirrored else [_swap_lr(n) for n in names]
    if not path_arr.size:
        return [_joint_stat(name, np.zeros(0)) for name in names]
    q_path = q_eff[path_arr[:, 0]].astype(np.float32, copy=False)
    s_path = window[path_arr[:, 1]].astype(np.float32, copy=False)
    distances = np.linalg.norm(q_path - s_path, axis=2).astype(np.float32, copy=False)
    visible = np.asarray(raw_mask[path_arr[:, 1]][:, list(spec.source_indices)], dtype=bool)
    if window_mask is not None:
        visible = visible & np.asarray(window_mask[path_arr[:, 1]], dtype=bool)
    if q_mask_eff is not None:
        visible = visible & np.asarray(q_mask_eff[path_arr[:, 0]], dtype=bool)
    finite = np.isfinite(distances)
    stats = []
    for k in range(spec.num_joints):
        raise_if_cancelled(stop_evt)
        stats.append(_joint_stat(names[k], distances[visible[:, k] & finite[:, k], k]))
    return stats


def score_view(
    seq: np.ndarray,
    raw_slice: RawSlice,
    tpl_features: np.ndarray,
    tpl_meta: dict,
    seg: tuple[int, int] | None,
    *,
    fps: float,
    baseline: float,
    enable_error_analysis: bool,
    layout: FeatureLayoutSpec | str | None = None,
    is_static: bool = False,
    seq_mask: np.ndarray | None = None,
    tpl_valid_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> tuple[float | None, list[RepetitionMatch], list[JointErrorStat] | None]:
    """单视角得分：模板取代表周期作查询，学员取分段内的活跃窗口（静态动作保整段），多次匹配后取截尾均值；有效姿态不足时返回 ``None``。"""
    raise_if_cancelled(stop_evt)
    c_start, c_end = select_representative_cycle_range(
        tpl_features, fps=float(tpl_meta.get("fps") or fps), valid_mask=tpl_valid_mask
    )
    query = tpl_features[c_start:c_end]
    query_mask = None if tpl_valid_mask is None else tpl_valid_mask[c_start:c_end]
    raise_if_cancelled(stop_evt)
    if query.size == 0 or seq.size == 0:
        return None, [], None

    window, offset = active_window(seq, seg, is_static=is_static, valid_mask=seq_mask)
    window_mask = None if seq_mask is None else seq_mask[offset : offset + int(window.shape[0])]
    matches, best_alignment = _repeated_matches_with_best(
        query,
        window,
        offset,
        baseline=baseline,
        layout=layout,
        query_mask=query_mask,
        window_mask=window_mask,
        stop_evt=stop_evt,
    )
    if not matches:
        return None, [], None
    joint_stats: list[JointErrorStat] | None = None
    if enable_error_analysis and window.size > 0 and query.size > 0:
        raise_if_cancelled(stop_evt)
        joint_stats = joint_error_stats(
            query,
            window,
            offset,
            raw_slice,
            layout=layout,
            query_mask=query_mask,
            window_mask=window_mask,
            alignment=best_alignment,
            stop_evt=stop_evt,
        )
    raise_if_cancelled(stop_evt)
    return trimmed_mean([m.score for m in matches]), matches, joint_stats
