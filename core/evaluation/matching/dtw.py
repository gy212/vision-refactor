# -*- coding: utf-8 -*-
"""子序列 DTW 的唯一实现（含回溯路径版）：模板比对、在线识别与研究脚本都经这里（设计文档 §7.5）。"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

import numpy as np

from core.evaluation.scoring.cost import avg_cost_of

_DtwCancelSignal = Event | Callable[[], bool]

# 单帧对可比所需的最低共同有效关节比例（pose33_v3: 11/22；body_core_v1: 6/12）。
MIN_VALID_JOINT_RATIO: float = 0.5
# 整段匹配所需的最低有效帧覆盖率（与 template_quality.MIN_DETECTED_RATIO 一致）。
MIN_MATCH_VALID_RATIO: float = 0.6
# 匹配路径或其所在连续有效段至少应覆盖学员侧的不同有效帧比例与下限（防孤立有效帧被竖直拉长整条模板）。
MIN_SEQ_COVERAGE_RATIO: float = 0.35
MIN_SEQ_VALID_FRAMES: int = 3
_COST_ROW_BLOCK: int = 32


def min_valid_joints(num_joints: int) -> int:
    """单帧对进入局部距离计算所需的最小共同有效关节数。"""
    return max(1, int(math.ceil(max(1, int(num_joints)) * MIN_VALID_JOINT_RATIO)))


def unobservable_pair_cost(num_joints: int) -> float:
    """不可观测帧对（共同有效关节不足）的固定替代代价，避免奖励遮挡并引导 DTW 跳过缺失首尾帧。"""
    return float(math.sqrt(max(1, int(num_joints))))


def normalize_feature_mask(
    mask: np.ndarray | None,
    features: np.ndarray,
    *,
    label: str,
) -> np.ndarray | None:
    """校验并返回 ``(T, J)`` bool 掩码（拒收非 bool 数值/NaN/对象数组）；``None`` 原样返回。"""
    if mask is None:
        return None
    raw = np.asarray(mask)
    if raw.dtype != np.bool_:
        raise ValueError(f"{label} valid_mask 必须为 bool 布尔掩码，实际 dtype={raw.dtype}")
    feat = np.asarray(features)
    if feat.ndim != 3:
        raise ValueError(f"{label} 传入 valid_mask 时特征必须为 (T, J, D)，实际 {feat.shape}")
    if raw.shape != feat.shape[:2]:
        raise ValueError(f"{label} 有效掩码形状 {raw.shape} 与特征 {feat.shape[:2]} 不一致")
    return raw.astype(bool, copy=False)


def check_template_mask_coverage(
    features: np.ndarray,
    valid_mask: np.ndarray | None,
) -> tuple[bool, int, int, float, str]:
    """复用匹配层单帧/整段覆盖门槛校验模板掩码，返回 ``(usable, valid_n, total_n, ratio, reason)``。"""
    n = int(features.shape[0]) if features.ndim >= 1 else 0
    if n <= 0:
        return False, 0, 0, 0.0, "模板有效姿态帧不足（空序列），无法用于模板比对"
    qm = normalize_feature_mask(valid_mask, features, label="query")
    if qm is None:
        return True, n, n, 1.0, ""
    min_j = min_valid_joints(int(features.shape[1]))
    q_valid_n = int(np.count_nonzero(np.count_nonzero(qm, axis=1) >= min_j))
    q_ratio = float(q_valid_n) / float(n)
    if q_valid_n == 0 or q_ratio < MIN_MATCH_VALID_RATIO:
        return (
            False,
            q_valid_n,
            n,
            q_ratio,
            f"模板有效姿态帧覆盖不足（{q_valid_n}/{n} 帧，需 ≥ {MIN_MATCH_VALID_RATIO * 100:.0f}%）",
        )
    return True, q_valid_n, n, q_ratio, ""


def _raise_if_dtw_cancelled(stop_evt: _DtwCancelSignal | None) -> None:
    if stop_evt is None:
        return
    should_stop = stop_evt if callable(stop_evt) else stop_evt.is_set
    if should_stop():
        raise InterruptedError("DTW 评分已取消")


def _dtw_local_cost(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    diff = q[:, None, :] - s[None, :, :]
    sq = np.sum(diff * diff, axis=2, dtype=np.float32)
    return np.sqrt(sq).astype(np.float32, copy=False)


def dtw_local_cost_and_comparable(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """计算局部距离矩阵 ``(N, M)`` 与帧对可比掩码 ``(N, M)``。

    任一侧提供逐关节有效掩码时：仅在双方共同有效关节上计算 L2 平方和并按 ``J / both_count``
    等比例换算到全关节口径；共同有效关节数不足 ``min_valid_joints(J)`` 的帧对记为不可比并赋固定高代价。
    双侧均未提供掩码时沿用原有逐分量 L2（0-ULP 兼容）。
    """
    q_arr = np.asarray(query, dtype=np.float32)
    s_arr = np.asarray(seq, dtype=np.float32)
    n, m = int(q_arr.shape[0]), int(s_arr.shape[0])
    if query_mask is None and seq_mask is None:
        q_flat = q_arr.reshape(n, -1)
        s_flat = s_arr.reshape(m, -1)
        return _dtw_local_cost(q_flat, s_flat), np.ones((n, m), dtype=bool)

    qm = normalize_feature_mask(query_mask, q_arr, label="query")
    sm = normalize_feature_mask(seq_mask, s_arr, label="seq")
    if q_arr.ndim != 3 or s_arr.ndim != 3 or q_arr.shape[1:] != s_arr.shape[1:]:
        raise ValueError(
            f"带掩码 DTW 要求相同 (J, D) 特征，实际 query={q_arr.shape}, seq={s_arr.shape}"
        )
    n_joints = int(q_arr.shape[1])
    if qm is None:
        qm = np.ones((n, n_joints), dtype=bool)
    if sm is None:
        sm = np.ones((m, n_joints), dtype=bool)

    min_j = min_valid_joints(n_joints)
    unobs_cost = np.float32(unobservable_pair_cost(n_joints))
    scale_num = np.float32(n_joints)
    q_clean = np.where(qm[:, :, None], q_arr, np.float32(0.0))
    s_clean = np.where(sm[:, :, None], s_arr, np.float32(0.0))

    local_cost = np.empty((n, m), dtype=np.float32)
    comparable = np.empty((n, m), dtype=bool)
    for i0 in range(0, n, _COST_ROW_BLOCK):
        i1 = min(n, i0 + _COST_ROW_BLOCK)
        both = qm[i0:i1, None, :] & sm[None, :, :]
        both_count = np.count_nonzero(both, axis=2)
        comp_blk = both_count >= min_j
        diff = q_clean[i0:i1, None, :, :] - s_clean[None, :, :, :]
        sq_per_joint = np.sum(diff * diff, axis=3, dtype=np.float32)
        sq_valid = np.sum(np.where(both, sq_per_joint, np.float32(0.0)), axis=2, dtype=np.float32)
        safe_cnt = np.where(comp_blk, both_count, 1).astype(np.float32)
        scaled_sq = sq_valid * (scale_num / safe_cnt)
        local_cost[i0:i1] = np.where(comp_blk, np.sqrt(scaled_sq), unobs_cost).astype(
            np.float32, copy=False
        )
        comparable[i0:i1] = comp_blk
    return local_cost, comparable


def _run_subsequence_dp(
    local_cost: np.ndarray,
    *,
    stop_evt: _DtwCancelSignal | None = None,
) -> tuple[float, int, int, list[tuple[int, int]]]:
    n, m = int(local_cost.shape[0]), int(local_cost.shape[1])
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    prev = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diag, 1 up, 2 left
    dp[0, :] = 0.0

    _raise_if_dtw_cancelled(stop_evt)
    for i in range(1, n + 1):
        _raise_if_dtw_cancelled(stop_evt)
        for j in range(1, m + 1):
            cost = float(local_cost[i - 1, j - 1])
            a = dp[i - 1, j - 1]
            b = dp[i - 1, j]
            c = dp[i, j - 1]
            if a <= b and a <= c:
                dp[i, j] = cost + a
                prev[i, j] = 0
            elif b <= c:
                dp[i, j] = cost + b
                prev[i, j] = 1
            else:
                dp[i, j] = cost + c
                prev[i, j] = 2

    _raise_if_dtw_cancelled(stop_evt)
    end = int(np.argmin(dp[n, 1:]) + 1)
    best_cost = float(dp[n, end])

    path_rev: list[tuple[int, int]] = []
    i, j = n, end
    while i > 0 and j > 0:
        _raise_if_dtw_cancelled(stop_evt)
        path_rev.append((int(i - 1), int(j - 1)))
        p = int(prev[i, j])
        if p == 0:
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1

    start = max(1, int(j))
    path = list(reversed(path_rev))
    _raise_if_dtw_cancelled(stop_evt)
    return best_cost, start - 1, end - 1, path


def subsequence_dtw_masked(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: _DtwCancelSignal | None = None,
) -> tuple[float, int, int, list[tuple[int, int]], np.ndarray]:
    """带逐关节有效掩码的子序列 DTW，返回 ``(cost, start, end, path, comparable[N,M])``。"""
    _raise_if_dtw_cancelled(stop_evt)
    local_cost, comparable = dtw_local_cost_and_comparable(
        query, seq, query_mask=query_mask, seq_mask=seq_mask
    )
    cost, start, end, path = _run_subsequence_dp(local_cost, stop_evt=stop_evt)
    return cost, start, end, path, comparable


def subsequence_dtw(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: _DtwCancelSignal | None = None,
) -> tuple[float, int, int]:
    """
    Subsequence DTW: find best matching subsequence of `seq` for `query`.
    Returns (cost, start_index, end_index) in seq indices (inclusive).
    """
    cost, start, end, _path, _comp = subsequence_dtw_masked(
        query, seq, query_mask=query_mask, seq_mask=seq_mask, stop_evt=stop_evt
    )
    return cost, start, end


def subsequence_dtw_with_path(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: _DtwCancelSignal | None = None,
) -> tuple[float, int, int, list[tuple[int, int]]]:
    cost, start, end, path, _comp = subsequence_dtw_masked(
        query, seq, query_mask=query_mask, seq_mask=seq_mask, stop_evt=stop_evt
    )
    return cost, start, end, path


@dataclass(frozen=True)
class QueryMatch:
    """一段查询特征的子序列 DTW 结果：总代价、按查询帧数平均的代价、匹配区间、对齐路径与覆盖率状态。"""

    cost: float
    avg_cost: float
    start_frame: int
    end_frame: int
    available: bool = True
    valid_frame_ratio: float = 1.0
    valid_frames: int = 0
    unavailable_reason: str = ""
    path: tuple[tuple[int, int], ...] = ()


def _unavailable_query(
    reason: str, *, valid_ratio: float = 0.0, valid_frames: int = 0
) -> QueryMatch:
    return QueryMatch(
        cost=float("inf"),
        avg_cost=float("inf"),
        start_frame=0,
        end_frame=0,
        available=False,
        valid_frame_ratio=float(valid_ratio),
        valid_frames=int(valid_frames),
        unavailable_reason=str(reason),
    )


def _local_comparable_span(s_comp_local: np.ndarray, rel_indices: set[int]) -> tuple[int, int, int]:
    """返回对齐路径所落严格连续共同可比段的起止下标与有效帧数 ``(left, right, count)``。"""
    seg_len = int(s_comp_local.shape[0])
    left = min(rel_indices)
    while left > 0 and bool(s_comp_local[left - 1]):
        left -= 1
    right = max(rel_indices)
    while right + 1 < seg_len and bool(s_comp_local[right + 1]):
        right += 1
    return left, right, int(np.count_nonzero(s_comp_local[left : right + 1]))


def _extract_candidate_spans(
    s_comp: np.ndarray,
    *,
    min_distinct: int,
    offset: int = 0,
    max_gap: int = 2,
) -> list[tuple[int, int]]:
    """按共同可比帧序列提取满足有效帧数与占比门槛的候选区间 ``[(start, end), ...]``。"""
    idx = np.flatnonzero(s_comp)
    if idx.size < min_distinct:
        return []
    runs: list[tuple[int, int]] = []
    run_s = run_e = int(idx[0])
    for pos in idx[1:]:
        p = int(pos)
        if p == run_e + 1:
            run_e = p
        else:
            runs.append((run_s, run_e))
            run_s = run_e = p
    runs.append((run_s, run_e))

    merged: list[tuple[int, int]] = [runs[0]]
    for a, b in runs[1:]:
        prev_a, prev_b = merged[-1]
        if a - prev_b - 1 <= max_gap:
            cand_valid = int(np.count_nonzero(s_comp[prev_a : b + 1]))
            if float(cand_valid) / float(b - prev_a + 1) >= MIN_MATCH_VALID_RATIO:
                merged[-1] = (prev_a, b)
                continue
        merged.append((a, b))

    out: list[tuple[int, int]] = []
    for a, b in merged:
        cnt = int(np.count_nonzero(s_comp[a : b + 1]))
        if cnt >= min_distinct and float(cnt) / float(b - a + 1) >= MIN_MATCH_VALID_RATIO:
            out.append((offset + a, offset + b))
    return out


def _enqueue_remaining_spans(
    queue: deque[tuple[int, int]],
    s_comp_any: np.ndarray,
    *,
    seg_s: int,
    seg_e: int,
    excl_l: int,
    excl_r: int,
    min_distinct: int,
) -> None:
    """将 ``[seg_s, seg_e]`` 剔除不合格孤岛 ``[excl_l, excl_r]`` 后的合格子段重新入队。"""
    if excl_l > seg_s:
        queue.extend(
            _extract_candidate_spans(
                s_comp_any[seg_s:excl_l], min_distinct=min_distinct, offset=seg_s
            )
        )
    if excl_r < seg_e:
        queue.extend(
            _extract_candidate_spans(
                s_comp_any[excl_r + 1 : seg_e + 1],
                min_distinct=min_distinct,
                offset=excl_r + 1,
            )
        )


def _evaluate_candidate_span(
    local_cost: np.ndarray,
    comparable: np.ndarray,
    *,
    seg_s: int,
    seg_e: int,
    min_distinct: int,
    stop_evt: Event | None,
) -> tuple[QueryMatch | None, tuple[int, int] | None, tuple[str, float, int]]:
    """在单个候选区间 ``[seg_s, seg_e]`` 执行 DTW 并核验共同可比覆盖，返回匹配、待剔除孤岛与失败信息。"""
    n = int(local_cost.shape[0])
    cost, rel_s, rel_e, rel_path = _run_subsequence_dp(
        local_cost[:, seg_s : seg_e + 1], stop_evt=stop_evt
    )
    if not rel_path:
        return None, None, ("有效姿态对齐路径为空，无法计算模板相似度", 0.0, 0)
    path = [(i, seg_s + rj) for (i, rj) in rel_path]
    comp_pairs = [(i, j) for (i, j) in path if bool(comparable[i, j])]
    covered_q = len({i for (i, _j) in comp_pairs})
    valid_ratio = min(float(len(comp_pairs)) / float(len(path)), float(covered_q) / float(n))
    if valid_ratio < MIN_MATCH_VALID_RATIO:
        reason = (
            f"对齐段有效姿态覆盖不足（有效对齐 {covered_q}/{n} 帧、{valid_ratio * 100:.0f}%，"
            f"需 ≥ {MIN_MATCH_VALID_RATIO * 100:.0f}%），无法计算可靠相似度"
        )
        excl = (seg_s + rel_s, seg_s + rel_e) if (rel_s > 0 or seg_s + rel_e < seg_e) else None
        return None, excl, (reason, valid_ratio, covered_q)

    s_indices = {j for (_i, j) in comp_pairs}
    covered_s = len(s_indices)
    if covered_s < min_distinct:
        q_matched = sorted({i for (i, _j) in comp_pairs})
        need_q = max(1, int(math.ceil(len(q_matched) * MIN_MATCH_VALID_RATIO)))
        s_comp_local = np.count_nonzero(comparable[q_matched, seg_s : seg_e + 1], axis=0) >= need_q
        rel_indices = {j - seg_s for j in s_indices}
        loc_l, loc_r, local_valid = _local_comparable_span(s_comp_local, rel_indices)
        if local_valid < min_distinct:
            reason = (
                f"对齐段共同可比连续有效姿态帧不足（路径仅覆盖 {covered_s} 帧、所在共同可比段"
                f" {local_valid} 帧，需至少 {min_distinct} 帧），无法计算可靠相似度"
            )
            excl = (seg_s + loc_l, seg_s + loc_r)
            return (
                None,
                excl,
                (reason, min(valid_ratio, float(local_valid) / float(n)), local_valid),
            )

    return (
        QueryMatch(
            float(cost),
            float(avg_cost_of(cost, n)),
            int(seg_s + rel_s),
            int(seg_s + rel_e),
            available=True,
            valid_frame_ratio=valid_ratio,
            valid_frames=covered_q,
            path=tuple((int(i), int(j)) for (i, j) in path),
        ),
        None,
        ("", valid_ratio, covered_s),
    )


def _search_best_candidate(
    local_cost: np.ndarray,
    comparable: np.ndarray,
    s_comp_any: np.ndarray,
    candidates: list[tuple[int, int]],
    *,
    min_distinct: int,
    stop_evt: Event | None,
) -> QueryMatch:
    """遍历合格候选段（不合格孤岛剔除后重入队），在合格解中取总代价最低者。"""
    m = int(local_cost.shape[1])
    queue: deque[tuple[int, int]] = deque(candidates)
    seen: set[tuple[int, int]] = set(candidates)
    best: QueryMatch | None = None
    best_fail: tuple[str, float, int] = (
        "对齐段共同可比有效姿态覆盖不足，无法计算可靠相似度",
        0.0,
        0,
    )
    evals = 0
    max_evals = max(16, m)
    while queue and evals < max_evals:
        _raise_if_dtw_cancelled(stop_evt)
        seg_s, seg_e = queue.popleft()
        evals += 1
        cand, excl, fail_info = _evaluate_candidate_span(
            local_cost,
            comparable,
            seg_s=seg_s,
            seg_e=seg_e,
            min_distinct=min_distinct,
            stop_evt=stop_evt,
        )
        if cand is not None:
            if best is None or cand.cost < best.cost:
                best = cand
            continue
        if fail_info[1] >= best_fail[1]:
            best_fail = fail_info
        if excl is not None:
            before = len(queue)
            _enqueue_remaining_spans(
                queue,
                s_comp_any,
                seg_s=seg_s,
                seg_e=seg_e,
                excl_l=excl[0],
                excl_r=excl[1],
                min_distinct=min_distinct,
            )
            deduped = [span for span in list(queue)[before:] if span not in seen]
            for _ in range(len(queue) - before):
                queue.pop()
            for span in deduped:
                seen.add(span)
                queue.append(span)

    if best is not None:
        return best
    return _unavailable_query(best_fail[0], valid_ratio=best_fail[1], valid_frames=best_fail[2])


@dataclass(frozen=True)
class PrecomputedQueryCost:
    """整窗预计算的局部距离矩阵与掩码信息，供同一查询在多个切分段上复用。"""

    n_query: int
    n_seq: int
    masked: bool
    local_cost: np.ndarray | None
    comparable: np.ndarray | None
    seq_frame_valid: np.ndarray | None
    min_distinct: int
    unavailable: QueryMatch | None = None


def precompute_dtw_query(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> PrecomputedQueryCost:
    """对整窗 ``(query, seq)`` 一次性预计算局部距离矩阵与可比掩码，供后续按切片复用。"""
    n = int(query.shape[0]) if query.ndim >= 1 else 0
    m = int(seq.shape[0]) if seq.ndim >= 1 else 0
    if n <= 0 or m <= 0:
        return PrecomputedQueryCost(
            n,
            m,
            False,
            None,
            None,
            None,
            0,
            _unavailable_query("有效姿态帧不足（空序列），无法计算模板相似度"),
        )
    if query_mask is None and seq_mask is None:
        _raise_if_dtw_cancelled(stop_evt)
        local_cost, comparable = dtw_local_cost_and_comparable(query, seq)
        return PrecomputedQueryCost(n, m, False, local_cost, comparable, None, 0)

    qm = normalize_feature_mask(query_mask, query, label="query")
    sm = normalize_feature_mask(seq_mask, seq, label="seq")
    n_joints = int(query.shape[1])
    if qm is None:
        qm = np.ones((n, n_joints), dtype=bool)
    if sm is None:
        sm = np.ones((m, n_joints), dtype=bool)
    q_ok, q_valid_n, _q_tot, q_ratio, q_reason = check_template_mask_coverage(query, qm)
    if not q_ok:
        return PrecomputedQueryCost(
            n,
            m,
            True,
            None,
            None,
            None,
            0,
            _unavailable_query(q_reason, valid_ratio=q_ratio, valid_frames=q_valid_n),
        )

    min_j = min_valid_joints(n_joints)
    seq_frame_valid = np.count_nonzero(sm, axis=1) >= min_j
    min_distinct = min(n, max(MIN_SEQ_VALID_FRAMES, int(math.ceil(n * MIN_SEQ_COVERAGE_RATIO))))
    if int(np.count_nonzero(seq_frame_valid)) < min_distinct:
        return PrecomputedQueryCost(n, m, True, None, None, seq_frame_valid, min_distinct)

    _raise_if_dtw_cancelled(stop_evt)
    local_cost, comparable = dtw_local_cost_and_comparable(query, seq, query_mask=qm, seq_mask=sm)
    return PrecomputedQueryCost(n, m, True, local_cost, comparable, seq_frame_valid, min_distinct)


def evaluate_precomputed_slice(
    precomputed: PrecomputedQueryCost,
    seg_s: int,
    seg_e: int,
    *,
    stop_evt: Event | None = None,
) -> QueryMatch:
    """基于整窗预计算矩阵在闭区间 ``[seg_s, seg_e]`` 上执行子序列 DTW，返回切片相对坐标下的匹配结果。"""
    if precomputed.unavailable is not None:
        return precomputed.unavailable
    s_idx, e_idx = int(seg_s), int(seg_e)
    n = precomputed.n_query
    m_slice = e_idx - s_idx + 1
    if n <= 0 or m_slice <= 0:
        return _unavailable_query("有效姿态帧不足（空序列），无法计算模板相似度")
    if not precomputed.masked:
        _raise_if_dtw_cancelled(stop_evt)
        assert precomputed.local_cost is not None
        cost, start, end, path = _run_subsequence_dp(
            precomputed.local_cost[:, s_idx : e_idx + 1], stop_evt=stop_evt
        )
        return QueryMatch(
            float(cost),
            float(avg_cost_of(cost, n)),
            int(start),
            int(end),
            available=True,
            valid_frame_ratio=1.0,
            valid_frames=n,
            path=tuple((int(i), int(j)) for (i, j) in path),
        )

    assert precomputed.seq_frame_valid is not None
    min_distinct = precomputed.min_distinct
    s_valid_n = int(np.count_nonzero(precomputed.seq_frame_valid[s_idx : e_idx + 1]))
    if s_valid_n == 0:
        return _unavailable_query(
            f"未检出有效姿态帧（0/{m_slice} 帧有效，躯干锚点缺失或未检出人体）",
            valid_ratio=0.0,
            valid_frames=0,
        )
    if s_valid_n < min_distinct:
        return _unavailable_query(
            f"有效姿态帧不足（仅 {s_valid_n}/{m_slice} 帧满足锚点与关节有效覆盖，需至少 {min_distinct} 帧）",
            valid_ratio=float(s_valid_n) / float(n),
            valid_frames=s_valid_n,
        )

    _raise_if_dtw_cancelled(stop_evt)
    assert precomputed.local_cost is not None and precomputed.comparable is not None
    local_cost_slice = precomputed.local_cost[:, s_idx : e_idx + 1]
    comparable_slice = precomputed.comparable[:, s_idx : e_idx + 1]
    s_comp_any = comparable_slice.any(axis=0)
    s_comp_n = int(np.count_nonzero(s_comp_any))
    if s_comp_n < min_distinct:
        return _unavailable_query(
            f"与模板共同可比的有效姿态帧不足（仅 {s_comp_n}/{m_slice} 帧满足共同关节覆盖，"
            f"需至少 {min_distinct} 帧）",
            valid_ratio=float(s_comp_n) / float(n),
            valid_frames=s_comp_n,
        )

    candidates = _extract_candidate_spans(s_comp_any, min_distinct=min_distinct)
    if not candidates:
        return _unavailable_query(
            f"录像中不存在满足连续共同可比覆盖的候选段（需至少 {min_distinct} 帧且有效占比 ≥ "
            f"{MIN_MATCH_VALID_RATIO * 100:.0f}%）",
            valid_ratio=float(s_comp_n) / float(m_slice),
            valid_frames=s_comp_n,
        )
    return _search_best_candidate(
        local_cost_slice,
        comparable_slice,
        s_comp_any,
        candidates,
        min_distinct=min_distinct,
        stop_evt=stop_evt,
    )


def evaluate_masked_query(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> QueryMatch:
    """查询特征 ``query`` 对视频特征 ``seq`` 做一次子序列 DTW（先按共同观测覆盖筛候选段，再按代价选优）。"""
    precomputed = precompute_dtw_query(
        query, seq, query_mask=query_mask, seq_mask=seq_mask, stop_evt=stop_evt
    )
    return evaluate_precomputed_slice(precomputed, 0, precomputed.n_seq - 1, stop_evt=stop_evt)
