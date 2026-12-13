# -*- coding: utf-8 -*-
"""子序列 DTW 的唯一实现（含回溯路径版）：模板比对、在线识别与研究脚本都经这里（设计文档 §7.5）。"""

from __future__ import annotations

import math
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
    """校验并转为 ``(T, J)`` bool 掩码；``None`` 原样返回。"""
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool)
    feat = np.asarray(features)
    if feat.ndim != 3:
        raise ValueError(f"{label} 传入 valid_mask 时特征必须为 (T, J, D)，实际 {feat.shape}")
    if arr.shape != feat.shape[:2]:
        raise ValueError(f"{label} 有效掩码形状 {arr.shape} 与特征 {feat.shape[:2]} 不一致")
    return arr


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
    """一段查询特征的子序列 DTW 结果：总代价、按查询帧数平均的代价、匹配区间与覆盖率状态。"""

    cost: float
    avg_cost: float
    start_frame: int
    end_frame: int
    available: bool = True
    valid_frame_ratio: float = 1.0
    valid_frames: int = 0
    unavailable_reason: str = ""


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


def _local_valid_span_count(s_frame_valid: np.ndarray, s_indices: set[int]) -> int:
    """统计对齐路径所落学员侧连续有效观测段内的有效帧总数。"""
    m = int(s_frame_valid.shape[0])
    left = min(s_indices)
    while left > 0 and bool(s_frame_valid[left - 1]):
        left -= 1
    right = max(s_indices)
    while right + 1 < m and bool(s_frame_valid[right + 1]):
        right += 1
    return int(np.count_nonzero(s_frame_valid[left : right + 1]))


def evaluate_masked_query(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
    stop_evt: Event | None = None,
) -> QueryMatch:
    """查询特征 ``query`` 对视频特征 ``seq`` 做一次子序列 DTW（提供掩码时校验单帧与整段有效覆盖）。"""
    n = int(query.shape[0]) if query.ndim >= 1 else 0
    m = int(seq.shape[0]) if seq.ndim >= 1 else 0
    if n <= 0 or m <= 0:
        return _unavailable_query("有效姿态帧不足（空序列），无法计算模板相似度")
    if query_mask is None and seq_mask is None:
        cost, start, end = subsequence_dtw(query, seq, stop_evt=stop_evt)
        return QueryMatch(
            float(cost),
            float(avg_cost_of(cost, n)),
            int(start),
            int(end),
            available=True,
            valid_frame_ratio=1.0,
            valid_frames=n,
        )

    qm = normalize_feature_mask(query_mask, query, label="query")
    sm = normalize_feature_mask(seq_mask, seq, label="seq")
    n_joints = int(query.shape[1])
    if qm is None:
        qm = np.ones((n, n_joints), dtype=bool)
    if sm is None:
        sm = np.ones((m, n_joints), dtype=bool)
    min_j = min_valid_joints(n_joints)

    q_valid_n = int(np.count_nonzero(np.count_nonzero(qm, axis=1) >= min_j))
    q_ratio = float(q_valid_n) / float(n)
    if q_valid_n == 0 or q_ratio < MIN_MATCH_VALID_RATIO:
        return _unavailable_query(
            f"模板有效姿态帧覆盖不足（{q_valid_n}/{n} 帧，需 ≥ {MIN_MATCH_VALID_RATIO * 100:.0f}%）",
            valid_ratio=q_ratio,
            valid_frames=q_valid_n,
        )

    s_frame_valid = np.count_nonzero(sm, axis=1) >= min_j
    s_valid_n = int(np.count_nonzero(s_frame_valid))
    min_distinct = min(n, max(MIN_SEQ_VALID_FRAMES, int(math.ceil(n * MIN_SEQ_COVERAGE_RATIO))))
    if s_valid_n == 0:
        return _unavailable_query(
            f"未检出有效姿态帧（0/{m} 帧有效，躯干锚点缺失或未检出人体）",
            valid_ratio=0.0,
            valid_frames=0,
        )
    if s_valid_n < min_distinct:
        return _unavailable_query(
            f"有效姿态帧不足（仅 {s_valid_n}/{m} 帧满足锚点与关节有效覆盖，需至少 {min_distinct} 帧）",
            valid_ratio=float(s_valid_n) / float(n),
            valid_frames=s_valid_n,
        )

    cost, start, end, path, comparable = subsequence_dtw_masked(
        query, seq, query_mask=qm, seq_mask=sm, stop_evt=stop_evt
    )
    if not path:
        return _unavailable_query("有效姿态对齐路径为空，无法计算模板相似度")

    comp_pairs = [(i, j) for (i, j) in path if bool(comparable[i, j])]
    covered_q = len({i for (i, _j) in comp_pairs})
    valid_ratio = min(float(len(comp_pairs)) / float(len(path)), float(covered_q) / float(n))
    if valid_ratio < MIN_MATCH_VALID_RATIO:
        return _unavailable_query(
            f"对齐段有效姿态覆盖不足（有效对齐 {covered_q}/{n} 帧、{valid_ratio * 100:.0f}%，"
            f"需 ≥ {MIN_MATCH_VALID_RATIO * 100:.0f}%），无法计算可靠相似度",
            valid_ratio=valid_ratio,
            valid_frames=covered_q,
        )
    s_indices = {j for (_i, j) in comp_pairs}
    covered_s = len(s_indices)
    if covered_s < min_distinct:
        local_valid = _local_valid_span_count(s_frame_valid, s_indices)
        if local_valid < min_distinct:
            return _unavailable_query(
                f"对齐段学员侧连续有效姿态帧不足（路径仅覆盖 {covered_s} 帧、所在有效段 {local_valid} 帧，"
                f"需至少 {min_distinct} 帧），无法计算可靠相似度",
                valid_ratio=min(valid_ratio, float(local_valid) / float(n)),
                valid_frames=local_valid,
            )
    return QueryMatch(
        float(cost),
        float(avg_cost_of(cost, n)),
        int(start),
        int(end),
        available=True,
        valid_frame_ratio=valid_ratio,
        valid_frames=covered_q,
    )
