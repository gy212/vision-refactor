# -*- coding: utf-8 -*-
"""预计算整窗 DTW 代价与未修改切分段缓存的等价性、调用次数与取消回归测试。"""

from __future__ import annotations

from threading import Event

import numpy as np
import pytest

from core.evaluation.matching import dtw as dtw_mod
from core.evaluation.matching import repetition as rep_mod
from core.evaluation.matching.dtw import evaluate_masked_query
from core.evaluation.matching.repetition import (
    RepetitionMatch,
    _AlignedMatch,
    _exclude,
    _mirror_query,
    _multi_subsequence_matches_with_best,
    multi_subsequence_matches,
    repeated_matches,
)
from core.evaluation.scoring.cost import POSE33_BASELINE, score_from_avg_cost
from core.pose.normalize import mirror_joint_valid_mask, mirror_pose_features


def _naive_multi_subsequence_matches_with_best(
    query: np.ndarray,
    seq: np.ndarray,
    *,
    baseline: float = POSE33_BASELINE,
    max_matches: int = 30,
    exclusion: int = 5,
    offset: int = 0,
    layout=None,
    query_mask: np.ndarray | None = None,
    seq_mask: np.ndarray | None = None,
) -> tuple[list[RepetitionMatch], _AlignedMatch | None]:
    """逐轮重算每个剩余分段与代价矩阵的朴素参照实现，用于 bit-for-bit 对拍。"""
    if query.size == 0 or seq.size == 0:
        return [], None
    _spec, q_m, q_m_mask = _mirror_query(query, query_mask, layout)
    q_len = int(query.shape[0])
    if q_len <= 0:
        return [], None
    remaining: list[tuple[int, int]] = [(0, int(seq.shape[0] - 1))]
    out: list[RepetitionMatch] = []
    best_alignment: _AlignedMatch | None = None
    ref_avg: float | None = None
    while remaining and len(out) < int(max_matches):
        best: _AlignedMatch | None = None
        for seg_s, seg_e in remaining:
            if seg_e - seg_s + 1 < max(8, q_len // 2):
                continue
            sub = seq[seg_s : seg_e + 1]
            sub_mask = None if seq_mask is None else seq_mask[seg_s : seg_e + 1]
            m1 = evaluate_masked_query(query, sub, query_mask=query_mask, seq_mask=sub_mask)
            m2 = evaluate_masked_query(q_m, sub, query_mask=q_m_mask, seq_mask=sub_mask)
            if m1.available and m2.available:
                chosen, mirrored = (m2, True) if m2.avg_cost < m1.avg_cost else (m1, False)
            elif m1.available:
                chosen, mirrored = m1, False
            else:
                chosen, mirrored = m2, True
            if not chosen.available:
                continue
            if best is None or float(chosen.avg_cost) < best.avg_cost:
                shift = int(seg_s)
                best = _AlignedMatch(
                    avg_cost=float(chosen.avg_cost),
                    start_frame=int(chosen.start_frame) + shift,
                    end_frame=int(chosen.end_frame) + shift,
                    mirrored=mirrored,
                    path=tuple((i, j + shift) for (i, j) in chosen.path),
                )
        if best is None:
            break
        if ref_avg is None:
            ref_avg = float(best.avg_cost)
        elif float(best.avg_cost) > float(ref_avg) * 2.5 + 0.5:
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
        remaining = _exclude(
            remaining,
            max(0, int(best.start_frame - exclusion)),
            min(int(seq.shape[0] - 1), int(best.end_frame + exclusion)),
        )
    return out, best_alignment


def _make_asymmetric_query(q_len: int = 20, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, q_len, dtype=np.float32)[:, None]
    q = rng.normal(0.0, 0.25, size=(q_len, 22, 2)).astype(np.float32)
    q[:, 4, 0] += 0.6 * np.sin(t[:, 0])
    q[:, 5, 1] -= 0.5 * np.cos(t[:, 0])
    return q


def _build_multi_rep_sequence(
    q: np.ndarray,
    *,
    seed: int = 11,
    include_mirrored: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造含 5 次重复（含镜像与中间优先命中）的序列及对应掩码。"""
    rng = np.random.default_rng(seed)
    q_len = q.shape[0]
    q_m = mirror_pose_features(q)
    seq_len = q_len * 10
    seq = rng.normal(0.0, 1.8, size=(seq_len, 22, 2)).astype(np.float32)

    # 刻意让中间段噪声最低，强制每轮切分后产生多个未修改分段
    placements = [
        (10, 0.04, False),
        (50, 0.06, include_mirrored),
        (90, 0.005, False),
        (130, 0.03, include_mirrored),
        (170, 0.015, False),
    ]
    for pos, noise, is_mir in placements:
        src = q_m if is_mir else q
        seq[pos : pos + q_len] = src + rng.normal(0.0, noise, size=q.shape).astype(np.float32)

    q_mask = np.ones((q_len, 22), dtype=bool)
    q_mask[:, 10] = False  # 模板固定遮挡 1 个关节
    s_mask = np.ones((seq_len, 22), dtype=bool)
    # 局部遮挡与空洞帧
    s_mask[35:45, :] = False
    s_mask[90 : 90 + q_len // 2, 11] = False
    s_mask[130 : 130 + q_len, 12] = False
    return seq, q_mask, s_mask


@pytest.mark.parametrize("mask_mode", ["none", "query_only", "seq_only", "both"])
def test_precomputed_cached_matches_bit_identical_to_naive_reference(mask_mode: str) -> None:
    """无掩码、单侧掩码与双侧掩码（含镜像与局部遮挡）均与朴素参照 100% 逐位一致。"""
    q = _make_asymmetric_query(20, seed=7)
    seq, q_mask_full, s_mask_full = _build_multi_rep_sequence(q, seed=11, include_mirrored=True)
    qm = q_mask_full if mask_mode in ("query_only", "both") else None
    sm = s_mask_full if mask_mode in ("seq_only", "both") else None

    expected_matches, expected_best = _naive_multi_subsequence_matches_with_best(
        q, seq, max_matches=10, exclusion=5, offset=13, query_mask=qm, seq_mask=sm
    )
    actual_matches, actual_best = _multi_subsequence_matches_with_best(
        q, seq, max_matches=10, exclusion=5, offset=13, query_mask=qm, seq_mask=sm
    )

    assert len(actual_matches) == 5
    assert actual_matches == expected_matches
    assert actual_best == expected_best

    # 公开入口 multi_subsequence_matches 与 repeated_matches 一并保持一致
    pub_matches = multi_subsequence_matches(
        q, seq, max_matches=10, exclusion=5, offset=13, query_mask=qm, seq_mask=sm
    )
    assert pub_matches == expected_matches
    rep_expected, _ = _naive_multi_subsequence_matches_with_best(
        q,
        seq,
        max_matches=int(min(30, max(1, round(seq.shape[0] / q.shape[0])))),
        exclusion=max(3, int(round(0.2 * q.shape[0]))),
        offset=13,
        query_mask=qm,
        seq_mask=sm,
    )
    rep_actual = repeated_matches(
        q, seq, 13, baseline=POSE33_BASELINE, query_mask=qm, window_mask=sm, stop_evt=None
    )
    assert rep_actual == rep_expected


def test_tie_breaking_prefers_non_mirrored_and_leftmost_segment() -> None:
    """平局规则：原向与镜像同代价时优先原向；多段同代价时优先最左分段 seg_s。"""
    # 1) 左右完全镜像对称的查询：m1.avg_cost == m2.avg_cost，必须选 mirrored=False
    q_raw = _make_asymmetric_query(16, seed=21)
    q_sym = 0.5 * (q_raw + mirror_pose_features(q_raw))
    seq_sym = np.concatenate([q_sym, q_sym], axis=0)
    matches_sym, best_sym = _multi_subsequence_matches_with_best(
        q_sym, seq_sym, max_matches=2, exclusion=2
    )
    ref_sym, ref_best_sym = _naive_multi_subsequence_matches_with_best(
        q_sym, seq_sym, max_matches=2, exclusion=2
    )
    assert matches_sym == ref_sym
    assert best_sym == ref_best_sym
    assert best_sym is not None and best_sym.mirrored is False

    # 2) 三个互不重叠的完全相同副本：中间先命中后左右两段同代价，必须先取最左分段
    q = _make_asymmetric_query(16, seed=31)
    q_m = mirror_pose_features(q)
    rng = np.random.default_rng(32)
    filler = rng.normal(0.0, 2.5, size=(12, 22, 2)).astype(np.float32)
    # 左侧与右侧均为精确副本（avg_cost == 0），中间为略微加噪副本（排除后先取左，再取右，再取中）
    mid = q_m + np.float32(0.05)
    seq_tie = np.concatenate([filler, q, filler, mid, filler, q, filler], axis=0)
    qm = np.ones((16, 22), dtype=bool)
    sm = np.ones((seq_tie.shape[0], 22), dtype=bool)

    for use_mask in (False, True):
        kw = {"query_mask": qm, "seq_mask": sm} if use_mask else {}
        got_m, got_b = _multi_subsequence_matches_with_best(
            q, seq_tie, max_matches=5, exclusion=3, **kw
        )
        exp_m, exp_b = _naive_multi_subsequence_matches_with_best(
            q, seq_tie, max_matches=5, exclusion=3, **kw
        )
        assert got_m == exp_m
        assert got_b == exp_b
        # 两个精确副本中较左的先被选中
        assert len(got_m) >= 2
        assert got_m[0].start_frame < got_m[1].start_frame


def test_precomputation_and_dp_skip_untouched_segments_across_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归：整窗代价矩阵仅预计算 2 次（原向+镜像），且每轮仅对新切分出的子段执行 DP。"""
    q = _make_asymmetric_query(20, seed=41)
    seq, q_mask, s_mask = _build_multi_rep_sequence(q, seed=42, include_mirrored=True)

    # A) 连续有效序列（无空洞分段）：直接核验 _run_subsequence_dp 仅对初始整窗与新切分子段调用
    cost_calls: list[tuple[int, int]] = []
    dp_widths: list[int] = []
    orig_cost_fn = dtw_mod.dtw_local_cost_and_comparable
    orig_dp_fn = dtw_mod._run_subsequence_dp

    def _spy_cost(query, s, **kw):
        cost_calls.append((int(query.shape[0]), int(s.shape[0])))
        return orig_cost_fn(query, s, **kw)

    def _spy_dp(local_cost, **kw):
        dp_widths.append(int(local_cost.shape[1]))
        return orig_dp_fn(local_cost, **kw)

    monkeypatch.setattr(dtw_mod, "dtw_local_cost_and_comparable", _spy_cost)
    monkeypatch.setattr(dtw_mod, "_run_subsequence_dp", _spy_dp)

    matches_unmasked = multi_subsequence_matches(q, seq, max_matches=5, exclusion=5)
    assert len(matches_unmasked) == 5
    assert cost_calls == [(20, seq.shape[0]), (20, seq.shape[0])]

    min_seg_len = max(8, q.shape[0] // 2)
    remaining = [(0, seq.shape[0] - 1)]
    active = set(remaining)
    expected_dp_widths = [seq.shape[0], seq.shape[0]]
    untouched_reused_rounds = 0
    for idx, m in enumerate(matches_unmasked):
        new_rem = _exclude(
            remaining,
            max(0, m.start_frame - 5),
            min(seq.shape[0] - 1, m.end_frame + 5),
        )
        if idx + 1 < 5:
            untouched_reused_rounds += sum(
                1 for seg in new_rem if seg in active and seg[1] - seg[0] + 1 >= min_seg_len
            )
            for seg_s, seg_e in new_rem:
                if (seg_s, seg_e) not in active and seg_e - seg_s + 1 >= min_seg_len:
                    w = seg_e - seg_s + 1
                    expected_dp_widths.extend([w, w])
        remaining = new_rem
        active = set(remaining)

    # 确认确实存在未修改分段被跨轮复用，且 DP 宽度序列与“仅初始+新切分”完全一致
    assert untouched_reused_rounds > 0
    assert dp_widths == expected_dp_widths

    # B) 带局部遮挡空洞的掩码序列：核验整窗代价矩阵仍仅算 2 次且每个分段只评估一次（原向+镜像）
    cost_calls.clear()
    eval_segments: list[tuple[int, int]] = []
    orig_eval_slice = rep_mod.evaluate_precomputed_slice

    def _spy_eval_slice(pre, seg_s, seg_e, **kw):
        eval_segments.append((int(seg_s), int(seg_e)))
        return orig_eval_slice(pre, seg_s, seg_e, **kw)

    monkeypatch.setattr(rep_mod, "evaluate_precomputed_slice", _spy_eval_slice)
    matches_masked = multi_subsequence_matches(
        q, seq, max_matches=5, exclusion=5, query_mask=q_mask, seq_mask=s_mask
    )
    assert len(matches_masked) == 5
    assert cost_calls == [(20, seq.shape[0]), (20, seq.shape[0])]
    # 每个被评估过的 (seg_s, seg_e) 恰好出现 2 次（原向 + 镜像），绝不在后续轮次重复评估
    for seg in set(eval_segments):
        assert eval_segments.count(seg) == 2


def test_cancellation_stops_before_precompute_and_during_dp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stop_evt 在预计算前已置位时不计算代价矩阵，在 DP 期间置位时立即中断。"""
    q = _make_asymmetric_query(16, seed=51)
    seq = np.concatenate([q, q, q], axis=0)

    # 1) 预计算前取消：不进入 dtw_local_cost_and_comparable
    pre_called = False
    orig_cost_fn = dtw_mod.dtw_local_cost_and_comparable

    def _fail_if_called(*args, **kwargs):
        nonlocal pre_called
        pre_called = True
        return orig_cost_fn(*args, **kwargs)

    monkeypatch.setattr(dtw_mod, "dtw_local_cost_and_comparable", _fail_if_called)
    evt_before = Event()
    evt_before.set()
    with pytest.raises(InterruptedError):
        multi_subsequence_matches(q, seq, stop_evt=evt_before)
    assert not pre_called

    # 2) DP 期间取消：在首次 DP 时触发取消并立即抛出 InterruptedError
    monkeypatch.setattr(dtw_mod, "dtw_local_cost_and_comparable", orig_cost_fn)
    evt_during = Event()
    orig_dp_fn = dtw_mod._run_subsequence_dp
    dp_entries = 0

    def _cancel_in_dp(local_cost, *, stop_evt=None):
        nonlocal dp_entries
        dp_entries += 1
        evt_during.set()
        return orig_dp_fn(local_cost, stop_evt=stop_evt)

    monkeypatch.setattr(dtw_mod, "_run_subsequence_dp", _cancel_in_dp)
    with pytest.raises(InterruptedError):
        multi_subsequence_matches(q, seq, stop_evt=evt_during)
    assert dp_entries == 1


def test_edge_cases_unusable_template_and_mirrored_mask_parity() -> None:
    """不可用模板掩码、空序列与短窗不报错且与朴素参照一致。"""
    q = _make_asymmetric_query(20, seed=61)
    q_m = mirror_pose_features(q)
    seq = np.concatenate([q_m, q], axis=0)

    # 模板有效帧不足 -> 立即返回空列表，不分配代价矩阵
    bad_q_mask = np.zeros((20, 22), dtype=bool)
    good_s_mask = np.ones((seq.shape[0], 22), dtype=bool)
    assert multi_subsequence_matches(q, seq, query_mask=bad_q_mask, seq_mask=good_s_mask) == []

    # 镜像掩码对称生效
    q_mask = np.ones((20, 22), dtype=bool)
    q_mask[:, 4] = False  # 模板左腕缺失
    s_mask = np.concatenate(
        [mirror_joint_valid_mask(q_mask), q_mask],
        axis=0,
    )
    got = multi_subsequence_matches(q, seq, query_mask=q_mask, seq_mask=s_mask, exclusion=2)
    exp, _ = _naive_multi_subsequence_matches_with_best(
        q, seq, query_mask=q_mask, seq_mask=s_mask, exclusion=2
    )
    assert got == exp
    assert len(got) == 2

    # max_matches=0 或短窗返回空
    assert multi_subsequence_matches(q, seq, max_matches=0) == []
    assert multi_subsequence_matches(q, seq[:5]) == []
    assert rep_mod.multi_subsequence_matches(q[:0], seq) == []
