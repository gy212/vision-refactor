# -*- coding: utf-8 -*-
"""core.evaluation.body_sides.infer_facing_direction 与 resolve_window_facing 的单元测试。"""

from __future__ import annotations

import numpy as np

from core.evaluation import infer_facing_direction
from core.evaluation.rules.window_context import resolve_window_facing
from core.pose.landmarks import L_HIP, NOSE, R_HIP


def _make_sequence(directions: list[float | None]) -> tuple[np.ndarray, np.ndarray]:
    """按期望单帧朝向（+1.0 / -1.0 / None）构造最小骨架序列与掩码。"""
    n = len(directions)
    lm = np.zeros((n, 33, 3), dtype=float)
    mask = np.zeros((n, 33), dtype=bool)
    for i, d in enumerate(directions):
        if d is None:
            continue
        lm[i, L_HIP, 0] = 0.5
        lm[i, R_HIP, 0] = 0.5
        lm[i, NOSE, 0] = 0.7 if d >= 0.0 else 0.3
        mask[i, [L_HIP, R_HIP, NOSE]] = True
    return lm, mask


def test_infer_facing_direction_majority_tie_threshold_and_empty():
    # 空输入与全无效帧返回 None
    empty_lm, empty_mask = _make_sequence([])
    assert infer_facing_direction(empty_lm, empty_mask) is None
    none_lm, none_mask = _make_sequence([None, None, None])
    assert infer_facing_direction(none_lm, none_mask) is None

    # 多数朝右 / 多数朝左
    right_lm, right_mask = _make_sequence([1.0, 1.0, -1.0, None])
    assert infer_facing_direction(right_lm, right_mask) == 1.0
    left_lm, left_mask = _make_sequence([-1.0, -1.0, 1.0, None])
    assert infer_facing_direction(left_lm, left_mask) == -1.0

    # 平票（sum == 0.0）约定返回 +1.0
    tie_lm, tie_mask = _make_sequence([1.0, -1.0, None])
    assert infer_facing_direction(tie_lm, tie_mask) == 1.0

    # min_votes 阈值边界：不足返回 None，恰好达到返回投票结果
    two_lm, two_mask = _make_sequence([-1.0, -1.0, None])
    assert infer_facing_direction(two_lm, two_mask, min_votes=3) is None
    assert infer_facing_direction(two_lm, two_mask, min_votes=2) == -1.0


def test_resolve_window_facing_prefers_baseline_then_falls_back_to_window():
    win_lm, win_mask = _make_sequence([-1.0, -1.0])

    # 基线有效帧 >= 3 时优先使用基线方向
    base_ok_lm, base_ok_mask = _make_sequence([1.0, 1.0, -1.0])
    assert resolve_window_facing(win_lm, win_mask, base_ok_lm, base_ok_mask) == 1.0

    # 基线有效帧 < 3 时回退到当前窗口投票
    base_short_lm, base_short_mask = _make_sequence([1.0, 1.0, None])
    assert resolve_window_facing(win_lm, win_mask, base_short_lm, base_short_mask) == -1.0

    # 基线与当前窗口均无有效帧时返回 None
    none_lm, none_mask = _make_sequence([None, None])
    assert resolve_window_facing(none_lm, none_mask, base_short_lm, base_short_mask) is None
