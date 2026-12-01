# -*- coding: utf-8 -*-
"""正侧加权支持度三态融合公共原语测试（练习与考试共用 SSOT）。"""

from __future__ import annotations

import pytest

from core.evaluation import (
    FeedbackConfig,
    WeightedSupportResult,
    evaluate_series,
    fuse_exam_view_checks,
    fuse_weighted_support,
)
from core.evaluation.rules.adapters import RuleCheck
from core.evaluation.rules.sanda_v5 import check_view_weights
from tests.eval_diff import synth_practice as sp


def test_fuse_weighted_support_agreement_disagreement_and_quality_flip() -> None:
    # 1. 双侧一致违规 / 一致通过
    assert fuse_weighted_support({"front": (True, 0.7), "side": (True, 0.3)}, 0.7) == (
        WeightedSupportResult(
            decision="violation",
            effective_weights={"front": pytest.approx(0.7), "side": pytest.approx(0.3)},
            support=pytest.approx(1.0),
            zero_weight=False,
        )
    )
    assert (
        fuse_weighted_support({"front": (False, 0.4), "side": (False, 0.6)}, 0.7).decision == "pass"
    )

    # 2. 正侧分歧且加权后均等支持度（0.5）落入 unable，不偏向任意单边
    split = fuse_weighted_support({"front": (True, 0.5), "side": (False, 0.5)}, 0.7)
    assert split.decision == "unable"
    assert split.support == pytest.approx(0.5)
    assert split.zero_weight is False

    # 3. 质量加权翻转阈值：同等基础权重 0.5/0.5 下，正面有效帧 0.8 vs 侧面 0.2 -> 支持度 0.8 >= 0.7 翻转违规
    flipped = fuse_weighted_support({"front": (True, 0.5 * 0.8), "side": (False, 0.5 * 0.2)}, 0.7)
    assert flipped.decision == "violation"
    assert flipped.support == pytest.approx(0.8)
    assert flipped.effective_weights == pytest.approx({"front": 0.8, "side": 0.2})

    # 4. 阈值边界（0.70 命中 vs 0.69 落入 unable）
    assert fuse_weighted_support({"front": (True, 0.70), "side": (False, 0.30)}, 0.7).decision == (
        "violation"
    )
    assert fuse_weighted_support({"front": (True, 0.69), "side": (False, 0.31)}, 0.7).decision == (
        "unable"
    )
    assert fuse_weighted_support({"front": (True, 0.30), "side": (False, 0.70)}, 0.7).decision == (
        "pass"
    )


def test_fuse_weighted_support_rejects_invalid_inputs_and_handles_zero_weight() -> None:
    zero = fuse_weighted_support({"front": (True, 0.0), "side": (False, 0.0)}, 0.7)
    assert zero == WeightedSupportResult(
        decision="unable", effective_weights={}, support=None, zero_weight=True
    )
    for bad_thr in (0.5, 0.4, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            fuse_weighted_support({"front": (True, 0.5)}, bad_thr)  # type: ignore[arg-type]
    for bad_w in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            fuse_weighted_support({"front": (True, bad_w)}, 0.7)  # type: ignore[dict-item]


def test_practice_and_exam_share_identical_fusion_weights_and_support() -> None:
    cfg = FeedbackConfig()
    lm_f, det_f = sp.landmarks("front_hook", "left", "front", 7)
    lm_s, det_s = sp.landmarks("front_hook", "left", "side", 7)
    lm_f[~det_f, :, 3] = 0.0
    lm_s[~det_s, :, 3] = 0.0

    # 造一对正侧分歧检查项：验证练习 _fuse 与考试 fuse_exam_view_checks 数值完全一致
    from core.evaluation import select_practice_checks

    catalog, _, _ = select_practice_checks("front_hook", "left")
    dual_meta = next(
        c
        for c in catalog
        if (w := check_view_weights(c, cfg)).get("front", 0.0) > 0 and w.get("side", 0.0) > 0
    )
    cid = dual_meta["id"]
    w = check_view_weights(dual_meta, cfg)
    obs = {"front": (True, w["front"] * 0.8), "side": (False, w["side"] * 0.5)}
    direct = fuse_weighted_support(obs, cfg.fusion_support)

    exam_fused = fuse_exam_view_checks(
        {
            "front": (
                RuleCheck(
                    check_id=cid,
                    code=dual_meta["code"],
                    name=dual_meta["name"],
                    segment=dual_meta["segment"],
                    phase=dual_meta["phase"],
                    view="front",
                    state="violation",
                    skip_reason=None,
                    violation_ratio=1.0,
                    valid_frames=8,
                    total_frames=10,
                    detail="",
                ),
            ),
            "side": (
                RuleCheck(
                    check_id=cid,
                    code=dual_meta["code"],
                    name=dual_meta["name"],
                    segment=dual_meta["segment"],
                    phase=dual_meta["phase"],
                    view="side",
                    state="pass",
                    skip_reason=None,
                    violation_ratio=0.0,
                    valid_frames=5,
                    total_frames=10,
                    detail="",
                ),
            ),
        },
        "front_hook",
        "left",
        cfg,
    )
    row = next(r for r in exam_fused if r["check_id"] == cid)
    assert row["fusion"]["effectiveWeights"] == pytest.approx(direct.effective_weights)
    assert row["fusion"]["support"] == pytest.approx(direct.support)
    assert row["machine_status"] == direct.decision
    # 验证练习 evaluate_series 在同融合阈值下的融合字典结构与三态输出
    practice = evaluate_series(
        "front_hook",
        "left",
        {
            "front": {
                "landmarks": lm_f,
                "valid_mask": lm_f[:, :, 3] >= 0.5,
                "frames": list(range(len(lm_f))),
                "times": [i / sp.FPS for i in range(len(lm_f))],
            },
            "side": {
                "landmarks": lm_s,
                "valid_mask": lm_s[:, :, 3] >= 0.5,
                "frames": list(range(len(lm_s))),
                "times": [i / sp.FPS for i in range(len(lm_s))],
            },
        },
        cfg,
    )
    p_row = next(c for c in practice["checks"] if c["id"] == cid)
    assert p_row["fusion"]["threshold"] == cfg.fusion_support
