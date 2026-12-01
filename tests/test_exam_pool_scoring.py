# -*- coding: utf-8 -*-
"""考试池计分与考试 v2 配置合并回归（``evaluation.scoring.exam_pool`` + ``exam_config``）。"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    TemplateError,
)
from core.evaluation.scoring import exam_pool


def _write(path: Path, *, variant="heavy", layout="pose33_v3", shape=(5, 22, 2)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pose_variant": variant, "feature_layout": layout}
    np.savez_compressed(
        path, features=np.zeros(shape, np.float32), meta=np.array(meta, dtype=object)
    )
    return path


def test_usable_pools_filters_bad_templates_and_dedups(tmp_path) -> None:
    good = _write(tmp_path / "直拳.npz")
    bad = _write(tmp_path / "bad.npz", variant="full")
    front, side = exam_pool.usable_pools([good, bad, str(good), " ", None], [bad])
    assert front == [good] and side == []
    with pytest.raises(TemplateError) as exc:
        exam_pool.usable_pools([bad], None)
    assert exc.value.code == "template_missing"


def test_score_exam_pools_legacy_reuses_one_extraction_per_view(tmp_path) -> None:
    tpls = [_write(tmp_path / f"{n}.npz") for n in ("直拳", "自定义动作_正面")]
    side_tpls = [_write(tmp_path / "side" / "自定义动作_侧面.npz")]
    calls = []

    def compare(templates, video, **kwargs):
        calls.append((tuple(templates), video, kwargs["pose_variant"]))
        return [
            SimpleNamespace(score=0.5 + 0.1 * i, start_frame=i, end_frame=i + 3)
            for i in range(len(templates))
        ]

    res = exam_pool.score_exam_pools(
        tpls,
        side_tpls,
        Path("f.mp4"),
        Path("s.mp4"),
        compare=compare,
        raw_series=lambda *_a, **_k: pytest.fail("非规则目录动作不该提原始序列"),
        stop_evt=Event(),
    )
    assert [c[1] for c in calls] == [Path("f.mp4"), Path("s.mp4")]
    assert {c[2] for c in calls} == {"heavy"}
    assert res.front_score == pytest.approx(0.55)
    assert res.side_score == pytest.approx(0.5)
    assert [a["name"] for a in res.action_scores] == ["直拳", "自定义动作_正面", "自定义动作_侧面"]
    assert res.combined_score == pytest.approx((0.5 + 0.6 + 0.5) / 3)
    assert res.front_segment == (0, 3) and res.side_segment == (0, 3)


def test_v2_exam_config_merges_front_and_side_templates_per_action(tmp_path) -> None:
    front_tpl = _write(tmp_path / "any_front.npz")
    side_tpl = _write(tmp_path / "any_side.npz")
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="left",
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding(
                "front_straight",
                front_template=str(front_tpl),
                side_template=str(side_tpl),
            )
        },
    )

    def compare(templates, video, **kwargs):
        score = 0.6 if Path(video).name == "f.mp4" else 0.8
        return [SimpleNamespace(score=score, start_frame=1, end_frame=5) for _ in templates]

    res = exam_pool.score_exam(
        Path("f.mp4"),
        Path("s.mp4"),
        cfg,
        compare=compare,
        raw_series=lambda *_a, **_k: pytest.fail("template_only 不该提取规则原始序列"),
        stop_evt=Event(),
    )
    assert res.front_score == pytest.approx(0.6)
    assert res.side_score == pytest.approx(0.8)
    assert res.combined_score == pytest.approx(0.7)
    assert len(res.action_scores) == 1
    assert res.action_scores[0]["action"] == "front_straight"
    assert res.action_scores[0]["score"] == pytest.approx(0.7)
    assert res.exam_scoring is not None
    assert res.exam_scoring["similarity_score"] == pytest.approx(0.7)
    assert res.exam_scoring["combined_percent"] == 70


def _raw_series(action: str, view: str):
    """合成练习序列（左式）作为考试的正式原始序列：归一化坐标，未检出帧 visibility 置 0（D-2）。"""
    from core.pose import Pose33RawSeries
    from tests.eval_diff import synth_practice as sp

    lm, detected = sp.landmarks(action, "left", view, 7)
    lm = lm.astype(np.float32)
    lm[~detected, :, 3] = 0.0
    return Pose33RawSeries(
        landmarks=lm,
        meta={
            "video": f"{view}.mp4",
            "fps": sp.FPS,
            "frame_count": sp.N,
            "width": sp.W,
            "height": sp.H,
            "start_frame": 0,
            "valid_conf_thr": 0.5,
        },
    )


def test_catalog_actions_get_rule_checks_without_changing_the_score(tmp_path) -> None:
    """D-3：考试池里属于规则目录的动作按统一目录、左式、相位窗口逐视角检查，只写结论，不改分数。"""
    front_tpls = [_write(tmp_path / "前手直拳.npz"), _write(tmp_path / "直拳.npz")]
    side_tpls = [_write(tmp_path / "side" / "前手直拳.npz")]

    def compare(templates, video, **_kwargs):
        return [SimpleNamespace(score=0.8, start_frame=30, end_frame=45) for _ in templates]

    res = exam_pool.score_exam_pools(
        front_tpls,
        side_tpls,
        Path("front.mp4"),
        Path("side.mp4"),
        compare=compare,
        raw_series=lambda video, **_k: _raw_series("front_straight", Path(video).stem),
        stop_evt=Event(),
    )
    assert res.combined_score == pytest.approx(0.8) and res.rule_error == ""
    assert [(r["name"], r["view"], r["action"], r["stance"]) for r in res.rule_checks] == [
        ("前手直拳", "front", "front_straight", "left"),
        ("前手直拳", "side", "front_straight", "left"),
    ]
    front, side = res.rule_checks[0], res.rule_checks[1]
    assert front["start"] == 0 and front["end"] == 75  # 匹配窗口前后各放宽 1 秒
    front_codes = {c.code for c in front["checks"]}
    side_codes = {c.code for c in side["checks"]}
    assert {"stance_height", "stance_width", "stance_torso", "guard_jaw"} <= front_codes
    assert {"stance_elbow", "punch_extension", "guard_shoulder"} <= side_codes
    assert "stance_width" not in side_codes  # 站距只在正面测量
    assert all(
        c.state in {"pass", "violation", "unable"} for c in (*front["checks"], *side["checks"])
    )
    assert any(c.state in {"pass", "violation"} for c in front["checks"] if c.phase == "start")
