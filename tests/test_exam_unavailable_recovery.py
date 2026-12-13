# -*- coding: utf-8 -*-
"""考试断点续考对缺分/损坏载荷的边界校验与合法复核重放回归。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.evaluation import recalculate_exam_scores
from core.workflows.exam import ExamCandidate, ExamResultRow, ExamScorebook, load_exam_session


def _prepare_processing_session(
    run_dir: Path,
    *,
    seg_name: str,
    student_id: str,
    name: str,
    reviews: dict | None = None,
) -> Path:
    seg_dir = run_dir / seg_name
    seg_dir.mkdir(parents=True)
    cand = ExamCandidate(order=1, student_id=student_id, name=name)
    row = ExamResultRow(
        candidate=cand,
        status="processing",
        segment_id=seg_name,
        segment_dir=str(seg_dir),
        reviews=dict(reviews or {}),
    )
    sb = ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id=f"run_{student_id}")
    sb.restore_rows([row], roster=[cand], run_id=f"run_{student_id}")
    sb.save_session(phase="paused")
    return seg_dir


def test_corrupted_hybrid_missing_score_rejected_with_or_without_saved_reviews(tmp_path: Path):
    """缺分混合 result.json 无论配空复核、已保存复核还是重复恢复，都必须维持 processing 并告警。"""
    corrupted_hybrid = {
        "status": "completed",
        "result": {
            "exam_scoring": {
                "scoring_mode": "hybrid",
                "combined_score": None,
                "combined_percent": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "有效姿态覆盖不足",
                "actions": [
                    {
                        "action": "front_straight",
                        "action_label": "前手直拳",
                        "similarity_score": None,
                        "similarity_unavailable": True,
                        "similarity_unavailable_reason": "有效姿态覆盖不足",
                        "final_score": None,
                        "checks": [],
                    }
                ],
            }
        },
    }
    for tag, reviews in (
        ("empty_reviews", {}),
        ("saved_c2_review", {"front_straight": {"c2": {"verdict": "pass", "note": "人工"}}}),
    ):
        run_dir = tmp_path / f"corrupt_{tag}"
        seg_dir = _prepare_processing_session(
            run_dir,
            seg_name="record_20261213_000001",
            student_id="S001",
            name="张三",
            reviews=reviews,
        )
        (seg_dir / "result.json").write_text(json.dumps(corrupted_hybrid), encoding="utf-8")

        loaded = load_exam_session(run_dir)
        r1 = loaded.scorebook.rows[0]
        assert r1.status == "processing"
        assert r1.combined_score is None and r1.combined_percent is None
        assert r1.exam_scoring is None
        assert any("缺少有效的综合成绩" in w for w in loaded.warnings)

        # 重复保存再恢复仍维持拒收
        loaded.scorebook.save_session(phase="paused")
        loaded2 = load_exam_session(run_dir)
        r2 = loaded2.scorebook.rows[0]
        assert r2.status == "processing"
        assert r2.combined_score is None and r2.combined_percent is None


def test_valid_template_unavailable_and_scored_hybrid_review_replay_controls(tmp_path: Path):
    """对照：合法纯模板无分可正常回填为无分 completed；正常有分混合结果恢复仍正确重放复核。"""
    # 对照 1：合法纯模板无分（即使携带旧复核记录）
    run_tpl = tmp_path / "valid_tpl_unavail"
    seg_tpl = _prepare_processing_session(
        run_tpl,
        seg_name="record_20261213_000002",
        student_id="S002",
        name="李四",
        reviews={"front_straight": {"c2": {"verdict": "pass"}}},
    )
    valid_tpl_payload = {
        "status": "completed",
        "result": {
            "exam_scoring": {
                "scoring_mode": "template_only",
                "combined_score": None,
                "combined_percent": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "未检出有效姿态帧",
                "actions": [
                    {
                        "action": "front_straight",
                        "action_label": "前手直拳",
                        "similarity_score": None,
                        "similarity_unavailable": True,
                        "similarity_unavailable_reason": "未检出有效姿态帧",
                        "final_score": None,
                        "checks": [],
                    }
                ],
            }
        },
    }
    (seg_tpl / "result.json").write_text(json.dumps(valid_tpl_payload), encoding="utf-8")
    loaded_tpl = load_exam_session(run_tpl)
    rt = loaded_tpl.scorebook.rows[0]
    assert rt.status == "completed"
    assert rt.combined_score is None and rt.combined_percent is None
    assert any("未检出有效姿态帧" in w for w in rt.warnings)

    # 对照 2：正常有分混合结果叠加考官撤销复核
    run_ok = tmp_path / "valid_hybrid_review"
    seg_ok = _prepare_processing_session(
        run_ok,
        seg_name="record_20261213_000003",
        student_id="S003",
        name="王五",
        reviews={"front_straight": {"c1": {"verdict": "pass", "note": "撤销扣分"}}},
    )
    valid_hybrid = {
        "status": "completed",
        "result": {
            "exam_scoring": recalculate_exam_scores(
                [
                    {
                        "action": "front_straight",
                        "action_label": "前手直拳",
                        "similarity_score": 0.9,
                        "checks": [
                            {
                                "check_id": "c1",
                                "label": "扣分测试项",
                                "machine_status": "violation",
                            }
                        ],
                    }
                ],
                scoring_mode="hybrid",
                similarity_weight=0.4,
                rule_weight=0.6,
                default_deduction=10.0,
            )
        },
    }
    (seg_ok / "result.json").write_text(json.dumps(valid_hybrid), encoding="utf-8")
    loaded_ok = load_exam_session(run_ok)
    ro = loaded_ok.scorebook.rows[0]
    assert ro.status == "completed"
    assert ro.combined_percent == 96

    # 对照 3：字符串 "false" 不得在重算中被 bool() 洗白为 similarity_unavailable=True
    with pytest.raises(ValueError, match="缺少 similarity_score"):
        recalculate_exam_scores(
            [
                {
                    "action": "front_straight",
                    "similarity_score": None,
                    "similarity_unavailable": "false",
                    "checks": [],
                }
            ],
            scoring_mode="hybrid",
        )
