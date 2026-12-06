# -*- coding: utf-8 -*-
"""考试系统 v2 L4 共享报告内核测试：只读模型、显式视频证据、HTML/文本渲染与零回归验证。"""

from __future__ import annotations

from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import pytest

from core.reporting import (
    REVIEW_LABELS,
    SCORING_MODE_LABELS,
    STATUS_LABELS,
    STATUS_STYLE,
    ActionReportSection,
    ExamScoreSummary,
    NormalizedReportModel,
    build_exam_report_model,
    build_report_model,
    export_exam_html,
    format_report,
    group_action_issues,
    render_exam_html,
    render_html_report,
    render_report_text,
    resolve_explicit_video_path,
    resolve_record_video_path,
)
from tests.test_feedback_html_export import make_html_test_record
from tests.test_feedback_report import make_dummy_video, make_synthetic_record

_PRACTICE_ONLY_PHRASES = (
    "不打分",
    "不产生扣分",
    "不计算成绩分值",
    "不作为正式成绩",
    "非成绩、非准确率",
    "学生练习",
    "不代表全部实战标准合格",
    "不代表全部动作标准合格",
    "不代表所有项目均合格",
)


def _landmarks(shift: float = 0.0) -> list[list[float]]:
    pts = [[0.5, 0.4, 0.0, 1.0] for _ in range(33)]
    pts[11] = [0.42 + shift, 0.30, 0.0, 1.0]
    pts[13] = [0.36 + shift, 0.46, 0.0, 1.0]
    pts[15] = [0.32 + shift, 0.40, 0.0, 1.0]
    return pts


def _make_exam_check(
    check_id: str = "stance:start:front:stance_elbow",
    *,
    action: str = "front_straight",
    action_label: str = "前手直拳",
    phase: str = "start",
    name: str = "前手大小臂夹角过小",
    body_part: str = "前侧臂肘（左）",
    description: str = "前手大小臂夹角仅72度，小于80度规范下限",
    view: str = "front",
    machine_status: str = "violation",
    effective_status: str | None = None,
    deduction_points: float = 5.0,
    applied_deduction: float | None = None,
    needs_review: bool | None = None,
    skip_reason: str = "",
    review: dict[str, Any] | None = None,
    evidence_frame: int = 2,
    catalog_as_dict: bool = False,
) -> dict[str, Any]:
    eff = machine_status if effective_status is None else effective_status
    applied = (
        (deduction_points if eff == "violation" else 0.0)
        if applied_deduction is None
        else applied_deduction
    )
    purpose = (
        "diagnostic" if eff == "unable" else ("violation" if eff == "violation" else "observation")
    )
    front_ref = f"front:{evidence_frame}"
    side_ref = f"side:{evidence_frame}"
    details = [
        {
            "ref": front_ref,
            "checkId": check_id,
            "phaseLabel": {
                "start": "开始实战式",
                "motion": "动作过程",
                "finish": "动作结束瞬间",
                "end": "结束实战式",
            }.get(phase, phase),
            "view": "front",
            "highlightJoints": [11, 13, 15],
            "purpose": purpose,
            "weight": 1.0,
        },
        {
            "ref": side_ref,
            "checkId": check_id,
            "phaseLabel": {
                "start": "开始实战式",
                "motion": "动作过程",
                "finish": "动作结束瞬间",
                "end": "结束实战式",
            }.get(phase, phase),
            "view": "side",
            "highlightJoints": [],
            "purpose": "observation",
            "referenceFor": front_ref,
            "weight": 0.0,
        },
    ]
    cat_entries = [
        {
            "id": front_ref,
            "view": "front",
            "frame": evidence_frame,
            "timeSeconds": round(evidence_frame / 10.0, 3),
            "landmarks": _landmarks(),
            "validMask": [True] * 33,
        },
        {
            "id": side_ref,
            "view": "side",
            "frame": evidence_frame,
            "timeSeconds": round(evidence_frame / 10.0, 3),
            "landmarks": _landmarks(0.05),
            "validMask": [True] * 33,
        },
    ]
    catalog: Any = {item["id"]: item for item in cat_entries} if catalog_as_dict else cat_entries
    return {
        "check_id": check_id,
        "action": action,
        "action_label": action_label,
        "phase": phase,
        "name": name,
        "body_part": body_part,
        "description": description,
        "view": view,
        "machine_status": machine_status,
        "effective_status": eff,
        "deduction_points": deduction_points,
        "applied_deduction": applied,
        "needs_review": (eff == "unable") if needs_review is None else needs_review,
        "skip_reason": skip_reason,
        "measurements": [
            {
                "name": "前手肘角",
                "median": 72.0,
                "min": 68.0,
                "max": 76.0,
                "unit": "°",
            }
        ],
        "evidence_details": details,
        "evidence_catalog": catalog,
        "review": review,
    }


def _make_shared_record(action: str = "front_straight") -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "action": action,
        "stance": "left",
        "timingSource": "side",
        "method": "shared_clock",
        "sideOffsetSeconds": 0.0,
        "reliable": True,
        "sourceSelection": {"reason": "侧面所需关键点覆盖更完整"},
        "eventCounts": {"side": {action: 1}},
        "eventDetails": [
            {"segment": action, "start": 0.4, "peak": 0.6, "end": 0.8, "ending": "returned"}
        ],
        "phaseInstances": [
            {"segment": action, "phase": "motion", "repetition": 1, "start": 0.4, "end": 0.8},
        ],
        "phases": {
            "stance:start": {"ranges": {"front": [[0.0, 0.3]], "side": [[0.0, 0.3]]}},
            f"{action}:motion": {"ranges": {"front": [[0.4, 0.8]], "side": [[0.4, 0.8]]}},
            "stance:end": {"ranges": {"front": [[0.9, 1.2]], "side": [[0.9, 1.2]]}},
        },
        "views": {
            "front": {
                "phaseSource": "side_synchronized_timing",
                "bodyValidFrames": 28,
                "totalFrames": 30,
            },
            "side": {"phaseSource": "own_view", "bodyValidFrames": 30, "totalFrames": 30},
        },
    }


def _make_single_exam_scoring(
    *,
    scoring_mode: str = "hybrid",
    checks: list[dict[str, Any]] | None = None,
    similarity_score: float | None = 0.85,
) -> dict[str, Any]:
    if checks is None:
        checks = [
            _make_exam_check(
                "stance:start:front:stance_elbow",
                machine_status="violation",
                deduction_points=5.0,
                evidence_frame=1,
            ),
            _make_exam_check(
                "front_straight:motion:side:guard_elbow",
                phase="motion",
                name="后手护肘外展",
                description="侧面后腕关键点连续遮挡（有效帧 2/18，需 10 帧）",
                view="side",
                machine_status="unable",
                deduction_points=5.0,
                skip_reason="insufficient_valid_frames",
                evidence_frame=2,
                catalog_as_dict=True,
            ),
            _make_exam_check(
                "front_straight:finish:side:punch_arm",
                phase="finish",
                name="出拳击打手臂充分伸展",
                description="击打瞬间手臂伸展达标",
                view="side",
                machine_status="pass",
                deduction_points=5.0,
                evidence_frame=3,
            ),
        ]
    viol_n = sum(1 for c in checks if c["effective_status"] == "violation")
    pass_n = sum(1 for c in checks if c["effective_status"] == "pass")
    unable_n = sum(1 for c in checks if c["effective_status"] == "unable")
    rev_n = sum(1 for c in checks if c["needs_review"])
    ded = sum(float(c["applied_deduction"]) for c in checks)
    rule_score = max(0.0, 100.0 - ded) / 100.0
    sim_w = 0.4 if scoring_mode == "hybrid" else (1.0 if scoring_mode == "template_only" else 0.0)
    rule_w = 0.6 if scoring_mode == "hybrid" else (1.0 if scoring_mode == "rules_only" else 0.0)
    if scoring_mode == "rules_only":
        final_score = rule_score
    elif scoring_mode == "template_only":
        final_score = float(similarity_score or 0.0)
    else:
        final_score = sim_w * float(similarity_score or 0.0) + rule_w * rule_score
    return {
        "scoring_mode": scoring_mode,
        "stance": "left",
        "similarity_weight": sim_w,
        "rule_weight": rule_w,
        "default_deduction": 5.0,
        "similarity_score": similarity_score,
        "rule_score": rule_score,
        "combined_score": final_score,
        "combined_percent": round(final_score * 100),
        "violation_count": viol_n,
        "pass_count": pass_n,
        "unable_count": unable_n,
        "needs_review_count": rev_n,
        "total_deduction_points": ded,
        "actions": [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": similarity_score,
                "rule_score": rule_score,
                "final_score": final_score,
                "total_deduction_points": ded,
                "violation_count": viol_n,
                "pass_count": pass_n,
                "unable_count": unable_n,
                "needs_review_count": rev_n,
                "checks": checks,
                "shared_action_record": _make_shared_record("front_straight"),
            }
        ],
    }


def test_shared_status_tokens_and_practice_isolation():
    """扩展考试三态/复核令牌同时不破坏练习模型对非法状态的隔离与守恒。"""
    assert STATUS_LABELS["violation"] == "违规扣分"
    assert STATUS_LABELS["pass"] == "通过"
    assert STATUS_LABELS["unable"] == "暂无法判断"
    assert REVIEW_LABELS["adjudicated_violation"] == "考官判违规"
    assert REVIEW_LABELS["adjudicated_pass"] == "考官判通过"
    assert SCORING_MODE_LABELS["rules_only"] == "纯规则扣分"
    for key in ("candidate", "not_observed", "unable", "revoked", "violation", "pass"):
        assert {"fg", "bg", "border", "text"} <= set(STATUS_STYLE[key])
    assert STATUS_STYLE["violation"]["fg"] != STATUS_STYLE["pass"]["fg"]

    practice_rec = make_html_test_record()
    practice_rec["result"]["checks"][0]["status"] = "violation"
    practice_model = build_report_model(practice_rec)
    assert practice_model.report_mode == "practice"
    assert practice_model.exam_score_summary is None
    assert practice_model.action_sections == ()
    assert practice_model.checks == practice_model.all_checks
    assert practice_model.counts.verify_conservation()
    assert practice_model.unable_checks[0].id == "front_straight:start:front:stance_elbow"


@pytest.mark.parametrize(
    ("mode", "sim_score", "expected_sim_pct", "expected_text_marker"),
    [
        ("rules_only", None, None, "纯规则扣分"),
        ("hybrid", 0.85, 85.0, "模板相似度 + 规则扣分"),
        ("template_only", 0.90, 90.0, "纯模板相似度"),
    ],
)
def test_exam_model_and_text_across_three_scoring_modes(
    mode: str, sim_score: float | None, expected_sim_pct: float | None, expected_text_marker: str
):
    """单动作考试模型与纯文本在三种计分模式下正确计算摘要且零练习禁用文案。"""
    checks = [] if mode == "template_only" else None
    payload = _make_single_exam_scoring(
        scoring_mode=mode, checks=checks, similarity_score=sim_score
    )
    model = build_exam_report_model(
        payload,
        student_id="2026001",
        student_name="李考生",
        student_class="散打一班",
        exam_run_id="exam_run_01",
        attempt_index=2,
        created_at_utc="2026-12-01T08:00:00+00:00",
    )
    assert isinstance(model, NormalizedReportModel)
    assert model.report_mode == "exam"
    assert model.counts.verify_conservation()
    assert model.header.student_class == "散打一班"
    assert model.header.exam_run_id == "exam_run_01"
    assert model.header.attempt_index == 2
    assert len(model.action_sections) == 1
    assert isinstance(model.action_sections[0], ActionReportSection)
    assert isinstance(model.exam_score_summary, ExamScoreSummary)
    assert model.exam_score_summary.scoring_mode == mode
    assert model.exam_score_summary.similarity_percent == expected_sim_pct
    assert model.checks == model.all_checks

    html_out = render_exam_html(model)
    text_out = render_report_text(model)
    raw_text_out = render_report_text(payload)
    assert expected_text_marker in html_out
    assert expected_text_marker in text_out
    assert expected_text_marker in raw_text_out
    for forbidden in _PRACTICE_ONLY_PHRASES:
        assert forbidden not in html_out
        assert forbidden not in text_out
    if mode == "rules_only":
        assert "免模板" in html_out
        assert "免模板" in text_out
    else:
        assert "85.0 分" in html_out or "90.0 分" in html_out


def test_multi_action_exam_scoping_subscores_and_issue_grouping():
    """多动作考试按动作分区展示子分，重名 check_id 不冲突且跨动作绝不误合并。"""
    c_a_stance = _make_exam_check(
        "stance:start:front:stance_elbow",
        action="front_straight",
        action_label="前手直拳",
        phase="start",
        machine_status="violation",
        deduction_points=5.0,
        evidence_frame=1,
    )
    c_a_motion = _make_exam_check(
        "front_straight:motion:side:guard_elbow",
        action="front_straight",
        action_label="前手直拳",
        phase="motion",
        name="出拳过程护肘外展",
        machine_status="violation",
        deduction_points=4.0,
        evidence_frame=2,
    )
    c_a_finish = _make_exam_check(
        "front_straight:finish:side:guard_elbow",
        action="front_straight",
        action_label="前手直拳",
        phase="finish",
        name="击打瞬间护肘外展",
        machine_status="violation",
        deduction_points=4.0,
        evidence_frame=3,
    )
    c_b_stance = _make_exam_check(
        "stance:start:front:stance_elbow",
        action="step_straight_combo",
        action_label="上步前后手直拳组合",
        phase="start",
        machine_status="pass",
        deduction_points=5.0,
        evidence_frame=4,
    )
    c_b_motion = _make_exam_check(
        "front_straight:motion:side:guard_elbow",
        action="step_straight_combo",
        action_label="上步前后手直拳组合",
        phase="motion",
        name="出拳过程护肘外展",
        machine_status="violation",
        deduction_points=6.0,
        evidence_frame=5,
    )
    exam_scoring = {
        "scoring_mode": "hybrid",
        "stance": "left",
        "similarity_weight": 0.4,
        "rule_weight": 0.6,
        "similarity_score": 0.82,
        "rule_score": 0.905,
        "combined_score": 0.871,
        "combined_percent": 87,
        "violation_count": 4,
        "pass_count": 1,
        "unable_count": 0,
        "needs_review_count": 0,
        "total_deduction_points": 19.0,
        "actions": [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": 0.80,
                "rule_score": 0.87,
                "final_score": 0.842,
                "total_deduction_points": 13.0,
                "violation_count": 3,
                "pass_count": 0,
                "unable_count": 0,
                "needs_review_count": 0,
                "checks": [c_a_stance, c_a_motion, c_a_finish],
                "timing_diagnostics": [
                    "动作次数和阶段时间统一来自侧面，各机位共用同一份识别结果。"
                ],
            },
            {
                "action": "step_straight_combo",
                "action_label": "上步前后手直拳组合",
                "similarity_score": 0.84,
                "rule_score": 0.94,
                "final_score": 0.900,
                "total_deduction_points": 6.0,
                "violation_count": 1,
                "pass_count": 1,
                "unable_count": 0,
                "needs_review_count": 0,
                "checks": [c_b_stance, c_b_motion],
                "shared_action_record": _make_shared_record("step_straight_combo"),
            },
        ],
    }

    model = build_exam_report_model(exam_scoring, student_id="S2026")
    assert len(model.action_sections) == 2
    assert len(model.all_checks) == 5
    assert len({c.id for c in model.all_checks}) == 5
    assert model.counts.verify_conservation()

    # 同名段跨动作不能误合并；同动作 motion+finish 应正常合并并累加扣分。
    grouped = group_action_issues(model.candidate_checks, model.header.action)
    assert len(grouped) == 3
    a_guard_card = next(
        g for g in grouped if g.action == "front_straight" and g.code == "guard_elbow"
    )
    b_guard_card = next(
        g for g in grouped if g.action == "step_straight_combo" and g.code == "guard_elbow"
    )
    assert len(a_guard_card.members) == 2
    assert a_guard_card.applied_deduction == 8.0
    assert b_guard_card.applied_deduction == 6.0

    html_out = render_exam_html(model)
    assert "动作 1：前手直拳" in html_out
    assert "动作 2：上步前后手直拳组合" in html_out
    assert "动作综合分：<strong>84.2 分</strong>" in html_out
    assert "动作综合分：<strong>90.0 分</strong>" in html_out
    assert "扣 8 分" in html_out
    assert "扣 6 分" in html_out


def test_review_overrides_and_unable_death_reason_preserved():
    """验证违规扣分、撤销还分、考官改判违规/通过及 unable 死因与待复核提示完整保留。"""
    checks = [
        _make_exam_check(
            "stance:start:front:stance_elbow",
            phase="start",
            name="开始实战式前肘角",
            machine_status="violation",
            effective_status="pass",
            deduction_points=5.0,
            applied_deduction=0.0,
            review={
                "status": "revoked",
                "note": "镜头视角偏斜造成误判 <script>alert(1)</script>",
                "reviewer": "王考官",
            },
            evidence_frame=1,
        ),
        _make_exam_check(
            "front_straight:motion:side:guard_elbow",
            phase="motion",
            name="过程后手护肘外展",
            description="侧面有效帧不足（3/20帧）",
            machine_status="unable",
            effective_status="violation",
            deduction_points=7.0,
            applied_deduction=7.0,
            needs_review=False,
            review={"status": "adjudicated_violation", "note": "视频可见明显外展"},
            evidence_frame=2,
        ),
        _make_exam_check(
            "front_straight:finish:side:shoulder_level",
            phase="finish",
            name="击打高度与肩平齐",
            description="肩点偶发遮挡",
            machine_status="unable",
            effective_status="pass",
            deduction_points=5.0,
            applied_deduction=0.0,
            needs_review=False,
            review={"status": "adjudicated_pass", "note": "人工核实高度达标"},
            evidence_frame=3,
        ),
        _make_exam_check(
            "stance:end:front:stance_knee",
            phase="end",
            name="结束实战式双膝微屈",
            description="结束实战式左膝关键点被遮挡（有效帧 1/15），需人工核对",
            machine_status="unable",
            effective_status="unable",
            deduction_points=5.0,
            applied_deduction=0.0,
            needs_review=True,
            skip_reason="insufficient_valid_frames",
            evidence_frame=4,
        ),
    ]
    payload = _make_single_exam_scoring(
        scoring_mode="rules_only", checks=checks, similarity_score=None
    )
    model = build_exam_report_model(payload, student_id="S009")

    assert model.counts.verify_conservation()
    assert model.counts.candidate_count == 1
    assert model.counts.revoked_count == 1
    assert model.counts.not_observed_count == 1
    assert model.counts.unable_count == 1
    assert model.exam_score_summary is not None
    assert model.exam_score_summary.total_deduction_points == 7.0
    # 纯撤销阶段在考试时间线中应计入通过（✓）而非空态（—）
    assert model.phases[0].segment == "stance" and model.phases[0].phase == "start"
    assert model.phases[0].not_observed_count == 1
    assert model.phases[0].candidate_count == 0 and model.phases[0].unable_count == 0

    html_out = render_exam_html(model)
    assert "<!-- Stage 01: 开始实战式 -->" in html_out
    stage1_chunk = html_out.split("<!-- Stage 01: 开始实战式 -->", 1)[1].split("<!-- Stage 02:", 1)[
        0
    ]
    assert ">✓<" in stage1_chunk and ">—<" not in stage1_chunk
    text_out = render_report_text(model)
    for expected in (
        "违规扣分：<strong>1</strong>项",
        "通过：<strong>1</strong>项",
        "暂无法判断：<strong>1</strong>项",
        "已撤销违规：<strong>1</strong>项",
        "检查项总计：<strong>4</strong>项 (守恒)",
        "扣 7 分",
        "考官判违规",
        "考官判通过",
        "已撤销（原扣 -5分 → 0分）",
        "待复核",
        "结束实战式左膝关键点被遮挡（有效帧 1/15），需人工核对",
        "王考官",
        "镜头视角偏斜造成误判",
        "&lt;script&gt;alert(1)&lt;/script&gt;",
        "视频可见明显外展",
        "人工核实高度达标",
        "前手肘角：中位 72.0°（范围 68.0°～76.0°）",
    ):
        assert expected in html_out
    assert "通过：<strong>2</strong>项" not in html_out
    assert "<script" not in html_out
    assert "扣 -7分" in text_out or "-7分" in text_out
    assert model.candidate_checks[0].essential_lines == (
        "前手肘角：中位 72.0°（范围 68.0°～76.0°）",
    )
    assert model.candidate_checks[0].detail_lines == ("观察机位：正面",)
    assert model.candidate_checks[0].audit_lines
    for expected_txt in (
        "考官判违规",
        "考官判通过",
        "已撤销",
        "结束实战式左膝关键点被遮挡（有效帧 1/15），需人工核对",
        "王考官",
        "镜头视角偏斜造成误判",
        "视频可见明显外展",
        "人工核实高度达标",
        "前手肘角：中位 72.0°（范围 68.0°～76.0°）",
        "依据：",
        "必要测量数据：",
        "详细数据：",
        "复核记录：",
    ):
        assert expected_txt in text_out


def test_explicit_video_paths_embeds_images_and_atomic_export(tmp_path: Path):
    """显式传入正侧 video_paths 时嵌入 violation 与 unable 诊断帧并支持原子导出。"""
    front_vid = make_dummy_video(tmp_path / "front_exam.avi", width=160, height=120, frames=8)
    side_vid = make_dummy_video(tmp_path / "side_exam.avi", width=160, height=120, frames=8)

    assert resolve_explicit_video_path({"front": front_vid}, "front") == front_vid
    assert resolve_explicit_video_path({"front": tmp_path / "absent.avi"}, "front") is None
    assert resolve_explicit_video_path({"front": tmp_path}, "front") is None
    assert (
        resolve_record_video_path(
            None, "", "side", {}, video_paths={"front": str(front_vid), "side": side_vid}
        )
        == side_vid
    )
    symlink_vid = tmp_path / "sym_front.avi"
    try:
        symlink_vid.symlink_to(front_vid)
        assert resolve_explicit_video_path({"front": symlink_vid}, "front") is None
    except OSError:
        pass

    payload = _make_single_exam_scoring(scoring_mode="hybrid", similarity_score=0.88)
    html_out = render_exam_html(
        payload,
        video_paths={"front": front_vid, "side": side_vid},
        student_id="2026088",
        student_name="赵考生",
        max_image_edge=160,
    )
    assert html_out.count("data:image/jpeg;base64,") >= 3
    assert "侧面观测画面" in html_out
    assert "正面未能判定的取帧" in html_out
    assert "未提供原录像文件" not in html_out

    capped = render_exam_html(
        payload, video_paths={"front": front_vid, "side": side_vid}, max_images=1
    )
    assert capped.count("data:image/jpeg;base64,") == 1
    assert "图片数量已达上限" in capped

    out_file = tmp_path / "exports" / "exam_report.html"
    exported = export_exam_html(
        payload,
        out_file,
        video_paths={"front": front_vid, "side": side_vid},
        student_id="2026088",
    )
    assert exported == out_file
    assert out_file.is_file()
    assert "散打考试评定图文报告" in out_file.read_text(encoding="utf-8")

    bad_target = tmp_path / "report.txt"
    bad_target.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match=".html"):
        export_exam_html(payload, bad_target)
    assert bad_target.read_text(encoding="utf-8") == "keep"

    trap_html = tmp_path / "trap.html"
    trap_html.write_text("video_stub", encoding="utf-8")
    with pytest.raises(ValueError, match="原视频"):
        export_exam_html(payload, trap_html, video_paths={"front": trap_html})


def test_exam_html_xss_path_desensitization_and_practice_regression():
    """验证考试 HTML 严格防 XSS/脱敏/离线，且练习文本/HTML 入口零回归。"""
    payload = _make_single_exam_scoring(scoring_mode="hybrid")
    payload["actions"][0]["checks"][0]["description"] = (
        r"<script>alert(1)</script> D:\Secret\exam_clip.mp4 /home/ubuntu/private.avi"
    )
    payload["actions"][0]["checks"][0]["review"] = {
        "status": "confirmed",
        "note": '"><img src=x onerror=alert(1)>',
        "reviewer": r"C:\Users\examiner\info.txt",
    }
    html_out = render_exam_html(
        payload,
        student_id="<script>id</script>",
        student_name='"><svg onload=alert(1)>',
        student_class="<b>一班</b>",
    )
    scrubbed = html_out.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in scrubbed and "https://" not in scrubbed
    assert "@media print" in html_out and "A4 portrait" in html_out
    assert "[已脱敏路径]" in html_out
    assert r"D:\Secret" not in html_out and "/home/ubuntu" not in html_out

    class _Audit(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.bad: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in {"script", "iframe", "img"}:
                self.bad.append(tag)
            for k, _ in attrs:
                if k.lower().startswith("on"):
                    self.bad.append(k)

    audit = _Audit()
    audit.feed(html_out)
    assert audit.bad == []

    # 练习入口与旧行为零回归
    practice_rec = deepcopy(make_synthetic_record())
    practice_html = render_html_report(practice_rec)
    assert "散打学生练习分析图文报告" in practice_html
    assert "不计算成绩分值" in practice_html
    assert render_report_text(practice_rec) == format_report(practice_rec)
    practice_model = build_report_model(practice_rec)
    assert "散打动作问题说明（不打分）" in render_report_text(practice_model)
    with pytest.raises(TypeError):
        render_report_text("not_a_model")  # type: ignore[arg-type]


def test_score_exam_to_report_model_preserves_event_times_and_real_l3_html():
    """真实 score_exam -> build_exam_report_model 保留共用事件时间戳，且 HTML 无 0/0 帧或未知规格误报。"""
    from threading import Event
    from core.evaluation import ExamScoringConfig, score_exam
    from core.pose import Pose33RawSeries
    from tests.test_rule_evidence_entries import _paired_views

    views = _paired_views()
    cfg = ExamScoringConfig(
        actions=("step_straight_combo",), stance="left", scoring_mode="rules_only"
    )
    res = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        cfg,
        raw_series=lambda v, **_k: Pose33RawSeries(
            views[Path(v).stem]["landmarks"],
            {
                "fps": 30.0,
                "width": 720,
                "height": 720,
                "frame_count": len(views[Path(v).stem]["frames"]),
                "start_frame": 0,
            },
        ),
        stop_evt=Event(),
    )
    model = build_exam_report_model(res.exam_scoring)
    joined = "\n".join(model.action_sections[0].timing_diagnostics)
    assert "共用事件1：" in joined and "共用事件2：" in joined
    assert "未保存逐次动作时间" not in joined
    html_single = render_exam_html(model)
    assert "0/0" not in html_single and "未知规格" not in html_single
    assert all("不能称为双视角一致" not in c.measurements_summary for c in model.all_checks)

    # 兼容仅含 views/timingSource 的 timing_diagnostics 形状
    td_only = build_exam_report_model(
        {
            "scoring_mode": "rules_only",
            "combined_percent": 100,
            "actions": [
                {
                    "action": "front_straight",
                    "final_score": 1.0,
                    "checks": [],
                    "timing_diagnostics": {
                        "timingSource": "side",
                        "views": {
                            "side": {
                                "timingSource": "own_view",
                                "eventDetails": [
                                    {
                                        "segment": "front_straight",
                                        "start": 0.4,
                                        "peak": 0.6,
                                        "end": 0.8,
                                    }
                                ],
                            }
                        },
                    },
                }
            ],
        }
    )
    assert any("事件1：" in line for line in td_only.action_sections[0].timing_diagnostics)


def test_exam_report_custom_threshold_notice_snapshot_fallback_and_template_only():
    """考试模型、文本与 HTML 在冻结自定义阈值下准确展示提示；默认或 template_only 模式零提示。"""
    from dataclasses import asdict
    from threading import Event
    from core.evaluation import ExamScoringConfig, FeedbackConfig, score_exam
    from core.evaluation.scoring import freeze_exam_rule_config
    from core.pose import Pose33RawSeries
    from core.workflows import ExamCandidate, ExamResultRow, ExamScorebook, build_row_report_model
    from tests.test_rule_evidence_entries import _paired_views

    # 1. 默认与无 rule_config：考试模型、文本与 HTML 均无提示
    default_payload = _make_single_exam_scoring(scoring_mode="rules_only", similarity_score=None)
    assert build_exam_report_model(default_payload).header.custom_threshold_note == ""
    assert "自定义规则参数" not in render_report_text(default_payload)
    assert "custom-threshold-notice" not in render_exam_html(default_payload)

    default_payload["rule_config"] = asdict(FeedbackConfig())
    assert build_exam_report_model(default_payload).header.custom_threshold_note == ""

    # 2. 真实 score_exam() 冻结自定义阈值 -> build_exam_report_model -> 文本 & HTML 一致呈现
    views = _paired_views()
    custom_rule_cfg = FeedbackConfig(stance_elbow_min=86.0, elbow_raise=-0.12)
    frozen_cfg = freeze_exam_rule_config(
        ExamScoringConfig(
            actions=("step_straight_combo",), stance="left", scoring_mode="rules_only"
        ),
        custom_rule_cfg,
    )
    res = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        frozen_cfg,
        raw_series=lambda v, **_k: Pose33RawSeries(
            views[Path(v).stem]["landmarks"],
            {
                "fps": 30.0,
                "width": 720,
                "height": 720,
                "frame_count": len(views[Path(v).stem]["frames"]),
                "start_frame": 0,
            },
        ),
        stop_evt=Event(),
    )
    exam_model = build_exam_report_model(res.exam_scoring, student_id="S2026_81")
    assert exam_model.header.custom_threshold_note == "本次使用自定义规则参数（已调整 2 项）"
    assert exam_model.header.custom_threshold_items == (
        "前手肘角下限：86°（默认 80°）",
        "护手肘低于肩距离：12%（默认 18%）",
    )
    exam_text = render_report_text(exam_model)
    exam_html = render_exam_html(exam_model)
    for out in (exam_text, exam_html):
        assert "本次使用自定义规则参数（已调整 2 项）" in out
        assert "前手肘角下限：86°（默认 80°）" in out
        assert "护手肘低于肩距离：12%（默认 18%）" in out
        for forbidden in _PRACTICE_ONLY_PHRASES:
            assert forbidden not in out
    assert 'class="custom-threshold-notice"' in exam_html

    # 3. exam_scoring 缺失 rule_config 时回退读取 exam_config.rule_config（含 ExamScorebook.exam_config）
    no_snap_scoring = _make_single_exam_scoring(scoring_mode="rules_only", similarity_score=None)
    fallback_model = build_exam_report_model(
        no_snap_scoring,
        exam_config={
            "scoring_mode": "rules_only",
            "rule_config": {"trunk_sagittal_lean_angle": 18.0},
        },
    )
    assert fallback_model.header.custom_threshold_note == "本次使用自定义规则参数（已调整 1 项）"
    assert fallback_model.header.custom_threshold_items == (
        "出拳上体前倾后仰上限：18°（默认 10°）",
    )

    book = ExamScorebook(
        path=None,
        exam_config=ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="rules_only",
            rule_config={"trunk_sagittal_lean_angle": 18.0},
        ),
    )
    row = ExamResultRow(
        candidate=ExamCandidate(1, "S900", "陈考生"),
        status="completed",
        combined_score=0.95,
        combined_percent=95,
        exam_scoring=no_snap_scoring,
    )
    row_model = build_row_report_model(row, scorebook=book)
    assert row_model.header.custom_threshold_items == ("出拳上体前倾后仰上限：18°（默认 10°）",)

    # 4. template_only 模式即使传入 rule_config 也绝不显示规则阈值提示
    tpl_only_scoring = _make_single_exam_scoring(
        scoring_mode="template_only", checks=[], similarity_score=0.92
    )
    tpl_only_scoring["rule_config"] = {"stance_elbow_min": 86.0}
    tpl_model = build_exam_report_model(
        tpl_only_scoring,
        exam_config={"scoring_mode": "template_only", "rule_config": {"stance_elbow_min": 86.0}},
    )
    assert tpl_model.header.custom_threshold_note == ""
    assert tpl_model.header.custom_threshold_items == ()
    assert "自定义规则参数" not in render_report_text(tpl_model)
    assert "custom-threshold-notice" not in render_exam_html(tpl_model)
