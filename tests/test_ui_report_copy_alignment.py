# -*- coding: utf-8 -*-
"""桌面端提示文案、结果页与 HTML/纯文本报告术语统一性回归测试。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from apps.tk.controllers.exam import ExamController
from apps.tk.controllers.exam_display import phase_label
from apps.tk.controllers.exam_rules import NO_SCOREBOOK_TEXT, retest_refusal
from apps.tk.controllers.practice_analysis import (
    ANALYZING_TEXT,
    DEFAULT_MODEL,
    analysis_error_text,
)
from apps.tk.controllers.recording_status import compare_display
from apps.tk.controllers.ui_copy import (
    RECORDING_ERROR_CODE_LABELS,
    format_recording_error,
    invalid_template_message,
    invalid_templates_message,
    practice_intro_text,
)
from core.recording import SegmentUpdate
from core.reporting import (
    AUDIT_LABELS,
    EXAM_STATUS_FILTER_LABELS,
    PRACTICE_REVIEW_PENDING_LABEL,
    PRACTICE_STATUS_FILTER_LABELS,
    REPORT_SECTION_TITLES,
    REVIEW_LABELS,
    STATUS_LABELS,
    build_exam_report_model,
    format_report,
    format_revision_label,
    render_exam_html,
    render_html_report,
    render_report_text,
)


def _sample_practice_record() -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "id": "copy-align-001",
        "studentId": "202601",
        "studentName": "张同学",
        "action": "lead_straight",
        "stance": "left",
        "createdAt": "2026-12-25T08:00:00Z",
        "expiresAt": "2027-01-25T08:00:00Z",
        "revision": 2,
        "result": {
            "ruleVersion": "sanda-rules-v5.22",
            "backend": "mediapipe",
            "poseVariant": "full",
            "checks": [
                {
                    "id": "lead_straight:motion:front:guard_low",
                    "code": "guard_low",
                    "name": "非出拳手护位偏低",
                    "bodyPart": "护手",
                    "segment": "lead_straight",
                    "phase": "motion",
                    "standard": "护手保持在下颌附近",
                    "source": "散打规范",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "护手低于肩部",
                    "measurements": [],
                    "evidence": [],
                },
                {
                    "id": "stance:start:front:knee_bend",
                    "code": "knee_bend",
                    "name": "膝部微屈",
                    "bodyPart": "下肢",
                    "segment": "stance",
                    "phase": "start",
                    "standard": "双膝自然微屈",
                    "source": "散打规范",
                    "status": "not_observed",
                    "review": "pending",
                    "reason": "屈膝角度达标",
                    "measurements": [],
                    "evidence": [],
                },
                {
                    "id": "stance:end:side:heel_lift",
                    "code": "heel_lift",
                    "name": "后脚跟微抬",
                    "bodyPart": "步法",
                    "segment": "stance",
                    "phase": "end",
                    "standard": "后脚跟保持微抬",
                    "source": "散打规范",
                    "status": "unable",
                    "review": "pending",
                    "reason": "有效帧不足",
                    "measurements": [],
                    "evidence": [],
                },
                {
                    "id": "stance:start:front:revoked_item",
                    "code": "revoked_item",
                    "name": "肩部略耸",
                    "bodyPart": "上肢",
                    "segment": "stance",
                    "phase": "start",
                    "standard": "双肩自然下沉",
                    "source": "散打规范",
                    "status": "candidate",
                    "review": "revoked",
                    "reason": "教师复核撤销",
                    "measurements": [],
                    "evidence": [],
                },
            ],
            "evidence": [],
            "reviewHistory": [],
        },
    }


def _sample_exam_payload() -> dict[str, Any]:
    return {
        "scoring_mode": "rules_only",
        "combined_percent": 90,
        "rule_score": 0.9,
        "similarity_score": None,
        "total_deduction_points": 5.0,
        "violation_count": 1,
        "pass_count": 1,
        "unable_count": 1,
        "needs_review_count": 1,
        "actions": [
            {
                "action": "lead_straight",
                "action_label": "前手直拳",
                "rule_score": 0.9,
                "similarity_score": None,
                "final_score": 0.9,
                "total_deduction_points": 5.0,
                "violation_count": 1,
                "pass_count": 1,
                "unable_count": 1,
                "needs_review_count": 1,
                "checks": [
                    {
                        "id": "lead_straight:motion:front:guard_low",
                        "code": "guard_low",
                        "name": "非出拳手护位偏低",
                        "body_part": "护手",
                        "segment": "lead_straight",
                        "phase": "motion",
                        "standard": "护手保持在下颌附近",
                        "machine_status": "violation",
                        "effective_status": "violation",
                        "deduction_points": 5.0,
                        "applied_deduction": 5.0,
                        "needs_review": False,
                        "reason": "护手偏低",
                        "measurements": [],
                    },
                    {
                        "id": "stance:start:front:knee_bend",
                        "code": "knee_bend",
                        "name": "膝部微屈",
                        "body_part": "下肢",
                        "segment": "stance",
                        "phase": "start",
                        "standard": "双膝自然微屈",
                        "machine_status": "pass",
                        "effective_status": "pass",
                        "deduction_points": 0.0,
                        "applied_deduction": 0.0,
                        "needs_review": False,
                        "reason": "角度达标",
                        "measurements": [],
                    },
                    {
                        "id": "stance:end:side:heel_lift",
                        "code": "heel_lift",
                        "name": "后脚跟微抬",
                        "body_part": "步法",
                        "segment": "stance",
                        "phase": "end",
                        "standard": "后脚跟保持微抬",
                        "machine_status": "unable",
                        "effective_status": "unable",
                        "deduction_points": 5.0,
                        "applied_deduction": 0.0,
                        "needs_review": True,
                        "reason": "有效帧不足",
                        "measurements": [],
                    },
                ],
            }
        ],
    }


def test_desktop_filters_html_and_text_reports_share_canonical_status_labels(headless_tk) -> None:
    """桌面结果页筛选条、概览卡片、HTML 报告与纯文本导出共用 core.reporting 的规范状态标签。"""
    with headless_tk.modules(
        "apps.tk.views.practice_result.check_list",
        "apps.tk.views.practice_result.overview",
    ) as ((check_list_mod, overview_mod), _tcl_error):
        assert tuple(check_list_mod.STATUS_FILTERS) == PRACTICE_STATUS_FILTER_LABELS
        assert tuple(check_list_mod.EXAM_STATUS_FILTERS) == EXAM_STATUS_FILTER_LABELS
        practice_filter_map = dict(check_list_mod.STATUS_FILTERS)
        exam_filter_map = dict(check_list_mod.EXAM_STATUS_FILTERS)
        overview_map = dict(overview_mod._CARDS)

        for key in ("candidate", "not_observed", "unable"):
            assert practice_filter_map[key] == STATUS_LABELS[key]
            assert overview_map[key] == STATUS_LABELS[key]
        assert practice_filter_map["revoked"] == AUDIT_LABELS["revoked"]
        for key in ("violation", "pass", "unable"):
            assert exam_filter_map[key] == STATUS_LABELS[key]

    record = _sample_practice_record()
    practice_html = render_html_report(record)
    practice_text = format_report(record)
    for key in ("candidate", "not_observed", "unable"):
        assert STATUS_LABELS[key] in practice_html
        assert STATUS_LABELS[key] in practice_text
    assert format_revision_label(2) in practice_html
    assert format_revision_label(2) in practice_text
    assert PRACTICE_REVIEW_PENDING_LABEL in practice_html
    assert PRACTICE_REVIEW_PENDING_LABEL in practice_text
    assert REVIEW_LABELS["revoked"] in practice_html
    assert REPORT_SECTION_TITLES["practice_unable"] in practice_text
    assert REPORT_SECTION_TITLES["practice_revoked"] in practice_text
    for forbidden in ("(守恒)", "Rev 2", "候选问题", "未见异常", "未完成判断"):
        assert forbidden not in practice_html
        assert forbidden not in practice_text

    exam_model = build_exam_report_model(_sample_exam_payload(), student_id="S01")
    exam_html = render_exam_html(exam_model)
    exam_text = render_report_text(exam_model)
    for key in ("violation", "pass", "unable"):
        assert STATUS_LABELS[key] in exam_html
        assert STATUS_LABELS[key] in exam_text
    assert "(守恒)" not in exam_html


def test_invalid_template_and_recording_error_copy_have_no_cli_or_raw_codes() -> None:
    """无效模板弹窗引导内置制作模板按钮，录后错误码翻译为纯中文且不泄漏未知英文码。"""
    multi_msg = invalid_templates_message(["bad1.npz", "bad2.npz"], builder_button="制作模板…")
    single_msg = invalid_template_message("bad.npz", builder_button="从视频制作模板…")
    for msg in (multi_msg, single_msg):
        assert "从视频制作模板" in msg
        assert "make_template.py" not in msg
        assert "pose33_v3" not in msg
        assert "--pose" not in msg
    assert "制作模板…" in multi_msg
    assert "从视频制作模板…" in single_msg

    for code, cn_label in RECORDING_ERROR_CODE_LABELS.items():
        upd = SegmentUpdate(
            segment_id="seg", status="failed", message="磁盘不可写", error_code=code
        )
        _lbl, _scores, detail = compare_display(upd)
        assert cn_label in detail
        assert code not in detail

    unknown = SegmentUpdate(
        segment_id="seg",
        status="failed",
        message="请检查磁盘空间",
        error_code="unexpected_internal_code",
    )
    assert compare_display(unknown)[2] == "请检查磁盘空间"
    assert format_recording_error("unexpected_internal_code", "") == "后台处理失败"


def test_practice_and_exam_copy_eliminate_model_mismatch_and_raw_enum_leaks(headless_tk) -> None:
    """练习说明与默认模型一致，考试/诊断/ROI 均不泄漏原始英文状态名。"""
    with headless_tk.modules(
        "apps.tk.views.practice_block",
        "apps.tk.views.practice_result.diagnostics",
        "apps.tk.views.roi_overlay",
    ) as ((block_mod, diag_mod, roi_mod), _tcl_error):
        assert DEFAULT_MODEL in block_mod._INTRO
        assert DEFAULT_MODEL in practice_intro_text(DEFAULT_MODEL)
        assert "MediaPipe Lite" not in block_mod._INTRO
        assert "MediaPipe" not in ANALYZING_TEXT
        assert "MediaPipe" not in analysis_error_text(RuntimeError("boom"))
        assert "unable" not in diag_mod._EXAM_FOOTER

        recorded_texts: list[str] = []

        class _Canvas:
            def configure(self, **_k: Any) -> None:
                pass

            def delete(self, *_a: Any) -> None:
                pass

            def create_rectangle(self, *_a: Any, **_k: Any) -> int:
                return 1

            def create_text(self, *_a: Any, **kw: Any) -> int:
                recorded_texts.append(str(kw.get("text", "")))
                return 2

            def bbox(self, _item: int) -> tuple[int, int, int, int]:
                return (0, 0, 100, 20)

            def tag_lower(self, *_a: Any) -> None:
                pass

            def tag_raise(self, *_a: Any) -> None:
                pass

        overlay = roi_mod.RoiOverlay(_Canvas())
        overlay.update_viewport((640, 480), (640, 480))
        overlay.set_editable(True, (0.1, 0.1, 0.9, 0.9), lambda _r: None)
        assert recorded_texts and "站位框" in recorded_texts[-1]
        assert "ROI" not in recorded_texts[-1]

    row = SimpleNamespace(
        candidate=SimpleNamespace(name="张三"), status="processing", attempt_index=1
    )
    refusal = retest_refusal(row, [row])
    assert refusal is not None and "processing" not in refusal
    assert "双摄主界面点「开始」" not in NO_SCOREBOOK_TEXT

    errors: list[tuple[str, str]] = []
    phases: list[str] = []
    fake_ctrl = SimpleNamespace(
        on_sync=None,
        session=SimpleNamespace(phase="wait_enter"),
        awaiting_dual_start=False,
        is_alive=lambda: True,
        view=SimpleNamespace(
            is_open=lambda: True,
            set_phase=lambda text: phases.append(text),
            error=lambda title, msg: errors.append((title, msg)),
        ),
    )
    ExamController._notify_sync(fake_ctrl)  # type: ignore[arg-type]
    assert phases == [f"阶段：{phase_label('wait_enter')}"]
    assert "wait_enter" not in phases[0]

    assert ExamController.can_import(fake_ctrl) is False  # type: ignore[arg-type]
    assert errors and phase_label("wait_enter") in errors[0][1]
    assert "wait_enter" not in errors[0][1]


def test_overview_zero_needs_review_and_header_simplification() -> None:
    """考试概览在待复核为 0 时仍显示 0 项，头部卡片不再重复展示规则版本与后端。"""
    tk = pytest.importorskip("tkinter")
    from apps.tk.views.practice_result.diagnostics import diagnostics_lines
    from apps.tk.views.practice_result.exam_view_types import ExamScoreBanner
    from apps.tk.views.practice_result.header import HeaderCard
    from apps.tk.views.practice_result.overview import OverviewCards
    from core.reporting import build_report_model

    root = tk.Tk()
    root.withdraw()
    try:
        cards = OverviewCards(root, icons={})
        banner = ExamScoreBanner(
            scoring_mode="rules_only",
            scoring_mode_label="纯规则扣分",
            combined_percent=95,
            rule_percent=95.0,
            total_deduction_points=5.0,
            violation_count=1,
            pass_count=4,
            unable_count=3,
            needs_review_count=0,
            exam_run_id="exam_run_42",
        )
        cards.show_exam(banner)
        assert cards.exam_count_labels["unable"].cget("text") == "0 项"

        model = build_report_model(_sample_practice_record())
        header = HeaderCard(root)
        header.show(model)
        practice_sub = header.sub_var.get()
        assert format_revision_label(2) in practice_sub
        assert model.header.rule_version not in practice_sub
        assert "rev2" not in practice_sub
        assert model.header.backend_description not in practice_sub

        header.show_exam(model, banner)
        exam_sub = header.sub_var.get()
        assert "场次：exam_run_42" in exam_sub
        assert model.header.rule_version not in exam_sub
        assert model.header.backend_description not in exam_sub

        diag_text = "\n".join(diagnostics_lines(model))
        assert model.header.rule_version in diag_text
        assert model.header.backend_description in diag_text
    finally:
        root.destroy()
