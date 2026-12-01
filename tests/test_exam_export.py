# -*- coding: utf-8 -*-
"""考试 Excel（双 Sheet 兼容升级）与单人/批量带图 HTML 报告导出测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import load_workbook
import pytest

from core.workflows import (
    DEDUCTION_DETAIL_HEADERS,
    EXPORT_HEADERS,
    RULE_SUMMARY_HEADERS,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    build_row_report_model,
    export_exam_batch_html,
    export_row_html,
    write_scorebook_xlsx,
)
from tests.test_exam_reporting import _make_exam_check, _make_single_exam_scoring
from tests.test_feedback_report import make_dummy_video


def _sample_row_with_checks(
    tmp_path: Path, *, order: int = 1, sid: str = "2026001", name: str = "张/三:*"
) -> ExamResultRow:
    front_vid = make_dummy_video(tmp_path / f"{order}_front.avi", width=160, height=120, frames=6)
    side_vid = make_dummy_video(tmp_path / f"{order}_side.avi", width=160, height=120, frames=6)
    checks = [
        _make_exam_check(
            "stance:start:front:stance_elbow",
            phase="start",
            name="开始实战式前肘角",
            machine_status="violation",
            effective_status="violation",
            deduction_points=5.0,
            applied_deduction=5.0,
            evidence_frame=1,
        ),
        _make_exam_check(
            "front_straight:motion:side:guard_elbow",
            phase="motion",
            name="后手护肘外展",
            description="侧面有效帧不足（2/18帧）",
            view="side",
            machine_status="unable",
            effective_status="unable",
            deduction_points=5.0,
            applied_deduction=0.0,
            needs_review=True,
            skip_reason="insufficient_valid_frames",
            evidence_frame=2,
        ),
        _make_exam_check(
            "front_straight:finish:side:punch_arm",
            phase="finish",
            name="出拳击打手臂伸展",
            view="side",
            machine_status="violation",
            effective_status="pass",
            deduction_points=5.0,
            applied_deduction=0.0,
            needs_review=False,
            review={"status": "revoked", "verdict": "pass", "note": "视角遮挡已撤销"},
            evidence_frame=3,
        ),
        _make_exam_check(
            "stance:end:front:stance_knee",
            phase="end",
            name="结束实战式双膝微屈",
            view="front",
            machine_status="pass",
            effective_status="pass",
            deduction_points=5.0,
            applied_deduction=0.0,
            needs_review=False,
            evidence_frame=4,
        ),
    ]
    es = _make_single_exam_scoring(scoring_mode="hybrid", checks=checks, similarity_score=0.84)
    return ExamResultRow(
        candidate=ExamCandidate(order, sid, name, "散打一班", "测试备注"),
        status="completed",
        segment_id=f"seg_{order}",
        segment_dir=str(tmp_path / f"seg_{order}"),
        front_score=0.82,
        side_score=0.86,
        combined_score=float(es["combined_score"]),
        combined_percent=int(es["combined_percent"]),
        action_scores={"前手直拳": float(es["actions"][0]["final_score"])},
        scoring_mode="hybrid",
        similarity_score=0.84,
        rule_score=float(es["rule_score"]),
        violation_count=int(es["violation_count"]),
        pass_count=int(es["pass_count"]),
        unable_count=int(es["unable_count"]),
        needs_review_count=int(es["needs_review_count"]),
        total_deduction_points=float(es["total_deduction_points"]),
        exam_scoring=es,
        front_video_path=str(front_vid),
        side_video_path=str(side_vid),
    )


def test_write_scorebook_xlsx_keeps_17_columns_and_adds_rule_summary_and_deduction_sheet(
    tmp_path: Path,
) -> None:
    """Sheet 1 保持 17 列+动作列向下兼容并追加规则汇总列；Sheet 2 精确列出违规、无法判定与已复核项。"""
    v2_row = _sample_row_with_checks(tmp_path, order=1, sid="2026001", name="张三")
    legacy_row = ExamResultRow(
        candidate=ExamCandidate(2, "2026002", "李四", "散打一班"),
        status="completed",
        front_score=0.75,
        side_score=0.85,
        combined_score=0.80,
        combined_percent=80,
        action_scores={"前手直拳": 0.80},
    )
    skipped_row = ExamResultRow(candidate=ExamCandidate(3, "2026003", "王五"), status="skipped")

    out_xlsx = tmp_path / "成绩汇总.xlsx"
    write_scorebook_xlsx(out_xlsx, [v2_row, legacy_row, skipped_row])

    wb = load_workbook(out_xlsx)
    assert wb.sheetnames == ["成绩汇总", "扣分明细"]

    ws1 = wb["成绩汇总"]
    headers1 = [c.value for c in next(ws1.iter_rows(min_row=1, max_row=1))]
    assert headers1[:17] == list(EXPORT_HEADERS)
    assert headers1[17] == "前手直拳分"
    assert headers1[18:] == list(RULE_SUMMARY_HEADERS)

    rows1 = list(ws1.iter_rows(min_row=2, values_only=True))
    assert len(rows1) == 3
    # Row 1: v2_row
    assert rows1[0][0] == 1
    assert rows1[0][1] == "2026001"
    assert rows1[0][4] == v2_row.combined_percent
    assert rows1[0][5] == 82.0
    assert rows1[0][6] == 86.0
    assert rows1[0][16] == "是"
    assert rows1[0][17] == round(v2_row.action_scores["前手直拳"] * 100.0, 1)
    assert rows1[0][18:] == (
        "模板相似度 + 规则扣分",
        84.0,
        95.0,
        5.0,
        1,
        2,
        1,
        1,
    )
    # Row 2: legacy_row 兼容空规则汇总列
    assert rows1[1][4] == 80
    assert rows1[1][17] == 80.0
    assert all(cell in (None, "") for cell in rows1[1][18:])

    ws2 = wb["扣分明细"]
    headers2 = [c.value for c in next(ws2.iter_rows(min_row=1, max_row=1))]
    assert headers2 == list(DEDUCTION_DETAIL_HEADERS)
    rows2 = list(ws2.iter_rows(min_row=2, values_only=True))
    # 仅列出 violation、unable、及已复核（revoked）共 3 条；未复核的 pass 不写入明细
    assert len(rows2) == 3
    by_check = {r[7]: r for r in rows2}
    assert set(by_check) == {"开始实战式前肘角", "后手护肘外展", "出拳击打手臂伸展"}
    assert by_check["开始实战式前肘角"][8:12] == ("违规扣分", "违规扣分", 5.0, None)
    assert by_check["后手护肘外展"][8:12] == ("暂无法判断", "暂无法判断", 0.0, "待复核")
    assert "有效帧不足" in str(by_check["后手护肘外展"][13])
    assert by_check["出拳击打手臂伸展"][8:13] == (
        "违规扣分",
        "通过",
        0.0,
        "教师已撤销",
        "视角遮挡已撤销",
    )
    wb.close()


def test_export_row_and_batch_html_with_video_evidence_and_filename_sanitization(
    tmp_path: Path,
) -> None:
    """L5 单人与批量 HTML 导出透传 video_paths 内嵌证据帧并清理非法文件名字符。"""
    book = ExamScorebook(path=None, run_id="20261201_101500")
    row_ok = _sample_row_with_checks(tmp_path, order=1, sid="2026/001", name='张:三*?"<>|')
    row_retest_old = ExamResultRow(
        candidate=ExamCandidate(2, "2026002", "李四"),
        status="superseded",
        combined_score=0.70,
        combined_percent=70,
        attempt_index=1,
        is_scoring_row=False,
    )
    row_retest_win = _sample_row_with_checks(tmp_path, order=2, sid="2026002", name="李四")
    row_retest_win.attempt_index = 2
    row_pending = ExamResultRow(candidate=ExamCandidate(3, "2026003", "王五"), status="pending")
    book.restore_rows([row_ok, row_retest_old, row_retest_win, row_pending])

    # 未评分考生拒绝生成报告
    with pytest.raises(ValueError, match="尚未完成评定"):
        build_row_report_model(row_pending, scorebook=book)

    single_html = tmp_path / "single.html"
    written = export_row_html(row_ok, single_html, scorebook=book)
    assert written == single_html
    html_text = single_html.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html_text
    assert "20261201_101500" in html_text
    assert "已撤销" in html_text

    batch_dir = tmp_path / "batch_html"
    exported = export_exam_batch_html(book, batch_dir)
    assert len(exported) == 2  # 仅导出 2 位已完成考生（pending 与 superseded 不重复导出）
    names = [p.name for p in exported]
    assert names[0].startswith("001_2026_001_张_三")
    assert names[1] == "002_2026002_李四_第2次.html"
    for p in exported:
        assert p.is_file()
        assert not any(ch in p.name for ch in '<>:"/\\|?*')
