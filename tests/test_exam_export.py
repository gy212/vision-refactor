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


def _build_export_scoring(*, checks: list[dict]) -> dict:
    from core.evaluation.scoring.exam_deductions import recalculate_exam_scores

    return recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "action_label": "正拳",
                "similarity_score": 0.9,
                "checks": checks,
            }
        ],
        scoring_mode="rules_only",
        default_deduction=5.0,
        rule_deductions={},
    )


def test_p0_6_xlsx_blocks_formula_injection_reexport_and_closes_on_error(
    tmp_path, monkeypatch
) -> None:
    """xlsx 导出必须按纯文本阻断公式注入、复核重导无脏行并在保存异常时先关 Workbook 句柄。"""
    import zipfile
    import openpyxl
    from core.evaluation.scoring.exam_deductions import recalculate_exam_scores
    from core.workflows.exam import (
        ExamCandidate,
        ExamResultRow,
        ExamScorebook,
        write_scorebook_xlsx,
    )

    payloads = [
        "=1+1",
        '=CMD|"/C calc"!A0',
        "+SUM(1)",
        "-2+3",
        "@HYPERLINK()",
        '  =HYPERLINK("http://evil")',
    ]
    rows: list[ExamResultRow] = []
    for i, pay in enumerate(payloads, start=1):
        scoring = _build_export_scoring(
            checks=[
                {
                    "check_id": "c1",
                    "name": "出拳",
                    "standard": "出拳伸直",
                    "description": "出拳伸直",
                    "machine_status": "violation",
                    "effective_status": "violation",
                    "deduction_points": 5.0,
                    "applied_deduction": 5.0,
                    "needs_review": False,
                    "skip_reason": "",
                    "reason": "未伸直",
                    "review": None,
                }
            ]
        )
        # 保留原始恶意备注在复核字段中验证 Sheet 2 防注入
        cand = ExamCandidate(
            order=i,
            student_id=pay,
            name=f"{pay}_name",
            class_name=pay,
            note=pay,
        )
        r = ExamResultRow(
            candidate=cand,
            status="completed",
            error_message=pay,
            combined_score=0.95,
            combined_percent=95,
            violation_count=1,
            total_deduction_points=5.0,
            scoring_mode="rules_only",
            exam_scoring=recalculate_exam_scores(
                scoring["actions"],
                scoring_mode="rules_only",
                default_deduction=5.0,
                rule_deductions={},
                reviews={"front_straight": {"c1": {"verdict": "violation", "note": pay}}},
            ),
            reviews={"front_straight": {"c1": {"verdict": "violation", "note": pay}}},
        )
        rows.append(r)

    xlsx_path = tmp_path / "成绩汇总.xlsx"
    write_scorebook_xlsx(xlsx_path, rows)

    for data_only in (False, True):
        wb = openpyxl.load_workbook(xlsx_path, data_only=data_only)
        ws1 = wb.worksheets[0]
        ws2 = wb.worksheets[1]
        for idx, pay in enumerate(payloads, start=2):
            for col in (2, 4, 9, 15):  # 学号、班级、错误信息、备注
                cell = ws1.cell(row=idx, column=col)
                assert cell.value == pay
                assert cell.data_type == "s"
                assert cell.quotePrefix is True
            note_cell = ws2.cell(row=idx, column=13)  # 复核备注
            assert note_cell.value == pay
            assert note_cell.data_type == "s"
            assert note_cell.quotePrefix is True
        wb.close()

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        for name in zf.namelist():
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                xml_text = zf.read(name).decode("utf-8")
                assert "<f>" not in xml_text and "<f " not in xml_text

    # 复核改判后重导，违规明细不得保留脏行
    reexport_dir = tmp_path / "reexport"
    reexport_xlsx = reexport_dir / "成绩汇总.xlsx"
    book = ExamScorebook(path=reexport_xlsx, run_dir=reexport_dir)
    c1 = ExamCandidate(order=1, student_id="S001", name="复核生")
    sc = _build_export_scoring(
        checks=[
            {
                "check_id": "c1",
                "name": "出拳",
                "standard": "出拳伸直",
                "description": "出拳伸直",
                "machine_status": "violation",
                "effective_status": "violation",
                "deduction_points": 5.0,
                "applied_deduction": 5.0,
                "needs_review": False,
                "skip_reason": "",
                "reason": "未伸直",
                "review": None,
            }
        ]
    )
    book.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="completed",
                scoring_mode="rules_only",
                combined_score=0.95,
                combined_percent=95,
                violation_count=1,
                total_deduction_points=5.0,
                exam_scoring=sc,
            )
        ]
    )
    book.flush()
    book.apply_review_override(0, "front_straight", "c1", "pass", note="改判通过")
    wb2 = openpyxl.load_workbook(reexport_xlsx)
    ws_detail = wb2["扣分明细"]
    assert ws_detail.max_row == 2
    assert ws_detail.cell(row=2, column=10).value == "通过"
    assert ws_detail.cell(row=2, column=12).value == "教师已撤销"
    assert float(ws_detail.cell(row=2, column=11).value) == 0.0
    wb2.close()
    book.close(flush=False)

    # Workbook.save 抛异常时必须先关 Workbook 句柄且不残留临时文件
    import pytest

    close_calls: list[str] = []
    orig_close = openpyxl.Workbook.close

    def tracked_close(self) -> None:
        close_calls.append("closed")
        orig_close(self)

    def boom_save(self, filename) -> None:
        raise RuntimeError("save boom")

    monkeypatch.setattr(openpyxl.Workbook, "close", tracked_close)
    monkeypatch.setattr(openpyxl.Workbook, "save", boom_save)
    err_dir = tmp_path / "err_close"
    err_dir.mkdir()
    with pytest.raises(RuntimeError, match="save boom"):
        write_scorebook_xlsx(err_dir / "成绩汇总.xlsx", rows[:1])
    assert close_calls == ["closed"]
    assert list(err_dir.iterdir()) == []


def test_p1_15_unable_reason_prefers_skip_reason_when_description_equals_standard(tmp_path) -> None:
    """unable 检查项在 description == standard 且 reason 为空时，不得用标准正文覆盖 skip_reason。"""
    import openpyxl
    from core.workflows.exam import ExamCandidate, ExamResultRow, write_scorebook_xlsx

    scoring = _build_export_scoring(
        checks=[
            {
                "check_id": "c_unable",
                "name": "步法",
                "standard": "前脚掌着地",
                "description": "前脚掌着地",
                "machine_status": "unable",
                "effective_status": "unable",
                "deduction_points": 5.0,
                "applied_deduction": 0.0,
                "needs_review": True,
                "skip_reason": "missing_landmarks",
                "reason": "",
                "review": None,
            }
        ]
    )
    row = ExamResultRow(
        candidate=ExamCandidate(order=1, student_id="S001", name="甲"),
        status="completed",
        scoring_mode="rules_only",
        unable_count=1,
        needs_review_count=1,
        exam_scoring=scoring,
    )
    xlsx_path = tmp_path / "unable_reason.xlsx"
    write_scorebook_xlsx(xlsx_path, [row])
    wb = openpyxl.load_workbook(xlsx_path)
    ws_detail = wb["扣分明细"]
    assert ws_detail.cell(row=2, column=14).value == "后端缺少所需关键点，暂无法判断"
    wb.close()


def test_p1_18_batch_html_export_isolates_single_candidate_failure(tmp_path) -> None:
    """批量 HTML 导出单人 OSError 时不得中断其余考生，并写入 errors 列表。"""
    from core.workflows.exam import (
        ExamCandidate,
        ExamResultRow,
        ExamScorebook,
        export_exam_batch_html,
    )

    c1 = ExamCandidate(order=1, student_id="2026001", name="张三")
    c2 = ExamCandidate(order=2, student_id="2026002", name="李四")
    c3 = ExamCandidate(order=3, student_id="2026003", name="王五")
    rows = [
        ExamResultRow(candidate=c1, status="completed", combined_score=0.90, combined_percent=90),
        ExamResultRow(candidate=c2, status="completed", combined_score=0.85, combined_percent=85),
        ExamResultRow(candidate=c3, status="completed", combined_score=0.88, combined_percent=88),
    ]
    book = ExamScorebook()
    book.restore_rows(rows)

    batch_dir = tmp_path / "batch_iso"
    batch_dir.mkdir()
    # 预先把李四的目标输出文件名占成目录，诱发 OSError / IsADirectoryError
    (batch_dir / "002_2026002_李四.html").mkdir()

    errors: list[tuple[str, str]] = []
    exported = export_exam_batch_html(book, batch_dir, errors=errors)
    assert [p.name for p in exported] == [
        "001_2026001_张三.html",
        "003_2026003_王五.html",
    ]
    assert len(errors) == 1
    assert "李四" in errors[0][0]
    # 不传 errors 参数保持默认 list[Path] 向下兼容
    batch_dir2 = tmp_path / "batch_compat"
    assert len(export_exam_batch_html(book, batch_dir2)) == 3
