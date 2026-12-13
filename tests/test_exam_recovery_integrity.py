# -*- coding: utf-8 -*-
"""考试历史恢复计分行选行策略、批量导出一致性与受损明细复核/回填完整性保护测试。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any

from openpyxl import Workbook, load_workbook
import pytest

from core.evaluation.scoring.exam_deductions import recalculate_exam_scores
from core.workflows.exam import (
    EXAM_SESSION_FILENAME,
    EXPORT_HEADERS,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    export_exam_batch_html,
    load_exam_session,
    save_exam_session,
)


def _make_dual_action_rules_scoring(*, front_deduction: float = 20.0) -> dict[str, Any]:
    """构造纯规则双动作评分：前手直拳违规扣 front_deduction 分，后手直拳通过。"""
    raw_actions = [
        {
            "action": "front_straight",
            "action_label": "前手直拳",
            "similarity_score": None,
            "checks": [
                {
                    "check_id": "c_front",
                    "name": "前手伸展",
                    "standard": "出拳伸直",
                    "description": "出拳伸直",
                    "machine_status": "violation",
                    "effective_status": "violation",
                    "deduction_points": front_deduction,
                    "applied_deduction": front_deduction,
                    "needs_review": False,
                    "skip_reason": "",
                    "reason": "未伸直",
                    "review": None,
                }
            ],
        },
        {
            "action": "rear_straight",
            "action_label": "后手直拳",
            "similarity_score": None,
            "checks": [
                {
                    "check_id": "c_rear",
                    "name": "后手伸展",
                    "standard": "出拳伸直",
                    "description": "出拳伸直",
                    "machine_status": "pass",
                    "effective_status": "pass",
                    "deduction_points": 5.0,
                    "applied_deduction": 0.0,
                    "needs_review": False,
                    "skip_reason": "",
                    "reason": "",
                    "review": None,
                }
            ],
        },
    ]
    return recalculate_exam_scores(
        raw_actions,
        scoring_mode="rules_only",
        default_deduction=5.0,
        rule_deductions={"c_front": front_deduction},
    )


def _write_legacy_xlsx_without_attempt_col(path: Path, rows: list[list[Any]]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "成绩汇总"
    ws.append(list(EXPORT_HEADERS[:15]))
    for row in rows:
        ws.append(row)
    wb.save(path)
    wb.close()


def test_tied_attempt_index_recovery_preserves_latest_retake_row(tmp_path: Path) -> None:
    """缺少尝试次数的旧 Excel 与 v1 JSON 恢复时并列取最后成功行；显式序号仍按最大序号计分。"""
    # 1. 旧 Excel 缺少“尝试次数/是否计分行”列：68 分在前、92 分在后 -> 保留 92 分计分
    xlsx_dir = tmp_path / "legacy_xlsx"
    xlsx_dir.mkdir()
    _write_legacy_xlsx_without_attempt_col(
        xlsx_dir / "成绩汇总.xlsx",
        [
            [1, "S001", "甲", "一班", 68, 68.0, 68.0, "superseded", "", "", "", "", "", "", ""],
            [1, "S001", "甲", "一班", 92, 92.0, 92.0, "completed", "", "", "", "", "", "", ""],
        ],
    )
    loaded_xlsx = load_exam_session(xlsx_dir)
    r_old, r_new = loaded_xlsx.scorebook.rows
    assert (r_old.combined_percent, r_old.status, r_old.is_scoring_row) == (68, "superseded", False)
    assert (r_new.combined_percent, r_new.status, r_new.is_scoring_row) == (92, "completed", True)
    assert [r.combined_percent for r in loaded_xlsx.scorebook.scoring_rows()] == [92]
    save_exam_session(xlsx_dir, loaded_xlsx.scorebook, phase="completed")
    loaded_xlsx.scorebook.close(flush=False)
    reloaded_xlsx = load_exam_session(xlsx_dir)
    assert [r.combined_percent for r in reloaded_xlsx.scorebook.scoring_rows()] == [92]
    assert reloaded_xlsx.scorebook.rows[0].status == "superseded"
    assert reloaded_xlsx.scorebook.rows[1].is_scoring_row is True
    reloaded_xlsx.scorebook.close(flush=False)

    # 2. 缺少 attempt_index 的旧版 v1 JSON：并列同样保留最后成功行 92 分
    json_dir = tmp_path / "legacy_json"
    json_dir.mkdir()
    (json_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "legacy_json",
                "phase": "completed",
                "roster": [{"order": 1, "student_id": "S001", "name": "甲"}],
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "superseded",
                        "combined_score": 0.68,
                        "combined_percent": 68,
                        "is_scoring_row": False,
                    },
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "completed",
                        "combined_score": 0.92,
                        "combined_percent": 92,
                        "is_scoring_row": True,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_json = load_exam_session(json_dir)
    assert [r.combined_percent for r in loaded_json.scorebook.scoring_rows()] == [92]
    assert loaded_json.scorebook.rows[0].status == "superseded"
    assert loaded_json.scorebook.rows[1].is_scoring_row is True
    loaded_json.scorebook.save_session(phase="completed")
    loaded_json.scorebook.close(flush=False)
    reloaded_json = load_exam_session(json_dir)
    assert [r.combined_percent for r in reloaded_json.scorebook.scoring_rows()] == [92]
    reloaded_json.scorebook.close(flush=False)

    # 3. 显式序号倒序按最大序号胜出；无成功并列取最后一行
    c1 = ExamCandidate(1, "S001", "甲")
    book_exp = ExamScorebook(path=None)
    book_exp.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="completed",
                attempt_index=2,
                combined_score=0.92,
                combined_percent=92,
            ),
            ExamResultRow(
                candidate=c1,
                status="completed",
                attempt_index=1,
                combined_score=0.68,
                combined_percent=68,
            ),
        ]
    )
    assert [r.combined_percent for r in book_exp.scoring_rows()] == [92]
    assert book_exp.rows[0].is_scoring_row is True and book_exp.rows[1].status == "superseded"

    book_fail = ExamScorebook(path=None)
    book_fail.restore_rows(
        [
            ExamResultRow(candidate=c1, status="failed", attempt_index=1, error_message="first"),
            ExamResultRow(candidate=c1, status="failed", attempt_index=1, error_message="second"),
        ]
    )
    assert [r.error_message for r in book_fail.scoring_rows()] == ["second"]
    assert book_fail.rows[0].is_scoring_row is False and book_fail.rows[1].is_scoring_row is True


def test_legacy_xlsx_trailing_blank_completed_does_not_drop_scored_row_in_batch_export(
    tmp_path: Path,
) -> None:
    """缺尝试次数的旧表出现「92 分 completed + 空白分 completed」时，台账标记、scoring_rows 与批量 HTML 报告一致保留 92 分。"""
    # 1. 首行 92 分 completed + 末行空白分 completed -> 保留 92 分且批量导出 1 份报告
    blank_dir = tmp_path / "blank_tail"
    blank_dir.mkdir()
    _write_legacy_xlsx_without_attempt_col(
        blank_dir / "成绩汇总.xlsx",
        [
            [1, "S001", "甲", "一班", 92, 92.0, 92.0, "completed", "", "", "", "", "", "", ""],
            [1, "S001", "甲", "一班", "", "", "", "completed", "", "", "", "", "", "", ""],
        ],
    )
    loaded = load_exam_session(blank_dir)
    assert loaded.scorebook.rows[0].is_scoring_row is True
    assert loaded.scorebook.rows[1].is_scoring_row is False
    scoring = loaded.scorebook.scoring_rows()
    assert len(scoring) == 1 and scoring[0].combined_percent == 92
    html_out = export_exam_batch_html(loaded.scorebook, tmp_path / "html_blank_tail")
    assert len(html_out) == 1
    assert "92" in html_out[0].read_text(encoding="utf-8")
    loaded.scorebook.close(flush=False)

    # 2. 对照：末行有 96 分 completed -> 选 96 分导出；末行 failed -> 仍选 92 分导出
    for tag, second_score, second_status, expected_pct in (
        ("retake_96", 96, "completed", 96),
        ("retake_failed", "", "failed", 92),
    ):
        case_dir = tmp_path / tag
        case_dir.mkdir()
        _write_legacy_xlsx_without_attempt_col(
            case_dir / "成绩汇总.xlsx",
            [
                [1, "S001", "甲", "一班", 92, 92.0, 92.0, "completed", "", "", "", "", "", "", ""],
                [
                    1,
                    "S001",
                    "甲",
                    "一班",
                    second_score,
                    "",
                    "",
                    second_status,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
            ],
        )
        loaded_case = load_exam_session(case_dir)
        assert [r.combined_percent for r in loaded_case.scorebook.scoring_rows()] == [expected_pct]
        exported = export_exam_batch_html(loaded_case.scorebook, tmp_path / f"html_{tag}")
        assert len(exported) == 1
        assert str(expected_pct) in exported[0].read_text(encoding="utf-8")
        loaded_case.scorebook.close(flush=False)


def test_damaged_action_checks_preserve_original_score_on_manual_review_and_reload(
    tmp_path: Path,
) -> None:
    """同考生多动作中一动作 checks 损坏时，复核完好动作与保存重载均不得把 90/95 分抬成 100 分。"""
    # 覆齐两类损坏：checks=1（-20 分→90）与 checks=["corrupt_str"]（-10 分→95）
    cases = (
        ("int_checks", 20.0, 90, 0.8, 1, "exam_scoring.actions[0].checks"),
        ("str_check_item", 10.0, 95, 0.9, ["corrupt_str"], "exam_scoring.actions[0].checks[0]"),
    )
    for tag, ded, expected_pct, expected_front_score, bad_checks, expected_field in cases:
        # 完整对照组保持 90/95
        intact = _make_dual_action_rules_scoring(front_deduction=ded)
        assert intact["combined_percent"] == expected_pct

        corrupted = deepcopy(intact)
        corrupted["actions"][0]["checks"] = bad_checks

        run_dir = tmp_path / f"manual_{tag}"
        run_dir.mkdir()
        (run_dir / EXAM_SESSION_FILENAME).write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "run_id": tag,
                    "phase": "paused",
                    "roster": [
                        {"order": 1, "student_id": "S001", "name": "甲"},
                        {"order": 2, "student_id": "S002", "name": "乙"},
                    ],
                    "rows": [
                        {
                            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                            "status": "completed",
                            "scoring_mode": "rules_only",
                            "combined_score": intact["combined_score"],
                            "combined_percent": expected_pct,
                            "rule_score": intact["rule_score"],
                            "violation_count": 1,
                            "pass_count": 1,
                            "total_deduction_points": ded,
                            "action_scores": {"前手直拳": expected_front_score, "后手直拳": 1.0},
                            "exam_scoring": corrupted,
                        },
                        {
                            "candidate": {"order": 2, "student_id": "S002", "name": "乙"},
                            "status": "pending",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # 1. 恢复后仅确认后手直拳原判 pass：前手直拳仍为原扣分，总分严禁抬至 100
        loaded = load_exam_session(run_dir)
        assert any("S001" in w and expected_field in w for w in loaded.warnings)
        loaded.scorebook.apply_review_override(0, "rear_straight", "c_rear", "pass", note="确认")
        r0 = loaded.scorebook.rows[0]
        assert r0.combined_percent == expected_pct
        assert r0.exam_scoring is not None
        assert r0.exam_scoring["actions"][0]["final_score"] == pytest.approx(expected_front_score)
        assert expected_field in r0.exam_scoring.get("corrupted_detail_fields", [])

        # JSON 与 Excel 均落盘真实 90/95 分
        saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
        assert saved["rows"][0]["combined_percent"] == expected_pct
        wb = load_workbook(run_dir / "成绩汇总.xlsx", data_only=True)
        assert wb["成绩汇总"].cell(row=2, column=5).value == expected_pct
        wb.close()

        # 另一位考生照常回分保存
        loaded.scorebook.update_row(
            loaded.scorebook.rows[1], status="completed", combined_score=0.88, combined_percent=88
        )
        loaded.scorebook.flush()
        loaded.scorebook.close(flush=False)

        # 2. 保存后再重新加载：仍保留损坏标记、原始分值与告警，再次复核仍不抬成 100 分
        reloaded = load_exam_session(run_dir)
        assert any("S001" in w and expected_field in w for w in reloaded.warnings)
        assert reloaded.scorebook.rows[0].combined_percent == expected_pct
        assert reloaded.scorebook.rows[1].combined_percent == 88
        reloaded.scorebook.apply_review_override(0, "rear_straight", "c_rear", None)
        assert reloaded.scorebook.rows[0].combined_percent == expected_pct
        # 尝试复核已损坏的前手直拳本身：拒绝覆盖并指明损坏字段
        with pytest.raises(ValueError, match="exam_scoring\\.actions\\[0\\]\\.checks"):
            reloaded.scorebook.apply_review_override(0, "front_straight", "c_front", "pass")
        assert reloaded.scorebook.rows[0].combined_percent == expected_pct
        reloaded.scorebook.close(flush=False)


def test_result_json_backfill_with_saved_review_and_missing_scores_refuses_inflation(
    tmp_path: Path,
) -> None:
    """回填带已存复核的受损 result.json 不得抬分；缺少可靠分值或顶层损坏时拒绝覆盖并允许他行保存。"""
    # 1. result.json 前手直拳 checks 损坏（checks=1 / ["bad"]），台账已有后手直拳 pass 复核：回填仍为 90/95
    for tag, ded, expected_pct, bad_checks, expected_field in (
        ("bf_int", 20.0, 90, 1, "exam_scoring.actions[0].checks"),
        ("bf_str", 10.0, 95, ["bad_chk"], "exam_scoring.actions[0].checks[0]"),
    ):
        intact = _make_dual_action_rules_scoring(front_deduction=ded)
        corrupted = deepcopy(intact)
        corrupted["actions"][0]["checks"] = bad_checks

        bf_dir = tmp_path / tag
        seg_dir = bf_dir / "seg_1"
        seg_dir.mkdir(parents=True)
        (seg_dir / "result.json").write_text(
            json.dumps({"status": "completed", "result": {"exam_scoring": corrupted}}),
            encoding="utf-8",
        )
        (bf_dir / EXAM_SESSION_FILENAME).write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "run_id": tag,
                    "phase": "paused",
                    "rows": [
                        {
                            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                            "status": "processing",
                            "segment_id": "seg_1",
                            "segment_dir": "seg_1",
                            "reviews": {
                                "rear_straight": {"c_rear": {"verdict": "pass", "note": "已复核"}}
                            },
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        loaded = load_exam_session(bf_dir)
        assert loaded.scorebook.rows[0].combined_percent == expected_pct
        assert any(expected_field in w for w in loaded.warnings)
        # 保存后再加载仍保住 90/95 与损坏事实
        loaded.scorebook.save_session(phase="completed")
        loaded.scorebook.close(flush=False)
        reloaded = load_exam_session(bf_dir)
        assert reloaded.scorebook.rows[0].combined_percent == expected_pct
        reloaded.scorebook.apply_review_override(0, "rear_straight", "c_rear", "pass", note="再确")
        assert reloaded.scorebook.rows[0].combined_percent == expected_pct
        reloaded.scorebook.close(flush=False)

    # 2. 受损动作缺少原始有效分值时：手动复核拒绝覆盖并指明字段，回填拒绝重算并保住 90 分，他行仍可保存
    no_basis_es = deepcopy(_make_dual_action_rules_scoring(front_deduction=20.0))
    no_basis_es["actions"][0]["checks"] = 1
    no_basis_es["actions"][0]["final_score"] = None
    no_basis_dir = tmp_path / "no_basis"
    seg_nb = no_basis_dir / "seg_nb"
    seg_nb.mkdir(parents=True)
    (seg_nb / "result.json").write_text(
        json.dumps({"status": "completed", "result": {"exam_scoring": no_basis_es}}),
        encoding="utf-8",
    )
    (no_basis_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "no_basis",
                "phase": "paused",
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "processing",
                        "segment_id": "seg_nb",
                        "segment_dir": "seg_nb",
                        "reviews": {
                            "rear_straight": {"c_rear": {"verdict": "pass", "note": "已复核"}}
                        },
                    },
                    {
                        "candidate": {"order": 2, "student_id": "S002", "name": "乙"},
                        "status": "pending",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_nb = load_exam_session(no_basis_dir)
    assert loaded_nb.scorebook.rows[0].combined_percent == 90
    assert any("exam_scoring.actions[0].checks" in w for w in loaded_nb.warnings)
    with pytest.raises(ValueError, match="exam_scoring\\.actions\\[0\\]\\.checks"):
        loaded_nb.scorebook.apply_review_override(0, "rear_straight", "c_rear", "pass")
    assert loaded_nb.scorebook.rows[0].combined_percent == 90
    loaded_nb.scorebook.update_row(
        loaded_nb.scorebook.rows[1], status="completed", combined_score=0.93, combined_percent=93
    )
    loaded_nb.scorebook.flush()
    assert loaded_nb.scorebook.write_error is None
    saved_nb = json.loads((no_basis_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    assert saved_nb["rows"][0]["combined_percent"] == 90
    assert saved_nb["rows"][1]["combined_percent"] == 93
    loaded_nb.scorebook.close(flush=False)

    # 3. 合法空 checks=[]（无损坏标记）与顶层 actions=1（拒绝覆盖并指明 exam_scoring.actions）
    legit = _make_dual_action_rules_scoring(front_deduction=20.0)
    legit["actions"][0]["checks"] = []
    legit["actions"][0]["rule_score"] = 1.0
    legit["actions"][0]["final_score"] = 1.0
    legit["actions"][0]["total_deduction_points"] = 0.0
    legit["actions"][0]["violation_count"] = 0
    legit_book = ExamScorebook(path=None)
    legit_book.restore_rows(
        [
            ExamResultRow(
                candidate=ExamCandidate(1, "S001", "甲"),
                status="completed",
                scoring_mode="rules_only",
                combined_score=1.0,
                combined_percent=100,
                exam_scoring=legit,
            )
        ]
    )
    legit_book.apply_review_override(0, "rear_straight", "c_rear", "violation", note="合法空列表")
    assert legit_book.rows[0].combined_percent == 98

    top_bad_dir = tmp_path / "top_bad_actions"
    top_bad_dir.mkdir()
    (top_bad_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "top_bad",
                "phase": "completed",
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "completed",
                        "combined_score": 0.9,
                        "combined_percent": 90,
                        "exam_scoring": {"scoring_mode": "rules_only", "actions": 1},
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_top = load_exam_session(top_bad_dir)
    with pytest.raises(ValueError, match="exam_scoring\\.actions"):
        loaded_top.scorebook.apply_review_override(0, "rear_straight", "c_rear", "pass")
    assert loaded_top.scorebook.rows[0].combined_percent == 90
    loaded_top.scorebook.close(flush=False)


def test_malformed_scoring_containers_warn_on_load_and_do_not_break_background_writer(
    tmp_path: Path,
) -> None:
    """磁盘畸形明细记精确行/字段告警，内存畸形明细不中断后台写盘且严格复核可回滚重试。"""
    # 1. 磁盘恢复畸形 actions=1 / checks=1：告警定位行与字段，另一行正常回分并落盘
    for tag, bad_es, expected_field in (
        ("bad_checks", {"actions": [{"checks": 1}]}, "exam_scoring.actions[0].checks"),
        ("bad_actions", {"actions": 1}, "exam_scoring.actions"),
    ):
        run_dir = tmp_path / f"disk_{tag}"
        run_dir.mkdir()
        (run_dir / EXAM_SESSION_FILENAME).write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "run_id": tag,
                    "phase": "paused",
                    "rows": [
                        {
                            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                            "status": "completed",
                            "combined_score": 0.8,
                            "combined_percent": 80,
                            "exam_scoring": bad_es,
                        },
                        {
                            "candidate": {"order": 2, "student_id": "S002", "name": "乙"},
                            "status": "pending",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        loaded = load_exam_session(run_dir)
        assert any("S001" in w and expected_field in w for w in loaded.warnings)
        assert any(expected_field in w for w in loaded.scorebook.rows[0].warnings)
        loaded.scorebook.update_row(
            loaded.scorebook.rows[1], status="completed", combined_score=0.91, combined_percent=91
        )
        loaded.scorebook.flush()
        assert loaded.scorebook.write_error is None
        saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
        assert saved["rows"][1]["combined_percent"] == 91
        assert (run_dir / "成绩汇总.xlsx").is_file()
        loaded.scorebook.close(flush=False)

    # 2. 内存存在畸形明细时（checks=1 与 actions=1）：普通 flush 与后台线程仍保住 JSON、
    #    暴露 write_error 且线程存活；严格复核失败回滚；更正明细后后台写盘自动恢复并可成功复核。
    for mem_tag, mem_bad_es in (
        ("checks", {"actions": [{"checks": 1}]}),
        ("actions", {"actions": 1}),
    ):
        mem_dir = tmp_path / f"mem_{mem_tag}"
        mem_dir.mkdir()
        c1 = ExamCandidate(1, "S001", "甲")
        c2 = ExamCandidate(2, "S002", "乙")
        book = ExamScorebook(
            path=mem_dir / "成绩汇总.xlsx",
            run_dir=mem_dir,
            run_id=f"mem_{mem_tag}",
            throttle_s=0.02,
        )
        book.restore_rows(
            [
                ExamResultRow(
                    candidate=c1,
                    status="completed",
                    combined_score=0.80,
                    combined_percent=80,
                    exam_scoring=mem_bad_es,
                ),
                ExamResultRow(candidate=c2, status="pending"),
            ],
            roster=[c1, c2],
            run_id=f"mem_{mem_tag}",
        )
        book.update_row(
            book.rows[1],
            status="completed",
            combined_score=0.90,
            combined_percent=90,
            exam_scoring=_make_dual_action_rules_scoring(front_deduction=20.0),
        )
        book.flush()
        assert book.write_error and book.write_error.startswith("scorebook_write_failed:")
        snap_before = (mem_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8")
        assert json.loads(snap_before)["rows"][1]["combined_percent"] == 90

        with pytest.raises(TypeError):
            book.apply_review_override(1, "front_straight", "c_front", "pass", note="应回滚")
        assert book.rows[1].reviews == {}
        assert book.rows[1].combined_percent == 90
        assert (mem_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8") == snap_before

        book.update_row(book.rows[0], exam_scoring=_make_dual_action_rules_scoring())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (
            book.write_error is not None or not (mem_dir / "成绩汇总.xlsx").is_file()
        ):
            time.sleep(0.02)
        assert book.write_error is None
        assert (mem_dir / "成绩汇总.xlsx").is_file()

        book.apply_review_override(1, "front_straight", "c_front", "pass", note="修复后成功")
        assert book.write_error is None
        assert book.rows[1].combined_percent == 100
        assert book.rows[1].reviews["front_straight"]["c_front"]["note"] == "修复后成功"
        book.close(flush=False)
