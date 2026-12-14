# -*- coding: utf-8 -*-
"""考试复核回填完整性保护、空明细扣分冲突、单位制综合分补全与共用汇总测试。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
import pytest

from core.evaluation import (
    recalculate_exam_scores,
    summarize_exam_action_scores,
    unit_score_to_percent,
)
from core.workflows.exam import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    export_exam_batch_html,
    load_exam_session,
    write_scorebook_xlsx,
)
from core.workflows.exam.review_recalc import recalculate_exam_scoring_checked
from core.workflows.exam.scoring_integrity import has_empty_checks_score_conflict


def _check_dict(
    check_id: str,
    name: str,
    *,
    status: str = "pass",
    deduction: float = 20.0,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "name": name,
        "standard": f"{name}标准",
        "description": f"{name}标准",
        "machine_status": status,
        "effective_status": status,
        "deduction_points": deduction,
        "applied_deduction": deduction if status == "violation" else 0.0,
        "needs_review": status == "unable",
        "skip_reason": "",
        "reason": "未达标" if status == "violation" else "",
        "review": None,
    }


def _make_two_action_scoring(
    *,
    mode: str = "rules_only",
    front_c1_status: str = "pass",
    front_deduction: float = 20.0,
    front_sim: float | None = None,
    rear_sim: float | None = None,
) -> dict[str, Any]:
    raw_actions: list[dict[str, Any]] = [
        {
            "action": "front_straight",
            "action_label": "前手直拳",
            "similarity_score": front_sim,
            "checks": [
                _check_dict("c1", "前手伸直", status=front_c1_status, deduction=front_deduction),
                _check_dict("c2", "前手收拳", status="pass", deduction=front_deduction),
            ],
        },
        {
            "action": "rear_straight",
            "action_label": "后手直拳",
            "similarity_score": rear_sim,
            "checks": [
                _check_dict("c_rear", "后手伸直", status="pass", deduction=front_deduction),
            ],
        },
    ]
    return recalculate_exam_scores(
        raw_actions,
        scoring_mode=mode,  # type: ignore[arg-type]
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=front_deduction,
        stance="left",
    )


def _write_v1_backfill_case(
    run_dir: Path,
    *,
    examiner_scoring: dict[str, Any],
    result_scoring: dict[str, Any],
    reviews: dict[str, dict[str, dict[str, Any]]],
    run_id: str,
) -> None:
    seg_dir = run_dir / "seg_s1"
    seg_dir.mkdir(parents=True)
    (seg_dir / "result.json").write_text(
        json.dumps({"status": "completed", "result": {"exam_scoring": result_scoring}}),
        encoding="utf-8",
    )
    action_scores = {
        str(act["action_label"]): float(act["final_score"]) for act in examiner_scoring["actions"]
    }
    (run_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": run_id,
                "phase": "paused",
                "roster": [
                    {"order": 1, "student_id": "S001", "name": "甲"},
                    {"order": 2, "student_id": "S002", "name": "乙"},
                ],
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "completed",
                        "segment_id": "seg_s1",
                        "segment_dir": "seg_s1",
                        "scoring_mode": examiner_scoring["scoring_mode"],
                        "similarity_score": examiner_scoring["similarity_score"],
                        "rule_score": examiner_scoring["rule_score"],
                        "combined_score": examiner_scoring["combined_score"],
                        "combined_percent": examiner_scoring["combined_percent"],
                        "violation_count": examiner_scoring["violation_count"],
                        "pass_count": examiner_scoring["pass_count"],
                        "unable_count": examiner_scoring["unable_count"],
                        "needs_review_count": examiner_scoring["needs_review_count"],
                        "total_deduction_points": examiner_scoring["total_deduction_points"],
                        "action_scores": action_scores,
                        "exam_scoring": None,
                        "reviews": reviews,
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


def test_backfill_review_failure_preserves_examiner_override_and_other_students(
    tmp_path: Path,
) -> None:
    """回填已保存复核失败时，已完成行必须保留考官改判分/扣分统计/复核记录且不影响他生保存。"""
    # 1. 正向改判（机判通过 100 → 考官改判违规 90）
    machine_pass = _make_two_action_scoring(mode="rules_only", front_c1_status="pass")
    reviews_to_viol = {"front_straight": {"c1": {"verdict": "violation", "note": "人工判违规"}}}
    examiner_90 = recalculate_exam_scores(
        machine_pass["actions"],
        scoring_mode="rules_only",
        default_deduction=20.0,
        reviews=reviews_to_viol,
        stance="left",
    )
    assert machine_pass["combined_percent"] == 100 and examiner_90["combined_percent"] == 90

    # 2. 反向改判（机判违规 90 → 考官改判通过 100）
    machine_viol = _make_two_action_scoring(mode="rules_only", front_c1_status="violation")
    reviews_to_pass = {"front_straight": {"c1": {"verdict": "pass", "note": "人工判通过"}}}
    examiner_100 = recalculate_exam_scores(
        machine_viol["actions"],
        scoring_mode="rules_only",
        default_deduction=20.0,
        reviews=reviews_to_pass,
        stance="left",
    )
    assert machine_viol["combined_percent"] == 90 and examiner_100["combined_percent"] == 100

    # 3. hybrid 模式下正向改判（机判 94 → 考官改判违规 88）
    hybrid_pass = _make_two_action_scoring(
        mode="hybrid", front_c1_status="pass", front_sim=0.80, rear_sim=0.90
    )
    hybrid_88 = recalculate_exam_scores(
        hybrid_pass["actions"],
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=20.0,
        reviews=reviews_to_viol,
        stance="left",
    )
    assert hybrid_pass["combined_percent"] == 94 and hybrid_88["combined_percent"] == 88

    failure_cases: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], str]] = []
    for tag, ex_sc, raw_sc, rev in (
        ("override_to_violation", examiner_90, machine_pass, reviews_to_viol),
        ("override_to_pass", examiner_100, machine_viol, reviews_to_pass),
        ("hybrid_override_to_violation", hybrid_88, hybrid_pass, reviews_to_viol),
    ):
        corrupted = deepcopy(raw_sc)
        corrupted["actions"][0]["checks"][1] = "corrupt_str"
        failure_cases.append((tag, ex_sc, corrupted, rev, "exam_scoring.actions[0].checks[1]"))

    # 4. 机判无扣分但 result.json 丢失被复核项（checks=[]），同样不得用 100 分覆盖考官 90 分
    missing_chk = deepcopy(machine_pass)
    missing_chk["actions"][0]["checks"] = []
    failure_cases.append(
        ("missing_reviewed_check", examiner_90, missing_chk, reviews_to_viol, "front_straight.c1")
    )

    for tag, expected_sc, bad_result_sc, rev, expected_warn_token in failure_cases:
        run_dir = tmp_path / tag
        _write_v1_backfill_case(
            run_dir,
            examiner_scoring=expected_sc,
            result_scoring=bad_result_sc,
            reviews=rev,
            run_id=tag,
        )
        loaded = load_exam_session(run_dir)
        r0 = loaded.scorebook.rows[0]
        assert r0.combined_percent == expected_sc["combined_percent"]
        assert r0.combined_score == pytest.approx(expected_sc["combined_score"])
        assert r0.violation_count == expected_sc["violation_count"]
        assert r0.total_deduction_points == pytest.approx(expected_sc["total_deduction_points"])
        assert r0.reviews == rev
        assert r0.exam_scoring is None
        assert any(expected_warn_token in w for w in loaded.warnings)
        assert any(expected_warn_token in w for w in r0.warnings)

        # 另一考生正常提交 93 分并落盘
        loaded.scorebook.update_row(
            loaded.scorebook.rows[1], status="completed", combined_score=0.93, combined_percent=93
        )
        loaded.scorebook.save_session(phase="completed")
        loaded.scorebook.flush()
        assert loaded.scorebook.write_error is None
        loaded.scorebook.close(flush=False)

        # 核对 JSON 与 Excel 均保留考官确认分与扣分统计，且第二人 93 分正常写出
        saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
        assert saved["rows"][0]["combined_percent"] == expected_sc["combined_percent"]
        assert saved["rows"][0]["violation_count"] == expected_sc["violation_count"]
        assert saved["rows"][0]["total_deduction_points"] == pytest.approx(
            expected_sc["total_deduction_points"]
        )
        assert saved["rows"][0]["reviews"] == rev
        assert saved["rows"][0]["exam_scoring"] is None
        assert saved["rows"][1]["combined_percent"] == 93

        wb = load_workbook(run_dir / "成绩汇总.xlsx", data_only=True)
        ws1 = wb["成绩汇总"]
        headers = [c.value for c in next(ws1.iter_rows(min_row=1, max_row=1))]
        assert ws1.cell(row=2, column=5).value == expected_sc["combined_percent"]
        assert (
            ws1.cell(row=2, column=headers.index("违规项数") + 1).value
            == (expected_sc["violation_count"])
        )
        assert ws1.cell(row=2, column=headers.index("总扣分") + 1).value == pytest.approx(
            expected_sc["total_deduction_points"]
        )
        assert ws1.cell(row=3, column=5).value == 93
        ws2 = wb["扣分明细"]
        assert ws2.max_row == 1
        wb.close()

        # 再次打开场次仍稳守考官分数与复核记录
        reloaded = load_exam_session(run_dir)
        rr0 = reloaded.scorebook.rows[0]
        assert rr0.combined_percent == expected_sc["combined_percent"]
        assert rr0.violation_count == expected_sc["violation_count"]
        assert rr0.total_deduction_points == pytest.approx(expected_sc["total_deduction_points"])
        assert rr0.reviews == rev
        assert rr0.exam_scoring is None
        assert any(expected_warn_token in w for w in reloaded.warnings)
        assert reloaded.scorebook.rows[1].combined_percent == 93
        reloaded.scorebook.close(flush=False)

    # 5. 正向对照组：明细完好或仅未复核动作（后手直拳）受损时，均成功回填并保留考官改判 90 分
    for ctrl_tag, damage_rear in (("intact_ctrl", False), ("rear_damaged_ctrl", True)):
        ctrl_dir = tmp_path / ctrl_tag
        ctrl_res = deepcopy(machine_pass)
        if damage_rear:
            ctrl_res["actions"][1]["checks"] = 1
        _write_v1_backfill_case(
            ctrl_dir,
            examiner_scoring=examiner_90,
            result_scoring=ctrl_res,
            reviews=reviews_to_viol,
            run_id=ctrl_tag,
        )
        loaded_ctrl = load_exam_session(ctrl_dir)
        rc0 = loaded_ctrl.scorebook.rows[0]
        assert rc0.combined_percent == 90
        assert rc0.violation_count == 1
        assert rc0.total_deduction_points == pytest.approx(20.0)
        assert rc0.exam_scoring is not None
        assert rc0.exam_scoring["actions"][0]["checks"][0]["effective_status"] == "violation"
        if damage_rear:
            assert "exam_scoring.actions[1].checks" in rc0.exam_scoring.get(
                "corrupted_detail_fields", []
            )
        else:
            assert "corrupted_detail_fields" not in rc0.exam_scoring
        loaded_ctrl.scorebook.close(flush=False)


def test_empty_checks_conflicting_with_recorded_deductions_preserves_score(
    tmp_path: Path,
) -> None:
    """动作 checks=[] 但存在已记录违规/扣分/低于满分规则分时，手动复核、回填与重载均不得抬至满分。"""
    # 1. rules_only：前手 80（violation=1, ded=20, final=0.8）、后手 100 → 综合 90；仅将前手 checks 置 []
    intact = _make_two_action_scoring(mode="rules_only", front_c1_status="violation")
    assert intact["combined_percent"] == 90
    empty_conflict = deepcopy(intact)
    empty_conflict["actions"][0]["checks"] = []

    # 1a. 完整明细对照组保持 90 分
    ctrl_book = ExamScorebook(path=None)
    ctrl_book.restore_rows(
        [
            ExamResultRow(
                candidate=ExamCandidate(1, "S001", "甲"),
                status="completed",
                scoring_mode="rules_only",
                combined_score=0.9,
                combined_percent=90,
                exam_scoring=deepcopy(intact),
            )
        ]
    )
    ctrl_book.apply_review_override(0, "rear_straight", "c_rear", "pass")
    assert ctrl_book.rows[0].combined_percent == 90

    # 1b. v1 快照恢复后仅确认后手通过：前手稳守 80 分，JSON/Excel/重载均稳守 90 分
    run_dir = tmp_path / "empty_checks_manual"
    run_dir.mkdir()
    (run_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "empty_checks_manual",
                "phase": "completed",
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "completed",
                        "scoring_mode": "rules_only",
                        "combined_score": 0.9,
                        "combined_percent": 90,
                        "rule_score": 0.9,
                        "violation_count": 1,
                        "pass_count": 2,
                        "total_deduction_points": 20.0,
                        "action_scores": {"前手直拳": 0.8, "后手直拳": 1.0},
                        "exam_scoring": empty_conflict,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_exam_session(run_dir)
    assert any("exam_scoring.actions[0].checks" in w for w in loaded.warnings)
    loaded.scorebook.apply_review_override(0, "rear_straight", "c_rear", "pass", note="确认原判")
    r0 = loaded.scorebook.rows[0]
    assert r0.combined_percent == 90
    assert r0.violation_count == 1
    assert r0.total_deduction_points == pytest.approx(20.0)
    assert r0.exam_scoring is not None
    assert r0.exam_scoring["actions"][0]["final_score"] == pytest.approx(0.8)

    saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    assert saved["rows"][0]["combined_percent"] == 90
    wb = load_workbook(run_dir / "成绩汇总.xlsx", data_only=True)
    assert wb["成绩汇总"].cell(row=2, column=5).value == 90
    wb.close()
    loaded.scorebook.close(flush=False)

    # 保存重载后再次改判后手（80）与撤销（90），前手始终保分；直接复核受损前手被拒
    reloaded = load_exam_session(run_dir)
    assert reloaded.scorebook.rows[0].combined_percent == 90
    reloaded.scorebook.apply_review_override(0, "rear_straight", "c_rear", "violation", note="改判")
    assert reloaded.scorebook.rows[0].combined_percent == 80
    reloaded.scorebook.apply_review_override(0, "rear_straight", "c_rear", None)
    assert reloaded.scorebook.rows[0].combined_percent == 90
    with pytest.raises(ValueError, match="exam_scoring\\.actions\\[0\\]\\.checks"):
        reloaded.scorebook.apply_review_override(0, "front_straight", "c1", "pass")
    reloaded.scorebook.close(flush=False)

    # 1c. 从 result.json 回填带已有后手复核的空明细冲突记录：同样稳守 90 分
    bf_dir = tmp_path / "empty_checks_backfill"
    _write_v1_backfill_case(
        bf_dir,
        examiner_scoring=intact,
        result_scoring=deepcopy(empty_conflict),
        reviews={"rear_straight": {"c_rear": {"verdict": "pass", "note": "已复核"}}},
        run_id="empty_checks_backfill",
    )
    loaded_bf = load_exam_session(bf_dir)
    assert loaded_bf.scorebook.rows[0].combined_percent == 90
    assert loaded_bf.scorebook.rows[0].violation_count == 1
    assert any("exam_scoring.actions[0].checks" in w for w in loaded_bf.warnings)
    loaded_bf.scorebook.save_session(phase="completed")
    loaded_bf.scorebook.close(flush=False)
    reloaded_bf = load_exam_session(bf_dir)
    assert reloaded_bf.scorebook.rows[0].combined_percent == 90
    reloaded_bf.scorebook.close(flush=False)

    # 2. hybrid 模式空明细冲突（前手 rule=0.80, sim=0.85 → final=0.82；后手 0.96 → 综合 89）
    hybrid_viol = _make_two_action_scoring(
        mode="hybrid", front_c1_status="violation", front_sim=0.85, rear_sim=0.90
    )
    assert hybrid_viol["combined_percent"] == 89
    hybrid_empty = deepcopy(hybrid_viol)
    hybrid_empty["actions"][0]["checks"] = []
    hybrid_book = ExamScorebook(path=None)
    hybrid_book.restore_rows(
        [
            ExamResultRow(
                candidate=ExamCandidate(1, "S001", "甲"),
                status="completed",
                scoring_mode="hybrid",
                combined_score=hybrid_viol["combined_score"],
                combined_percent=89,
                exam_scoring=hybrid_empty,
            )
        ]
    )
    hybrid_book.apply_review_override(0, "rear_straight", "c_rear", "pass")
    assert hybrid_book.rows[0].combined_percent == 89

    # 3. 合法零扣分空列表对照（rules_only、hybrid 与 template_only 均零误报、零多余标记）
    tpl_only = recalculate_exam_scores(
        [
            {"action": "front_straight", "similarity_score": 0.85, "checks": []},
            {"action": "rear_straight", "similarity_score": 0.95, "checks": []},
        ],
        scoring_mode="template_only",
        stance="left",
    )
    tpl_dir = tmp_path / "legit_template_only"
    tpl_dir.mkdir()
    (tpl_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "legit_tpl",
                "phase": "completed",
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "completed",
                        "scoring_mode": "template_only",
                        "combined_score": tpl_only["combined_score"],
                        "combined_percent": tpl_only["combined_percent"],
                        "exam_scoring": tpl_only,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_tpl = load_exam_session(tpl_dir)
    assert loaded_tpl.warnings == []
    assert loaded_tpl.scorebook.rows[0].exam_scoring is not None
    assert "corrupted_detail_fields" not in loaded_tpl.scorebook.rows[0].exam_scoring
    loaded_tpl.scorebook.close(flush=False)

    legit_rules = deepcopy(intact)
    legit_rules["actions"][0]["checks"] = []
    legit_rules["actions"][0]["rule_score"] = 1.0
    legit_rules["actions"][0]["final_score"] = 1.0
    legit_rules["actions"][0]["total_deduction_points"] = 0.0
    legit_rules["actions"][0]["violation_count"] = 0
    legit_book = ExamScorebook(path=None)
    legit_book.restore_rows(
        [
            ExamResultRow(
                candidate=ExamCandidate(1, "S001", "甲"),
                status="completed",
                scoring_mode="rules_only",
                combined_score=1.0,
                combined_percent=100,
                exam_scoring=legit_rules,
            )
        ]
    )
    legit_book.apply_review_override(0, "rear_straight", "c_rear", "violation", note="合法零扣分")
    assert legit_book.rows[0].combined_percent == 90
    assert legit_book.rows[0].exam_scoring is not None
    assert "corrupted_detail_fields" not in legit_book.rows[0].exam_scoring


def test_unit_only_combined_score_retest_consistent_across_book_excel_html_and_recovery(
    tmp_path: Path,
) -> None:
    """v1 重考仅含 0..1 combined_score（0.96 / 0.0）或双空分时，台账/Excel/HTML/Excel降级恢复全链路一致。"""
    cases: tuple[tuple[str, float | None, int, int, int | None], ...] = (
        ("unit_096", 0.96, 2, 96, 96),
        ("unit_000", 0.0, 2, 0, 0),
        ("both_blank", None, 1, 92, None),
    )
    for tag, second_unit, expected_attempt, expected_winner_pct, expected_second_cell in cases:
        run_dir = tmp_path / f"retest_{tag}"
        run_dir.mkdir()
        second_row: dict[str, Any] = {
            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
            "status": "completed",
            "attempt_index": 2,
        }
        if second_unit is not None:
            second_row["combined_score"] = second_unit
        (run_dir / EXAM_SESSION_FILENAME).write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "run_id": tag,
                    "phase": "completed",
                    "roster": [{"order": 1, "student_id": "S001", "name": "甲"}],
                    "rows": [
                        {
                            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                            "status": "completed",
                            "attempt_index": 1,
                            "combined_score": 0.92,
                            "combined_percent": 92,
                        },
                        second_row,
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        loaded = load_exam_session(run_dir)
        rows = loaded.scorebook.rows
        scoring = loaded.scorebook.scoring_rows()
        assert len(scoring) == 1
        assert scoring[0].attempt_index == expected_attempt
        assert scoring[0].combined_percent == expected_winner_pct
        assert rows[0].is_scoring_row is (expected_attempt == 1)
        assert rows[1].is_scoring_row is (expected_attempt == 2)
        assert rows[1].combined_percent == expected_second_cell

        # 导出 Excel 并校验综合分与计分行标记
        xlsx_path = run_dir / "成绩汇总.xlsx"
        write_scorebook_xlsx(xlsx_path, rows)
        wb = load_workbook(xlsx_path, data_only=True)
        ws = wb["成绩汇总"]
        assert ws.cell(row=2, column=5).value == 92
        assert ws.cell(row=2, column=17).value == ("是" if expected_attempt == 1 else "否")
        assert ws.cell(row=3, column=5).value == expected_second_cell
        assert ws.cell(row=3, column=17).value == ("是" if expected_attempt == 2 else "否")
        wb.close()

        # 导出批量 HTML 并校验唯一计分行得分
        html_files = export_exam_batch_html(loaded.scorebook, tmp_path / f"html_{tag}")
        assert len(html_files) == 1
        html_text = html_files[0].read_text(encoding="utf-8")
        assert f"{expected_winner_pct} 分" in html_text
        loaded.scorebook.close(flush=False)

        # 删除 JSON 后仅凭 Excel 降级恢复：仍与台账和 HTML 选中同一计分行及分值
        (run_dir / EXAM_SESSION_FILENAME).unlink()
        degraded = load_exam_session(run_dir)
        d_scoring = degraded.scorebook.scoring_rows()
        assert len(d_scoring) == 1
        assert d_scoring[0].attempt_index == expected_attempt
        assert d_scoring[0].combined_percent == expected_winner_pct
        degraded.scorebook.close(flush=False)

    # 内存直接构造仅有 combined_score 的行写出 Excel/HTML 同样不得留空
    mem_dir = tmp_path / "mem_unit_only"
    mem_dir.mkdir()
    c1 = ExamCandidate(1, "S001", "甲")
    mem_rows = [
        ExamResultRow(
            candidate=c1,
            status="completed",
            attempt_index=1,
            combined_score=0.92,
            combined_percent=92,
        ),
        ExamResultRow(
            candidate=c1,
            status="completed",
            attempt_index=2,
            combined_score=0.0,
            combined_percent=None,
        ),
    ]
    mem_book = ExamScorebook(path=mem_dir / "成绩汇总.xlsx", run_dir=mem_dir)
    mem_book.restore_rows(mem_rows, roster=[c1])
    write_scorebook_xlsx(mem_dir / "成绩汇总.xlsx", mem_book.rows)
    wb_mem = load_workbook(mem_dir / "成绩汇总.xlsx", data_only=True)
    assert wb_mem["成绩汇总"].cell(row=3, column=5).value == 0
    assert wb_mem["成绩汇总"].cell(row=3, column=17).value == "是"
    wb_mem.close()
    mem_book.close(flush=False)


def test_shared_exam_action_summary_matches_recalculate_and_checked_recalc() -> None:
    """常规重算与受损保分重算共用 summarize_exam_action_scores 与 unit_score_to_percent。"""
    assert unit_score_to_percent(0.0) == 0
    assert unit_score_to_percent(0.96) == 96
    assert unit_score_to_percent(0.975) == 98
    assert unit_score_to_percent(1.0) == 100

    intact = _make_two_action_scoring(
        mode="hybrid", front_c1_status="violation", front_sim=0.85, rear_sim=0.90
    )
    summary = summarize_exam_action_scores(intact["actions"])
    for key in (
        "similarity_score",
        "rule_score",
        "combined_score",
        "combined_percent",
        "violation_count",
        "pass_count",
        "unable_count",
        "needs_review_count",
        "total_deduction_points",
    ):
        assert summary[key] == intact[key]

    damaged = deepcopy(intact)
    damaged["actions"][0]["checks"] = 1
    checked = recalculate_exam_scoring_checked(
        damaged,
        reviews={"rear_straight": {"c_rear": {"verdict": "pass"}}},
        target_actions={"rear_straight"},
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=20.0,
        rule_deductions=None,
        stance="left",
    )
    for key in (
        "similarity_score",
        "rule_score",
        "combined_score",
        "combined_percent",
        "violation_count",
        "pass_count",
        "unable_count",
        "needs_review_count",
        "total_deduction_points",
    ):
        assert checked[key] == summary[key]


def test_preserved_sim_unavailable_without_action_label_recalc_and_backfill(
    tmp_path: Path,
) -> None:
    """多动作 hybrid 中受损且缺 action_label 的模板不可用动作：重算与历史回填均不得 KeyError。"""
    base = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "有效姿态覆盖不足，无法计算模板相似度",
                "checks": [
                    _check_dict("c1", "前手伸直", status="violation", deduction=20.0),
                    _check_dict("c2", "前手收拳", status="pass", deduction=20.0),
                ],
            },
            {
                "action": "rear_straight",
                "action_label": "后手直拳",
                "similarity_score": 0.90,
                "checks": [
                    _check_dict("c_rear", "后手伸直", status="pass", deduction=20.0),
                ],
            },
        ],
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=20.0,
        stance="left",
    )
    damaged = deepcopy(base)
    damaged["actions"][0].pop("action_label")
    damaged["actions"][0]["checks"] = "corrupted"

    checked = recalculate_exam_scoring_checked(
        damaged,
        reviews={"rear_straight": {"c_rear": {"verdict": "pass"}}},
        target_actions={"rear_straight"},
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=20.0,
        rule_deductions=None,
        stance="left",
    )
    assert checked["similarity_unavailable"] is True
    assert checked["similarity_unavailable_reason"].startswith("前手直拳：")
    assert checked["combined_percent"] == base["combined_percent"]
    assert checked["actions"][0]["final_score"] == pytest.approx(0.8)

    bf_dir = tmp_path / "sim_unavail_no_label_backfill"
    _write_v1_backfill_case(
        bf_dir,
        examiner_scoring=base,
        result_scoring=deepcopy(damaged),
        reviews={"rear_straight": {"c_rear": {"verdict": "pass", "note": "已复核"}}},
        run_id="sim_unavail_no_label",
    )
    loaded = load_exam_session(bf_dir)
    assert not any("回填失败，已忽略" in w for w in loaded.warnings)
    assert any("exam_scoring.actions[0].checks" in w for w in loaded.warnings)
    r0 = loaded.scorebook.rows[0]
    assert r0.combined_percent == base["combined_percent"]
    assert r0.exam_scoring is not None
    assert r0.exam_scoring["similarity_unavailable_reason"].startswith("前手直拳：")
    loaded.scorebook.close(flush=False)


def test_empty_checks_conflict_detects_hybrid_sim_unavailable_fallback() -> None:
    """hybrid 且 similarity_unavailable=True、rule_score 缺失时，空 checks 低于满分须判冲突防抬分。"""
    conflicted = {
        "action": "front_straight",
        "action_label": "前手直拳",
        "similarity_score": None,
        "similarity_unavailable": True,
        "rule_score": None,
        "final_score": 0.80,
        "checks": [],
    }
    assert has_empty_checks_score_conflict(
        conflicted, scoring_mode="hybrid", similarity_weight=0.4, rule_weight=0.6
    )
    assert has_empty_checks_score_conflict(
        conflicted, scoring_mode="hybrid", similarity_weight=None, rule_weight=None
    )

    legit_full = {**conflicted, "final_score": 1.0}
    assert not has_empty_checks_score_conflict(
        legit_full, scoring_mode="hybrid", similarity_weight=0.4, rule_weight=0.6
    )

    scoring = {
        "scoring_mode": "hybrid",
        "stance": "left",
        "similarity_weight": 0.4,
        "rule_weight": 0.6,
        "effective_similarity_weight": 0.4,
        "effective_rule_weight": 0.6,
        "default_deduction": 20.0,
        "rule_deductions": {},
        "combined_score": 0.88,
        "combined_percent": 88,
        "actions": [
            {
                **conflicted,
                "total_deduction_points": 0.0,
                "violation_count": 0,
                "pass_count": 0,
                "unable_count": 0,
                "needs_review_count": 0,
            },
            {
                "action": "rear_straight",
                "action_label": "后手直拳",
                "similarity_score": 0.90,
                "rule_score": 1.0,
                "final_score": 0.96,
                "total_deduction_points": 0.0,
                "violation_count": 0,
                "pass_count": 1,
                "unable_count": 0,
                "needs_review_count": 0,
                "checks": [_check_dict("c_rear", "后手伸直", status="pass", deduction=20.0)],
            },
        ],
    }
    with pytest.raises(ValueError, match="exam_scoring\\.actions\\[0\\]\\.checks"):
        recalculate_exam_scoring_checked(
            scoring,
            reviews={"rear_straight": {"c_rear": {"verdict": "pass"}}},
            target_actions={"rear_straight"},
            scoring_mode="hybrid",
            similarity_weight=0.4,
            rule_weight=0.6,
            default_deduction=20.0,
            rule_deductions=None,
            stance="left",
        )
