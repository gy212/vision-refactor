# -*- coding: utf-8 -*-
"""既有保存记录的 L4 缺测轮次对账与考试复核语义契约测试（Issue #101）。"""

from __future__ import annotations

from copy import deepcopy

import pytest

from core.evaluation.rules.instance_coverage import (
    is_unmeasured_instance,
    reconcile_measurement_instances,
)
from core.reporting import (
    build_exam_report_model,
    build_report_model,
    format_local_datetime,
    format_report,
    render_html_report,
    render_model_html,
    render_report_text,
)
from tests.tk_headless_doubles import headless_tk_modules

ACTION = "step_straight_combo"
FRONT_EXT_ID = "front_straight:finish:front:punch_extension"


def _inst(
    rep: int,
    val: float,
    *,
    passed: bool = True,
    start: float | None = None,
    end: float | None = None,
) -> dict:
    item: dict = {
        "repetition": rep,
        "passed": passed,
        "measured": True,
        "values": [
            {
                "name": "出拳手肘夹角",
                "unit": "度",
                "value": val,
                "exceeded": not passed,
            }
        ],
    }
    if start is not None and end is not None:
        item["startTime"] = start
        item["endTime"] = end
    return item


def _base_stale_check(
    *,
    instances: list[dict],
    verdict_value: float = 180.0,
    verdict_label: str = "各次最高至少",
    exceeded: bool = False,
    status: str = "not_observed",
    reason: str = "各次均达标（出拳手肘夹角各次最高至少 180.0°）（要求 ≥ 168°）",
) -> dict:
    return {
        "id": FRONT_EXT_ID,
        "code": "punch_extension",
        "name": "出拳未伸直",
        "bodyPart": "前拳（左）",
        "segment": "front_straight",
        "segmentLabel": "前手直拳",
        "phase": "finish",
        "phaseLabel": "动作结束瞬间",
        "standard": "出拳打到头时肘部伸直；判定：出拳手肘夹角 ≥ 168°",
        "status": status,
        "review": "pending",
        "reason": reason,
        "measurements": [
            {
                "view": "side",
                "validFrames": len(instances) * 5,
                "totalFrames": 15,
                "violationRatio": 0.5 if exceeded else 0.0,
                "verdictMode": "peak_reach",
                "triggerRatio": 0.3,
                "values": [
                    {
                        "name": "出拳手肘夹角",
                        "unit": "度",
                        "median": verdict_value,
                        "min": verdict_value,
                        "max": verdict_value,
                        "targetText": "≥ 168°",
                        "verdictValue": verdict_value,
                        "verdictLabel": verdict_label,
                        "exceeded": exceeded,
                    }
                ],
                "instances": instances,
            }
        ],
        "evidence": [],
    }


def _exam_payload(shared_phases: list[dict], check: dict) -> dict:
    return {
        "scoring_mode": "rules_only",
        "stance": "left",
        "combined_percent": 100,
        "actions": [
            {
                "action": ACTION,
                "action_label": "上步前后手直拳组合",
                "stance": "left",
                "rule_score": 1.0,
                "final_score": 1.0,
                "shared_action_record": {"phaseInstances": shared_phases},
                "checks": [check],
            }
        ],
    }


def test_saved_record_reconciliation_and_legacy_never_fabricate_reps():
    """旧保存记录若带 sharedActionRecord 与部分逐次记录，L4 对账补齐缺测且不改原入参；无逐次记录则绝不臆造。"""
    shared_phases = [
        {"segment": "front_straight", "phase": "finish", "repetition": r, "start": s, "end": e}
        for r, s, e in ((1, 1.43, 1.57), (2, 3.43, 3.57), (3, 5.43, 5.57))
    ]
    stale_check = _base_stale_check(
        instances=[
            _inst(2, 180.0, start=3.43, end=3.57),
            _inst(3, 180.0, start=5.43, end=5.57),
        ]
    )

    # 1) 练习模型与纯文本对账补齐第 1 次缺测，且不原地篡改入参
    p_rec = {
        "id": "e" * 32,
        "action": ACTION,
        "stance": "left",
        "result": {
            "schemaVersion": 1,
            "sharedActionRecord": {"phaseInstances": shared_phases},
            "checks": [deepcopy(stale_check)],
        },
    }
    p_snapshot = deepcopy(p_rec)
    p_model = build_report_model(p_rec)
    p_chk = p_model.all_checks[0]
    assert p_rec == p_snapshot
    assert [it["repetition"] for it in p_chk.measurements[0]["instances"]] == [1, 2, 3]
    assert is_unmeasured_instance(p_chk.measurements[0]["instances"][0])
    assert p_chk.measurements[0]["instances"][0]["startTime"] == pytest.approx(1.43)
    assert p_chk.measurements[0]["values"][0]["verdictLabel"] == "实测最高至少"
    assert "各次均达标" not in p_chk.reason
    assert "共 3 次，第 1 次" in p_chk.reason and "第 2、3 次实测均达标" in p_chk.reason
    txt = format_report(p_rec)
    assert "各次均达标" not in txt and "共 3 次，第 1 次" in txt
    assert p_rec == p_snapshot

    # 2) 考试模型对账一致，且不原地篡改入参
    exam_payload = _exam_payload(
        shared_phases,
        {
            **deepcopy(stale_check),
            "check_id": FRONT_EXT_ID,
            "machine_status": "pass",
            "effective_status": "pass",
        },
    )
    exam_snapshot = deepcopy(exam_payload)
    e_model = build_exam_report_model(exam_payload)
    e_chk = e_model.all_checks[0]
    assert exam_payload == exam_snapshot
    assert "各次均达标" not in e_chk.reason
    assert "共 3 次，第 1 次" in e_chk.reason and "第 2、3 次实测均达标" in e_chk.reason

    # 3) 历史旧记录缺少逐次 instances 或缺少 sharedActionRecord 时，绝不臆造次数
    legacy_no_inst = deepcopy(stale_check)
    legacy_no_inst["measurements"][0].pop("instances")
    legacy_no_inst["reason"] = "出拳手肘夹角实测中位 180.0°，符合要求（要求 ≥ 168°）"
    reconciled, changed = reconcile_measurement_instances(
        legacy_no_inst["measurements"], shared_phases, segment="front_straight", phase="finish"
    )
    assert changed is False
    assert "instances" not in reconciled[0]

    legacy_rec = {
        "id": "f" * 32,
        "action": ACTION,
        "stance": "left",
        "result": {"schemaVersion": 1, "checks": [deepcopy(legacy_no_inst)]},
    }
    legacy_model = build_report_model(legacy_rec)
    assert legacy_model.all_checks[0].reason == legacy_no_inst["reason"]
    assert "instances" not in legacy_model.all_checks[0].measurements[0]


def test_reconcile_single_measured_rep_upgrades_legacy_peak_label():
    """2–3 次中仅保存 1 次实测的历史记录（原 verdictLabel='最高达'）对账后须统一为 '实测最高达'。"""
    shared_two = [
        {
            "segment": "front_straight",
            "phase": "finish",
            "repetition": 1,
            "start": 1.43,
            "end": 1.57,
        },
        {
            "segment": "front_straight",
            "phase": "finish",
            "repetition": 2,
            "start": 3.43,
            "end": 3.57,
        },
    ]
    stale_single = _base_stale_check(
        instances=[_inst(2, 179.0, start=3.43, end=3.57)],
        verdict_value=179.0,
        verdict_label="最高达",
        reason="出拳手肘夹角最高达 179.0°（要求 ≥ 168°）",
    )

    reconciled, changed = reconcile_measurement_instances(
        stale_single["measurements"], shared_two, segment="front_straight", phase="finish"
    )
    assert changed is True
    assert [it["repetition"] for it in reconciled[0]["instances"]] == [1, 2]
    assert is_unmeasured_instance(reconciled[0]["instances"][0])
    assert reconciled[0]["values"][0]["verdictLabel"] == "实测最高达"

    p_rec = {
        "id": "a" * 32,
        "action": ACTION,
        "stance": "left",
        "result": {
            "schemaVersion": 1,
            "sharedActionRecord": {"phaseInstances": shared_two},
            "checks": [deepcopy(stale_single)],
        },
    }
    p_chk = build_report_model(p_rec).all_checks[0]
    assert p_chk.measurements[0]["values"][0]["verdictLabel"] == "实测最高达"
    assert (
        p_chk.reason
        == "共 2 次，第 1 次未保存该次有效观测（未测到），第 2 次实测达标（出拳手肘夹角实测最高达 179.0°）（要求 ≥ 168°）"
    )

    # 3 次中仅存 1 次实测同样须升级为「实测最高达」
    shared_three = [
        *shared_two,
        {
            "segment": "front_straight",
            "phase": "finish",
            "repetition": 3,
            "start": 5.43,
            "end": 5.57,
        },
    ]
    reconciled3, changed3 = reconcile_measurement_instances(
        stale_single["measurements"], shared_three, segment="front_straight", phase="finish"
    )
    assert changed3 is True
    assert reconciled3[0]["values"][0]["verdictLabel"] == "实测最高达"


def test_exam_reconciliation_uses_machine_status_under_examiner_review():
    """考试历史记录经考官撤销或改判时，对账重算依据须按 machine_status 而非 effective_status 生成。"""
    shared_phases = [
        {"segment": "front_straight", "phase": "finish", "repetition": r, "start": s, "end": e}
        for r, s, e in ((1, 1.43, 1.57), (2, 3.43, 3.57), (3, 5.43, 5.57))
    ]

    # 1) 机判违规（第 1 次缺测、第 2 次违规 140°、第 3 次达标）+ 考官撤销 -> effective_status='pass'
    revoked_check = {
        **_base_stale_check(
            instances=[
                _inst(2, 140.0, passed=False, start=3.43, end=3.57),
                _inst(3, 178.0, passed=True, start=5.43, end=5.57),
            ],
            verdict_value=140.0,
            verdict_label="最高仅",
            exceeded=True,
            status="violation",
            reason="出拳手肘夹角最高仅 140.0°（要求 ≥ 168°；第 2 次未达标）",
        ),
        "check_id": FRONT_EXT_ID,
        "machine_status": "violation",
        "effective_status": "pass",
        "deduction_points": 3.0,
        "applied_deduction": 0.0,
        "review": {"status": "revoked", "reviewer": "张考官", "reason": "实战收拳节奏允许"},
    }
    revoked_model = build_exam_report_model(_exam_payload(shared_phases, revoked_check))
    r_chk = revoked_model.all_checks[0]
    assert r_chk.status == "pass"
    assert r_chk.machine_status == "violation"
    assert r_chk.review == "revoked"
    assert r_chk.review_display == "教师已撤销"
    assert (
        r_chk.reason
        == "第 2 次出拳手肘夹角最高仅 140.0°（要求 ≥ 168°）；另第 1 次未保存该次有效观测（未测到）"
    )
    assert "总体未超标" not in r_chk.reason
    assert "未达违规门槛" not in r_chk.reason
    r_txt = render_report_text(revoked_model)
    r_html = render_model_html(revoked_model)
    assert "已撤销" in r_txt and "最高仅 140.0°" in r_txt and "总体未超标" not in r_txt
    assert "已撤销" in r_html and "张考官" in r_html and "总体未超标" not in r_html

    # 2) 机判通过（第 1 次缺测、第 2、3 次达标）+ 考官人工改判违规 -> effective_status='violation'
    adj_viol_check = {
        **_base_stale_check(
            instances=[
                _inst(2, 180.0, start=3.43, end=3.57),
                _inst(3, 180.0, start=5.43, end=5.57),
            ]
        ),
        "check_id": FRONT_EXT_ID,
        "machine_status": "pass",
        "effective_status": "violation",
        "deduction_points": 3.0,
        "applied_deduction": 3.0,
        "review": {"verdict": "violation", "reviewer": "张考官", "note": "人工复核确认未充分伸直"},
    }
    adj_model = build_exam_report_model(_exam_payload(shared_phases, adj_viol_check))
    a_chk = adj_model.all_checks[0]
    assert a_chk.status == "violation"
    assert a_chk.machine_status == "pass"
    assert a_chk.review == "adjudicated_violation"
    assert "共 3 次，第 1 次未保存该次有效观测（未测到），第 2、3 次实测均达标" in a_chk.reason
    assert "未达标" not in a_chk.reason
    a_html = render_model_html(adj_model)
    assert "第 1 次未保存该次有效观测（未测到）" in a_html
    assert "第 2、3 次实测均达标" in a_html

    # 3) 机判 unable + 考官人工判通过 -> 不对账、保留原机判 unable 说明
    unable_check = {
        **_base_stale_check(
            instances=[_inst(2, 180.0, start=3.43, end=3.57)],
            status="unable",
            reason="侧面：该项测量有效帧不足（0/5帧）；关键点可用情况：左肘0/5帧",
        ),
        "check_id": FRONT_EXT_ID,
        "machine_status": "unable",
        "effective_status": "pass",
        "review": {"verdict": "pass", "reviewer": "张考官", "note": "肉眼复核动作达标"},
    }
    unable_model = build_exam_report_model(_exam_payload(shared_phases, unable_check))
    u_chk = unable_model.all_checks[0]
    assert u_chk.status == "pass"
    assert u_chk.machine_status == "unable"
    assert u_chk.reason == "侧面：该项测量有效帧不足（0/5帧）；关键点可用情况：左肘0/5帧"
    assert [it["repetition"] for it in u_chk.measurements[0]["instances"]] == [2]


def test_practice_history_check_detail_matches_reconciled_report_and_legacy_no_fabrication(
    monkeypatch,
):
    """Tk 练习历史点击单项详情须与文本/HTML 报告一致、保留复核日志与原始存档，且旧记录不臆造次数。"""
    shared_phases = [
        {"segment": "front_straight", "phase": "finish", "repetition": r, "start": s, "end": e}
        for r, s, e in ((1, 1.43, 1.57), (2, 3.43, 3.57), (3, 5.43, 5.57))
    ]
    stale_check = {
        **_base_stale_check(
            instances=[
                _inst(2, 180.0, start=3.43, end=3.57),
                _inst(3, 180.0, start=5.43, end=5.57),
            ]
        ),
        "source": "散打教学规范",
    }
    record = {
        "id": "d" * 32,
        "studentId": "2026001",
        "studentName": "张同学",
        "action": ACTION,
        "stance": "left",
        "createdAt": "2026-12-13T08:00:00Z",
        "result": {
            "schemaVersion": 1,
            "sharedActionRecord": {"phaseInstances": shared_phases},
            "checks": [deepcopy(stale_check)],
            "reviewHistory": [
                {
                    "checkId": FRONT_EXT_ID,
                    "after": "confirmed",
                    "teacher": "李教练",
                    "reason": "现场已核对第一拳遮挡",
                    "at": "2026-12-13T08:05:00Z",
                }
            ],
        },
    }
    snapshot = deepcopy(record)

    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_history") as ((hist_mod,), _):
        detail = hist_mod.check_detail_text(record, record["result"]["checks"][0])
        assert record == snapshot
        assert "各次均达标" not in detail
        expected_reason = (
            "共 3 次，第 1 次未保存该次有效观测（未测到），第 2、3 次实测均达标"
            "（出拳手肘夹角实测最高至少 180.0°）（要求 ≥ 168°）"
        )
        assert f"依据：{expected_reason}" in detail
        assert "未测到轮次：第 1 次（1.43s–1.57s）未保存该次有效观测" in detail
        assert "第 1 次（1.43s–1.57s）：未保存该次有效观测（未测到）" in detail
        assert "第 2 次（3.43s–3.57s）：180.0°（达标）" in detail
        assert "第 3 次（5.43s–5.57s）：180.0°（达标）" in detail
        assert format_local_datetime("2026-12-13T08:05:00Z") in detail
        assert "由 李教练 复核为「已确认」；原因：现场已核对第一拳遮挡" in detail

        txt = format_report(record)
        html = render_html_report(record)
        assert expected_reason in txt and "各次均达标" not in txt
        assert expected_reason in html and "各次均达标" not in html
        assert record == snapshot

        # 无逐次信息旧记录传给历史详情：保持原依据，不臆造轮次
        legacy_check = deepcopy(stale_check)
        legacy_check["measurements"][0].pop("instances")
        legacy_check["reason"] = "出拳手肘夹角实测中位 180.0°，符合要求（要求 ≥ 168°）"
        legacy_rec = {
            "id": "e" * 32,
            "action": ACTION,
            "stance": "left",
            "result": {"schemaVersion": 1, "checks": [legacy_check]},
        }
        legacy_snap = deepcopy(legacy_rec)
        legacy_detail = hist_mod.check_detail_text(legacy_rec, legacy_check)
        assert legacy_rec == legacy_snap
        assert f"依据：{legacy_check['reason']}" in legacy_detail
        assert "未测到轮次" not in legacy_detail
        assert "第 1 次" not in legacy_detail
