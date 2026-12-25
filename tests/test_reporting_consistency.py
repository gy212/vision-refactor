# -*- coding: utf-8 -*-
"""练习报告跨入口字段口径、脏值清洗、旧记录兼容与单次构造计次回归测试。"""

from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from core.evaluation import STATE_LABELS
from core.pose import BODY_CONNECTIONS
from core.reporting import (
    DIAGNOSTIC_JOINT_LABELS,
    PRACTICE_LEGACY_BACKEND_DESC,
    PRACTICE_MEDIAPIPE_BACKEND_DESC,
    REVIEW_LABELS,
    NormalizedCheck,
    build_exam_report_model,
    build_practice_header,
    build_report_model,
    clean_text,
    describe_practice_backend,
    format_export_datetime,
    format_local_datetime,
    format_report,
    group_action_issues,
    measurement_display,
    practice_model,
    render_html_report,
    render_report_text,
)
from core.reporting.evidence import SKELETON_BONES
from core.reporting.saved_results import MISSING_CHECKS_NOTE

from tests.practice_ownership_harness import (
    CAND_ID,
    OTHER_ID,
    build_harness,
    neutral_result,
)


def _full_practice_record() -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "id": "a" * 32,
        "studentId": "2026001",
        "studentName": "张同学",
        "action": "straight_combo",
        "stance": "left",
        "createdAt": "2026-09-20T02:00:00Z",
        "expiresAt": "2026-10-04T02:00:00Z",
        "revision": 1,
        "videos": {"front": "front.mp4", "side": "side.mp4"},
        "result": {
            "schemaVersion": 1,
            "ruleVersion": "sanda-feedback-mediapipe-2026-09-20-v4",
            "action": "straight_combo",
            "stance": "left",
            "backend": "mediapipe",
            "poseVariant": "full",
            "delegate": "cpu",
            "fusionMethod": "dual_weighted",
            "needsRerecord": False,
            "summary": "发现 1 项疑似动作问题，请结合证据复核",
            "capture": {
                "front": {
                    "width": 1280,
                    "height": 720,
                    "sourceFps": 30.0,
                    "analysisSeconds": 2.4,
                    "analyzedFrames": 72,
                    "sourceFrames": 72,
                    "inferenceWidth": 640,
                    "inferenceHeight": 360,
                }
            },
            "diagnostics": {
                "front": {
                    "phaseSource": "own_view",
                    "bodyValidFrames": 60,
                    "totalFrames": 72,
                    "jointValidRatios": [0.95] * 33,
                    "reason": "正面关键点完整",
                }
            },
            "phaseWindows": {
                "front": [
                    {"segment": "front_straight", "phase": "motion", "ranges": [[0.4, 0.8]]},
                ]
            },
            "checks": [
                {
                    "id": "front_straight:motion:front:guard_elbow",
                    "code": "guard_elbow",
                    "name": "护手肘抬高（试用）",
                    "bodyPart": "护手肘",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "motion",
                    "phaseLabel": "动作过程",
                    "standard": "护手侧手肘自然下垂",
                    "source": "散打规范",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "护手肘高于肩下安全范围",
                    "measurements": [
                        {
                            "view": "front",
                            "validFrames": 10,
                            "totalFrames": 12,
                            "violationRatio": 0.5,
                            "values": [
                                {
                                    "name": "肘在肩下距离",
                                    "unit": "倍上身长",
                                    "median": 0.12,
                                    "min": 0.10,
                                    "max": 0.15,
                                    "targetText": "≥ 0.18 倍上身长",
                                    "exceeded": True,
                                }
                            ],
                        }
                    ],
                    "evidence": [],
                },
                {
                    "id": "stance:start:front:stance_knee",
                    "code": "stance_knee",
                    "name": "双膝弯曲不足",
                    "bodyPart": "双腿膝关节",
                    "segment": "stance",
                    "segmentLabel": "实战式",
                    "phase": "start",
                    "phaseLabel": "开始实战式",
                    "standard": "实战式双膝微屈",
                    "source": "散打规范",
                    "status": "not_observed",
                    "review": "pending",
                    "reason": "屈膝角度达标",
                    "measurements": [],
                    "evidence": [],
                },
            ],
            "evidence": [],
            "reviewHistory": [],
        },
    }


def _assert_entry_parity(record: dict[str, Any]) -> None:
    model = build_report_model(record)
    txt_from_record = format_report(record)
    txt_from_dispatch = render_report_text(record)
    txt_from_model = render_report_text(model)
    html = render_html_report(record)

    assert txt_from_record == txt_from_dispatch == txt_from_model
    for expected in (
        PRACTICE_MEDIAPIPE_BACKEND_DESC,
        model.header.rule_version,
        model.header.created_at_local,
        model.header.expires_at_local,
        model.saved_summary,
        "1280×720",
        "前手直拳",
        "护手肘抬高",
        "双膝弯曲不足",
    ):
        assert expected in txt_from_record
    assert model.header.backend_description == PRACTICE_MEDIAPIPE_BACKEND_DESC
    assert "（试用）" not in txt_from_record and "（试用）" not in html
    assert model.header.rule_version in html
    assert model.header.created_at_local in html
    assert model.header.backend_description in html
    assert f"疑似问题 {model.counts.candidate_count} 项" in txt_from_record
    assert "未见异常 1 项" in txt_from_record


def test_full_record_matches_across_model_text_html_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """完整记录在模型、纯文本、HTML 与历史窗口之间保持来源、版本、时间与摘要口径一致。"""
    record = _full_practice_record()
    _assert_entry_parity(record)

    model = build_report_model(record)
    assert "前手直拳" in format_report(record)
    assert "保存至：" + model.header.expires_at_local in format_report(record)
    assert "full" in format_report(record)

    with build_harness(tmp_path, monkeypatch) as h:
        hist_mod = sys.modules["apps.tk.views.practice_history"]
        monkeypatch.setattr(h.store, "list", lambda _sid: [record])
        monkeypatch.setattr(h.store, "get", lambda _rid: record)
        h.set_identity("2026001", "张同学")
        hist = h.open_and_select_history(record["id"])
        row = hist.history_tree.item(record["id"], "values")
        assert row == (
            model.header.created_at_local,
            model.header.action_label,
            model.saved_summary,
        )
        detail = hist.detail.get("1.0", "end")
        assert PRACTICE_MEDIAPIPE_BACKEND_DESC in detail
        assert model.header.rule_version in detail
        assert model.header.expires_at_local in detail
        assert hist_mod.check_state_text(model.all_checks[0]) == STATE_LABELS["candidate"]
        assert hist_mod.check_state_text(record["result"]["checks"][0]) == STATE_LABELS["candidate"]


@pytest.mark.parametrize(
    "backend_value",
    [None, True, "", "   ", "legacy_v0", 123],
)
def test_missing_or_dirty_backend_never_forges_mediapipe(backend_value: Any):
    """缺失或脏值 backend 在模型、文本、HTML 与来源说明中统一回退旧版文案。"""
    record = _full_practice_record()
    record["result"]["backend"] = backend_value
    assert describe_practice_backend(record["result"]) == PRACTICE_LEGACY_BACKEND_DESC

    model = build_report_model(record)
    text = format_report(record)
    html = render_html_report(record)
    assert model.header.backend_description == PRACTICE_LEGACY_BACKEND_DESC
    assert PRACTICE_LEGACY_BACKEND_DESC in text
    assert PRACTICE_LEGACY_BACKEND_DESC in html
    assert PRACTICE_MEDIAPIPE_BACKEND_DESC not in text
    assert PRACTICE_MEDIAPIPE_BACKEND_DESC not in html

    without_key = _full_practice_record()
    without_key["result"].pop("backend")
    assert describe_practice_backend(without_key["result"]) == PRACTICE_LEGACY_BACKEND_DESC
    assert (
        build_report_model(without_key).header.backend_description == PRACTICE_LEGACY_BACKEND_DESC
    )


def test_dirty_fields_result_fallback_and_partial_diagnostics():
    """脏字符串、缺失顶层动作/版本、极端时间与部分缺失诊断字段均安全降级。"""
    assert clean_text(None, "默认") == "默认"
    assert clean_text(True, "默认") == "默认"
    assert clean_text("   ", "默认") == "默认"
    assert clean_text("   ", allow_empty=True) == ""
    assert clean_text("  值  ") == "值"
    assert format_local_datetime(True) == "时间未记录"
    assert format_local_datetime("   ") == "时间未记录"
    assert format_local_datetime("not-a-date") == "not-a-date"
    assert format_export_datetime(None) == ""
    assert format_export_datetime(True) == ""
    assert format_export_datetime("   ") == ""
    assert format_export_datetime("9999-12-31T23:59:59-05:00")
    assert format_local_datetime("0001-01-01T00:00:00Z")
    assert format_export_datetime(datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc))

    dirty = {
        "id": "   ",
        "studentId": True,
        "studentName": "   ",
        "action": None,
        "stance": "   ",
        "createdAt": "   ",
        "expiresAt": True,
        "revision": False,
        "result": {
            "action": "rear_hook",
            "stance": "right",
            "ruleVersion": True,
            "summary": "   ",
            "capture": {"front": {"width": 1280, "height": 720, "sourceFps": 30}},
            "diagnostics": {
                "front": {
                    "phaseSource": True,
                    "bodyValidFrames": True,
                    "totalFrames": 20,
                    "jointValidRatios": [True, float("nan"), 0.8],
                    "reason": "   ",
                }
            },
            "phaseWindows": {
                "front": [{"segment": "rear_hook", "phase": "custom_phase", "ranges": [[0.1, 0.5]]}]
            },
            "checks": [
                {
                    "id": "rear_hook:motion:front:guard_low",
                    "name": "护手偏低",
                    "bodyPart": "   ",
                    "status": "unable",
                    "reason": True,
                }
            ],
        },
    }
    header = build_practice_header(dirty)
    assert header.student_id == "未登记学号"
    assert header.student_name == ""
    assert header.action == "rear_hook" and header.stance == "right"
    assert header.created_at_local == "时间未记录"
    assert header.expires_at_local == "时间未记录"
    assert header.rule_version == "未记录"

    model = build_report_model(dirty)
    txt_record = format_report(dirty)
    txt_model = render_report_text(model)
    assert txt_record == txt_model
    assert model.all_checks[0].body_part == "未指定部位"
    assert "True" not in txt_record
    assert "sanda-feedback-mediapipe-legacy" not in txt_record
    assert "未指定部位" in txt_record
    assert "1280×720" in txt_record
    assert "custom_phase" in txt_record


@pytest.mark.parametrize(
    "legacy_result",
    [
        {"summary": "旧版文字说明"},
        {"summary": "坏列表记录", "checks": "broken"},
    ],
)
def test_legacy_text_only_records_safe_across_all_entries_and_history(
    legacy_result: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """无 checks 或 checks 损坏的旧记录在文本、模型、HTML 与历史窗均不崩溃且保留摘要。"""
    record = {"id": "b" * 32, "studentId": "001", "result": deepcopy(legacy_result)}
    model = build_report_model(record)
    text = format_report(record)
    html = render_html_report(record)

    assert model.all_checks == []
    assert model.header.backend_description == PRACTICE_LEGACY_BACKEND_DESC
    assert legacy_result["summary"] in text
    assert MISSING_CHECKS_NOTE in text
    assert PRACTICE_LEGACY_BACKEND_DESC in text
    assert PRACTICE_LEGACY_BACKEND_DESC in html

    with build_harness(tmp_path, monkeypatch) as h:
        monkeypatch.setattr(h.store, "list", lambda _sid: [record])
        monkeypatch.setattr(h.store, "get", lambda _rid: record)
        h.set_identity("001", "学员甲")
        hist = h.open_and_select_history(record["id"])
        row = hist.history_tree.item(record["id"], "values")
        assert row == ("时间未记录", "实战式", legacy_result["summary"])
        detail = hist.detail.get("1.0", "end")
        assert legacy_result["summary"] in detail
        assert MISSING_CHECKS_NOTE in detail
        hist.select_check()
        hist.show_evidence()


def test_review_revisions_stay_synced_across_text_history_and_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """同一记录经教师确认与撤销后，修订号、复核状态与审计记录在各入口完全一致。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="rev_sync")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("待复核摘要"))
        assert h.panel.record is not None
        rec_id = h.panel.record["id"]

        hist = h.open_and_select_history(rec_id)
        hist.check_tree.selection_set(CAND_ID)
        hist.check_tree.drain_events()
        for decision, teacher, reason, expected_rev, label in (
            ("confirmed", "王老师", "确认理由", 2, REVIEW_LABELS["confirmed"]),
            ("revoked", "李老师", "撤销理由", 3, REVIEW_LABELS["revoked"]),
        ):
            hist.teacher.set(teacher)
            hist.review_reason.set(reason)
            hist.review(decision)
            updated = h.store.get(rec_id)
            model = build_report_model(updated)
            text_rec = format_report(updated)
            text_model = render_report_text(model)
            html = h.export_html("history", filename=f"rev_{expected_rev}.html")
            assert text_rec == text_model
            assert updated["revision"] == expected_rev
            assert f"Rev {expected_rev}" in text_rec
            assert f"Rev {expected_rev}" in html
            assert teacher in text_rec and reason in text_rec
            assert teacher in html and reason in html
            assert hist.check_tree.item(CAND_ID, "values")[3] == label
            assert teacher in hist.detail.get("1.0", "end")


def test_single_view_construction_and_model_replace_guard(monkeypatch: pytest.MonkeyPatch):
    """同一次调用仅构造一次测量视图，分组与外部传入模型均保持单次或最新审计语义。"""
    record = _full_practice_record()
    n_checks = len(record["result"]["checks"])
    view_calls: list[str] = []
    orig_build_view = measurement_display.build_check_measurement_view

    def spy_build_view(check: Any) -> Any:
        view_calls.append(getattr(check, "id", ""))
        return orig_build_view(check)

    monkeypatch.setattr(measurement_display, "build_check_measurement_view", spy_build_view)

    model = build_report_model(record)
    assert len(view_calls) == n_checks

    view_calls.clear()
    format_report(record)
    assert len(view_calls) == n_checks

    view_calls.clear()
    exam_scoring = {
        "scoring_mode": "rules_only",
        "stance": "left",
        "combined_percent": 90,
        "actions": [
            {
                "action": "straight_combo",
                "action_label": "前后手直拳",
                "stance": "left",
                "rule_score": 0.9,
                "final_score": 0.9,
                "checks": deepcopy(record["result"]["checks"]),
            }
        ],
    }
    build_exam_report_model(exam_scoring)
    assert len(view_calls) == n_checks

    base_check = NormalizedCheck(
        id="front_straight:motion:front:guard_elbow",
        code="guard_elbow",
        name="护手肘抬高",
        body_part="护手肘",
        segment="front_straight",
        segment_label="前手直拳",
        phase="motion",
        phase_label="动作过程",
        standard="自然下垂",
        source="规范",
        status="candidate",
        status_display="发现疑似问题",
        review="pending",
        review_display="",
        reason="肘抬高",
        action="straight_combo",
        action_label="前后手直拳",
    )
    second_check = replace(
        base_check,
        id="front_straight:finish:front:guard_elbow",
        phase="finish",
        phase_label="结束瞬间",
    )
    view_calls.clear()
    merged = group_action_issues([base_check, second_check], "straight_combo")
    assert len(merged) == 1
    assert len(view_calls) == 1

    patched_check = replace(
        model.candidate_checks[0],
        audit_logs=[
            {
                "checkId": model.candidate_checks[0].id,
                "at": "2026-09-21T03:00:00Z",
                "teacher": "周老师",
                "after": "confirmed",
                "reason": "更新审计",
            }
        ],
    )
    updated_model = replace(
        model,
        candidate_checks=[patched_check],
        all_checks=[patched_check, *model.all_checks[1:]],
    )
    assert "更新审计" in format_report(updated_model)
    assert "周老师" in format_report(updated_model)


def test_history_window_single_model_format_and_focus_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """历史窗选记录仅建模格式化一次，往返切项零重算，刷新保焦消除异步二次格式化。"""
    with build_harness(tmp_path, monkeypatch) as h:
        hist_mod = sys.modules["apps.tk.views.practice_history"]
        h.set_identity("001", "学员甲")
        rec = h.add_stored_record("001", "学员甲", "计次摘要", tag="spy_rec")
        h.controls.open_history()
        h.drain_history()
        hist = h.controls.history_window
        assert hist is not None

        counts = {"build_model": 0, "build_and_format": 0, "detail_text": 0, "view": 0}
        orig_model = practice_model.build_report_model
        orig_hist_model = hist_mod.build_report_model
        orig_baf = hist_mod.build_and_format_report
        orig_detail = hist_mod.check_detail_text
        orig_view = measurement_display.build_check_measurement_view

        def spy_model(arg: Any) -> Any:
            counts["build_model"] += 1
            return orig_model(arg)

        def spy_hist_model(arg: Any) -> Any:
            counts["build_model"] += 1
            return orig_hist_model(arg)

        def spy_baf(arg: Any) -> Any:
            counts["build_and_format"] += 1
            return orig_baf(arg)

        def spy_detail(*args: Any, **kwargs: Any) -> str:
            counts["detail_text"] += 1
            return orig_detail(*args, **kwargs)

        def spy_view(arg: Any) -> Any:
            counts["view"] += 1
            return orig_view(arg)

        monkeypatch.setattr(practice_model, "build_report_model", spy_model)
        monkeypatch.setattr(hist_mod, "build_report_model", spy_hist_model)
        monkeypatch.setattr(hist_mod, "build_and_format_report", spy_baf)
        monkeypatch.setattr(hist_mod, "check_detail_text", spy_detail)
        monkeypatch.setattr(measurement_display, "build_check_measurement_view", spy_view)

        hist.history_tree.selection_set(rec["id"])
        h.drain_history()
        assert counts["build_and_format"] == 1
        assert counts["build_model"] == 1
        assert counts["view"] == len(rec["result"]["checks"])

        counts.update(build_model=0, build_and_format=0, detail_text=0, view=0)
        hist.check_tree.selection_set(CAND_ID)
        hist.check_tree.drain_events()
        assert "中性检查项甲" in hist.detail.get("1.0", "end")
        hist.check_tree.selection_set(OTHER_ID)
        hist.check_tree.drain_events()
        assert "中性检查项乙" in hist.detail.get("1.0", "end")
        hist.check_tree.selection_set(CAND_ID)
        hist.check_tree.drain_events()
        assert "中性检查项甲" in hist.detail.get("1.0", "end")
        assert "中性检查项乙" not in hist.detail.get("1.0", "end")
        hist.show_evidence()
        assert counts["build_model"] == 0
        assert counts["build_and_format"] == 0

        counts.update(build_model=0, build_and_format=0, detail_text=0, view=0)
        hist.refresh()
        h.drain_history()
        assert counts["build_model"] == 1
        assert counts["build_and_format"] == 0
        assert counts["detail_text"] == 1
        assert hist.check_tree.selection() == (CAND_ID,)

        monkeypatch.setattr(h.store, "list", lambda _sid: [])
        hist.refresh()
        h.drain_history()
        assert hist.selected_record is None
        assert hist.detail.get("1.0", "end") == ""


def test_practice_text_deduplicates_skip_rerecord_and_repetition_hints() -> None:
    """纯文本报告中跳过项、重录提示与次数/未收回提示各出现 1 次，且不改横幅原口径。"""
    rec_dup = {
        "id": "d" * 32,
        "studentId": "001",
        "action": "front_straight",
        "stance": "left",
        "result": {
            "backend": "mediapipe",
            "needsRerecord": True,
            "disabledCheckIds": ["stance:start:front:stance_knee"],
            "totalCatalogChecks": 2,
            "summary": "规则检查发现待教师确认的问题；检测到 1 次动作，应做 3 次",
            "repetitions": {"detected": 1, "expected": 3},
            "checks": [
                {
                    "id": "front_straight:motion:front:guard_elbow",
                    "code": "guard_elbow",
                    "name": "护手肘抬高",
                    "bodyPart": "护手肘",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "motion",
                    "phaseLabel": "动作过程",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "偏高",
                }
            ],
        },
    }
    model = build_report_model(rec_dup)
    txt = format_report(rec_dup)
    assert txt == render_report_text(model)
    assert txt.count("本次已按设置跳过") == 1
    assert txt.count("请重新录制：") == 1
    assert txt.count("检测到 1 次动作，应做 3 次") == 1
    assert "本次已按设置跳过" in model.headline.subtitle
    assert "请重新录制：" in model.headline.subtitle
    assert "检测到 1 次动作，应做 3 次" in model.headline.subtitle

    rec_held = deepcopy(rec_dup)
    rec_held["result"]["summary"] = "存在打出后保持的动作，尚未观察到收回"
    rec_held["result"]["repetitions"] = {"incompleteRecovery": True}
    txt_held = format_report(rec_held)
    assert txt_held.count("存在打出后保持的动作，尚未观察到收回") == 1

    rec_no_checks = {
        "id": "e" * 32,
        "studentId": "001",
        "action": "stance",
        "stance": "left",
        "result": {"backend": "mediapipe", "needsRerecord": True, "checks": []},
    }
    assert format_report(rec_no_checks).count("请重新录制：") == 1

    rec_all_unable = {
        "id": "f" * 32,
        "studentId": "001",
        "action": "stance",
        "stance": "left",
        "result": {
            "backend": "mediapipe",
            "needsRerecord": True,
            "checks": [
                {
                    "id": "stance:start:front:stance_knee",
                    "name": "双膝弯曲",
                    "status": "unable",
                    "reason": "缺关键点",
                }
            ],
        },
    }
    assert format_report(rec_all_unable).count("请重新录制：") == 1

    rec_all_revoked = deepcopy(rec_dup)
    rec_all_revoked["result"]["summary"] = "待确认"
    rec_all_revoked["result"]["repetitions"] = {}
    rec_all_revoked["result"]["disabledCheckIds"] = []
    rec_all_revoked["result"]["checks"][0]["review"] = "revoked"
    assert format_report(rec_all_revoked).count("请重新录制：") == 1


@pytest.mark.parametrize(
    ("diagnostics", "alignment"),
    [
        ({"front": None, "side": {"reason": "正常"}}, {}),
        (
            {"front": "broken", "side": None},
            {
                "timingSource": "front",
                "sourceSelection": None,
                "eventCounts": None,
                "unmatchedEvents": [{"view": "front", "index": 0, "segment": "stance"}],
            },
        ),
    ],
)
def test_non_mapping_view_diagnostics_and_alignment_degrade_safely(
    diagnostics: dict[str, Any], alignment: dict[str, Any]
) -> None:
    """单视角诊断或对齐子键非 Mapping 时，纯文本与 HTML 全部安全降级无异常。"""
    rec = {
        "id": "c" * 32,
        "studentId": "001",
        "action": "stance",
        "stance": "left",
        "result": {
            "backend": "mediapipe",
            "diagnostics": diagnostics,
            "alignment": alignment,
            "checks": [],
        },
    }
    model = build_report_model(rec)
    txt_rec = format_report(rec)
    txt_model = render_report_text(model)
    html = render_html_report(rec)
    assert txt_rec == txt_model
    assert "正面：缺少录像" in txt_rec
    assert "正面录像：无元数据" in html


def test_history_check_detail_and_lost_focus_fallback_reuse_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dict 检查项传 model 零重算；刷新后原选中项消失回退全文仅构造 N 次视图。"""
    with build_harness(tmp_path, monkeypatch) as h:
        hist_mod = sys.modules["apps.tk.views.practice_history"]
        h.set_identity("001", "学员甲")
        rec = h.add_stored_record("001", "学员甲", "复用摘要", tag="reuse_rec")
        prebuilt = build_report_model(rec)

        counts = {"build_model": 0, "view": 0}
        orig_model = practice_model.build_report_model
        orig_hist_model = hist_mod.build_report_model
        orig_view = measurement_display.build_check_measurement_view

        def spy_model(*args: Any, **kwargs: Any) -> Any:
            counts["build_model"] += 1
            return orig_model(*args, **kwargs)

        def spy_hist_model(*args: Any, **kwargs: Any) -> Any:
            counts["build_model"] += 1
            return orig_hist_model(*args, **kwargs)

        def spy_view(*args: Any, **kwargs: Any) -> Any:
            counts["view"] += 1
            return orig_view(*args, **kwargs)

        monkeypatch.setattr(practice_model, "build_report_model", spy_model)
        monkeypatch.setattr(hist_mod, "build_report_model", spy_hist_model)
        monkeypatch.setattr(measurement_display, "build_check_measurement_view", spy_view)

        detail = hist_mod.check_detail_text(rec, rec["result"]["checks"][0], model=prebuilt)
        assert "中性检查项甲" in detail
        assert counts == {"build_model": 0, "view": 0}

        ws_detail = hist_mod.check_detail_text(
            rec, {"id": "   ", "name": "空白编号项", "status": "unable"}
        )
        assert "空白编号项" in ws_detail

        h.controls.open_history()
        h.drain_history()
        hist = h.controls.history_window
        assert hist is not None
        hist.history_tree.selection_set(rec["id"])
        h.drain_history()
        hist.check_tree.selection_set(CAND_ID)
        hist.check_tree.drain_events()

        updated = deepcopy(rec)
        replacement_check = deepcopy(rec["result"]["checks"][0])
        replacement_check["id"] = "front_straight:finish:front:replaced"
        replacement_check["name"] = "替换后检查项"
        updated["result"]["checks"] = [replacement_check, deepcopy(rec["result"]["checks"][1])]
        monkeypatch.setattr(h.store, "list", lambda _sid: [updated])
        monkeypatch.setattr(h.store, "get", lambda _rid: updated)

        counts.update(build_model=0, view=0)
        hist.refresh()
        h.drain_history()
        assert counts["build_model"] == 1
        assert counts["view"] == len(updated["result"]["checks"])
        assert hist.check_tree.selection() == ()
        assert "散打动作问题说明（不打分）" in hist.detail.get("1.0", "end")
        assert "替换后检查项" in hist.detail.get("1.0", "end")


def test_diagnostic_joint_labels_and_skeleton_bones_single_source() -> None:
    """诊断关节标签表不可变且保留 19 个关键点顺序，证据帧骨架由 BODY_CONNECTIONS 组合。"""
    expected_keys = (0, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
    assert isinstance(DIAGNOSTIC_JOINT_LABELS, MappingProxyType)
    assert tuple(DIAGNOSTIC_JOINT_LABELS.keys()) == expected_keys
    assert len(DIAGNOSTIC_JOINT_LABELS) == 19
    with pytest.raises(TypeError):
        DIAGNOSTIC_JOINT_LABELS[0] = "修改"  # type: ignore[index]

    assert isinstance(SKELETON_BONES, tuple)
    assert SKELETON_BONES == (*BODY_CONNECTIONS, (9, 10), (0, 9), (0, 10))
