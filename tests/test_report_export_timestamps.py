# -*- coding: utf-8 -*-
"""HTML 报告记录时间与导出生成时间分离、脏时间防护及问题卡单次视图构造回归测试。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import pytest

from core.reporting import (
    build_exam_report_model,
    build_report_model,
    export_exam_html,
    format_export_datetime,
    format_local_datetime,
    issue_groups,
    measurement_display,
    practice_report_renderers,
    practice_types,
    render_exam_html,
    render_html_report,
    render_model_html,
)
from core.reporting.html import exam_sections, practice_sections, renderer, sanitize
from core.reporting.html.measurement_tabs import (
    check_has_details,
    make_tab_id_allocator,
    render_issue_details,
)
from core.services import HistoryStore
from tests.test_exam_reporting import _make_exam_check, _make_single_exam_scoring
from tests.test_feedback_html_export import make_html_test_record
from tests.test_feedback_report import make_dummy_video

_RECORDED_ISO = "2026-09-20T02:00:00Z"
_RECORDED_DT = datetime(2026, 9, 20, 2, 0, 0, tzinfo=timezone.utc)
_EXPORTED_DT = datetime(2026, 9, 23, 8, 30, 0, tzinfo=timezone.utc)
_FOOTER_GEN_RE = re.compile(r"报告生成时间：([^·<]+)")


def _practice_record(
    *, created_at: str = _RECORDED_ISO, single_candidate: bool = False
) -> dict[str, Any]:
    record = make_html_test_record()
    record["createdAt"] = created_at
    if single_candidate:
        candidate = next(c for c in record["result"]["checks"] if c["status"] == "candidate")
        record["result"]["checks"] = [candidate]
    return record


def _exam_model(*, created_at: str = _RECORDED_ISO) -> Any:
    check = _make_exam_check(
        "stance:start:front:stance_elbow",
        phase="start",
        name="开始实战式前肘角",
        machine_status="violation",
        effective_status="violation",
        deduction_points=5.0,
        applied_deduction=5.0,
        evidence_frame=1,
    )
    scoring = _make_single_exam_scoring(
        scoring_mode="rules_only",
        checks=[check],
        similarity_score=None,
    )
    return build_exam_report_model(
        scoring,
        student_id="2026001",
        student_name="测试考生",
        created_at_utc=created_at,
    )


def test_pure_html_render_omits_generated_timestamp_instead_of_reusing_recorded_time() -> None:
    recorded_local = format_local_datetime(_RECORDED_ISO)

    practice_html = render_html_report(_practice_record())
    assert f"记录时间：{recorded_local}" in practice_html
    assert "报告生成时间" not in practice_html

    exam_html = render_exam_html(_exam_model())
    assert f"记录时间：{recorded_local}" in exam_html
    assert "报告生成时间" not in exam_html


def test_practice_history_export_uses_independent_clock_for_footer_timestamp(
    tmp_path: Path,
) -> None:
    recorded_local = format_local_datetime(_RECORDED_ISO)
    exported_local = format_export_datetime(_EXPORTED_DT)
    assert exported_local != recorded_local

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    source = make_dummy_video(src_dir / "front.avi", width=160, height=120, frames=4)
    sample_result = _practice_record()["result"]
    store = HistoryStore(
        tmp_path / "history",
        clock=lambda: _RECORDED_DT,
        renderers=practice_report_renderers(clock=lambda: _EXPORTED_DT),
    )
    identity = {
        "studentId": "001",
        "studentName": "张同学",
        "action": "front_straight",
        "stance": "left",
    }
    saved = store.add(identity, source, None, analyzer=lambda *a, **k: sample_result)

    out_path = tmp_path / "practice.html"
    store.export(saved["id"], out_path)
    html_text = out_path.read_text(encoding="utf-8")

    assert f"记录时间：{recorded_local}" in html_text
    assert f"报告生成时间：{exported_local}" in html_text


def test_exam_export_supplies_independent_generated_timestamp(tmp_path: Path) -> None:
    recorded_local = format_local_datetime(_RECORDED_ISO)
    exported_local = format_export_datetime(_EXPORTED_DT)
    model = _exam_model()

    explicit_dest = tmp_path / "exam_explicit.html"
    export_exam_html(model, explicit_dest, generated_at=_EXPORTED_DT)
    explicit_html = explicit_dest.read_text(encoding="utf-8")
    assert f"记录时间：{recorded_local}" in explicit_html
    assert f"报告生成时间：{exported_local}" in explicit_html

    default_dest = tmp_path / "exam_default.html"
    export_exam_html(model, default_dest)
    default_html = default_dest.read_text(encoding="utf-8")
    assert f"记录时间：{recorded_local}" in default_html
    match = _FOOTER_GEN_RE.search(default_html)
    assert match is not None
    default_gen = match.group(1).strip()
    assert default_gen
    assert default_gen != recorded_local


@pytest.mark.parametrize("bad_value", [None, True, "", "   ", 123])
def test_dirty_generated_at_is_omitted_safely(bad_value: Any) -> None:
    recorded_local = format_local_datetime(_RECORDED_ISO)
    assert format_export_datetime(bad_value) == ""

    practice_html = render_html_report(_practice_record(), generated_at=bad_value)
    assert f"记录时间：{recorded_local}" in practice_html
    assert "报告生成时间" not in practice_html

    exam_html = render_exam_html(_exam_model(), generated_at=bad_value)
    assert f"记录时间：{recorded_local}" in exam_html
    assert "报告生成时间" not in exam_html


@pytest.mark.parametrize(
    "extreme_value",
    [
        datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        datetime(1, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        "9999-12-31T23:59:59-05:00",
        "0001-01-01T00:00:00+14:00",
    ],
)
def test_extreme_generated_at_does_not_overflow(extreme_value: datetime | str) -> None:
    expected = format_export_datetime(extreme_value)
    assert expected

    rendered = render_html_report(_practice_record(), generated_at=extreme_value)
    assert f"报告生成时间：{expected}" in rendered


def test_malicious_generated_at_is_escaped_and_desensitized() -> None:
    assert sanitize.desensitize_paths is practice_types.desensitize_paths
    raw_value = r"<script>alert(1)</script> C:\Users\x\report.html /home/user/a.html"

    rendered = render_html_report(_practice_record(), generated_at=raw_value)
    assert "报告生成时间：" in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert r"C:\Users\x\report.html" not in rendered
    assert "/home/user/a.html" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "[已脱敏路径]" in rendered


def test_issue_cards_build_measurement_view_once_in_practice_and_exam_html(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    practice_model = build_report_model(_practice_record(single_candidate=True))
    exam_model = _exam_model()
    real_builder = measurement_display.build_check_measurement_view
    calls: list[str] = []

    def spy_builder(check: Any) -> Any:
        calls.append(getattr(check, "id", ""))
        return real_builder(check)

    monkeypatch.setattr(measurement_display, "build_check_measurement_view", spy_builder)

    calls.clear()
    practice_html = render_model_html(practice_model)
    assert 'class="issue-card"' in practice_html
    assert len(calls) == 1

    calls.clear()
    exam_html = render_model_html(exam_model)
    assert 'class="issue-card"' in exam_html
    assert len(calls) == 1

    target_check = practice_model.candidate_checks[0]
    calls.clear()
    prebuilt = measurement_display.build_check_measurement_view(target_check)
    assert len(calls) == 1
    assert check_has_details(target_check, prebuilt) is True
    detail_html = render_issue_details(
        target_check,
        fill_fn=lambda _name, **kw: str(kw.get("tabs", "")),
        next_tab_id=make_tab_id_allocator(),
        view=prebuilt,
    )
    assert "measurement-tabs" in detail_html
    assert len(calls) == 1


def _mergeable_practice_record() -> dict[str, Any]:
    sample_meas = [
        {
            "view": "front",
            "validFrames": 5,
            "totalFrames": 10,
            "values": [
                {"name": "肘距", "unit": "倍上身长", "median": 0.12, "min": 0.10, "max": 0.20}
            ],
        }
    ]
    return {
        "id": "e" * 32,
        "studentId": "001",
        "action": "front_straight",
        "stance": "left",
        "createdAt": _RECORDED_ISO,
        "result": {
            "backend": "mediapipe",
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
                    "reason": "偏高1",
                    "measurements": sample_meas,
                },
                {
                    "id": "front_straight:finish:front:guard_elbow",
                    "code": "guard_elbow",
                    "name": "护手肘抬高",
                    "bodyPart": "护手肘",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "finish",
                    "phaseLabel": "结束瞬间",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "偏高2",
                    "measurements": sample_meas,
                },
            ],
        },
    }


def _mergeable_exam_scoring() -> dict[str, Any]:
    sample_meas = [
        {
            "view": "front",
            "validFrames": 5,
            "totalFrames": 10,
            "values": [{"name": "值", "unit": "度", "median": 10.0, "min": 8.0, "max": 12.0}],
        }
    ]
    checks = [
        _make_exam_check(
            "front_straight:motion:front:guard_elbow",
            phase="motion",
            body_part="护手肘",
            name="护手肘抬高",
            machine_status="violation",
            effective_status="violation",
            deduction_points=2.0,
            applied_deduction=2.0,
        ),
        _make_exam_check(
            "front_straight:finish:front:guard_elbow",
            phase="finish",
            body_part="护手肘",
            name="护手肘抬高",
            machine_status="violation",
            effective_status="violation",
            deduction_points=2.0,
            applied_deduction=2.0,
        ),
        _make_exam_check(
            "stance:start:front:stance_knee",
            phase="start",
            body_part="双膝",
            name="膝角",
            machine_status="unable",
            effective_status="unable",
        ),
        _make_exam_check(
            "stance:end:front:stance_head",
            phase="end",
            body_part="头部",
            name="低头",
            machine_status="violation",
            effective_status="pass",
            review={
                "status": "revoked",
                "teacher": "李考官",
                "reason": "误判",
                "at": _RECORDED_ISO,
            },
            deduction_points=3.0,
            applied_deduction=0.0,
        ),
        _make_exam_check(
            "stance:start:front:stance_pass",
            phase="start",
            body_part="重心",
            name="重心稳定",
            machine_status="pass",
            effective_status="pass",
            review={
                "status": "adjudicated_pass",
                "teacher": "张考官",
                "reason": "复核通过",
                "at": _RECORDED_ISO,
            },
            deduction_points=0.0,
            applied_deduction=0.0,
        ),
    ]
    for chk, (code, seg) in zip(
        checks,
        [
            ("guard_elbow", "front_straight"),
            ("guard_elbow", "front_straight"),
            ("stance_knee", "stance"),
            ("stance_head", "stance"),
            ("stance_pass", "stance"),
        ],
        strict=True,
    ):
        chk["code"] = code
        chk["segment"] = seg
        chk["measurements"] = sample_meas
    return _make_single_exam_scoring(
        scoring_mode="rules_only", checks=checks, similarity_score=None
    )


def test_full_html_render_groups_once_and_reuses_attached_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """完整练习与考试 HTML 渲染仅分组一次，并复用已附着视图避免卡片与三态行重算。"""
    group_calls: list[str] = []
    view_calls: list[str] = []
    orig_group = issue_groups.group_action_issues
    orig_view = measurement_display.build_check_measurement_view

    def spy_group(source: str):
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            group_calls.append(source)
            return orig_group(*args, **kwargs)

        return _wrapped

    def spy_view(*args: Any, **kwargs: Any) -> Any:
        check = args[0] if args else kwargs.get("check")
        view_calls.append(getattr(check, "id", ""))
        return orig_view(*args, **kwargs)

    monkeypatch.setattr(renderer, "group_action_issues", spy_group("renderer"))
    monkeypatch.setattr(practice_sections, "group_action_issues", spy_group("practice_sections"))
    monkeypatch.setattr(exam_sections, "group_action_issues", spy_group("exam_sections"))
    monkeypatch.setattr(measurement_display, "build_check_measurement_view", spy_view)

    full_rec = _practice_record()
    group_calls.clear()
    view_calls.clear()
    render_html_report(full_rec)
    assert group_calls == ["renderer"]
    assert len(view_calls) == len(full_rec["result"]["checks"])

    merge_rec = _mergeable_practice_record()
    group_calls.clear()
    view_calls.clear()
    merge_html = render_html_report(merge_rec)
    assert "护手肘抬高" in merge_html
    assert group_calls == ["renderer"]
    assert len(view_calls) == len(merge_rec["result"]["checks"]) + 1

    exam_scoring = _mergeable_exam_scoring()
    group_calls.clear()
    view_calls.clear()
    exam_html = render_exam_html(exam_scoring)
    assert "李考官" in exam_html and "张考官" in exam_html
    assert group_calls == ["renderer"]
    assert len(view_calls) == len(exam_scoring["actions"][0]["checks"]) + 1

    external_model = build_report_model(merge_rec)
    patched = replace(
        external_model.candidate_checks[0],
        audit_logs=[
            {
                "checkId": external_model.candidate_checks[0].id,
                "at": _RECORDED_ISO,
                "teacher": "孙老师",
                "after": "confirmed",
                "reason": "更新合并审计",
            }
        ],
    )
    replaced_model = replace(
        external_model,
        candidate_checks=[patched, external_model.candidate_checks[1]],
        all_checks=[patched, external_model.all_checks[1]],
    )
    group_calls.clear()
    view_calls.clear()
    replaced_html = render_model_html(replaced_model)
    assert "更新合并审计" in replaced_html and "孙老师" in replaced_html
    assert group_calls == ["renderer"]
    assert len(view_calls) == 1
