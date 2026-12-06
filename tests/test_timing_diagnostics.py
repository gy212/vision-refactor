"""动作次数和对应关系由共同说明进入文本、HTML 与 Tk。"""

from copy import deepcopy

import pytest

from core.reporting import (
    build_report_model,
    format_report,
    format_timing_diagnostics,
    render_html_report,
    render_report_text,
)
from tests.test_feedback_html_export import make_html_test_record


def _diagnostics():
    events = [
        {"segment": "rear_straight", "start": 1.0, "peak": 1.2, "end": 1.4, "ending": "returned"},
        {"segment": "rear_straight", "start": 2.0, "peak": 2.2, "end": 2.4, "ending": "held"},
    ]
    diagnostic = {
        "bodyValidFrames": 90,
        "totalFrames": 90,
        "jointValidRatios": [1.0] * 33,
        "reason": "已检测到动作",
    }
    views = {
        "front": {**diagnostic, "eventDetails": events},
        "side": {**diagnostic, "eventDetails": [events[0]]},
    }
    alignment = {
        "method": "video_timestamps",
        "sideOffsetSeconds": 0.0,
        "reliable": False,
        "reason": "正侧面检测到的动作次数不一致",
        "eventCounts": {"front": {"rear_straight": 2}, "side": {"rear_straight": 1}},
        "eventPairs": [{"segment": "rear_straight", "frontIndex": 0, "sideIndex": 0}],
        "unmatchedEvents": [{"view": "front", "index": 1, **events[1]}],
        "phases": {"rear_straight:finish": {"reliable": False, "reason": "该阶段次数不一致"}},
    }
    return views, alignment


def _record(diagnostics, alignment):
    record = make_html_test_record(action="rear_straight")
    record["result"].update(
        diagnostics=diagnostics, alignment=alignment, capture={}, summary="分析完成"
    )
    return record


def test_saved_event_counts_and_times_enter_text_and_final_html():
    diagnostic, alignment = _diagnostics()
    record = _record(diagnostic, alignment)
    original = deepcopy(record)
    expected = format_timing_diagnostics(diagnostic, alignment)

    text = format_report(record)
    html = render_html_report(record)

    assert all(line in text and line in html for line in expected)
    assert "正面独立检测：后手直拳2次" in html
    assert "侧面独立检测：后手直拳1次" in html
    assert "开始2.000秒，峰值2.200秒，结束2.400秒；未观察到收回" in html
    assert "未独立对应：正面事件2" in html
    assert "已对应：后手直拳，正面事件1与侧面事件1" in html
    assert "阶段对应受限：后手直拳/动作结束瞬间" in html
    assert record == original


def test_projected_view_is_not_reported_as_independent_zero_count():
    diagnostic, alignment = _diagnostics()
    events = diagnostic["side"]["eventDetails"]
    diagnostic["front"].update(eventDetails=[], projectedEventDetails=events, timingSource="side")
    alignment.update(
        eventCounts={"front": {}, "side": {"rear_straight": 1}},
        eventPairs=[],
        unmatchedEvents=[{"view": "side", "index": 0, **events[0]}],
        reliable=True,
        reason="",
        phases={},
    )

    lines = "\n".join(format_timing_diagnostics(diagnostic, alignment))

    assert "正面阶段时间来自侧面，本路未独立计次" in lines
    assert "正面共用事件1" in lines
    assert "供正面共用阶段时间，未作独立事件配对" in lines
    assert "正面独立检测：0次" not in lines
    assert "次数不一致" not in lines


def test_legacy_missing_event_data_is_not_fabricated():
    import numpy as np

    assert format_timing_diagnostics({"front": {"reason": "旧说明"}}, {}) == []
    lines = format_timing_diagnostics({}, {"method": "video_timestamps"})
    assert lines == ["时间对应：录像时间。"]
    lines = format_timing_diagnostics({"front": {"eventDetails": []}}, {})
    assert lines == ["正面独立检测：0次。"]
    # 非法/布尔/非有限/超大整数偏移与事件时刻不得伪造或抛 OverflowError。
    for bad in (
        "invalid",
        True,
        np.bool_(True),
        float("nan"),
        float("inf"),
        np.float32("nan"),
        10**400,
        -(10**400),
    ):
        lines = format_timing_diagnostics(
            {
                "front": {
                    "eventDetails": [
                        {"segment": "rear_straight", "start": bad, "peak": 1.0, "end": bad}
                    ]
                }
            },
            {"method": "video_timestamps", "sideOffsetSeconds": bad, "reliable": True},
        )
        assert lines[0] == "时间对应：录像时间；可对应。"
        assert "开始时刻未记录，峰值1.000秒，结束时刻未记录" in lines[2]
    # 合法 NumPy 实数标量（如未做 JSON 往返的内存结果）正常格式化。
    valid_lines = format_timing_diagnostics(
        {
            "front": {
                "eventDetails": [
                    {
                        "segment": "rear_straight",
                        "start": np.float32(0.5),
                        "peak": np.float64(1.0),
                        "end": np.int64(2),
                    }
                ]
            }
        },
        {"method": "video_timestamps", "sideOffsetSeconds": np.float32(0.125), "reliable": True},
    )
    assert valid_lines[0] == "时间对应：录像时间；侧面时间偏移0.125秒；可对应。"
    assert "开始0.500秒，峰值1.000秒，结束2.000秒" in valid_lines[2]


def test_shared_timeline_is_reported_once_in_text_html_and_tk_model():
    diagnostic, _ = _diagnostics()
    events = diagnostic["side"]["eventDetails"]
    diagnostic["front"].update(eventDetails=[], projectedEventDetails=events, timingSource="side")
    diagnostic["side"]["timingSource"] = "own_view"
    alignment = {
        "method": "shared_clock",
        "timingSource": "side",
        "sourceSelection": {"reason": "按动作机位优先级及所需点可见性选择"},
        "eventCounts": {"side": {"rear_straight": 1}},
        "phases": {},
        "reliable": True,
    }
    record = _record(diagnostic, alignment)
    original = deepcopy(record)
    lines = format_timing_diagnostics(diagnostic, alignment)
    for output in (format_report(record), render_html_report(record)):
        assert all(line in output for line in lines)
        assert "动作次数和阶段时间统一来自侧面" in output
        assert "共用动作记录：后手直拳1次" in output
        assert "独立检测" not in output and "未独立对应" not in output
    model = build_report_model(record)
    assert format_timing_diagnostics(model.diagnostics, model.alignment) == lines
    assert record == original


def test_final_html_escapes_recorded_event_names_and_reasons():
    diagnostic, alignment = _diagnostics()
    injected = '<script>alert("event")</script>'
    diagnostic["front"]["eventDetails"][0]["segment"] = injected
    alignment["reason"] = injected

    html = render_html_report(_record(diagnostic, alignment))

    assert "<script>" not in html
    assert "&lt;script&gt;alert" in html


def test_tk_uses_the_same_timing_description_and_no_invented_visibility():
    pytest.importorskip("tkinter")
    from apps.tk.views.practice_result.diagnostics import diagnostics_lines

    diagnostic, alignment = _diagnostics()
    model = build_report_model(_record(diagnostic, alignment))
    lines = diagnostics_lines(model)

    assert all(line in lines for line in format_timing_diagnostics(diagnostic, alignment))
    old_model = build_report_model(_record({}, {}))
    old_text = "\n".join(diagnostics_lines(old_model))
    assert "未记录" in old_text
    assert "98%" not in old_text and "95%" not in old_text and "正常" not in old_text


def test_phase_windows_from_shared_record_merges_phases_and_real_judge_views():
    from core.evaluation import (
        FeedbackConfig,
        fuse_exam_view_checks,
        judge_views,
        recalculate_exam_scores,
    )
    from core.reporting import build_exam_report_model
    from core.reporting.timing_diagnostics import (
        build_phase_timeline,
        phase_windows_from_shared_record,
    )
    from tests.test_step_straight_combo import _series

    # 真实 L3：stance 与 front_straight 均经 judge_views -> build_exam_report_model
    seq = _series(0, seconds=4)
    seq["landmarks"][30:40, 15, 0] += 0.20
    seq["landmarks"][30:40, 13, 0] += 0.10
    multi_inputs = []
    for action in ("stance", "front_straight"):
        judged = judge_views({"front": seq, "side": seq}, action, "left", FeedbackConfig())
        sar = judged["front"][1]["sharedActionRecord"]
        assert not any(inst.get("segment") == "stance" for inst in sar.get("phaseInstances", ()))
        fused = fuse_exam_view_checks(judged, action, "left", FeedbackConfig())
        action_input = {
            "action": action,
            "stance": "left",
            "similarity_score": None,
            "checks": fused,
            "shared_action_record": sar,
        }
        multi_inputs.append(action_input)
        scoring = recalculate_exam_scores([action_input], scoring_mode="rules_only")
        model = build_exam_report_model(scoring)
        assert model.phases[0].segment == "stance"
        assert model.phases[0].phase == "start"
        assert model.phases[0].time_range_text != "时间段未记录"
        assert model.phases[-1].segment == "stance"
        assert model.phases[-1].phase == "end"
        assert model.phases[-1].time_range_text != "时间段未记录"
        if action == "front_straight":
            punch_stage = next(p for p in model.phases if p.segment == "front_straight")
            assert punch_stage.time_range_text != "时间段未记录"

    from core.reporting import render_exam_html

    multi_html = render_exam_html(recalculate_exam_scores(multi_inputs, scoring_mode="rules_only"))
    assert "无元数据" not in multi_html and "0/0" not in multi_html
    assert "时序与分段诊断" in multi_html

    # 同时兼容仅含 phaseInstances 或混合 phases + phaseInstances 的旧/手工记录
    merged = phase_windows_from_shared_record(
        {
            "timingSource": "side",
            "phases": {"stance:start": {"ranges": {"side": [[0.0, 0.3]], "front": [[0.0, 0.35]]}}},
            "phaseInstances": [
                {"segment": "front_straight", "phase": "motion", "start": 0.4, "end": 0.8}
            ],
        }
    )
    assert any(item["segment"] == "stance" for item in merged["side"])
    assert any(item["segment"] == "front_straight" for item in merged["side"])
    assert build_phase_timeline("front_straight", [], merged)[0].time_range_text == "0.00s ～ 0.35s"


def test_text_reports_unify_standard_reason_and_layered_measurements():
    """format_report 与 render_report_text(model) 统一输出标准/依据/必要测量数据/详细数据/复核记录。"""
    diagnostic, alignment = _diagnostics()
    record = _record(diagnostic, alignment)
    record["result"]["reviewHistory"] = [
        {
            "checkId": record["result"]["checks"][0]["id"],
            "at": "2026-10-01T08:00:00Z",
            "teacher": "张老师",
            "after": "confirmed",
            "reason": "核对无误",
        }
    ]
    model = build_report_model(record)
    for out in (format_report(record), render_report_text(model)):
        assert "标准：" in out
        assert "依据：" in out
        assert "详细数据：" in out
        assert "复核记录：" in out
        assert "2026-10-01T08:00:00Z" not in out
        assert "视角基础权重" not in out
        assert "不能称为双视角一致" not in out


def test_build_phase_timeline_prefers_core_phases_and_falls_back_to_prepare():
    from core.reporting.timing_diagnostics import build_phase_timeline

    # 组合拳中 prepare/recovered 常与相邻出拳重叠；动作段优先用 motion/finish 计算起止，避免虚假重叠。
    windows = {
        "side": [
            {"segment": "stance", "phase": "start", "ranges": [[1.0, 2.0]]},
            {"segment": "front_straight", "phase": "motion", "ranges": [[4.13, 4.97]]},
            {"segment": "front_straight", "phase": "finish", "ranges": [[4.50, 4.70]]},
            {"segment": "front_straight", "phase": "recovered", "ranges": [[4.97, 5.60]]},
            {"segment": "rear_straight", "phase": "prepare", "ranges": [[4.57, 4.97]]},
            {"segment": "rear_straight", "phase": "motion", "ranges": [[4.97, 6.17]]},
            {"segment": "rear_straight", "phase": "finish", "ranges": [[5.50, 5.70]]},
            {"segment": "stance", "phase": "end", "ranges": [[7.0, 8.0]]},
        ]
    }
    combo_phases = build_phase_timeline("step_straight_combo", [], windows)
    by_seg = {item.segment: item for item in combo_phases}
    assert by_seg["front_straight"].time_range_text == "4.13s ～ 4.97s"
    assert by_seg["rear_straight"].time_range_text == "4.97s ～ 6.17s"
    assert by_seg["front_straight"].end_seconds <= by_seg["rear_straight"].start_seconds

    # 仅含 prepare 的动作段（如上步前低鞭腿的后脚垫步）回退使用非核心阶段时间。
    kick_windows = {
        "side": [
            {"segment": "stance", "phase": "start", "ranges": [[0.5, 1.0]]},
            {"segment": "pad_step", "phase": "prepare", "ranges": [[1.10, 1.45]]},
            {"segment": "front_low_kick", "phase": "motion", "ranges": [[1.45, 2.10]]},
            {"segment": "front_low_kick", "phase": "finish", "ranges": [[1.70, 1.90]]},
            {"segment": "stance", "phase": "end", "ranges": [[2.5, 3.0]]},
        ]
    }
    kick_phases = build_phase_timeline("step_front_low_kick", [], kick_windows)
    kick_by_seg = {item.segment: item for item in kick_phases}
    assert kick_by_seg["pad_step"].time_range_text == "1.10s ～ 1.45s"
    assert kick_by_seg["front_low_kick"].time_range_text == "1.45s ～ 2.10s"


@pytest.mark.parametrize(
    ("action", "kick_seg", "has_pad_step"),
    [
        ("rear_low_kick", "rear_low_kick", False),
        ("front_low_kick", "front_low_kick", False),
        ("step_front_low_kick", "front_low_kick", True),
    ],
)
def test_build_phase_timeline_includes_kick_retract_and_excludes_buffers(
    action: str, kick_seg: str, has_pad_step: bool
):
    from core.reporting.timing_diagnostics import (
        build_phase_timeline,
        phase_windows_from_shared_record,
    )

    side_entries = [
        {"segment": "stance", "phase": "start", "ranges": [[0.20, 0.60]]},
        {"segment": kick_seg, "phase": "prepare", "ranges": [[0.70, 1.00]]},
        {"segment": kick_seg, "phase": "motion", "ranges": [[1.00, 1.40]]},
        {"segment": kick_seg, "phase": "finish", "ranges": [[1.34, 1.46]]},
        {"segment": kick_seg, "phase": "retract", "ranges": [[1.40, 1.85]]},
        {"segment": kick_seg, "phase": "recovered", "ranges": [[1.85, 2.20]]},
        {"segment": "stance", "phase": "end", "ranges": [[2.30, 2.80]]},
    ]
    if has_pad_step:
        side_entries.append({"segment": "pad_step", "phase": "prepare", "ranges": [[0.65, 1.00]]})

    by_seg = {
        item.segment: item for item in build_phase_timeline(action, [], {"side": side_entries})
    }
    kick_item = by_seg[kick_seg]
    assert kick_item.time_range_text == "1.00s ～ 1.85s"
    assert kick_item.start_seconds == 1.00
    assert kick_item.end_seconds == 1.85
    if has_pad_step:
        assert by_seg["pad_step"].time_range_text == "0.65s ～ 1.00s"

    # sharedActionRecord(phaseInstances) 转换到考试/复盘时间线时同样完整覆盖 retract
    shared_windows = phase_windows_from_shared_record(
        {
            "timingSource": "side",
            "phases": {
                "stance:start": {"ranges": {"side": [[0.20, 0.60]]}},
                "stance:end": {"ranges": {"side": [[2.30, 2.80]]}},
            },
            "phaseInstances": [
                {"segment": entry["segment"], "phase": entry["phase"], "start": r[0], "end": r[1]}
                for entry in side_entries
                if entry["segment"] != "stance"
                for r in entry["ranges"]
            ],
        }
    )
    shared_by_seg = {
        item.segment: item for item in build_phase_timeline(action, [], shared_windows)
    }
    assert shared_by_seg[kick_seg].time_range_text == "1.00s ～ 1.85s"
    assert shared_by_seg[kick_seg].end_seconds == 1.85
