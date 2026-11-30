# -*- coding: utf-8 -*-
"""桌面录制状态格式化与计划/预检组装（``apps/tk/controllers/recording_status.py``）无头单测。"""

from __future__ import annotations

from pathlib import Path

from apps.tk.controllers.flags import LiveFlags
from apps.tk.controllers.recording_status import (
    EMPTY_SCORES,
    auto_compare_hint,
    build_recording_plan,
    collect_recording_errors,
    compare_display,
    parse_auto_compare_scale,
    percent,
    recording_status_text,
)
from core.recording import (
    FinishedSegment,
    RecorderSnapshot,
    RecordingSnapshot,
    SegmentMeta,
    SegmentRef,
    SegmentUpdate,
    ViewRecording,
)


def test_percent_and_auto_compare_scale_helpers():
    assert percent(None) == "-"
    assert percent(0.845) == "84.5%"
    assert parse_auto_compare_scale("0.0") is False
    assert parse_auto_compare_scale("0.49") is False
    assert parse_auto_compare_scale("0.5") is True
    assert parse_auto_compare_scale("invalid") is True
    assert "自动比对" in auto_compare_hint(True)
    assert "仅录制" in auto_compare_hint(False)


def test_compare_display_covers_completed_terminal_and_in_progress():
    done = SegmentUpdate(
        segment_id="record_1",
        status="completed",
        message="ok",
        front_score=0.81,
        side_score=0.92,
        combined_percent=87,
    )
    label, scores, detail = compare_display(done)
    assert label == "自动比对：已完成"
    assert scores == "正面：81.0%　侧面：92.0%　综合：87%"
    assert detail == ""

    failed = SegmentUpdate(
        segment_id="record_1", status="failed", message="转码失败", error_code="transcode_error"
    )
    assert compare_display(failed) == ("自动比对：失败", EMPTY_SCORES, "transcode_error：转码失败")

    running = SegmentUpdate(segment_id="record_1", status="comparing", message="running")
    assert compare_display(running) == ("自动比对：正在比对", None, "")


def test_collect_recording_errors_and_status_text():
    pending = ["第一路：磁盘满"]
    merged = collect_recording_errors(pending, {"front": "磁盘满", "side": "编码失败"})
    assert pending == []
    assert merged == ["第一路：磁盘满", "第二路：编码失败"]

    dual = RecorderSnapshot(
        state="recording",
        session_active=True,
        segment=None,
        views={
            "front": RecordingSnapshot("recording", Path("a/front.mp4"), 10, None),
            "side": RecordingSnapshot("recording", None, 0, None),
        },
    )
    assert recording_status_text(dual) == "录制中：正面 a/front.mp4；侧面 （准备中）"

    stopping = RecorderSnapshot(state="stopping", session_active=True, segment=None, views={})
    assert recording_status_text(stopping) == "正在结束录制…"

    paused_empty = RecorderSnapshot(state="paused", session_active=True, segment=None, views={})
    assert recording_status_text(paused_empty) == ""

    paused_single = RecorderSnapshot(
        state="paused",
        session_active=True,
        segment=None,
        views={"front": RecordingSnapshot("paused", Path("a/front.mp4"), 5, None)},
    )
    assert recording_status_text(paused_single) == "已暂停：a/front.mp4"


def test_build_recording_plan(tmp_path):
    flags = LiveFlags(
        dual_active=True,
        recording_ready=True,
        record_skeleton=False,
        pose_variant="full",
        enable_hands=True,
    )
    ref = SegmentRef("20261128_100000_000001", ("front",), SegmentMeta(tmp_path))
    seg = FinishedSegment(
        ref=ref,
        views={"front": ViewRecording(tmp_path / "single.mp4", 10, None)},
        started=True,
    )
    plan = build_recording_plan(
        seg, flags, auto_compare=True, front_templates=(), side_templates=()
    )
    assert plan is not None and len(plan.steps) == 1
