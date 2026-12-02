# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.foundation.tasks import CancelToken
from core.live import LiveControls, PresenceSample, PresenceSampler
from core.live import presence as live_presence_mod
from core.media import PRIMARY, CapturedFrame
from core.workflows import (
    CommandExecutor,
    PracticeSession,
    PresenceGate,
    PresenceGateConfig,
    PresenceRecordingCycle,
    WorkflowPorts,
    hip_midpoint_in_roi,
)


def test_enter_stable_requires_duration() -> None:
    gate = PresenceGate(PresenceGateConfig(enter_stable_s=0.8))
    gate.begin_wait_enter()
    assert gate.update(True, 0.0, mode="wait_enter") == []
    assert gate.update(True, 0.5, mode="wait_enter") == []
    ev = gate.update(True, 0.8, mode="wait_enter")
    assert len(ev) == 1 and ev[0].kind == "enter_stable"
    # 不重复触发
    assert gate.update(True, 1.5, mode="wait_enter") == []


def test_enter_resets_on_absence() -> None:
    gate = PresenceGate(PresenceGateConfig(enter_stable_s=0.8))
    gate.begin_wait_enter()
    gate.update(True, 0.0, mode="wait_enter")
    gate.update(False, 0.5, mode="wait_enter")
    assert gate.update(True, 1.0, mode="wait_enter") == []
    ev = gate.update(True, 1.8, mode="wait_enter")
    assert len(ev) == 1


def test_empty_stable_respects_min_record() -> None:
    gate = PresenceGate(PresenceGateConfig(empty_hold_s=2.0, min_record_s=3.0))
    gate.begin_recording(0.0)
    # 无人但录制不足 3s
    assert gate.update(False, 1.0, mode="recording") == []
    assert gate.update(False, 2.5, mode="recording") == []
    # 录制够了但空场不足 2s（从 2.5 起算空场的话已经... wait empty since 1.0)
    # empty since 1.0, at 3.0: empty=2.0, record=3.0 → fire
    ev = gate.update(False, 3.0, mode="recording")
    assert len(ev) == 1 and ev[0].kind == "empty_stable"


def test_presence_resets_empty_timer() -> None:
    gate = PresenceGate(PresenceGateConfig(empty_hold_s=2.0, min_record_s=1.0))
    gate.begin_recording(0.0)
    gate.update(False, 0.5, mode="recording")
    gate.update(True, 1.0, mode="recording")  # reset empty
    assert gate.update(False, 2.5, mode="recording") == []  # empty 1.5s
    assert gate.update(False, 3.5, mode="recording") == []  # empty 2.0s? from 2.5 → 1.0s
    ev = gate.update(False, 4.5, mode="recording")  # empty from 2.5 = 2.0s
    assert len(ev) == 1


def test_hip_midpoint_in_roi() -> None:
    roi = (0.2, 0.1, 0.8, 0.9)

    def lm(x, y, v=0.9):
        return SimpleNamespace(x=x, y=y, visibility=v)

    # 33-like list with hips at 23/24
    landmarks = [lm(0, 0, 0)] * 33
    landmarks[23] = lm(0.4, 0.5)
    landmarks[24] = lm(0.6, 0.5)
    assert hip_midpoint_in_roi(landmarks, roi) is True
    landmarks[23] = lm(0.05, 0.5)
    landmarks[24] = lm(0.05, 0.5)
    assert hip_midpoint_in_roi(landmarks, roi) is False
    landmarks[23] = lm(0.4, 0.5, 0.1)
    landmarks[24] = lm(0.6, 0.5, 0.1)
    assert hip_midpoint_in_roi(landmarks, roi, vis_thr=0.3) is False


def test_cycle_ignores_samples_captured_before_arming_or_recording_start() -> None:
    """D-30：样本时刻是源帧采集时刻；武装前、开录前采到的样本迟到时不计入。"""
    cycle = PresenceRecordingCycle(
        PresenceGateConfig(enter_stable_s=0.8, empty_hold_s=2.0, min_record_s=0.0)
    )
    cycle.arm_enter(ignore_before=10.0)
    assert cycle.update(True, 9.0) == [] and cycle.update(True, 9.95) == []
    assert cycle.update(True, 10.1) == []
    assert [e.kind for e in cycle.update(True, 10.9)] == ["enter_stable"]
    cycle.recording_started(12.0)
    # 开录前采到的空场样本迟到：不能让离场计时从开录之前算起
    assert cycle.update(False, 11.0) == []
    assert cycle.update(False, 12.5) == []
    assert cycle.update(False, 14.0) == []
    assert [e.kind for e in cycle.update(False, 14.6)] == ["empty_stable"]


def test_presence_sampler_emits_still_and_resets_probe_on_rearm(monkeypatch) -> None:
    resets = 0
    calls = 0

    class _Probe:
        def __call__(self, _pose, _roi):
            nonlocal calls
            calls += 1
            return True, calls >= 2

        def reset(self):
            nonlocal resets
            resets += 1

    class _FakeEngine:
        def infer(self, _img, *, timestamp_ms=None):
            return np.zeros((33, 4), dtype=np.float32), []

        def close(self):
            pass

    monkeypatch.setattr(live_presence_mod, "create_engine", lambda *_a, **_k: _FakeEngine())
    controls = LiveControls()
    controls.arm_occupancy("practice", True)
    seq_counter = 0

    def latest(role):
        nonlocal seq_counter
        if role != PRIMARY:
            return None
        seq_counter += 1
        return CapturedFrame(
            role=PRIMARY,
            bgr=np.zeros((8, 8, 3), dtype=np.uint8),
            captured_at_ns=seq_counter * 1_000_000_000,
            seq=seq_counter,
            generation=1,
        )

    feed = SimpleNamespace(latest=latest)
    token = CancelToken()
    emitted: list[PresenceSample] = []

    def emit(kind, payload):
        assert kind == "presence"
        emitted.append(payload)
        if len(emitted) == 1:
            controls.set_roi((0.25, 0.1, 0.75, 0.9))
        elif len(emitted) >= 2:
            token.cancel("done")

    sampler = PresenceSampler(_Probe(), interval_s=0.0)
    sampler.run(token, feed, controls, emit)
    assert len(emitted) == 2
    assert emitted[0].present is True and emitted[0].still is False
    assert emitted[1].present is True and emitted[1].still is True
    assert resets >= 2


def test_practice_session_command_executor_min_record_clock_timeline() -> None:
    """无头验证 PracticeSession + CommandExecutor 同步确认时钟与 3s 最短录制保护时序。"""
    clock = [110.0]
    state = {"rec": "idle"}
    spoken: list[str] = []

    def noop(*_a, **_k):
        return None

    def start_segment(_payload, on_confirm):
        state["rec"] = "recording"
        seg = SimpleNamespace(segment_id="seg_1", directory=Path("seg_1"))
        on_confirm(seg, None)
        return seg

    ports = WorkflowPorts(
        recorder=SimpleNamespace(
            start_segment=start_segment,
            pause_segment=noop,
            resume_segment=noop,
            finish=lambda *, discard: state.__setitem__("rec", "idle"),
        ),
        occupancy=SimpleNamespace(arm=noop, set_roi=noop),
        announcer=SimpleNamespace(announce=spoken.append),
        ui=SimpleNamespace(
            lock_manual_record=noop,
            status=noop,
            alert=noop,
            show_result=noop,
            refresh_rows=noop,
            refresh=noop,
        ),
    )
    session = PracticeSession(lambda: {"studentId": "001"})
    executor = CommandExecutor(ports, clock=lambda: clock[0])
    executor.dispatch(session, "start", now=clock[0], session_ready=True, roi=(0.3, 0.2, 0.7, 0.9))
    executor.dispatch(session, "presence", present=True, now=110.0, still=True)
    clock[0] = 110.9
    executor.dispatch(session, "presence", present=True, now=110.9, still=True)
    assert state["rec"] == "recording" and spoken == ["开始"]

    # 111.0 离场 -> 113.0 满 2s 空场但仅录 2.1s（< 3.0s），保护期阻止提前停录
    executor.dispatch(session, "presence", present=False, now=111.0, still=True)
    executor.dispatch(session, "presence", present=False, now=113.0, still=True)
    assert state["rec"] == "recording" and spoken == ["开始"]

    # 113.9 满 3.0s 保护期后正常停录并播报结束
    executor.dispatch(session, "presence", present=False, now=113.9, still=True)
    assert state["rec"] == "idle" and spoken == ["开始", "结束"]
