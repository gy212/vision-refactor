# -*- coding: utf-8 -*-
from __future__ import annotations

from types import SimpleNamespace

from core.workflows import ExamCandidate
from core.workflows import ExamSession, ExamSessionConfig


def _cands(n: int = 2) -> list[ExamCandidate]:
    return [ExamCandidate(i + 1, f"S{i + 1}", f"名{i + 1}") for i in range(n)]


def _kinds(cmds) -> list[str]:
    return [c.kind for c in cmds]


def test_happy_path_two_students() -> None:
    s = ExamSession(ExamSessionConfig(post_call_guard_s=1.0, inter_student_gap_s=0.5))
    s.load_roster(_cands(2))
    assert s.phase == "ready"
    cmds = s.handle("start_exam", now=0.0, run_id="r1")
    assert s.phase == "calling"
    assert "ANNOUNCE" in _kinds(cmds)
    assert "SCHEDULE_CALL_GUARD" in _kinds(cmds)

    cmds = s.handle("tick", now=1.0)
    assert s.phase == "wait_enter"
    assert "ARM_OCCUPANCY" in _kinds(cmds)

    cmds = s.handle("enter_stable", now=2.0)
    assert s.phase == "recording"
    assert "BEGIN_SEGMENT" in _kinds(cmds)
    assert not any(c.kind == "UPDATE_ROW" and c.payload.get("status") == "recording" for c in cmds)

    cmds = s.handle("empty_stable", now=10.0)
    assert s.phase == "finishing"
    assert "END_SEGMENT" in _kinds(cmds)

    cmds = s.handle("record_stopped", now=10.1)
    assert s.pointer == 1
    # gap then call
    cmds = s.handle("tick", now=10.1 + 0.5)
    assert s.phase == "calling"
    assert any("名2" in (c.payload.get("text") or "") for c in cmds if c.kind == "ANNOUNCE")


def test_skip_before_record() -> None:
    s = ExamSession(ExamSessionConfig(inter_student_gap_s=0.0, post_call_guard_s=0.0))
    s.load_roster(_cands(2))
    s.handle("start_exam", now=0.0)
    s.handle("tick", now=0.0)  # guard 0 → wait_enter
    cmds = s.handle("skip_current", now=1.0)
    assert s.rows[0].status == "skipped"
    assert s.pointer == 1
    # gap 0 → immediate next on tick
    cmds = s.handle("tick", now=1.0)
    assert s.phase == "calling"
    assert s.current.candidate.student_id == "S2"


def test_skip_while_recording_discards() -> None:
    s = ExamSession()
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0)
    s.handle("call_guard_elapsed", now=2.0)
    s.handle("enter_stable", now=3.0)
    cmds = s.handle("skip_current", now=4.0)
    assert "DISCARD_SEGMENT" in _kinds(cmds)
    assert s.phase == "finishing"


def test_force_finish_from_recording() -> None:
    s = ExamSession()
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0)
    s.handle("call_guard_elapsed", now=1.5)
    s.handle("enter_stable", now=2.0)
    cmds = s.handle("force_finish_current", now=2.1)  # < min_record 也允许
    assert "END_SEGMENT" in _kinds(cmds)
    assert s.phase == "finishing"


def test_pause_resume_wait_enter() -> None:
    s = ExamSession()
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0)
    s.handle("call_guard_elapsed", now=2.0)
    assert s.phase == "wait_enter"
    s.handle("pause", now=3.0)
    assert s.phase == "paused"
    cmds = s.handle("resume", now=4.0)
    assert s.phase == "wait_enter"
    assert "ARM_OCCUPANCY" in _kinds(cmds)


def test_begin_failed_does_not_advance_allows_retry() -> None:
    """开录失败：记 failed，不 advance；回到 wait_enter 供重试/skip。"""
    s = ExamSession(ExamSessionConfig(inter_student_gap_s=0.0, post_call_guard_s=0.0))
    s.load_roster(_cands(2))
    s.handle("start_exam", now=0.0)
    s.handle("tick", now=0.0)
    s.handle("enter_stable", now=1.0)
    assert s.phase == "recording"
    cmds = s.handle("begin_failed", now=1.1, message="writer busy")
    assert s.rows[0].status == "failed"
    assert s.rows[0].error_code == "begin_failed"
    assert s.pointer == 0  # 不得静默跳过
    assert s.phase == "wait_enter"
    assert "ARM_OCCUPANCY" in _kinds(cmds)
    assert any(c.kind == "UPDATE_ROW" and c.payload.get("status") == "failed" for c in cmds)
    # 重试：再次 enter_stable
    s.handle("enter_stable", now=2.0)
    assert s.phase == "recording"
    assert s.pointer == 0
    assert s.rows[0].status == "recording"
    # 或 skip 离开
    s2 = ExamSession(ExamSessionConfig(inter_student_gap_s=0.0, post_call_guard_s=0.0))
    s2.load_roster(_cands(2))
    s2.handle("start_exam", now=0.0)
    s2.handle("tick", now=0.0)
    s2.handle("enter_stable", now=1.0)
    s2.handle("begin_failed", now=1.1, message="x")
    s2.handle("skip_current", now=2.0)
    assert s2.pointer == 1
    assert s2.rows[0].status == "failed"


def test_abort_while_paused_from_recording_discards() -> None:
    s = ExamSession()
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0)
    s.handle("call_guard_elapsed", now=2.0)
    s.handle("enter_stable", now=3.0)
    s.handle("pause", now=4.0)
    assert s.phase == "paused"
    assert s.paused_from == "recording"
    cmds = s.handle("abort_exam", now=5.0)
    assert s.phase == "aborted"
    assert "DISCARD_SEGMENT" in _kinds(cmds)
    assert s.rows[0].status == "skipped"
    assert s.rows[0].error_code == "exam_aborted"
    assert s.locked is False


def test_retest_after_complete_does_not_reset_pointer_to_zero() -> None:
    """整场完成后追加重考再 start，应从 pending 重考行叫号，不回到 0 号。"""
    s = ExamSession(ExamSessionConfig(inter_student_gap_s=0.0, post_call_guard_s=0.0))
    s.load_roster(_cands(2))
    s.handle("start_exam", now=0.0)
    # 跳过两人至 completed
    s.handle("tick", now=0.0)
    s.handle("skip_current", now=1.0)
    s.handle("tick", now=1.0)
    s.handle("tick", now=1.0)
    s.handle("skip_current", now=2.0)
    assert s.phase == "completed"
    assert s.rows[0].status == "skipped"
    assert s.rows[1].status == "skipped"

    # 给第一人追加重考
    row = s.append_retest_row(s.rows[0].candidate)
    assert s.phase == "ready"
    assert row.status == "pending"
    assert row.attempt_index == 2

    cmds = s.handle("start_exam", now=3.0, run_id="r2")
    assert s.phase == "calling"
    assert s.pointer == 2  # 队尾重考行
    assert s.current is not None
    assert s.current.attempt_index == 2
    assert s.rows[0].status == "skipped"  # 历史不丢
    assert any("名1" in (c.payload.get("text") or "") for c in cmds if c.kind == "ANNOUNCE")


def test_retest_after_abort_resumes_remaining_queue_before_tail_retest() -> None:
    """中止后补考应恢复 ready，但不能跳过原名单中仍 pending 的考生。"""
    s = ExamSession(ExamSessionConfig(inter_student_gap_s=0.0, post_call_guard_s=0.0))
    s.load_roster(_cands(2))
    s.handle("start_exam", now=0.0)
    s.handle("tick", now=0.0)
    s.handle("enter_stable", now=1.0)
    s.handle("abort_exam", now=2.0)
    assert s.phase == "aborted"
    assert s.rows[0].status == "skipped"
    assert s.rows[1].status == "pending"

    retest = s.append_retest_row(s.rows[0].candidate)

    assert s.phase == "ready"
    assert s.pointer == 0
    assert retest.attempt_index == 2
    assert s.rows[-1] is retest

    cmds = s.handle("start_exam", now=3.0, run_id="resumed")
    assert s.phase == "calling"
    assert s.pointer == 1
    assert s.current is s.rows[1]
    assert any("名2" in (c.payload.get("text") or "") for c in cmds if c.kind == "ANNOUNCE")


def test_complete_exports() -> None:
    s = ExamSession(ExamSessionConfig(inter_student_gap_s=0.0, post_call_guard_s=0.0))
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0)
    s.handle("tick", now=0.0)
    s.handle("enter_stable", now=1.0)
    s.handle("empty_stable", now=5.0)
    cmds = s.handle("record_stopped", now=5.1)
    assert s.phase == "completed"
    assert "EXPORT" in _kinds(cmds)


def test_presence_samples_captured_before_arming_or_pause_are_ignored() -> None:
    """D-30：叫号守护期间与暂停前采到的样本迟到时不算进场。"""
    s = ExamSession(ExamSessionConfig(post_call_guard_s=1.0))
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0)
    s.handle("tick", now=1.0)  # 守护结束，从 1.0 起等进场
    assert s.phase == "wait_enter"
    for t in (0.2, 0.5, 0.95):  # 守护期间采到的帧
        assert s.handle("presence", present=True, now=t) == []
    assert s.handle("presence", present=True, now=1.1) == []
    s.handle("pause", now=1.5)
    s.handle("resume", now=3.0)
    for t in (1.4, 2.0, 2.9):  # 暂停前与暂停期间采到的帧
        assert s.handle("presence", present=True, now=t) == []
    assert s.handle("presence", present=True, now=3.1) == []
    cmds = s.handle("presence", present=True, now=3.95)
    assert "BEGIN_SEGMENT" in _kinds(cmds)


def _to_recording(s: ExamSession) -> None:
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0, run_id="r1")
    s.handle("call_guard_elapsed", now=2.0)
    cmds = s.handle("enter_stable", now=3.0)
    assert _kinds(cmds) == ["BEGIN_SEGMENT"]  # "考试开始"等两路写出首帧后才播报（D-27）


def test_exam_announces_start_after_confirmation_and_pause_pauses_recording() -> None:
    """D-28：录制中暂停同时暂停录像，恢复时继续；等待到位时暂停只暂停流程。"""
    s = ExamSession()
    _to_recording(s)
    segment = SimpleNamespace(segment_id="seg1", directory=None)
    cmds = s.handle("record_started", now=3.3, segment=segment)
    assert cmds[0].kind == "ANNOUNCE" and cmds[0].payload["text"] == "考试开始"
    assert "BIND_SEGMENT_PENDING" in _kinds(cmds)
    assert _kinds(s.handle("pause", now=5.0)) == ["DISARM_OCCUPANCY", "PAUSE_SEGMENT"]
    assert _kinds(s.handle("resume", now=8.0)) == ["RESUME_SEGMENT", "ARM_OCCUPANCY"]
    assert s.phase == "recording"
    s2 = ExamSession()
    s2.load_roster(_cands(1))
    s2.handle("start_exam", now=0.0)
    s2.handle("call_guard_elapsed", now=2.0)
    assert _kinds(s2.handle("pause", now=3.0)) == ["DISARM_OCCUPANCY"]
    assert _kinds(s2.handle("resume", now=4.0)) == ["ARM_OCCUPANCY"]


def test_exam_confirmation_or_failure_arriving_while_paused() -> None:
    s = ExamSession()
    _to_recording(s)
    s.handle("pause", now=3.1)  # 确认到达前暂停
    cmds = s.handle(
        "record_started", now=3.3, segment=SimpleNamespace(segment_id="seg1", directory=None)
    )
    assert "BIND_SEGMENT_PENDING" in _kinds(cmds) and s.phase == "paused"
    s = ExamSession()
    _to_recording(s)
    s.handle("pause", now=3.1)
    cmds = s.handle("begin_failed", now=3.5, message="侧面：写盘失败")
    assert "ARM_OCCUPANCY" not in _kinds(cmds) and s.rows[0].error_message == "侧面：写盘失败"
    assert s.phase == "paused" and s.paused_from == "wait_enter"
    assert _kinds(s.handle("resume", now=6.0)) == ["ARM_OCCUPANCY"]
    assert s.phase == "wait_enter"


def test_exam_session_resumes_from_loaded_session_and_resets_interrupted_recording(
    tmp_path: Path,
) -> None:
    """断点续考：保留已完成考生成绩/尝试序号/run_id，把中断时处于 recording 的行重置为 pending 并续考。"""
    from core.evaluation import ExamScoringConfig
    from core.workflows import (
        ExamScorebook,
        ScorebookRegistry,
        load_exam_session,
        save_exam_session,
    )

    cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    run_dir = tmp_path / "exam_20261201_140000"
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, exam_config=cfg, run_id="20261201_140000"
    )
    book.load_candidates(_cands(3))
    book.update_row(book.rows[0], status="completed", combined_percent=88, combined_score=0.88)
    book.update_row(book.rows[1], status="recording")
    save_exam_session(run_dir, book, phase="recording")
    book.close()

    loaded = load_exam_session(run_dir)
    assert loaded.can_resume is True
    assert [c.student_id for c in loaded.pending_queue] == ["S2", "S3"]

    resumed = ExamSession.resume(
        loaded, config=ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0)
    )
    assert resumed.phase == "ready"
    assert resumed.run_id == "20261201_140000"
    assert resumed.pointer == 1
    assert resumed.rows[0].status == "completed" and resumed.rows[0].combined_percent == 88
    assert resumed.rows[1].status == "pending"

    registry = ScorebookRegistry()
    registry.mount(loaded.scorebook)
    cmds = resumed.handle("start_exam", now=0.0)
    assert any("名2" in str(c.payload.get("text") or "") for c in cmds if c.kind == "ANNOUNCE")
    assert resumed.run_id == "20261201_140000"
    registry.close_all()


def test_p0_4_resume_resets_processing_row_with_stale_segment_and_clears_index(tmp_path) -> None:
    """跨进程恢复时，无终态结果的 processing(segment_id) 行应重置为 pending 并清理旧 segment 绑定。"""
    import json
    from core.recording.finalizer import SegmentUpdate
    from core.workflows.exam import (
        ExamResultRow,
        ExamScorebook,
        ScorebookRegistry,
        load_exam_session,
        save_exam_session,
    )

    run_dir = tmp_path / "exam_p04_a"
    c1 = ExamCandidate(order=1, student_id="S001", name="考生一")
    c2 = ExamCandidate(order=2, student_id="S002", name="考生二")
    book = ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="20261201_150000")
    book.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="completed",
                segment_id="seg_1",
                combined_score=0.88,
                combined_percent=88,
            ),
            ExamResultRow(
                candidate=c2,
                status="processing",
                segment_id="seg_2",
                segment_dir=str(run_dir / "seg_2"),
            ),
        ],
        roster=[c1, c2],
        run_id="20261201_150000",
    )
    save_exam_session(run_dir, book, phase="running", run_id="20261201_150000")
    # 也写入残留但无终态评分的 segment_dir，确保不会被误回填成 completed
    seg2_dir = run_dir / "seg_2"
    seg2_dir.mkdir(parents=True, exist_ok=True)
    (seg2_dir / "result.json").write_text(
        json.dumps({"status": "processing", "message": "interrupted"}, ensure_ascii=False),
        encoding="utf-8",
    )

    loaded = load_exam_session(run_dir)
    assert loaded.can_resume is True
    resumed = ExamSession.resume(loaded)
    assert resumed.phase == "ready"
    assert resumed.pointer == 1
    assert resumed.rows[1].status == "pending"
    assert resumed.rows[1].segment_id is None
    assert resumed.rows[1].segment_dir is None
    assert loaded.scorebook.get_by_segment("seg_2") is None

    registry = ScorebookRegistry()
    registry.mount(loaded.scorebook)
    cmds = resumed.handle("start_exam", now=0.0)
    assert any("考生二" in str(c.payload.get("text") or "") for c in cmds if c.kind == "ANNOUNCE")
    # 旧进程迟到的 segment_id 更新必须被拒绝，不得回填到已重置行
    late = SegmentUpdate(
        segment_id="seg_2",
        status="completed",
        message="late",
        combined_percent=77,
        exam_run_id="20261201_150000",
    )
    assert registry.apply(late) is None
    assert resumed.rows[1].status == "pending"
    registry.close_all()


def test_p0_4_noncontiguous_queue_never_overwrites_completed_or_skipped_rows() -> None:
    """非连续队列下跳过或录完后，指针必须跳向下一条 pending 行，绝不覆写已完成或已跳过行。"""
    from core.workflows.exam import ExamResultRow, ExamScorebook

    c1 = ExamCandidate(order=1, student_id="S001", name="考生一")
    c2 = ExamCandidate(order=2, student_id="S002", name="考生二")
    c3 = ExamCandidate(order=3, student_id="S003", name="考生三")
    c4 = ExamCandidate(order=4, student_id="S004", name="考生四")

    # 场景 B1：[processing(None), completed(88), pending] -> skip_current 直接落到 S3
    book1 = ExamScorebook()
    book1.restore_rows(
        [
            ExamResultRow(candidate=c1, status="processing"),
            ExamResultRow(
                candidate=c2, status="completed", combined_score=0.88, combined_percent=88
            ),
            ExamResultRow(candidate=c3, status="pending"),
        ],
        roster=[c1, c2, c3],
    )
    session1 = ExamSession(phase="wait_enter", rows=book1.rows, pointer=0)
    session1.handle("skip_current", now=10.0)
    assert session1.pointer == 2
    assert session1.phase == "calling"
    cmds1 = session1.handle("tick", now=12.5)
    assert any("考生三" in str(c.payload.get("text") or "") for c in cmds1 if c.kind == "ANNOUNCE")
    session1.handle("tick", now=14.5)
    assert session1.phase == "wait_enter"
    session1.handle("enter_stable", now=15.0)
    assert session1.rows[1].status == "completed"
    assert session1.rows[1].combined_percent == 88
    assert session1.rows[2].status == "recording"

    # 场景 B2：[recording, skipped, completed(91), pending] -> record_stopped 跨过 skipped 与 completed 直达 S4
    book2 = ExamScorebook()
    book2.restore_rows(
        [
            ExamResultRow(candidate=c1, status="recording"),
            ExamResultRow(candidate=c2, status="skipped", error_message="请假"),
            ExamResultRow(
                candidate=c3, status="completed", combined_score=0.91, combined_percent=91
            ),
            ExamResultRow(candidate=c4, status="pending"),
        ],
        roster=[c1, c2, c3, c4],
    )
    session2 = ExamSession(phase="recording", rows=book2.rows, pointer=0)
    session2.handle("force_finish_current", now=20.0)
    assert session2.phase == "finishing"
    session2.handle("record_stopped", now=20.5)
    assert session2.pointer == 3
    cmds2 = session2.handle("tick", now=23.0)
    assert session2.rows[1].status == "skipped"
    assert session2.rows[2].status == "completed"
    assert session2.rows[2].combined_percent == 91
    assert any("考生四" in str(c.payload.get("text") or "") for c in cmds2 if c.kind == "ANNOUNCE")


def test_p1_16_resume_sanitizes_invalid_session_config(tmp_path) -> None:
    """ExamSession.resume 应对 NaN/bool/负数的 session_config 字段回退默认并保留合法字段。"""
    import json
    from core.workflows.exam import ExamScorebook, ExamSessionConfig, load_exam_session

    run_dir = tmp_path / "exam_p116_cfg"
    c1 = ExamCandidate(order=1, student_id="S001", name="考生一")
    book = ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="20261201_151000")
    book.load_candidates([c1])
    snap_path = book.save_session(phase="paused", run_id="20261201_151000")
    assert snap_path is not None
    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    raw["session_config"] = {
        "post_call_guard_s": "NaN",
        "min_record_s": True,
        "enter_stable_s": -2.0,
        "empty_hold_s": 2.5,
    }
    snap_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    loaded = load_exam_session(run_dir)
    resumed = ExamSession.resume(loaded)
    defaults = ExamSessionConfig()
    assert resumed.config.post_call_guard_s == defaults.post_call_guard_s
    assert resumed.config.min_record_s == defaults.min_record_s
    assert resumed.config.enter_stable_s == defaults.enter_stable_s
    assert resumed.config.empty_hold_s == 2.5


def test_r2_p0_1_load_roster_clears_old_and_resumed_run_id(tmp_path) -> None:
    """换名单导入时 load_roster 必须在源头清零旧 run_id（含完赛场次与恢复历史场次）。"""
    from core.evaluation import ExamScoringConfig
    from core.workflows import ExamScorebook, load_exam_session, save_exam_session

    # 1. 完赛后换名单开新场：不得沿用上一场的 run_id
    s = ExamSession(ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0))
    s.load_roster(_cands(1))
    s.handle("start_exam", now=0.0, run_id="old_finished_run")
    s.handle("tick", now=0.0)
    s.handle("enter_stable", now=1.0)
    s.handle("empty_stable", now=5.0)
    s.handle("record_stopped", now=5.1)
    assert s.phase == "completed"
    assert s.run_id == "old_finished_run"

    s.load_roster([ExamCandidate(1, "NEW1", "新考生甲")])
    assert s.run_id == ""
    assert s.phase == "ready"
    assert s.pointer == 0
    assert s.run_active is False
    s.handle("start_exam", now=10.0)
    assert s.run_id != ""
    assert s.run_id != "old_finished_run"

    # 2. 打开/恢复历史场次后换名单：必须清空历史 run_id；空名单同样清空
    run_dir = tmp_path / "exam_20261201_090000"
    cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, exam_config=cfg, run_id="20261201_090000"
    )
    book.load_candidates(_cands(1))
    book.update_row(book.rows[0], status="completed", combined_percent=90, combined_score=0.9)
    save_exam_session(run_dir, book, phase="completed", run_id="20261201_090000")
    book.close()

    loaded = load_exam_session(run_dir)
    resumed = ExamSession.resume(loaded)
    assert resumed.run_id == "20261201_090000"
    resumed.load_roster([ExamCandidate(1, "NEW2", "新考生乙")])
    assert resumed.run_id == ""
    assert resumed.phase == "ready"
    resumed.load_roster([])
    assert resumed.run_id == ""
    assert resumed.phase == "idle"
    loaded.scorebook.close()
