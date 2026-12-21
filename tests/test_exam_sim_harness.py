# -*- coding: utf-8 -*-
"""考试无摄像头模拟器（``ExamSimRuntime``）回归测试：验证工作流执行器复用与外部可观测契约。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from core.recording import BeginError
from core.workflows import (
    EXPORT_HEADERS,
    ExamCandidate,
    ExamSessionConfig,
    close_scorebook_no_flush,
    load_exam_session,
    write_scorebook_xlsx,
)
from scripts import exam_sim_harness, sim_exam_flow
from scripts.exam_sim_harness import (
    ExamSimRuntime,
    PendingStart,
    next_call_or_done,
    sim_student,
    tick_until,
    wait_phase,
)


def _base_cfg() -> ExamSessionConfig:
    return ExamSessionConfig(
        post_call_guard_s=0.5,
        inter_student_gap_s=0.5,
        enter_stable_s=0.5,
        empty_hold_s=1.0,
        min_record_s=2.0,
    )


def _enter_wait(sim: ExamSimRuntime, start_t: float = 0.0) -> float:
    return wait_phase(sim, start_t, {"wait_enter"}, limit=5.0)


def _trigger_enter_only(sim: ExamSimRuntime, t: float) -> float:
    sim.presence(True, now=t)
    end_t = t + sim.session.config.enter_stable_s
    sim.presence(True, now=end_t)
    return end_t


def _trigger_pending_start(sim: ExamSimRuntime, t: float) -> tuple[float, PendingStart]:
    end_t = _trigger_enter_only(sim, t)
    return end_t, sim.recorder.latest_pending()


def _finish_by_absence(sim: ExamSimRuntime, t_confirm: float) -> float:
    sim.presence(False, now=t_confirm + 0.25)
    sim.presence(False, now=t_confirm + 1.75)
    assert sim.session.phase == "recording"
    end_t = t_confirm + 2.25
    sim.presence(False, now=end_t)
    return end_t


def _run_all_students(
    sim: ExamSimRuntime,
    count: int,
    *,
    t0: float = 0.0,
    dt: float = 0.25,
) -> float:
    t = t0
    cfg = sim.session.config
    for _ in range(count):
        t = wait_phase(sim, t, {"wait_enter", "completed"}, limit=10.0)
        if sim.session.phase == "completed":
            break
        enter_at = t + 0.25
        leave_at = enter_at + cfg.enter_stable_s + 2.5
        t = sim_student(sim, t0=t, enter_at=enter_at, leave_at=leave_at, dt=dt)
        t = tick_until(sim, t, 40, next_call_or_done, dt=0.1)
    return tick_until(sim, t, 60, lambda s: s.phase == "completed", dt=0.1)


def _read_xlsx_rows(path: Path) -> tuple[list[Any], list[list[Any]]]:
    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        ws = wb.active
        all_rows = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()
    assert all_rows, f"empty workbook: {path}"
    return all_rows[0], all_rows[1:]


def _read_session_snapshot(run_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    loaded = load_exam_session(run_dir)
    try:
        rows_info = [
            {
                "name": r.candidate.name,
                "status": r.status,
                "segment_id": r.segment_id,
                "combined_percent": r.combined_percent,
            }
            for r in loaded.scorebook.rows
        ]
        return loaded.run_id, rows_info
    finally:
        close_scorebook_no_flush(loaded.scorebook)


def _recording_update_count(sim: ExamSimRuntime) -> int:
    return sum(1 for _, fields in sim.scorebook.update_calls if fields.get("status") == "recording")


def test_t1_confirm_before_bind_and_duplicate_confirm_idempotent() -> None:
    cfg = _base_cfg()
    cands = [ExamCandidate(1, "S01", "张三", "一班")]
    with ExamSimRuntime.create(cfg, cands, auto_confirm=False, auto_score=True, quiet=True) as sim:
        sim.start_exam(now=0.0, run_id="t1")
        t = _enter_wait(sim)
        refresh_before = sim.ui.refresh_rows_count
        t, pending = _trigger_pending_start(sim, t)
        row = sim.session.rows[0]
        sid = pending.segment.segment_id

        assert row.segment_id is None
        assert sim.scorebook.get_by_segment(sid) is None
        assert sim.scorebook.bind_calls == []
        assert _recording_update_count(sim) == 0
        assert sim.ui.refresh_rows_count == refresh_before
        assert "考试开始" not in sim.announcer.texts
        assert sim.session.presence.phase == "wait_enter"

        for delta in (0.25, 1.5, 3.5):
            sim.presence(False, now=t + delta)
        assert sim.session.phase == "recording"
        assert sim.session.presence.phase == "wait_enter"
        assert sim.recorder.ends == []
        assert row.segment_id is None

        t_confirm = sim.clock.now
        pending.confirm(None)
        assert row.segment_id == sid
        assert sim.scorebook.get_by_segment(sid) is row
        assert len(sim.scorebook.bind_calls) == 1
        assert sim.scorebook.bind_calls[0][1] == sid
        assert _recording_update_count(sim) == 1
        assert sim.announcer.texts.count("考试开始") == 1
        assert sim.ui.refresh_rows_count == refresh_before + 2
        assert sim.session.presence.phase == "recording"

        pending.confirm(None)
        pending.confirm("晚到错误")
        assert pending.confirm_calls == 3
        assert len(sim.scorebook.bind_calls) == 1
        assert _recording_update_count(sim) == 1
        assert sim.announcer.texts.count("考试开始") == 1
        assert row.status == "recording"
        assert row.error_code is None and row.error_message is None
        assert row.segment_id == sid

        _finish_by_absence(sim, t_confirm)
        assert sim.session.phase == "completed"
        assert row.status == "completed"


def test_t2_immediate_begin_failure_retry_and_skip_preserves_failed() -> None:
    cfg = _base_cfg()
    cands_retry = [ExamCandidate(1, "S01", "张三", "一班")]
    with ExamSimRuntime.create(
        cfg, cands_retry, auto_confirm=False, auto_score=True, quiet=True
    ) as sim:
        sim.start_exam(now=0.0, run_id="t2a")
        t = _enter_wait(sim)
        sim.recorder.queue_immediate_failure("stopping")
        t = _trigger_enter_only(sim, t)
        row = sim.session.rows[0]

        assert row.status == "failed"
        assert row.error_code == "begin_failed"
        assert BeginError("stopping").message in (row.error_message or "")
        assert row.segment_id is None
        assert sim.scorebook.bind_calls == []
        assert sim.session.pointer == 0
        assert sim.session.phase == "wait_enter"
        assert sim.occupancy.armed is True

        sim.presence(False, now=t + 0.25)
        t, pending = _trigger_pending_start(sim, t + 0.5)
        pending.confirm(None)
        assert row.segment_id == pending.segment.segment_id
        assert len(sim.scorebook.bind_calls) == 1
        assert row.status == "recording"
        assert row.error_code is None and row.error_message is None
        _finish_by_absence(sim, t)
        assert sim.session.phase == "completed"
        assert row.status == "completed"

    cands_skip = [ExamCandidate(1, "S01", "甲"), ExamCandidate(2, "S02", "乙")]
    with ExamSimRuntime.create(
        cfg, cands_skip, auto_confirm=False, auto_score=True, quiet=True
    ) as sim:
        sim.start_exam(now=0.0, run_id="t2b")
        t = _enter_wait(sim)
        sim.recorder.queue_immediate_failure("stopping")
        t = _trigger_enter_only(sim, t)
        assert sim.session.rows[0].status == "failed"

        sim.dispatch("skip_current", now=t + 0.25)
        assert sim.session.rows[0].status == "failed"
        assert sim.session.pointer == 1
        wait_phase(sim, t + 0.25, {"wait_enter"}, limit=5.0)
        assert sim.session.phase == "wait_enter"
        assert sim.session.current is sim.session.rows[1]


def test_t3_async_begin_failure_retry_and_stale_callback_ignored() -> None:
    cfg = _base_cfg()
    cands = [ExamCandidate(1, "S01", "李四", "一班")]
    with ExamSimRuntime.create(cfg, cands, auto_confirm=False, auto_score=True, quiet=True) as sim:
        sim.start_exam(now=0.0, run_id="t3")
        t = _enter_wait(sim)
        t, p1 = _trigger_pending_start(sim, t)
        row = sim.session.rows[0]
        assert row.segment_id is None
        assert sim.scorebook.bind_calls == []

        p1.confirm("侧面：首帧写出超时")
        assert row.status == "failed"
        assert row.error_code == "begin_failed"
        assert row.error_message == "侧面：首帧写出超时"
        assert row.segment_id is None
        assert sim.session.pointer == 0
        assert sim.session.phase == "wait_enter"
        assert sim.scorebook.bind_calls == []

        sim.presence(False, now=t + 0.25)
        t, p2 = _trigger_pending_start(sim, t + 0.5)
        assert p2 is not p1
        assert p2.segment.segment_id != p1.segment.segment_id

        p1.confirm(None)
        assert row.segment_id is None
        assert sim.scorebook.get_by_segment(p1.segment.segment_id) is None
        assert sim.scorebook.bind_calls == []
        assert "考试开始" not in sim.announcer.texts

        p2.confirm(None)
        assert row.segment_id == p2.segment.segment_id
        assert sim.scorebook.get_by_segment(p1.segment.segment_id) is None
        assert sim.scorebook.get_by_segment(p2.segment.segment_id) is row
        assert len(sim.scorebook.bind_calls) == 1
        assert sim.scorebook.bind_calls[0][1] == p2.segment.segment_id
        assert row.status == "recording"
        assert row.error_code is None and row.error_message is None

        _finish_by_absence(sim, t)
        assert sim.session.phase == "completed"
        assert row.status == "completed"


@pytest.mark.parametrize(
    "action",
    ["skip_current", "force_finish_current", "abort_exam", "session_stopped"],
)
def test_t4_late_callback_ignored_after_stop_variants(action: str) -> None:
    cfg = _base_cfg()
    cands = [ExamCandidate(1, "S01", "甲"), ExamCandidate(2, "S02", "乙")]
    with ExamSimRuntime.create(cfg, cands, auto_confirm=False, auto_score=True, quiet=True) as sim:
        sim.start_exam(now=0.0, run_id=f"t4-{action}")
        t = _enter_wait(sim)
        t, pending = _trigger_pending_start(sim, t)
        row0, row1 = sim.session.rows[0], sim.session.rows[1]
        sid = pending.segment.segment_id

        stop_t = t + 0.25
        if action == "session_stopped":
            sim.stop_session(now=stop_t)
        else:
            sim.dispatch(action, now=stop_t)

        pending.confirm(None)
        pending.confirm("迟到失败")

        assert row0.segment_id is None
        assert sim.scorebook.get_by_segment(sid) is None
        assert sim.scorebook.bind_calls == []
        assert "考试开始" not in sim.announcer.texts
        assert row0.combined_percent is None
        assert row1.segment_id is None and row1.status == "pending"

        if action == "skip_current":
            assert row0.status == "skipped"
            assert any(discard for _, discard, _ in sim.recorder.ends)
            t = wait_phase(sim, stop_t, {"wait_enter"}, limit=5.0)
            assert sim.session.current is row1
            t, p2 = _trigger_pending_start(sim, t)
            pending.confirm(None)
            assert row1.segment_id is None
            p2.confirm(None)
            assert row1.segment_id == p2.segment.segment_id
            assert len(sim.scorebook.bind_calls) == 1
            assert row0.status == "skipped" and row0.segment_id is None
        elif action == "force_finish_current":
            assert row0.status == "processing"
            assert row0.front_score is None and row0.side_score is None
            assert any(not discard for _, discard, _ in sim.recorder.ends)
        else:
            assert row0.status == "skipped"
            assert sim.session.phase == "aborted"
            assert sim.ui.manual_locked is False
            assert sim.occupancy.armed is False


def test_t5_pause_then_confirm_then_resume_timing() -> None:
    cfg = _base_cfg()
    cands = [ExamCandidate(1, "S01", "张三", "一班")]
    with ExamSimRuntime.create(cfg, cands, auto_confirm=False, auto_score=True, quiet=True) as sim:
        sim.start_exam(now=0.0, run_id="t5")
        t = _enter_wait(sim)
        t, pending = _trigger_pending_start(sim, t)
        row = sim.session.rows[0]

        sim.dispatch("pause", now=t + 0.25)
        assert sim.recorder.pause_count == 1
        assert sim.occupancy.armed is False
        assert sim.session.phase == "paused"

        pending.confirm(None)
        assert row.segment_id == pending.segment.segment_id
        assert len(sim.scorebook.bind_calls) == 1
        assert sim.session.presence.phase != "recording"
        assert sim.recorder.ends == []

        sim.presence(False, now=t + 5.0)
        assert sim.session.phase == "paused"
        assert sim.recorder.ends == []

        t_resume = t + 5.25
        sim.dispatch("resume", now=t_resume)
        assert sim.recorder.resume_count == 1
        assert sim.occupancy.armed is True
        assert sim.session.phase == "recording"
        assert sim.session.presence.phase == "recording"

        _finish_by_absence(sim, t_resume)
        assert sim.session.phase == "completed"
        assert row.status == "completed"


def test_t6_postprocess_failure_retest_and_scoring_row_switch(tmp_path: Path) -> None:
    cfg = _base_cfg()
    run_dir = tmp_path / "run"
    score_path = run_dir / "scores.xlsx"
    cands = [ExamCandidate(1, "S01", "王五", "一班")]
    with ExamSimRuntime.create(
        cfg,
        cands,
        score_path=score_path,
        run_dir=run_dir,
        auto_confirm=True,
        auto_score=False,
        quiet=True,
    ) as sim:
        sim.start_exam(now=0.0, run_id="t6")
        t = _run_all_students(sim, 1, t0=0.0)
        row0 = sim.scorebook.rows[0]
        sid1 = row0.segment_id
        assert sid1 is not None and row0.status == "processing"

        sim.fail_segment(sid1, error_code="side_recording_failed", message="侧面录像失败")
        assert row0.status == "failed"
        assert row0.error_code == "side_recording_failed"
        assert row0.error_message == "侧面录像失败"

        row1 = sim.queue_retest(row0.candidate)
        assert row1.attempt_index == 2
        assert sim.session.phase == "ready"

        sim.start_exam(now=t + 1.0, run_id="t6")
        _run_all_students(sim, 1, t0=t + 1.0)
        sid2 = row1.segment_id
        assert sid2 is not None and sid2 != sid1 and row1.status == "processing"

        sim.complete_segment(sid2, combined_percent=92)
        assert row1.status == "completed"
        assert row1.combined_percent == 92
        assert row1.is_scoring_row is True
        assert row0.is_scoring_row is False
        assert len(sim.scorebook.bind_calls) == 2


def test_t7_real_scorebook_single_export_and_external_readback(tmp_path: Path) -> None:
    cfg = _base_cfg()
    run_dir = tmp_path / "run"
    score_path = run_dir / "scores.xlsx"
    cands = [
        ExamCandidate(1, "2026001", "张三", "一班"),
        ExamCandidate(2, "2026002", "李四", "一班"),
        ExamCandidate(3, "2026003", "王五", "一班"),
    ]
    with ExamSimRuntime.create(
        cfg,
        cands,
        score_path=score_path,
        run_dir=run_dir,
        auto_confirm=True,
        auto_score=True,
        quiet=True,
    ) as sim:
        sim.start_exam(now=0.0, run_id="t7")
        _run_all_students(sim, 3, t0=0.0)

        assert sim.session.phase == "completed"
        assert sim.scorebook.flush_calls == 1
        assert len(sim.scorebook.bind_calls) == 3
        assert sim.scorebook.write_error is None
        assert any("成绩已写入" in s for s in sim.ui.statuses)
        assert score_path.is_file() and score_path.stat().st_size > 0

        headers, data_rows = _read_xlsx_rows(score_path)
        assert tuple(headers[: len(EXPORT_HEADERS)]) == EXPORT_HEADERS
        assert len(data_rows) == 3
        idx_name = EXPORT_HEADERS.index("姓名")
        idx_score = EXPORT_HEADERS.index("综合分")
        idx_status = EXPORT_HEADERS.index("状态")
        idx_seg = EXPORT_HEADERS.index("片段ID")
        assert [r[idx_name] for r in data_rows] == ["张三", "李四", "王五"]
        assert all(r[idx_status] == "completed" for r in data_rows)
        assert all(r[idx_score] == 83 for r in data_rows)
        assert len({r[idx_seg] for r in data_rows if r[idx_seg]}) == 3

        run_id, snap_rows = _read_session_snapshot(run_dir)
        assert run_id == "t7"
        assert len(snap_rows) == 3
        assert all(r["status"] == "completed" and r["segment_id"] for r in snap_rows)
        assert len({r["segment_id"] for r in snap_rows}) == 3


def test_t8_export_failures_visible_and_retry_recovery(tmp_path: Path) -> None:
    cfg = _base_cfg()
    run_dir = tmp_path / "run"
    score_path = run_dir / "scores.xlsx"
    cands = [ExamCandidate(1, "S01", "赵六", "一班")]
    write_mode = "locked"

    def controlled_write(path: Path, rows: list[Any]) -> None:
        if write_mode == "locked":
            raise PermissionError("file locked by Excel")
        if write_mode == "oserror":
            raise OSError("disk full")
        write_scorebook_xlsx(path, rows)

    with ExamSimRuntime.create(
        cfg,
        cands,
        score_path=score_path,
        run_dir=run_dir,
        write_fn=controlled_write,
        auto_confirm=True,
        auto_score=True,
        quiet=True,
    ) as sim:
        sim.start_exam(now=0.0, run_id="t8")
        _run_all_students(sim, 1, t0=0.0)

        assert sim.session.phase == "completed"
        assert not score_path.exists()
        assert "scorebook_locked" in (sim.scorebook.write_error or "")
        assert any("scorebook_locked" in s for s in sim.ui.statuses)
        assert not any("成绩已写入" in s for s in sim.ui.statuses)

        write_mode = "oserror"
        sim.export_now()
        assert "scorebook_write_failed" in (sim.scorebook.write_error or "")
        assert "disk full" in (sim.scorebook.write_error or "")
        assert "scorebook_write_failed" in sim.ui.statuses[-1]
        assert not score_path.exists()

        write_mode = "ok"
        sim.export_now()
        assert sim.scorebook.write_error is None
        assert "成绩已写入" in sim.ui.statuses[-1]
        assert score_path.is_file()

        headers, data_rows = _read_xlsx_rows(score_path)
        assert tuple(headers[: len(EXPORT_HEADERS)]) == EXPORT_HEADERS
        assert len(data_rows) == 1
        assert data_rows[0][EXPORT_HEADERS.index("姓名")] == "赵六"
        assert data_rows[0][EXPORT_HEADERS.index("状态")] == "completed"
        assert data_rows[0][EXPORT_HEADERS.index("综合分")] == 83


def test_t9_legacy_dispatcher_removed_and_cli_contract(capsys: pytest.CaptureFixture[str]) -> None:
    assert not hasattr(exam_sim_harness, "drive_commands")
    assert not hasattr(exam_sim_harness, "SimApp")

    rc = sim_exam_flow.main(["--students", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "RESULT:" in out and "0 failed" in out and "SIMULATION_OK" in out

    rc_stress = sim_exam_flow.main(["--only-stress", "--students", "4"])
    out_stress = capsys.readouterr().out
    assert rc_stress == 0
    assert "SCENARIO 5:" in out_stress
    assert "SCENARIO 1:" not in out_stress
    assert "SCENARIO 8:" not in out_stress
    assert "RESULT:" in out_stress and "0 failed" in out_stress and "SIMULATION_OK" in out_stress


def test_t10_no_writer_thread_leak_after_close(tmp_path: Path) -> None:
    before_ids = {t.ident for t in threading.enumerate() if "exam-scorebook-writer" in t.name}
    cfg = _base_cfg()
    cands = [ExamCandidate(1, "S01", "孙七", "一班")]

    ok_dir = tmp_path / "ok"
    with ExamSimRuntime.create(
        cfg,
        cands,
        score_path=ok_dir / "scores.xlsx",
        run_dir=ok_dir,
        auto_confirm=True,
        auto_score=True,
        quiet=True,
    ) as sim:
        sim.start_exam(now=0.0, run_id="t10-ok")
        _run_all_students(sim, 1, t0=0.0)
        assert sim.session.phase == "completed"

    def always_locked(_path: Path, _rows: list[Any]) -> None:
        raise PermissionError("locked")

    fail_dir = tmp_path / "fail"
    with ExamSimRuntime.create(
        cfg,
        cands,
        score_path=fail_dir / "scores.xlsx",
        run_dir=fail_dir,
        write_fn=always_locked,
        auto_confirm=True,
        auto_score=True,
        quiet=True,
    ) as sim:
        sim.start_exam(now=0.0, run_id="t10-fail")
        _run_all_students(sim, 1, t0=0.0)
        assert "scorebook_locked" in (sim.scorebook.write_error or "")

    after_ids = {t.ident for t in threading.enumerate() if "exam-scorebook-writer" in t.name}
    assert after_ids - before_ids == set()
