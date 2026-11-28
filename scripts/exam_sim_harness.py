# -*- coding: utf-8 -*-
"""考试无摄像头端到端模拟的驱动原语：模拟应用替身、命令执行、阶段推进、单人模拟与断言统计。

供 ``scripts/sim_exam_flow.py`` 编排各模拟场景复用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from core.workflows import ExamScorebook, ExamSession, PresenceGate


@dataclass
class SimReporter:
    """记录模拟检查项通过/失败次数并统一打印输出。"""

    passed: int = 0
    failed: int = 0

    def log(self, msg: str) -> None:
        print(msg)

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
            self.log(f"  [OK] {name}" + (f" — {detail}" if detail else ""))
        else:
            self.failed += 1
            self.log(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))


@dataclass
class SimApp:
    """无摄像头模拟中的最小宿主替身，记录开录/停录片段与站位检测武装序列。"""

    begins: list = field(default_factory=list)
    ends: list = field(default_factory=list)
    armed: list = field(default_factory=list)
    segments: dict = field(default_factory=dict)
    _stamp: int = 0

    def begin(self, row) -> bool:
        self._stamp += 1
        sid = f"record_sim_{self._stamp:03d}"
        self.begins.append((sid, row.row_id if row else None))
        if row is not None:
            self.segments[row.row_id] = sid
        return True

    def end(self, *, discard: bool, row) -> str:
        rid = row.row_id if row else ""
        sid = self.segments.get(rid, f"record_sim_{self._stamp:03d}")
        self.ends.append((sid, discard, rid))
        return sid


def drive_commands(
    session,
    cmds,
    app: SimApp,
    scorebook: ExamScorebook | None,
    gate: PresenceGate,
    now: float,
    reporter: SimReporter,
    *,
    quiet: bool = False,
) -> None:
    """顺序执行状态机产出的命令集合，并在停录后递归回灌 ``record_stopped``。"""
    for cmd in cmds:
        k, p = cmd.kind, cmd.payload
        if k == "ANNOUNCE":
            if not quiet:
                reporter.log(f"    ANNOUNCE: {p.get('text')}")
        elif k == "ARM_OCCUPANCY":
            app.armed.append(True)
            if session.phase == "recording":
                gate.begin_recording(now)
            else:
                gate.begin_wait_enter()
        elif k == "DISARM_OCCUPANCY":
            app.armed.append(False)
        elif k == "BEGIN_SEGMENT":
            row_id = p.get("row_id")
            row = next((r for r in session.rows if r.row_id == row_id), None)
            ok = app.begin(row)
            if not quiet:
                reporter.check("BEGIN_SEGMENT ok", ok)
            elif not ok:
                reporter.check("BEGIN_SEGMENT ok", False)
            gate.begin_recording(now)
            if scorebook and row:
                scorebook.bind_segment(
                    row,
                    segment_id=app.segments[row.row_id],
                    segment_dir=f"/tmp/{app.segments[row.row_id]}",
                )
                scorebook.update_row(row, status="recording")
        elif k == "END_SEGMENT":
            row_id = p.get("row_id")
            row = next((r for r in session.rows if r.row_id == row_id), None)
            app.end(discard=False, row=row)
            if scorebook and row:
                scorebook.update_row(
                    row,
                    status="completed",
                    front_score=0.80,
                    side_score=0.85,
                    combined_score=0.83,
                    combined_percent=83,
                )
            more = session.handle("record_stopped", now=now + 0.01, discarded=False)
            drive_commands(session, more, app, scorebook, gate, now + 0.01, reporter, quiet=quiet)
            return
        elif k == "DISCARD_SEGMENT":
            row_id = p.get("row_id")
            row = next((r for r in session.rows if r.row_id == row_id), None)
            app.end(discard=True, row=row)
            if scorebook and row:
                scorebook.update_row(row, status="skipped")
            more = session.handle("record_stopped", now=now + 0.01, discarded=True)
            drive_commands(session, more, app, scorebook, gate, now + 0.01, reporter, quiet=quiet)
            return
        elif k == "UPDATE_ROW":
            if scorebook:
                row = next((r for r in session.rows if r.row_id == p.get("row_id")), None)
                if row:
                    fields = {kk: vv for kk, vv in p.items() if kk != "row_id" and hasattr(row, kk)}
                    scorebook.update_row(row, **fields)
        elif k == "EXPORT":
            if not quiet:
                reporter.log("    EXPORT")
        elif k == "UI_LOCK_MANUAL_RECORD":
            if not quiet:
                reporter.log("    LOCK manual record")
        elif k == "UI_UNLOCK_MANUAL_RECORD":
            if not quiet:
                reporter.log("    UNLOCK manual record")


def wait_phase(
    session,
    app: SimApp,
    scorebook: ExamScorebook | None,
    gate: PresenceGate,
    t: float,
    phases: set[str],
    reporter: SimReporter,
    limit: float = 10.0,
    *,
    quiet: bool = False,
) -> float:
    """以 0.1 s 步长推进模拟时钟，直到进入目标阶段集合或超限。"""
    end = t + limit
    while t < end and session.phase not in phases:
        drive_commands(
            session,
            session.handle("tick", now=t),
            app,
            scorebook,
            gate,
            t,
            reporter,
            quiet=quiet,
        )
        t += 0.1
    return t


def sim_student(
    session: ExamSession,
    app: SimApp,
    gate: PresenceGate,
    scorebook: ExamScorebook,
    reporter: SimReporter,
    *,
    t0: float,
    enter_at: float,
    leave_at: float,
    dt: float = 0.1,
    force_finish: bool = False,
    skip_while_recording: bool = False,
    quiet: bool = False,
) -> float:
    """模拟单名考生进框站稳、录制与离场（支持强行结束与录制中跳过）。"""
    t = t0
    max_t = t0 + 90.0
    ends_before = len(app.ends)
    while t < max_t and session.phase not in ("completed", "aborted"):
        drive_commands(
            session,
            session.handle("tick", now=t),
            app,
            scorebook,
            gate,
            t,
            reporter,
            quiet=quiet,
        )

        if session.phase == "wait_enter":
            present = t >= enter_at
            for ev in gate.update(present, t, mode="wait_enter"):
                if ev.kind == "enter_stable":
                    drive_commands(
                        session,
                        session.handle("enter_stable", now=t),
                        app,
                        scorebook,
                        gate,
                        t,
                        reporter,
                        quiet=quiet,
                    )

        if session.phase == "recording":
            if skip_while_recording:
                drive_commands(
                    session,
                    session.handle("skip_current", now=t),
                    app,
                    scorebook,
                    gate,
                    t,
                    reporter,
                    quiet=quiet,
                )
                return t
            if force_finish and t >= leave_at:
                drive_commands(
                    session,
                    session.handle("force_finish_current", now=t),
                    app,
                    scorebook,
                    gate,
                    t,
                    reporter,
                    quiet=quiet,
                )
                return t
            present = t < leave_at
            for ev in gate.update(present, t, mode="recording"):
                if ev.kind == "empty_stable":
                    drive_commands(
                        session,
                        session.handle("empty_stable", now=t),
                        app,
                        scorebook,
                        gate,
                        t,
                        reporter,
                        quiet=quiet,
                    )
                    return t

        if len(app.ends) > ends_before:
            if session.phase == "completed":
                return t
            if session.phase == "calling":
                if session.inter_gap_deadline is not None and t < session.inter_gap_deadline:
                    pass
                elif session.call_guard_deadline is not None or session.inter_gap_deadline is None:
                    return t

        t += dt
    reporter.check("student loop finished in time", t < max_t, f"phase={session.phase} t={t}")
    return t


def tick_until(
    session,
    app: SimApp,
    scorebook: ExamScorebook | None,
    gate: PresenceGate,
    t: float,
    max_ticks: int,
    done,
    reporter: SimReporter,
    *,
    quiet: bool,
) -> float:
    """每 0.05 s 发一次 tick，直到 ``done(session)`` 成立或用满 ``max_ticks`` 次。"""
    for _ in range(max_ticks):
        drive_commands(
            session,
            session.handle("tick", now=t),
            app,
            scorebook,
            gate,
            t,
            reporter,
            quiet=quiet,
        )
        if done(session):
            break
        t += 0.05
    return t


def next_call_or_done(session) -> bool:
    """是否已进入下一轮呼叫保护期、等待进框或整场结束。"""
    return session.phase in ("wait_enter", "completed") or (
        session.phase == "calling" and session.call_guard_deadline is not None
    )
