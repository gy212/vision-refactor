# -*- coding: utf-8 -*-
"""考试无摄像头端到端模拟的驱动原语与工作流端口替身（复用真实执行器、路由与台账）。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.recording import BeginError, SegmentUpdate
from core.workflows import (
    Command,
    CommandExecutor,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    ScorebookRegistry,
    WorkflowHost,
    WorkflowPorts,
)


def _emit(reporter: SimReporter | None, quiet: bool, msg: str) -> None:
    if not quiet:
        reporter.log(msg) if reporter is not None else print(msg)


@dataclass
class SimReporter:
    """记录模拟检查项通过/失败次数并统一打印输出。"""

    passed: int = 0
    failed: int = 0

    def log(self, msg: str) -> None:
        print(msg)

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        tag = "OK" if cond else "FAIL"
        self.passed += int(bool(cond))
        self.failed += int(not cond)
        self.log(f"  [{tag}] {name}" + (f" — {detail}" if detail else ""))


@dataclass
class SimClock:
    """作为执行器与外部事件单一时间源的虚拟单调时钟。"""

    now: float = 0.0

    def __call__(self) -> float:
        return self.now

    def sync(self, value: float) -> float:
        self.now = max(self.now, float(value))
        return self.now

    def set(self, value: float) -> float:
        self.now = float(value)
        return self.now

    def advance(self, delta: float) -> float:
        self.now += float(delta)
        return self.now


@dataclass(frozen=True)
class SimSegmentRef:
    """无设备录制端口产出的最小片段引用，满足 ``record_started`` 契约。"""

    segment_id: str
    directory: Path
    row_id: str | None = None
    exam_run_id: str = ""


@dataclass
class PendingStart:
    """可控异步开录确认句柄，直接把回调交回 ``CommandExecutor``。"""

    segment: SimSegmentRef
    row_id: str | None
    payload: dict[str, Any]
    on_confirm: Callable[[Any, str | None], None]
    confirm_calls: int = 0

    def confirm(self, error: str | None = None) -> None:
        self.confirm_calls += 1
        self.on_confirm(self.segment, error)


@dataclass
class SimRecorder:
    """实现 ``SegmentControl`` 的无摄像头录制替身，不直接操作台账。"""

    segment_root: Path
    auto_confirm: bool = True
    on_finished: Callable[[SimSegmentRef, bool], None] | None = None
    begins: list[tuple[str, str | None]] = field(default_factory=list)
    ends: list[tuple[str, bool, str]] = field(default_factory=list)
    pending_starts: list[PendingStart] = field(default_factory=list)
    finished_segments: list[tuple[SimSegmentRef, bool]] = field(default_factory=list)
    active_segment: SimSegmentRef | None = None
    paused: bool = False
    pause_count: int = 0
    resume_count: int = 0
    _stamp: int = 0
    _script: deque[tuple[str, str]] = field(default_factory=deque)

    def queue_immediate_failure(self, reason: str = "stopping") -> None:
        self._script.append(("immediate_failure", reason))

    def queue_deferred_start(self) -> None:
        self._script.append(("defer", ""))

    def queue_auto_confirm(self) -> None:
        self._script.append(("auto", ""))

    def latest_pending(self) -> PendingStart:
        if not self.pending_starts:
            raise RuntimeError("当前没有待确认的开录请求")
        return self.pending_starts[-1]

    def start_segment(
        self, payload: dict[str, Any], on_confirm: Callable[[Any, str | None], None]
    ) -> Any:
        default_mode = "auto" if self.auto_confirm else "defer"
        mode, reason = self._script.popleft() if self._script else (default_mode, "")
        if mode == "immediate_failure":
            return BeginError(reason)
        self._stamp += 1
        sid = f"record_sim_{self._stamp:03d}"
        row_id = None if payload.get("row_id") is None else str(payload.get("row_id"))
        exam = payload.get("exam")
        run_id = str(exam.get("exam_run_id") or "") if isinstance(exam, Mapping) else ""
        seg = SimSegmentRef(sid, self.segment_root / sid, row_id=row_id, exam_run_id=run_id)
        self.begins.append((sid, row_id))
        self.active_segment, self.paused = seg, False
        pending = PendingStart(seg, row_id, dict(payload), on_confirm)
        self.pending_starts.append(pending) if mode == "defer" else pending.confirm(None)
        return seg

    def pause_segment(self) -> None:
        self.paused = True
        self.pause_count += 1

    def resume_segment(self) -> None:
        self.paused = False
        self.resume_count += 1

    def finish(self, *, discard: bool) -> None:
        seg = self.active_segment
        self.active_segment, self.paused = None, False
        if seg is None:
            return
        flag = bool(discard)
        self.ends.append((seg.segment_id, flag, seg.row_id or ""))
        self.finished_segments.append((seg, flag))
        if self.on_finished is not None:
            self.on_finished(seg, flag)


@dataclass
class SimOccupancy:
    """实现 ``OccupancyControl`` 的占位开关替身，去抖逻辑由状态机负责。"""

    armed: bool = False
    arm_history: list[bool] = field(default_factory=list)
    roi: tuple[float, float, float, float] | None = None

    def arm(self, armed: bool) -> None:
        self.armed = bool(armed)
        self.arm_history.append(self.armed)

    def set_roi(self, roi: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = roi
        self.roi = (float(x1), float(y1), float(x2), float(y2))


@dataclass
class SimAnnouncer:
    """实现 ``Announcer`` 的播报记录替身。"""

    texts: list[str] = field(default_factory=list)
    reporter: SimReporter | None = None
    quiet: bool = False

    def announce(self, text: str) -> None:
        self.texts.append(text)
        _emit(self.reporter, self.quiet, f"    ANNOUNCE: {text}")


@dataclass
class SimUi:
    """实现 ``WorkflowUi`` 全部六方法的界面反馈记录替身。"""

    reporter: SimReporter | None = None
    quiet: bool = False
    manual_locked: bool = False
    lock_history: list[bool] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    alerts: list[tuple[str, str, bool]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    refresh_rows_count: int = 0
    refresh_count: int = 0

    def lock_manual_record(self, locked: bool) -> None:
        self.manual_locked = bool(locked)
        self.lock_history.append(self.manual_locked)
        label = "LOCK" if self.manual_locked else "UNLOCK"
        _emit(self.reporter, self.quiet, f"    {label} manual record")

    def status(self, text: str) -> None:
        self.statuses.append(text)
        _emit(self.reporter, self.quiet, f"    STATUS: {text}")

    def alert(self, title: str, text: str, *, error: bool = False) -> None:
        self.alerts.append((title, text, bool(error)))
        level = "ERR" if error else "INFO"
        _emit(self.reporter, self.quiet, f"    ALERT[{level}]: {title}: {text}")

    def show_result(self, record: dict[str, Any]) -> None:
        self.results.append(dict(record))

    def refresh_rows(self) -> None:
        self.refresh_rows_count += 1

    def refresh(self) -> None:
        self.refresh_count += 1


class ObservedScorebook(ExamScorebook):
    """记录绑定、行更新与显式落盘次数的真实 ``ExamScorebook`` 观测子类。"""

    def __init__(self, **kwargs: Any) -> None:
        self.bind_calls: list[tuple[str, str, str | None]] = []
        self.update_calls: list[tuple[str, dict[str, Any]]] = []
        self.flush_calls: int = 0
        super().__init__(**kwargs)

    def bind_segment(self, row: ExamResultRow, *, segment_id: str, segment_dir: str | None) -> None:
        self.bind_calls.append((row.row_id, segment_id, segment_dir))
        super().bind_segment(row, segment_id=segment_id, segment_dir=segment_dir)

    def update_row(self, row: ExamResultRow, **fields: Any) -> None:
        self.update_calls.append((row.row_id, dict(fields)))
        super().update_row(row, **fields)

    def flush(
        self, *, timeout: float = 5.0, raise_on_error: bool = False, only_if_dirty: bool = False
    ) -> None:
        self.flush_calls += 1
        super().flush(timeout=timeout, raise_on_error=raise_on_error, only_if_dirty=only_if_dirty)


@dataclass
class ExamSimRuntime:
    """考试模拟组合根：装配真实执行器、路由、登记表与无设备端口替身。"""

    session: ExamSession
    scorebook: ObservedScorebook
    registry: ScorebookRegistry
    host: WorkflowHost
    clock: SimClock
    recorder: SimRecorder
    occupancy: SimOccupancy
    announcer: SimAnnouncer
    ui: SimUi
    ports: WorkflowPorts
    executor: CommandExecutor
    reporter: SimReporter | None = None
    quiet: bool = False
    auto_score: bool = True
    session_token: object = field(default_factory=object)
    _registered_run_ids: list[str] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        cfg: ExamSessionConfig,
        candidates: list[ExamCandidate],
        *,
        score_path: Path | None = None,
        run_dir: Path | None = None,
        write_fn: Callable[[Path, list[ExamResultRow]], None] | None = None,
        throttle_s: float = 0.1,
        exam_config: Any = None,
        run_id: str = "",
        reporter: SimReporter | None = None,
        quiet: bool = False,
        auto_confirm: bool = True,
        auto_score: bool = True,
        segment_root: Path | None = None,
    ) -> ExamSimRuntime:
        s, reg, clk = ExamSession(cfg), ScorebookRegistry(), SimClock()
        s.load_roster(candidates)
        sb_kw: dict[str, Any] = {"path": score_path, "run_dir": run_dir, "write_fn": write_fn}
        sb_kw.update(throttle_s=throttle_s, exam_config=exam_config, run_id=run_id)
        sb = ObservedScorebook(**sb_kw)
        sb.load_candidates(candidates)
        s.rows = sb.rows
        h = WorkflowHost(reg)
        root = Path(
            segment_root or (Path(run_dir) / "segments" if run_dir else "/tmp/sim_segments")
        )
        rec, occ = SimRecorder(root, auto_confirm=auto_confirm), SimOccupancy()
        ann, ui = (
            SimAnnouncer(reporter=reporter, quiet=quiet),
            SimUi(reporter=reporter, quiet=quiet),
        )
        ports = WorkflowPorts(rec, occ, ann, ui, sb)
        ex = CommandExecutor(ports, clock=clk)
        runtime = cls(s, sb, reg, h, clk, rec, occ, ann, ui, ports, ex, reporter, quiet, auto_score)
        if run_id:
            runtime._register_scorebook(run_id)
        if auto_score:
            rec.on_finished = runtime._on_segment_finished
        h.activate(s, ex)
        h.session_started(runtime.session_token)
        return runtime

    def __enter__(self) -> ExamSimRuntime:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _resolve_now(self, now: float | None) -> float:
        return self.clock.now if now is None else self.clock.sync(now)

    def _register_scorebook(self, run_id: str) -> None:
        key = str(run_id).strip()
        if key:
            self.scorebook.run_id = key
            self.registry.register(key, self.scorebook)
            if key not in self._registered_run_ids:
                self._registered_run_ids.append(key)

    def _on_segment_finished(self, seg: SimSegmentRef, discard: bool) -> None:
        if not discard and self.auto_score:
            self.complete_segment(seg.segment_id, exam_run_id=seg.exam_run_id)

    def start_exam(
        self, *, now: float | None = 0.0, run_id: str = "sim_run", exam_config: Any = None
    ) -> None:
        kw: dict[str, Any] = {"now": self._resolve_now(now)}
        self.host.session_started(self.session_token)
        if run_id:
            self._register_scorebook(run_id)
            kw["run_id"] = run_id
        if exam_config is not None:
            kw["exam_config"] = exam_config
        self.host.dispatch("start_exam", **kw)
        if self.session.run_id:
            self._register_scorebook(self.session.run_id)

    def tick(self, now: float | None = None) -> None:
        self.host.tick(self._resolve_now(now))

    def dispatch(self, event: str, *, now: float | None = None, **kw: Any) -> None:
        self.host.dispatch(event, now=self._resolve_now(now), **kw)

    def presence(self, present: bool, now: float, *, still: bool = True) -> None:
        if not self.occupancy.armed:
            return
        self.clock.sync(now)
        self.host.presence(self.session_token, bool(present), float(now), still=bool(still))

    def stop_session(self, *, now: float | None = None) -> None:
        self.host.session_stopped(self._resolve_now(now))

    def end_session(self, *, now: float | None = None, status: str = "") -> None:
        self.host.session_ended(self.session_token, self._resolve_now(now), status=status)

    def confirm_latest_start(
        self, error: str | None = None, *, now: float | None = None
    ) -> PendingStart:
        self._resolve_now(now)
        pending = self.recorder.latest_pending()
        pending.confirm(error)
        return pending

    def queue_retest(self, candidate: ExamCandidate) -> ExamResultRow:
        row = self.scorebook.append_retest(candidate)
        self.session.rows = self.scorebook.rows
        self.session.queue_retest_row(row)
        return row

    def complete_segment(
        self,
        segment_id: str,
        *,
        front_score: float = 0.80,
        side_score: float = 0.85,
        combined_percent: int = 83,
        exam_run_id: str | None = None,
    ) -> None:
        rid = self.session.run_id if exam_run_id is None else exam_run_id
        vals = (segment_id, "completed", "模拟评分完成", front_score, side_score, combined_percent)
        self.host.segment_update(SegmentUpdate(*vals, exam_run_id=rid), route=False)

    def fail_segment(
        self,
        segment_id: str,
        *,
        error_code: str = "recording_failed",
        message: str = "模拟录制失败",
        exam_run_id: str | None = None,
    ) -> None:
        rid = self.session.run_id if exam_run_id is None else exam_run_id
        upd = SegmentUpdate(segment_id, "failed", message, error_code=error_code, exam_run_id=rid)
        self.host.segment_update(upd, route=False)

    def export_now(self) -> None:
        self.executor.run(self.session, [Command("EXPORT")])

    def close(self) -> None:
        self.host.deactivate(self.session)
        for rid in self._registered_run_ids:
            self.registry.unregister(rid, close=False)
        self._registered_run_ids.clear()
        self.registry.close_all()
        self.scorebook.close()


def wait_phase(runtime: ExamSimRuntime, t: float, phases: set[str], limit: float = 10.0) -> float:
    """以 0.1 s 步长推进模拟时钟，直到进入目标阶段集合或超限。"""
    end = t + limit
    while t < end and runtime.session.phase not in phases:
        runtime.tick(t)
        t += 0.1
    return t


def sim_student(
    runtime: ExamSimRuntime,
    *,
    t0: float,
    enter_at: float,
    leave_at: float,
    dt: float = 0.1,
    force_finish: bool = False,
    skip_while_recording: bool = False,
) -> float:
    """模拟单名考生进框站稳、录制与离场（支持强行结束与录制中跳过）。"""
    t, max_t, s = t0, t0 + 90.0, runtime.session
    ends_before = len(runtime.recorder.ends)
    while t < max_t and s.phase not in ("completed", "aborted"):
        runtime.tick(t)
        if s.phase == "wait_enter":
            runtime.presence(t >= enter_at, t)
        if s.phase == "recording":
            if skip_while_recording:
                runtime.dispatch("skip_current", now=t)
                return t
            if force_finish and t >= leave_at:
                runtime.dispatch("force_finish_current", now=t)
                return t
            runtime.presence(t < leave_at, t)
        if len(runtime.recorder.ends) > ends_before:
            dl = s.inter_gap_deadline
            ready = dl is None or t >= dl or s.call_guard_deadline is not None
            if s.phase == "completed" or (s.phase == "calling" and ready):
                return t
        t += dt
    if runtime.reporter is not None:
        runtime.reporter.check("student loop finished in time", t < max_t, f"phase={s.phase} t={t}")
    return t


def tick_until(
    runtime: ExamSimRuntime,
    t: float,
    max_ticks: int,
    done: Callable[[ExamSession], bool],
    dt: float = 0.05,
) -> float:
    """按固定步长推进 tick，直到 ``done(session)`` 成立或用满 ``max_ticks`` 次。"""
    for _ in range(max_ticks):
        runtime.tick(t)
        if done(runtime.session):
            break
        t += dt
    return t


def next_call_or_done(session: ExamSession) -> bool:
    """是否已进入下一轮呼叫保护期、等待进框或整场结束。"""
    return session.phase in ("wait_enter", "completed") or (
        session.phase == "calling" and session.call_guard_deadline is not None
    )
