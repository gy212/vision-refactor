# -*- coding: utf-8 -*-
"""考试会话协作者：双摄启动编排、台账建立与移交、场次快照持久化、开考预检、ROI 校验与收尾清理。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import logging
from pathlib import Path
import time
from typing import Any, Protocol

from core.foundation import EXAM_ROI, EXAM_ROI_ROTATE, PreferenceStore
from core.workflows import (
    IDLE_PHASES,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    PresenceGateConfig,
    PresenceRecordingCycle,
    WorkflowPorts,
    exam_config_to_dict,
    save_exam_session,
)

from apps.tk.controllers.exam_rules import (
    NO_SCOREBOOK_TEXT,
    NO_SELECTION_TEXT,
    exam_start_guard,
    retest_refusal,
    roi_problem,
    start_refusal,
)

_logger = logging.getLogger(__name__)


class ExamHost(Protocol):
    """主窗口为考试提供的公共接口。"""

    workflows: Any
    exam_scorebooks: Any

    def exam_ports(self, *, ui: Any, announcer: Any) -> WorkflowPorts: ...
    def exam_preflight(self, **kw: Any) -> list[str]: ...
    def set_exam_mode(self, active: bool) -> None: ...
    def lock_manual_record(self, locked: bool) -> None: ...
    def exam_primary_rotation(self) -> int: ...
    def exam_record_dir(self) -> Path: ...
    def post(self, callback: Callable[[], Any]) -> Any: ...
    def exam_closed(self, controller: Any) -> None: ...


class ExamView(Protocol):
    """考试面板对控制器暴露的最小视图接口。"""

    def info(self, title: str, text: str) -> None: ...
    def error(self, title: str, text: str) -> None: ...
    def ask(self, title: str, text: str) -> bool: ...
    def set_phase(self, text: str) -> None: ...
    def set_status(self, text: str) -> None: ...
    def set_present(self, text: str) -> None: ...
    def set_announce(self, text: str) -> None: ...
    def set_roi(self, roi: tuple[float, float, float, float]) -> None: ...
    def show_rows(self, rows: Sequence[ExamResultRow]) -> None: ...
    def select_row(self, row_id: str) -> None: ...
    def selected(self) -> tuple[str, str] | None: ...
    def is_open(self) -> bool: ...
    def destroy(self) -> None: ...


def run_cleanup(step_name: str, fn: Callable[[], Any]) -> None:
    """执行收尾清理动作并在失败时记录告警，避免掩盖后续清理步骤。"""
    try:
        fn()
    except Exception:
        _logger.warning("考试控制器清理步骤失败：%s", step_name, exc_info=True)


def release_exam_locks(host: Any, occupancy: Any) -> None:
    """统一解除冻结考试配置、站位门控、考试模式与手动录制锁。"""
    if hasattr(host, "set_exam_scoring_config"):
        host.set_exam_scoring_config(None)
    for label, release in (
        ("disarm_occupancy", lambda: occupancy.arm(False)),
        ("exit_exam_mode", lambda: host.set_exam_mode(False)),
        ("unlock_manual_record", lambda: host.lock_manual_record(False)),
    ):
        run_cleanup(label, release)


def build_presence_cycle(timing: ExamSessionConfig) -> PresenceRecordingCycle:
    """按最新节拍配置构造进退场检测门控。"""
    return PresenceRecordingCycle(
        PresenceGateConfig(
            enter_stable_s=timing.enter_stable_s,
            empty_hold_s=timing.empty_hold_s,
            min_record_s=timing.min_record_s,
        )
    )


def session_state_signature(session: ExamSession) -> tuple[Any, ...]:
    """生成用于增量节流保存的场次状态签名。"""
    rows_sig = tuple((r.row_id, r.status, r.combined_percent, len(r.reviews)) for r in session.rows)
    return (session.phase, session.pointer, session.run_id, rows_sig)


def persist_exam_snapshot(
    run_dir: Path | None,
    scorebook: Any,
    session: ExamSession,
    *,
    exam_config: Any,
    last_sig: tuple[Any, ...] | None = None,
    force: bool = False,
) -> tuple[Any, ...] | None:
    """场次状态或台账行变更时自动原子写入 ``exam_session.json``。"""
    if run_dir is None or not isinstance(scorebook, ExamScorebook):
        return last_sig
    scorebook.session_phase = session.phase
    sig = session_state_signature(session)
    if not force and sig == last_sig:
        return last_sig
    try:
        save_exam_session(
            run_dir,
            scorebook,
            phase=session.phase,
            pending_queue=scorebook.pending_candidates(),
            exam_config=exam_config or scorebook.exam_config,
            run_id=session.run_id,
            session_config=asdict(session.config),
        )
    except Exception:
        _logger.warning("保存考试场次快照失败：%s", run_dir, exc_info=True)
    return sig


def ensure_exam_scorebook(
    host: Any,
    session: ExamSession,
    scorebook: Any,
    run_dir: Path | None,
    exam_config: Any,
    *,
    run_id: str = "",
) -> tuple[Any, Path | None, str]:
    """确保当前场次已创建或挂载台账，并同步注册到全局台账表。"""
    if scorebook is None:
        resolved_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        run_dir = Path(host.exam_record_dir()) / f"exam_{resolved_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        scorebook = ExamScorebook(
            path=run_dir / "成绩汇总.xlsx",
            run_dir=run_dir,
            exam_config=exam_config,
            roster=[r.candidate for r in session.rows],
            run_id=resolved_id,
            session_phase=session.phase,
            session_config=asdict(session.config),
        )
        scorebook.load_candidates([r.candidate for r in session.rows])
    else:
        resolved_id = session.run_id or run_id or time.strftime("%Y%m%d_%H%M%S")
        if (
            isinstance(scorebook, ExamScorebook)
            and exam_config is not None
            and not scorebook.exam_config
        ):
            scorebook.exam_config = exam_config_to_dict(exam_config)
    session.rows = scorebook.rows
    host.exam_scorebooks.register(resolved_id, scorebook)
    return scorebook, run_dir, resolved_id


def hand_over_scorebook(host: Any, scorebook: Any) -> None:
    """将退出考试时的台账冲刷落盘；仍有后台评分行时转交独立宿主托管。"""
    run_cleanup("scorebook_flush", scorebook.flush)
    if any(row.status == "processing" for row in scorebook.rows):
        host.exam_scorebooks.detach(scorebook)
        return
    run_cleanup("scorebook_close", scorebook.close)


def save_validated_roi(
    values: Callable[[], Sequence[float]],
    *,
    host: Any,
    occupancy: Any,
    view: Any,
) -> tuple[float, float, float, float] | None:
    """校验、持久化并向站位检测器分发 ROI。"""
    try:
        roi = tuple(float(v) for v in values())
    except Exception:
        view.error("ROI", "ROI 数值无效")
        return None
    problem = roi_problem(roi)
    if problem:
        view.error("ROI", problem)
        return None
    try:
        rotate = int(host.exam_primary_rotation())
    except Exception:
        rotate = 0
    PreferenceStore().update({EXAM_ROI: roi, EXAM_ROI_ROTATE: rotate})
    view.set_roi(roi)
    occupancy.set_roi(roi)
    view.set_status("ROI 已保存")
    return roi  # type: ignore[return-value]


def preflight_and_guard_start(
    host: Any,
    session: ExamSession,
    *,
    exam_config: Any,
    auto_start_dual: bool,
    can_resume: bool,
) -> str | None:
    """纯只读开考前置检查：通过返回 None，失败返回首条原因且不修改 ``session.phase``。"""
    if exam_config is not None:
        errors = exam_start_guard(session, exam_config, can_resume=can_resume)
        if errors:
            return errors[0]
        problems = host.exam_preflight(exam_config=exam_config, auto_start_dual=auto_start_dual)
        return problems[0] if problems else None
    refusal = start_refusal(session)
    if refusal:
        return refusal
    problems = host.exam_preflight()
    return problems[0] if problems else None


def resolve_retest_target(
    session: ExamSession,
    row_by_id: Mapping[str, ExamResultRow],
    selected: tuple[str, str] | None,
) -> ExamResultRow | None:
    """解析重考操作目标行：优先当前表格选中行，其次当前进行中考生。"""
    if selected is not None:
        row_id, student_id = selected
        row = row_by_id.get(row_id)
        if row is not None or not student_id:
            return row
        return next((r for r in session.rows if r.candidate.student_id == student_id), None)
    if session.current is not None and session.phase not in IDLE_PHASES:
        return session.current
    return None


def prepare_retest_row(
    scorebook: Any,
    session: ExamSession,
    selected: ExamResultRow | None,
) -> tuple[ExamResultRow | None, tuple[str, bool] | None, str, str]:
    """校验重考资格并向台账与状态机队尾追加重考行；返回 ``(row, (msg, is_error), summary, phase_before)``。"""
    if selected is None:
        return None, (NO_SELECTION_TEXT, False), "", ""
    if scorebook is None:
        return None, (NO_SCOREBOOK_TEXT, True), "", ""
    cand = selected.candidate
    same = [r for r in session.rows if r.candidate.student_id == cand.student_id]
    refusal = retest_refusal(selected, same)
    if refusal:
        return None, (refusal, False), "", ""
    phase_before = session.phase
    row = scorebook.append_retest(cand)
    session.rows = scorebook.rows
    session.queue_retest_row(row)
    summary = f"已追加重考：{cand.name} 第{row.attempt_index}次（队尾，学号 {cand.student_id}）"
    return row, None, summary, phase_before


def teardown_exam_resources(
    *,
    host: Any,
    session: ExamSession,
    executor: Any,
    scorebook: Any,
    announcer: Any,
    persist_fn: Callable[[], None],
    abort_running: bool,
) -> None:
    """退出工作台或关闭主窗口时，按模式中止/停会、兜底丢弃录制、停播报、落盘并移交台账。"""
    try:
        if abort_running:
            if session.phase not in IDLE_PHASES:
                executor.run(session, session.handle("abort_exam", now=time.monotonic()))
        else:
            executor.dispatch(session, "session_stopped", now=time.monotonic())
    except Exception:
        _logger.warning(
            "考试收尾状态流转失败（abort_running=%s），兜底丢弃录制片段",
            abort_running,
            exc_info=True,
        )
        run_cleanup(
            "discard_recording",
            lambda: executor.ports.recorder.finish(discard=True),
        )
    release_exam_locks(host, executor.ports.occupancy)
    run_cleanup("close_announcer", announcer.close)
    if scorebook is not None:
        persist_fn()
        if abort_running:
            hand_over_scorebook(host, scorebook)
        else:
            run_cleanup("scorebook_flush", scorebook.flush)
            host.exam_scorebooks.detach(scorebook)


class DualLaunchCoordinator:
    """双摄自启动协调器：持有挂起状态并通过显式端口回调推进或回滚开考。"""

    def __init__(
        self,
        *,
        host: Any,
        occupancy: Any,
        is_alive: Callable[[], bool],
        on_launch: Callable[[str, Any], None],
        on_status: Callable[[str], None],
        on_alert: Callable[[str, str], None],
        on_sync: Callable[[], None],
    ) -> None:
        self._host = host
        self._occupancy = occupancy
        self._is_alive = is_alive
        self._on_launch = on_launch
        self._on_status = on_status
        self._on_alert = on_alert
        self._on_sync = on_sync
        self._pending: dict[str, Any] | None = None

    @property
    def awaiting(self) -> bool:
        return self._pending is not None

    def clear(self) -> None:
        self._pending = None

    def begin(self, run_id: str, exam_config: Any) -> bool:
        """挂起等待双摄就绪；启动失败或取消时不建台账目录。"""
        self._pending = {"run_id": run_id, "exam_config": exam_config}
        self._host.set_exam_mode(True)
        self._host.lock_manual_record(True)
        self._on_status("正在拉起双摄，就绪后自动开始考试…")
        self._on_sync()
        try:
            self._host.start_dual_session()
        except Exception as exc:
            self.cancel(error_msg=f"双摄启动失败：{exc}")
            return False
        if not self._is_alive():
            self._pending = None
            return False
        if self._host.is_dual_ready():
            self.poll()
        elif not self._host.is_session_active():
            self.cancel(error_msg="双摄未启动，请检查摄像头后重试")
            return False
        return True

    def poll(self) -> bool:
        """检查挂起中的双摄是否就绪或失败；已消费返回 True。"""
        if self._pending is None or not hasattr(self._host, "is_dual_ready"):
            return False
        if self._host.is_dual_ready():
            pending, self._pending = self._pending, None
            if self._is_alive():
                self._on_launch(pending["run_id"], pending["exam_config"])
            return True
        if not self._host.is_session_active():
            self.cancel(error_msg="双摄启动失败，请检查摄像头后重试")
            return True
        return False

    def cancel(self, *, error_msg: str = "") -> None:
        """双摄未就绪或用户取消时撤销模式与锁定并提示。"""
        self._pending = None
        release_exam_locks(self._host, self._occupancy)
        if error_msg and self._is_alive():
            self._on_alert("无法开考", error_msg)
        self._on_sync()
