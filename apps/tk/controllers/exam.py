# -*- coding: utf-8 -*-
"""考试控制器：名单导入与恢复、配置冻结、自动拉起双摄开考、重考、场次快照持久化与关窗收尾。

叫号状态机与命令执行在 ``core.workflows``；控制器经 ``ExamHost`` 与主窗口及录制/会话控制器协作，
经 ``ExamView`` 更新界面，并自己实现 ``WorkflowUi`` 供 ``CommandExecutor`` 回写状态。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import time
from typing import Any, Protocol

from core.foundation import EXAM_ROI, EXAM_ROSTER_PATH, PreferenceStore
from core.workflows import (
    IDLE_PHASES,
    Announcer,
    Command,
    CommandExecutor,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    LoadedExamSession,
    RosterError,
    WorkflowPorts,
    import_roster_xlsx,
)

from apps.tk.controllers.exam_rules import session_config
from apps.tk.controllers.exam_snapshot import (
    begin_dual_launch,
    build_presence_cycle,
    cancel_dual_launch,
    ensure_exam_scorebook,
    execute_retest,
    finish_dual_launch,
    hand_over_scorebook,
    persist_exam_snapshot,
    preflight_and_guard_start,
    release_exam_locks,
    resolve_retest_target,
    run_cleanup,
    save_validated_roi,
    teardown_exam_session,
)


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
    def exam_closed(self, controller: "ExamController") -> None: ...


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


class ExamController:
    """考试运行控制器，串联名单、双摄自启动、叫号与实时台账持久化。"""

    def __init__(
        self,
        host: ExamHost,
        view: ExamView,
        *,
        prefs: dict | None = None,
        announcer: Any = None,
        restore: bool = True,
    ) -> None:
        self.host = host
        self.view = view
        prefs = PreferenceStore().raw() if prefs is None else prefs
        self.session = ExamSession(session_config(prefs))
        self.roi = EXAM_ROI.read(prefs)
        self.run_dir: Path | None = None
        self.exam_config: Any = None
        self._awaiting_dual: dict[str, Any] | None = None
        self._last_saved_sig: tuple[Any, ...] | None = None
        self.on_sync: Callable[[], None] | None = None
        self._announcer = (
            announcer if announcer is not None else Announcer(on_text=self._on_announce_text)
        )
        self.executor = CommandExecutor(host.exam_ports(ui=self, announcer=self._announcer))
        self.scorebook = None
        self._closing = False
        self._row_by_id: dict[str, ExamResultRow] = {}
        view.set_roi(self.roi)
        if restore:
            self.restore_roster(EXAM_ROSTER_PATH.read(prefs))
        host.workflows.activate(self.session, self.executor)

    @property
    def awaiting_dual_start(self) -> bool:
        return self._awaiting_dual is not None

    @property
    def scorebook(self) -> ExamScorebook | None:
        return self._scorebook

    @scorebook.setter
    def scorebook(self, book: ExamScorebook | None) -> None:
        self._scorebook = book
        executor = self.__dict__.get("executor")
        if executor is not None:
            executor.ports.scorebook = book

    def _on_announce_text(self, text: str) -> None:
        self.host.post(lambda: self.view.is_open() and self.view.set_announce(f"播报：{text}"))

    def is_alive(self) -> bool:
        return not self._closing and self.view.is_open()

    def index_rows(self) -> None:
        self._row_by_id = {r.row_id: r for r in self.session.rows}

    def set_pending_dual(self, run_id: str, exam_config: Any) -> None:
        self._awaiting_dual = {"run_id": run_id, "exam_config": exam_config}

    def pop_pending_dual(self) -> dict[str, Any] | None:
        pending, self._awaiting_dual = self._awaiting_dual, None
        return pending

    def clear_pending_dual(self) -> None:
        self._awaiting_dual = None

    def close_announcer(self) -> None:
        run_cleanup("close_announcer", self._announcer.close)

    def finalize_detach(self) -> None:
        self._closing = True
        self.host.workflows.deactivate(self.session)
        self.host.exam_closed(self)
        run_cleanup("destroy_exam_view", self.view.destroy)

    def notify_sync(self) -> None:
        if self.on_sync is not None:
            self.on_sync()

    def _set_host_scoring_config(self, cfg: Any) -> None:
        if hasattr(self.host, "set_exam_scoring_config"):
            self.host.set_exam_scoring_config(cfg)

    def apply_timing_config(self, timing: ExamSessionConfig) -> None:
        """更新考试节拍参数；空闲阶段同步更新进退场检测门控。"""
        self.session.config = timing
        if self.session.phase in IDLE_PHASES:
            self.session.presence = build_presence_cycle(timing)

    def can_resume_session(self) -> bool:
        """存在已挂载台账且尚有待考考生时可断点续考。"""
        if self.scorebook is None or self.session.phase not in {"ready", "aborted"}:
            return False
        return any(r.status == "pending" for r in self.session.rows)

    # ------------------------------------------------------------------ 名单与历史加载
    def can_import(self) -> bool:
        if not self.is_alive():
            return False
        if self.session.phase in IDLE_PHASES and not self.awaiting_dual_start:
            return True
        self.view.error("无法导入", f"当前阶段 {self.session.phase}，请先中止当前考试再更换名单")
        return False

    def import_roster(self, path: Path) -> None:
        if not self.is_alive():
            return
        try:
            count = self.load_roster(path, persist=True)
        except RosterError as exc:
            self.alert("导入失败", exc.message, error=True)
            return
        self.status(f"已导入 {count} 人")

    def load_roster(self, path: Path, *, persist: bool) -> int:
        candidates = import_roster_xlsx(path)
        self.replace_roster(candidates)
        if persist:
            PreferenceStore().set(EXAM_ROSTER_PATH, str(path.resolve()))
        return len(candidates)

    def restore_roster(self, raw_path: str) -> None:
        if not raw_path:
            self.refresh_rows()
            return
        try:
            count = self.load_roster(Path(raw_path), persist=False)
        except RosterError as exc:
            self.refresh_rows()
            self.view.set_status(f"上次名单未能恢复：{exc.message}；请重新导入")
            return
        self.view.set_status(f"已恢复上次名单：{count} 人")

    def replace_roster(self, candidates: list[ExamCandidate]) -> None:
        """导入新名单等同新场次：移交旧台账并释放模式与录制锁。"""
        if self.scorebook is not None:
            hand_over_scorebook(self.host, self.scorebook)
            self.scorebook = None
        self.run_dir = self.exam_config = self._last_saved_sig = None
        release_exam_locks(self.host, self.executor.ports.occupancy)
        self.session.load_roster(candidates)
        self.index_rows()
        self.refresh_rows()
        self.notify_sync()

    def load_loaded_session(
        self, loaded: LoadedExamSession, *, timing: ExamSessionConfig | None = None
    ) -> None:
        """挂载历史场次用于打开复核或断点续考。"""
        if self.scorebook is not None and self.scorebook is not loaded.scorebook:
            hand_over_scorebook(self.host, self.scorebook)
        self.host.exam_scorebooks.mount(loaded.scorebook, run_id=loaded.run_id)
        self.scorebook = loaded.scorebook
        self.run_dir = loaded.run_dir
        self.exam_config = loaded.exam_config
        self._last_saved_sig = None
        self.session = ExamSession.resume(loaded, config=timing or self.session.config)
        self.host.workflows.activate(self.session, self.executor)
        self.index_rows()
        self.refresh_rows()
        self.refresh()

    # ------------------------------------------------------------------ ROI 与开考
    def save_roi(self, values: Callable[[], Sequence[float]]) -> bool:
        if not self.is_alive():
            return False
        roi = save_validated_roi(
            values, host=self.host, occupancy=self.executor.ports.occupancy, view=self.view
        )
        if roi is None:
            return False
        self.roi = roi
        return True

    def start_exam(
        self,
        save_roi: Callable[[], bool],
        *,
        exam_config: Any = None,
        auto_start_dual: bool = False,
    ) -> bool:
        if not self.is_alive() or self._awaiting_dual is not None:
            return False
        err = preflight_and_guard_start(
            self.host,
            self.session,
            exam_config=exam_config,
            auto_start_dual=auto_start_dual,
            can_resume=self.can_resume_session(),
        )
        if err:
            self.view.error("无法开考", err)
            return False
        if not save_roi() or not self.is_alive():
            return False

        self.exam_config = exam_config
        self._set_host_scoring_config(exam_config)
        self.scorebook, self.run_dir, run_id = ensure_exam_scorebook(
            self.host, self.session, self.scorebook, self.run_dir, exam_config
        )
        self.index_rows()
        if (
            auto_start_dual
            and hasattr(self.host, "is_dual_ready")
            and not self.host.is_dual_ready()
        ):
            return begin_dual_launch(self, run_id, exam_config)
        self.launch_exam_session(run_id)
        return True

    def launch_exam_session(self, run_id: str) -> None:
        self.host.set_exam_mode(True)
        self.dispatch(self.session.handle("start_exam", now=time.monotonic(), run_id=run_id))
        self.refresh_rows()
        self.persist_session(force=True)

    def event(self, name: str) -> None:
        if name == "abort_exam" and self._awaiting_dual is not None:
            cancel_dual_launch(self)
            if hasattr(self.host, "stop_dual_session") and self.host.is_session_active():
                run_cleanup("stop_dual_session", self.host.stop_dual_session)
            return self.status("已取消开考")
        self.dispatch(self.session.handle(name, now=time.monotonic()))
        self.refresh_rows()

    def dispatch(self, cmds: list[Command]) -> None:
        """执行状态机发出的命令列表（单条失败不阻塞后续命令）。"""
        self.executor.run(self.session, cmds)
        self.refresh()

    # ------------------------------------------------------------------ 重考
    def retest_target(self) -> ExamResultRow | None:
        return resolve_retest_target(self.session, self._row_by_id, self.view.selected())

    def retest(
        self,
        save_roi: Callable[[], bool],
        *,
        config_provider: Callable[[], Any] | None = None,
        auto_start_dual: bool = False,
    ) -> None:
        """队尾追加同名重考行；若原场次已结束则询问是否立即继续开考。"""
        if not self.is_alive():
            return
        execute_retest(
            self, save_roi, config_provider=config_provider, auto_start_dual=auto_start_dual
        )

    # ------------------------------------------------------------------ 持久化与 WorkflowUi
    def persist_session(self, *, force: bool = False) -> None:
        self._last_saved_sig = persist_exam_snapshot(
            self.run_dir,
            self.scorebook,
            self.session,
            exam_config=self.exam_config,
            last_sig=self._last_saved_sig,
            force=force,
        )

    def status(self, text: str) -> None:
        if self.is_alive():
            self.view.set_status(text)

    def alert(self, title: str, text: str, *, error: bool = False) -> None:
        if self.is_alive():
            (self.view.error if error else self.view.info)(title, text)

    def lock_manual_record(self, locked: bool) -> None:
        self.host.lock_manual_record(locked)

    def show_result(self, record: dict[str, Any]) -> None:
        pass

    def refresh_rows(self) -> None:
        if not self.view.is_open():
            return
        self.view.show_rows(self.session.rows)
        self.index_rows()
        self.view.set_phase(f"阶段：{self.session.phase}")
        self.persist_session()
        self.notify_sync()

    def refresh(self) -> None:
        if not self.is_alive():
            return
        if self._awaiting_dual is not None and hasattr(self.host, "is_dual_ready"):
            if self.host.is_dual_ready():
                finish_dual_launch(self)
                return
            if not self.host.is_session_active():
                cancel_dual_launch(self, error_msg="双摄启动失败，请检查摄像头后重试")
                return
        if self.session.phase in {"completed", "aborted"} and self._awaiting_dual is None:
            self._set_host_scoring_config(None)
        self.view.set_phase(f"阶段：{self.session.phase}")
        if self.session.present is not None:
            self.view.set_present("占用：有人" if self.session.present else "占用：无人")
        if self.scorebook is not None and self.scorebook.write_error:
            self.view.set_status(self.scorebook.write_error)
        self.persist_session()
        self.notify_sync()

    # ------------------------------------------------------------------ 退出与销毁
    def prepare_for_app_close(self) -> None:
        """主窗口关闭前：中止进行中考试、停播报、落盘并无条件移交台账。"""
        teardown_exam_session(self, abort_running=False)

    def close(self) -> None:
        """退出工作台：中止进行中考试、解除锁与模式并妥善移交台账。"""
        teardown_exam_session(self, abort_running=True)
