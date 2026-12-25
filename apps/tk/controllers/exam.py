# -*- coding: utf-8 -*-
"""考试控制器：串联名单导入与恢复、配置冻结、双摄自启动、重考、快照持久化与收尾（实现 ``WorkflowUi``）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import time
from typing import Any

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
    import_roster_xlsx,
)

from apps.tk.controllers import exam_history_mount as hist_mount
from apps.tk.controllers import exam_rules as rules
from apps.tk.controllers import exam_snapshot as snap


class ExamController:
    """考试运行控制器，串联名单、双摄自启动、叫号与实时台账持久化。"""

    def __init__(
        self,
        host: snap.ExamHost,
        view: snap.ExamView,
        *,
        prefs: dict | None = None,
        store: PreferenceStore | None = None,
        announcer: Any = None,
        restore: bool = True,
    ) -> None:
        self.host, self.view = host, view
        self.store = PreferenceStore() if store is None else store
        prefs = self.store.raw() if prefs is None else prefs
        self.session = ExamSession(rules.session_config(prefs))
        self.roi = EXAM_ROI.read(prefs)
        self.run_dir: Path | None = None
        self.exam_config: Any = None
        self._last_saved_sig: tuple[Any, ...] | None = None
        self.on_sync: Callable[[], None] | None = None
        self.on_roster_replaced: Callable[[], None] | None = None
        self._announcer = (
            announcer if announcer is not None else Announcer(on_text=self._on_announce_text)
        )
        self.executor = CommandExecutor(host.exam_ports(ui=self, announcer=self._announcer))
        self._scorebook: ExamScorebook | None = None
        self.scorebook = None
        self._closing = False
        self._row_by_id: dict[str, ExamResultRow] = {}
        self._dual = snap.DualLaunchCoordinator(
            host=host,
            occupancy=self.executor.ports.occupancy,
            is_alive=self.is_alive,
            on_launch=self._commit_and_launch,
            on_status=self.status,
            on_alert=lambda title, msg: self.alert(title, msg, error=True),
            on_sync=self._notify_sync,
        )
        view.set_roi(self.roi)
        if restore:
            self.restore_roster(EXAM_ROSTER_PATH.read(prefs))
        host.workflows.activate(self.session, self.executor)

    @property
    def awaiting_dual_start(self) -> bool:
        return self._dual.awaiting

    @property
    def scorebook(self) -> ExamScorebook | None:
        return self._scorebook

    @scorebook.setter
    def scorebook(self, book: ExamScorebook | None) -> None:
        self._scorebook = book
        self.executor.ports.scorebook = book

    def _on_announce_text(self, text: str) -> None:
        self.host.post(lambda: self.view.is_open() and self.view.set_announce(f"播报：{text}"))

    def is_alive(self) -> bool:
        return not self._closing and self.view.is_open()

    def _index_rows(self) -> None:
        self._row_by_id = {r.row_id: r for r in self.session.rows}

    def _notify_sync(self) -> None:
        if self.on_sync is not None:
            self.on_sync()
        elif self.view.is_open():
            self.view.set_phase(f"阶段：{rules.phase_label(self.session.phase)}")

    def apply_timing_config(self, timing: ExamSessionConfig) -> None:
        """更新考试节拍参数；空闲阶段同步更新进退场检测门控。"""
        self.session.config = timing
        if self.session.phase in IDLE_PHASES:
            self.session.presence = rules.build_presence_cycle(timing)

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
        phase_text = rules.phase_label(self.session.phase)
        self.view.error("无法导入", f"当前阶段「{phase_text}」，请先中止当前考试再更换名单")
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
            self.store.set(EXAM_ROSTER_PATH, str(path.resolve()))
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

    def clear_scorebook_state(self) -> None:
        """清空控制器对已释放台账的引用及快照签名。"""
        self.scorebook = None
        self.run_dir = self.exam_config = self._last_saved_sig = None

    def replace_roster(self, candidates: list[ExamCandidate]) -> None:
        """导入新名单等同新场次：移交旧台账、清零旧场次编号并释放模式与录制锁。"""
        had_scorebook = self.scorebook is not None
        if self.scorebook is not None:
            snap.hand_over_scorebook(self.host, self.scorebook)
        self.clear_scorebook_state()
        snap.release_exam_locks(self.host, self.executor.ports.occupancy)
        self.session.load_roster(candidates)
        self.session.run_id = ""
        if had_scorebook and self.on_roster_replaced is not None:
            self.on_roster_replaced()
        self._index_rows()
        self.refresh_rows()

    def load_loaded_session(
        self, loaded: LoadedExamSession, *, timing: ExamSessionConfig | None = None
    ) -> bool:
        """挂载历史场次用于只读复核或断点续考（零隐式写盘）；受在途/冲突守卫拦截时返回 False。"""
        if not hist_mount.commit_loaded_scorebook(self, loaded):
            return False
        self.scorebook = loaded.scorebook
        self.run_dir = loaded.run_dir
        self.exam_config = loaded.exam_config
        self.session = ExamSession.resume(loaded, config=timing)
        self._last_saved_sig = rules.session_state_signature(self.session)
        self.host.workflows.activate(self.session, self.executor)
        self._index_rows()
        if self.view.is_open():
            self.view.show_rows(self.session.rows)
        self.refresh()
        return True

    # ------------------------------------------------------------------ ROI 与开考
    def save_roi(self, values: Callable[[], Sequence[float]]) -> bool:
        if not self.is_alive():
            return False
        roi = snap.save_validated_roi(
            values,
            host=self.host,
            occupancy=self.executor.ports.occupancy,
            view=self.view,
            store=self.store,
        )
        if roi is not None:
            self.roi = roi
        return roi is not None

    def start_exam(
        self,
        save_roi: Callable[[], bool],
        *,
        exam_config: Any = None,
        auto_start_dual: bool = False,
    ) -> bool:
        if not self.is_alive() or self._dual.awaiting:
            return False
        err = snap.preflight_and_guard_start(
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

        existing_id = self.session.run_id if self.scorebook is not None else ""
        run_id = existing_id or snap.allocate_unique_run_id(self.host)
        if (
            auto_start_dual
            and hasattr(self.host, "is_dual_ready")
            and not self.host.is_dual_ready()
        ):
            return self._dual.begin(run_id, exam_config)
        return self._commit_and_launch(run_id, exam_config)

    def _commit_and_launch(self, run_id: str, exam_config: Any) -> bool:
        try:
            exam_config = snap.freeze_launch_exam_config(self.scorebook, exam_config)
        except (ValueError, OSError) as exc:
            snap.release_exam_locks(self.host, self.executor.ports.occupancy)
            self._notify_sync()
            self.view.set_status("开考失败，请检查规则配置文件")
            self.view.error("无法开考", str(exc))
            return False
        if self.can_resume_session() and self.session.phase == "aborted":
            self.session.phase = "ready"
        self.exam_config = exam_config
        snap.set_host_scoring_config(self.host, exam_config)
        self.scorebook, self.run_dir, resolved_id = snap.ensure_exam_scorebook(
            self.host,
            self.session,
            self.scorebook,
            self.run_dir,
            exam_config,
            run_id=run_id,
        )
        self._index_rows()
        self.host.set_exam_mode(True)
        self.dispatch(
            self.session.handle(
                "start_exam",
                now=time.monotonic(),
                run_id=resolved_id,
                exam_config=exam_config,
            )
        )
        self.refresh_rows()
        self.persist_session(force=True)
        return True

    def event(self, name: str) -> None:
        if name == "abort_exam" and self._dual.awaiting:
            self._dual.cancel()
            if hasattr(self.host, "stop_dual_session") and self.host.is_session_active():
                snap.run_cleanup("stop_dual_session", self.host.stop_dual_session)
            return self.status("已取消开考")
        self.dispatch(self.session.handle(name, now=time.monotonic()))
        self.refresh_rows()

    def dispatch(self, cmds: list[Command]) -> None:
        """执行状态机发出的命令列表（单条失败不阻塞后续命令）。"""
        self.executor.run(self.session, cmds)
        self.refresh()

    # ------------------------------------------------------------------ 重考
    def retest_target(self) -> ExamResultRow | None:
        return rules.resolve_retest_target(self.session, self._row_by_id, self.view.selected())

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
        row, refusal, summary, phase_before = rules.prepare_retest_row(
            self.scorebook, self.session, self.retest_target()
        )
        if refusal is not None or row is None:
            if refusal is not None:
                msg, is_error = refusal
                (self.view.error if is_error else self.view.info)("重考", msg)
            return
        self._index_rows()
        self.refresh_rows()
        self.view.select_row(row.row_id)
        self.view.set_status(summary)
        self.persist_session(force=True)
        if self.session.phase == "ready" and phase_before in {"completed", "aborted"}:
            if self.view.ask("重考已入队", rules.retest_resume_prompt(summary, phase_before)):
                if self.is_alive() and self.scorebook is not None:
                    cfg = config_provider() if config_provider is not None else self.exam_config
                    self.start_exam(save_roi, exam_config=cfg, auto_start_dual=auto_start_dual)
            return
        if phase_before not in IDLE_PHASES:
            self.view.info(
                "重考已入队",
                f"{summary}\n\n考试仍在进行：新行已排在名单最末尾，不会打断当前考生；轮到队尾时才会叫号。",
            )

    # ------------------------------------------------------------------ 持久化与 WorkflowUi
    def persist_session(self, *, force: bool = False) -> None:
        self._last_saved_sig = snap.persist_exam_snapshot(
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
        self._index_rows()
        self.persist_session()
        self._notify_sync()

    def refresh(self) -> None:
        if not self.is_alive():
            return
        if self._dual.poll():
            return
        if self.session.phase in {"completed", "aborted"} and not self._dual.awaiting:
            snap.set_host_scoring_config(self.host, None)
        if self.session.present is not None:
            self.view.set_present("占用：有人" if self.session.present else "占用：无人")
        if self.scorebook is not None and self.scorebook.write_error:
            self.view.set_status(self.scorebook.write_error)
        self.persist_session()
        self._notify_sync()

    # ------------------------------------------------------------------ 退出与销毁
    def _teardown(self, *, abort_running: bool) -> None:
        self._dual.clear()
        snap.teardown_exam_resources(
            host=self.host,
            session=self.session,
            executor=self.executor,
            scorebook=self.scorebook,
            announcer=self._announcer,
            persist_fn=lambda: self.persist_session(force=False),
            abort_running=abort_running,
        )
        self.scorebook = None
        self._closing = True
        self.host.workflows.deactivate(self.session)
        self.host.exam_closed(self)
        snap.run_cleanup("destroy_exam_view", self.view.destroy)

    def prepare_for_app_close(self) -> None:
        """主窗口关闭前：中止进行中考试、停播报、落盘并无条件移交台账。"""
        self._teardown(abort_running=False)

    def close(self) -> None:
        """退出工作台：中止进行中考试、解除锁与模式并妥善移交台账。"""
        self._teardown(abort_running=True)
