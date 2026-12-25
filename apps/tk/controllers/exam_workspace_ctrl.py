# -*- coding: utf-8 -*-
"""主窗内嵌考试工作台控制器：连接考前配置、共享规则弹窗、可视化 ROI、考场运行、复核详情与历史续考。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core import workflows as wf
from core.evaluation import ExamScoringConfig
from core.foundation import DEFAULT_EXPORT_TARGET_GUARD, EXAM_ROSTER_PATH, TaskGroup

from apps.tk.controllers import exam_rules as rules
from apps.tk.controllers.exam import ExamController
from apps.tk.controllers.exam_async import ExamHtmlExportState, inspect_exam_directory
from apps.tk.controllers.exam_history_mount import open_history_session
from apps.tk.controllers.exam_review import ExamReviewController
from apps.tk.controllers.exam_setup import ExamSetupController
from apps.tk.controllers.exam_snapshot import load_workspace_roi
from apps.tk.controllers.exam_workspace_setup import ExamWorkspaceSetupActions


class ExamWorkspaceController:
    """内嵌考试工作台总协调器（同时实现 ``ExamView`` 与 ``ExamReviewHost`` 协议）。"""

    def __init__(
        self,
        host: Any,
        panel: Any,
        *,
        setup: ExamSetupController | None = None,
        restore: bool = True,
        announcer: Any = None,
    ) -> None:
        self.host = host
        self.panel = panel
        self.setup = setup or ExamSetupController()
        self._exited = False
        self._last_sync_key: tuple[Any, ...] | None = None
        host_tasks = getattr(host, "io_tasks", None)
        host_targets = getattr(host, "export_targets", None)
        self.io_tasks = host_tasks if host_tasks is not None else TaskGroup("exam-io")
        self.export_targets = (
            host_targets if host_targets is not None else DEFAULT_EXPORT_TARGET_GUARD
        )
        self._export_owner = f"exam-html-export-{id(self)}"
        self._history_seq = 0
        self.exam = ExamController(
            host,
            self,
            prefs=self.setup.store.raw(),
            store=self.setup.store,
            announcer=announcer,
            restore=False,
        )
        self.exam.on_sync = self.sync_workspace
        self.exam.on_roster_replaced = self._on_roster_replaced
        self.review = ExamReviewController(
            self,
            post=self.host.post,
            tasks=self.io_tasks,
            target_guard=self.export_targets,
            owner=self._export_owner,
            on_export_state_changed=self.set_html_export_state,
        )
        self._setup_actions = ExamWorkspaceSetupActions(
            self,
            is_editable=self._config_editable,
            apply_roi=self._apply_roi,
            resolve_exam_config=self._resolve_session_exam_config,
        )
        self._bind_panel()
        self._load_initial_state(restore=restore)

    def _bind_panel(self) -> None:
        self.panel.connect(
            on_config_changed=self.on_config_changed,
            on_bind_template=self.on_bind_template,
            on_clear_template=self.on_clear_template,
            on_open_rules=self.on_open_rules,
            on_toggle_roi=self.on_toggle_roi,
            on_apply_advanced=self.on_apply_advanced,
            on_reset_timing=self.on_reset_timing,
            on_validate=self.on_validate,
            on_download_template=self.on_download_template,
            on_import_roster=self.on_import_roster,
            on_open_history=self.on_open_history,
            on_start=self.on_start,
            on_pause=lambda: self.exam.event("pause"),
            on_resume=lambda: self.exam.event("resume"),
            on_skip=lambda: self.exam.event("skip_current"),
            on_force_finish=lambda: self.exam.event("force_finish_current"),
            on_retest=self.on_retest,
            on_abort=lambda: self.exam.event("abort_exam"),
            on_open_detail=self.review.open_detail,
            on_export_excel=self.review.export_excel,
            on_export_html=self.review.export_row_html,
            on_export_batch_html=self.review.export_batch_html,
            on_cancel_html_export=self.review.cancel_html_export,
            on_retry_failed_html=self.review.retry_failed_batch_html,
        )

    def _on_roster_replaced(self) -> None:
        self._restore_setup_draft()
        self.review.on_session_changed()

    def next_history_owner(self) -> str:
        """为每次历史场次弹窗分配独立任务所有者，防止关旧窗误伤新窗或导出任务。"""
        self._history_seq += 1
        return f"exam-history-{id(self)}-{self._history_seq}"

    def _sync_detail_export_enabled(self, enabled: bool) -> None:
        if hasattr(self.host, "set_exam_export_enabled"):
            self.host.set_exam_export_enabled(enabled)

    def set_html_export_state(self, state: ExamHtmlExportState) -> None:
        if not self.is_open():
            return
        if hasattr(self.panel, "set_html_export_state"):
            self.panel.set_html_export_state(state)
        self._sync_detail_export_enabled(not state.exporting)

    def wait_background_idle(self, timeout: float = 5.0) -> bool:
        return self.io_tasks.wait_idle(timeout)

    def _restore_setup_draft(self) -> None:
        cfg = self.setup.load_config()
        timing = self.setup.load_timing()
        self.exam.apply_timing_config(timing)
        self.panel.set_config(cfg)
        self.panel.set_timing(timing)

    def _apply_roi(self, roi: tuple[float, float, float, float]) -> None:
        self.exam.roi = roi
        self.host.controls.set_roi(roi)
        self.panel.set_roi(roi)

    def _load_initial_state(self, *, restore: bool) -> None:
        self.panel.reset_workspace()
        self._sync_detail_export_enabled(True)
        self._restore_setup_draft()
        self._apply_roi(load_workspace_roi(self.host, self.setup))
        if restore:
            self.exam.restore_roster(EXAM_ROSTER_PATH.read(self.setup.store.raw()))
        else:
            self.sync_workspace()

    def _config_editable(self) -> bool:
        return (
            self.exam.scorebook is None
            and self.exam.session.phase in wf.IDLE_PHASES
            and not self.exam.awaiting_dual_start
        )

    # ------------------------------------------------------------------ 配置、规则、ROI 与历史
    def on_config_changed(self, cfg: ExamScoringConfig) -> None:
        self._setup_actions.on_config_changed(cfg)

    def on_bind_template(self, action: str, view: str, path: Path) -> bool:
        return self._setup_actions.on_bind_template(action, view, path)

    def on_clear_template(self, action: str, view: str) -> None:
        self._setup_actions.on_clear_template(action, view)

    def on_open_rules(self) -> None:
        self._setup_actions.on_open_rules()

    def on_toggle_roi(self, editing: bool) -> None:
        self._setup_actions.on_toggle_roi(editing)

    def on_apply_advanced(
        self, raw_timing: Mapping[str, object], raw_roi: Sequence[object]
    ) -> None:
        self._setup_actions.on_apply_advanced(raw_timing, raw_roi)

    def on_reset_timing(self) -> None:
        self._setup_actions.on_reset_timing()

    def on_validate(self, cfg: ExamScoringConfig) -> list[str]:
        return self._setup_actions.on_validate(cfg)

    # ------------------------------------------------------------------ 名单、开考、重考、历史
    def on_download_template(self) -> None:
        path = self.panel.ask_save_template()
        if not path or not self.is_open():
            return
        try:
            wf.write_import_template(path)
        except PermissionError as exc:
            reason = "目标模板文件可能正被 Excel 占用，或目标目录无写入权限"
            self.error("保存模板失败", f"{reason}，请检查后重试。\n{exc}")
            return
        except Exception as exc:
            self.error("保存模板失败", str(exc))
            return
        self.info("完成", f"已保存：{path}")

    def on_import_roster(self) -> None:
        if not self.exam.can_import():
            return
        path = self.panel.ask_import_roster()
        if not path or not self.is_open():
            return
        self.review.close_detail()
        self.exam.import_roster(Path(path))
        self.panel.switch_tab("run")

    def _resolve_session_exam_config(self) -> ExamScoringConfig:
        return rules.resolve_session_exam_config(
            self.exam.scorebook, self.exam.exam_config, self.setup.load_config
        )

    def on_start(self, *, override_config: ExamScoringConfig | None = None) -> None:
        cfg = self._resolve_session_exam_config() if override_config is None else override_config
        if self.exam.scorebook is None:
            self.exam.apply_timing_config(self.setup.load_timing())
        if self.exam.start_exam(
            self._setup_actions.prepare_roi_for_start, exam_config=cfg, auto_start_dual=True
        ):
            self.panel.switch_tab("run")

    def on_retest(self) -> None:
        self.exam.retest(
            self._setup_actions.prepare_roi_for_start,
            config_provider=self._resolve_session_exam_config,
            auto_start_dual=True,
        )

    def on_open_history(self) -> None:
        if not self._can_switch_history(notify=False):
            return
        rec_dir = self.host.exam_record_dir()
        self.panel.open_history_dialog(
            post=self.host.post,
            tasks=self.io_tasks,
            owner=self.next_history_owner(),
            record_dir=rec_dir,
            record_dir_provider=self.host.exam_record_dir,
            list_sessions=lambda d, tok: (
                [] if d is None else wf.list_exam_sessions(d, cancel_token=tok)
            ),
            inspect_session=lambda d, tok: inspect_exam_directory(d, cancel_token=tok),
            on_open_review=self.open_history_for_review,
            on_resume=self.resume_history_session,
        )

    def _can_switch_history(self, *, notify: bool = True) -> bool:
        if not self.is_open():
            return False
        if self.exam.session.phase not in wf.IDLE_PHASES or self.exam.awaiting_dual_start:
            if notify:
                self.error("无法加载历史", "考试进行中或正在启动双摄，请先中止当前考试再切换历史。")
            return False
        return True

    def _open_history_session(self, run_dir: Path) -> wf.LoadedExamSession | None:
        if not self._can_switch_history():
            return None
        prev_book = self.exam.scorebook
        try:
            return open_history_session(
                self.exam,
                self.panel,
                self.review,
                run_dir,
                on_info=self.info,
                on_error=self.error,
            )
        finally:
            if self.exam.scorebook is not prev_book:
                self.review.on_session_changed()

    def open_history_for_review(self, run_dir: Path) -> bool:
        return self._open_history_session(run_dir) is not None

    def resume_history_session(self, run_dir: Path) -> bool:
        loaded = self._open_history_session(run_dir)
        if loaded is None:
            return False
        if not loaded.can_resume or not loaded.scorebook.pending_candidates():
            self.info("断点续考", "该场次暂无待考考生，已切换为历史复核模式。")
            return True
        cfg = loaded.exam_config if loaded.exam_config is not None else self.setup.load_config()
        self.on_start(override_config=cfg)
        return True

    def sync_workspace(self) -> None:
        if not self.is_open():
            return
        self._last_sync_key = rules.sync_workspace_panel(
            self.exam, self.panel, self.setup.load_config, last_key=self._last_sync_key
        )

    # ------------------------------------------------------------------ ExamView & ExamReviewHost
    def info(self, title: str, text: str) -> None:
        if self.is_open():
            self.panel.info(title, text)

    def error(self, title: str, text: str) -> None:
        if self.is_open():
            self.panel.error(title, text)

    def ask(self, title: str, text: str) -> bool:
        return bool(self.panel.ask(title, text)) if self.is_open() else False

    def set_phase(self, _text: str) -> None:
        self.sync_workspace()

    def set_status(self, text: str) -> None:
        self.panel.set_status(text)

    def set_present(self, text: str) -> None:
        self.panel.set_present(text.replace("占用：", "站位："))

    def set_announce(self, text: str) -> None:
        self.panel.set_announce(text)

    def set_roi(self, roi: tuple[float, float, float, float]) -> None:
        self.panel.set_roi(roi)

    def show_rows(self, rows: Sequence[wf.ExamResultRow]) -> None:
        self.panel.set_rows(rows, has_scorebook=self.exam.scorebook is not None)

    def select_row(self, row_id: str) -> None:
        self.panel.select_row(row_id)

    def selected(self) -> tuple[str, str] | None:
        return self.panel.selected()

    def is_open(self) -> bool:
        return not self._exited and self.panel.is_open()

    def destroy(self) -> None:
        self._exited = True
        try:
            self.panel.close_dialogs()
            self.review.close_detail()
        finally:
            self.review.close()
            self._sync_detail_export_enabled(True)
        self.host.set_preview_roi(editable=False, show_readonly=False)

    def scorebook(self) -> wf.ExamScorebook | None:
        return self.exam.scorebook

    def run_dir(self) -> Path | None:
        return self.exam.run_dir

    def record_dir(self) -> Path:
        return self.host.exam_record_dir()

    def session_phase(self) -> str:
        return self.exam.session.phase

    def exam_config(self) -> ExamScoringConfig | Mapping[str, Any] | None:
        return self.exam.exam_config

    def is_alive(self) -> bool:
        return self.is_open() and not getattr(self.host.flags, "closing", False)

    def refresh_rows(self) -> None:
        self.exam.refresh_rows()

    def show_detail_page(self, model: Any, **kwargs: Any) -> None:
        self.host.show_detail_page(model, **kwargs)

    def show_preview_page(self) -> None:
        self.host.show_preview_page()

    def ask_export_excel(self, default_name: str, initial_dir: Path | None) -> str:
        return self.panel.ask_export_excel(default_name, initial_dir)

    def ask_export_html(self, default_name: str, initial_dir: Path | None) -> str:
        return self.panel.ask_export_html(default_name, initial_dir)

    def ask_export_batch_dir(self, initial_dir: Path | None) -> str:
        return self.panel.ask_export_batch_dir(initial_dir)
