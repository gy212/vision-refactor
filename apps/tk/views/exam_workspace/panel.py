# -*- coding: utf-8 -*-
"""主窗内嵌考试工作台主组合容器：组合考前配置（可切换页签）与考场运行/成绩表区，暴露统一刷新与回调接口。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tkinter import StringVar, filedialog, messagebox, ttk
from typing import Any

from core.evaluation import ExamScoringConfig
from core.workflows import ExamSessionConfig

from apps.tk.controllers.exam_async import ExamHtmlExportState
from apps.tk.controllers.exam_rules import exam_button_states
from apps.tk.views.exam_workspace.history_dialog import ExamHistoryDialog
from apps.tk.views.exam_workspace.run_section import ExamRunSection
from apps.tk.views.exam_workspace.setup_section import ExamSetupSection
from apps.tk.views.practice_checks_dialog import PracticeChecksDialog
from apps.tk.views.widgets import window_exists


def _infer_has_scorebook(rows: Sequence[Any]) -> bool:
    for row in rows:
        if isinstance(row, Mapping):
            status = str(row.get("status") or "pending")
            has_data = (
                row.get("exam_scoring") is not None or row.get("combined_percent") is not None
            )
        else:
            status = str(getattr(row, "status", "pending") or "pending")
            has_data = (
                getattr(row, "exam_scoring", None) is not None
                or getattr(row, "combined_percent", None) is not None
            )
        if status != "pending" or has_data:
            return True
    return False


class ExamWorkspacePanel:
    """主窗内嵌考试工作台：顶部场次横幅 + 「考前配置 / 考场运行」切页 + 统一状态刷新接口。"""

    def __init__(
        self,
        parent: Any,
        *,
        root: Any = None,
        config: ExamScoringConfig | None = None,
        timing: ExamSessionConfig | None = None,
        roi: Sequence[float] | None = None,
    ) -> None:
        self.root = root if root is not None else parent
        self.frame = ttk.Frame(parent, padding=4)
        self._phase = "idle"
        self._has_roster = False
        self._has_scorebook = False
        self._can_resume = False
        self._starting = False
        self._config_locked_override: bool | None = None
        self._html_export_state = ExamHtmlExportState()
        self.active_tab = "setup"
        self.checks_dialog: PracticeChecksDialog | None = None
        self.history_dialog: ExamHistoryDialog | None = None

        self.session_banner_var = StringVar(
            self.root, value="场次：未开始（可先配置考题并导入名单）"
        )
        self._build_header()
        self.body = ttk.Frame(self.frame)
        self.body.pack(fill="both", expand=True)
        self.setup = ExamSetupSection(
            self.body, root=self.root, config=config, timing=timing, roi=roi
        )
        self.run = ExamRunSection(self.body, root=self.root)
        self.switch_tab("setup")
        self.refresh_buttons()

    def _build_header(self) -> None:
        banner = ttk.Frame(self.frame)
        banner.pack(fill="x", pady=(0, 6))
        ttk.Label(
            banner,
            textvariable=self.session_banner_var,
            foreground="#1E293B",
            wraplength=420,
        ).pack(anchor="w", pady=(0, 4))

        tabs = ttk.Frame(banner)
        tabs.pack(fill="x")
        self.setup_tab_btn = ttk.Button(
            tabs, text="① 考前配置", command=lambda: self.switch_tab("setup")
        )
        self.setup_tab_btn.pack(side="left", fill="x", expand=True)
        self.run_tab_btn = ttk.Button(
            tabs, text="② 考场运行与成绩", command=lambda: self.switch_tab("run")
        )
        self.run_tab_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))

    def switch_tab(self, tab: str) -> None:
        """在考前配置与考场运行两页之间切换，适配小屏主窗宽度与高度。"""
        if tab not in ("setup", "run"):
            raise ValueError(f"未知工作台页签：{tab!r}")
        self.active_tab = tab
        if tab == "setup":
            self.run.frame.pack_forget()
            self.setup.frame.pack(fill="both", expand=True)
            self.setup_tab_btn.configure(text="▾ ① 考前配置")
            self.run_tab_btn.configure(text="▸ ② 考场运行与成绩")
            return
        self.setup.frame.pack_forget()
        self.run.frame.pack(fill="both", expand=True)
        self.setup_tab_btn.configure(text="▸ ① 考前配置")
        self.run_tab_btn.configure(text="▾ ② 考场运行与成绩")

    def connect(
        self,
        *,
        on_config_changed: Callable[[ExamScoringConfig], None] | None = None,
        on_bind_template: Callable[[str, str, Path], None] | None = None,
        on_clear_template: Callable[[str, str], None] | None = None,
        on_open_rules: Callable[[], None] | None = None,
        on_toggle_roi: Callable[[bool], None] | None = None,
        on_apply_advanced: Callable[[dict[str, str], tuple[str, ...]], None] | None = None,
        on_reset_timing: Callable[[], None] | None = None,
        on_validate: Callable[[ExamScoringConfig], list[str]] | None = None,
        on_download_template: Callable[[], None] | None = None,
        on_import_roster: Callable[[], None] | None = None,
        on_open_history: Callable[[], None] | None = None,
        on_start: Callable[[], None] | None = None,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        on_skip: Callable[[], None] | None = None,
        on_force_finish: Callable[[], None] | None = None,
        on_retest: Callable[[], None] | None = None,
        on_abort: Callable[[], None] | None = None,
        on_open_detail: Callable[[int], None] | None = None,
        on_export_excel: Callable[[], None] | None = None,
        on_export_html: Callable[[int], None] | None = None,
        on_export_batch_html: Callable[[], None] | None = None,
        on_cancel_html_export: Callable[[], None] | None = None,
        on_retry_failed_html: Callable[[], None] | None = None,
        on_selection_changed: Callable[[], None] | None = None,
    ) -> None:
        self.setup.connect(
            on_config_changed=on_config_changed,
            on_bind_template=on_bind_template,
            on_clear_template=on_clear_template,
            on_open_rules=on_open_rules,
            on_toggle_roi=on_toggle_roi,
            on_apply_advanced=on_apply_advanced,
            on_reset_timing=on_reset_timing,
            on_validate=on_validate,
        )

        def _selection_changed() -> None:
            self.refresh_buttons()
            if on_selection_changed is not None:
                on_selection_changed()

        self.run.connect(
            on_download_template=on_download_template,
            on_import_roster=on_import_roster,
            on_open_history=on_open_history,
            on_start=on_start,
            on_pause=on_pause,
            on_resume=on_resume,
            on_skip=on_skip,
            on_force_finish=on_force_finish,
            on_retest=on_retest,
            on_abort=on_abort,
            on_open_detail=on_open_detail,
            on_export_excel=on_export_excel,
            on_export_html=on_export_html,
            on_export_batch_html=on_export_batch_html,
            on_cancel_html_export=on_cancel_html_export,
            on_retry_failed_html=on_retry_failed_html,
            on_selection_changed=_selection_changed,
        )

    def set_phase(
        self,
        phase: str,
        *,
        has_scorebook: bool | None = None,
        can_resume: bool = False,
        current_text: str | None = None,
        next_text: str | None = None,
        progress_text: str | None = None,
        status_text: str | None = None,
        starting: bool = False,
    ) -> None:
        self._phase = phase
        self._can_resume = bool(can_resume)
        self._starting = bool(starting)
        self._config_locked_override = None
        if has_scorebook is not None:
            self._has_scorebook = bool(has_scorebook)
        self.run.set_phase_info(
            phase,
            current_text=current_text,
            next_text=next_text,
            progress_text=progress_text,
            status_text=status_text,
        )
        self.refresh_buttons()

    def set_rows(self, rows: Sequence[Any], *, has_scorebook: bool | None = None) -> None:
        self._has_roster = len(rows) > 0
        if has_scorebook is not None:
            self._has_scorebook = bool(has_scorebook)
        elif not self._has_scorebook and _infer_has_scorebook(rows):
            self._has_scorebook = True
        self.run.set_rows(rows)
        self.refresh_buttons()

    def set_config(self, cfg: ExamScoringConfig) -> None:
        self.setup.set_config(cfg)

    def sync_committed_config(self, cfg: ExamScoringConfig) -> None:
        self.setup.sync_committed_config(cfg)

    def set_config_locked(self, locked: bool) -> None:
        self._config_locked_override = bool(locked)
        self.setup.set_config_locked(bool(locked))
        if locked:
            self.close_dialogs()

    def set_session_banner(self, text: str) -> None:
        self.session_banner_var.set(text)

    def set_status(self, text: str) -> None:
        self.run.status_var.set(text)

    def set_present(self, text: str) -> None:
        self.run.present_var.set(text)

    def set_announce(self, text: str) -> None:
        self.run.announce_var.set(text)

    def set_roi(self, roi: Sequence[float]) -> None:
        self.setup.set_roi(roi)

    def set_roi_editing(self, editing: bool) -> None:
        self.setup.set_roi_editing(editing, notify=False)

    def set_timing(self, timing: ExamSessionConfig) -> None:
        self.setup.set_timing(timing)

    def set_rules_summary(
        self,
        disabled_ids: Sequence[str],
        default_deduction: float,
        rule_deductions: Mapping[str, float],
    ) -> None:
        self.setup.set_rules_summary(disabled_ids, default_deduction, rule_deductions)

    def set_html_export_state(self, state: ExamHtmlExportState) -> None:
        self._html_export_state = state
        self.refresh_buttons()

    def reset_workspace(self) -> None:
        """重新进入内嵌工作台时清空前次会话残留行、台账态、状态栏、校验文案与编辑态。"""
        self.close_dialogs()
        self._phase = "idle"
        self._has_roster = False
        self._has_scorebook = False
        self._can_resume = False
        self._starting = False
        self._config_locked_override = None
        self._html_export_state = ExamHtmlExportState()
        self.session_banner_var.set("场次：未开始（可先配置考题并导入名单）")
        self.setup.validation_var.set("")
        self.set_roi_editing(False)
        self.set_rows([], has_scorebook=False)
        self.run.set_phase_info(
            "idle",
            current_text="当前考生：—",
            next_text="下一位：—",
            progress_text="进度：0/0",
            status_text="",
        )
        self.set_present("站位：—")
        self.set_announce("播报：—")
        self.switch_tab("setup")

    def get_roi_raw(self) -> tuple[str, str, str, str]:
        return self.setup.get_roi_raw()

    def selected_row_index(self) -> int | None:
        return self.run.selected_row_index()

    def selected_row_id(self) -> str | None:
        return self.run.selected_row_id()

    def selected(self) -> tuple[str, str] | None:
        return self.run.selected()

    def select_row(self, row_id: str) -> None:
        self.run.select_row(row_id)

    def refresh_buttons(self) -> dict[str, bool]:
        states = exam_button_states(
            self._phase,
            has_roster=self._has_roster,
            has_selected_row=self.run.selected_row_id() is not None,
            has_scorebook=self._has_scorebook,
            can_resume=self._can_resume,
            starting=self._starting,
            selected_row_openable=self.run.selected_row_openable(),
        )
        resume_mode = self._can_resume and self._phase in {"ready", "aborted", "idle"}
        self.run.apply_button_states(states, resume_mode=resume_mode)
        self.run.apply_html_export_state(self._html_export_state, base_states=states)
        if "download_template" in self.run.buttons:
            self.run.buttons["download_template"].configure(
                state="normal" if states["import_roster"] else "disabled"
            )
        locked = (
            self._config_locked_override
            if self._config_locked_override is not None
            else (not states["edit_config"])
        )
        self.setup.set_config_locked(locked)
        if locked:
            self._close_dialog("checks_dialog")
        if not states["open_history"] or self._config_locked_override:
            self._close_dialog("history_dialog")
        return states

    def is_open(self) -> bool:
        return window_exists(self.root)

    # ------------------------------------------------------------------ 弹窗与文件选择器
    def _ask_file(self, fn: Callable[..., Any], **kwargs: Any) -> str:
        if not self.is_open():
            return ""
        path = fn(parent=self.root, **kwargs)
        if not path or not self.is_open():
            return ""
        return str(path)

    def info(self, title: str, text: str) -> None:
        if self.is_open():
            messagebox.showinfo(title, text, parent=self.root)

    def error(self, title: str, text: str) -> None:
        if self.is_open():
            messagebox.showerror(title, text, parent=self.root)

    def ask(self, title: str, text: str) -> bool:
        return bool(messagebox.askyesno(title, text, parent=self.root)) if self.is_open() else False

    def ask_save_template(self) -> str:
        return self._ask_file(
            filedialog.asksaveasfilename,
            title="保存名单模板",
            defaultextension=".xlsx",
            initialfile="考生名单模板.xlsx",
            filetypes=[("Excel 表格", "*.xlsx"), ("所有文件", "*.*")],
        )

    def ask_import_roster(self) -> str:
        return self._ask_file(
            filedialog.askopenfilename,
            title="导入考生名单",
            filetypes=[
                ("Excel / CSV 表格", "*.xlsx *.csv"),
                ("Excel 表格", "*.xlsx"),
                ("CSV 文件", "*.csv"),
            ],
        )

    def ask_export_excel(self, default_name: str, initial_dir: Path | None) -> str:
        return self._ask_file(
            filedialog.asksaveasfilename,
            title="导出成绩单 Excel",
            defaultextension=".xlsx",
            initialfile=default_name,
            initialdir=str(initial_dir) if initial_dir else None,
            filetypes=[("Excel 表格", "*.xlsx"), ("所有文件", "*.*")],
        )

    def ask_export_html(self, default_name: str, initial_dir: Path | None) -> str:
        return self._ask_file(
            filedialog.asksaveasfilename,
            title="导出考生报告 HTML",
            defaultextension=".html",
            initialfile=default_name,
            initialdir=str(initial_dir) if initial_dir else None,
            filetypes=[("HTML 网页报告", "*.html"), ("所有文件", "*.*")],
        )

    def ask_export_batch_dir(self, initial_dir: Path | None) -> str:
        return self._ask_file(
            filedialog.askdirectory,
            title="选择批量导出 HTML 目录",
            initialdir=str(initial_dir) if initial_dir else None,
        )

    def open_rules_dialog(
        self,
        *,
        stance: str,
        default_deduction: float,
        rule_deductions: Mapping[str, float],
        on_save_config: Callable[..., None],
        disabled_checks: Sequence[str] | None = None,
    ) -> None:
        """打开共享动作规则开关与考试扣分配置弹窗。"""
        if not self.is_open():
            return
        if self.checks_dialog is not None and self.checks_dialog.is_open():
            self.checks_dialog.focus()
            return
        self.checks_dialog = PracticeChecksDialog(
            self.root,
            stance=stance,
            show_deductions=True,
            default_deduction=default_deduction,
            rule_deductions=rule_deductions,
            on_save_config=on_save_config,
            disabled_checks=disabled_checks,
        )

    def open_history_dialog(
        self,
        *,
        post: Callable[[Callable[[], Any]], Any] | None = None,
        tasks: Any = None,
        owner: str | None = None,
        record_dir: Path | None = None,
        record_dir_provider: Callable[[], Path | None] | None = None,
        list_sessions: Callable[..., Sequence[Any]] | None = None,
        inspect_session: Callable[..., Any] | None = None,
        sessions: Any = None,
        on_open_review: Callable[[Path], Any] | None = None,
        on_resume: Callable[[Path], Any] | None = None,
    ) -> None:
        """打开历史场次列表弹窗；已打开时置顶并按最新目录刷新。"""
        if not self.is_open():
            return
        if self.history_dialog is not None and self.history_dialog.is_open():
            self.history_dialog.focus()
            self.history_dialog.refresh()
            return
        self.history_dialog = ExamHistoryDialog(
            self.root,
            post=post,
            tasks=tasks,
            owner=owner,
            sessions=sessions,
            record_dir=record_dir,
            record_dir_provider=record_dir_provider,
            list_sessions=list_sessions,
            inspect_session=inspect_session,
            on_open_review=on_open_review,
            on_resume=on_resume,
        )

    def _close_dialog(self, attr: str) -> None:
        dlg = getattr(self, attr, None)
        if dlg is not None and dlg.is_open():
            dlg.close()
        setattr(self, attr, None)

    def close_dialogs(self) -> None:
        """关闭工作台打开的所有子弹窗。"""
        for attr in ("checks_dialog", "history_dialog"):
            self._close_dialog(attr)
