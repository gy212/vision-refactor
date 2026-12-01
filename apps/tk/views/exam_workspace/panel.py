# -*- coding: utf-8 -*-
"""主窗内嵌考试工作台主组合容器：组合考前配置（可切换页签）与考场运行/成绩表区，暴露统一刷新与回调接口。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tkinter import StringVar, ttk
from typing import Any

from core.evaluation import ExamScoringConfig
from core.workflows import ExamSessionConfig

from apps.tk.controllers.exam_rules import exam_button_states
from apps.tk.views.exam_workspace.run_section import ExamRunSection
from apps.tk.views.exam_workspace.setup_section import ExamSetupSection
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
        self._config_locked_override: bool | None = None
        self.active_tab = "setup"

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
    ) -> None:
        self._phase = phase
        self._can_resume = bool(can_resume)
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

    def set_config_locked(self, locked: bool) -> None:
        self._config_locked_override = bool(locked)
        self.setup.set_config_locked(bool(locked))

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

    def selected_row_index(self) -> int | None:
        return self.run.selected_row_index()

    def selected_row_id(self) -> str | None:
        return self.run.selected_row_id()

    def select_row(self, row_id: str) -> None:
        self.run.select_row(row_id)

    def refresh_buttons(self) -> dict[str, bool]:
        states = exam_button_states(
            self._phase,
            has_roster=self._has_roster,
            has_selected_row=self.run.selected_row_id() is not None,
            has_scorebook=self._has_scorebook,
            can_resume=self._can_resume,
        )
        resume_mode = self._can_resume and self._phase in {"ready", "aborted", "idle"}
        self.run.apply_button_states(states, resume_mode=resume_mode)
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
        return states

    def is_open(self) -> bool:
        return window_exists(self.root)
