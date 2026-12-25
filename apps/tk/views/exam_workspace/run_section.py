# -*- coding: utf-8 -*-
"""考试考场运行、名单与成绩表视图区：顶部名单/历史工具条、中文状态卡、控制按钮栏、丰富成绩表（支持双击进详情）与导出栏。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from tkinter import StringVar, ttk
from typing import Any

from apps.tk.controllers.exam_async import ExamHtmlExportState
from apps.tk.controllers.exam_rules import format_score_table_row, phase_label
from apps.tk.views.widgets import EmptyTableOverlay

SCORE_COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("order", "序号", 44),
    ("student_id", "学号", 90),
    ("name", "姓名", 72),
    ("status", "状态", 66),
    ("similarity", "相似度", 62),
    ("rule", "规则分", 66),
    ("issues", "违规·待复核", 112),
    ("combined", "综合分", 60),
    ("note", "尝试/备注", 110),
)


def _read_row_attr(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _row_is_openable(row: Any) -> bool:
    status = str(_read_row_attr(row, "status", "pending") or "pending")
    if status in {"completed", "superseded"}:
        return True
    if _read_row_attr(row, "exam_scoring", None) is not None:
        return True
    return _read_row_attr(row, "combined_percent", None) is not None


class ExamRunSection:
    """考场运行控制、中文状态卡、丰富成绩表与导出栏。"""

    def __init__(self, parent: Any, *, root: Any = None) -> None:
        self.root = root if root is not None else parent
        self.frame = ttk.Frame(parent)
        self._row_index_by_id: dict[str, int] = {}
        self._openable_row_ids: set[str] = set()
        self.buttons: dict[str, ttk.Button] = {}

        self._on_download_template: Callable[[], None] | None = None
        self._on_import_roster: Callable[[], None] | None = None
        self._on_open_history: Callable[[], None] | None = None
        self._on_start: Callable[[], None] | None = None
        self._on_pause: Callable[[], None] | None = None
        self._on_resume: Callable[[], None] | None = None
        self._on_skip: Callable[[], None] | None = None
        self._on_force_finish: Callable[[], None] | None = None
        self._on_retest: Callable[[], None] | None = None
        self._on_abort: Callable[[], None] | None = None
        self._on_open_detail: Callable[[int], None] | None = None
        self._on_export_excel: Callable[[], None] | None = None
        self._on_export_html: Callable[[int], None] | None = None
        self._on_export_batch_html: Callable[[], None] | None = None
        self._on_cancel_html_export: Callable[[], None] | None = None
        self._on_retry_failed_html: Callable[[], None] | None = None
        self._on_selection_changed: Callable[[], None] | None = None

        self.phase_var = StringVar(self.root, value=f"阶段：{phase_label('idle')}")
        self.current_var = StringVar(self.root, value="当前考生：—")
        self.next_var = StringVar(self.root, value="下一位：—")
        self.progress_var = StringVar(self.root, value="进度：0/0")
        self.present_var = StringVar(self.root, value="站位：—")
        self.announce_var = StringVar(self.root, value="播报：—")
        self.status_var = StringVar(self.root, value="")

        self._build_toolbar()
        self._build_status_card()
        self._build_controls()
        self._build_score_table()
        self._build_export_bar()

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.frame)
        bar.pack(fill="x", pady=(0, 6))
        self.buttons["download_template"] = ttk.Button(
            bar,
            text="下载名单模板…",
            command=lambda: self._on_download_template and self._on_download_template(),
        )
        self.buttons["download_template"].pack(side="left")
        self.buttons["import_roster"] = ttk.Button(
            bar,
            text="导入名单…",
            command=lambda: self._on_import_roster and self._on_import_roster(),
        )
        self.buttons["import_roster"].pack(side="left", padx=(6, 0))
        self.buttons["open_history"] = ttk.Button(
            bar,
            text="打开历史场次…",
            command=lambda: self._on_open_history and self._on_open_history(),
        )
        self.buttons["open_history"].pack(side="right")

    def _build_status_card(self) -> None:
        card = ttk.Labelframe(self.frame, text="考场状态", padding=8)
        card.pack(fill="x", pady=(0, 6))
        top = ttk.Frame(card)
        top.pack(fill="x")
        ttk.Label(top, textvariable=self.phase_var, font=("Microsoft YaHei UI", 9, "bold")).pack(
            side="left"
        )
        ttk.Label(top, textvariable=self.progress_var).pack(side="right")

        mid = ttk.Frame(card)
        mid.pack(fill="x", pady=(4, 0))
        ttk.Label(mid, textvariable=self.current_var).pack(side="left")
        ttk.Label(mid, textvariable=self.next_var).pack(side="left", padx=(12, 0))
        ttk.Label(mid, textvariable=self.present_var).pack(side="right")

        ttk.Label(card, textvariable=self.announce_var, wraplength=420, foreground="#334155").pack(
            anchor="w", pady=(3, 0)
        )
        ttk.Label(card, textvariable=self.status_var, wraplength=420, foreground="#B45309").pack(
            anchor="w", pady=(2, 0)
        )

    def _build_controls(self) -> None:
        row1 = ttk.Frame(self.frame)
        row1.pack(fill="x", pady=(0, 4))
        for key, text, cb_attr in (
            ("start", "开始考试", "_on_start"),
            ("pause", "暂停", "_on_pause"),
            ("resume", "继续", "_on_resume"),
            ("skip", "跳过当前", "_on_skip"),
            ("force_finish", "强制结束", "_on_force_finish"),
        ):
            btn = ttk.Button(row1, text=text, command=lambda attr=cb_attr: self._call(attr))
            btn.pack(side="left", padx=(0, 4) if key != "force_finish" else (0, 0))
            self.buttons[key] = btn

        row2 = ttk.Frame(self.frame)
        row2.pack(fill="x", pady=(0, 6))
        for key, text, cb_attr in (
            ("retest", "队尾重考", "_on_retest"),
            ("abort", "中止考试", "_on_abort"),
        ):
            btn = ttk.Button(row2, text=text, command=lambda attr=cb_attr: self._call(attr))
            btn.pack(side="left", padx=(0, 4))
            self.buttons[key] = btn

        self.buttons["open_detail"] = ttk.Button(
            row2, text="查看/复核详情", command=self.open_selected_detail
        )
        self.buttons["open_detail"].pack(side="right")

    def _build_score_table(self) -> None:
        box = ttk.Frame(self.frame)
        box.pack(fill="both", expand=True, pady=(0, 6))
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            box,
            columns=tuple(c for c, _t, _w in SCORE_COLUMNS),
            show="headings",
            height=11,
            selectmode="browse",
        )
        for col, title, width in SCORE_COLUMNS:
            self.tree.heading(col, text=title, anchor="center")
            self.tree.column(col, width=width, minwidth=40, anchor="center", stretch=col == "note")
        y_scroll = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        x_scroll = ttk.Scrollbar(box, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self._handle_selection_change)
        self.tree.bind("<Double-1>", self._handle_double_click)
        self.empty_overlay = EmptyTableOverlay(
            self.tree, "暂无考生记录，请先导入名单或打开历史场次"
        )

    def _build_export_bar(self) -> None:
        bar = ttk.Frame(self.frame)
        bar.pack(fill="x")
        self.buttons["export_excel"] = ttk.Button(
            bar, text="导出 Excel 成绩单…", command=lambda: self._call("_on_export_excel")
        )
        self.buttons["export_excel"].pack(side="left")
        self.buttons["export_html"] = ttk.Button(
            bar, text="导出选中考生 HTML…", command=self.export_selected_html
        )
        self.buttons["export_html"].pack(side="left", padx=(6, 0))
        self.buttons["export_batch_html"] = ttk.Button(
            bar, text="批量导出全场 HTML…", command=lambda: self._call("_on_export_batch_html")
        )
        self.buttons["export_batch_html"].pack(side="left", padx=(6, 0))
        bar2 = ttk.Frame(self.frame)
        bar2.pack(fill="x", pady=(4, 0))
        self.buttons["cancel_html_export"] = ttk.Button(
            bar2,
            text="取消导出",
            state="disabled",
            command=lambda: self._call("_on_cancel_html_export"),
        )
        self.buttons["cancel_html_export"].pack(side="left")
        self.buttons["retry_failed_html"] = ttk.Button(
            bar2,
            text="重试失败项",
            state="disabled",
            command=lambda: self._call("_on_retry_failed_html"),
        )
        self.buttons["retry_failed_html"].pack(side="left", padx=(6, 0))

    def connect(
        self,
        *,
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
        self._on_download_template = on_download_template
        self._on_import_roster = on_import_roster
        self._on_open_history = on_open_history
        self._on_start = on_start
        self._on_pause = on_pause
        self._on_resume = on_resume
        self._on_skip = on_skip
        self._on_force_finish = on_force_finish
        self._on_retest = on_retest
        self._on_abort = on_abort
        self._on_open_detail = on_open_detail
        self._on_export_excel = on_export_excel
        self._on_export_html = on_export_html
        self._on_export_batch_html = on_export_batch_html
        self._on_cancel_html_export = on_cancel_html_export
        self._on_retry_failed_html = on_retry_failed_html
        self._on_selection_changed = on_selection_changed

    def _call(self, attr: str) -> None:
        cb = {
            "_on_start": self._on_start,
            "_on_pause": self._on_pause,
            "_on_resume": self._on_resume,
            "_on_skip": self._on_skip,
            "_on_force_finish": self._on_force_finish,
            "_on_retest": self._on_retest,
            "_on_abort": self._on_abort,
            "_on_export_excel": self._on_export_excel,
            "_on_export_batch_html": self._on_export_batch_html,
            "_on_cancel_html_export": self._on_cancel_html_export,
            "_on_retry_failed_html": self._on_retry_failed_html,
        }.get(attr)
        if cb is not None:
            cb()

    def set_phase_info(
        self,
        phase: str,
        *,
        current_text: str | None = None,
        next_text: str | None = None,
        progress_text: str | None = None,
        status_text: str | None = None,
    ) -> None:
        self.phase_var.set(f"阶段：{phase_label(phase)}")
        if current_text is not None:
            self.current_var.set(current_text)
        if next_text is not None:
            self.next_var.set(next_text)
        if progress_text is not None:
            self.progress_var.set(progress_text)
        if status_text is not None:
            self.status_var.set(status_text)

    def set_rows(self, rows: Sequence[Any]) -> None:
        """同步成绩表行与双击可进详情集合，保留既有选中项并自动更新进度计数。"""
        existing = set(self.tree.get_children())
        active: set[str] = set()
        self._row_index_by_id.clear()
        self._openable_row_ids.clear()
        for idx, row in enumerate(rows):
            row_id = str(_read_row_attr(row, "row_id", "") or f"row_{idx}")
            active.add(row_id)
            self._row_index_by_id[row_id] = idx
            if _row_is_openable(row):
                self._openable_row_ids.add(row_id)
            values = format_score_table_row(row)
            if row_id in existing:
                self.tree.item(row_id, values=values)
                self.tree.move(row_id, "", "end")
            else:
                self.tree.insert("", "end", iid=row_id, values=values)
        for stale in existing - active:
            self.tree.delete(stale)
        done = sum(
            1
            for r in rows
            if str(_read_row_attr(r, "status", ""))
            in {"completed", "skipped", "failed", "superseded"}
        )
        self.progress_var.set(f"进度：{done}/{len(rows)}")
        self.empty_overlay.sync(bool(rows))

    def apply_button_states(self, states: Mapping[str, bool], *, resume_mode: bool = False) -> None:
        """按 ``exam_button_states`` 输出的布尔映射统一切换全部控制按钮状态。"""
        if "start" in self.buttons:
            self.buttons["start"].configure(text="继续续考" if resume_mode else "开始考试")
        for key, btn in self.buttons.items():
            if key in states:
                btn.configure(state="normal" if states[key] else "disabled")

    def apply_html_export_state(
        self, state: ExamHtmlExportState, *, base_states: Mapping[str, bool]
    ) -> None:
        """在基础按钮状态之上叠加 HTML 后台导出态（防重入、取消与失败/续导按钮）。"""
        cancel_btn = self.buttons.get("cancel_html_export")
        retry_btn = self.buttons.get("retry_failed_html")
        if state.exporting:
            for key in ("export_html", "export_batch_html"):
                if key in self.buttons:
                    self.buttons[key].configure(state="disabled")
            if cancel_btn is not None:
                cancel_btn.configure(state="disabled" if state.cancelling else "normal")
            if retry_btn is not None:
                retry_btn.configure(state="disabled")
            return
        for key in ("export_html", "export_batch_html"):
            if key in self.buttons and key in base_states:
                self.buttons[key].configure(state="normal" if base_states[key] else "disabled")
        if cancel_btn is not None:
            cancel_btn.configure(state="disabled")
        if retry_btn is not None:
            if state.retry_count > 0 and base_states.get("export_batch_html", False):
                prefix = "继续未完成" if state.retry_is_resume else "重试失败项"
                retry_btn.configure(text=f"{prefix}({state.retry_count})", state="normal")
            else:
                retry_btn.configure(text="重试失败项", state="disabled")

    def selected_row_id(self) -> str | None:
        sel = self.tree.selection()
        return str(sel[0]) if sel else None

    def selected_row_index(self) -> int | None:
        row_id = self.selected_row_id()
        return self._row_index_by_id.get(row_id) if row_id is not None else None

    def selected_row_openable(self) -> bool:
        row_id = self.selected_row_id()
        return row_id is not None and row_id in self._openable_row_ids

    def selected(self) -> tuple[str, str] | None:
        row_id = self.selected_row_id()
        if row_id is None:
            return None
        values = self.tree.item(row_id, "values") or ()
        return row_id, (str(values[1]) if len(values) > 1 else "")

    def select_row(self, row_id: str) -> None:
        if row_id in self._row_index_by_id:
            self.tree.selection_set(row_id)
            self.tree.focus(row_id)
            self.tree.see(row_id)
            self._handle_selection_change()

    def open_selected_detail(self) -> None:
        idx = self.selected_row_index()
        if idx is not None and self._on_open_detail is not None:
            self._on_open_detail(idx)

    def export_selected_html(self) -> None:
        idx = self.selected_row_index()
        if idx is not None and self._on_export_html is not None:
            self._on_export_html(idx)

    def _handle_selection_change(self, _event: object = None) -> None:
        if self._on_selection_changed is not None:
            self._on_selection_changed()

    def _handle_double_click(self, _event: object = None) -> None:
        row_id = self.selected_row_id()
        if row_id is None or row_id not in self._openable_row_ids:
            return
        idx = self._row_index_by_id.get(row_id)
        if idx is not None and self._on_open_detail is not None:
            self._on_open_detail(idx)
