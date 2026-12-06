# -*- coding: utf-8 -*-
"""设置弹窗「规则参数」标签页：分组展示 48 项动作判定阈值、实时高亮改动并支持校验保存与重置。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from tkinter import Canvas, StringVar, TclError, messagebox, ttk
from typing import Any

from core.evaluation import ThresholdSpec

from apps.tk.controllers.rule_thresholds import (
    RuleThresholdsController,
    format_default_and_range,
)
from apps.tk.views.widgets import window_exists

_logger = logging.getLogger(__name__)
_ALL_GROUPS_OPTION = "all"
_MAX_ERROR_LINES = 8


@dataclass
class _RowWidgets:
    spec: ThresholdSpec
    group_id: str
    frame: ttk.Frame
    title_lbl: ttk.Label
    badge_lbl: ttk.Label
    var: StringVar
    entry: ttk.Entry


def _scroll_units_from_event(event: Any) -> int:
    delta = getattr(event, "delta", 0)
    if delta:
        return -1 if delta > 0 else 1
    num = getattr(event, "num", None)
    if num == 4:
        return -1
    if num == 5:
        return 1
    return 0


class RuleThresholdsTab:
    """动作规则 48 项纯判定阈值的可滚动分组编辑页签。"""

    def __init__(
        self,
        parent: Any,
        *,
        dialog_parent: Any = None,
        controller: RuleThresholdsController | None = None,
    ) -> None:
        self._dialog_parent = dialog_parent if dialog_parent is not None else parent
        self.controller = RuleThresholdsController() if controller is None else controller
        self.frame = ttk.Frame(parent, padding=10)
        self._syncing = False
        self._load_error_visible = False

        self.load_error_var = StringVar(self.frame, value="")
        self.status_var = StringVar(self.frame, value="")
        self.feedback_var = StringVar(self.frame, value="修改参数后请点击「保存」生效")
        self.search_var = StringVar(self.frame, value="")
        self.group_filter_var = StringVar(self.frame, value="")

        self.entry_vars: dict[str, StringVar] = {}
        self.entries: dict[str, ttk.Entry] = {}
        self.group_frames: dict[str, ttk.Labelframe] = {}
        self._rows: dict[str, _RowWidgets] = {}
        self._group_labels_by_choice: dict[str, str] = {}

        self._build_header()
        self._build_filter_bar()
        self._build_scroll_area()
        self._build_groups()
        self._build_footer()
        self._bind_filters()
        self._refresh_all_indicators()

    def _parent_window(self) -> Any:
        return self._dialog_parent

    def _build_header(self) -> None:
        header = ttk.Frame(self.frame)
        header.pack(fill="x", pady=(0, 6))
        self.load_error_banner = ttk.Labelframe(header, text="规则配置告警", padding=(10, 6))
        self.load_error_label = ttk.Label(
            self.load_error_banner,
            textvariable=self.load_error_var,
            foreground="#B91C1C",
            wraplength=690,
            anchor="w",
        )
        self.load_error_label.pack(fill="x", anchor="w")
        self._intro_label = ttk.Label(
            header,
            text="仅调节动作标准判定阈值，不影响切段、滤波或权重；保存后立即用于下次练习与新开考试。",
            foreground="#475569",
            wraplength=720,
        )
        self._intro_label.pack(anchor="w")
        self.status_label = ttk.Label(header, textvariable=self.status_var, foreground="#1E293B")
        self.status_label.pack(anchor="w", pady=(4, 0))

    def _build_filter_bar(self) -> None:
        bar = ttk.Frame(self.frame)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="分组：").pack(side="left")

        total = len(self.controller.specs)
        all_choice = f"全部（{total} 项）"
        self._group_labels_by_choice = {all_choice: _ALL_GROUPS_OPTION}
        choices = [all_choice]
        for gid, glabel, items in self.controller.groups():
            choice = f"{glabel}（{len(items)} 项）"
            self._group_labels_by_choice[choice] = gid
            choices.append(choice)
        self.group_filter_var.set(all_choice)

        self.group_combo = ttk.Combobox(
            bar,
            textvariable=self.group_filter_var,
            values=choices,
            state="readonly",
            width=30,
        )
        self.group_combo.pack(side="left", padx=(2, 10))
        ttk.Label(bar, text="关键词：").pack(side="left")
        self.search_entry = ttk.Entry(bar, textvariable=self.search_var, width=20)
        self.search_entry.pack(side="left", fill="x", expand=True, padx=(2, 6))
        self.clear_filter_btn = ttk.Button(bar, text="重置筛选", width=9, command=self.clear_filter)
        self.clear_filter_btn.pack(side="right")

    def _build_scroll_area(self) -> None:
        container = ttk.Frame(self.frame)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

        canvas = self._canvas = Canvas(container, highlightthickness=0, borderwidth=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=scroll.set)

        content = self._content = ttk.Frame(canvas, padding=(0, 0, 8, 0))
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all") or (0, 0, 0, 0)),
        )
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width))

        self._empty_label = ttk.Label(
            content,
            text="没有匹配该条件的规则参数，请调整分组或关键词。",
            foreground="#64748B",
            padding=(6, 18),
        )
        self._bind_wheel(container, canvas)

    def _bind_wheel(self, container: ttk.Frame, canvas: Canvas) -> None:
        def _on_wheel(event: Any) -> None:
            if not window_exists(canvas):
                return
            units = _scroll_units_from_event(event)
            if units:
                canvas.yview_scroll(units, "units")

        def _enter(_event: Any) -> None:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.bind_all(seq, _on_wheel)

        def _unbind(_event: Any = None) -> None:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                try:
                    canvas.unbind_all(seq)
                except TclError:
                    _logger.debug("解绑规则参数页滚轮事件失败", exc_info=True)

        container.bind("<Enter>", _enter)
        container.bind("<Leave>", _unbind)
        canvas.bind("<Destroy>", _unbind)

    def _build_groups(self) -> None:
        for gid, glabel, items in self.controller.groups():
            box = ttk.Labelframe(self._content, text=glabel, padding=(10, 8))
            box.pack(fill="x", pady=(0, 10))
            self.group_frames[gid] = box
            for idx, spec in enumerate(items):
                self._build_row(box, gid, spec, top_pad=0 if idx == 0 else 6)

    def _build_row(
        self, box: ttk.Labelframe, group_id: str, spec: ThresholdSpec, *, top_pad: int
    ) -> None:
        row = ttk.Frame(box, padding=(0, top_pad, 0, 4))
        row.pack(fill="x")

        top = ttk.Frame(row)
        top.pack(fill="x")
        title_lbl = ttk.Label(top, text=spec.label, anchor="w")
        title_lbl.pack(side="left")
        badge_lbl = ttk.Label(top, text="", anchor="w")
        badge_lbl.pack(side="left", padx=(6, 0))
        ttk.Label(top, text=f"[{spec.scope_note}]", foreground="#64748B", anchor="w").pack(
            side="left", padx=(8, 0)
        )

        unit_lbl = ttk.Label(top, text=spec.display_unit, width=8, anchor="w", foreground="#334155")
        unit_lbl.pack(side="right", padx=(4, 0))

        var = StringVar(self.frame, value=self.controller.draft_texts[spec.key])
        var.trace_add("write", lambda *_args, k=spec.key: self._on_var_changed(k))
        entry = ttk.Entry(top, textvariable=var, width=10, justify="right")
        entry.pack(side="right")

        self.entry_vars[spec.key] = var
        self.entries[spec.key] = entry

        detail = f"{format_default_and_range(spec)} · {spec.description}"
        ttk.Label(row, text=detail, foreground="#475569", wraplength=670, anchor="w").pack(
            fill="x", pady=(2, 0)
        )

        self._rows[spec.key] = _RowWidgets(
            spec=spec,
            group_id=group_id,
            frame=row,
            title_lbl=title_lbl,
            badge_lbl=badge_lbl,
            var=var,
            entry=entry,
        )

    def _build_footer(self) -> None:
        footer = ttk.Frame(self.frame)
        footer.pack(fill="x", pady=(8, 0))
        ttk.Label(footer, textvariable=self.feedback_var, foreground="#475569").pack(
            side="left", fill="x", expand=True
        )
        self.save_btn = ttk.Button(footer, text="保存", width=10, command=self.save)
        self.save_btn.pack(side="right")
        self.reset_btn = ttk.Button(footer, text="一键恢复出厂默认", command=self.reset_defaults)
        self.reset_btn.pack(side="right", padx=(0, 8))

    def _bind_filters(self) -> None:
        self.group_combo.bind("<<ComboboxSelected>>", lambda _e: self.apply_filter())
        self.search_var.trace_add("write", lambda *_args: self.apply_filter())

    def _on_var_changed(self, key: str) -> None:
        if self._syncing or not window_exists(self.frame):
            return
        self.controller.set_draft(key, self.entry_vars[key].get())
        self._refresh_row_indicator(key)
        self._refresh_status()

    def _refresh_row_indicator(self, key: str) -> None:
        row = self._rows[key]
        dirty = self.controller.is_item_dirty(key)
        invalid = self.controller.is_item_invalid(key)
        modified = self.controller.is_modified_from_default(key)
        title = f"* {row.spec.label}" if dirty else row.spec.label
        if invalid:
            color, badge, badge_color = "#B91C1C", "格式或范围待修正", "#B91C1C"
        elif dirty and modified:
            color, badge, badge_color = "#B45309", "已调 · 未保存", "#B45309"
        elif dirty:
            color, badge, badge_color = "#B45309", "恢复默认 · 未保存", "#B45309"
        elif modified:
            color, badge, badge_color = "#1D4ED8", "已自定义", "#1D4ED8"
        else:
            color, badge, badge_color = "#111827", "", "#64748B"
        row.title_lbl.configure(text=title, foreground=color)
        row.badge_lbl.configure(text=badge, foreground=badge_color)

    def _refresh_load_error_banner(self) -> None:
        err = self.controller.load_error.strip()
        if err:
            self.load_error_var.set(
                "检测到规则配置文件损坏，当前按默认值显示；"
                f"点击「保存」或「一键恢复出厂默认」可覆盖修复：{err}"
            )
            if not self._load_error_visible:
                self.load_error_banner.pack(fill="x", pady=(0, 6), before=self._intro_label)
                self._load_error_visible = True
        else:
            self.load_error_var.set("")
            if self._load_error_visible:
                self.load_error_banner.pack_forget()
                self._load_error_visible = False

    def _refresh_status(self) -> None:
        self.status_var.set(self.controller.status_text())
        color = "#B45309" if self.controller.is_dirty() else "#1E293B"
        self.status_label.configure(foreground=color)

    def _refresh_all_indicators(self) -> None:
        self._refresh_load_error_banner()
        for key in self._rows:
            self._refresh_row_indicator(key)
        self._refresh_status()

    def _sync_vars_from_controller(self) -> None:
        self._syncing = True
        try:
            for key, var in self.entry_vars.items():
                var.set(self.controller.draft_texts[key])
        finally:
            self._syncing = False
        self._refresh_all_indicators()

    def sync_from_vars(self) -> None:
        """从全部输入框变量回读文本至控制器，兼容不触发 ``trace_add`` 的无头测试环境。"""
        if not window_exists(self.frame):
            return
        self.controller.replace_drafts({key: var.get() for key, var in self.entry_vars.items()})

    def set_value(self, key: str, text: str) -> None:
        """设置指定参数输入框内容并立即刷新控制器草稿与状态显示。"""
        self.entry_vars[key].set(text)
        self.controller.set_draft(key, text)
        self._refresh_row_indicator(key)
        self._refresh_status()

    def apply_filter(self) -> None:
        """按所选分组与关键词过滤展示项，不重置或丢失已有输入。"""
        if not window_exists(self.frame):
            return
        group_id = self._group_labels_by_choice.get(self.group_filter_var.get(), _ALL_GROUPS_OPTION)
        visible_groups = self.controller.filter_groups(
            group_id=group_id, query=self.search_var.get()
        )
        visible_keys = {spec.key for _gid, _glabel, items in visible_groups for spec in items}
        visible_group_ids = {gid for gid, _glabel, _items in visible_groups}

        for row in self._rows.values():
            row.frame.pack_forget()
        for box in self.group_frames.values():
            box.pack_forget()
        self._empty_label.pack_forget()

        if not visible_groups:
            self._empty_label.pack(fill="x")
        else:
            for gid, _glabel, items in visible_groups:
                if gid in visible_group_ids:
                    self.group_frames[gid].pack(fill="x", pady=(0, 10))
                for spec in items:
                    self._rows[spec.key].frame.pack(fill="x")

        self._canvas.configure(scrollregion=self._canvas.bbox("all") or (0, 0, 0, 0))
        self._canvas.yview_moveto(0.0)
        if visible_keys:
            for key in visible_keys:
                self._refresh_row_indicator(key)

    def clear_filter(self) -> None:
        """清空分组筛选与关键词搜索，恢复全部 48 项展示。"""
        all_choice = next(
            (choice for choice, gid in self._group_labels_by_choice.items() if gid == "all"),
            "",
        )
        if all_choice:
            self.group_filter_var.set(all_choice)
        self.search_var.set("")
        self.apply_filter()

    def is_dirty(self) -> bool:
        """返回规则参数页签是否存在未保存修改。"""
        self.sync_from_vars()
        return self.controller.is_dirty()

    def _show_error_box(self, title: str, message: str) -> None:
        if window_exists(self.frame):
            messagebox.showerror(title, message, parent=self._parent_window())

    def _confirm_repair_action(
        self,
        *,
        prompt_detail: str,
        action: Callable[[], object],
        error_title: str,
        os_error_prefix: str,
        value_error_prefix: str,
    ) -> bool:
        if not window_exists(self.frame):
            return False
        confirmed = messagebox.askyesno("配置文件损坏", prompt_detail, parent=self._parent_window())
        if not confirmed or not window_exists(self.frame):
            return False
        try:
            action()
        except OSError as exc:
            self._show_error_box(error_title, f"{os_error_prefix}{exc}")
            return False
        except ValueError as exc:
            self._show_error_box(error_title, f"{value_error_prefix}{exc}")
            return False
        return True

    def _handle_save_value_error(self, exc: ValueError) -> bool:
        _, form_errors = self.controller.parse_and_validate()
        if form_errors:
            lines = [line for line in str(exc).splitlines() if line.strip()]
            detail = "\n".join(lines[:_MAX_ERROR_LINES])
            if len(lines) > _MAX_ERROR_LINES:
                detail += f"\n……另有 {len(lines) - _MAX_ERROR_LINES} 项错误，请逐项核对。"
            self._show_error_box("规则参数无效", detail)
            return False
        return self._confirm_repair_action(
            prompt_detail=(
                "检测到原规则配置文件已损坏或含非法非阈值项，"
                f"覆盖保存会丢弃原文件其余非阈值项：\n{exc}\n\n"
                "是否用当前规则参数覆盖修复该配置文件？"
            ),
            action=lambda: self.controller.save(overwrite_invalid=True),
            error_title="保存失败",
            os_error_prefix="写入规则参数配置失败，请检查文件读写权限：",
            value_error_prefix="覆盖修复规则配置文件失败：",
        )

    def _confirm_force_reset(self, exc: ValueError) -> bool:
        return self._confirm_repair_action(
            prompt_detail=(
                "检测到原规则配置文件已损坏或含非法非阈值项，"
                f"强制清空会丢弃原文件其余非阈值项：\n{exc}\n\n"
                "是否强制清空该配置文件并恢复全部出厂默认值？"
            ),
            action=lambda: self.controller.reset_to_defaults(force=True),
            error_title="恢复默认失败",
            os_error_prefix="更新规则参数配置失败，请检查文件读写权限：",
            value_error_prefix="清理损坏规则配置失败：",
        )

    def save(self) -> bool:
        """校验全部 48 项并差量落盘；校验、文件损坏或写盘失败时弹窗处理并返回是否成功。"""
        if not window_exists(self.frame):
            return False
        self.sync_from_vars()
        try:
            self.controller.save()
        except ValueError as exc:
            if not self._handle_save_value_error(exc):
                return False
        except OSError as exc:
            self._show_error_box("保存失败", f"写入规则参数配置失败，请检查文件读写权限：{exc}")
            return False

        if not window_exists(self.frame):
            return True
        self._sync_vars_from_controller()
        count = self.controller.customized_count()
        self.feedback_var.set(
            f"规则参数已保存（当前已自定义 {count} 项），将在下次练习与新开考试中生效"
        )
        return True

    def reset_defaults(self) -> bool:
        """弹出二次确认后清除全部自定义规则阈值，恢复出厂默认值。"""
        if not window_exists(self.frame):
            return False
        confirmed = messagebox.askyesno(
            "恢复出厂默认",
            "确定要清除全部自定义规则参数，并将 48 项阈值恢复为出厂默认值吗？",
            parent=self._parent_window(),
        )
        if not confirmed or not window_exists(self.frame):
            return False
        try:
            self.controller.reset_to_defaults()
        except ValueError as exc:
            if not self._confirm_force_reset(exc):
                return False
        except OSError as exc:
            self._show_error_box("恢复默认失败", f"更新规则参数配置失败，请检查文件读写权限：{exc}")
            return False

        if not window_exists(self.frame):
            return True
        self._sync_vars_from_controller()
        self.feedback_var.set("已恢复全部 48 项规则参数的出厂默认值")
        return True

    def discard_changes(self) -> None:
        """放弃未保存更改并恢复表单为已保存基线。"""
        self.controller.discard_changes()
        if window_exists(self.frame):
            self._sync_vars_from_controller()
            self.feedback_var.set("已放弃未保存更改")
