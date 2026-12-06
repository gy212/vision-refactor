# -*- coding: utf-8 -*-
"""检查项全局设置弹窗：按基础动作段分组展示全部检查项，支持练习开关与考试可选扣分配置。"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from tkinter import BooleanVar, Canvas, StringVar, Toplevel, messagebox, ttk
from typing import Any

from core.evaluation import DEFAULT_STANCE, FeedbackConfig
from core.foundation import load_practice_disabled_checks

from apps.tk.controllers.practice_checks import (
    DEFAULT_RULE_DEDUCTION,
    CheckGroup,
    build_check_groups,
    build_checks_save_payload,
    check_item_label,
    checks_summary_text,
    format_deduction_input,
    normalize_rule_deductions,
    save_practice_disabled_checks,
    validate_and_save_checks,
    zero_enabled_actions,
)
from apps.tk.views.widgets import focus_window, window_exists

_logger = logging.getLogger(__name__)
DeductionSaveCallback = Callable[[tuple[str, ...], float, dict[str, float]], None]


def _accepts_three_args(fn: Callable[..., Any]) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    return has_varargs or len(positional) >= 3


class PracticeChecksDialog:
    """练习与考试共用的检查项开关弹窗；``show_deductions=True`` 时开放扣分值编辑。"""

    def __init__(
        self,
        parent: Any,
        *,
        stance: str = DEFAULT_STANCE,
        on_saved: Callable[..., None] | None = None,
        show_deductions: bool = False,
        default_deduction: float = DEFAULT_RULE_DEDUCTION,
        rule_deductions: Mapping[str, float] | None = None,
        on_save_config: DeductionSaveCallback | None = None,
        disabled_checks: Collection[str] | None = None,
        cfg: FeedbackConfig | None = None,
    ) -> None:
        self._win = Toplevel(parent)
        self.show_deductions = bool(show_deductions)
        self._win.title("检查项与扣分设置" if self.show_deductions else "检查项设置")
        self._win.geometry("760x720" if self.show_deductions else "640x680")
        self._win.minsize(640 if self.show_deductions else 540, 480)
        self._on_saved = on_saved
        self._on_save_config = on_save_config
        self._bulk_updating = False
        self.groups: list[CheckGroup] = build_check_groups(stance, cfg=cfg)
        self._all_ids: list[str] = [item["id"] for group in self.groups for item in group.items]
        self._labels_by_id: dict[str, str] = {
            item["id"]: str(item["name"]) for group in self.groups for item in group.items
        }
        self._group_ids: dict[str, tuple[str, ...]] = {
            group.key: tuple(item["id"] for item in group.items) for group in self.groups
        }
        self.vars: dict[str, BooleanVar] = {}
        self.deduction_vars: dict[str, StringVar] = {}
        self.deduction_entries: dict[str, ttk.Entry] = {}
        self.group_frames: list[ttk.Labelframe] = []
        self.summary_var = StringVar(self._win, value="")
        self.default_deduction_var: StringVar | None = (
            StringVar(self._win, value=format_deduction_input(default_deduction))
            if self.show_deductions
            else None
        )
        self.default_deduction_entry: ttk.Entry | None = None
        self.deduction_bar: ttk.Frame | None = None

        initial_disabled = (
            set(load_practice_disabled_checks())
            if disabled_checks is None
            else set(disabled_checks)
        )
        initial_deductions = (
            normalize_rule_deductions(rule_deductions, valid_ids=self._all_ids)
            if self.show_deductions
            else {}
        )

        outer = ttk.Frame(self._win, padding=12)
        outer.pack(fill="both", expand=True)
        self._build_header(outer)
        if self.show_deductions:
            self._build_deduction_bar(outer)
        content = self._build_scroll_area(outer)
        self._build_groups(content, initial_disabled, initial_deductions)
        self._build_footer(outer)
        self._update_summary()
        self._win.protocol("WM_DELETE_WINDOW", self.close)

    def _build_header(self, outer: ttk.Frame) -> None:
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(
            header, textvariable=self.summary_var, wraplength=480 if self.show_deductions else 420
        ).pack(side="left", fill="x", expand=True)
        self.enable_all_btn = ttk.Button(
            header, text="全部开启（恢复默认）", command=self.enable_all
        )
        self.enable_all_btn.pack(side="right", padx=(8, 0))

    def _build_deduction_bar(self, outer: ttk.Frame) -> None:
        bar = self.deduction_bar = ttk.Frame(outer)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="默认每条扣分（分）：").pack(side="left")
        assert self.default_deduction_var is not None
        self.default_deduction_entry = ttk.Entry(
            bar, textvariable=self.default_deduction_var, width=8
        )
        self.default_deduction_entry.pack(side="left", padx=(2, 8))
        ttk.Label(
            bar,
            text="（非负数；规则右侧留空即按默认扣分）",
            foreground="#64748B",
        ).pack(side="left", fill="x", expand=True)
        self.clear_deductions_btn = ttk.Button(
            bar, text="清空单项扣分", command=self.clear_custom_deductions
        )
        self.clear_deductions_btn.pack(side="right")

    def _build_scroll_area(self, outer: ttk.Frame) -> ttk.Frame:
        container = ttk.Frame(outer)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        canvas = Canvas(container, highlightthickness=0, borderwidth=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=scroll.set)
        content = ttk.Frame(canvas, padding=(0, 0, 6, 0))
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))

        def _on_mousewheel(event: Any) -> None:
            if event.delta:
                self._scroll_canvas(canvas, -1 if event.delta > 0 else 1)

        self._win.bind("<MouseWheel>", _on_mousewheel)
        self._win.bind("<Button-4>", lambda _e: self._scroll_canvas(canvas, -1))
        self._win.bind("<Button-5>", lambda _e: self._scroll_canvas(canvas, 1))
        return content

    @staticmethod
    def _scroll_canvas(canvas: Canvas, units: int) -> None:
        if canvas.winfo_exists():
            canvas.yview_scroll(units, "units")

    def _build_groups(
        self,
        content: ttk.Frame,
        disabled_set: set[str],
        deductions: Mapping[str, float],
    ) -> None:
        for group in self.groups:
            box = ttk.Labelframe(content, text=group.title, padding=8)
            box.pack(fill="x", pady=(0, 8))
            self.group_frames.append(box)
            actions = ttk.Frame(box)
            actions.pack(fill="x", pady=(0, 4))
            ttk.Button(
                actions,
                text="全选本组",
                command=lambda k=group.key: self.set_group(k, True),
            ).pack(side="left")
            ttk.Button(
                actions,
                text="取消本组",
                command=lambda k=group.key: self.set_group(k, False),
            ).pack(side="left", padx=(6, 0))
            for item in group.items:
                cid = item["id"]
                var = BooleanVar(self._win, value=cid not in disabled_set)
                var.trace_add("write", lambda *_args: self._update_summary())
                self.vars[cid] = var
                if not self.show_deductions:
                    ttk.Checkbutton(box, text=check_item_label(item), variable=var).pack(
                        anchor="w", fill="x", pady=1
                    )
                    continue
                row = ttk.Frame(box)
                row.pack(fill="x", pady=1)
                ttk.Checkbutton(row, text=check_item_label(item), variable=var).pack(
                    side="left", fill="x", expand=True
                )
                ded_var = StringVar(self._win, value=format_deduction_input(deductions.get(cid)))
                self.deduction_vars[cid] = ded_var
                entry = ttk.Entry(row, textvariable=ded_var, width=6)
                entry.pack(side="right")
                self.deduction_entries[cid] = entry
                ttk.Label(row, text="扣分(空=默认):", foreground="#64748B").pack(
                    side="right", padx=(6, 4)
                )

    def _build_footer(self, outer: ttk.Frame) -> None:
        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(10, 0))
        self.cancel_btn = ttk.Button(footer, text="取消", command=self.close)
        self.cancel_btn.pack(side="right")
        self.save_btn = ttk.Button(footer, text="保存", command=self.save)
        self.save_btn.pack(side="right", padx=(0, 8))

    def _update_summary(self) -> None:
        if self._bulk_updating or not self.is_open():
            return
        enabled = sum(1 for cid in self._all_ids if self.vars[cid].get())
        self.summary_var.set(
            checks_summary_text(enabled, len(self._all_ids), show_deductions=self.show_deductions)
        )

    def is_open(self) -> bool:
        return window_exists(self._win)

    def focus(self) -> None:
        focus_window(self._win)

    def _set_vars(self, cids: Iterable[str], enabled: bool) -> None:
        self._bulk_updating = True
        try:
            for cid in cids:
                self.vars[cid].set(enabled)
        finally:
            self._bulk_updating = False
        self._update_summary()

    def set_group(self, group_key: str, enabled: bool) -> None:
        """批量勾选或取消指定分组内的全部检查项。"""
        self._set_vars(self._group_ids.get(group_key, ()), enabled)

    def enable_all(self) -> None:
        """恢复全部检查项为开启状态。"""
        self._set_vars(self._all_ids, True)

    def clear_custom_deductions(self) -> None:
        """清空全部单项扣分输入，使其统一回退到默认每条扣分。"""
        for var in self.deduction_vars.values():
            var.set("")

    def _rollback_disabled_checks(self, prev_disabled: tuple[str, ...]) -> bool:
        try:
            save_practice_disabled_checks(prev_disabled)
            return True
        except OSError as exc:
            _logger.warning("回滚共享检查项禁用列表失败：%s", exc, exc_info=True)
            if self.is_open():
                messagebox.showerror(
                    "检查项设置",
                    f"保存失败且回滚检查项设置失败，请检查偏好文件权限：{exc}",
                    parent=self._win,
                )
            return False

    def save(self) -> bool:
        """先全量校验再保存；回调失败自动回滚关闭项并提示，保持窗口打开。"""
        if not self.is_open():
            return False
        enabled_ids = [cid for cid in self._all_ids if self.vars[cid].get()]
        default_val = DEFAULT_RULE_DEDUCTION
        rule_deds: dict[str, float] = {}
        if self.show_deductions and self.default_deduction_var is not None:
            try:
                _, default_val, rule_deds = build_checks_save_payload(
                    self._all_ids,
                    enabled_ids,
                    default_deduction=self.default_deduction_var.get(),
                    rule_deductions={cid: var.get() for cid, var in self.deduction_vars.items()},
                    labels_by_id=self._labels_by_id,
                )
            except ValueError as exc:
                if self.is_open():
                    messagebox.showwarning("检查项设置", str(exc), parent=self._win)
                return False

        prev_disabled = load_practice_disabled_checks()
        try:
            saved = validate_and_save_checks(self._all_ids, enabled_ids)
        except ValueError as exc:
            if self.is_open():
                messagebox.showwarning("检查项设置", str(exc), parent=self._win)
            return False
        except OSError as exc:
            if self.is_open():
                messagebox.showerror(
                    "检查项设置",
                    f"保存设置失败，请检查偏好文件读写权限：{exc}",
                    parent=self._win,
                )
            return False

        try:
            self._notify_saved(saved, default_val, rule_deds)
        except ValueError as exc:
            self._rollback_disabled_checks(prev_disabled)
            if self.is_open():
                messagebox.showwarning("检查项设置", str(exc), parent=self._win)
            return False
        except OSError as exc:
            self._rollback_disabled_checks(prev_disabled)
            if self.is_open():
                messagebox.showerror(
                    "检查项设置",
                    f"保存扣分设置失败，请检查偏好文件读写权限：{exc}",
                    parent=self._win,
                )
            return False

        zero_actions = zero_enabled_actions(saved)
        if zero_actions and self.is_open():
            messagebox.showinfo(
                "检查项设置",
                "设置已保存。\n注意：以下动作当前未开启任何检查项，使用前请至少开启 1 项："
                + "、".join(zero_actions),
                parent=self._win,
            )
        self.close()
        return True

    def _notify_saved(
        self, saved: tuple[str, ...], default_val: float, rule_deds: dict[str, float]
    ) -> None:
        if not self.show_deductions:
            if self._on_saved is not None:
                self._on_saved()
            return
        if self._on_save_config is not None:
            self._on_save_config(saved, default_val, rule_deds)
            if self._on_saved is not None:
                self._on_saved()
            return
        if self._on_saved is not None:
            if _accepts_three_args(self._on_saved):
                self._on_saved(saved, default_val, rule_deds)
            else:
                self._on_saved()

    def close(self) -> None:
        if self.is_open():
            self._win.destroy()
