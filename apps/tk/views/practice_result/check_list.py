# -*- coding: utf-8 -*-
"""结果页左栏的检查项列表：状态分类筛选按钮 + 检查项表格，支持练习与考试双模式筛选与徽章展示。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import tkinter as tk
from tkinter import ttk
from typing import Any

from core.reporting import NormalizedCheck

from apps.tk.views.practice_result.exam_view_types import (
    exam_check_row_values,
    exam_check_tag,
)
from apps.tk.views.practice_result.style import FONT, STYLE_A, card, toggle_colors

STATUS_FILTERS = [
    ("all", "全部"),
    ("candidate", "疑似问题"),
    ("not_observed", "未见异常"),
    ("unable", "无法判断"),
    ("revoked", "已撤销"),
]

EXAM_STATUS_FILTERS = [
    ("all", "全部"),
    ("violation", "违规扣分"),
    ("unable", "暂无法判断"),
    ("pass", "通过"),
    ("reviewed", "已改判"),
]


def _matches_phase(check: NormalizedCheck, phase: str) -> bool:
    if check.phase == phase:
        return True
    return check.segment == phase and check.phase not in {"start", "end"}


def filter_checks(
    checks: list[NormalizedCheck], phase: str | None, status: str | None
) -> list[NormalizedCheck]:
    """按阶段或动作段与状态筛选；"疑似问题"不含已撤销项，"已撤销"只看复核结论。"""
    if phase:
        checks = [c for c in checks if _matches_phase(c, phase)]
    status = status or "all"
    if status == "candidate":
        return [c for c in checks if c.status == "candidate" and c.review != "revoked"]
    if status == "revoked":
        return [c for c in checks if c.review == "revoked"]
    if status in {"not_observed", "unable"}:
        return [c for c in checks if c.status == status]
    return checks


def format_check_row_name(check: NormalizedCheck) -> str:
    """格式化检查项行标题：存在有区分度的动作段名时补齐段名，区分组合动作中的同名项。"""
    seg_label = check.segment_label.strip()
    phase_label = check.phase_label.strip()
    if (
        seg_label
        and check.segment != "stance"
        and check.phase not in {"start", "end"}
        and seg_label not in phase_label
    ):
        return f"[{seg_label} · {phase_label}] {check.name}"
    return f"[{phase_label}] {check.name}"


def initial_check_id(checks: list[NormalizedCheck], shown_ids: tuple[str, ...]) -> str | None:
    """默认选中项：列表里首个未撤销的疑似问题，没有则选首项。"""
    if not shown_ids:
        return None
    by_id = {c.id: c for c in checks}
    for iid in shown_ids:
        check = by_id.get(iid)
        if check and check.status == "candidate" and check.review != "revoked":
            return iid
    return shown_ids[0]


class CheckList:
    """``on_filter(status)`` 在点击筛选按钮时调用；``on_select()`` 在表格选中项变化时调用。"""

    def __init__(
        self,
        parent: tk.Misc,
        on_filter: Callable[[str], None],
        on_select: Callable[[], None],
    ) -> None:
        self._on_filter = on_filter
        self._mode = "practice"
        self.frame = card(parent, padx=8, pady=8)
        self.frame.rowconfigure(1, weight=1)
        self.frame.columnconfigure(0, weight=1)
        self._filter_row = tk.Frame(self.frame, bg=STYLE_A["bg_card"])
        self._filter_row.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.filter_buttons: dict[str, tk.Button] = {}
        self._build_filter_buttons(STATUS_FILTERS)
        self.tree = self._build_tree()
        self.tree.bind("<<TreeviewSelect>>", lambda _event: on_select())

    def _build_filter_buttons(self, filters: Sequence[tuple[str, str]]) -> None:
        for child in self._filter_row.winfo_children():
            child.destroy()
        self.filter_buttons.clear()
        for key, text in filters:
            btn = tk.Button(
                self._filter_row,
                text=text,
                font=(FONT, 8),
                bg=STYLE_A["bg_card"],
                fg=STYLE_A["text_primary"],
                relief="flat",
                bd=1,
                padx=5,
                pady=1,
                cursor="hand2",
                command=lambda k=key: self._on_filter(k),
            )
            btn.pack(side="left", padx=2)
            self.filter_buttons[key] = btn

    def _build_tree(self) -> ttk.Treeview:
        tree_frame = tk.Frame(self.frame, bg=STYLE_A["bg_card"])
        tree_frame.grid(row=1, column=0, sticky="nsew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        tree = ttk.Treeview(
            tree_frame,
            columns=("name", "status", "review"),
            show="headings",
            height=12,
            selectmode="browse",
        )
        tree.heading("name", text="检查项目", anchor="w")
        tree.heading("status", text="状态", anchor="w")
        tree.heading("review", text="复核", anchor="w")
        tree.column("name", width=180, stretch=True)
        tree.column("status", width=90, stretch=False)
        tree.column("review", width=75, stretch=False)
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        for tag in ("candidate", "not_observed", "unable", "revoked"):
            tree.tag_configure(tag, foreground=STYLE_A[tag]["fg"])
        return tree

    def set_mode(self, mode: str) -> None:
        """在练习与考试模式间切换筛选按钮与表格列头。"""
        if mode == self._mode:
            return
        self._mode = mode
        if mode == "exam":
            self._build_filter_buttons(EXAM_STATUS_FILTERS)
            self.tree.heading("status", text="扣分 / 状态", anchor="w")
            for tag in (
                "violation",
                "pass",
                "unable",
                "revoked",
                "confirmed",
                "adjudicated_violation",
                "adjudicated_pass",
            ):
                self.tree.tag_configure(tag, foreground=STYLE_A[tag]["fg"])
            return
        self._build_filter_buttons(STATUS_FILTERS)
        self.tree.heading("status", text="状态", anchor="w")

    def highlight_filter(self, selected: str) -> None:
        for key, btn in self.filter_buttons.items():
            btn.configure(**toggle_colors(key == selected))

    def render(self, checks: list[NormalizedCheck]) -> None:
        self.clear()
        for check in checks:
            tag = "revoked" if check.review == "revoked" else check.status
            self.tree.insert(
                "",
                "end",
                iid=check.id,
                values=(
                    format_check_row_name(check),
                    check.status_display,
                    check.review_display,
                ),
                tags=(tag,),
            )

    def render_exam(
        self,
        checks: Sequence[NormalizedCheck],
        *,
        include_action: bool = False,
        check_meta: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """按考试模式渲染检查项列表与扣分/复核徽章。"""
        self.clear()
        for check in checks:
            self.tree.insert(
                "",
                "end",
                iid=check.id,
                values=exam_check_row_values(
                    check, include_action=include_action, check_meta=check_meta
                ),
                tags=(exam_check_tag(check, check_meta=check_meta),),
            )

    def shown_ids(self) -> tuple[str, ...]:
        return tuple(self.tree.get_children())

    def select(self, check_id: str) -> None:
        self.tree.selection_set(check_id)
        self.tree.see(check_id)

    def selected_id(self) -> str | None:
        selection = self.tree.selection()
        return selection[0] if selection else None

    def clear(self) -> None:
        self.tree.delete(*self.tree.get_children())
