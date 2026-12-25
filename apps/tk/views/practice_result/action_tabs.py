# -*- coding: utf-8 -*-
"""考试多动作切换条：当考试包含多个动作时，切换动作标签过滤下方检查列表并展示当前动作子分。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import tkinter as tk
from tkinter import StringVar

from apps.tk.views.practice_result.exam_view_types import ExamActionTab, format_points
from apps.tk.views.practice_result.responsive import bind_wraplength
from apps.tk.views.practice_result.style import FONT, STYLE_A, card, label, toggle_colors
from apps.tk.views.practice_result.wrap_flow import WrapFlow


def format_tab_button_text(tab: ExamActionTab) -> str:
    """生成动作切换按钮文本，附带分数或动作名。"""
    if tab.action == "all" or tab.final_percent is None:
        return tab.action_label
    return f"{tab.action_label}（{tab.final_percent:.1f}分）"


def format_tab_summary_text(tab: ExamActionTab) -> str:
    """生成当前选中动作标签页的子分与扣分明细摘要。"""
    parts: list[str] = [f"当前筛选：{tab.action_label}"]
    if tab.final_percent is not None:
        parts.append(f"综合 {tab.final_percent:.1f}分")
    if tab.similarity_percent is not None:
        parts.append(f"相似度 {tab.similarity_percent:.1f}%")
    if tab.rule_percent is not None:
        parts.append(f"规则分 {tab.rule_percent:.1f}%")
    parts.append(f"扣分 -{format_points(tab.total_deduction_points)}分")
    parts.append(f"违规 {tab.violation_count} · 通过 {tab.pass_count} · 待复核 {tab.unable_count}")
    return " · ".join(parts)


class ActionTabBar:
    """多动作切换栏（仅在考试含 2 个及以上动作时创建并插入在阶段栏上方）。"""

    def __init__(
        self,
        parent: tk.Misc,
        on_select: Callable[[str], None],
        *,
        before: tk.Misc | None = None,
    ) -> None:
        self._on_select = on_select
        self.frame = card(parent, padx=10, pady=6)
        pack_kw: dict[str, object] = {"fill": "x", "pady": (0, 8)}
        if before is not None:
            pack_kw["before"] = before
        self.frame.pack(**pack_kw)

        top_row = tk.Frame(self.frame, bg=STYLE_A["bg_card"])
        top_row.pack(fill="x")
        label(
            top_row,
            bold=True,
            bg=STYLE_A["bg_card"],
            fg=STYLE_A["text_secondary"],
            text="考试动作：",
        ).pack(side="left", anchor="n", pady=(2, 0))
        self.flow = WrapFlow(top_row, bg=STYLE_A["bg_card"], gap_x=4, gap_y=4)
        self.buttons_frame = self.flow.frame
        self.buttons_frame.pack(side="left", fill="x", expand=True)
        self.buttons: dict[str, tk.Button] = {}
        self.subscore_var = StringVar(value="")
        self.subscore_label = label(
            self.frame,
            size=8,
            bg=STYLE_A["bg_card"],
            fg=STYLE_A["text_secondary"],
            textvariable=self.subscore_var,
            anchor="w",
            justify="left",
            wraplength=520,
        )
        self.subscore_label.pack(fill="x", pady=(4, 0))
        bind_wraplength(self.frame, (self.subscore_label,), padding=24)

    def render(self, tabs: Sequence[ExamActionTab], selected_action: str) -> None:
        self.flow.clear()
        self.buttons.clear()
        selected_tab: ExamActionTab | None = None
        for tab in tabs:
            active = tab.action == selected_action
            if active:
                selected_tab = tab
            btn = tk.Button(
                self.buttons_frame,
                text=format_tab_button_text(tab),
                font=(FONT, 8, "bold") if active else (FONT, 8),
                relief="solid",
                bd=1,
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda act=tab.action: self._on_select(act),
                **toggle_colors(active),
            )
            self.flow.add(btn)
            self.buttons[tab.action] = btn
        self.flow.relayout()
        if selected_tab is None and tabs:
            selected_tab = tabs[0]
        self.subscore_var.set(
            format_tab_summary_text(selected_tab) if selected_tab is not None else ""
        )

    def destroy(self) -> None:
        self.buttons.clear()
        self.frame.destroy()
