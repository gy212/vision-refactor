# -*- coding: utf-8 -*-
"""结果页的动作阶段导航栏：按报告的相位时间线动态生成"全部"与各阶段按钮，有疑似问题的阶段带星标。"""

from __future__ import annotations

from collections.abc import Callable
import tkinter as tk

from core.reporting import PhaseTimelineItem

from apps.tk.views.practice_result.style import FONT, STYLE_A, label, toggle_colors
from apps.tk.views.practice_result.wrap_flow import WrapFlow


def phase_filter_key(phase: PhaseTimelineItem) -> str:
    """生成阶段按钮的筛选键：整段动作按具体 ``segment`` 筛选，起止站姿等单阶段按 ``phase`` 筛选。"""
    return phase.segment if phase.phase == "segment" else phase.phase


class PhaseBar:
    """点击阶段按钮时调用 ``on_select(phase)``；``None`` 表示全部阶段。"""

    def __init__(self, parent: tk.Misc, on_select: Callable[[str | None], None]) -> None:
        self._on_select = on_select
        self.frame = tk.Frame(parent, bg=STYLE_A["bg_page"])
        self.frame.pack(fill="x", pady=(0, 8))
        label(
            self.frame,
            bold=True,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            text="动作阶段：",
        ).pack(side="left", anchor="n", pady=(2, 0))
        self.flow = WrapFlow(self.frame, bg=STYLE_A["bg_page"], gap_x=4, gap_y=4)
        self.buttons_frame = self.flow.frame
        self.buttons_frame.pack(side="left", fill="x", expand=True)

    def _button(self, text: str, active: bool, phase: str | None) -> None:
        btn = tk.Button(
            self.buttons_frame,
            text=text,
            font=(FONT, 8),
            relief="solid",
            bd=1,
            padx=6,
            pady=1,
            cursor="hand2",
            command=lambda: self._on_select(phase),
            **toggle_colors(active),
        )
        self.flow.add(btn)

    def render(
        self, phases: list[PhaseTimelineItem], total_checks: int, selected: str | None
    ) -> None:
        """重建按钮：当前选中的阶段或动作段高亮。"""
        self.clear()
        self._button(f"全部 ({total_checks})", selected is None, None)
        for phase in phases:
            star = " ★" if phase.candidate_count > 0 else ""
            key = phase_filter_key(phase)
            self._button(f"{phase.title}{star}", selected == key, key)
        self.flow.relayout()

    def clear(self) -> None:
        self.flow.clear()
