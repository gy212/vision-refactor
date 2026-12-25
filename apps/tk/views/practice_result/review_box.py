# -*- coding: utf-8 -*-
"""结果页的复核操作区：练习模式支持教师确认/撤销，考试模式按检查项三态动态呈现改判/恢复机判按钮。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import tkinter as tk
from tkinter import StringVar, ttk

from core.reporting import REVIEW_LABELS, NormalizedCheck

from apps.tk.views.practice_result.exam_view_types import (
    EXAM_REVIEW_LABELS,
    ExamCheckViewInfo,
    exam_review_buttons_for_info,
    format_points,
)
from apps.tk.views.practice_result.style import FONT, STYLE_A, card, label

_BUTTON_STYLES: dict[str, dict[str, str]] = {
    "revoke": {"bg": "#DCFCE7", "fg": "#166534"},
    "confirm": {"bg": STYLE_A["accent_blue"], "fg": STYLE_A["bg_card"]},
    "adjudicate_violation": {"bg": "#FEE2E2", "fg": "#B91C1C"},
    "adjudicate_pass": {"bg": "#DCFCE7", "fg": "#166534"},
    "restore": {"bg": STYLE_A["revoked"]["border"], "fg": STYLE_A["text_primary"]},
}


class ReviewBox:
    """复核操作区：默认保持练习布局；考试模式按选中项动态生成复核改判按钮。"""

    def __init__(
        self,
        parent: tk.Misc,
        on_decide: Callable[[str], None],
        *,
        on_zoom: Callable[[], None] | None = None,
    ) -> None:
        bg = STYLE_A["accent_blue_bg"]
        self._bg = bg
        self._mode = "practice"
        self._on_zoom: Callable[[], None] | None = on_zoom
        self.frame = card(parent, bg=bg, border=STYLE_A["accent_blue_border"], padx=8, pady=6)
        self.frame.pack(fill="x", pady=(0, 4))
        self._top_row = tk.Frame(self.frame, bg=bg)
        self._top_row.pack(fill="x")
        self.status_var = StringVar(value="教师复核：未复核")
        label(self._top_row, bold=True, bg=bg, textvariable=self.status_var).pack(side="left")
        self._practice_zoom_btn = self._make_zoom_button(self._top_row)
        self._practice_zoom_btn.pack(side="right")
        self._practice_row = tk.Frame(self.frame, bg=bg)
        self._practice_row.pack(fill="x", pady=(4, 0))
        label(self._practice_row, size=8, bg=bg, text="教师姓名:").pack(side="left")
        self.teacher_entry = ttk.Entry(self._practice_row, width=8)
        self.teacher_entry.pack(side="left", padx=4)
        label(self._practice_row, size=8, bg=bg, text="说明:").pack(side="left")
        self.reason_entry = ttk.Entry(self._practice_row, width=14)
        self.reason_entry.pack(side="left", padx=4, fill="x", expand=True)
        self.confirm_btn = tk.Button(
            self._practice_row,
            text="确认问题",
            font=(FONT, 8),
            bg=STYLE_A["accent_blue"],
            fg=STYLE_A["bg_card"],
            relief="flat",
            padx=6,
            pady=1,
            cursor="hand2",
            command=lambda: on_decide("confirmed"),
        )
        self.confirm_btn.pack(side="left", padx=2)
        self.revoke_btn = tk.Button(
            self._practice_row,
            text="撤销问题",
            font=(FONT, 8),
            bg=STYLE_A["revoked"]["border"],
            fg=STYLE_A["text_primary"],
            relief="flat",
            padx=6,
            pady=1,
            cursor="hand2",
            command=lambda: on_decide("revoked"),
        )
        self.revoke_btn.pack(side="left", padx=2)

        self._exam_box: tk.Frame | None = None
        self._exam_btn_row: tk.Frame | None = None
        self.exam_note_entry: ttk.Entry | None = None
        self.zoom_btn: tk.Button | None = self._practice_zoom_btn
        self.exam_buttons: dict[str, tk.Button] = {}
        self._on_exam_decide: Callable[[str | None], None] | None = None

    def _make_zoom_button(self, parent: tk.Misc) -> tk.Button:
        return tk.Button(
            parent,
            text="放大看图",
            font=(FONT, 8),
            bg=STYLE_A["bg_card"],
            fg=STYLE_A["accent_blue"],
            relief="solid",
            bd=1,
            padx=6,
            pady=1,
            cursor="hand2",
            command=lambda: self._on_zoom() if self._on_zoom is not None else None,
        )

    def set_mode(
        self,
        mode: str,
        *,
        on_exam_decide: Callable[[str | None], None] | None = None,
        on_zoom: Callable[[], None] | None = None,
    ) -> None:
        self._on_exam_decide = on_exam_decide
        if on_zoom is not None:
            self._on_zoom = on_zoom
        if mode == self._mode:
            return
        self._mode = mode
        if mode == "exam":
            self._top_row.pack_forget()
            self._practice_row.pack_forget()
            self._build_exam_box()
            return
        self._destroy_exam_box()
        self._top_row.pack(fill="x")
        self._practice_row.pack(fill="x", pady=(4, 0))
        self.status_var.set("教师复核：未复核")

    def _build_exam_box(self) -> None:
        if self._exam_box is not None:
            return
        bg = self._bg
        box = self._exam_box = tk.Frame(self.frame, bg=bg)
        box.pack(fill="x")

        status_row = tk.Frame(box, bg=bg)
        status_row.pack(fill="x")
        label(status_row, bold=True, bg=bg, textvariable=self.status_var).pack(side="left")
        self.zoom_btn = self._make_zoom_button(status_row)
        self.zoom_btn.pack(side="right")

        note_row = tk.Frame(box, bg=bg)
        note_row.pack(fill="x", pady=(4, 0))
        label(note_row, size=8, bg=bg, text="复核备注:").pack(side="left")
        self.exam_note_entry = ttk.Entry(note_row, width=22)
        self.exam_note_entry.pack(side="left", padx=(4, 0), fill="x", expand=True)

        self._exam_btn_row = tk.Frame(box, bg=bg)
        self._exam_btn_row.pack(fill="x", pady=(6, 0))

    def _destroy_exam_box(self) -> None:
        if self._exam_box is not None:
            self._exam_box.destroy()
            self._exam_box = None
        self._exam_btn_row = None
        self.exam_note_entry = None
        self.zoom_btn = self._practice_zoom_btn
        self.exam_buttons.clear()

    def show(self, check: NormalizedCheck) -> None:
        self.status_var.set(f"教师复核：{REVIEW_LABELS.get(check.review, '未复核')}")

    def show_exam(self, check: NormalizedCheck, info: ExamCheckViewInfo) -> None:
        if self._mode != "exam":
            return
        rev_text = EXAM_REVIEW_LABELS.get(info.review, "未人工复核")
        if info.effective_status == "violation":
            ded = f" · 当前扣 {format_points(info.applied_deduction)} 分"
        elif info.effective_status == "unable":
            ded = " · 待考官复核"
        else:
            ded = " · 不扣分"
        self.status_var.set(f"考官复核：{rev_text}{ded}")
        if self.exam_note_entry is not None:
            own_note = ""
            if check.audit_logs:
                last = check.audit_logs[-1]
                if isinstance(last, Mapping):
                    own_note = str(last.get("reason") or "")
            self.exam_note_entry.delete(0, "end")
            if own_note:
                self.exam_note_entry.insert(0, own_note)
        if self._exam_btn_row is None:
            return
        for child in self._exam_btn_row.winfo_children():
            child.destroy()
        self.exam_buttons.clear()
        for btn_text, verdict, kind in exam_review_buttons_for_info(info):
            palette = _BUTTON_STYLES.get(
                kind, {"bg": STYLE_A["bg_card"], "fg": STYLE_A["text_primary"]}
            )
            btn = tk.Button(
                self._exam_btn_row,
                text=btn_text,
                font=(FONT, 8, "bold" if kind in {"confirm", "adjudicate_violation"} else "normal"),
                bg=palette["bg"],
                fg=palette["fg"],
                relief="flat",
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda v=verdict: self._trigger_exam(v),
            )
            btn.pack(side="left", padx=(0, 6))
            self.exam_buttons[btn_text] = btn

    def _trigger_exam(self, verdict: str | None) -> None:
        if self._on_exam_decide is not None:
            self._on_exam_decide(verdict)

    def clear(self) -> None:
        self.status_var.set("考官复核：未人工复核" if self._mode == "exam" else "教师复核：未复核")
        for btn in self.exam_buttons.values():
            btn.destroy()
        self.exam_buttons.clear()
        if self.exam_note_entry is not None:
            self.exam_note_entry.delete(0, "end")

    def exam_note(self) -> str:
        if self.exam_note_entry is not None:
            return self.exam_note_entry.get().strip()
        return self.reason_entry.get().strip()

    def inputs(self) -> tuple[str, str]:
        """教师姓名（留空为"任课教师"）与说明。"""
        return (
            self.teacher_entry.get().strip() or "任课教师",
            self.reason_entry.get().strip(),
        )
