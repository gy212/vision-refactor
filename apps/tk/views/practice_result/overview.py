# -*- coding: utf-8 -*-
"""结果页的三态概览卡片：练习模式展示三态计数（不打分），考试模式展示成绩指标与违规/通过/待复核计数。"""

from __future__ import annotations

import tkinter as tk
from tkinter import StringVar

from PIL import ImageTk

from core.reporting import STATUS_LABELS, NormalizedReportModel

from apps.tk.views.practice_result.exam_view_types import ExamScoreBanner, format_points
from apps.tk.views.practice_result.style import STYLE_A, card, label

_CARDS = [
    ("candidate", STATUS_LABELS["candidate"]),
    ("not_observed", STATUS_LABELS["not_observed"]),
    ("unable", STATUS_LABELS["unable"]),
]


class OverviewCards:
    """练习模式保持原始三态卡片；考试模式按需切换到分数与规则汇总卡片。"""

    def __init__(self, parent: tk.Misc, icons: dict[str, ImageTk.PhotoImage]) -> None:
        self._icons = icons
        self.frame = tk.Frame(parent, bg=STYLE_A["bg_page"])
        self.frame.pack(fill="x", pady=(0, 8))
        self.count_labels: dict[str, tk.Label] = {}
        self._practice_widgets: list[tk.Misc] = []
        for i in range(len(_CARDS)):
            self.frame.columnconfigure(i, weight=1, uniform="card")
        for col, (status, title) in enumerate(_CARDS):
            self._build_card(col, status, title, icons)
        self.revoked_var = StringVar(value="")
        rev_lbl = label(
            self.frame,
            size=8,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            textvariable=self.revoked_var,
        )
        rev_lbl.grid(row=1, column=0, columnspan=len(_CARDS), sticky="e", pady=(4, 0))
        self._practice_widgets.append(rev_lbl)

        self._exam_box: tk.Frame | None = None
        self.exam_score_labels: dict[str, tk.Label] = {}
        self.exam_count_labels: dict[str, tk.Label] = {}
        self.exam_mode_var: StringVar | None = None
        self.exam_note_var: StringVar | None = None

    def _build_card(
        self, col: int, status: str, title: str, icons: dict[str, ImageTk.PhotoImage]
    ) -> None:
        token = STYLE_A[status]
        box = card(self.frame, bg=token["bg"], border=token["border"], padx=8, pady=6)
        box.grid(row=0, column=col, sticky="ew", padx=3)
        self._practice_widgets.append(box)
        top_row = tk.Frame(box, bg=token["bg"])
        top_row.pack(fill="x")
        if status in icons:
            tk.Label(top_row, image=icons[status], bg=token["bg"]).pack(side="left")
        label(top_row, bg=token["bg"], fg=token["fg"], text=title).pack(side="left", padx=4)
        count = label(box, size=13, bold=True, bg=token["bg"], fg=token["fg"], text="0 项")
        count.pack(anchor="w", pady=(2, 0))
        self.count_labels[status] = count

    def _ensure_practice_mode(self) -> None:
        if self._exam_box is None:
            return
        self._exam_box.destroy()
        self._exam_box = None
        self.exam_score_labels.clear()
        self.exam_count_labels.clear()
        self.exam_mode_var = None
        self.exam_note_var = None
        for i in range(len(_CARDS)):
            self.frame.columnconfigure(i, weight=1, uniform="card")
        for col, widget in enumerate(self._practice_widgets[:-1]):
            widget.grid(row=0, column=col, sticky="ew", padx=3)
        self._practice_widgets[-1].grid(
            row=1, column=0, columnspan=len(_CARDS), sticky="e", pady=(4, 0)
        )

    def _ensure_exam_box(self) -> tk.Frame:
        if self._exam_box is not None:
            return self._exam_box
        for widget in self._practice_widgets:
            widget.grid_remove()
        box = self._exam_box = tk.Frame(self.frame, bg=STYLE_A["bg_page"])
        box.grid(row=0, column=0, columnspan=len(_CARDS), sticky="ew")
        box.columnconfigure(0, weight=1)

        self.exam_mode_var = StringVar(value="")
        label(
            box,
            size=9,
            bold=True,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_primary"],
            textvariable=self.exam_mode_var,
            anchor="w",
        ).pack(fill="x", pady=(0, 4))

        score_row = tk.Frame(box, bg=STYLE_A["bg_page"])
        score_row.pack(fill="x", pady=(0, 6))
        for idx in range(4):
            score_row.columnconfigure(idx, weight=1, uniform="exam_score")
        for idx, (key, title, bg, border, fg) in enumerate(
            (
                (
                    "combined",
                    "综合分",
                    STYLE_A["accent_blue_bg"],
                    STYLE_A["accent_blue_border"],
                    STYLE_A["accent_blue"],
                ),
                (
                    "similarity",
                    "相似度分",
                    STYLE_A["bg_card"],
                    STYLE_A["border"],
                    STYLE_A["text_primary"],
                ),
                (
                    "rule",
                    "规则规范分",
                    STYLE_A["bg_card"],
                    STYLE_A["border"],
                    STYLE_A["text_primary"],
                ),
                (
                    "deduction",
                    "总扣分",
                    STYLE_A["violation"]["bg"],
                    STYLE_A["violation"]["border"],
                    STYLE_A["violation"]["fg"],
                ),
            )
        ):
            metric = card(score_row, bg=bg, border=border, padx=8, pady=6)
            metric.grid(row=0, column=idx, sticky="ew", padx=3)
            label(metric, size=8, bg=bg, fg=STYLE_A["text_secondary"], text=title).pack(anchor="w")
            val_lbl = label(metric, size=13, bold=True, bg=bg, fg=fg, text="-")
            val_lbl.pack(anchor="w", pady=(2, 0))
            self.exam_score_labels[key] = val_lbl

        count_row = tk.Frame(box, bg=STYLE_A["bg_page"])
        count_row.pack(fill="x")
        for idx in range(3):
            count_row.columnconfigure(idx, weight=1, uniform="exam_count")
        for idx, (key, title, icon_key) in enumerate(
            (
                ("violation", STATUS_LABELS["violation"], "candidate"),
                ("pass", STATUS_LABELS["pass"], "not_observed"),
                ("unable", f"待复核（{STATUS_LABELS['unable']}）", "unable"),
            )
        ):
            token = STYLE_A[key]
            cbox = card(count_row, bg=token["bg"], border=token["border"], padx=8, pady=5)
            cbox.grid(row=0, column=idx, sticky="ew", padx=3)
            head = tk.Frame(cbox, bg=token["bg"])
            head.pack(fill="x")
            if icon_key in self._icons:
                tk.Label(head, image=self._icons[icon_key], bg=token["bg"]).pack(side="left")
            label(head, bg=token["bg"], fg=token["fg"], text=title).pack(side="left", padx=4)
            cnt_lbl = label(cbox, size=12, bold=True, bg=token["bg"], fg=token["fg"], text="0 项")
            cnt_lbl.pack(anchor="w", pady=(2, 0))
            self.exam_count_labels[key] = cnt_lbl

        self.exam_note_var = StringVar(value="")
        label(
            box,
            size=8,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            textvariable=self.exam_note_var,
            anchor="e",
        ).pack(fill="x", pady=(4, 0))
        return box

    def show(self, model: NormalizedReportModel) -> None:
        self._ensure_practice_mode()
        counts = model.counts
        self.count_labels["candidate"].configure(text=f"{counts.candidate_count} 项")
        self.count_labels["not_observed"].configure(text=f"{counts.not_observed_count} 项")
        self.count_labels["unable"].configure(text=f"{counts.unable_count} 项")
        self.revoked_var.set(
            f"教师已撤销 {counts.revoked_count} 项（不计入未发现）"
            if counts.revoked_count > 0
            else ""
        )

    def show_exam(self, banner: ExamScoreBanner) -> None:
        self._ensure_exam_box()
        assert self.exam_mode_var is not None and self.exam_note_var is not None
        weight_note = ""
        if banner.scoring_mode == "hybrid":
            weight_note = (
                f"（相似度权重 {banner.similarity_weight * 100:.0f}% · "
                f"规则权重 {banner.rule_weight * 100:.0f}%）"
            )
        self.exam_mode_var.set(f"计分模式：{banner.scoring_mode_label}{weight_note}")
        self.exam_score_labels["combined"].configure(
            text=(
                "暂无法评定"
                if banner.combined_percent is None
                else f"{format_points(float(banner.combined_percent))} 分"
            )
        )
        if banner.similarity_percent is not None:
            sim_text = f"{banner.similarity_percent:.1f}%"
        elif banner.similarity_unavailable:
            sim_text = "不可用"
        else:
            sim_text = "—"
        self.exam_score_labels["similarity"].configure(text=sim_text)
        self.exam_score_labels["rule"].configure(
            text="—" if banner.rule_percent is None else f"{banner.rule_percent:.1f}%"
        )
        self.exam_score_labels["deduction"].configure(
            text=f"-{format_points(banner.total_deduction_points)} 分"
        )
        self.exam_count_labels["violation"].configure(text=f"{banner.violation_count} 项")
        self.exam_count_labels["pass"].configure(text=f"{banner.pass_count} 项")
        review_count = (
            banner.needs_review_count
            if banner.needs_review_count is not None
            else banner.unable_count
        )
        self.exam_count_labels["unable"].configure(text=f"{review_count} 项")
        notes: list[str] = []
        if banner.similarity_unavailable_reason:
            notes.append(f"模板相似度不可用：{banner.similarity_unavailable_reason}")
        elif banner.similarity_note:
            notes.append(banner.similarity_note)
        if banner.needs_review_count > 0:
            notes.append(f"待考官复核 {banner.needs_review_count} 项（暂无法判断项不自动扣分）")
        if banner.revoked_count > 0:
            notes.append(f"已撤销扣分 {banner.revoked_count} 项")
        self.exam_note_var.set(" · ".join(notes))

    def clear(self) -> None:
        self._ensure_practice_mode()
        for count in self.count_labels.values():
            count.configure(text="0 项")
        self.revoked_var.set("")
