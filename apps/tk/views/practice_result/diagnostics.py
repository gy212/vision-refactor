# -*- coding: utf-8 -*-
"""结果页的分析依据折叠区：算法后端、录像分辨率与帧率、关键点比例与时间对应分段的技术诊断文字。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Real
import tkinter as tk
from tkinter import Text, ttk
from typing import Any

from core.media import VIEW_LABELS
from core.reporting import NormalizedReportModel, format_timing_diagnostics

from apps.tk.views.practice_result.style import FONT, STYLE_A, card

COLLAPSED_HEADER_TEXT = "▶ 分析依据与技术诊断（后端 / 分辨率与帧率 / 关键点比例 / 时间对应与分段）"
EXPANDED_HEADER_TEXT = "▼ 收起分析依据与技术诊断"
_PRACTICE_FOOTER = "【注】本系统所有指标均基于几何投影与规则判定，不产生扣分或总成绩，仅供学员动作辅导与教师复核参考。"
_EXAM_FOOTER = "【注】本场考试基于双摄几何测量、规则扣分与/或模板匹配计分；无法判断项（unable）不自动扣分，请结合正侧证据帧由考官复核裁定。"
_UNIT_LEGEND = "【单位说明】报告中“1 倍上身长”指肩到胯的躯干长度。"

_TRACKED_JOINTS: Mapping[int, str] = {
    0: "鼻",
    9: "左口角",
    10: "右口角",
    11: "左肩",
    12: "右肩",
    13: "左肘",
    14: "右肘",
    15: "左腕",
    16: "右腕",
    23: "左髋",
    24: "右髋",
    25: "左膝",
    26: "右膝",
    27: "左踝",
    28: "右踝",
    29: "左跟",
    30: "右跟",
    31: "左脚尖",
    32: "右脚尖",
}
_JOINT_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("上肢", (11, 12, 13, 14, 15, 16)),
    ("躯干", (11, 12, 23, 24)),
    ("下肢", (25, 26, 27, 28, 29, 30, 31, 32)),
)


def _finite_ratio(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return min(max(numeric, 0.0), 1.0)


def _keypoint_summary(observation: Mapping[str, Any]) -> str:
    ratios = observation.get("jointValidRatios")
    if not isinstance(ratios, Sequence) or isinstance(ratios, (str, bytes)):
        return "未记录"
    valid_pairs = {
        idx: val
        for idx in _TRACKED_JOINTS
        if idx < len(ratios) and (val := _finite_ratio(ratios[idx])) is not None
    }
    if not valid_pairs:
        return "未记录"
    overall = sum(valid_pairs.values()) / len(valid_pairs)
    group_parts: list[str] = []
    for title, indices in _JOINT_GROUPS:
        vals = [valid_pairs[idx] for idx in indices if idx in valid_pairs]
        if vals:
            group_parts.append(f"{title} {sum(vals) / len(vals):.0%}")
    low = sorted(
        ((val, _TRACKED_JOINTS[idx]) for idx, val in valid_pairs.items() if val < 0.85),
        key=lambda item: item[0],
    )
    low_note = ""
    if low:
        shown = "、".join(f"{name} {val:.0%}" for val, name in low[:4])
        extra = f" 等{len(low)}项" if len(low) > 4 else ""
        low_note = f"；偏低：{shown}{extra}"
    detail = " · ".join(group_parts)
    if detail:
        return f"核心点均值 {overall:.0%}（{detail}{low_note}）"
    return f"核心点均值 {overall:.0%}{low_note}"


def diagnostics_lines(model: NormalizedReportModel, *, mode: str | None = None) -> list[str]:
    """折叠区里的诊断文字；与折叠标题逐项对齐，按模式输出练习或考试页脚说明。"""
    diag, cap, align = model.diagnostics, model.capture, model.alignment
    lines = [
        f"【算法与后端】模型后端: {model.header.backend_description} | 规则版本: {model.header.rule_version}",
    ]
    for view, lbl in VIEW_LABELS.items():
        raw_cap = cap.get(view)
        raw_obs = diag.get(view)
        capture = raw_cap if isinstance(raw_cap, Mapping) else {}
        observation = raw_obs if isinstance(raw_obs, Mapping) else {}
        width, height, fps = (
            capture.get(key, "未记录") for key in ("width", "height", "sourceFps")
        )
        valid, total = (
            observation.get(key, "未记录") for key in ("bodyValidFrames", "totalFrames")
        )
        obs_reason = str(observation.get("reason") or "").strip()
        reason_suffix = f"；分段说明：{obs_reason}" if obs_reason else ""
        lines.append(
            f"【{lbl}录像】分辨率 {width}×{height}；标称帧率 {fps}；可见肩髋链 {valid}/{total} 帧{reason_suffix}"
        )
        lines.append(f"【{lbl}关键点比例】{_keypoint_summary(observation)}")

    effective_mode = mode or getattr(model, "report_mode", "practice")
    timing_lines = format_timing_diagnostics(diag, align)
    if timing_lines:
        lines.extend(timing_lines)
    elif effective_mode == "exam" and getattr(model, "action_sections", ()):
        section_lines = [
            f"【{sec.action_label}】{line}"
            for sec in model.action_sections
            for line in sec.timing_diagnostics
        ]
        lines.extend(section_lines or ["【时间对应与分段】未记录"])
    else:
        lines.append("【时间对应与分段】未记录")

    footer = _EXAM_FOOTER if effective_mode == "exam" else _PRACTICE_FOOTER
    lines.extend(
        [
            _UNIT_LEGEND,
            "--------------------------------------------------------------------------------",
            footer,
        ]
    )
    return lines


class DiagnosticsAccordion:
    """默认收起；点击标题展开或收起。"""

    def __init__(self, parent: tk.Misc) -> None:
        box = card(parent, padx=10, pady=6)
        box.pack(fill="x", pady=(0, 4))
        header_row = tk.Frame(box, bg=STYLE_A["bg_card"])
        header_row.pack(fill="x")
        self.expanded = False
        self.toggle_btn = tk.Button(
            header_row,
            text=COLLAPSED_HEADER_TEXT,
            font=(FONT, 9),
            bg=STYLE_A["bg_card"],
            fg=STYLE_A["text_secondary"],
            relief="flat",
            anchor="w",
            cursor="hand2",
            command=self.toggle,
        )
        self.toggle_btn.pack(side="left", fill="x", expand=True)
        self.content = tk.Frame(box, bg=STYLE_A["bg_card"])
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)
        self.text = Text(
            self.content,
            height=9,
            wrap="word",
            font=("Consolas", 8),
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_primary"],
            relief="flat",
            bd=1,
        )
        self.text.configure(state="disabled")
        self.scrollbar = ttk.Scrollbar(self.content, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=self.scrollbar.set)
        self.text.bind("<Button-1>", lambda _event: self.text.focus_set())
        self.text.grid(row=0, column=0, sticky="nsew", pady=(6, 0))
        self.scrollbar.grid(row=0, column=1, sticky="ns", pady=(6, 0))

    def _set_text(self, value: str) -> None:
        self.text.configure(state="normal")
        try:
            self.text.delete("1.0", "end")
            if value:
                self.text.insert("1.0", value)
        finally:
            self.text.configure(state="disabled")

    def toggle(self) -> None:
        self.expanded = not self.expanded
        if self.expanded:
            self.toggle_btn.configure(text=EXPANDED_HEADER_TEXT)
            self.content.pack(fill="x", expand=True)
        else:
            self.toggle_btn.configure(text=COLLAPSED_HEADER_TEXT)
            self.content.pack_forget()

    def show(self, model: NormalizedReportModel, *, mode: str | None = None) -> None:
        self._set_text("\n".join(diagnostics_lines(model, mode=mode)))

    def clear(self) -> None:
        self._set_text("")
        if self.expanded:
            self.toggle()
