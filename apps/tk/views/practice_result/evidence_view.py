# -*- coding: utf-8 -*-
"""结果页右栏的证据区：选中检查项的标题与元数据、正侧两路代表帧（含点击放大看图）、标准依据与分层测量数据。

证据帧经 ``core.reporting.extract_evidence_frame`` 截取；录像按显式路径或片段目录定位，
PhotoImage 与高清放大底图均有界缓存 30 张。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
from pathlib import Path
import tkinter as tk
from tkinter import StringVar, Toplevel
from typing import Any

import cv2
from PIL import Image, ImageTk

from core.media import VIEW_LABELS as _VIEW_LABELS, SegmentLayout
from core.reporting import (
    CheckMeasurementView,
    EvidenceSelection,
    NormalizedCheck,
    build_check_measurement_view,
    evidence_caption,
    extract_evidence_frame,
    select_evidence,
)

from apps.tk.views.practice_result.exam_view_types import (
    EXAM_REVIEW_LABELS,
    ExamCheckViewInfo,
    format_points,
)
from apps.tk.views.practice_result.style import FONT, STYLE_A, card, label

logger = logging.getLogger(__name__)

_PHOTO_CACHE_LIMIT = 30
_DETAIL_EXPAND_TEXT = "▶ 展开详细数据与复核日志"
_DETAIL_COLLAPSE_TEXT = "▼ 收起详细数据与复核日志"
_UNIT_LEGEND = "注：报告中“1 倍上身长”指肩到胯的躯干长度。"
_STATUS_TEXT = {
    "violation": "违规扣分",
    "pass": "通过",
    "unable": "暂无法判断",
}


@dataclass(frozen=True)
class EvidenceDisplayContent:
    """右栏证据区文字的分层视图模型（标准、依据、必要测量、按需详细与复核日志）。"""

    standard_text: str
    reason_text: str
    essential_text: str
    detail_text: str
    unit_note: str
    has_details: bool


def resolve_check_measurement_view(check: NormalizedCheck) -> CheckMeasurementView:
    """优先复用单条检查项已生成的三层视图；缺少预建视图或含合并项时委托共享构建器。"""
    if (
        not check.members
        and not (check.measurements or check.fusion or check.audit_logs)
        and (check.essential_lines or check.detail_lines or check.audit_lines)
    ):
        return CheckMeasurementView(
            essential_lines=check.essential_lines,
            detail_lines=check.detail_lines,
            audit_lines=check.audit_lines,
        )
    return build_check_measurement_view(check)


def build_evidence_display_content(check: NormalizedCheck) -> EvidenceDisplayContent:
    """将检查项规整为标准、依据、默认可见必要测量与折叠区详细/复核文本。"""
    standard = str(check.standard or "").strip() or "未提供"
    source = str(check.source or "").strip()
    source_suffix = f"（出处：{source}）" if source else ""
    standard_text = f"动作标准：{standard}{source_suffix}"
    reason_text = f"判定依据：{str(check.reason or '').strip() or '未记录'}"

    mview = resolve_check_measurement_view(check)
    essential_text = (
        "必要测量数据：\n" + "\n".join(f"  {line}" for line in mview.essential_lines)
        if mview.essential_lines
        else ""
    )
    detail_blocks: list[str] = []
    if mview.detail_lines:
        detail_blocks.append("详细数据：\n" + "\n".join(f"  {line}" for line in mview.detail_lines))
    if mview.audit_lines:
        detail_blocks.append("复核记录：\n" + "\n".join(f"  {line}" for line in mview.audit_lines))
    detail_text = "\n".join(detail_blocks)
    combined = "\n".join((standard_text, reason_text, essential_text, detail_text))
    unit_note = _UNIT_LEGEND if "倍上身长" in combined else ""
    return EvidenceDisplayContent(
        standard_text=standard_text,
        reason_text=reason_text,
        essential_text=essential_text,
        detail_text=detail_text,
        unit_note=unit_note,
        has_details=bool(detail_text),
    )


class _FrameBox:
    """一路视角的证据帧：标题与画面。"""

    def __init__(
        self,
        parent: tk.Misc,
        view: str,
        column: int,
        on_zoom: Callable[[str], None] | None = None,
    ) -> None:
        self.view = view
        self.view_label = _VIEW_LABELS[view]
        self.box = card(parent, bg=STYLE_A["bg_page"], padx=4, pady=4)
        self.box.grid(row=0, column=column, sticky="nsew", padx=(0, 3) if column == 0 else (3, 0))
        self.title_var = StringVar(value=f"{self.view_label}视角")
        label(self.box, size=8, bold=True, bg=STYLE_A["bg_page"], textvariable=self.title_var).pack(
            anchor="w"
        )
        self.image_label = label(
            self.box,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            text=f"暂无{self.view_label}画面",
            width=28,
            height=9,
        )
        self.image_label.pack(fill="both", expand=True, pady=2)
        if on_zoom is not None:
            self.image_label.bind("<Button-1>", lambda _event, v=view: on_zoom(v))
        self.photo: ImageTk.PhotoImage | None = None  # 正在显示的画面，保持引用以免被回收

    def reset(self) -> None:
        self.photo = None
        self.image_label.configure(image="", text=f"暂无{self.view_label}画面")
        self.title_var.set(f"{self.view_label}视角")

    def show_text(self, text: str) -> None:
        self.photo = None
        self.image_label.configure(image="", text=text)

    def show_photo(self, photo: ImageTk.PhotoImage) -> None:
        self.photo = photo
        self.image_label.configure(image=photo, text="")


class EvidenceView:
    """右栏卡片；复核操作区由调用方放进 ``frame`` 的下方。"""

    def __init__(self, parent: tk.Misc) -> None:
        self.frame = card(parent)
        self.frame.rowconfigure(2, weight=1)
        self.frame.columnconfigure(0, weight=1)
        self.name_var = StringVar(value="请从左侧选择检查项目查看依据")
        label(
            self.frame, size=11, bold=True, textvariable=self.name_var, anchor="w", justify="left"
        ).pack(fill="x")
        self.meta_var = StringVar(value="")
        label(
            self.frame,
            size=8,
            fg=STYLE_A["text_secondary"],
            textvariable=self.meta_var,
            anchor="w",
            justify="left",
        ).pack(fill="x", pady=(2, 6))
        frames = tk.Frame(self.frame, bg=STYLE_A["bg_card"])
        frames.pack(fill="x", pady=(0, 6))
        frames.columnconfigure(0, weight=1)
        frames.columnconfigure(1, weight=1)
        self.boxes = {
            "front": _FrameBox(frames, "front", 0, self.zoom_view),
            "side": _FrameBox(frames, "side", 1, self.zoom_view),
        }
        basis = tk.Frame(self.frame, bg=STYLE_A["bg_card"])
        basis.pack(fill="x", pady=(0, 6))
        self._build_basis_section(basis)
        self._photo_cache: dict[str, ImageTk.PhotoImage] = {}
        self._raw_cache: dict[str, Any] = {}
        self._active_zoom: dict[str, tuple[str, Any]] = {}
        self._zoom_windows: list[Any] = []

    def _build_basis_section(self, basis: tk.Frame) -> None:
        self.standard_var = StringVar(value="动作标准：-")
        label(
            basis, textvariable=self.standard_var, anchor="w", justify="left", wraplength=480
        ).pack(fill="x")
        self.reason_var = StringVar(value="判定依据：-")
        label(
            basis,
            fg=STYLE_A["text_secondary"],
            textvariable=self.reason_var,
            anchor="w",
            justify="left",
            wraplength=480,
        ).pack(fill="x", pady=(2, 0))

        essential_slot = tk.Frame(basis, bg=STYLE_A["bg_card"])
        essential_slot.pack(fill="x")
        self.essential_var = StringVar(value="")
        self.essential_label = label(
            essential_slot,
            textvariable=self.essential_var,
            anchor="w",
            justify="left",
            wraplength=480,
        )

        unit_slot = tk.Frame(basis, bg=STYLE_A["bg_card"])
        unit_slot.pack(fill="x")
        self.unit_note_var = StringVar(value="")
        self.unit_note_label = label(
            unit_slot,
            size=8,
            fg=STYLE_A["text_secondary"],
            textvariable=self.unit_note_var,
            anchor="w",
            justify="left",
            wraplength=480,
        )

        detail_host = tk.Frame(basis, bg=STYLE_A["bg_card"])
        detail_host.pack(fill="x", pady=(4, 0))
        btn_slot = tk.Frame(detail_host, bg=STYLE_A["bg_card"])
        btn_slot.pack(fill="x")
        self.detail_expanded = False
        self.detail_toggle_btn = tk.Button(
            btn_slot,
            text=_DETAIL_EXPAND_TEXT,
            font=(FONT, 8),
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["accent_blue"],
            relief="flat",
            bd=1,
            padx=6,
            pady=2,
            anchor="w",
            cursor="hand2",
            command=self.toggle_details,
        )
        self.detail_box = tk.Frame(detail_host, bg=STYLE_A["bg_page"], padx=6, pady=4)
        self.detail_var = StringVar(value="")
        self.detail_label = label(
            self.detail_box,
            size=8,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            textvariable=self.detail_var,
            anchor="w",
            justify="left",
            wraplength=468,
        )
        self.detail_label.pack(fill="x")

    @property
    def photo_count(self) -> int:
        return len(self._photo_cache)

    def has_zoomable_frames(self) -> bool:
        return bool(self._active_zoom)

    def _collapse_details(self) -> None:
        self.detail_expanded = False
        self.detail_toggle_btn.configure(text=_DETAIL_EXPAND_TEXT)
        self.detail_box.pack_forget()

    def toggle_details(self) -> None:
        """展开或收起当前检查项的详细测量数据与复核日志。"""
        if not self.detail_var.get():
            self._collapse_details()
            return
        if self.detail_expanded:
            self._collapse_details()
            return
        self.detail_expanded = True
        self.detail_toggle_btn.configure(text=_DETAIL_COLLAPSE_TEXT)
        self.detail_box.pack(fill="x", pady=(4, 0))

    def _apply_check_display(self, check: NormalizedCheck) -> None:
        content = build_evidence_display_content(check)
        self.standard_var.set(content.standard_text)
        self.reason_var.set(content.reason_text)
        self._collapse_details()
        self.essential_var.set(content.essential_text)
        if content.essential_text:
            self.essential_label.pack(fill="x", pady=(4, 0))
        else:
            self.essential_label.pack_forget()
        self.unit_note_var.set(content.unit_note)
        if content.unit_note:
            self.unit_note_label.pack(fill="x", pady=(2, 0))
        else:
            self.unit_note_label.pack_forget()
        self.detail_var.set(content.detail_text)
        if content.has_details:
            self.detail_toggle_btn.pack(anchor="w")
        else:
            self.detail_toggle_btn.pack_forget()

    def show_check(self, check: NormalizedCheck) -> None:
        self.name_var.set(check.name)
        rev_tag = f"【{check.review_display}】" if check.review_display else ""
        self.meta_var.set(
            f"阶段：{check.segment_label} / {check.phase_label} · 部位：{check.body_part} · 状态：{check.status_display} {rev_tag}"
        )
        self._apply_check_display(check)

    def show_exam_check(self, check: NormalizedCheck, info: ExamCheckViewInfo) -> None:
        self.name_var.set(check.name)
        action_part = f"动作：{info.action_label} · " if info.action_label else ""
        status_text = _STATUS_TEXT.get(info.effective_status, check.status_display)
        if info.effective_status == "violation":
            ded_text = f"（扣 {format_points(info.applied_deduction)} 分）"
        elif info.effective_status == "unable":
            ded_text = "（待复核·不扣分）"
        else:
            ded_text = ""
        rev_label = EXAM_REVIEW_LABELS.get(info.review, "")
        rev_tag = f"【{rev_label}】" if rev_label else ""
        self.meta_var.set(
            f"{action_part}阶段：{check.segment_label} / {check.phase_label} · "
            f"部位：{check.body_part} · 状态：{status_text}{ded_text} {rev_tag}"
        )
        self._apply_check_display(check)

    def show_empty(self, message: str) -> None:
        """没有可显示的检查项时的占位文字。"""
        self.reset_frames()
        self.name_var.set(message)
        self.meta_var.set("")
        self.standard_var.set("动作标准：-")
        self.reason_var.set("判定依据：-")
        self.essential_var.set("")
        self.essential_label.pack_forget()
        self.unit_note_var.set("")
        self.unit_note_label.pack_forget()
        self.detail_var.set("")
        self._collapse_details()
        self.detail_toggle_btn.pack_forget()

    def reset_frames(self) -> None:
        self._active_zoom.clear()
        for box in self.boxes.values():
            box.reset()

    def clear(self) -> None:
        self._photo_cache.clear()
        self._raw_cache.clear()
        self._active_zoom.clear()
        self._close_zoom_windows()
        self.show_empty("请从左侧选择检查项目查看依据")

    def _close_zoom_windows(self) -> None:
        for win in list(self._zoom_windows):
            try:
                if win.winfo_exists():
                    win.destroy()
            except Exception:
                logger.debug("关闭放大看图窗口失败", exc_info=True)
        self._zoom_windows.clear()

    def zoom_view(self, view: str | None = None) -> Any:
        """放大显示当前检查项的指定视角证据帧（或任一可用视角）。"""
        chosen_view = view if view in self._active_zoom else next(iter(self._active_zoom), None)
        if chosen_view is None:
            return None
        title, frame_bgr = self._active_zoom[chosen_view]
        win = Toplevel(self.frame)
        win.title(f"证据帧放大查看 · {title}")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.thumbnail((900, 650), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_img, master=win)
        lbl = tk.Label(win, image=photo, bg="#111827")
        lbl.pack(fill="both", expand=True)
        # 在窗口实例属性上保留引用以免 PhotoImage 被 GC 回收
        self._zoom_windows.append(win)
        setattr(win, "zoom_photo", photo)
        return win

    def load_frames(
        self,
        record: dict,
        check: NormalizedCheck,
        catalog: dict[str, dict],
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
    ) -> None:
        """使用报告层共同选择的本项代表画面，不借用其他检查的证据。"""
        self.reset_frames()
        for view, box in self.boxes.items():
            selections = select_evidence(check, catalog, view=view)
            selected = selections[0] if selections else None
            ev = catalog.get(selected.ref) if selected is not None else None
            if ev is None:
                box.title_var.set(f"{box.view_label}视角（未关联证据帧）")
                box.show_text(f"该项无{box.view_label}有效证据帧")
                continue
            self._show_evidence(
                box,
                record,
                selected,
                ev,
                video_dir,
                video_paths=video_paths,
                cache_prefix=cache_prefix,
            )
            if len(selections) > 1:
                box.title_var.set(
                    box.title_var.get() + f"（其余{len(selections) - 1}张代表画面见导出报告）"
                )

    def _resolve_video_path(
        self,
        record: dict,
        view: str,
        video_dir: Path | None,
        video_paths: Mapping[str, Path | str] | None,
    ) -> Path | None:
        if video_paths and view in video_paths and video_paths[view]:
            candidate = Path(video_paths[view])
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        if video_dir is None:
            return None
        explicit = record.get("videos", {}).get(view)
        if explicit:
            return SegmentLayout.child(video_dir, explicit)
        for fallback in (f"{view}_exam.mp4", f"{view}.mp4", f"{view}.avi"):
            resolved = SegmentLayout.child(video_dir, fallback)
            if resolved is not None:
                return resolved
        return None

    def _show_evidence(
        self,
        box: _FrameBox,
        record: dict,
        selected: EvidenceSelection,
        ev: dict,
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
    ) -> None:
        frame_idx = ev.get("frame", 0)
        caption = evidence_caption(selected, ev)
        box.title_var.set(caption)
        prefix = cache_prefix or str(record.get("id") or "exam")
        cache_key = f"{prefix}_{box.view}_{frame_idx}_{selected.highlight_joints}"
        if cache_key in self._photo_cache:
            box.show_photo(self._photo_cache[cache_key])
            if cache_key in self._raw_cache:
                self._active_zoom[box.view] = (caption, self._raw_cache[cache_key])
            return
        video_path = self._resolve_video_path(record, box.view, video_dir, video_paths)
        if video_path is None:
            box.show_text("原视频不可用")
            return
        frame_bgr = extract_evidence_frame(
            video_path,
            frame_idx,
            landmarks=ev.get("landmarks"),
            valid_mask=ev.get("validMask"),
            highlight_joints=set(selected.highlight_joints),
        )
        if frame_bgr is None:
            box.show_text("原视频不可用或无法解码")
            return
        try:
            pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            pil_img.thumbnail((320, 240))
            photo = ImageTk.PhotoImage(pil_img, master=self.frame)
            if len(self._photo_cache) >= _PHOTO_CACHE_LIMIT:
                oldest = next(iter(self._photo_cache))
                del self._photo_cache[oldest]
                self._raw_cache.pop(oldest, None)
            self._photo_cache[cache_key] = photo
            self._raw_cache[cache_key] = frame_bgr
            self._active_zoom[box.view] = (caption, frame_bgr)
            box.show_photo(photo)
        except Exception as exc:
            logger.debug("Failed to render photo for %s: %s", box.view, exc)
            box.show_text("画面渲染错误")
