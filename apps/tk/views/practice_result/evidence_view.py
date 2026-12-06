# -*- coding: utf-8 -*-
"""结果页右栏的证据区：选中检查项的标题与元数据、正侧两路代表帧（含点击放大看图）、标准依据与分层测量数据。

证据帧经 ``core.reporting.iter_evidence_raw_frames`` 顺序抽帧并由 ``annotate_evidence_frame`` 绘制；
录像按显式路径或片段目录定位，PhotoImage 与高清放大底图均有界缓存 30 张。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
from pathlib import Path
import tkinter as tk
from tkinter import StringVar, Toplevel
from typing import Any

import cv2
from PIL import Image, ImageTk

from core.media import VIEW_LABELS as _VIEW_LABELS, SegmentLayout
from core.reporting import (
    EvidenceSelection,
    NormalizedCheck,
    annotate_evidence_frame,
    evidence_caption,
    iter_evidence_raw_frames,
    parse_nonneg_int,
    select_evidence,
)

from apps.tk.views.practice_result.evidence_formatting import (
    EvidenceDisplayContent,
    build_evidence_display_content,
    format_exam_check_meta,
    format_practice_check_meta,
    pair_view_selections,
)
from apps.tk.views.practice_result.exam_view_types import ExamCheckViewInfo
from apps.tk.views.practice_result.style import FONT, STYLE_A, card, label

logger = logging.getLogger(__name__)

_PHOTO_CACHE_LIMIT = 30
_DETAIL_EXPAND_TEXT = "▶ 展开详细数据与复核日志"
_DETAIL_COLLAPSE_TEXT = "▼ 收起详细数据与复核日志"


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
        content: EvidenceDisplayContent = build_evidence_display_content(check)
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
        self.meta_var.set(format_practice_check_meta(check))
        self._apply_check_display(check)

    def show_exam_check(self, check: NormalizedCheck, info: ExamCheckViewInfo) -> None:
        self.name_var.set(check.name)
        self.meta_var.set(format_exam_check_meta(check, info))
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

    def _cache_key(
        self,
        box: _FrameBox,
        record: dict,
        selected: EvidenceSelection,
        frame_idx: int,
        cache_prefix: str,
    ) -> str:
        prefix = cache_prefix or str(record.get("id") or "exam")
        return f"{prefix}_{box.view}_{frame_idx}_{selected.highlight_joints}"

    def _prefetch_raw_frames(
        self,
        picked: Mapping[str, EvidenceSelection],
        record: dict,
        catalog: Mapping[str, dict],
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
    ) -> dict[tuple[Path, int], Any]:
        by_path: dict[Path, set[int]] = {}
        for view, selected in picked.items():
            box = self.boxes.get(view)
            ev = catalog.get(selected.ref)
            if box is None or ev is None:
                continue
            frame_idx = parse_nonneg_int(ev.get("frame", 0))
            if frame_idx is None:
                continue
            cache_key = self._cache_key(box, record, selected, frame_idx, cache_prefix)
            if cache_key in self._photo_cache:
                continue
            video_path = self._resolve_video_path(record, box.view, video_dir, video_paths)
            if video_path is not None:
                by_path.setdefault(video_path, set()).add(frame_idx)
        raw_frames: dict[tuple[Path, int], Any] = {}
        for video_path, indices in by_path.items():
            for pos, raw_bgr in iter_evidence_raw_frames(video_path, sorted(indices)):
                raw_frames[(video_path, pos)] = raw_bgr
        return raw_frames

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
        """使用报告层共同选择的本项代表画面，优先同次同阶段正侧配对，不跨次或跨项拼凑。"""
        self.reset_frames()
        selections = select_evidence(check, catalog)
        picked, view_counts = pair_view_selections(selections, catalog, tuple(self.boxes))
        is_self = isinstance(self, EvidenceView)
        prefetched = (
            self._prefetch_raw_frames(
                picked,
                record,
                catalog,
                video_dir,
                video_paths=video_paths,
                cache_prefix=cache_prefix,
            )
            if is_self
            else None
        )
        for view, box in self.boxes.items():
            selected = picked.get(view)
            ev = catalog.get(selected.ref) if selected is not None else None
            if selected is None or ev is None:
                extra = view_counts.get(view, 0)
                if extra > 0:
                    box.title_var.set(
                        f"{box.view_label}视角（本次未关联，其余{extra}张代表画面见导出报告）"
                    )
                    box.show_text(f"本次无{box.view_label}有效证据帧")
                else:
                    box.title_var.set(f"{box.view_label}视角（未关联证据帧）")
                    box.show_text(f"该项无{box.view_label}有效证据帧")
                continue
            if is_self:
                self._show_evidence(
                    box,
                    record,
                    selected,
                    ev,
                    video_dir,
                    video_paths=video_paths,
                    cache_prefix=cache_prefix,
                    prefetched_raw=prefetched,
                )
            elif video_paths is not None or cache_prefix:
                self._show_evidence(
                    box,
                    record,
                    selected,
                    ev,
                    video_dir,
                    video_paths=video_paths,
                    cache_prefix=cache_prefix,
                )
            else:
                self._show_evidence(box, record, selected, ev, video_dir)
            extra = view_counts.get(view, 0) - 1
            if extra > 0:
                box.title_var.set(box.title_var.get() + f"（其余{extra}张代表画面见导出报告）")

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
        prefetched_raw: Mapping[tuple[Path, int], Any] | None = None,
    ) -> None:
        frame_idx = parse_nonneg_int(ev.get("frame", 0))
        caption = evidence_caption(selected, ev)
        box.title_var.set(caption)
        if frame_idx is None:
            box.show_text("原视频不可用或无法解码")
            return
        cache_key = self._cache_key(box, record, selected, frame_idx, cache_prefix)
        if cache_key in self._photo_cache:
            box.show_photo(self._photo_cache[cache_key])
            if cache_key in self._raw_cache:
                self._active_zoom[box.view] = (caption, self._raw_cache[cache_key])
            return
        video_path = self._resolve_video_path(record, box.view, video_dir, video_paths)
        if video_path is None:
            box.show_text("原视频不可用")
            return
        if prefetched_raw is not None:
            raw_bgr = prefetched_raw.get((video_path, frame_idx))
        else:
            raw_bgr = next(
                (bgr for _pos, bgr in iter_evidence_raw_frames(video_path, [frame_idx])),
                None,
            )
        if raw_bgr is None:
            box.show_text("原视频不可用或无法解码")
            return
        frame_bgr = annotate_evidence_frame(
            raw_bgr,
            landmarks=ev.get("landmarks"),
            valid_mask=ev.get("validMask"),
            highlight_joints=set(selected.highlight_joints) if selected.highlight_joints else None,
        )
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
