# -*- coding: utf-8 -*-
"""结果页右栏的证据区：选中检查项的标题与元数据、正侧两路代表帧（含点击放大看图）、标准依据与分层测量数据。

证据原帧经 ``core.reporting.EvidenceFramePrefetcher`` 按记录、视频身份与帧号复用并受字节预算约束；
当前项优先立即解码显示，其余可见候选在后台仅预读只读原帧，``PhotoImage`` 绘制与放大严格在 Tk 主线程执行。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import logging
from pathlib import Path
import tkinter as tk
from tkinter import StringVar, Toplevel
from typing import Any

import cv2
from PIL import Image, ImageTk

from core.media import VIEW_LABELS as _VIEW_LABELS
from core.reporting import (
    DEFAULT_RAW_FRAME_BUDGET_BYTES,
    EvidenceFramePrefetcher,
    EvidenceSelection,
    NormalizedCheck,
    RawFrameKey,
    annotate_evidence_frame,
    evidence_caption,
    parse_nonneg_int,
    resolve_record_identity,
    select_evidence,
)

from apps.tk.views.practice_result.evidence_formatting import (
    EvidenceDisplayContent,
    EvidenceZoomTarget,
    PhotoCacheKey,
    build_evidence_display_content,
    build_photo_cache_key,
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

    def __init__(
        self,
        parent: tk.Misc,
        *,
        raw_cache_budget_bytes: int = DEFAULT_RAW_FRAME_BUDGET_BYTES,
    ) -> None:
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
        self._photo_cache: OrderedDict[PhotoCacheKey, ImageTk.PhotoImage] = OrderedDict()
        self._prefetcher = EvidenceFramePrefetcher(max_bytes=raw_cache_budget_bytes)
        self._active_zoom: dict[str, EvidenceZoomTarget] = {}
        self._zoom_windows: list[Any] = []
        self.frame.bind("<Destroy>", self._on_destroy)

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

    @property
    def raw_cache_bytes(self) -> int:
        return self._prefetcher.cache_bytes

    @property
    def raw_cache_budget_bytes(self) -> int:
        return self._prefetcher.max_bytes

    @property
    def cached_raw_frame_count(self) -> int:
        return self._prefetcher.cached_frame_count

    def has_zoomable_frames(self) -> bool:
        return bool(self._active_zoom)

    def wait_prefetch_idle(self, timeout: float = 10.0) -> bool:
        """等待后台原帧预取结束（供测试与基准观测）。"""
        return self._prefetcher.wait_idle(timeout=timeout)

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
        self._prefetcher.reset()
        self._photo_cache.clear()
        self._active_zoom.clear()
        self._close_zoom_windows()
        self.show_empty("请从左侧选择检查项目查看依据")

    def close(self) -> None:
        """关闭窗口时取消并回收后台预取线程，释放全部原帧与成图缓存。"""
        self._prefetcher.close()
        self._photo_cache.clear()
        self._active_zoom.clear()
        self._close_zoom_windows()

    def _on_destroy(self, event: Any = None) -> None:
        if event is None or getattr(event, "widget", self.frame) is self.frame:
            self.close()

    def _close_zoom_windows(self) -> None:
        for win in list(self._zoom_windows):
            try:
                if win.winfo_exists():
                    win.destroy()
            except Exception:
                logger.debug("关闭放大看图窗口失败", exc_info=True)
        self._zoom_windows.clear()

    def zoom_view(self, view: str | None = None) -> Any:
        """放大显示当前检查项的指定视角证据帧（或任一可用视角），复绘隔离只读原帧。"""
        chosen_view = view if view in self._active_zoom else next(iter(self._active_zoom), None)
        if chosen_view is None:
            return None
        target = self._active_zoom[chosen_view]
        frame_bgr = target.fallback_bgr
        if frame_bgr is None:
            raw_bgr = self._prefetcher.get_raw_for_zoom(target.video_path, target.raw_key)
            if raw_bgr is None:
                return None
            frame_bgr = annotate_evidence_frame(
                raw_bgr,
                landmarks=target.landmarks,
                valid_mask=target.valid_mask,
                highlight_joints=set(target.highlight_joints) if target.highlight_joints else None,
            )
        win = Toplevel(self.frame)
        win.title(f"证据帧放大查看 · {target.caption}")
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

    def prefetch_checks(
        self,
        record: Mapping[str, Any],
        checks: Sequence[NormalizedCheck],
        catalog: Mapping[str, Mapping[str, Any]],
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
        current_check_id: str | None = None,
    ) -> bool:
        """在当前项显示后，后台按每路至多一趟（超预算自动分批）预读其余可见检查项原帧。"""
        views = tuple(self.boxes)
        return self._prefetcher.schedule_checks(
            record,
            checks,
            catalog,
            video_dir,
            views=views,
            select_views=lambda chk, cat: pair_view_selections(
                select_evidence(chk, cat), cat, views
            )[0],
            video_paths=video_paths,
            cache_prefix=cache_prefix,
            current_check_id=current_check_id,
        )

    def _resolve_current_targets(
        self,
        picked: Mapping[str, EvidenceSelection],
        record: dict,
        catalog: Mapping[str, dict],
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None,
        cache_prefix: str,
    ) -> tuple[dict[str, tuple[Path, RawFrameKey]], dict[str, tuple[Path, RawFrameKey]]]:
        resolved: dict[str, tuple[Path, RawFrameKey]] = {}
        uncached: dict[str, tuple[Path, RawFrameKey]] = {}
        for view, selected in picked.items():
            box = self.boxes.get(view)
            ev = catalog.get(selected.ref)
            frame_idx = parse_nonneg_int(ev.get("frame", 0)) if ev is not None else None
            if box is None or frame_idx is None:
                continue
            video_path, raw_key = self._prefetcher.resolve_target(
                record,
                box.view,
                frame_idx,
                video_dir,
                video_paths=video_paths,
                cache_prefix=cache_prefix,
            )
            if video_path is None or raw_key is None:
                continue
            resolved[view] = (video_path, raw_key)
            if build_photo_cache_key(box.view, raw_key, selected) not in self._photo_cache:
                uncached[view] = (video_path, raw_key)
        return resolved, uncached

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
        resolved_targets: dict[str, tuple[Path, RawFrameKey]] = {}
        current_raw: dict[str, Any] = {}
        had_demand_decode = False
        if is_self:
            resolved_targets, uncached = self._resolve_current_targets(
                picked,
                record,
                catalog,
                video_dir,
                video_paths=video_paths,
                cache_prefix=cache_prefix,
            )
            record_identity = resolve_record_identity(record, cache_prefix)
            if uncached:
                current_raw, had_demand_decode = self._prefetcher.load_current_frames(
                    uncached, record_identity=record_identity
                )
            elif resolved_targets:
                self._prefetcher.ensure_session(record_identity, resolved_targets)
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
                    resolved_target=resolved_targets.get(view),
                    prefetched_raw=current_raw.get(view),
                    has_prefetched_raw=view in current_raw,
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
        if is_self and had_demand_decode:
            self._prefetcher.maybe_continue_chunk(current_check_id=check.id)

    def _record_zoom_target(
        self,
        view: str,
        caption: str,
        video_path: Path,
        raw_key: RawFrameKey,
        ev: Mapping[str, Any],
        selected: EvidenceSelection,
        fallback_bgr: Any = None,
    ) -> None:
        self._active_zoom[view] = EvidenceZoomTarget(
            caption=caption,
            video_path=video_path,
            raw_key=raw_key,
            landmarks=ev.get("landmarks"),
            valid_mask=ev.get("validMask"),
            highlight_joints=selected.highlight_joints,
            fallback_bgr=fallback_bgr,
        )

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
        resolved_target: tuple[Path, RawFrameKey] | None = None,
        prefetched_raw: Any = None,
        has_prefetched_raw: bool = False,
    ) -> None:
        frame_idx = parse_nonneg_int(ev.get("frame", 0))
        caption = evidence_caption(selected, ev)
        box.title_var.set(caption)
        if frame_idx is None:
            box.show_text("原视频不可用或无法解码")
            return
        video_path, raw_key = (
            resolved_target
            if resolved_target is not None
            else self._prefetcher.resolve_target(
                record,
                box.view,
                frame_idx,
                video_dir,
                video_paths=video_paths,
                cache_prefix=cache_prefix,
            )
        )
        if video_path is None or raw_key is None:
            box.show_text("原视频不可用")
            return
        photo_key = build_photo_cache_key(box.view, raw_key, selected)
        if photo_key in self._photo_cache:
            self._photo_cache.move_to_end(photo_key)
            box.show_photo(self._photo_cache[photo_key])
            self._record_zoom_target(box.view, caption, video_path, raw_key, ev, selected)
            return
        if has_prefetched_raw:
            raw_bgr = prefetched_raw
        else:
            loaded, _ = self._prefetcher.load_current_frames(
                {box.view: (video_path, raw_key)}, record_identity=raw_key[0]
            )
            raw_bgr = loaded.get(box.view)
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
                self._photo_cache.popitem(last=False)
            self._photo_cache[photo_key] = photo
            fallback = None if self._prefetcher.has_raw_frame(raw_key) else frame_bgr
            self._record_zoom_target(
                box.view, caption, video_path, raw_key, ev, selected, fallback_bgr=fallback
            )
            box.show_photo(photo)
        except Exception as exc:
            logger.debug("Failed to render photo for %s: %s", box.view, exc)
            box.show_text("画面渲染错误")
