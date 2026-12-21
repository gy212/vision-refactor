# -*- coding: utf-8 -*-
"""结果页右栏的证据区：选中检查项的标题与元数据、正侧两路代表帧（含点击放大看图）、标准依据与分层测量数据。

证据原帧经 ``EvidenceFrameLoader`` 统一走单后台线程异步取帧与字节预算复用，不阻塞 Tk 主线程；
``PhotoImage`` 绘制与放大窗创建/释放严格在 Tk 主线程执行。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import threading
import tkinter as tk
from tkinter import StringVar
from typing import Any

import cv2
from PIL import Image, ImageTk

from core.media import VIEW_LABELS as _VIEW_LABELS
from core.reporting import (
    DEFAULT_RAW_FRAME_BUDGET_BYTES,
    EvidenceSelection,
    NormalizedCheck,
    RawFrameKey,
    annotate_evidence_frame,
    evidence_caption,
    parse_nonneg_int,
    resolve_record_identity,
    select_evidence,
)

from apps.tk.controllers.evidence_loader import EvidenceFrameLoader, Post
from apps.tk.dispatcher import UiDispatcher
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
from apps.tk.views.practice_result.evidence_zoom import EvidenceZoomWindows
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


@dataclass(frozen=True)
class _FrameDisplayMeta:
    """异步原帧解码期间暂存的视图渲染上下文（仅在 Tk 主线程消费）。"""

    box: _FrameBox
    photo_key: PhotoCacheKey
    target: EvidenceZoomTarget


def _annotate_raw(raw_bgr: Any, target: EvidenceZoomTarget) -> Any:
    joints = set(target.highlight_joints) if target.highlight_joints else None
    return annotate_evidence_frame(
        raw_bgr, landmarks=target.landmarks, valid_mask=target.valid_mask, highlight_joints=joints
    )


def _apply_missing_view(box: _FrameBox, extra: int) -> None:
    if extra > 0:
        box.title_var.set(f"{box.view_label}视角（本次未关联，其余{extra}张代表画面见导出报告）")
        box.show_text(f"本次无{box.view_label}有效证据帧")
    else:
        box.title_var.set(f"{box.view_label}视角（未关联证据帧）")
        box.show_text(f"该项无{box.view_label}有效证据帧")


def _toggle_packed(widget: Any, show: bool, **pack_kwargs: Any) -> None:
    if show:
        widget.pack(**pack_kwargs)
    else:
        widget.pack_forget()


def _load_stub_frames(
    stub: Any,
    record: dict,
    picked: Mapping[str, EvidenceSelection],
    view_counts: Mapping[str, int],
    catalog: Mapping[str, dict],
    video_dir: Path | None,
    video_paths: Mapping[str, Path | str] | None,
    cache_prefix: str,
) -> None:
    """兼容非 ``EvidenceView`` 替身对 ``EvidenceView.load_frames`` 的未绑定调用。"""
    extra_kw: dict[str, Any] = (
        {"video_paths": video_paths, "cache_prefix": cache_prefix}
        if video_paths is not None or cache_prefix
        else {}
    )
    for view, box in stub.boxes.items():
        selected = picked.get(view)
        ev = catalog.get(selected.ref) if selected is not None else None
        if selected is None or ev is None:
            _apply_missing_view(box, view_counts.get(view, 0))
            continue
        stub._show_evidence(box, record, selected, ev, video_dir, **extra_kw)
        extra = view_counts.get(view, 0) - 1
        if extra > 0:
            box.title_var.set(box.title_var.get() + f"（其余{extra}张代表画面见导出报告）")


class EvidenceView:
    """右栏卡片；复核操作区由调用方放进 ``frame`` 的下方。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        raw_cache_budget_bytes: int = DEFAULT_RAW_FRAME_BUDGET_BYTES,
        post: Post | None = None,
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
        self._ui_thread_id = threading.get_ident()
        self._closed = False
        self._owned_dispatcher: UiDispatcher | None = None
        if post is None:
            dispatcher = UiDispatcher(self.frame)
            dispatcher.start()
            self._owned_dispatcher = dispatcher
            raw_post: Post = dispatcher.post
        else:
            raw_post = post
        self._post: Post = self._wrap_guarded_post(raw_post)
        self._photo_cache: OrderedDict[PhotoCacheKey, ImageTk.PhotoImage] = OrderedDict()
        self._loader = EvidenceFrameLoader(self._post, max_bytes=raw_cache_budget_bytes)
        self._active_zoom: dict[str, EvidenceZoomTarget] = {}
        self._zoom_windows = EvidenceZoomWindows()
        self.frame.bind("<Destroy>", self._on_destroy)

    def _widget_exists(self) -> bool:
        try:
            return bool(self.frame.winfo_exists())
        except (tk.TclError, RuntimeError):
            return False

    def _wrap_guarded_post(self, raw_post: Post) -> Post:
        def _guarded(callback: Callable[[], Any]) -> Any:
            if self._closed:
                return None

            def _run_if_alive() -> Any:
                if self._closed or not self._widget_exists():
                    return None
                return callback()

            return raw_post(_run_if_alive)

        return _guarded

    def _build_basis_section(self, basis: tk.Frame) -> None:
        def _wrapped(parent: tk.Misc, var: StringVar, *, width: int = 480, **kw: Any) -> Any:
            return label(
                parent, textvariable=var, anchor="w", justify="left", wraplength=width, **kw
            )

        def _slot(parent: tk.Misc) -> tk.Frame:
            frame = tk.Frame(parent, bg=STYLE_A["bg_card"])
            frame.pack(fill="x")
            return frame

        self.standard_var = StringVar(value="动作标准：-")
        _wrapped(basis, self.standard_var).pack(fill="x")
        self.reason_var = StringVar(value="判定依据：-")
        _wrapped(basis, self.reason_var, fg=STYLE_A["text_secondary"]).pack(fill="x", pady=(2, 0))
        self.essential_var = StringVar(value="")
        self.essential_label = _wrapped(_slot(basis), self.essential_var)
        self.unit_note_var = StringVar(value="")
        self.unit_note_label = _wrapped(
            _slot(basis), self.unit_note_var, size=8, fg=STYLE_A["text_secondary"]
        )
        detail_host = tk.Frame(basis, bg=STYLE_A["bg_card"])
        detail_host.pack(fill="x", pady=(4, 0))
        self.detail_expanded = False
        self.detail_toggle_btn = tk.Button(
            _slot(detail_host),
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
        self.detail_label = _wrapped(
            self.detail_box,
            self.detail_var,
            width=468,
            size=8,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
        )
        self.detail_label.pack(fill="x")

    @property
    def photo_count(self) -> int:
        return len(self._photo_cache)

    @property
    def raw_cache_bytes(self) -> int:
        return self._loader.cache_bytes

    @property
    def raw_cache_budget_bytes(self) -> int:
        return self._loader.max_bytes

    @property
    def cached_raw_frame_count(self) -> int:
        return self._loader.cached_frame_count

    @property
    def zoom_window_count(self) -> int:
        return len(self._zoom_windows)

    def has_zoomable_frames(self) -> bool:
        return bool(self._active_zoom)

    def is_loading_frames(self) -> bool:
        """当前选中项是否仍有未回投的异步证据帧。"""
        return self._loader.is_loading

    def has_pending_zoom(self) -> bool:
        """当前是否存在等待异步回读原帧的放大看图请求。"""
        return self._loader.has_pending_zoom

    def pump_ui_callbacks(self) -> None:
        """在创建线程排空局部托管分发器中已到位的异步回调（供无头测试与显式同步用）。"""
        if (
            self._owned_dispatcher is not None
            and not self._closed
            and threading.get_ident() == self._ui_thread_id
            and self._widget_exists()
        ):
            self._owned_dispatcher.pump()

    def wait_prefetch_idle(self, timeout: float = 10.0) -> bool:
        """等待后台原帧取帧/预取结束，并在局部托管分发器下排空已到位回调。"""
        idle = self._loader.wait_idle(timeout=timeout)
        self.pump_ui_callbacks()
        return idle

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
        _toggle_packed(self.essential_label, bool(content.essential_text), fill="x", pady=(4, 0))
        self.unit_note_var.set(content.unit_note)
        _toggle_packed(self.unit_note_label, bool(content.unit_note), fill="x", pady=(2, 0))
        self.detail_var.set(content.detail_text)
        _toggle_packed(self.detail_toggle_btn, content.has_details, anchor="w")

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

    def _reset_frame_widgets(self) -> None:
        self._active_zoom.clear()
        for box in self.boxes.values():
            box.reset()

    def reset_frames(self) -> None:
        self._reset_frame_widgets()
        self._loader.begin_selection()

    def clear(self) -> None:
        self._loader.reset()
        self._photo_cache.clear()
        self._active_zoom.clear()
        self._zoom_windows.close_all()
        self.show_empty("请从左侧选择检查项目查看依据")

    def close(self) -> None:
        """关闭窗口时取消并回收后台取帧线程，销毁局部分发器并释放全部缓存。"""
        self._closed = True
        self._loader.close()
        if self._owned_dispatcher is not None:
            self._owned_dispatcher.destroy()
            self._owned_dispatcher = None
        self._photo_cache.clear()
        self._active_zoom.clear()
        for box in self.boxes.values():
            box.photo = None
        self._zoom_windows.close_all()

    def _on_destroy(self, event: Any = None) -> None:
        if event is None or getattr(event, "widget", self.frame) is self.frame:
            self.close()

    def _open_zoom_from_raw(self, target: EvidenceZoomTarget, raw_bgr: Any) -> Any:
        if self._closed or not self._widget_exists():
            return None
        return self._zoom_windows.open(self.frame, target.caption, _annotate_raw(raw_bgr, target))

    def zoom_view(self, view: str | None = None) -> Any:
        """放大显示当前检查项证据帧：命中即开，原帧被驱逐时异步回读且不阻塞主线程。"""
        if view is not None and self._loader.is_view_loading(view):
            return None
        chosen_view = view if view in self._active_zoom else next(iter(self._active_zoom), None)
        if chosen_view is None:
            return None
        target = self._active_zoom[chosen_view]
        if target.fallback_bgr is not None:
            self._loader.cancel_zoom()
            return self._zoom_windows.open(self.frame, target.caption, target.fallback_bgr)
        opened: list[Any] = []

        def _on_zoom_ready(_v: str, raw_bgr: Any) -> None:
            win = self._open_zoom_from_raw(target, raw_bgr)
            if win is not None:
                opened.append(win)

        raw_bgr, pending = self._loader.request_zoom(
            chosen_view, target.video_path, target.raw_key, _on_zoom_ready
        )
        if raw_bgr is not None:
            return self._open_zoom_from_raw(target, raw_bgr)
        if not pending and opened:
            return opened[-1]
        return None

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
        return self._loader.prefetch_checks(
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
        """使用报告层共同选择的本项代表画面，命中即显、未命中异步加载且不阻塞 Tk 主线程。"""
        is_self = isinstance(self, EvidenceView)
        if is_self:
            self._reset_frame_widgets()
        else:
            self.reset_frames()
        selections = select_evidence(check, catalog)
        picked, view_counts = pair_view_selections(selections, catalog, tuple(self.boxes))
        if not is_self:
            _load_stub_frames(
                self, record, picked, view_counts, catalog, video_dir, video_paths, cache_prefix
            )
            return
        resolved_targets: dict[str, tuple[Path, RawFrameKey]] = {}
        uncached_targets: dict[str, tuple[Path, RawFrameKey]] = {}
        pending_meta: dict[str, _FrameDisplayMeta] = {}
        for view, box in self.boxes.items():
            selected = picked.get(view)
            ev = catalog.get(selected.ref) if selected is not None else None
            if selected is None or ev is None:
                _apply_missing_view(box, view_counts.get(view, 0))
                continue
            caption = evidence_caption(selected, ev)
            extra = view_counts.get(view, 0) - 1
            box.title_var.set(
                f"{caption}（其余{extra}张代表画面见导出报告）" if extra > 0 else caption
            )
            frame_idx = parse_nonneg_int(ev.get("frame", 0))
            if frame_idx is None:
                box.show_text("原视频不可用或无法解码")
                continue
            video_path, raw_key = self._loader.resolve_target(
                record,
                box.view,
                frame_idx,
                video_dir,
                video_paths=video_paths,
                cache_prefix=cache_prefix,
            )
            if video_path is None or raw_key is None:
                box.show_text("原视频不可用")
                continue
            resolved_targets[view] = (video_path, raw_key)
            target = EvidenceZoomTarget(
                caption=caption,
                video_path=video_path,
                raw_key=raw_key,
                landmarks=ev.get("landmarks"),
                valid_mask=ev.get("validMask"),
                highlight_joints=selected.highlight_joints,
            )
            photo_key = build_photo_cache_key(box.view, raw_key, selected)
            if photo_key in self._photo_cache:
                self._photo_cache.move_to_end(photo_key)
                box.show_photo(self._photo_cache[photo_key])
                self._active_zoom[box.view] = target
                continue
            uncached_targets[view] = (video_path, raw_key)
            pending_meta[view] = _FrameDisplayMeta(box, photo_key, target)

        def _on_frame_ready(view: str, raw_bgr: Any) -> None:
            meta = pending_meta.get(view)
            if meta is not None:
                self._apply_loaded_raw(meta, raw_bgr)

        outcome = self._loader.load_targets(
            record_identity=resolve_record_identity(record, cache_prefix),
            resolved_targets=resolved_targets,
            uncached_targets=uncached_targets,
            on_frame_ready=_on_frame_ready,
            current_check_id=check.id,
        )
        for view, raw_bgr in outcome.ready.items():
            if view in pending_meta:
                self._apply_loaded_raw(pending_meta[view], raw_bgr)
        for view in outcome.pending_views:
            if view in pending_meta:
                box = pending_meta[view].box
                box.show_text(f"正在加载{box.view_label}画面…")

    def _apply_loaded_raw(self, meta: _FrameDisplayMeta, raw_bgr: Any) -> None:
        if self._closed or not self._widget_exists():
            return
        if raw_bgr is None:
            meta.box.show_text("原视频不可用或无法解码")
            return
        frame_bgr = _annotate_raw(raw_bgr, meta.target)
        try:
            pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            pil_img.thumbnail((320, 240))
            photo = ImageTk.PhotoImage(pil_img, master=self.frame)
            if len(self._photo_cache) >= _PHOTO_CACHE_LIMIT:
                self._photo_cache.popitem(last=False)
            self._photo_cache[meta.photo_key] = photo
            in_cache = self._loader.has_raw_frame(meta.target.raw_key)
            self._active_zoom[meta.box.view] = (
                meta.target if in_cache else replace(meta.target, fallback_bgr=frame_bgr)
            )
            meta.box.show_photo(photo)
        except Exception as exc:
            logger.debug("Failed to render photo for %s: %s", meta.box.view, exc)
            meta.box.show_text("画面渲染错误")
