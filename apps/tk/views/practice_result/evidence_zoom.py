# -*- coding: utf-8 -*-
"""证据帧高清放大窗口生命周期管理：创建放大 Toplevel、绑定单窗销毁与图片引用释放、批量快照关闭。"""

from __future__ import annotations

import logging
import tkinter as tk
from tkinter import Toplevel
from typing import Any

import cv2
from PIL import Image, ImageTk

logger = logging.getLogger(__name__)


def _screen_fit_bounds(parent: tk.Misc) -> tuple[int, int]:
    """按可用屏幕尺寸计算放大图上限，防止超出屏幕或被任务栏裁切。"""
    sw = parent.winfo_screenwidth()
    sh = parent.winfo_screenheight()
    max_w = max(320, int(sw * 0.85)) if isinstance(sw, int) and sw > 1 else 900
    max_h = max(240, int(sh * 0.80)) if isinstance(sh, int) and sh > 1 else 650
    return (min(max_w, 1280), min(max_h, 900))


def _raise_window(win: Any) -> None:
    for method_name in ("deiconify", "lift", "focus_force"):
        fn = getattr(win, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                logger.debug("聚焦放大看图窗口失败 (%s)", method_name, exc_info=True)


class EvidenceZoomWindows:
    """管理单个结果页实例下的放大看图窗口及其活窗 PhotoImage 引用（同视角单实例）。"""

    def __init__(self) -> None:
        self._windows: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self._windows)

    def open(
        self,
        parent: tk.Misc,
        caption: str,
        frame_bgr: Any,
        *,
        view_key: str | None = None,
    ) -> Any:
        """打开或复用同视角高清放大窗：屏幕内自适应缩放，支持 ``<Escape>`` 关闭并释放引用。"""
        key = view_key if view_key is not None else caption
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pil_img.thumbnail(_screen_fit_bounds(parent), Image.Resampling.LANCZOS)

        existing = self._windows.get(key)
        if existing is not None:
            alive = False
            try:
                alive = bool(existing.winfo_exists())
            except Exception:
                alive = False
            if alive:
                photo = ImageTk.PhotoImage(pil_img, master=existing)
                existing.title(f"证据帧放大查看 · {caption}")
                img_label = getattr(existing, "zoom_label", None)
                if img_label is not None:
                    img_label.configure(image=photo)
                setattr(existing, "zoom_photo", photo)
                _raise_window(existing)
                return existing
            self._release(existing)

        win = Toplevel(parent)
        try:
            win.title(f"证据帧放大查看 · {caption}")
            photo = ImageTk.PhotoImage(pil_img, master=win)
            img_label = tk.Label(win, image=photo, bg="#111827")
            img_label.pack(fill="both", expand=True)
            self._windows[key] = win
            setattr(win, "zoom_photo", photo)
            setattr(win, "zoom_label", img_label)
            win.protocol("WM_DELETE_WINDOW", win.destroy)
            win.bind("<Escape>", self._on_escape)
            win.bind("<Destroy>", self._on_destroy)
        except Exception:
            self._destroy_window(win)
            raise
        return win

    def close_all(self) -> None:
        """按快照遍历关闭当前登记的全部放大窗并幂等清理引用。"""
        for win in list(self._windows.values()):
            self._destroy_window(win)

    def _release(self, win: Any) -> None:
        stale_keys = [key for key, item in self._windows.items() if item is win]
        for key in stale_keys:
            self._windows.pop(key, None)
        setattr(win, "zoom_photo", None)
        setattr(win, "zoom_label", None)

    def _on_escape(self, event: Any = None) -> None:
        widget = getattr(event, "widget", None)
        if widget is None:
            return
        win = widget.winfo_toplevel() if hasattr(widget, "winfo_toplevel") else widget
        if any(item is win for item in self._windows.values()):
            self._destroy_window(win)

    def _on_destroy(self, event: Any = None) -> None:
        widget = getattr(event, "widget", None)
        if any(item is widget for item in self._windows.values()):
            self._release(widget)

    def _destroy_window(self, win: Any) -> None:
        try:
            if win.winfo_exists():
                win.destroy()
        except Exception:
            logger.debug("关闭放大看图窗口失败", exc_info=True)
        finally:
            self._release(win)
