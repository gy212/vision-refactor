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


class EvidenceZoomWindows:
    """管理单个结果页实例下的放大看图窗口及其活窗 PhotoImage 引用（不建全局图片池）。"""

    def __init__(self) -> None:
        self._windows: list[Any] = []

    def __len__(self) -> int:
        return len(self._windows)

    def open(self, parent: tk.Misc, caption: str, frame_bgr: Any) -> Any:
        """打开单个高清放大窗：活窗期间保留图片引用，单窗关闭/销毁时自动注销并释放。"""
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pil_img.thumbnail((900, 650), Image.Resampling.LANCZOS)
        win = Toplevel(parent)
        try:
            win.title(f"证据帧放大查看 · {caption}")
            photo = ImageTk.PhotoImage(pil_img, master=win)
            tk.Label(win, image=photo, bg="#111827").pack(fill="both", expand=True)
            self._windows.append(win)
            setattr(win, "zoom_photo", photo)
            win.protocol("WM_DELETE_WINDOW", win.destroy)
            win.bind("<Destroy>", self._on_destroy)
        except Exception:
            self._destroy_window(win)
            raise
        return win

    def close_all(self) -> None:
        """按快照遍历关闭当前登记的全部放大窗并幂等清理引用。"""
        for win in list(self._windows):
            self._destroy_window(win)

    def _release(self, win: Any) -> None:
        self._windows = [item for item in self._windows if item is not win]
        setattr(win, "zoom_photo", None)

    def _on_destroy(self, event: Any = None) -> None:
        widget = getattr(event, "widget", None)
        if any(item is widget for item in self._windows):
            self._release(widget)

    def _destroy_window(self, win: Any) -> None:
        try:
            if win.winfo_exists():
                win.destroy()
        except Exception:
            logger.debug("关闭放大看图窗口失败", exc_info=True)
        finally:
            self._release(win)
