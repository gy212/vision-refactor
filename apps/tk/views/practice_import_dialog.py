# -*- coding: utf-8 -*-
"""学生练习导入旧视频弹窗：在同一窗口内选择/清除正面与侧面视频，避免连续两次系统文件框串联。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tkinter import StringVar, Toplevel, filedialog, ttk
from typing import Any

from apps.tk.views.widgets import focus_window, video_filetypes, window_exists


class PracticeVideoImportDialog:
    """选择正面/侧面旧视频的单窗口导入弹窗：至少选中一路视频后启用「开始分析」。"""

    def __init__(
        self,
        parent: Any,
        *,
        on_confirm: Callable[[Path | None, Path | None], None],
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._on_confirm = on_confirm
        self._on_close_cb = on_close
        self._closed = False
        self._win = Toplevel(parent)
        self._win.title("导入旧视频")
        self._win.geometry("580x220")
        self._win.minsize(500, 200)

        self.front_var = StringVar(self._win, value="")
        self.side_var = StringVar(self._win, value="")
        self.front_var.trace_add("write", lambda *_a: self._sync_start_button())
        self.side_var.trace_add("write", lambda *_a: self._sync_start_button())

        outer = ttk.Frame(self._win, padding=12)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="可单独选择正面或侧面视频，也可同时选择双视角视频进行动作分析。",
            foreground="#4B5563",
        ).pack(anchor="w", pady=(0, 10))

        self.front_entry, self.front_browse_btn, self.front_clear_btn = self._build_slot(
            outer,
            "正面视频：",
            self.front_var,
            on_browse=self.choose_front,
            on_clear=self.clear_front,
        )
        self.side_entry, self.side_browse_btn, self.side_clear_btn = self._build_slot(
            outer,
            "侧面视频：",
            self.side_var,
            on_browse=self.choose_side,
            on_clear=self.clear_side,
        )

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(14, 0))
        self.cancel_btn = ttk.Button(footer, text="取消", width=10, command=self.close)
        self.cancel_btn.pack(side="right")
        self.start_btn = ttk.Button(
            footer, text="开始分析", width=12, command=self.confirm, state="disabled"
        )
        self.start_btn.pack(side="right", padx=(0, 8))

        self._win.protocol("WM_DELETE_WINDOW", self.close)
        self._sync_start_button()

    @staticmethod
    def _build_slot(
        parent: ttk.Frame,
        label: str,
        var: StringVar,
        *,
        on_browse: Callable[[], None],
        on_clear: Callable[[], None],
    ) -> tuple[ttk.Entry, ttk.Button, ttk.Button]:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label, width=10).pack(side="left")
        entry = ttk.Entry(row, textvariable=var)
        entry.pack(side="left", fill="x", expand=True, padx=(4, 6))
        browse_btn = ttk.Button(row, text="选择…", width=8, command=on_browse)
        browse_btn.pack(side="left")
        clear_btn = ttk.Button(row, text="清除", width=6, command=on_clear)
        clear_btn.pack(side="left", padx=(4, 0))
        return entry, browse_btn, clear_btn

    def is_open(self) -> bool:
        return not self._closed and window_exists(self._win)

    def focus(self) -> None:
        focus_window(self._win)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if window_exists(self._win):
            self._win.destroy()
        if self._on_close_cb is not None:
            self._on_close_cb()

    def _choose(self, title: str, var: StringVar) -> None:
        if not self.is_open():
            return
        path = filedialog.askopenfilename(
            parent=self._win, title=title, filetypes=video_filetypes()
        )
        if not self.is_open():
            return
        self.focus()
        if path:
            var.set(path)
            self._sync_start_button()

    def choose_front(self) -> None:
        self._choose("选择正面原视频", self.front_var)

    def choose_side(self) -> None:
        self._choose("选择侧面原视频", self.side_var)

    def clear_front(self) -> None:
        if not self.is_open():
            return
        self.front_var.set("")
        self._sync_start_button()

    def clear_side(self) -> None:
        if not self.is_open():
            return
        self.side_var.set("")
        self._sync_start_button()

    def _selected_paths(self) -> tuple[Path | None, Path | None]:
        front_raw = str(self.front_var.get() or "").strip()
        side_raw = str(self.side_var.get() or "").strip()
        return (Path(front_raw) if front_raw else None, Path(side_raw) if side_raw else None)

    def _sync_start_button(self) -> None:
        if not self.is_open():
            return
        front, side = self._selected_paths()
        self.start_btn.configure(state="normal" if (front or side) else "disabled")

    def confirm(self) -> bool:
        if not self.is_open():
            return False
        front, side = self._selected_paths()
        if front is None and side is None:
            return False
        self.close()
        self._on_confirm(front, side)
        return True
