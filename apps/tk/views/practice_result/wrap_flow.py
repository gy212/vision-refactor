# -*- coding: utf-8 -*-
"""结果页自动换行按钮流容器：按容器实时宽度将按钮折行排布，保持按钮为容器直接子控件。"""

from __future__ import annotations

import tkinter as tk
from typing import Any


class WrapFlow:
    """将直接子控件按可用宽度从左到右流式折行排布，并同步更新容器高度。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        bg: str,
        gap_x: int = 4,
        gap_y: int = 4,
    ) -> None:
        self.frame = tk.Frame(parent, bg=bg)
        self._gap_x = gap_x
        self._gap_y = gap_y
        self._items: list[Any] = []
        self._last_width = 0
        self._last_height = 0
        self._dirty = True
        self.frame.bind("<Configure>", self._on_configure)

    def add(self, widget: Any) -> Any:
        """登记一个已以 ``self.frame`` 为父控件创建的子控件，等待排布。"""
        self._items.append(widget)
        self._dirty = True
        return widget

    def clear(self) -> None:
        """销毁容器内全部子控件并重置排布状态。"""
        for child in self.frame.winfo_children():
            child.destroy()
        self._items.clear()
        self._dirty = True
        self._set_height(1)

    def _set_height(self, height: int) -> None:
        if height != self._last_height:
            self._last_height = height
            self.frame.configure(height=height)

    def _on_configure(self, event: Any = None) -> None:
        raw_w = getattr(event, "width", None)
        if not isinstance(raw_w, int) or raw_w <= 1:
            return
        if raw_w != self._last_width or self._dirty:
            self._last_width = raw_w
            self.relayout(raw_w)

    def relayout(self, width: int | None = None) -> int:
        """按目标宽度重新计算全部子控件坐标，返回排布后的总行数。"""
        avail = width if isinstance(width, int) and width > 1 else 0
        if avail <= 1:
            winfo_w = self.frame.winfo_width()
            avail = winfo_w if isinstance(winfo_w, int) and winfo_w > 1 else self._last_width
        if avail > 1:
            self._last_width = avail

        alive_items = [item for item in self._items if item.winfo_exists()]
        self._items = alive_items
        if not alive_items:
            self._dirty = False
            self._set_height(1)
            return 0

        x = 0
        y = 0
        row_height = 0
        rows = 1
        for item in alive_items:
            req_w = item.winfo_reqwidth()
            req_h = item.winfo_reqheight()
            item_w = req_w if isinstance(req_w, int) and req_w > 0 else 80
            item_h = req_h if isinstance(req_h, int) and req_h > 0 else 24
            if avail > 1 and x > 0 and x + item_w > avail:
                x = 0
                y += row_height + self._gap_y
                row_height = 0
                rows += 1
            item.place(x=x, y=y)
            x += item_w + self._gap_x
            if item_h > row_height:
                row_height = item_h

        self._dirty = False
        self._set_height(max(1, y + row_height))
        return rows
