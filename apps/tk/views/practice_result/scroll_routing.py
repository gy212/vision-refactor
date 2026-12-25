# -*- coding: utf-8 -*-
"""控件作用域滚轮路由：归一化触控板/滚轮增量、支持 Linux Button-4/5 并向嵌套可滚控件让权。"""

from __future__ import annotations

from collections.abc import Iterable
import tkinter as tk
from tkinter import ttk
from typing import Any

_WHEEL_SEQUENCES = ("<MouseWheel>", "<Button-4>", "<Button-5>")
_NESTED_SCROLL_KINDS = frozenset({"text", "listbox", "scrollbar", "treeview"})


def _distinct_scrollable_types() -> tuple[type[Any], ...]:
    base = tk.Frame
    candidates = (tk.Canvas, tk.Text, tk.Listbox, tk.Scrollbar, ttk.Treeview, ttk.Scrollbar)
    return tuple(cls for cls in candidates if isinstance(cls, type) and cls is not base)


def wheel_scroll_units(event: Any) -> int:
    """将 Windows/macOS ``MouseWheel``（含细粒度触控板）与 X11 ``Button-4/5`` 统一为滚动步数。"""
    delta = getattr(event, "delta", 0)
    if delta:
        step = int(-1 * (delta / 120))
        if step != 0:
            return step
        return -1 if delta > 0 else 1
    num = getattr(event, "num", None)
    if num == 4:
        return -1
    if num == 5:
        return 1
    return 0


def is_descendant(widget: Any, ancestor: Any) -> bool:
    """判断 ``widget`` 是否为 ``ancestor`` 本身或其后代控件。"""
    current = widget
    while current is not None:
        if current is ancestor:
            return True
        current = getattr(current, "master", None)
    return False


def _is_scrollable_widget(widget: Any, *, own_canvas: Any, extra: tuple[Any, ...]) -> bool:
    if widget is own_canvas:
        return False
    if any(widget is item for item in extra):
        return True
    scroll_types = _distinct_scrollable_types()
    if scroll_types and isinstance(widget, scroll_types):
        return True
    kind = getattr(widget, "kind", "")
    return isinstance(kind, str) and kind in _NESTED_SCROLL_KINDS


def _is_combobox(widget: Any) -> bool:
    combo_cls = getattr(ttk, "Combobox", None)
    if isinstance(combo_cls, type) and combo_cls is not tk.Frame and isinstance(widget, combo_cls):
        return True
    return getattr(widget, "kind", "") == "combobox"


def is_nested_scrollable(
    widget: Any,
    *,
    stop_at: Any,
    own_canvas: Any,
    extra: tuple[Any, ...] = (),
) -> bool:
    """判断事件源控件自身或其在 ``stop_at`` 内的祖先是否属于独立可滚子控件。"""
    current = widget
    while current is not None:
        if current is stop_at:
            return False
        if _is_scrollable_widget(current, own_canvas=own_canvas, extra=extra):
            return True
        current = getattr(current, "master", None)
    return False


class ScopedCanvasScroll:
    """为单个 ``Canvas`` 区域提供不侵入全局 ``bind_all`` 的滚轮路由。"""

    def __init__(
        self,
        container: Any,
        canvas: Any,
        *,
        nested_scrollables: Iterable[Any] = (),
    ) -> None:
        self._container = container
        self._canvas = canvas
        self._nested: tuple[Any, ...] = tuple(nested_scrollables)

    def add_nested_scrollable(self, widget: Any) -> None:
        """登记额外的独立可滚子控件，滚轮命中其内部时不劫持到外层画布。"""
        if not any(widget is item for item in self._nested):
            self._nested = (*self._nested, widget)

    def handle_wheel(self, event: Any) -> str | None:
        """处理作用域内滚轮事件；命中嵌套可滚控件或区域外控件时让权返回 ``None``。"""
        widget = getattr(event, "widget", None)
        if widget is not None:
            if not is_descendant(widget, self._container):
                return None
            if is_nested_scrollable(
                widget,
                stop_at=self._container,
                own_canvas=self._canvas,
                extra=self._nested,
            ):
                return None
        units = wheel_scroll_units(event)
        if units:
            self._canvas.yview_scroll(units, "units")
            return "break"
        return None

    def bind_subtree(self, root_widget: Any) -> None:
        """递归为区域内非嵌套可滚子控件绑定作用域滚轮事件（幂等，不调用 ``bind_all``）。"""
        if root_widget is None:
            return
        if _is_scrollable_widget(root_widget, own_canvas=self._canvas, extra=self._nested):
            return
        if not _is_combobox(root_widget):
            for seq in _WHEEL_SEQUENCES:
                root_widget.bind(seq, self.handle_wheel)
        for child in root_widget.winfo_children():
            self.bind_subtree(child)


def build_scrolled_canvas(
    parent: tk.Misc,
    *,
    bg: str,
    padx: int = 10,
    pady: int = 8,
) -> tuple[tk.Frame, tk.Canvas, tk.Frame, ScopedCanvasScroll]:
    """构建带垂直滚动条与作用域滚轮路由的 Canvas 内容容器。"""
    container = tk.Frame(parent, bg=bg)
    container.columnconfigure(0, weight=1)
    container.rowconfigure(0, weight=1)
    canvas = tk.Canvas(container, bg=bg, highlightthickness=0, borderwidth=0)
    canvas.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
    scroll.grid(row=0, column=1, sticky="ns")
    canvas.configure(yscrollcommand=scroll.set)
    content = tk.Frame(canvas, bg=bg, padx=padx, pady=pady)
    window = canvas.create_window((0, 0), window=content, anchor="nw")
    content.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
    return container, canvas, content, ScopedCanvasScroll(container, canvas)
