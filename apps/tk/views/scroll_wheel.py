# -*- coding: utf-8 -*-
"""作用域隔离的鼠标滚轮分发器：仅滚动当前悬停控件所属的 Canvas，不调用 bind_all/unbind_all。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from tkinter import Canvas, Listbox, TclError, Text
from typing import Any
from weakref import WeakKeyDictionary

from apps.tk.views.widgets import window_exists

_logger = logging.getLogger(__name__)
WHEEL_SEQUENCES = ("<MouseWheel>", "<Button-4>", "<Button-5>")
_TOPLEVEL_REGISTRIES: WeakKeyDictionary[Any, list[tuple[Any, Any]]] = WeakKeyDictionary()
_BOUND_TOPLEVELS: WeakKeyDictionary[Any, Callable[[Any], None]] = WeakKeyDictionary()


def wheel_scroll_units(event: Any) -> int:
    """将 Windows/macOS ``<MouseWheel>`` 与 Linux ``<Button-4>/<Button-5>`` 统一换算为滚动格数。"""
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


def _resolve_widget(toplevel: Any, raw_widget: Any) -> Any:
    if isinstance(raw_widget, str):
        try:
            return toplevel.nametowidget(raw_widget)
        except (KeyError, TclError, AttributeError):
            return None
    return raw_widget


def _is_descendant_of(widget: Any, ancestor: Any) -> bool:
    current = widget
    while current is not None:
        if current is ancestor:
            return True
        current = getattr(current, "master", None)
    return False


def _widget_owns_vertical_scroll(widget: Any) -> bool:
    """若悬停控件自身是可纵向滚动的 Listbox/Text 且内容溢出，则优先滚动该控件本身。"""
    if not isinstance(widget, (Listbox, Text)):
        return False
    try:
        first, last = widget.yview()
    except (TclError, AttributeError, TypeError, ValueError):
        return False
    return float(first) > 0.0 or float(last) < 1.0


def _find_target_canvas(widget: Any, entries: list[tuple[Any, Any]]) -> Any | None:
    if widget is None or _widget_owns_vertical_scroll(widget):
        return None
    current = widget
    while current is not None:
        for container, canvas in entries:
            if current is container or current is canvas:
                return canvas if window_exists(canvas) else None
        current = getattr(current, "master", None)
    return None


def _ensure_toplevel_dispatcher(toplevel: Any) -> Callable[[Any], None]:
    existing = _BOUND_TOPLEVELS.get(toplevel)
    if existing is not None:
        return existing

    def _dispatch(event: Any) -> None:
        units = wheel_scroll_units(event)
        if not units:
            return
        entries = _TOPLEVEL_REGISTRIES.get(toplevel)
        if not entries:
            return
        widget = _resolve_widget(toplevel, getattr(event, "widget", None))
        target = _find_target_canvas(widget, entries)
        if target is None:
            return
        try:
            target.yview_scroll(units, "units")
        except TclError:
            _logger.debug("作用域滚轮滚动 Canvas 失败", exc_info=True)

    for seq in WHEEL_SEQUENCES:
        try:
            toplevel.bind(seq, _dispatch, add="+")
        except TypeError:
            toplevel.bind(seq, _dispatch)
        except TclError:
            _logger.debug("绑定窗口级滚轮事件 %s 失败", seq, exc_info=True)
    _BOUND_TOPLEVELS[toplevel] = _dispatch
    return _dispatch


def bind_scoped_wheel(container: Any, canvas: Canvas) -> Callable[[Any], None]:
    """为 ``container``/``canvas`` 注册窗口级作用域滚轮分发，销毁时仅注销自身。"""
    try:
        toplevel = canvas.winfo_toplevel()
    except (TclError, AttributeError):
        toplevel = container
    entries = _TOPLEVEL_REGISTRIES.setdefault(toplevel, [])
    pair = (container, canvas)
    if pair not in entries:
        entries.append(pair)
    dispatcher = _ensure_toplevel_dispatcher(toplevel)

    def _unregister(_event: Any = None) -> None:
        registered = _TOPLEVEL_REGISTRIES.get(toplevel)
        if registered is not None:
            try:
                registered.remove(pair)
            except ValueError:
                pass

    try:
        canvas.bind("<Destroy>", _unregister, add="+")
    except TypeError:
        canvas.bind("<Destroy>", _unregister)
    except TclError:
        _logger.debug("注册 Canvas 销毁清理回调失败", exc_info=True)
    return dispatcher
