# -*- coding: utf-8 -*-
"""结果页响应式文本折行绑定：监听容器 ``<Configure>`` 实时同步标签 ``wraplength``。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import tkinter as tk
from typing import Any


def bind_wraplength(
    container: tk.Misc,
    labels: Sequence[Any],
    *,
    padding: int = 28,
    min_width: int = 120,
) -> Callable[[Any], None]:
    """将容器宽度变化同步到一组标签的 ``wraplength``，防止窄栏裁切。"""
    targets = tuple(labels)
    last_wrap = [0]

    def _on_configure(event: Any = None) -> None:
        raw_width = getattr(event, "width", None)
        if not isinstance(raw_width, int) or raw_width <= 1:
            winfo = container.winfo_width()
            raw_width = winfo if isinstance(winfo, int) else 0
        if raw_width <= 1:
            return
        wrap = max(min_width, raw_width - padding)
        if wrap == last_wrap[0]:
            return
        last_wrap[0] = wrap
        for widget in targets:
            try:
                if widget.winfo_exists():
                    widget.configure(wraplength=wrap)
            except Exception:
                continue

    container.bind("<Configure>", _on_configure)
    return _on_configure
