# -*- coding: utf-8 -*-
"""可复用模板池列表控件：内部保留完整 Path、列表展示文件名（重名附父目录）、双滚动条、空状态提示与悬停完整路径提示。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from tkinter import TclError
from typing import Any

from apps.tk.views import widgets as _widgets
from apps.tk.views.widgets import window_exists


def format_template_labels(paths: Sequence[Path]) -> list[str]:
    """将完整模板路径格式化为可读文件名；重名项追加父目录名，仍重名时回退完整父目录。"""
    name_counts = Counter(path.name for path in paths)
    preliminary: list[str] = []
    for path in paths:
        if name_counts[path.name] == 1:
            preliminary.append(path.name)
            continue
        parent_name = path.parent.name
        preliminary.append(f"{path.name} ({parent_name})" if parent_name else str(path))

    label_counts = Counter(preliminary)
    result: list[str] = []
    for path, label in zip(paths, preliminary):
        if label_counts[label] > 1 and str(path.parent):
            result.append(f"{path.name} ({path.parent})")
        else:
            result.append(label)
    return result


class TemplatePoolList:
    """带双滚动条、空态提示与悬停完整路径 Tooltip 的模板池 Listbox 封装。"""

    def __init__(
        self,
        parent: Any,
        *,
        height: int = 4,
        empty_text: str = "暂无模板，点击上方按钮添加 .npz",
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self._paths: list[Path] = []
        self._on_change = on_change
        self._tooltip_win: Any = None
        self._tooltip_index: int | None = None
        self._tooltip_text: str | None = None

        self.frame = _widgets.ttk.Frame(parent)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(0, weight=1)

        self.listbox = _widgets.Listbox(
            self.frame, height=height, selectmode="extended", exportselection=False
        )
        self.listbox.grid(row=0, column=0, sticky="nsew")

        self.y_scroll = _widgets.Scrollbar(
            self.frame, orient="vertical", command=self.listbox.yview
        )
        self.y_scroll.grid(row=0, column=1, sticky="ns")

        self.x_scroll = _widgets.Scrollbar(
            self.frame, orient="horizontal", command=self.listbox.xview
        )
        self.x_scroll.grid(row=1, column=0, sticky="ew")

        self.listbox.configure(
            yscrollcommand=self.y_scroll.set,
            xscrollcommand=self.x_scroll.set,
        )

        self.empty_label = _widgets.ttk.Label(
            self.frame,
            text=empty_text,
            foreground="#64748B",
            anchor="center",
            justify="center",
        )

        self.listbox.bind("<Motion>", self._on_motion)
        self.listbox.bind("<Leave>", self._hide_tooltip)
        self.listbox.bind("<ButtonPress>", self._hide_tooltip)
        self.listbox.bind("<Destroy>", self._hide_tooltip)
        self._sync_empty_hint()

    @property
    def current_tooltip_text(self) -> str | None:
        return self._tooltip_text

    def paths(self) -> list[Path]:
        """返回内部保存的完整 Path 列表；若外部直接向 listbox 写入则兼容回读。"""
        if not self._paths and self.listbox.size() > 0:
            return [
                Path(str(item).strip()) for item in self.listbox.get(0, "end") if str(item).strip()
            ]
        return list(self._paths)

    def set_paths(self, paths: Iterable[Path | str]) -> None:
        self._paths = [Path(p) for p in paths if str(p).strip()]
        self._refresh_display()

    def add_path(self, path: Path | str) -> None:
        text = str(path).strip()
        if not text:
            return
        self._paths.append(Path(text))
        self._refresh_display()

    def remove_selected(self) -> None:
        indices = sorted(
            (int(i) for i in self.listbox.curselection() if 0 <= int(i) < len(self._paths)),
            reverse=True,
        )
        for index in indices:
            self._paths.pop(index)
        self._hide_tooltip()
        self._refresh_display()

    def clear(self) -> None:
        self._paths.clear()
        self._hide_tooltip()
        self._refresh_display()

    def tooltip_text_for_index(self, index: int) -> str | None:
        if 0 <= index < len(self._paths):
            return str(self._paths[index])
        return None

    def _refresh_display(self) -> None:
        if not window_exists(self.listbox):
            return
        self.listbox.delete(0, "end")
        for label in format_template_labels(self._paths):
            self.listbox.insert("end", label)
        self._sync_empty_hint()
        if self._on_change is not None:
            self._on_change()

    def _sync_empty_hint(self) -> None:
        if not window_exists(self.empty_label):
            return
        if self._paths:
            self.empty_label.place_forget()
        else:
            self.empty_label.place(in_=self.listbox, relx=0.5, rely=0.5, anchor="center")

    def _index_under_pointer(self, y: int) -> int | None:
        if not self._paths or not window_exists(self.listbox):
            return None
        try:
            idx = int(self.listbox.nearest(y))
            bbox = self.listbox.bbox(idx)
        except (TclError, TypeError, ValueError):
            return None
        if not bbox or len(bbox) < 4:
            return None
        top, height = int(bbox[1]), int(bbox[3])
        if top <= y <= top + height and 0 <= idx < len(self._paths):
            return idx
        return None

    def _on_motion(self, event: Any) -> None:
        idx = self._index_under_pointer(int(getattr(event, "y", -1)))
        if idx is None:
            self._hide_tooltip()
            return
        text = self.tooltip_text_for_index(idx)
        if text is None:
            self._hide_tooltip()
            return
        x_root = int(getattr(event, "x_root", 0)) + 14
        y_root = int(getattr(event, "y_root", 0)) + 14
        if self._tooltip_index == idx and self._tooltip_win is not None:
            try:
                self._tooltip_win.wm_geometry(f"+{x_root}+{y_root}")
                return
            except TclError:
                self._hide_tooltip()
        self._show_tooltip(idx, text, x_root, y_root)

    def _show_tooltip(self, index: int, text: str, x_root: int, y_root: int) -> None:
        self._hide_tooltip()
        if not window_exists(self.listbox):
            return
        try:
            tip = _widgets.Toplevel(self.listbox)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{x_root}+{y_root}")
            lbl = _widgets.ttk.Label(
                tip,
                text=text,
                relief="solid",
                borderwidth=1,
                padding=(6, 3),
                background="#FEFCE8",
                foreground="#1E293B",
            )
            lbl.pack()
        except TclError:
            return
        self._tooltip_win = tip
        self._tooltip_index = index
        self._tooltip_text = text

    def _hide_tooltip(self, _event: Any = None) -> None:
        tip = self._tooltip_win
        self._tooltip_win = None
        self._tooltip_index = None
        self._tooltip_text = None
        if tip is not None and window_exists(tip):
            try:
                tip.destroy()
            except TclError:
                pass
