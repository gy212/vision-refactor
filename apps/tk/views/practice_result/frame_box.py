# -*- coding: utf-8 -*-
"""结果页单路视角证据帧框：展示标题、缩略图、点击放大提示并绑定响应式折行。"""

from __future__ import annotations

from collections.abc import Callable
import tkinter as tk
from tkinter import StringVar
from typing import Any

from PIL import ImageTk

from core.media import VIEW_LABELS as _VIEW_LABELS

from apps.tk.views.practice_result.responsive import bind_wraplength
from apps.tk.views.practice_result.style import STYLE_A, card, label

ZOOM_HINT_TEXT = "点击画面可放大查看"


class FrameBox:
    """一路视角的证据帧：标题、画面与点击放大提示。"""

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
        self.title_label = label(
            self.box,
            size=8,
            bold=True,
            bg=STYLE_A["bg_page"],
            textvariable=self.title_var,
            anchor="w",
            justify="left",
            wraplength=150,
        )
        self.title_label.pack(fill="x", anchor="w")
        bind_wraplength(self.box, (self.title_label,), padding=12, min_width=100)
        img_kw: dict[str, Any] = {"cursor": "hand2"} if on_zoom is not None else {}
        self.image_label = label(
            self.box,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            text=f"暂无{self.view_label}画面",
            width=18,
            height=9,
            **img_kw,
        )
        self.image_label.pack(fill="both", expand=True, pady=2)
        self.hint_var = StringVar(value="")
        self.hint_label = label(
            self.box,
            size=8,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["accent_blue"],
            textvariable=self.hint_var,
            **img_kw,
        )
        self.hint_label.pack(fill="x")
        if on_zoom is not None:
            self.image_label.bind("<Button-1>", lambda _event, v=view: on_zoom(v))
            self.hint_label.bind("<Button-1>", lambda _event, v=view: on_zoom(v))
        self.photo: ImageTk.PhotoImage | None = None  # 正在显示的画面，保持引用以免被回收

    def reset(self) -> None:
        self.photo = None
        self.image_label.configure(image="", text=f"暂无{self.view_label}画面")
        self.hint_var.set("")
        self.title_var.set(f"{self.view_label}视角")

    def show_text(self, text: str) -> None:
        self.photo = None
        self.image_label.configure(image="", text=text)
        self.hint_var.set("")

    def show_photo(self, photo: ImageTk.PhotoImage) -> None:
        self.photo = photo
        self.image_label.configure(image=photo, text="")
        self.hint_var.set(ZOOM_HINT_TEXT)
