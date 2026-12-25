# -*- coding: utf-8 -*-
"""实时预览面：主/侧两路预览控件的显示、双摄布局（竖画面左右并排、其余上下堆叠）、尺寸缓存与 ROI 叠加编辑。

点击某一路预览交给注入的 ``on_click(role)``（旋转该路）；预览尺寸由 Tk 主线程的 Configure 回调写入，
会话线程按 ``size_of(role)`` 缩放预览帧（tuple 读写原子）。主摄启用 ROI 编辑时屏蔽旋转点击并交由 ``RoiOverlay`` 处理。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from tkinter import Canvas, ttk
from typing import Any

from PIL import Image, ImageTk

from core.live import DEFAULT_ROI
from core.media import PRIMARY, SECONDARY, VIEW_LABELS, view_for_role

from apps.tk.views.roi_overlay import RoiNorm, RoiOverlay

LAYOUTS = ("stacked", "side_by_side")
PREVIEW_ROLE_TITLES: dict[str, str] = {
    PRIMARY: f"{VIEW_LABELS[view_for_role(PRIMARY)]}（主摄）",
    SECONDARY: f"{VIEW_LABELS[view_for_role(SECONDARY)]}（侧摄）",
}
_HEADER_STYLES: dict[str, tuple[str, str]] = {
    PRIMARY: ("#1E3A8A", "#FFFFFF"),
    SECONDARY: ("#0F766E", "#FFFFFF"),
}
_ROTATE_HINT = "点击画面顺时针旋转 90°"
_ROI_EDIT_HINT = "拖动黄框调整站位区域（编辑期间暂不旋转）"
_EMPTY_SUFFIX = " · 暂无画面"


def choose_dual_preview_layout(size: tuple[int, int], size2: tuple[int, int]) -> str:
    """两路都为竖画面时左右并排；横向、方形或混合方向时上下堆叠。"""
    w, h = size
    w2, h2 = size2
    return "side_by_side" if h > w and h2 > w2 else "stacked"


def _empty_text(role: str) -> str:
    return f"{PREVIEW_ROLE_TITLES[role]}{_EMPTY_SUFFIX}"


class PreviewSurface:
    """``frame`` 由主窗口放进网格；两路画布均带常驻视角标题栏，第二路默认隐藏，只在双摄会话显示。"""

    def __init__(self, parent: Any, *, on_click: Callable[[str], None] | None = None) -> None:
        self.on_click = on_click
        frame = self.frame = ttk.Labelframe(parent, text="预览", padding=10)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        # 第二行/列默认权重 0；单摄隐藏第二路时必须同时清空第二条 grid 轨道的权重，避免主预览被空白挤压。
        frame.rowconfigure(1, weight=0)
        frame.columnconfigure(1, weight=0)
        self._sizes: dict[str, tuple[int, int]] = {PRIMARY: (0, 0), SECONDARY: (0, 0)}
        self._photos: dict[str, Any] = {}
        self._last_primary_pil: Image.Image | None = None
        self._primary_image_size: tuple[int, int] | None = None
        self._primary_source_size: tuple[int, int] | None = None

        self.role_headers: dict[str, Any] = {}
        self._hint_labels: dict[str, Any] = {}
        primary_pane = self._build_pane(frame, PRIMARY)
        secondary_pane = self._build_pane(frame, SECONDARY)
        self.panes: dict[str, Any] = {PRIMARY: primary_pane, SECONDARY: secondary_pane}

        primary_canvas = self.primary_canvas = Canvas(
            primary_pane, highlightthickness=0, borderwidth=0, bg="#111827"
        )
        self._primary_image_id = primary_canvas.create_image(0, 0, anchor="center")
        self._primary_empty_id = primary_canvas.create_text(
            0,
            0,
            text=_empty_text(PRIMARY),
            fill="#9CA3AF",
            anchor="center",
            font=("Microsoft YaHei UI", 11),
        )
        self.roi_overlay = RoiOverlay(primary_canvas)
        secondary_label = ttk.Label(secondary_pane, text=_empty_text(SECONDARY), anchor="center")
        self.labels: dict[str, Any] = {PRIMARY: primary_canvas, SECONDARY: secondary_label}

        primary_canvas.grid(row=1, column=0, sticky="nsew")
        secondary_label.grid(row=1, column=0, sticky="nsew")
        primary_pane.grid(row=0, column=0, sticky="nsew")
        secondary_pane.grid(row=1, column=0, sticky="nsew")

        primary_canvas.bind("<Configure>", lambda event: self._resized(PRIMARY, event))
        primary_canvas.bind("<ButtonPress-1>", self._on_primary_press)
        primary_canvas.bind("<B1-Motion>", self._on_primary_drag)
        primary_canvas.bind("<ButtonRelease-1>", self._on_primary_release)
        primary_canvas.bind("<Motion>", self._on_primary_motion)

        secondary_label.bind("<Configure>", lambda event: self._resized(SECONDARY, event))
        secondary_label.bind("<Button-1>", lambda _event: self._clicked(SECONDARY))

        self.dual_visible = False
        self.layout = "stacked"
        self.set_dual_visible(False)
        self._sync_hints()

    def _build_pane(self, parent: Any, role: str) -> Any:
        pane = ttk.Frame(parent)
        pane.rowconfigure(0, weight=0)
        pane.rowconfigure(1, weight=1)
        pane.columnconfigure(0, weight=1)
        bar = ttk.Frame(pane)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        bg, fg = _HEADER_STYLES[role]
        badge = ttk.Label(
            bar,
            text=PREVIEW_ROLE_TITLES[role],
            background=bg,
            foreground=fg,
            padding=(8, 2),
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        badge.pack(side="left")
        hint = ttk.Label(bar, text="", foreground="#6B7280", font=("Microsoft YaHei UI", 8))
        hint.pack(side="right")
        self.role_headers[role] = badge
        self._hint_labels[role] = hint
        return pane

    def _sync_hints(self) -> None:
        """按当前是否处于 ROI 编辑态与是否有实时画面同步两路提示文案与鼠标手势。"""
        if self.roi_overlay.editable:
            self._hint_labels[PRIMARY].configure(text=_ROI_EDIT_HINT)
        elif self._last_primary_pil is not None:
            self._hint_labels[PRIMARY].configure(text=_ROTATE_HINT)
            self.primary_canvas.configure(cursor="hand2")
        else:
            self._hint_labels[PRIMARY].configure(text="")
            self.primary_canvas.configure(cursor="")

        if self.dual_visible and SECONDARY in self._photos:
            self._hint_labels[SECONDARY].configure(text=_ROTATE_HINT)
            self.labels[SECONDARY].configure(cursor="hand2")
        else:
            self._hint_labels[SECONDARY].configure(text="")
            self.labels[SECONDARY].configure(cursor="")

    def size_of(self, role: str) -> tuple[int, int]:
        return self._sizes[role]

    def set_roi_editable(
        self,
        enabled: bool,
        roi_norm: Sequence[float] = DEFAULT_ROI,
        on_change: Callable[[RoiNorm], None] | None = None,
        *,
        show_readonly: bool = False,
    ) -> None:
        """开启或关闭主摄预览上的可视化站位黄框 ROI 交互编辑模式。"""
        self.roi_overlay.set_editable(enabled, roi_norm, on_change, show_readonly=show_readonly)
        self._sync_primary_viewport()
        self._sync_hints()

    def set_roi(self, roi_norm: Sequence[float]) -> None:
        """程序更新主摄预览显示的站位 ROI（不触发用户编辑回调）。"""
        self.roi_overlay.set_roi(roi_norm)

    def _resized(self, role: str, event: Any) -> None:
        new_size = (event.width, event.height)
        changed = self._sizes[role] != new_size
        self._sizes[role] = new_size
        if role == PRIMARY:
            if changed and self._last_primary_pil is not None:
                self._render_primary_image()
            else:
                self._sync_primary_viewport()

    def _render_primary_image(self) -> None:
        if self._last_primary_pil is None:
            self._sync_primary_viewport()
            return
        cw, ch = self._sizes[PRIMARY]
        pil_primary = self._last_primary_pil
        if cw > 1 and ch > 1 and (pil_primary.width > cw or pil_primary.height > ch):
            pil_primary = pil_primary.copy()
            pil_primary.thumbnail((cw, ch), Image.Resampling.BILINEAR)
        photo = self._photos[PRIMARY] = ImageTk.PhotoImage(pil_primary, master=self.frame)
        self._primary_image_size = pil_primary.size
        self.primary_canvas.itemconfigure(self._primary_image_id, image=photo)
        self.primary_canvas.itemconfigure(self._primary_empty_id, text="")
        self._sync_primary_viewport()

    def _sync_primary_viewport(self) -> None:
        cw, ch = self._sizes[PRIMARY]
        if cw > 1 and ch > 1:
            self.primary_canvas.coords(self._primary_image_id, cw / 2.0, ch / 2.0)
            self.primary_canvas.itemconfigure(self._primary_image_id, anchor="center")
            self.primary_canvas.coords(self._primary_empty_id, cw / 2.0, ch / 2.0)
            self.primary_canvas.itemconfigure(self._primary_empty_id, anchor="center")
        else:
            self.primary_canvas.coords(self._primary_image_id, 0.0, 0.0)
            self.primary_canvas.itemconfigure(self._primary_image_id, anchor="nw")
            self.primary_canvas.coords(self._primary_empty_id, 0.0, 0.0)
            self.primary_canvas.itemconfigure(self._primary_empty_id, anchor="nw")
        self.roi_overlay.update_viewport(
            (cw, ch), self._primary_image_size, source_size=self._primary_source_size
        )

    def clear(self) -> None:
        """停流或异常结束时清理两路预览旧帧并恢复视角占位提示。"""
        self._last_primary_pil = None
        self._primary_image_size = None
        self._primary_source_size = None
        self._photos.clear()
        self.primary_canvas.itemconfigure(self._primary_image_id, image="")
        self.primary_canvas.itemconfigure(self._primary_empty_id, text=_empty_text(PRIMARY))
        self.labels[SECONDARY].configure(image="", text=_empty_text(SECONDARY))
        self._sync_primary_viewport()
        self._sync_hints()

    def _on_primary_press(self, event: Any) -> None:
        if self.roi_overlay.on_press(event.x, event.y):
            return
        self._clicked(PRIMARY)

    def _on_primary_drag(self, event: Any) -> None:
        self.roi_overlay.on_drag(event.x, event.y)

    def _on_primary_release(self, event: Any) -> None:
        self.roi_overlay.on_release(event.x, event.y)

    def _on_primary_motion(self, event: Any) -> None:
        self.roi_overlay.on_motion(event.x, event.y)

    def _clicked(self, role: str) -> None:
        if role == PRIMARY and self.roi_overlay.editable:
            return
        if role == SECONDARY and not self.dual_visible:
            return
        if self.on_click is not None:
            self.on_click(role)

    def set_dual_visible(self, visible: bool) -> None:
        """显示/隐藏第二预览，并同步清理不再使用的 grid 轨道。"""
        self.dual_visible = bool(visible)
        if visible:
            self.panes[SECONDARY].grid()
            self.set_layout(self.layout)
            self._sync_hints()
            return
        # 仅 grid_remove() 不会释放旧行/列权重，空轨道仍会挤占主预览；坐标和四个权重一起复位。
        self.layout = "stacked"
        self.panes[PRIMARY].grid_configure(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.panes[SECONDARY].grid_configure(row=1, column=0, sticky="nsew", padx=0, pady=0)
        self.panes[SECONDARY].grid_remove()
        self._weights(rows=(1, 0), columns=(1, 0))
        self._sync_hints()

    def set_layout(self, layout: str) -> None:
        """切换双摄布局：竖画面左右、其他情况上下。"""
        if layout not in LAYOUTS:
            raise ValueError(f"未知双摄预览布局：{layout}")
        self.layout = layout
        if not self.dual_visible:
            self.panes[PRIMARY].grid_configure(row=0, column=0, sticky="nsew", padx=0, pady=0)
            self._weights(rows=(1, 0), columns=(1, 0))
        elif layout == "side_by_side":
            self.panes[PRIMARY].grid_configure(row=0, column=0, sticky="nsew", padx=(0, 4), pady=0)
            self.panes[SECONDARY].grid_configure(
                row=0, column=1, sticky="nsew", padx=(4, 0), pady=0
            )
            self._weights(rows=(1, 0), columns=(1, 1))
        else:
            self.panes[PRIMARY].grid_configure(row=0, column=0, sticky="nsew", padx=0, pady=(0, 4))
            self.panes[SECONDARY].grid_configure(
                row=1, column=0, sticky="nsew", padx=0, pady=(4, 0)
            )
            self._weights(rows=(1, 1), columns=(1, 0))

    def _weights(self, *, rows: tuple[int, int], columns: tuple[int, int]) -> None:
        for index, weight in enumerate(rows):
            self.frame.rowconfigure(index, weight=weight)
        for index, weight in enumerate(columns):
            self.frame.columnconfigure(index, weight=weight)

    def show(self, images: dict[str, Any], sizes: dict[str, tuple[int, int]]) -> None:
        """显示一帧（各路 RGB 数组）；双摄按两路画面方向选择布局。"""
        if PRIMARY in images:
            self._last_primary_pil = Image.fromarray(images[PRIMARY])
            self._primary_source_size = sizes.get(PRIMARY)
            self._render_primary_image()
        if SECONDARY in images:
            photo2 = self._photos[SECONDARY] = ImageTk.PhotoImage(
                Image.fromarray(images[SECONDARY]), master=self.frame
            )
            self.labels[SECONDARY].configure(image=photo2, text="")
            layout = choose_dual_preview_layout(sizes[PRIMARY], sizes[SECONDARY])
            if layout != self.layout:
                self.set_layout(layout)
        self._sync_hints()
