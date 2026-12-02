# -*- coding: utf-8 -*-
"""实时预览画布上的站位 ROI 可视化叠加与几何坐标映射：支持拖拽框选、四边/四角微调与等比留白坐标转换。"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from tkinter import TclError
from typing import Any

from core.live import DEFAULT_ROI
from core.media import VIEW_LABELS

RoiNorm = tuple[float, float, float, float]
MIN_ROI_SIZE = 0.05

_HANDLE_RADIUS = 5.0
_HIT_TOLERANCE = 10.0
_CREATE_DRAG_MIN_PX = 4.0
_OVERLAY_TAG = "roi_overlay"

_CURSOR_BY_MODE = {
    "nw": "crosshair",
    "ne": "crosshair",
    "sw": "crosshair",
    "se": "crosshair",
    "n": "sb_v_double_arrow",
    "s": "sb_v_double_arrow",
    "w": "sb_h_double_arrow",
    "e": "sb_h_double_arrow",
    "move": "fleur",
    "create": "crosshair",
}


@dataclass(frozen=True)
class ImageViewport:
    """图像在预览画布上的实际显示区域（像素坐标系，含等比缩放留白偏移）。"""

    offset_x: float
    offset_y: float
    width: float
    height: float


def _finite_or(value: float, fallback: float) -> float:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else fallback


def compute_image_viewport(
    canvas_size: tuple[int | float, int | float],
    image_size: tuple[int | float, int | float] | None = None,
    *,
    source_size: tuple[int | float, int | float] | None = None,
) -> ImageViewport:
    """计算图像在画布内的实际显示矩形（居中留白）。无帧尺寸时占满画布。"""
    cw = max(0.0, float(canvas_size[0]))
    ch = max(0.0, float(canvas_size[1]))
    if cw <= 0.0 or ch <= 0.0:
        return ImageViewport(0.0, 0.0, 0.0, 0.0)
    if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
        iw, ih = float(image_size[0]), float(image_size[1])
        if iw <= cw and ih <= ch:
            vw, vh = iw, ih
        else:
            scale = min(cw / iw, ch / ih)
            vw, vh = iw * scale, ih * scale
        return ImageViewport((cw - vw) / 2.0, (ch - vh) / 2.0, vw, vh)
    if source_size is not None and source_size[0] > 0 and source_size[1] > 0:
        sw, sh = float(source_size[0]), float(source_size[1])
        scale = min(cw / sw, ch / sh)
        vw, vh = sw * scale, sh * scale
        return ImageViewport((cw - vw) / 2.0, (ch - vh) / 2.0, vw, vh)
    return ImageViewport(0.0, 0.0, cw, ch)


def _clamp_span(a: float, b: float, min_span: float) -> tuple[float, float]:
    lo = min(max(0.0, a), 1.0)
    hi = min(max(0.0, b), 1.0)
    if lo > hi:
        lo, hi = hi, lo
    if hi - lo < min_span:
        if lo + min_span <= 1.0:
            hi = lo + min_span
        else:
            hi = 1.0
            lo = max(0.0, 1.0 - min_span)
    return lo, hi


def clamp_roi_norm(roi: Sequence[float], *, min_size: float = MIN_ROI_SIZE) -> RoiNorm:
    """将 ROI 归一化坐标裁剪到 [0, 1] 并保证宽高不小于 ``min_size``。"""
    if len(roi) < 4:
        return DEFAULT_ROI
    min_span = min(max(0.01, float(min_size)), 1.0)
    x0 = _finite_or(roi[0], DEFAULT_ROI[0])
    y0 = _finite_or(roi[1], DEFAULT_ROI[1])
    x1 = _finite_or(roi[2], DEFAULT_ROI[2])
    y1 = _finite_or(roi[3], DEFAULT_ROI[3])
    nx0, nx1 = _clamp_span(x0, x1, min_span)
    ny0, ny1 = _clamp_span(y0, y1, min_span)
    return (nx0, ny0, nx1, ny1)


def roi_norm_to_canvas(
    roi: Sequence[float], viewport: ImageViewport
) -> tuple[float, float, float, float]:
    """将归一化 ROI ``(x0, y0, x1, y1)`` 映射到预览画布像素矩形 ``(cx0, cy0, cx1, cy1)``。"""
    x0, y0, x1, y1 = clamp_roi_norm(roi, min_size=0.01)
    return (
        viewport.offset_x + x0 * viewport.width,
        viewport.offset_y + y0 * viewport.height,
        viewport.offset_x + x1 * viewport.width,
        viewport.offset_y + y1 * viewport.height,
    )


def canvas_point_to_norm(
    x: float, y: float, viewport: ImageViewport, *, clamp: bool = True
) -> tuple[float, float]:
    """将画布像素坐标 ``(x, y)`` 逆映射回原图归一化坐标 ``(nx, ny)``。"""
    nx = (float(x) - viewport.offset_x) / viewport.width if viewport.width > 0.0 else 0.0
    ny = (float(y) - viewport.offset_y) / viewport.height if viewport.height > 0.0 else 0.0
    if clamp:
        nx = min(max(0.0, nx), 1.0)
        ny = min(max(0.0, ny), 1.0)
    return (nx, ny)


def canvas_rect_to_roi_norm(
    rect: Sequence[float], viewport: ImageViewport, *, min_size: float = MIN_ROI_SIZE
) -> RoiNorm:
    """将画布像素矩形 ``(cx0, cy0, cx1, cy1)`` 逆映射为合法归一化 ROI。"""
    nx0, ny0 = canvas_point_to_norm(rect[0], rect[1], viewport, clamp=True)
    nx1, ny1 = canvas_point_to_norm(rect[2], rect[3], viewport, clamp=True)
    return clamp_roi_norm((nx0, ny0, nx1, ny1), min_size=min_size)


def hit_test_roi_handle(
    px: float,
    py: float,
    rect_px: Sequence[float],
    *,
    tolerance: float = _HIT_TOLERANCE,
) -> str:
    """命中测试：优先四角，其次四边，再次框内移动，其余区域返回 ``create``。"""
    x0, y0, x1, y1 = float(rect_px[0]), float(rect_px[1]), float(rect_px[2]), float(rect_px[3])
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    corners = (
        ("nw", x0, y0),
        ("ne", x1, y0),
        ("sw", x0, y1),
        ("se", x1, y1),
    )
    for name, cx, cy in corners:
        if math.hypot(px - cx, py - cy) <= tolerance:
            return name
    in_x = (x0 - tolerance) <= px <= (x1 + tolerance)
    in_y = (y0 - tolerance) <= py <= (y1 + tolerance)
    if in_x and abs(py - y0) <= tolerance:
        return "n"
    if in_x and abs(py - y1) <= tolerance:
        return "s"
    if in_y and abs(px - x0) <= tolerance:
        return "w"
    if in_y and abs(px - x1) <= tolerance:
        return "e"
    if x0 <= px <= x1 and y0 <= py <= y1:
        return "move"
    return "create"


def apply_roi_drag(
    mode: str,
    anchor_roi: RoiNorm,
    start_norm: tuple[float, float],
    current_norm: tuple[float, float],
    *,
    min_size: float = MIN_ROI_SIZE,
) -> RoiNorm:
    """根据拖拽模式计算新归一化 ROI，严守边界 [0, 1] 与最小框约束。"""
    min_span = min(max(0.01, float(min_size)), 1.0)
    ax0, ay0, ax1, ay1 = clamp_roi_norm(anchor_roi, min_size=min_span)
    cx = min(max(0.0, float(current_norm[0])), 1.0)
    cy = min(max(0.0, float(current_norm[1])), 1.0)
    if mode == "create":
        sx = min(max(0.0, float(start_norm[0])), 1.0)
        sy = min(max(0.0, float(start_norm[1])), 1.0)
        return clamp_roi_norm((sx, sy, cx, cy), min_size=min_span)
    if mode == "move":
        w, h = ax1 - ax0, ay1 - ay0
        dx = cx - float(start_norm[0])
        dy = cy - float(start_norm[1])
        nx0 = min(max(0.0, ax0 + dx), 1.0 - w)
        ny0 = min(max(0.0, ay0 + dy), 1.0 - h)
        return (nx0, ny0, nx0 + w, ny0 + h)
    nx0, ny0, nx1, ny1 = ax0, ay0, ax1, ay1
    if "w" in mode:
        nx0 = min(cx, ax1 - min_span)
    if "e" in mode:
        nx1 = max(cx, ax0 + min_span)
    if "n" in mode:
        ny0 = min(cy, ay1 - min_span)
    if "s" in mode:
        ny1 = max(cy, ay0 + min_span)
    return clamp_roi_norm((nx0, ny0, nx1, ny1), min_size=min_span)


class RoiOverlay:
    """挂接在主摄预览 ``Canvas`` 上的站位黄框可视化绘制与鼠标拖拽编辑器。"""

    def __init__(self, canvas: Any, *, min_size: float = MIN_ROI_SIZE) -> None:
        self._canvas = canvas
        self._min_size = float(min_size)
        self._editable = False
        self._show_readonly = False
        self._roi_norm: RoiNorm = DEFAULT_ROI
        self._on_change: Callable[[RoiNorm], None] | None = None
        self._viewport = ImageViewport(0.0, 0.0, 0.0, 0.0)
        self._drag_mode: str | None = None
        self._drag_start_px = (0.0, 0.0)
        self._drag_start_norm = (0.0, 0.0)
        self._drag_anchor_roi: RoiNorm = DEFAULT_ROI
        self._did_drag = False

    @property
    def editable(self) -> bool:
        return self._editable

    @property
    def visible(self) -> bool:
        return self._editable or self._show_readonly

    @property
    def roi_norm(self) -> RoiNorm:
        return self._roi_norm

    @property
    def viewport(self) -> ImageViewport:
        return self._viewport

    def set_editable(
        self,
        enabled: bool,
        roi_norm: Sequence[float] = DEFAULT_ROI,
        on_change: Callable[[RoiNorm], None] | None = None,
        *,
        show_readonly: bool = False,
    ) -> None:
        """开启/关闭黄框交互编辑模式，并同步更新画布绘制与鼠标手势。"""
        self._editable = bool(enabled)
        self._show_readonly = bool(show_readonly)
        self._roi_norm = clamp_roi_norm(roi_norm, min_size=self._min_size)
        self._on_change = on_change if self._editable else None
        self._drag_mode = None
        self._did_drag = False
        self._apply_cursor("crosshair" if self._editable else "hand2")
        self.redraw()

    def set_roi(self, roi_norm: Sequence[float]) -> None:
        """更新当前显示的归一化 ROI（不触发 ``on_change`` 回调）。"""
        self._roi_norm = clamp_roi_norm(roi_norm, min_size=self._min_size)
        self.redraw()

    def update_viewport(
        self,
        canvas_size: tuple[int | float, int | float],
        image_size: tuple[int | float, int | float] | None = None,
        *,
        source_size: tuple[int | float, int | float] | None = None,
    ) -> None:
        """同步预览画布与缩放图像视口尺寸，并按需重绘黄框。"""
        self._viewport = compute_image_viewport(canvas_size, image_size, source_size=source_size)
        if self.visible:
            self.redraw()

    def redraw(self) -> None:
        """重绘黄框、四角手柄与坐标提示；关闭显示时清空叠加层。"""
        self._canvas.delete(_OVERLAY_TAG)
        if not self.visible or self._viewport.width <= 1.0 or self._viewport.height <= 1.0:
            return
        x0, y0, x1, y1 = roi_norm_to_canvas(self._roi_norm, self._viewport)
        # 黄色半透明遮罩 + 深色底边 + 黄色虚线主框，确保亮暗画面下都醒目
        self._canvas.create_rectangle(
            x0, y0, x1, y1, fill="#FACC15", stipple="gray12", outline="", tags=_OVERLAY_TAG
        )
        self._canvas.create_rectangle(x0, y0, x1, y1, outline="#111827", width=3, tags=_OVERLAY_TAG)
        self._canvas.create_rectangle(
            x0, y0, x1, y1, outline="#FACC15", width=2, dash=(6, 4), tags=_OVERLAY_TAG
        )
        if self._editable:
            r = _HANDLE_RADIUS
            for hx, hy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                self._canvas.create_rectangle(
                    hx - r,
                    hy - r,
                    hx + r,
                    hy + r,
                    fill="#FACC15",
                    outline="#111827",
                    width=1,
                    tags=_OVERLAY_TAG,
                )
        label_y = max(12.0, y0 - 12.0)
        label_x = max(6.0, x0)
        roi = self._roi_norm
        suffix = " · 拖拽框选或调边角" if self._editable else ""
        text = (
            f"{VIEW_LABELS['front']}站位 ROI "
            f"({roi[0]:.2f}, {roi[1]:.2f})-({roi[2]:.2f}, {roi[3]:.2f}){suffix}"
        )
        text_id = self._canvas.create_text(
            label_x + 4.0,
            label_y,
            text=text,
            anchor="w",
            fill="#FDE047",
            font=("Microsoft YaHei UI", 8, "bold"),
            tags=_OVERLAY_TAG,
        )
        bbox = self._canvas.bbox(text_id)
        if bbox and len(bbox) == 4:
            bg_id = self._canvas.create_rectangle(
                bbox[0] - 4,
                bbox[1] - 2,
                bbox[2] + 4,
                bbox[3] + 2,
                fill="#111827",
                outline="#FACC15",
                width=1,
                tags=_OVERLAY_TAG,
            )
            self._canvas.tag_lower(bg_id, text_id)
        self._canvas.tag_raise(_OVERLAY_TAG)

    def _viewport_ready(self) -> bool:
        return self._viewport.width > 1.0 and self._viewport.height > 1.0

    def on_press(self, x: float, y: float) -> bool:
        """处理画布左键按下；编辑开启时返回 True 并拦截旋转点击。"""
        if not self._editable:
            return False
        if not self._viewport_ready():
            self._drag_mode = None
            self._did_drag = False
            return True
        rect_px = roi_norm_to_canvas(self._roi_norm, self._viewport)
        self._drag_mode = hit_test_roi_handle(x, y, rect_px)
        self._drag_start_px = (float(x), float(y))
        self._drag_start_norm = canvas_point_to_norm(x, y, self._viewport, clamp=True)
        self._drag_anchor_roi = self._roi_norm
        self._did_drag = False
        self._apply_cursor(_CURSOR_BY_MODE.get(self._drag_mode, "crosshair"))
        return True

    def on_drag(self, x: float, y: float) -> None:
        """处理画布拖拽移动，实时刷新黄框预览。"""
        if not self._editable or self._drag_mode is None or not self._viewport_ready():
            return
        if (
            not self._did_drag
            and math.hypot(x - self._drag_start_px[0], y - self._drag_start_px[1])
            < _CREATE_DRAG_MIN_PX
        ):
            return
        self._did_drag = True
        current_norm = canvas_point_to_norm(x, y, self._viewport, clamp=True)
        self._roi_norm = apply_roi_drag(
            self._drag_mode,
            self._drag_anchor_roi,
            self._drag_start_norm,
            current_norm,
            min_size=self._min_size,
        )
        self.redraw()

    def on_release(self, x: float, y: float) -> bool:
        """处理鼠标释放：完成编辑并在框体有效更新后触发 ``on_change``。"""
        if not self._editable or self._drag_mode is None:
            return False
        if self._viewport_ready() and (
            self._did_drag
            or math.hypot(x - self._drag_start_px[0], y - self._drag_start_px[1])
            >= _CREATE_DRAG_MIN_PX
        ):
            self.on_drag(x, y)
        changed = self._did_drag and any(
            abs(a - b) > 1e-9 for a, b in zip(self._roi_norm, self._drag_anchor_roi)
        )
        self._drag_mode = None
        self._did_drag = False
        self.on_motion(x, y)
        if changed and self._on_change is not None:
            self._on_change(self._roi_norm)
        return True

    def on_motion(self, x: float, y: float) -> None:
        """编辑模式下随悬停位置切换光标提示。"""
        if not self._editable or not self._viewport_ready():
            return
        rect_px = roi_norm_to_canvas(self._roi_norm, self._viewport)
        mode = hit_test_roi_handle(x, y, rect_px)
        self._apply_cursor(_CURSOR_BY_MODE.get(mode, "crosshair"))

    def _apply_cursor(self, cursor: str) -> None:
        try:
            self._canvas.configure(cursor=cursor)
        except TclError:
            try:
                self._canvas.configure(cursor="crosshair" if self._editable else "hand2")
            except TclError:
                return


__all__ = [
    "ImageViewport",
    "MIN_ROI_SIZE",
    "RoiNorm",
    "RoiOverlay",
    "apply_roi_drag",
    "canvas_point_to_norm",
    "canvas_rect_to_roi_norm",
    "clamp_roi_norm",
    "compute_image_viewport",
    "hit_test_roi_handle",
    "roi_norm_to_canvas",
]
