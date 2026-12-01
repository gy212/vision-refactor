# -*- coding: utf-8 -*-
"""实时预览站位黄框 ROI 的几何坐标映射、边界约束、拖拽编辑与旋转兼容测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


def test_compute_image_viewport_handles_exact_letterbox_pillarbox_and_empty(headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay") as ((roi_mod,), _tcl_error):
        compute_image_viewport = roi_mod.compute_image_viewport
        ImageViewport = roi_mod.ImageViewport

        # 1. 宽高完全一致：零偏移占满
        assert compute_image_viewport((800, 600), (800, 600)) == ImageViewport(
            0.0, 0.0, 800.0, 600.0
        )

        # 2. 横向视频在正方形画布居中（上下留白 letterbox）
        vp_letter = compute_image_viewport((800, 800), source_size=(1920, 1080))
        assert vp_letter.offset_x == pytest.approx(0.0)
        assert vp_letter.offset_y == pytest.approx(175.0)
        assert vp_letter.width == pytest.approx(800.0)
        assert vp_letter.height == pytest.approx(450.0)

        # 3. 竖向或方形缩放帧在宽画布居中（左右留白 pillarbox）
        vp_pillar = compute_image_viewport((1200, 600), image_size=(600, 600))
        assert vp_pillar.offset_x == pytest.approx(300.0)
        assert vp_pillar.offset_y == pytest.approx(0.0)
        assert vp_pillar.width == pytest.approx(600.0)
        assert vp_pillar.height == pytest.approx(600.0)

        # 4. 已渲染图像超出画布时按比例缩小居中
        vp_oversize = compute_image_viewport((400, 400), image_size=(800, 400))
        assert vp_oversize == ImageViewport(0.0, 100.0, 400.0, 200.0)

        # 5. 无帧时占满画布；画布未布局时退回零视口
        assert compute_image_viewport((640, 480)) == ImageViewport(0.0, 0.0, 640.0, 480.0)
        assert compute_image_viewport((0, 0), image_size=(640, 480)) == ImageViewport(
            0.0, 0.0, 0.0, 0.0
        )


def test_roi_norm_and_canvas_roundtrip_under_letterbox_and_pillarbox(headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay") as ((roi_mod,), _tcl_error):
        vp = roi_mod.compute_image_viewport((1000, 800), source_size=(1600, 800))
        assert vp == roi_mod.ImageViewport(0.0, 150.0, 1000.0, 500.0)

        roi = (0.2, 0.1, 0.8, 0.9)
        rect = roi_mod.roi_norm_to_canvas(roi, vp)
        assert rect == pytest.approx((200.0, 200.0, 800.0, 600.0))
        assert roi_mod.canvas_rect_to_roi_norm(rect, vp) == pytest.approx(roi)

        # 点在留白外侧时自动钳位到 [0, 1] 图像边界
        assert roi_mod.canvas_point_to_norm(-50.0, 50.0, vp) == (0.0, 0.0)
        assert roi_mod.canvas_point_to_norm(1200.0, 790.0, vp) == (1.0, 1.0)
        # clamp=False 允许观察真实越界归一化坐标
        nx, ny = roi_mod.canvas_point_to_norm(500.0, 50.0, vp, clamp=False)
        assert nx == pytest.approx(0.5)
        assert ny == pytest.approx(-0.2)

        # 留白跨过整段画面时逆映射仍精准回原值
        vp_pillar = roi_mod.compute_image_viewport((1200, 600), image_size=(600, 600))
        rect_p = roi_mod.roi_norm_to_canvas((0.25, 0.25, 0.75, 0.75), vp_pillar)
        assert rect_p == pytest.approx((450.0, 150.0, 750.0, 450.0))
        assert roi_mod.canvas_rect_to_roi_norm(rect_p, vp_pillar) == pytest.approx(
            (0.25, 0.25, 0.75, 0.75)
        )


def test_clamp_roi_norm_enforces_bounds_ordering_and_min_size(headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay") as ((roi_mod,), _tcl_error):
        # 反向坐标自动纠正
        assert roi_mod.clamp_roi_norm((0.8, 0.9, 0.2, 0.1)) == pytest.approx((0.2, 0.1, 0.8, 0.9))
        # 过小尺寸按 min_size 扩张且贴近右/下边界时向左/上回退
        small_mid = roi_mod.clamp_roi_norm((0.5, 0.5, 0.51, 0.52))
        assert small_mid[2] - small_mid[0] >= roi_mod.MIN_ROI_SIZE
        assert small_mid[3] - small_mid[1] >= roi_mod.MIN_ROI_SIZE
        small_corner = roi_mod.clamp_roi_norm((0.99, 0.99, 1.2, 1.2))
        assert small_corner == pytest.approx((0.95, 0.95, 1.0, 1.0))
        # 非有限值回退默认 ROI
        nan_roi = roi_mod.clamp_roi_norm((math.nan, 0.1, 0.8, 0.9))
        assert 0.0 <= nan_roi[0] < nan_roi[2] <= 1.0


def test_hit_test_and_drag_resize_move_and_create(headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay") as ((roi_mod,), _tcl_error):
        rect = (100.0, 100.0, 300.0, 400.0)
        assert roi_mod.hit_test_roi_handle(102.0, 102.0, rect) == "nw"
        assert roi_mod.hit_test_roi_handle(298.0, 102.0, rect) == "ne"
        assert roi_mod.hit_test_roi_handle(102.0, 398.0, rect) == "sw"
        assert roi_mod.hit_test_roi_handle(298.0, 398.0, rect) == "se"
        assert roi_mod.hit_test_roi_handle(200.0, 101.0, rect) == "n"
        assert roi_mod.hit_test_roi_handle(200.0, 399.0, rect) == "s"
        assert roi_mod.hit_test_roi_handle(101.0, 250.0, rect) == "w"
        assert roi_mod.hit_test_roi_handle(299.0, 250.0, rect) == "e"
        assert roi_mod.hit_test_roi_handle(200.0, 250.0, rect) == "move"
        assert roi_mod.hit_test_roi_handle(20.0, 20.0, rect) == "create"

        anchor = (0.2, 0.2, 0.6, 0.8)
        # 拖动西北角超过对角时不得翻转，锚点保持在 (0.6, 0.8)，尺寸满足 >= 0.05
        shrunk = roi_mod.apply_roi_drag("nw", anchor, (0.2, 0.2), (0.9, 0.95))
        assert shrunk == pytest.approx((0.55, 0.75, 0.6, 0.8))

        # 拖动东边向内/向外微调
        resized_e = roi_mod.apply_roi_drag("e", anchor, (0.6, 0.5), (0.85, 0.5))
        assert resized_e == pytest.approx((0.2, 0.2, 0.85, 0.8))

        # 拖动南边
        resized_s = roi_mod.apply_roi_drag("s", anchor, (0.4, 0.8), (0.4, 0.92))
        assert resized_s == pytest.approx((0.2, 0.2, 0.6, 0.92))

        # 平移移动保持宽高不变且受限于 [0, 1]
        moved = roi_mod.apply_roi_drag("move", anchor, (0.3, 0.4), (0.9, 0.9))
        assert moved[2] - moved[0] == pytest.approx(0.4)
        assert moved[3] - moved[1] == pytest.approx(0.6)
        assert moved == pytest.approx((0.6, 0.4, 1.0, 1.0))

        # 从右下向左上反向拖拽框选新区域
        created = roi_mod.apply_roi_drag("create", anchor, (0.7, 0.7), (0.3, 0.2))
        assert created == pytest.approx((0.3, 0.2, 0.7, 0.7))


class _FakeCanvas:
    """有状态的无头 Canvas 替身：记录图像、矩形、文字、绑定与光标。"""

    def __init__(self, *, width: int = 800, height: int = 600) -> None:
        self.width = width
        self.height = height
        self.next_id = 1
        self.items: dict[int, dict[str, Any]] = {}
        self.bindings: dict[str, Any] = {}
        self.attrs: dict[str, Any] = {}
        self.grid_calls: list[dict[str, Any]] = []
        self.visible = True

    def configure(self, **kw: Any) -> None:
        self.attrs.update(kw)

    def cget(self, key: str) -> Any:
        return self.attrs.get(key)

    def bind(self, seq: str, fn: Any) -> None:
        self.bindings[seq] = fn

    def grid(self, **kw: Any) -> None:
        self.visible = True
        if kw:
            self.grid_calls.append(kw)

    def grid_configure(self, **kw: Any) -> None:
        self.grid_calls.append(kw)

    def grid_remove(self) -> None:
        self.visible = False

    def create_image(self, x: float, y: float, **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": "image", "coords": (x, y), **kw}
        return iid

    def create_rectangle(self, x0: float, y0: float, x1: float, y1: float, **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": "rect", "coords": (x0, y0, x1, y1), **kw}
        return iid

    def create_text(self, x: float, y: float, **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": "text", "coords": (x, y), **kw}
        return iid

    def coords(self, iid: int, *args: float) -> None:
        if iid in self.items:
            self.items[iid]["coords"] = args

    def itemconfigure(self, iid: int, **kw: Any) -> None:
        if iid in self.items:
            self.items[iid].update(kw)

    def delete(self, tag: str) -> None:
        for iid in [k for k, v in self.items.items() if v.get("tags") == tag]:
            del self.items[iid]

    def bbox(self, iid: int) -> tuple[int, int, int, int] | None:
        item = self.items.get(iid)
        if not item:
            return None
        x, y = item["coords"][:2]
        return (int(x), int(y) - 8, int(x) + 120, int(y) + 8)

    def tag_lower(self, *_args: Any) -> None:
        return None

    def tag_raise(self, *_args: Any) -> None:
        return None


def test_roi_overlay_draws_handles_and_preserves_rotation_click_when_disabled(headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay") as ((roi_mod,), _tcl_error):
        canvas = _FakeCanvas(width=800, height=600)
        overlay = roi_mod.RoiOverlay(canvas)
        overlay.update_viewport((800, 600), image_size=(800, 450))

        # 初始未开启：不绘制黄框，点击不拦截
        assert not overlay.editable
        assert overlay.on_press(400, 300) is False
        assert [v for v in canvas.items.values() if v.get("tags") == "roi_overlay"] == []

        # 开启编辑：绘制半透明底+深色底边+虚线黄框+4个手柄+坐标提示文字+背景框 = 9 项
        changed: list[tuple[float, float, float, float]] = []
        overlay.set_editable(True, (0.2, 0.1, 0.8, 0.9), on_change=changed.append)
        assert overlay.editable
        overlay_items = [v for v in canvas.items.values() if v.get("tags") == "roi_overlay"]
        assert len(overlay_items) == 9
        text_items = [v for v in overlay_items if v["kind"] == "text"]
        assert len(text_items) == 1
        assert "0.20, 0.10" in text_items[0]["text"]
        assert canvas.cget("cursor") == "crosshair"

        # 编辑期意外在框外轻点（< 4px）不篡改原有 ROI 且不触发回调
        assert overlay.on_press(10, 10) is True
        assert overlay.on_release(11, 11) is True
        assert overlay.roi_norm == pytest.approx((0.2, 0.1, 0.8, 0.9))
        assert changed == []

        # 拖拽右下角（0.8*800=640, 75+0.9*450=480）向内缩到 (0.7, 0.8) -> (560, 435)
        assert overlay.on_press(640, 480) is True
        overlay.on_drag(560, 435)
        assert overlay.roi_norm == pytest.approx((0.2, 0.1, 0.7, 0.8))
        assert overlay.on_release(560, 435) is True
        assert len(changed) == 1
        assert changed[-1] == pytest.approx((0.2, 0.1, 0.7, 0.8))

        # 在空白处拖拽 >= 4px 框选新区域
        overlay.on_press(80, 75 + 45)  # (0.1, 0.1)
        overlay.on_drag(400, 75 + 225)  # (0.5, 0.5)
        overlay.on_release(400, 75 + 225)
        assert len(changed) == 2
        assert changed[-1] == pytest.approx((0.1, 0.1, 0.5, 0.5))

        # 关闭编辑但保留只读黄框显示：无手柄（仅 5 项），点击不拦截
        overlay.set_editable(False, (0.1, 0.1, 0.5, 0.5), show_readonly=True)
        assert not overlay.editable
        assert overlay.visible
        assert canvas.cget("cursor") == "hand2"
        ro_items = [v for v in canvas.items.values() if v.get("tags") == "roi_overlay"]
        assert len(ro_items) == 5
        assert overlay.on_press(100, 100) is False

        # 完全关闭：清空全部叠加项
        overlay.set_editable(False)
        assert not overlay.visible
        assert [v for v in canvas.items.values() if v.get("tags") == "roi_overlay"] == []


def test_preview_surface_roi_edit_vs_click_rotation_in_headless_tk(monkeypatch, headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay", "apps.tk.views.preview_surface") as (
        (_roi_mod, prev_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(prev_mod, tcl_error=tcl_error)
        canvases: list[_FakeCanvas] = []

        def make_canvas(parent=None, **_kw):
            c = _FakeCanvas(width=800, height=600)
            canvases.append(c)
            return c

        monkeypatch.setattr(prev_mod, "Canvas", make_canvas)
        monkeypatch.setattr(
            prev_mod.ImageTk,
            "PhotoImage",
            lambda img, **_kw: SimpleNamespace(width=img.width, height=img.height),
        )

        rotations: list[str] = []
        roi_updates: list[tuple[float, float, float, float]] = []
        root = headless_tk.widget(tcl_error=tcl_error)
        surface = prev_mod.PreviewSurface(root, on_click=rotations.append)
        canvas = canvases[0]

        # 模拟布局尺寸并送入一帧 16:9 画面
        canvas.bindings["<Configure>"](SimpleNamespace(width=800, height=600))
        frame_rgb = np.zeros((450, 800, 3), dtype=np.uint8)
        surface.show({"primary": frame_rgb}, {"primary": (1920, 1080)})
        assert surface.size_of("primary") == (800, 600)

        # 未启用 ROI 编辑时点击主预览仍触发顺时针旋转回调
        canvas.bindings["<ButtonPress-1>"](SimpleNamespace(x=400, y=300))
        assert rotations == ["primary"]

        # 启用 ROI 编辑后点击/拖拽主预览只更新 ROI，不触发旋转
        surface.set_roi_editable(True, (0.2, 0.2, 0.8, 0.8), on_change=roi_updates.append)
        # viewport offset_y=75, h=450 -> (0.2, 0.2) 对应 (160, 165)
        canvas.bindings["<ButtonPress-1>"](SimpleNamespace(x=160, y=165))
        canvas.bindings["<B1-Motion>"](SimpleNamespace(x=240, y=210))  # (0.3, 0.3)
        canvas.bindings["<ButtonRelease-1>"](SimpleNamespace(x=240, y=210))
        assert rotations == ["primary"]
        assert len(roi_updates) == 1
        assert roi_updates[0] == pytest.approx((0.3, 0.3, 0.8, 0.8))

        # 退出编辑后恢复点击旋转
        surface.set_roi_editable(False)
        canvas.bindings["<ButtonPress-1>"](SimpleNamespace(x=400, y=300))
        assert rotations == ["primary", "primary"]


def test_p1_28_roi_zero_viewport_tap_guard_and_paused_frame_resize_redraw(monkeypatch, headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay", "apps.tk.views.preview_surface") as (
        (roi_mod, prev_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(prev_mod, tcl_error=tcl_error)
        canvases: list[_FakeCanvas] = []
        photos: list[tuple[int, int]] = []

        def make_canvas(parent=None, **_kw):
            c = _FakeCanvas(width=0, height=0)
            canvases.append(c)
            return c

        monkeypatch.setattr(prev_mod, "Canvas", make_canvas)
        monkeypatch.setattr(
            prev_mod.ImageTk,
            "PhotoImage",
            lambda img, **_kw: photos.append((img.width, img.height))
            or SimpleNamespace(width=img.width, height=img.height),
        )

        # 1) 零视口（未完成首次 <Configure>）拖拽完全拦截，绝不覆毁为 (0, 0, 0.05, 0.05)
        changes: list[tuple[float, float, float, float]] = []
        zero_canvas = _FakeCanvas(width=0, height=0)
        ov0 = roi_mod.RoiOverlay(zero_canvas)
        ov0.update_viewport((0, 0))
        init_roi = (0.2, 0.2, 0.8, 0.8)
        ov0.set_editable(True, init_roi, on_change=changes.append)
        assert ov0.on_press(5, 5) is True  # 编辑态消费旋转点击，但禁止零视口拖拽改坐标
        ov0.on_drag(40, 40)
        ov0.on_release(40, 40)
        assert ov0.roi_norm == init_roi and changes == []

        # 2) 有效视口下：边角 (168, 128) / 框内 (400, 300) 原地轻点（移动 <4px）零坐标跳变、零回调
        live_canvas = _FakeCanvas(width=800, height=600)
        ov = roi_mod.RoiOverlay(live_canvas)
        ov.update_viewport((800, 600), image_size=(800, 600))
        ov.set_editable(True, (0.21, 0.2133, 0.8, 0.8), on_change=changes.append)
        ov.on_press(168, 128)  # 对准 nw 角点附近原地松手
        ov.on_drag(169, 128)
        ov.on_release(169, 128)
        ov.on_press(400, 300)  # 框内原地轻点
        ov.on_release(400, 300)
        assert ov.roi_norm == (0.21, 0.2133, 0.8, 0.8) and changes == []

        # 3) PreviewSurface 停帧不再投喂新帧时，窗口缩窗 (<Configure>) 自动重缩放重绘缓存帧并对齐黄框
        root = headless_tk.widget(tcl_error=tcl_error)
        surface = prev_mod.PreviewSurface(root)
        p_canvas = canvases[0]
        p_canvas.width, p_canvas.height = 800, 600
        p_canvas.bindings["<Configure>"](SimpleNamespace(width=800, height=600))
        surface.show({"primary": np.zeros((450, 800, 3), dtype=np.uint8)}, {"primary": (800, 450)})
        surface.set_roi_editable(True, (0.2, 0.2, 0.8, 0.8), show_readonly=True)
        photos.clear()
        p_canvas.width, p_canvas.height = 400, 300
        p_canvas.bindings["<Configure>"](SimpleNamespace(width=400, height=300))
        assert photos == [(400, 225)]
        rect = next(
            v
            for v in p_canvas.items.values()
            if v["kind"] == "rect" and v.get("tags") == "roi_overlay"
        )
        # 新视口：offset=(0, 37.5), w=400, h=225 -> y0 = 37.5 + 0.2*225 = 82.5, x0 = 80.0
        assert rect["coords"] == pytest.approx((80.0, 82.5, 320.0, 217.5))
