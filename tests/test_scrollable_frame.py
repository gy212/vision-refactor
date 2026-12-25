# -*- coding: utf-8 -*-
"""共享 ``ScrollableFrame`` 容器与 ``wheel_scroll_units`` 滚轮换算单元测试。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.tk_headless_doubles import (
    FakeWidget,
    HeadlessTclError,
    headless_tk,
    isolated_tk_import_env,
)

__all__ = ["headless_tk"]


class _RecordingWidget(FakeWidget):
    """记录 bind / bind_all / unbind_all / yview_scroll / itemconfigure 调用的无头控件替身。"""

    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.bindings: dict[str, Any] = {}
        self.all_bindings: dict[str, Any] = {}
        self.unbound_all: list[str] = []
        self.scroll_calls: list[tuple[int, str]] = []
        self.item_configs: list[tuple[int, dict[str, Any]]] = []
        self.bbox_value: Any = (0, 0, 200, 480)
        self.fail_unbind_on_dead = False

    def bind(self, seq: str, fn: Any, **_kwargs: Any) -> str:
        self.bindings[seq] = fn
        return f"bind-{seq}"

    def bind_all(self, seq: str, fn: Any, **_kwargs: Any) -> str:
        self._require_alive("cannot bind_all on destroyed widget")
        self.all_bindings[seq] = fn
        return f"bind-all-{seq}"

    def unbind_all(self, seq: str) -> None:
        self.unbound_all.append(seq)
        if self.fail_unbind_on_dead and not self.alive:
            self._raise_destroyed("cannot unbind_all on destroyed widget")
        self.all_bindings.pop(seq, None)

    def yview_scroll(self, units: int, what: str) -> None:
        self._require_alive("cannot scroll destroyed canvas")
        self.scroll_calls.append((units, what))

    def bbox(self, *_args: Any) -> Any:
        return self.bbox_value

    def itemconfigure(self, item_id: int, **kwargs: Any) -> None:
        self.item_configs.append((item_id, dict(kwargs)))


def test_wheel_scroll_units_handles_windows_linux_small_delta_and_noop(headless_tk):
    with headless_tk.modules("apps.tk.views.widgets") as ((widgets_mod,), _tcl_error):
        units = widgets_mod.wheel_scroll_units
        assert units(SimpleNamespace(delta=120)) == -1
        assert units(SimpleNamespace(delta=240)) == -2
        assert units(SimpleNamespace(delta=-120)) == 1
        assert units(SimpleNamespace(delta=-360)) == 3
        assert units(SimpleNamespace(delta=60)) == -1
        assert units(SimpleNamespace(delta=-60)) == 1
        assert units(SimpleNamespace(delta=1)) == -1
        assert units(SimpleNamespace(delta=-1)) == 1
        assert units(SimpleNamespace(delta=0, num=4)) == -1
        assert units(SimpleNamespace(delta=0, num=5)) == 1
        assert units(SimpleNamespace(num=4)) == -1
        assert units(SimpleNamespace(num=5)) == 1
        assert units(SimpleNamespace(delta=0, num=None)) == 0
        assert units(SimpleNamespace()) == 0


def test_scrollable_frame_hover_bindings_resize_and_tcl_error_teardown(headless_tk):
    with headless_tk.modules("apps.tk.views.widgets") as ((widgets_mod,), tcl_error):
        parent = _RecordingWidget(tcl_error=tcl_error)

        def _make_widget(master: Any = None, **kwargs: Any) -> _RecordingWidget:
            return _RecordingWidget(master, tcl_error=tcl_error, **kwargs)

        sf = widgets_mod.ScrollableFrame(
            parent,
            canvas_width=360,
            content_padding=(0, 0, 8, 0),
            frame_cls=_make_widget,
            canvas_cls=_make_widget,
            scrollbar_cls=_make_widget,
        )

        assert sf.canvas.cget("width") == 360
        assert sf.content.cget("padding") == (0, 0, 8, 0)

        # 内容区 Configure 同步 scrollregion，空 bbox 时回退 (0, 0, 0, 0)
        sf.content.bindings["<Configure>"](SimpleNamespace())
        assert sf.canvas.cget("scrollregion") == (0, 0, 200, 480)
        sf.canvas.bbox_value = None
        sf.content.bindings["<Configure>"](SimpleNamespace())
        assert sf.canvas.cget("scrollregion") == (0, 0, 0, 0)

        # Canvas Configure 同步内嵌窗口宽度
        sf.canvas.bindings["<Configure>"](SimpleNamespace(width=470))
        assert sf.canvas.item_configs[-1] == (1, {"width": 470})

        # 指针进入容器绑定全部三类滚轮事件
        sf.container.bindings["<Enter>"](SimpleNamespace())
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            assert seq in sf.canvas.all_bindings

        wheel_cb = sf.canvas.all_bindings["<MouseWheel>"]
        wheel_cb(SimpleNamespace(delta=120))
        wheel_cb(SimpleNamespace(delta=-120))
        wheel_cb(SimpleNamespace(delta=60))
        wheel_cb(SimpleNamespace(delta=-30))
        sf.canvas.all_bindings["<Button-4>"](SimpleNamespace(delta=0, num=4))
        sf.canvas.all_bindings["<Button-5>"](SimpleNamespace(delta=0, num=5))
        wheel_cb(SimpleNamespace(delta=0, num=None))
        assert sf.canvas.scroll_calls == [
            (-1, "units"),
            (1, "units"),
            (-1, "units"),
            (1, "units"),
            (-1, "units"),
            (1, "units"),
        ]

        # 指针离开容器解绑全部三类滚轮事件
        sf.container.bindings["<Leave>"](SimpleNamespace())
        assert sf.canvas.unbound_all == ["<MouseWheel>", "<Button-4>", "<Button-5>"]
        assert sf.canvas.all_bindings == {}

        # 销毁后滚轮不抛异常，且 <Leave> / <Destroy> 解绑抛 TclError 时安全吞掉
        sf.canvas.fail_unbind_on_dead = True
        sf.canvas.destroy()
        wheel_cb(SimpleNamespace(delta=-120))
        assert len(sf.canvas.scroll_calls) == 6
        sf.container.bindings["<Leave>"](SimpleNamespace())
        sf.canvas.bindings["<Destroy>"](SimpleNamespace())
        assert len(sf.canvas.unbound_all) == 9


def test_scrollable_frame_wheel_target_mode_and_styled_tk_options(headless_tk):
    with headless_tk.modules("apps.tk.views.widgets") as ((widgets_mod,), tcl_error):
        parent = _RecordingWidget(tcl_error=tcl_error)
        dialog_win = _RecordingWidget(tcl_error=tcl_error)

        def _make_widget(master: Any = None, **kwargs: Any) -> _RecordingWidget:
            return _RecordingWidget(master, tcl_error=tcl_error, **kwargs)

        sf = widgets_mod.ScrollableFrame(
            parent,
            bg="#F8FAFC",
            content_padx=10,
            content_pady=8,
            wheel_target=dialog_win,
            use_tk_frame=True,
            frame_cls=_make_widget,
            canvas_cls=_make_widget,
            scrollbar_cls=_make_widget,
        )

        assert sf.container.cget("bg") == "#F8FAFC"
        assert sf.canvas.cget("bg") == "#F8FAFC"
        assert sf.content.cget("bg") == "#F8FAFC"
        assert sf.content.cget("padx") == 10
        assert sf.content.cget("pady") == 8
        assert "<Enter>" not in sf.container.bindings
        assert "<Leave>" not in sf.container.bindings
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            assert seq in dialog_win.bindings

        dialog_win.bindings["<MouseWheel>"](SimpleNamespace(delta=-120))
        dialog_win.bindings["<Button-4>"](SimpleNamespace(delta=0, num=4))
        dialog_win.bindings["<Button-5>"](SimpleNamespace(delta=0, num=5))
        assert sf.canvas.scroll_calls == [(1, "units"), (-1, "units"), (1, "units")]

        sf.canvas.destroy()
        dialog_win.bindings["<MouseWheel>"](SimpleNamespace(delta=-120))
        assert len(sf.canvas.scroll_calls) == 3


def test_widgets_module_imports_cleanly_without_tkinter_frame(monkeypatch, headless_tk):
    """无 tkinter 环境使用 make_fake_tk（不含 tk.Frame）时，widgets.py 与 ScrollableFrame 可安全导入构造。"""
    with isolated_tk_import_env(monkeypatch, simulated_tcl_error=None):
        with headless_tk.modules("apps.tk.views.widgets") as ((widgets_mod,), tcl_error):
            assert tcl_error is HeadlessTclError
            parent = headless_tk.widget(tcl_error=tcl_error)
            sf = widgets_mod.ScrollableFrame(parent, content_padding=(0, 0, 6, 0))
            assert sf.container is not None
            assert sf.canvas is not None
            assert sf.scrollbar is not None
            assert sf.content is not None


def test_scrollable_frame_real_tk_smoke():
    tk = pytest.importorskip("tkinter")
    from tkinter import ttk

    from apps.tk.views.widgets import ScrollableFrame

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("当前环境无法创建真实 Tk 窗口")
    root.withdraw()
    try:
        ttk_sf = ScrollableFrame(root, canvas_width=320, content_padding=(0, 0, 6, 0))
        ttk_sf.container.pack(fill="both", expand=True)
        assert isinstance(ttk_sf.container, ttk.Frame)
        assert isinstance(ttk_sf.content, ttk.Frame)
        assert isinstance(ttk_sf.canvas, tk.Canvas)
        assert isinstance(ttk_sf.scrollbar, ttk.Scrollbar)

        styled_sf = ScrollableFrame(
            root, bg="#F8FAFC", content_padx=10, content_pady=8, use_tk_frame=True
        )
        styled_sf.container.pack(fill="both", expand=True)
        assert isinstance(styled_sf.container, tk.Frame)
        assert isinstance(styled_sf.content, tk.Frame)
        root.update_idletasks()
    finally:
        root.destroy()
