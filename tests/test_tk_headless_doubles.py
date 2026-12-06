# -*- coding: utf-8 -*-
"""无头 Tk 视图隔离与父包恢复机制的跨平台回归测试（WSL2 与 Windows 双环境均可直接运行）。"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from tests.tk_headless_doubles import (
    FakeWidget,
    isolated_fake_tk_views,
    isolated_tk_import_env,
    make_fake_tk,
    restore_imported_modules,
)


class _StrictRealTclError(Exception):
    """模拟真实 ``tkinter.TclError`` 的测试异常类型。"""


class _StrictRealWidget:
    """模拟 CPython ``tkinter.Widget._setup`` 对 ``master._last_child_ids.get(...)`` 的严格校验。"""

    def __init__(self, master: Any = None, **_kwargs: Any) -> None:
        if master is not None:
            master._last_child_ids.get("frame", 0)
        self._last_child_ids: dict[str, int] = {}

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_k: self


def _attach_strict_real_widgets(tk_mod: Any) -> None:
    tk_mod.Misc = _StrictRealWidget
    for attr in ("Tk", "Toplevel", "Frame", "Label", "Button", "Canvas", "Text", "Scrollbar"):
        setattr(tk_mod, attr, _StrictRealWidget)
    for attr in ("Frame", "Labelframe", "Label", "Button", "Entry", "Scrollbar", "Treeview"):
        setattr(tk_mod.ttk, attr, _StrictRealWidget)


def _build_fake_view_tk() -> Any:
    fake_tk = make_fake_tk(_StrictRealTclError)
    fake_tk.Misc = FakeWidget
    for attr in ("Frame", "Label", "Button"):
        setattr(fake_tk, attr, FakeWidget)
    return fake_tk


def test_isolated_fake_tk_views_isolates_strict_real_tk_and_restores_bases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """预加载绑定严格真实 Tk 的结果页后，隔离重载假 FeedbackResultPanel 不报 AttributeError 且退出完整恢复。"""
    with isolated_tk_import_env(monkeypatch, simulated_tcl_error=_StrictRealTclError):
        real_tk = sys.modules["tkinter"]
        _attach_strict_real_widgets(real_tk)

        # 预加载绑定“真实 Tk”的结果页包，模拟 Windows 上先跑真 Tk 用例后的缓存态
        orig_pr_pkg = importlib.import_module("apps.tk.views.practice_result")
        orig_views_pkg = sys.modules["apps.tk.views"]
        orig_panel_mod = sys.modules["apps.tk.views.practice_result.panel"]
        orig_style_mod = sys.modules["apps.tk.views.practice_result.style"]
        orig_bases = orig_panel_mod.FeedbackResultPanel.__bases__
        assert orig_bases == (_StrictRealWidget,)

        # 对照验证：若直接把 FakeWidget 传给未隔离的真实类，会触发真实 Windows 同款 AttributeError
        with pytest.raises(AttributeError, match="'function' object has no attribute 'get'"):
            orig_panel_mod.FeedbackResultPanel(FakeWidget())

        fake_tk = _build_fake_view_tk()
        with isolated_fake_tk_views(
            monkeypatch,
            fake_tk,
            "apps.tk.views.practice_result.style",
            "apps.tk.views.practice_result.panel",
            photo_image_factory=lambda img, **_kw: SimpleNamespace(
                width=img.width, height=img.height
            ),
        ) as (style_mod, panel_mod):
            assert panel_mod is not orig_panel_mod
            assert style_mod is not orig_style_mod
            assert style_mod.tk is fake_tk
            assert panel_mod.FeedbackResultPanel.__bases__ == (fake_tk.ttk.Frame,)
            panel = panel_mod.FeedbackResultPanel(FakeWidget())
            assert isinstance(panel, FakeWidget)

        # 退出后真实 tkinter、apps.tk.views 与 FeedbackResultPanel.__bases__ 必须逐项原样恢复
        assert sys.modules["tkinter"] is real_tk
        assert sys.modules["apps.tk.views"] is orig_views_pkg
        assert sys.modules["apps.tk"].views is orig_views_pkg
        assert sys.modules["apps.tk.views.practice_result"] is orig_pr_pkg
        assert sys.modules["apps.tk.views.practice_result.panel"] is orig_panel_mod
        assert orig_panel_mod.FeedbackResultPanel.__bases__ == orig_bases


def test_restore_imported_modules_clears_apps_tk_attribute_without_ghost_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """前置仅加载 apps（无 apps.tk）时，退出隔离同步移除 apps.tk 属性，后续字符串路径打桩命中真模块。"""
    with isolated_tk_import_env(monkeypatch, simulated_tcl_error=_StrictRealTclError):
        outer_tk = sys.modules["tkinter"]
        apps_pkg = importlib.import_module("apps")
        with restore_imported_modules(), monkeypatch.context() as pre_mp:
            # 构造与前置仅跑过 test_backend_routing_contract.py 一致的纯 apps（无 apps.tk）状态
            for key in list(sys.modules):
                if key == "apps.tk" or key.startswith("apps.tk."):
                    pre_mp.delitem(sys.modules, key, raising=False)
            if hasattr(apps_pkg, "tk"):
                pre_mp.delattr(apps_pkg, "tk")

            assert "apps" in sys.modules
            assert "apps.tk" not in sys.modules
            assert not hasattr(apps_pkg, "tk")

            fake_tk = _build_fake_view_tk()
            with isolated_fake_tk_views(
                monkeypatch,
                fake_tk,
                "apps.tk.views.compare_dialog",
            ) as (dlg_mod,):
                assert dlg_mod.messagebox is fake_tk.messagebox
                assert "apps.tk" in sys.modules
                assert hasattr(apps_pkg, "tk")

            # P1-2 核心断言：退出隔离后 apps.tk 既不在 sys.modules 中，也不得残留在 apps 父包属性上
            assert "apps.tk" not in sys.modules
            assert not hasattr(apps_pkg, "tk")

            # 后续测试通过字符串路径打桩必须精准命中按当前真实 tkinter 正常加载的模块
            sentinel = object()
            with monkeypatch.context() as after_mp:
                after_mp.setattr("apps.tk.views.compare_dialog.messagebox.showerror", sentinel)
                loaded_dlg = importlib.import_module("apps.tk.views.compare_dialog")
                assert loaded_dlg is not dlg_mod
                assert loaded_dlg.messagebox is outer_tk.messagebox
                assert loaded_dlg.messagebox.showerror is sentinel
                assert getattr(apps_pkg, "tk", None) is sys.modules["apps.tk"]
