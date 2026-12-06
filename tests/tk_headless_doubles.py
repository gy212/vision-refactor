# -*- coding: utf-8 -*-
"""无头 Tk 测试替身：统一解析当前激活 ``TclError`` 并提供共享假控件、假变量与模块隔离上下文。

供不依赖真实显示器的 Tk 视图/控制器回归测试共用，兼容无 ``tkinter`` 环境（WSL2/CI 容器）
与安装标准 ``tkinter`` 的环境（Windows/桌面 Python），避免不同测试文件各自维护分叉替身
导致 ``TclError`` 类型分裂。
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


class HeadlessTclError(Exception):
    """缺失标准 ``tkinter`` 时的单一 ``TclError`` 替身。"""


def active_tcl_error() -> type[Exception]:
    """返回当前环境激活的 ``TclError`` 类型（已安装 ``tkinter`` 时返回其真实异常类）。"""
    try:
        import tkinter
    except ImportError:
        return HeadlessTclError
    return tkinter.TclError


class FakeVar:
    """``StringVar``/``BooleanVar``/``IntVar``/``DoubleVar`` 无头替身。"""

    def __init__(self, master: Any = None, value: Any = None) -> None:
        self.master = master
        self._value = value

    def get(self) -> Any:
        return self._value

    def set(self, value: Any) -> None:
        self._value = value

    def trace_add(self, *_args: Any) -> str:
        return "trace-1"


class FakeWidget:
    """Tk/ttk 控件无头替身：销毁后所有敏感操作统一抛出当前激活 ``TclError``。"""

    def __init__(
        self,
        master: Any = None,
        *,
        text: str = "",
        command: Any = None,
        tcl_error: type[Exception] | None = None,
        **kwargs: Any,
    ) -> None:
        self.master = master
        self.text = text
        self.command = command
        self._tcl_error = tcl_error
        self.attrs: dict[str, Any] = dict(kwargs)
        self.children: list[FakeWidget] = []
        self.alive = True
        self.deleted: list[tuple[Any, ...]] = []
        self.inserted: list[tuple[Any, ...]] = []
        self.list_items: list[str] = []
        if isinstance(master, FakeWidget):
            master.children.append(self)

    def _raise_destroyed(self, message: str) -> None:
        err_cls = self._tcl_error if self._tcl_error is not None else active_tcl_error()
        raise err_cls(message)

    def _require_alive(self, message: str = "bad window path name") -> None:
        if not self.alive:
            self._raise_destroyed(message)

    def __getattr__(self, _name: str):
        return lambda *_a, **_k: self

    def configure(self, **kw: Any) -> None:
        self.attrs.update(kw)

    def cget(self, key: str) -> Any:
        return self.attrs.get(key, "normal")

    def __setitem__(self, key: str, value: Any) -> None:
        self.attrs[key] = value

    def after(self, *_a: Any) -> str:
        return "after-1"

    def create_window(self, *_a: Any, **_k: Any) -> int:
        return 1

    def bbox(self, *_a: Any) -> tuple[int, int, int, int]:
        return (0, 0, 100, 100)

    def get_children(self) -> tuple[Any, ...]:
        return ()

    def winfo_children(self) -> list[FakeWidget]:
        return [child for child in self.children if child.alive]

    def winfo_exists(self) -> bool:
        self._require_alive("application has been destroyed")
        return True

    def destroy(self) -> None:
        self.alive = False
        for child in self.children:
            child.destroy()

    def delete(self, *args: Any) -> None:
        self._require_alive()
        self.deleted.append(args)

    def insert(self, *args: Any, **_kwargs: Any) -> None:
        self._require_alive()
        if len(args) == 2 and args[0] == "end":
            self.list_items.append(str(args[1]))
        self.inserted.append(args)

    def size(self) -> int:
        return len(self.list_items)

    def get(self, index: int, end: Any = None) -> Any:
        self._require_alive()
        if end == "end":
            return list(self.list_items[index:])
        return self.list_items[index]

    def curselection(self) -> tuple[int, ...]:
        return ()


_TTK_WIDGET_NAMES = (
    "Frame",
    "Labelframe",
    "Label",
    "Entry",
    "Combobox",
    "Button",
    "Checkbutton",
    "Scale",
    "Progressbar",
    "Radiobutton",
    "Spinbox",
    "Scrollbar",
    "Treeview",
)

_PATCHABLE_TK_ATTRS = (
    "Tk",
    "Toplevel",
    "StringVar",
    "BooleanVar",
    "DoubleVar",
    "IntVar",
    "Listbox",
    "Text",
    "Scrollbar",
    "Canvas",
    "ttk",
)

_WATCHED_PARENT_PACKAGES = ("apps", "apps.tk", "apps.tk.controllers", "PIL")


def _widget_factory(tcl_error: type[Exception] | None) -> type[FakeWidget]:
    if tcl_error is None:
        return FakeWidget

    class _BoundFakeWidget(FakeWidget):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("tcl_error", tcl_error)
            super().__init__(*args, **kwargs)

    return _BoundFakeWidget


def make_fake_tk(
    tcl_error: type[Exception] | None = None,
    *,
    ttk_overrides: dict[str, Any] | None = None,
) -> ModuleType:
    """构造无头 ``tkinter`` 替身模块及其 ``ttk``/``filedialog``/``messagebox`` 子命名空间。"""
    resolved_err = tcl_error if tcl_error is not None else HeadlessTclError
    widget_cls = _widget_factory(resolved_err)

    ttk_mod = ModuleType("tkinter.ttk")
    for name in _TTK_WIDGET_NAMES:
        setattr(ttk_mod, name, widget_cls)
    if ttk_overrides:
        for name, value in ttk_overrides.items():
            setattr(ttk_mod, name, value)

    filedialog_mod = ModuleType("tkinter.filedialog")
    filedialog_mod.askopenfilename = lambda **_k: ""
    filedialog_mod.askopenfilenames = lambda **_k: ()
    filedialog_mod.asksaveasfilename = lambda **_k: ""
    filedialog_mod.askdirectory = lambda **_k: ""

    messagebox_mod = ModuleType("tkinter.messagebox")
    messagebox_mod.showinfo = lambda *_a, **_k: None
    messagebox_mod.showerror = lambda *_a, **_k: None
    messagebox_mod.showwarning = lambda *_a, **_k: None
    messagebox_mod.askyesno = lambda *_a, **_k: False

    mod = ModuleType("tkinter")
    mod.TclError = resolved_err
    mod.Tk = widget_cls
    mod.Toplevel = widget_cls
    mod.StringVar = FakeVar
    mod.BooleanVar = FakeVar
    mod.DoubleVar = FakeVar
    mod.IntVar = FakeVar
    mod.Listbox = widget_cls
    mod.Scrollbar = widget_cls
    mod.Text = widget_cls
    mod.Canvas = widget_cls
    mod.ttk = ttk_mod
    mod.filedialog = filedialog_mod
    mod.messagebox = messagebox_mod
    return mod


def patch_tk_widgets(
    monkeypatch: pytest.MonkeyPatch,
    *modules: Any,
    tcl_error: type[Exception] | None = None,
    ttk_overrides: dict[str, Any] | None = None,
) -> None:
    """将目标模块中的 Tk/ttk 控件构造器替换为共享无头替身，统一绑定当前激活 ``TclError``。"""
    fake_tk = make_fake_tk(
        tcl_error if tcl_error is not None else active_tcl_error(),
        ttk_overrides=ttk_overrides,
    )
    for mod in modules:
        for attr in _PATCHABLE_TK_ATTRS:
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, getattr(fake_tk, attr))


@contextmanager
def restore_imported_modules() -> Iterator[None]:
    """退出时清理上下文内新加载的 ``sys.modules`` 项及父包上因此挂载的子模块属性。"""
    before_modules = set(sys.modules)
    watched_attrs = {
        pkg_name: (sys.modules[pkg_name], set(vars(sys.modules[pkg_name])))
        for pkg_name in _WATCHED_PARENT_PACKAGES
        if pkg_name in sys.modules
    }
    try:
        yield
    finally:
        for key in list(sys.modules):
            if key not in before_modules:
                sys.modules.pop(key, None)
        for pkg, before_names in watched_attrs.values():
            for attr in list(vars(pkg)):
                if attr not in before_names:
                    delattr(pkg, attr)


@contextmanager
def headless_tk_modules(
    monkeypatch: pytest.MonkeyPatch, *names: str
) -> Iterator[tuple[tuple[Any, ...], type[Exception]]]:
    """在有/无 ``tkinter`` 双环境下导入 Tk 视图与控制器模块并返回激活的 ``TclError``。"""
    try:
        import tkinter
    except ImportError:
        tkinter = None

    if tkinter is not None:
        yield tuple(importlib.import_module(name) for name in names), tkinter.TclError
        return

    with restore_imported_modules(), monkeypatch.context() as mp:
        fake_tk = make_fake_tk(HeadlessTclError)
        mp.setitem(sys.modules, "tkinter", fake_tk)
        mp.setitem(sys.modules, "tkinter.ttk", fake_tk.ttk)
        mp.setitem(sys.modules, "tkinter.filedialog", fake_tk.filedialog)
        mp.setitem(sys.modules, "tkinter.messagebox", fake_tk.messagebox)
        yield tuple(importlib.import_module(name) for name in names), HeadlessTclError


@contextmanager
def isolated_fake_tk_views(
    monkeypatch: pytest.MonkeyPatch,
    fake_tk: Any,
    *names: str,
    photo_image_factory: Any = None,
) -> Iterator[tuple[Any, ...]]:
    """隔离 ``apps.tk.views*`` 与 ``tkinter*`` 缓存并以假 Tk 重载目标视图模块，退出原样恢复。"""
    with restore_imported_modules(), monkeypatch.context() as mp:
        for key in list(sys.modules):
            if key == "apps.tk.views" or key.startswith("apps.tk.views."):
                mp.delitem(sys.modules, key, raising=False)
        apps_tk_pkg = sys.modules.get("apps.tk")
        if apps_tk_pkg is not None and hasattr(apps_tk_pkg, "views"):
            mp.delattr(apps_tk_pkg, "views")
        mp.setitem(sys.modules, "tkinter", fake_tk)
        mp.setitem(sys.modules, "tkinter.ttk", fake_tk.ttk)
        mp.setitem(sys.modules, "tkinter.filedialog", fake_tk.filedialog)
        mp.setitem(sys.modules, "tkinter.messagebox", fake_tk.messagebox)
        mods = tuple(importlib.import_module(name) for name in names)
        if photo_image_factory is not None:
            mp.setattr("PIL.ImageTk.PhotoImage", photo_image_factory)
        yield mods


@contextmanager
def isolated_tk_import_env(
    monkeypatch: pytest.MonkeyPatch, *, simulated_tcl_error: type[Exception] | None
) -> Iterator[None]:
    """隔离 ``tkinter`` 与 ``apps.tk.views`` 缓存，用于在任意主机实测有/无 ``tkinter`` 双分支。

    - ``simulated_tcl_error`` 为异常类时：注入绑定该异常类的模拟标准库 ``tkinter``；
    - ``simulated_tcl_error`` 为 ``None`` 时：屏蔽 ``tkinter`` 导入以强制走无 ``tkinter`` 分支。
    """
    tk_keys = ("tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox")
    saved_modules: dict[str, Any] = {}
    for key in list(sys.modules):
        if key in tk_keys or key == "apps.tk.views" or key.startswith("apps.tk.views."):
            saved_modules[key] = sys.modules[key]

    with restore_imported_modules(), monkeypatch.context() as mp:
        for key in saved_modules:
            mp.delitem(sys.modules, key, raising=False)
        apps_tk_pkg = sys.modules.get("apps.tk")
        if apps_tk_pkg is not None and hasattr(apps_tk_pkg, "views"):
            mp.delattr(apps_tk_pkg, "views")

        if simulated_tcl_error is None:
            for key in tk_keys:
                mp.setitem(sys.modules, key, None)
        else:
            sim = simulate_real_tkinter(simulated_tcl_error)
            mp.setitem(sys.modules, "tkinter", sim.tkinter)
            mp.setitem(sys.modules, "tkinter.ttk", sim.ttk)
            mp.setitem(sys.modules, "tkinter.filedialog", sim.filedialog)
            mp.setitem(sys.modules, "tkinter.messagebox", sim.messagebox)
        yield


class HeadlessTkHelper:
    """供测试经 ``headless_tk`` fixture 复用的无头 Tk 操作句柄。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch

    def modules(self, *names: str):
        return headless_tk_modules(self._monkeypatch, *names)

    def patch_widgets(
        self,
        *modules: Any,
        tcl_error: type[Exception] | None = None,
        ttk_overrides: dict[str, Any] | None = None,
    ) -> None:
        patch_tk_widgets(
            self._monkeypatch,
            *modules,
            tcl_error=tcl_error,
            ttk_overrides=ttk_overrides,
        )

    def widget(
        self,
        master: Any = None,
        *,
        tcl_error: type[Exception] | None = None,
        **kwargs: Any,
    ) -> FakeWidget:
        return FakeWidget(master, tcl_error=tcl_error, **kwargs)


@pytest.fixture
def headless_tk(monkeypatch: pytest.MonkeyPatch) -> HeadlessTkHelper:
    """测试模块 ``from tests.tk_headless_doubles import headless_tk`` 即可使用共享无头 Tk 替身。"""
    return HeadlessTkHelper(monkeypatch)


def simulate_real_tkinter(tcl_error_cls: type[Exception]) -> SimpleNamespace:
    """构造用于双分支回归验证的模拟真实 ``tkinter`` 模块包。"""
    fake_tk = make_fake_tk(tcl_error_cls)
    fake_tk.Tcl = lambda: SimpleNamespace(eval=lambda _script: None)
    return SimpleNamespace(
        tkinter=fake_tk,
        ttk=fake_tk.ttk,
        filedialog=fake_tk.filedialog,
        messagebox=fake_tk.messagebox,
    )
