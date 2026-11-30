"""动作分析与设置窗口的控制器（假服务、同步投递）与两窗口的真实 Tk 冒烟。"""

from __future__ import annotations

import importlib
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from apps.tk.controllers import settings as settings_mod
from apps.tk.controllers.compare import CompareController, compare_report
from apps.tk.controllers.settings import (
    SettingsController,
    active_model_keys,
    current_summary,
    model_state,
)


class _View:
    """记录控制器对视图的每次调用。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        return lambda *args: self.calls.append((name, *args))


class _Queue:
    """替代 UiDispatcher.post：收集回调，测试里显式排空（模拟 Tk 线程）。"""

    def __init__(self) -> None:
        self.items: list = []
        self.lock = threading.Lock()

    def post(self, cb) -> None:
        with self.lock:
            self.items.append(cb)

    def drain(self) -> None:
        with self.lock:
            items, self.items = self.items, []
        for cb in items:
            cb()


def _result(name: str, score: float, workers_used: int = 2):
    return SimpleNamespace(
        template_path=Path(f"{name}.npz"),
        score=score,
        avg_cost=0.1,
        cost=1.0,
        start_frame=0,
        end_frame=9,
        fps=30.0,
        pose_variant="heavy",
        workers_used=workers_used,
    )


def test_compare_report_averages_actions_and_notes_downgrade():
    actions, info, payload = compare_report(
        [_result("a", 0.8), _result("b", 0.4, workers_used=1)], "v.mp4", 2
    )
    assert actions == [("a", 0.8), ("b", 0.4)]
    assert payload["combined_percent"] == 60 and payload["video_path"] == "v.mp4"
    assert info.startswith("共 2 个动作已评分") and "单线程" in info


def test_compare_runs_in_background_and_reports_through_post():
    view, queue = _View(), _Queue()
    gate = threading.Event()

    def fake_compare(templates, video, *, pose_variant, workers, progress_cb, stop_evt):
        assert pose_variant == "heavy" and workers == 3
        progress_cb("比对", 1, 2)
        gate.wait(2.0)
        return [_result("a", 0.9, workers_used=3)]

    controller = CompareController(view, queue.post, compare=fake_compare)
    assert controller.compare(["a.npz"], "v.mp4", 3)
    assert controller.busy and not controller.compare(["a.npz"], "v.mp4", 3)
    assert [c[0] for c in view.calls] == [
        "set_running",
        "set_status",
        "reset_scores",
        "set_raw",
        "show_progress",
    ]
    gate.set()
    while controller.busy:
        threading.Event().wait(0.01)
    view.calls.clear()
    queue.drain()
    names = [c[0] for c in view.calls]
    assert names == [
        "show_progress",
        "show_scores",
        "set_raw",
        "set_status",
        "set_running",
    ]
    assert view.calls[1][1:] == ([("a", 0.9)], "共 1 个动作已评分")
    assert view.calls[-1] == ("set_running", False)


def test_compare_failure_and_cancellation_report_distinct_statuses():
    view, queue = _View(), _Queue()

    def boom(*_a, **_k):
        raise RuntimeError("坏视频")

    controller = CompareController(view, queue.post, compare=boom)
    controller.compare(["a.npz"], "v.mp4", 1)
    while controller.busy:
        threading.Event().wait(0.01)
    queue.drain()
    assert ("set_result", "坏视频") in view.calls and (
        "set_status",
        "分析失败",
    ) in view.calls

    view.calls.clear()

    def cancelled(*_a, **_k):
        raise InterruptedError("动作比对已取消")

    c2 = CompareController(view, queue.post, compare=cancelled)
    c2.compare(["a.npz"], "v.mp4", 1)
    while c2.busy:
        threading.Event().wait(0.01)
    queue.drain()
    assert ("set_status", "已停止") in view.calls and (
        "set_result",
        "动作比对已停止",
    ) in view.calls


def test_settings_state_texts(monkeypatch):
    spec = SimpleNamespace(key="pose_full", label="Pose Full", approx_mb=9)
    hand = SimpleNamespace(key="hand", label="Hand", approx_mb=None)
    installed = {"pose_full"}
    monkeypatch.setattr(settings_mod, "is_installed", lambda s: s.key in installed)
    monkeypatch.setattr(settings_mod, "installed_size_mb", lambda s: 9.4)
    assert active_model_keys("FULL", True) == {"pose_full", "hand"}
    assert active_model_keys("bogus", False) == {"pose_full"}
    assert model_state(spec, True) == ("● 使用中  已安装 (9.4 MB)", "重新下载")
    assert model_state(hand, False) == ("未安装", "下载")
    summary = current_summary("full", True, {"pose_full", "hand"}, [spec, hand])
    assert summary.startswith("姿态模型：full　手部检测：开启\nPose Full（已就绪）\nHand（缺失）")
    assert summary.endswith("请在下方下载后再使用。")


def test_settings_download_reports_failures_and_reenables_buttons():
    view, queue = _View(), _Queue()
    specs = [SimpleNamespace(key="a", label="A"), SimpleNamespace(key="b", label="B")]

    def fake_download(spec, *, progress_cb, should_stop):
        progress_cb(5, 10)
        if spec.key == "b":
            raise OSError("网络不通")

    controller = SettingsController(view, queue.post, download=fake_download)
    assert controller.download(specs)
    assert view.calls == [("set_buttons_enabled", False)]
    while controller.busy:
        threading.Event().wait(0.01)
    queue.drain()
    names = [c[0] for c in view.calls]
    assert ("set_status", "完成 1 个，1 个失败。") in view.calls
    assert ("show_download_errors", "- B: 网络不通") in view.calls
    assert names[-2:] == ["refresh_states", "set_buttons_enabled"] and view.calls[-1] == (
        "set_buttons_enabled",
        True,
    )


def test_dialogs_build_and_close_on_real_tk(monkeypatch):
    tk = pytest.importorskip("tkinter")
    from apps.tk import UiDispatcher
    from apps.tk.views import CompareDialog, SettingsDialog

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # pragma: no cover - 无显示环境
        pytest.skip(f"Tk 不可用：{exc}")
    root.withdraw()
    try:
        dispatcher = UiDispatcher(root)
        compare = CompareDialog(root, dispatcher.post, open_builder=lambda cb: cb([]))
        compare.set_running(True)
        assert str(compare.add_tpl_btn.cget("state")) == "disabled"
        assert str(compare.build_tpl_btn.cget("state")) == "disabled"
        assert str(compare.workers_spin.cget("state")) == "disabled"
        compare.set_running(False)
        assert str(compare.add_tpl_btn.cget("state")) == "normal"
        assert str(compare.build_tpl_btn.cget("state")) == "normal"

        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            "apps.tk.views.compare_dialog.messagebox.showerror",
            lambda t, m, **_k: errors.append((t, m)),
        )
        compare.template_listbox.insert("end", "a.npz")
        compare.target_video_var.set("v.mp4")
        compare.workers_spin.delete(0, "end")
        compare.workers_spin.insert(0, "abc")
        compare.start_compare()
        assert errors and "线程数" in errors[0][1]

        compare.show_scores([("直拳", 0.85), ("鞭腿", 0.45)], "共 2 个动作已评分")
        assert (
            compare.last_score == pytest.approx(0.65)
            and compare.result_var.get() == "共 2 个动作已评分"
        )
        compare.reset_scores()
        assert compare.last_score is None

        # 模态文件框挂起期间关闭比对窗，返回后检查 is_open() 不抛 TclError 且不改控件
        def close_and_return_video(**_kwargs):
            compare.close()
            return "late.mp4"

        def close_and_return_templates(**_kwargs):
            compare.close()
            return ("late.npz",)

        monkeypatch.setattr(
            "apps.tk.views.compare_dialog.filedialog.askopenfilename",
            close_and_return_video,
        )
        compare.browse_target_btn.invoke()
        assert not compare.is_open()

        compare_tpl = CompareDialog(root, dispatcher.post, open_builder=lambda cb: cb([]))
        monkeypatch.setattr(
            "apps.tk.views.compare_dialog.filedialog.askopenfilenames",
            close_and_return_templates,
        )
        compare_tpl.add_tpl_btn.invoke()
        assert not compare_tpl.is_open()

        settings = SettingsDialog(root, dispatcher.post, current_pose="lite", hands_enabled=False)
        assert "姿态模型：lite　手部检测：关闭" in settings.current_model_var.get()
        settings._on_close()
        # 窗口关后投递的回调被丢弃，不碰已销毁的控件
        compare.controller._post(lambda: compare.set_status("late"))
        dispatcher.pump()
        assert not compare.is_open() and not settings.is_open()
    finally:
        root.destroy()


class _FakeTclError(Exception):
    """无 tkinter 环境下的 TclError 替身。"""


class _FakeVar:
    def __init__(self, master=None, value=None) -> None:
        self._value = value

    def get(self):
        return self._value

    def set(self, value) -> None:
        self._value = value

    def trace_add(self, *_args) -> str:
        return "trace-1"


class _FakeWidget:
    def __init__(self, master=None, *, text: str = "", command=None, **kwargs) -> None:
        self.master = master
        self.text = text
        self.command = command
        self.attrs = dict(kwargs)
        self.children: list[_FakeWidget] = []
        self.alive = True
        self.deleted: list[tuple] = []
        self.inserted: list[tuple] = []
        self.list_items: list[str] = []
        if isinstance(master, _FakeWidget):
            master.children.append(self)

    def _require_alive(self, tcl_error: type[Exception]) -> None:
        if not self.alive:
            raise tcl_error("bad window path name")

    def __getattr__(self, _name: str):
        return lambda *_a, **_k: self

    def configure(self, **kw) -> None:
        self.attrs.update(kw)

    def cget(self, key: str):
        return self.attrs.get(key, "normal")

    def __setitem__(self, key: str, value) -> None:
        self.attrs[key] = value

    def after(self, *_a) -> str:
        return "after-1"

    def create_window(self, *_a, **_k) -> int:
        return 1

    def bbox(self, *_a) -> tuple[int, int, int, int]:
        return (0, 0, 100, 100)

    def winfo_exists(self) -> bool:
        return self.alive

    def destroy(self) -> None:
        self.alive = False
        for child in self.children:
            child.destroy()

    def delete(self, *args) -> None:
        self._require_alive(_FakeTclError)
        self.deleted.append(args)

    def insert(self, *args) -> None:
        self._require_alive(_FakeTclError)
        if len(args) == 2 and args[0] == "end":
            self.list_items.append(str(args[1]))
        self.inserted.append(args)

    def size(self) -> int:
        return len(self.list_items)

    def get(self, index: int, end=None):
        if end == "end":
            return list(self.list_items[index:])
        return self.list_items[index]

    def curselection(self) -> tuple[int, ...]:
        return ()


def _make_fake_tk() -> ModuleType:
    mod = ModuleType("tkinter")
    mod.TclError = _FakeTclError
    mod.Tk = _FakeWidget
    mod.Toplevel = _FakeWidget
    mod.StringVar = _FakeVar
    mod.BooleanVar = _FakeVar
    mod.DoubleVar = _FakeVar
    mod.IntVar = _FakeVar
    mod.Listbox = _FakeWidget
    mod.Scrollbar = _FakeWidget
    mod.Text = _FakeWidget
    mod.Canvas = _FakeWidget
    mod.ttk = SimpleNamespace(
        Frame=_FakeWidget,
        Labelframe=_FakeWidget,
        Label=_FakeWidget,
        Entry=_FakeWidget,
        Combobox=_FakeWidget,
        Button=_FakeWidget,
        Checkbutton=_FakeWidget,
        Scale=_FakeWidget,
        Progressbar=_FakeWidget,
        Radiobutton=_FakeWidget,
        Spinbox=_FakeWidget,
        Scrollbar=_FakeWidget,
        Treeview=_FakeWidget,
    )
    mod.filedialog = SimpleNamespace(
        askopenfilename=lambda **_k: "",
        askopenfilenames=lambda **_k: (),
        asksaveasfilename=lambda **_k: "",
        askdirectory=lambda **_k: "",
    )
    mod.messagebox = SimpleNamespace(
        showinfo=lambda *_a, **_k: None,
        showerror=lambda *_a, **_k: None,
        showwarning=lambda *_a, **_k: None,
        askyesno=lambda *_a, **_k: False,
    )
    return mod


@contextmanager
def _headless_tk_modules(monkeypatch, *names: str):
    """无显示/无 tkinter 环境下导入 Tk 视图与控制器模块，结束时还原 sys.modules。"""
    try:
        import tkinter  # noqa: F401

        yield tuple(importlib.import_module(name) for name in names), tkinter.TclError
        return
    except ImportError:
        pass

    before = set(sys.modules)
    apps_tk_pkg = sys.modules.get("apps.tk")
    had_views_attr = apps_tk_pkg is not None and hasattr(apps_tk_pkg, "views")
    controllers_pkg = sys.modules.get("apps.tk.controllers")
    had_ctrl_attrs = (
        {
            name: hasattr(controllers_pkg, name)
            for name in ("recording", "template_pools", "template_builder")
        }
        if controllers_pkg is not None
        else {}
    )
    pil_pkg = sys.modules.get("PIL")
    had_imagetk = pil_pkg is not None and hasattr(pil_pkg, "ImageTk")

    monkeypatch.setitem(sys.modules, "tkinter", _make_fake_tk())
    try:
        yield tuple(importlib.import_module(name) for name in names), _FakeTclError
    finally:
        for key in list(sys.modules):
            if key not in before:
                sys.modules.pop(key, None)
        if apps_tk_pkg is not None and not had_views_attr and hasattr(apps_tk_pkg, "views"):
            delattr(apps_tk_pkg, "views")
        if controllers_pkg is not None:
            for attr, existed in had_ctrl_attrs.items():
                if not existed and hasattr(controllers_pkg, attr):
                    delattr(controllers_pkg, attr)
        if pil_pkg is not None and not had_imagetk and hasattr(pil_pkg, "ImageTk"):
            delattr(pil_pkg, "ImageTk")


def _patch_tk_widgets(monkeypatch, *modules) -> None:
    fake_tk = _make_fake_tk()
    attrs = (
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
    for mod in modules:
        for attr in attrs:
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, getattr(fake_tk, attr))


def test_practice_controls_import_and_export_abort_when_window_closes(monkeypatch, tmp_path):
    with _headless_tk_modules(
        monkeypatch, "apps.tk.views.practice_controls", "apps.tk.views.widgets"
    ) as ((controls_mod, widgets_mod), tcl_error):
        _patch_tk_widgets(monkeypatch, controls_mod, widgets_mod)

        class _Root(_FakeWidget):
            def winfo_exists(self) -> bool:
                if not self.alive:
                    raise tcl_error("application has been destroyed")
                return True

        def build_controls():
            root = _Root()
            analyzed: list[tuple] = []
            statuses: list[str] = []
            exported: list[tuple] = []
            controls = controls_mod.PracticeControls(
                root,
                root=root,
                post=lambda cb: cb(),
                set_busy=lambda _b: None,
                show_result=lambda _t: None,
                set_status=statuses.append,
                can_analyze=lambda: True,
            )
            controls.student_id.set("001")
            controls.analyze_recording = lambda *a, **kw: analyzed.append((a, kw)) or True
            controls.set_current({"id": "rec-1", "studentId": "001", "action": "stance"})
            controls.history = lambda: SimpleNamespace(
                export=lambda rid, dst: exported.append((rid, dst)) or Path(dst)
            )
            return root, controls, analyzed, statuses, exported

        # 1) 第一次 askopenfilename 期间关窗：不再弹第二次框，不抛 TclError，也不分析
        root1, ctrl1, analyzed1, _, _ = build_controls()
        ask_calls1: list[str] = []

        def close_on_first(**kwargs):
            ask_calls1.append(kwargs["title"])
            if len(ask_calls1) >= 2:
                raise tcl_error("second filedialog must not open on destroyed root")
            root1.destroy()
            return ""

        monkeypatch.setattr(controls_mod.filedialog, "askopenfilename", close_on_first)
        ctrl1.import_video()
        assert len(ask_calls1) == 1
        assert analyzed1 == []

        # 2) 第一次选了正面，第二次 askopenfilename 期间关窗：即使前路有路径也不触发 analyze_recording
        root2, ctrl2, analyzed2, _, _ = build_controls()
        ask_calls2: list[str] = []

        def close_on_second(**kwargs):
            ask_calls2.append(kwargs["title"])
            if len(ask_calls2) == 1:
                return str(tmp_path / "front.mp4")
            ctrl2.close()
            return str(tmp_path / "side.mp4")

        monkeypatch.setattr(controls_mod.filedialog, "askopenfilename", close_on_second)
        ctrl2.import_video()
        assert len(ask_calls2) == 2
        assert analyzed2 == []

        # 3) export 的 asksaveasfilename 期间销毁窗口：不导出、不改状态、不弹框
        root3, ctrl3, _, statuses3, exported3 = build_controls()
        dialogs: list[tuple[str, str]] = []
        monkeypatch.setattr(
            controls_mod.filedialog,
            "asksaveasfilename",
            lambda **_k: root3.destroy() or str(tmp_path / "report.html"),
        )
        monkeypatch.setattr(
            controls_mod.messagebox, "showinfo", lambda t, m, **_k: dialogs.append((t, m))
        )
        monkeypatch.setattr(
            controls_mod.messagebox, "showerror", lambda t, m, **_k: dialogs.append((t, m))
        )
        ctrl3.export()
        assert exported3 == []
        assert statuses3 == []
        assert dialogs == []


def test_template_builder_start_generate_aborts_when_closed_during_overwrite_prompt(
    monkeypatch, tmp_path
):
    with _headless_tk_modules(
        monkeypatch, "apps.tk.views.template_builder_dialog", "apps.tk.views.widgets"
    ) as ((tbd_mod, widgets_mod), tcl_error):
        _patch_tk_widgets(monkeypatch, tbd_mod, widgets_mod)
        started: list[dict] = []
        fake_ctrl = SimpleNamespace(
            busy=False,
            single_mode=False,
            metas={"front": SimpleNamespace(fps=30.0)},
            existing_targets=lambda _name: [tmp_path / "直拳_正面.npz"],
            plan_paths=lambda _name: {"front": tmp_path / "直拳_正面.npz"},
            start_generate=lambda **kw: started.append(kw) or True,
            stop=lambda: None,
            close=lambda: None,
        )
        dialog = tbd_mod.TemplateBuilderDialog(
            _FakeWidget(),
            lambda cb: cb(),
            controller_factory=lambda _v, _p: fake_ctrl,
        )
        # 确保若错误触及已销毁 result_text 会立刻暴露 TclError
        orig_delete = dialog.result_text.delete
        dialog.result_text.delete = (
            lambda *a: (_ for _ in ()).throw(tcl_error("destroyed"))
            if not dialog.result_text.alive
            else orig_delete(*a)
        )
        dialog.action_name_var.set("直拳")

        prompts: list[tuple[str, str]] = []

        def close_during_askyesno(title, msg, **_kwargs):
            prompts.append((title, msg))
            dialog.close()
            return True

        monkeypatch.setattr(tbd_mod.messagebox, "askyesno", close_during_askyesno)
        dialog.start_generate()

        assert len(prompts) == 1 and prompts[0][0] == "覆盖确认"
        assert not dialog.is_open()
        assert started == []
        assert dialog.result_text.deleted == []


def test_recording_panel_and_controllers_abort_modals_when_closing_or_destroyed(
    monkeypatch, tmp_path
):
    with _headless_tk_modules(
        monkeypatch,
        "apps.tk.views.recording_panel",
        "apps.tk.views.widgets",
        "apps.tk.controllers.template_pools",
        "apps.tk.controllers.recording",
    ) as ((panel_mod, widgets_mod, pools_mod, rec_mod), tcl_error):
        _patch_tk_widgets(monkeypatch, panel_mod, widgets_mod)
        from apps.tk.controllers.flags import LiveFlags

        class _Root(_FakeWidget):
            def winfo_exists(self) -> bool:
                if not self.alive:
                    raise tcl_error("application has been destroyed")
                return True

        root = _Root()
        panel = panel_mod.RecordingPanel(root, root=root, record_dir=tmp_path, front=[], side=[])

        # 1) RecordingPanel.ask_templates / ask_record_dir 必须传 parent=self.root，关窗返回空
        tpl_parents: list[object] = []
        dir_parents: list[object] = []

        def fake_askopenfilenames(**kwargs):
            tpl_parents.append(kwargs.get("parent"))
            root.destroy()
            return (str(tmp_path / "a.npz"),)

        def fake_askdirectory(**kwargs):
            dir_parents.append(kwargs.get("parent"))
            root.destroy()
            return str(tmp_path / "new_rec")

        monkeypatch.setattr(panel_mod.filedialog, "askopenfilenames", fake_askopenfilenames)
        monkeypatch.setattr(panel_mod.filedialog, "askdirectory", fake_askdirectory)
        assert panel.ask_templates("front") == ()
        assert tpl_parents == [root]
        root.alive = True
        assert panel.ask_record_dir(str(tmp_path)) == ""
        assert dir_parents == [root]

        # 2) TemplatePools.add 在模态返回后发现 flags.closing 或面板已关闭：不加池、不写偏好、不弹错
        root.alive = True
        flags = LiveFlags(closing=False)
        saved_pools: list[object] = []
        errors: list[tuple] = []
        monkeypatch.setattr(pools_mod, "save_template_pools", lambda **kw: saved_pools.append(kw))
        monkeypatch.setattr(
            pools_mod.messagebox, "showerror", lambda *a, **kw: errors.append((a, kw))
        )
        monkeypatch.setattr(
            panel,
            "ask_templates",
            lambda _v: setattr(flags, "closing", True) or (str(tmp_path / "bad.npz"),),
        )
        pools = pools_mod.TemplatePools(panel, closing=lambda: flags.closing)
        pools.add("front")
        assert pools.lists() == ([], [])
        assert saved_pools == [] and errors == []

        # 3) RecordingController.choose_record_dir 在模态返回后发现 closing/已毁：不改变量、不落盘
        flags2 = LiveFlags(closing=False)
        saved_dirs: list[object] = []
        monkeypatch.setattr(rec_mod, "save_record_dir", lambda p: saved_dirs.append(p))
        monkeypatch.setattr(
            panel,
            "ask_record_dir",
            lambda _init: setattr(flags2, "closing", True) or str(tmp_path / "chosen"),
        )
        view = SimpleNamespace(recording=panel, status=SimpleNamespace())
        rec_ctrl = rec_mod.RecordingController(
            view,
            flags=flags2,
            modes=SimpleNamespace(),
            workflows=SimpleNamespace(),
            post=lambda cb, **_k: cb(),
            session_live=lambda: False,
            exam_open=lambda: False,
            record_dir=tmp_path,
        )
        rec_ctrl.choose_record_dir()
        assert panel.record_dir_var.get() == str(tmp_path)
        assert saved_dirs == []


def test_dialogs_abort_after_modal_close_in_compare_checks_and_benchmark(monkeypatch, tmp_path):
    with _headless_tk_modules(
        monkeypatch,
        "apps.tk.views.compare_dialog",
        "apps.tk.views.practice_checks_dialog",
        "apps.tk.views.benchmark_dialog",
        "apps.tk.views.widgets",
    ) as ((cmp_mod, chk_mod, bench_mod, widgets_mod), tcl_error):
        _patch_tk_widgets(monkeypatch, cmp_mod, chk_mod, bench_mod, widgets_mod)

        # 1) CompareDialog 多选添加模板：首项无效弹错期间关窗，循环立即中止且不碰已毁 listbox
        cmp_dlg = cmp_mod.CompareDialog(_FakeWidget(), lambda cb: cb())
        orig_get = cmp_dlg.template_listbox.get
        cmp_dlg.template_listbox.get = (
            lambda *a: (_ for _ in ()).throw(tcl_error("destroyed"))
            if not cmp_dlg.template_listbox.alive
            else orig_get(*a)
        )
        monkeypatch.setattr(
            cmp_mod.filedialog,
            "askopenfilenames",
            lambda **_k: (str(tmp_path / "bad1.npz"), str(tmp_path / "bad2.npz")),
        )
        cmp_errors: list[str] = []
        monkeypatch.setattr(
            cmp_mod.messagebox,
            "showerror",
            lambda title, _m, **_k: cmp_errors.append(title) or cmp_dlg.close(),
        )
        cmp_dlg.add_tpl_btn.command()
        assert cmp_errors == ["模板无效"] and not cmp_dlg.is_open()

        # 2) PracticeChecksDialog.save 在 showinfo 期间关窗：不调用 on_saved 也不抛 TclError
        saved_callbacks: list[bool] = []
        chk_dlg = chk_mod.PracticeChecksDialog(
            _FakeWidget(), stance="left", on_saved=lambda: saved_callbacks.append(True)
        )
        chk_dlg.set_group("stance:start", False)
        chk_dlg.set_group("stance:end", False)
        monkeypatch.setattr(chk_mod, "validate_and_save_checks", lambda _all, ids: set(ids))
        monkeypatch.setattr(chk_mod, "zero_enabled_actions", lambda _s: ["实战式"])
        monkeypatch.setattr(chk_mod.messagebox, "showinfo", lambda *_a, **_k: chk_dlg.close())
        assert chk_dlg.save() is False
        assert saved_callbacks == [] and not chk_dlg.is_open()

        # 3) BenchmarkDialog._on_close 在 askyesno 期间主窗关窗：不重复 destroy 抛 TclError
        from apps.tk.controllers.benchmark import BenchmarkContext

        ctx = BenchmarkContext(
            cameras=SimpleNamespace(),
            session_active=lambda: False,
            mode_name=lambda: "normal",
            rotation_of=lambda _r: 0,
            pose_variant=lambda: "full",
            enable_hands=lambda: False,
            record_dir=lambda: tmp_path,
            post=lambda cb: cb(),
            session_config=lambda: None,
            preview=SimpleNamespace(),
        )
        bench_dlg = bench_mod.BenchmarkDialog(_FakeWidget(), lambda cb: cb(), ctx)
        monkeypatch.setattr(type(bench_dlg.controller), "running", property(lambda _s: True))
        monkeypatch.setattr(
            bench_mod.messagebox, "askyesno", lambda *_a, **_k: bench_dlg.close() or True
        )
        bench_dlg.close_btn.command()
        assert not bench_dlg.is_open()
