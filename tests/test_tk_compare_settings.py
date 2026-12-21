"""动作分析与设置窗口的控制器（假服务、同步投递）与两窗口的真实 Tk 冒烟。"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.evaluation import load_feedback_config

from apps.tk.controllers import settings as settings_mod
from apps.tk.controllers.compare import CompareController, compare_report
from apps.tk.controllers.settings import (
    SettingsController,
    active_model_keys,
    close_open_dialogs,
    close_settings_for_mode_switch,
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

        monkeypatch.setattr(
            "apps.tk.views.compare_dialog.filedialog.askopenfilename",
            close_and_return_video,
        )
        compare.browse_target_btn.invoke()
        assert not compare.is_open()
        assert compare.target_video_var.get() == "v.mp4"
        with pytest.raises(tk.TclError):
            compare.template_listbox.get(0, "end")

        compare_tpl = CompareDialog(root, dispatcher.post, open_builder=lambda cb: cb([]))
        added_after_close: list[str] = []
        real_add_template = compare_tpl.add_template

        def record_add_template(path: str) -> None:
            added_after_close.append(path)
            real_add_template(path)

        monkeypatch.setattr(compare_tpl, "add_template", record_add_template)

        def close_and_return_templates(**_kwargs):
            compare_tpl.close()
            return ("late.npz",)

        monkeypatch.setattr(
            "apps.tk.views.compare_dialog.filedialog.askopenfilenames",
            close_and_return_templates,
        )
        errors_before = len(errors)
        compare_tpl.add_tpl_btn.invoke()
        assert not compare_tpl.is_open()
        assert added_after_close == []
        assert len(errors) == errors_before
        with pytest.raises(tk.TclError):
            compare_tpl.template_listbox.get(0, "end")

        settings = SettingsDialog(root, dispatcher.post, current_pose="lite", hands_enabled=False)
        assert "姿态模型：lite　手部检测：关闭" in settings.current_model_var.get()
        settings._on_close()
        # 窗口关后投递的回调被丢弃，不碰已销毁的控件
        compare.controller._post(lambda: compare.set_status("late"))
        dispatcher.pump()
        assert not compare.is_open() and not settings.is_open()
    finally:
        root.destroy()


def test_practice_controls_import_and_export_abort_when_window_closes(
    monkeypatch, headless_tk, tmp_path
):
    with headless_tk.modules("apps.tk.views.practice_controls", "apps.tk.views.widgets") as (
        (controls_mod, widgets_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(controls_mod, widgets_mod, tcl_error=tcl_error)

        def build_controls():
            root = headless_tk.widget(tcl_error=tcl_error)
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
                export=lambda rid, dst, **_k: exported.append((rid, dst)) or Path(dst)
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
    monkeypatch, headless_tk, tmp_path
):
    with headless_tk.modules("apps.tk.views.template_builder_dialog", "apps.tk.views.widgets") as (
        (tbd_mod, widgets_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(tbd_mod, widgets_mod, tcl_error=tcl_error)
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
            headless_tk.widget(tcl_error=tcl_error),
            lambda cb: cb(),
            controller_factory=lambda _v, _p: fake_ctrl,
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
        assert not dialog.result_text.alive
        with pytest.raises(tcl_error):
            dialog.result_text.delete("1.0", "end")
        assert started == []
        assert dialog.result_text.deleted == []


def test_recording_panel_and_controllers_abort_modals_when_closing_or_destroyed(
    monkeypatch, headless_tk, tmp_path
):
    with headless_tk.modules(
        "apps.tk.views.recording_panel",
        "apps.tk.views.widgets",
        "apps.tk.controllers.template_pools",
        "apps.tk.controllers.recording",
    ) as ((panel_mod, widgets_mod, pools_mod, rec_mod), tcl_error):
        headless_tk.patch_widgets(panel_mod, widgets_mod, tcl_error=tcl_error)
        from apps.tk.controllers.flags import LiveFlags

        root = headless_tk.widget(tcl_error=tcl_error)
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


def test_dialogs_abort_after_modal_close_in_compare_checks_and_benchmark(
    monkeypatch, headless_tk, tmp_path
):
    with headless_tk.modules(
        "apps.tk.views.compare_dialog",
        "apps.tk.views.practice_checks_dialog",
        "apps.tk.views.benchmark_dialog",
        "apps.tk.views.widgets",
    ) as ((cmp_mod, chk_mod, bench_mod, widgets_mod), tcl_error):
        headless_tk.patch_widgets(cmp_mod, chk_mod, bench_mod, widgets_mod, tcl_error=tcl_error)

        # 1) CompareDialog 多选添加模板：首项无效弹错期间关窗，循环立即中止且不碰已毁 listbox
        cmp_dlg = cmp_mod.CompareDialog(headless_tk.widget(tcl_error=tcl_error), lambda cb: cb())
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
        with pytest.raises(tcl_error):
            cmp_dlg.template_listbox.get(0, "end")

        # 2) PracticeChecksDialog.save 先完成全量落盘与回调，再弹 zero_enabled_actions；期间关窗不抛 TclError
        saved_callbacks: list[bool] = []
        chk_dlg = chk_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            stance="left",
            on_saved=lambda: saved_callbacks.append(True),
        )
        chk_dlg.set_group("stance:start", False)
        chk_dlg.set_group("stance:end", False)
        monkeypatch.setattr(chk_mod, "validate_and_save_checks", lambda _all, ids: set(ids))
        monkeypatch.setattr(chk_mod, "zero_enabled_actions", lambda _s: ["实战式"])
        monkeypatch.setattr(chk_mod.messagebox, "showinfo", lambda *_a, **_k: chk_dlg.close())
        assert chk_dlg.save() is True
        assert saved_callbacks == [True] and not chk_dlg.is_open()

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
        bench_dlg = bench_mod.BenchmarkDialog(
            headless_tk.widget(tcl_error=tcl_error), lambda cb: cb(), ctx
        )
        monkeypatch.setattr(type(bench_dlg.controller), "running", property(lambda _s: True))
        monkeypatch.setattr(
            bench_mod.messagebox, "askyesno", lambda *_a, **_k: bench_dlg.close() or True
        )
        bench_dlg.close_btn.command()
        assert not bench_dlg.is_open()


def test_compare_dialog_aborts_when_closed_during_file_dialogs(monkeypatch, headless_tk, tmp_path):
    with headless_tk.modules("apps.tk.views.compare_dialog", "apps.tk.views.widgets") as (
        (cmp_mod, widgets_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(cmp_mod, widgets_mod, tcl_error=tcl_error)

        # 1) 选目标视频文件框挂起期间关窗：静默中止且不改 target_video_var，也不碰已毁控件
        cmp_video = cmp_mod.CompareDialog(headless_tk.widget(tcl_error=tcl_error), lambda cb: cb())
        cmp_video.target_video_var.set("v.mp4")

        def close_and_return_video(**_kwargs):
            cmp_video.close()
            return "late.mp4"

        monkeypatch.setattr(cmp_mod.filedialog, "askopenfilename", close_and_return_video)
        cmp_video.browse_target_btn.command()
        assert not cmp_video.is_open()
        assert cmp_video.target_video_var.get() == "v.mp4"
        with pytest.raises(tcl_error):
            cmp_video.template_listbox.get(0, "end")

        # 2) 选模板文件框挂起期间关窗：关闭当前 compare_tpl 实例，不调用 add_template 且不弹错
        cmp_tpl = cmp_mod.CompareDialog(headless_tk.widget(tcl_error=tcl_error), lambda cb: cb())
        added_after_close: list[str] = []
        real_add_template = cmp_tpl.add_template

        def record_add_template(path: str) -> None:
            added_after_close.append(path)
            real_add_template(path)

        monkeypatch.setattr(cmp_tpl, "add_template", record_add_template)
        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            cmp_mod.messagebox,
            "showerror",
            lambda title, msg, **_k: errors.append((title, msg)),
        )

        def close_and_return_templates(**_kwargs):
            cmp_tpl.close()
            return (str(tmp_path / "late.npz"),)

        monkeypatch.setattr(cmp_mod.filedialog, "askopenfilenames", close_and_return_templates)
        cmp_tpl.add_tpl_btn.command()
        assert not cmp_tpl.is_open()
        assert added_after_close == []
        assert errors == []
        with pytest.raises(tcl_error):
            cmp_tpl.template_listbox.get(0, "end")


def _headless_overrides(headless_tk, tcl_error):
    base_cls = type(headless_tk.widget(tcl_error=tcl_error))

    class _FakeNotebook(base_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.tabs, self.selected = [], None

        def add(self, child, *, text: str = "", **_kw) -> None:
            self.tabs.append((child, text))
            if self.selected is None:
                self.selected = child

        def select(self, tab_id=None):
            if tab_id is None:
                return self.selected
            self.selected = tab_id

    class _FakeTree(base_cls):
        def selection(self) -> tuple[str, ...]:
            return ()

        def item(self, *_a, **_kw):
            return {"values": ()}

    return {
        "Notebook": _FakeNotebook,
        "Treeview": _FakeTree,
        "Separator": lambda *a, **kw: headless_tk.widget(*a, tcl_error=tcl_error, **kw),
        "Style": lambda *_a, **_k: SimpleNamespace(theme_use=lambda _t: None),
    }


def _patch_blocking_download(mp, ms):
    started, stop_seen = threading.Event(), threading.Event()
    dlg_mod, ctrl_mod = ms["apps.tk.views.settings_dialog"], ms["apps.tk.controllers.settings"]

    def fake_download(_spec, *, progress_cb, should_stop):
        progress_cb(1, 10)
        started.set()
        while not should_stop():
            threading.Event().wait(0.01)
        stop_seen.set()
        raise InterruptedError("cancelled")

    mp(
        dlg_mod,
        "SettingsController",
        lambda v, p: ctrl_mod.SettingsController(v, p, download=fake_download),
    )
    return started, stop_seen


def test_settings_lifecycle_helpers_cover_open_closed_and_cancel():
    calls: list[str] = []

    def stub(name: str, opened: bool, ok: bool = True):
        st = {"open": opened}

        def req() -> bool:
            calls.append(f"req:{name}")
            if ok:
                st["open"] = False
            return ok

        def close() -> None:
            calls.append(f"close:{name}")
            st["open"] = False

        return SimpleNamespace(is_open=lambda: st["open"], request_close=req, close=close)

    assert close_settings_for_mode_switch({}) is True
    assert close_settings_for_mode_switch({"settings": stub("s", False, False)}) and calls == []
    cancel_dlg = stub("settings", True, False)
    assert not close_settings_for_mode_switch({"settings": cancel_dlg}) and cancel_dlg.is_open()
    ok_dlg = stub("settings", True, True)
    assert close_settings_for_mode_switch({"settings": ok_dlg}) and not ok_dlg.is_open()
    dlgs = {"b": stub("b", False), "c": stub("c", True), "settings": stub("settings", True)}
    close_open_dialogs(dlgs, ("b", "c", "missing", "settings"))
    assert calls == ["req:settings", "req:settings", "close:c", "close:settings"]
    assert not dlgs["c"].is_open() and not dlgs["settings"].is_open()


def test_desktop_app_settings_lifecycle_mode_switch_guard_and_close(
    monkeypatch, headless_tk, tmp_path
):
    views = (
        "widgets capture_panel status_panel recording_panel practice_controls "
        "practice_checks_dialog practice_block preview_surface roi_overlay "
        "exam_workspace.setup_section exam_workspace.run_section exam_workspace.history_dialog "
        "exam_workspace.panel practice_result main_window rule_thresholds_tab settings_dialog "
        "compare_dialog template_builder_dialog benchmark_dialog"
    )
    mod_names = (
        "apps.tk.controllers.settings",
        "apps.tk.controllers.cameras",
        *(f"apps.tk.views.{n}" for n in views.split()),
        "apps.tk.app",
    )
    with headless_tk.modules(*mod_names) as (loaded, tcl_error):
        ms, mp = dict(zip(mod_names, loaded)), monkeypatch.setattr
        dlg_mod, app_mod = ms["apps.tk.views.settings_dialog"], ms["apps.tk.app"]
        headless_tk.patch_widgets(
            *loaded[2:],
            tcl_error=tcl_error,
            ttk_overrides=_headless_overrides(headless_tk, tcl_error),
        )
        spy_res = headless_tk.widget(tcl_error=tcl_error)
        mp(ms["apps.tk.views.main_window"], "FeedbackResultPanel", lambda *_a, **_k: spy_res)
        mp(ms["apps.tk.controllers.cameras"].CameraController, "start_enumeration", lambda _s: None)
        mp(app_mod, "load_record_dir", lambda: tmp_path / "records")
        started, stop_seen = _patch_blocking_download(mp, ms)
        created, orig_cls = [], dlg_mod.SettingsDialog
        mp(
            app_mod,
            "SettingsDialog",
            lambda *a, **k: created.append(orig_cls(*a, **k)) or created[-1],
        )
        cam_svc = SimpleNamespace(prepare=lambda _s: None, close=lambda _t=0.0: True)
        app = app_mod.DesktopApp(headless_tk.widget(tcl_error=tcl_error), camera_service=cam_svc)
        prompts, mb = [], dlg_mod.messagebox

        def set_choice(val):
            prompts.clear()
            mp(mb, "askyesnocancel", lambda *a, **_k: prompts.append(a) or val, raising=False)

        def assert_close_stops_download(dlg, close_fn):
            started.clear()
            stop_seen.clear()
            set_choice(None)
            dlg.rule_thresholds_tab.set_value("stance_elbow_min", "69")
            assert dlg.controller.download([SimpleNamespace(key="pose_lite", label="Pose Lite")])
            assert started.wait(2.0) and dlg.controller.busy
            close_fn()
            assert prompts == [] and not dlg.is_open() and stop_seen.wait(2.0)
            while dlg.controller.busy:
                threading.Event().wait(0.01)

        # 4) SettingsDialog.close() 直关路径：停止下载且不弹未保存确认，重复调用幂等安全
        app.open_settings()
        assert_close_stops_download(created[0], created[0].close)
        created[0].close()

        # 1) 设置存在未保存修改时切入练习或考试：取消/保存失败阻止切换，保存/放弃则放行并收口弹窗
        app.open_settings()
        dlg1 = created[1]
        dlg1.rule_thresholds_tab.set_value("stance_elbow_min", "999")
        set_choice(None)
        to_practice = app.window.student_practice_btn.cget("command")
        to_practice()
        assert app.modes.is_active("normal") and app.practice.practice is None and dlg1.is_open()
        app.window.exam_btn.cget("command")()
        assert app.modes.is_active("normal") and app.exam.exam_panel is None and dlg1.is_open()

        set_choice(True)
        mp(
            ms["apps.tk.views.rule_thresholds_tab"].messagebox,
            "showerror",
            lambda *_a, **_k: None,
            raising=False,
        )
        to_practice()
        assert app.modes.is_active("normal") and dlg1.is_open()
        dlg1.rule_thresholds_tab.set_value("stance_elbow_min", "74")
        to_practice()
        assert not dlg1.is_open() and app.modes.is_active("practice")
        assert app.practice.practice is not None
        assert load_feedback_config().stance_elbow_min == pytest.approx(74.0)

        # 2) 练习模式下调用 open_settings() 被拦截不创建新弹窗；考试工作台与开考后同理
        app.open_settings()
        assert len(created) == 2
        app.practice.exit()
        app.open_settings()
        dlg2 = created[2]
        dlg2.rule_thresholds_tab.set_value("stance_elbow_min", "71")
        set_choice(False)
        app.window.exam_btn.cget("command")()
        assert not dlg2.is_open() and app.exam.exam_panel is not None
        assert load_feedback_config().stance_elbow_min == pytest.approx(74.0)
        app.open_settings()
        app.exam.set_exam_mode(True)
        assert not app.modes.is_active("normal")
        app.open_settings()
        assert len(created) == 3
        app.exam.set_exam_mode(False)
        app.exam.exit()

        # 3) 主窗关窗时直接收口关闭已打开的设置弹窗（不弹确认、停止下载并销毁窗口）
        app.open_settings()
        assert_close_stops_download(created[3], app.close)
        app.shutdown.join_release(5.0)
