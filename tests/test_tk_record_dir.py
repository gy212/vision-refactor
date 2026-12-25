# -*- coding: utf-8 -*-
"""Issue #123 无头全链路回归：录制根目录单一真相源、空值/非法回退、选择器与手填确认及下游一致性。"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from core.foundation import PreferenceStore, load_record_dir, outputs_dir, save_record_dir
from core.live import camera_session
from core.media import PRIMARY, SECONDARY, CaptureSpec
from core.recording import RecordingService, SegmentRecorder
from core.workflows import list_exam_sessions

_VIEW_MODULES = (
    "widgets capture_panel status_panel recording_panel practice_controls "
    "practice_checks_dialog practice_block preview_surface roi_overlay "
    "exam_workspace.setup_section exam_workspace.run_section exam_workspace.history_dialog "
    "exam_workspace.panel practice_result main_window rule_thresholds_tab settings_dialog "
    "compare_dialog template_builder_dialog benchmark_dialog"
)
_MOD_NAMES = (
    "apps.tk.controllers.settings",
    "apps.tk.controllers.cameras",
    "apps.tk.controllers.recording",
    "apps.tk.controllers.benchmark",
    *(f"apps.tk.views.{name}" for name in _VIEW_MODULES.split()),
    "apps.tk.app",
)


class _FakeWriter:
    def write(self, _frame: Any) -> None:
        return None

    def release(self) -> None:
        return None


class _FakeFinalizer:
    def __init__(self) -> None:
        self.jobs: list[Any] = []
        self.busy = False

    def submit(self, segment: Any, plan: Any) -> bool:
        self.jobs.append(SimpleNamespace(segment=segment, plan=plan))
        return True

    def cancel_all(self) -> None:
        return None

    def close_budget_s(self) -> float:
        return 0.0

    @property
    def idle(self) -> bool:
        return not self.busy


def _fake_writer_factory(*, mkdir_parent: bool = False):
    def factory(path: Path, _fps: float, _size: tuple[int, int], _rotation: int = 0):
        target = Path(path)
        if mkdir_parent:
            target.parent.mkdir(parents=True, exist_ok=True)
        return _FakeWriter(), target, "fake"

    return factory


class _BenchView:
    def __init__(self, done: threading.Event) -> None:
        self.done = done
        self.problems: list[str] = []
        self.results: list[tuple[Any, ...]] = []

    def show_problem(self, message: str) -> None:
        self.problems.append(message)

    def set_running(self, _running: bool) -> None:
        return None

    def show_progress(self, _text: str, _done: float) -> None:
        return None

    def show_result(self, conclusion: Any, summary: Any, path: Any, error: Any) -> None:
        self.results.append((conclusion, summary, path, error))
        self.done.set()


class _FakePreview:
    def size_of(self, _role: str) -> tuple[int, int]:
        return (320, 180)

    def set_dual_visible(self, _visible: bool) -> None:
        return None

    def show(self, _images: Any, _sizes: Any) -> None:
        return None


class _FakeBenchCameras:
    def __init__(self) -> None:
        self.service = SimpleNamespace(open_stream=lambda _specs: "fake-stream")

    def selected_indices(self) -> tuple[int, int]:
        return (0, 1)

    def spec(self, index: int) -> CaptureSpec:
        return CaptureSpec(index, 640, 480)

    def label_for(self, index: int) -> str:
        return "正面相机" if index == 0 else "侧面相机"


def _headless_overrides(headless_tk: Any, tcl_error: type[Exception]) -> dict[str, Any]:
    base_cls = type(headless_tk.widget(tcl_error=tcl_error))

    class _FakeNotebook(base_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.tabs: list[tuple[Any, str]] = []
            self.selected: Any = None

        def add(self, child: Any, *, text: str = "", **_kw: Any) -> None:
            self.tabs.append((child, text))
            if self.selected is None:
                self.selected = child

        def select(self, tab_id: Any = None) -> Any:
            if tab_id is None:
                return self.selected
            self.selected = tab_id
            return None

    class _FakeTree(base_cls):
        def selection(self) -> tuple[str, ...]:
            return ()

        def item(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"values": ()}

    class _BindRecordingEntry(base_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.bindings: dict[str, list[Callable[..., Any]]] = {}

        def bind(self, sequence: str, func: Callable[..., Any], _add: str | None = None) -> str:
            self.bindings.setdefault(sequence, []).append(func)
            return f"bind-{sequence}"

    return {
        "Notebook": _FakeNotebook,
        "Treeview": _FakeTree,
        "Entry": _BindRecordingEntry,
        "Separator": lambda *a, **kw: headless_tk.widget(*a, tcl_error=tcl_error, **kw),
        "Style": lambda *_a, **_k: SimpleNamespace(theme_use=lambda _theme: None),
    }


@contextmanager
def _desktop_env(monkeypatch: pytest.MonkeyPatch, headless_tk: Any):
    with headless_tk.modules(*_MOD_NAMES) as (loaded, tcl_error):
        mods = dict(zip(_MOD_NAMES, loaded))
        headless_tk.patch_widgets(
            *loaded[4:],
            tcl_error=tcl_error,
            ttk_overrides=_headless_overrides(headless_tk, tcl_error),
        )
        spy_res = headless_tk.widget(tcl_error=tcl_error)
        monkeypatch.setattr(
            mods["apps.tk.views.main_window"], "FeedbackResultPanel", lambda *_a, **_k: spy_res
        )
        monkeypatch.setattr(
            mods["apps.tk.controllers.cameras"].CameraController,
            "start_enumeration",
            lambda _self: None,
        )

        def make_app(*, mkdir_parent: bool = False):
            root = headless_tk.widget(tcl_error=tcl_error)
            cam_svc = SimpleNamespace(prepare=lambda _s: None, close=lambda _t=0.0: True)
            app = mods["apps.tk.app"].DesktopApp(root, camera_service=cam_svc)
            app.flags.recording_ready = True
            app.flags.dual_active = True
            app.session.live = SimpleNamespace(active=lambda: True, state="running")
            service = RecordingService(
                _FakeFinalizer(),
                plan_for=app.recording.plan,
                recorder=SegmentRecorder(_fake_writer_factory(mkdir_parent=mkdir_parent)),
            )
            app.recording.service = service
            service.begin_session({"front": (4, 3), "side": (4, 3)}, 30.0)
            return app, root

        yield mods, make_app


def _begin_and_end(app: Any, *, write_frame: bool = False):
    segment = app.recording.begin()
    assert segment
    snap = app.recording.service.snapshot()
    if write_frame:
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        app.recording.service.write({"front": frame, "side": frame})
    app.recording.end(discard=True)
    return segment, snap.segment


def _wrap_save(monkeypatch: pytest.MonkeyPatch, rec_mod: Any) -> list[Path]:
    calls: list[Path] = []
    real_save = rec_mod.save_record_dir

    def tracked(path: Path | str) -> None:
        calls.append(Path(path))
        real_save(path)

    monkeypatch.setattr(rec_mod, "save_record_dir", tracked)
    return calls


def test_t1_default_dir_startup_and_empty_input(monkeypatch, headless_tk):
    assert not PreferenceStore().path().exists()
    expected = outputs_dir()
    with _desktop_env(monkeypatch, headless_tk) as (_mods, make_app):
        app, _root = make_app()
        assert app.recording.record_dir() == expected
        assert app.recording.record_base_dir == expected
        assert app.window.recording.record_dir_var.get() == str(expected)

        app.window.recording.record_dir_var.set("")
        assert app.recording.record_dir() == expected
        segment, snap_seg = _begin_and_end(app)
        assert segment.meta.base_dir == expected
        assert snap_seg.directory.parent.parent == expected
        assert app.window.recording.record_dir_var.get() == str(expected)


def test_t2_saved_dir_survives_clear_whitespace_and_invalid_inputs(
    monkeypatch, headless_tk, tmp_path
):
    dir_a = tmp_path / "dir_a"
    dir_a.mkdir()
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("x", encoding="utf-8")
    save_record_dir(dir_a)

    invalid_inputs = [
        "",
        "   ",
        str(bad_file),
        str(bad_file / "sub"),
        "bad\x00dir",
        "bad<dir>",
        "foo:bar",
    ]
    with _desktop_env(monkeypatch, headless_tk) as (_mods, make_app):
        app, _root = make_app()
        assert app.recording.record_dir() == dir_a
        for raw in invalid_inputs:
            app.window.recording.record_dir_var.set(raw)
            assert app.recording.record_dir() == dir_a
            segment, snap_seg = _begin_and_end(app)
            assert segment.meta.base_dir == dir_a
            assert snap_seg.directory.parent.parent == dir_a
            assert app.window.recording.record_dir_var.get() == str(dir_a)
            assert app.recording.record_base_dir == dir_a
            assert load_record_dir() == dir_a


def test_t3_chooser_updates_ssot_for_query_clear_record_and_restart(
    monkeypatch, headless_tk, tmp_path
):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    save_record_dir(dir_a)

    with _desktop_env(monkeypatch, headless_tk) as (mods, make_app):
        panel_mod = mods["apps.tk.views.recording_panel"]
        app, root = make_app()
        seen_calls: list[dict[str, Any]] = []

        def pick_b(**kwargs: Any) -> str:
            seen_calls.append(dict(kwargs))
            return str(dir_b)

        monkeypatch.setattr(panel_mod.filedialog, "askdirectory", pick_b)
        app.recording.choose_record_dir()
        assert seen_calls[0]["initialdir"] == str(dir_a)
        assert seen_calls[0]["parent"] is root
        assert app.window.recording.record_dir_var.get() == str(dir_b)
        assert app.recording.record_base_dir == dir_b
        assert app.recording.record_dir() == dir_b

        app.window.recording.record_dir_var.set("")
        assert app.recording.record_dir() == dir_b
        segment, snap_seg = _begin_and_end(app)
        assert segment.meta.base_dir == dir_b
        assert snap_seg.directory.parent.parent == dir_b
        assert app.window.recording.record_dir_var.get() == str(dir_b)

        app.window.recording.record_dir_var.set("")
        monkeypatch.setattr(
            panel_mod.filedialog,
            "askdirectory",
            lambda **kw: seen_calls.append(dict(kw)) or "",
        )
        app.recording.choose_record_dir()
        assert seen_calls[1]["initialdir"] == str(dir_b)

        assert load_record_dir() == dir_b
        restarted, _root2 = make_app()
        assert restarted.window.recording.record_dir_var.get() == str(dir_b)
        assert restarted.recording.record_base_dir == dir_b
        assert restarted.recording.record_dir() == dir_b


def test_t4_cancel_invalid_and_close_during_picker_leave_prefs_untouched(
    monkeypatch, headless_tk, tmp_path
):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("x", encoding="utf-8")
    save_record_dir(dir_a)
    prefs_file = PreferenceStore().path()
    before_bytes = prefs_file.read_bytes()

    with _desktop_env(monkeypatch, headless_tk) as (mods, make_app):
        panel_mod = mods["apps.tk.views.recording_panel"]
        save_calls = _wrap_save(monkeypatch, mods["apps.tk.controllers.recording"])
        app, root = make_app()

        for initial_box in (str(dir_a), ""):
            for chosen in ("", "   ", str(bad_file)):
                app.window.recording.record_dir_var.set(initial_box)
                monkeypatch.setattr(panel_mod.filedialog, "askdirectory", lambda c=chosen, **_kw: c)
                app.recording.choose_record_dir()
                assert save_calls == []
                assert prefs_file.read_bytes() == before_bytes
                assert app.recording.record_base_dir == dir_a
                assert app.window.recording.record_dir_var.get() == initial_box
                assert app.recording.record_dir() == dir_a
                assert load_record_dir() == dir_a

            app.window.recording.record_dir_var.set(initial_box)

            def close_flag_during_pick(**_kw: Any) -> str:
                app.flags.closing = True
                return str(dir_b)

            monkeypatch.setattr(panel_mod.filedialog, "askdirectory", close_flag_during_pick)
            app.recording.choose_record_dir()
            app.flags.closing = False
            assert save_calls == []
            assert prefs_file.read_bytes() == before_bytes
            assert app.recording.record_base_dir == dir_a
            assert app.window.recording.record_dir_var.get() == initial_box
            assert app.recording.record_dir() == dir_a
            assert load_record_dir() == dir_a

        app.window.recording.record_dir_var.set("")

        def destroy_during_pick(**_kw: Any) -> str:
            root.destroy()
            return str(dir_b)

        monkeypatch.setattr(panel_mod.filedialog, "askdirectory", destroy_during_pick)
        app.recording.choose_record_dir()
        assert save_calls == []
        assert prefs_file.read_bytes() == before_bytes
        assert app.recording.record_base_dir == dir_a
        assert app.window.recording.record_dir_var.get() == ""
        assert app.recording.record_dir() == dir_a
        assert load_record_dir() == dir_a


def test_t5_typed_existing_dir_commits_on_return_and_focus_out(monkeypatch, headless_tk, tmp_path):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_c = tmp_path / "dir_c"
    for directory in (dir_a, dir_b, dir_c):
        directory.mkdir()
    save_record_dir(dir_a)

    with _desktop_env(monkeypatch, headless_tk) as (mods, make_app):
        save_calls = _wrap_save(monkeypatch, mods["apps.tk.controllers.recording"])
        app, _root = make_app()
        entry = app.window.recording.record_dir_entry
        assert "<Return>" in entry.bindings
        assert "<FocusOut>" in entry.bindings

        app.window.recording.record_dir_var.set(f"  {dir_b}  ")
        entry.bindings["<Return>"][-1](SimpleNamespace(widget=entry))
        assert app.window.recording.record_dir_var.get() == str(dir_b)
        assert app.recording.record_base_dir == dir_b
        assert load_record_dir() == dir_b
        assert save_calls == [dir_b]

        entry.bindings["<FocusOut>"][-1](SimpleNamespace(widget=entry))
        assert save_calls == [dir_b]

        app.window.recording.record_dir_var.set(f"  {dir_c}  ")
        entry.bindings["<FocusOut>"][-1](SimpleNamespace(widget=entry))
        assert app.window.recording.record_dir_var.get() == str(dir_c)
        assert app.recording.record_base_dir == dir_c
        assert load_record_dir() == dir_c
        assert save_calls == [dir_b, dir_c]

        app.window.recording.record_dir_var.set("")
        entry.bindings["<FocusOut>"][-1](SimpleNamespace(widget=entry))
        assert app.recording.commit_record_dir() == dir_c
        assert app.window.recording.record_dir_var.get() == str(dir_c)
        assert "录制目录不能为空" in app.window.status.status_var.get()
        assert app.recording.record_dir() == dir_c
        segment, _snap_seg = _begin_and_end(app)
        assert segment.meta.base_dir == dir_c
        assert load_record_dir() == dir_c

        app.flags.closing = True
        app.window.recording.record_dir_var.set(str(dir_b))
        assert app.recording.commit_record_dir() == dir_c
        assert app.recording.record_base_dir == dir_c
        assert len(save_calls) == 3


def test_t6_typed_uncreated_dir_does_not_overwrite_confirmed_until_begin(
    monkeypatch, headless_tk, tmp_path
):
    dir_a = tmp_path / "dir_a"
    dir_a.mkdir()
    b_new = tmp_path / "b_new"
    save_record_dir(dir_a)
    prefs_file = PreferenceStore().path()
    before_bytes = prefs_file.read_bytes()

    with _desktop_env(monkeypatch, headless_tk) as (mods, make_app):
        save_calls = _wrap_save(monkeypatch, mods["apps.tk.controllers.recording"])
        app, _root = make_app(mkdir_parent=True)

        app.window.recording.record_dir_var.set(str(b_new))
        assert app.recording.commit_record_dir() == dir_a
        assert app.recording.record_base_dir == dir_a
        assert app.window.recording.record_dir_var.get() == str(dir_a)
        assert "录制目录不存在" in app.window.status.status_var.get()
        assert save_calls == []
        assert prefs_file.read_bytes() == before_bytes
        assert load_record_dir() == dir_a
        assert app.recording.record_dir() == dir_a

        app.window.recording.record_dir_var.set("")
        assert app.recording.record_dir() == dir_a
        fallback_seg, _snap_a = _begin_and_end(app)
        assert fallback_seg.meta.base_dir == dir_a

        app.window.recording.record_dir_var.set(str(b_new))
        created_seg, snap_b = _begin_and_end(app, write_frame=True)
        assert created_seg.meta.base_dir == b_new
        assert snap_b.directory.parent.parent == b_new
        assert app.recording.record_base_dir == b_new
        assert json.loads(prefs_file.read_text(encoding="utf-8"))["record_dir"] == str(b_new)
        assert b_new.is_dir()
        assert load_record_dir() == b_new


def test_t7_downstream_exam_benchmark_and_template_builder_stay_aligned(
    monkeypatch, headless_tk, tmp_path
):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    (dir_a / "exam_run_a").mkdir(parents=True)
    (dir_b / "exam_run_b").mkdir(parents=True)
    save_record_dir(dir_a)

    with _desktop_env(monkeypatch, headless_tk) as (mods, make_app):
        panel_mod = mods["apps.tk.views.recording_panel"]
        bench_mod = mods["apps.tk.controllers.benchmark"]
        tbd_mod = mods["apps.tk.views.template_builder_dialog"]
        app, root = make_app()

        monkeypatch.setattr(
            bench_mod.shutil, "disk_usage", lambda _p: SimpleNamespace(free=20 * 2**30)
        )
        monkeypatch.setattr(
            bench_mod, "save_benchmark_report", lambda _r, _d: tmp_path / "bench.json"
        )
        specs = {PRIMARY: CaptureSpec(0, 640, 480), SECONDARY: CaptureSpec(1, 640, 480)}
        bench_ctx = bench_mod.BenchmarkContext(
            cameras=_FakeBenchCameras(),
            session_active=lambda: False,
            mode_name=lambda: "normal",
            rotation_of=lambda _role: 0,
            pose_variant=lambda: "lite",
            enable_hands=lambda: False,
            record_dir=app.recording.record_dir,
            post=lambda cb: cb(),
            session_config=lambda: camera_session(specs),
            preview=_FakePreview(),
        )

        def assert_aligned(expected_dir: Path, expected_run_id: str) -> None:
            assert app.recording.record_dir() == expected_dir

            exam_root = app.exam.exam_record_dir()
            assert exam_root == expected_dir
            sessions = list_exam_sessions(exam_root)
            assert [s.run_id for s in sessions] == [expected_run_id]
            assert sessions[0].run_dir.parent == expected_dir

            done = threading.Event()
            captured: dict[str, Any] = {}

            def fake_run(setup: Any, _cancel: Any, _progress: Any) -> dict[str, Any]:
                captured["setup"] = setup
                captured["thread"] = threading.current_thread()
                return {"kind": "recording_benchmark", "ok": True, "summary": ["ok"]}

            monkeypatch.setattr(bench_mod, "run_recording_benchmark", fake_run)
            bench_ctrl = bench_mod.BenchmarkController(bench_ctx, _BenchView(done))
            assert bench_ctrl.problem() is None
            bench_ctrl.start()
            assert done.wait(2.0)
            captured["thread"].join(2.0)
            assert not captured["thread"].is_alive()
            assert captured["setup"].work_dir.parent == expected_dir
            assert captured["setup"].extra["record_dir"] == str(expected_dir)

            dlg = tbd_mod.TemplateBuilderDialog(
                root, post=lambda cb: cb(), record_dir=app.recording.record_dir
            )
            try:
                picker_calls: list[str | None] = []
                monkeypatch.setattr(
                    tbd_mod.filedialog,
                    "askdirectory",
                    lambda **kw: picker_calls.append(kw.get("initialdir")) or "",
                )
                dlg.pick_dir_btn.command()
                assert picker_calls == [str(expected_dir)]
            finally:
                dlg.close()

            segment, snap_seg = _begin_and_end(app)
            assert segment.meta.base_dir == expected_dir
            assert snap_seg.directory.parent.parent == expected_dir

        assert_aligned(dir_a, "run_a")
        app.window.recording.record_dir_var.set("")
        assert_aligned(dir_a, "run_a")

        monkeypatch.setattr(panel_mod.filedialog, "askdirectory", lambda **_kw: str(dir_b))
        app.recording.choose_record_dir()
        assert_aligned(dir_b, "run_b")
        app.window.recording.record_dir_var.set("")
        assert_aligned(dir_b, "run_b")
