# -*- coding: utf-8 -*-
"""异步加载、取消控制、不确定进度条与失败反馈回归测试（覆盖 7 项桌面体验修复）。"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from apps.tk.controllers import record_dir as rec_dir
from apps.tk.controllers.cameras import CameraController
from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
from apps.tk.controllers.flags import LiveFlags
from apps.tk.controllers.settings import SettingsController
from core.foundation import CancelToken, TaskGroup
from core.media import CameraDevice as CameraEntry, CatalogSnapshot
from core.workflows import ModeManager
from tests.tk_headless_doubles import FakeVar, FakeWidget


class _SpyProgressbar(FakeWidget):
    """记录 ``start`` / ``stop`` 与当前 ``mode`` 的无头 Progressbar 替身。"""

    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.start_calls: list[Any] = []
        self.stop_calls: int = 0

    def start(self, interval: Any = None) -> None:
        self.start_calls.append(interval)

    def stop(self) -> None:
        self.stop_calls += 1


def _write_dummy_avi(path: Path, frames: int = 4) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.full((24, 32, 3), 40 + idx * 20, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


def _sample_evidence_record(video_name: str = "front.avi") -> tuple[dict[str, Any], dict[str, Any]]:
    lms = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]
    ev_item = {
        "id": "front:1",
        "view": "front",
        "frame": 1,
        "time": 0.1,
        "landmarks": lms,
        "validMask": [True] * 33,
    }
    check = {
        "id": "stance:start:front:guard",
        "action": "stance",
        "actionLabel": "实战式",
        "phase": "start",
        "phaseLabel": "开始实战式",
        "part": "上肢",
        "name": "护手位置偏低",
        "status": "candidate",
        "reason": "护手偏低",
        "evidence": ["front:1"],
        "evidenceDetails": [
            {
                "ref": "front:1",
                "checkId": "stance:start:front:guard",
                "purpose": "primary",
                "representative": True,
                "repetition": 1,
                "highlightJoints": [15],
            }
        ],
    }
    record = {
        "id": "a" * 32,
        "action": "stance",
        "stance": "left",
        "videos": {"front": video_name},
        "result": {"schemaVersion": 1, "checks": [check], "evidence": [ev_item]},
    }
    return record, check


# ------------------------------------------------------------------ Req 1: EvidenceWindow async
def test_evidence_window_loads_async_and_cancels_on_early_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk 不可用：{exc}")
    root.withdraw()
    try:
        from apps.tk.dispatcher import UiDispatcher
        from apps.tk.views import evidence_window as ev_mod
        from apps.tk.views.practice_history import EvidenceWindow as ReExportedEvidenceWindow

        assert ReExportedEvidenceWindow is ev_mod.EvidenceWindow

        rec_dir_path = tmp_path / ("a" * 32)
        rec_dir_path.mkdir()
        _write_dummy_avi(rec_dir_path / "front.avi")
        record, check = _sample_evidence_record()

        entered = threading.Event()
        release = threading.Event()
        worker_threads: list[int] = []
        orig_prefetch = ev_mod._prefetch_history_frames

        def slow_prefetch(selections, catalog, rec, directory, *, cancel_token=None):
            worker_threads.append(threading.get_ident())
            entered.set()
            assert release.wait(timeout=5.0)
            return orig_prefetch(selections, catalog, rec, directory, cancel_token=cancel_token)

        monkeypatch.setattr(ev_mod, "_prefetch_history_frames", slow_prefetch)
        dispatcher = UiDispatcher(root)
        tasks = TaskGroup("test-evidence")

        # 1) 打开立刻返回并展示加载中占位，后台线程解码完成后经 UiDispatcher 渲染图像
        win = ev_mod.EvidenceWindow(
            root, record, check, rec_dir_path, post=dispatcher.post, tasks=tasks
        )
        assert win._loading_label is not None
        assert "正在加载证据帧" in str(win._loading_label.cget("text"))
        assert win.window._photos == []
        assert entered.wait(timeout=5.0)
        assert worker_threads[-1] != threading.get_ident()

        release.set()
        assert win.wait_idle(timeout=5.0)
        dispatcher.pump()
        assert win._loading_label is None
        assert len(win.window._photos) == 1
        win.destroy()

        # 2) 提前关窗：取消令牌生效且迟到回调被丢弃，不抛 TclError
        entered.clear()
        release.clear()
        seen_tokens: list[CancelToken] = []

        def cancel_prefetch(selections, catalog, rec, directory, *, cancel_token=None):
            assert cancel_token is not None
            seen_tokens.append(cancel_token)
            entered.set()
            assert release.wait(timeout=5.0)
            return orig_prefetch(selections, catalog, rec, directory, cancel_token=cancel_token)

        monkeypatch.setattr(ev_mod, "_prefetch_history_frames", cancel_prefetch)
        win2 = ev_mod.EvidenceWindow(
            root, record, check, rec_dir_path, post=dispatcher.post, tasks=tasks
        )
        assert entered.wait(timeout=5.0)
        win2.destroy()
        assert seen_tokens[-1].cancelled
        release.set()
        assert win2.wait_idle(timeout=5.0)
        dispatcher.pump()
        assert win2.window._photos == []
    finally:
        root.destroy()


# ------------------------------------------------------------------ Req 2: Template write errors
@pytest.mark.parametrize(
    ("exc", "expected_substr"),
    [
        (PermissionError("locked by Excel"), "Excel"),
        (OSError("disk full"), "disk full"),
    ],
)
def test_exam_workspace_download_template_catches_errors(
    monkeypatch: pytest.MonkeyPatch, exc: Exception, expected_substr: str
) -> None:
    from apps.tk.controllers import exam_workspace_ctrl as mod

    errors: list[tuple[str, str]] = []
    infos: list[tuple[str, str]] = []
    ctrl = object.__new__(ExamWorkspaceController)
    ctrl._exited = False
    ctrl.panel = SimpleNamespace(
        ask_save_template=lambda: "C:/locked/template.xlsx",
        is_open=lambda: True,
        error=lambda t, m: errors.append((t, m)),
        info=lambda t, m: infos.append((t, m)),
    )
    monkeypatch.setattr(mod.wf, "write_import_template", lambda _path: (_ for _ in ()).throw(exc))

    ctrl.on_download_template()
    assert infos == []
    assert len(errors) == 1
    assert errors[0][0] == "保存模板失败"
    assert expected_substr in errors[0][1]


# ------------------------------------------------------------------ Req 3, 4, 5a: SettingsDialog
def test_settings_dialog_cancel_close_prompt_and_indeterminate_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk 不可用：{exc}")
    root.withdraw()
    try:
        from apps.tk.dispatcher import UiDispatcher
        from apps.tk.views import settings_dialog as dlg_mod

        started = threading.Event()
        stop_seen = threading.Event()
        dispatcher = UiDispatcher(root)

        def fake_download(_spec, *, progress_cb, should_stop):
            progress_cb(2 * 1024 * 1024, None)
            started.set()
            while not should_stop():
                threading.Event().wait(0.01)
            stop_seen.set()
            raise InterruptedError("cancelled")

        monkeypatch.setattr(
            dlg_mod,
            "SettingsController",
            lambda view, post: SettingsController(view, post, download=fake_download),
        )
        dlg = dlg_mod.SettingsDialog(root, dispatcher.post)
        assert str(dlg.cancel_btn.cget("state")) == "disabled"
        assert dlg.controller.cancel_download() is False

        # 1) 开始下载：取消按钮启用，未知总大小时切换为 indeterminate
        spec = SimpleNamespace(key="pose_lite", label="Pose Lite")
        assert dlg.controller.download([spec]) is True
        assert str(dlg.cancel_btn.cget("state")) == "normal"
        assert started.wait(timeout=5.0)
        dispatcher.pump()
        assert str(dlg.progress_bar.cget("mode")) == "indeterminate"
        assert "2.0 MB" in dlg.progress_text_var.get()

        # 2) 下载中点击关闭：用户选“否”时保持打开且继续下载
        asks: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            dlg_mod.messagebox, "askyesno", lambda *a, **_k: asks.append(a) or False
        )
        assert dlg.request_close() is False
        assert len(asks) == 1
        assert dlg.is_open() and dlg.controller.busy and not stop_seen.is_set()

        # 3) 点击取消下载按钮：中断下载但不关闭弹窗，恢复按钮与 determinate 模式
        dlg.cancel_download()
        assert stop_seen.wait(timeout=5.0)
        while dlg.controller.busy:
            threading.Event().wait(0.01)
        dispatcher.pump()
        assert dlg.is_open()
        assert dlg.status_var.get() == "下载已取消。"
        assert str(dlg.cancel_btn.cget("state")) == "disabled"
        assert str(dlg.download_all_btn.cget("state")) == "normal"
        assert str(dlg.progress_bar.cget("mode")) == "determinate"

        # 4) 再次下载并在关闭确认选“是”：中断下载并关闭弹窗
        started.clear()
        stop_seen.clear()
        assert dlg.controller.download([spec]) is True
        assert started.wait(timeout=5.0)
        monkeypatch.setattr(dlg_mod.messagebox, "askyesno", lambda *_a, **_k: True)
        assert dlg.request_close() is True
        assert not dlg.is_open()
        assert stop_seen.wait(timeout=5.0)
        while dlg.controller.busy:
            threading.Event().wait(0.01)
    finally:
        root.destroy()


# ------------------------------------------------------------------ Req 5b: ProgressPanel
def test_progress_panel_indeterminate_start_and_stop(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any
) -> None:
    with headless_tk.modules("apps.tk.views.widgets") as ((widgets_mod,), tcl_error):
        headless_tk.patch_widgets(
            widgets_mod,
            tcl_error=tcl_error,
            ttk_overrides={
                "Progressbar": lambda m=None, **kw: _SpyProgressbar(m, tcl_error=tcl_error, **kw)
            },
        )
        parent = headless_tk.widget(tcl_error=tcl_error)
        text_var = FakeVar("")
        panel = widgets_mod.ProgressPanel(parent, text_var)

        # total <= 0: 切到 indeterminate 并启动动画（重复调用不重复 start）
        panel.show("准备中", 0, 0)
        assert panel.bar.cget("mode") == "indeterminate"
        assert len(panel.bar.start_calls) == 1
        assert text_var.get() == "准备中…"
        panel.show("准备中", 0, 0)
        assert len(panel.bar.start_calls) == 1

        # total > 0: 停止动画并切回 determinate
        panel.show("推理中", 2, 4)
        assert panel.bar.stop_calls == 1
        assert panel.bar.cget("mode") == "determinate"
        assert panel.bar.attrs["value"] == 2.0
        assert "2/4" in text_var.get()

        # 再次切回 indeterminate 然后 hide()：必须 stop 并恢复 determinate
        panel.show("收尾中", 0, -1)
        assert panel.bar.cget("mode") == "indeterminate"
        assert len(panel.bar.start_calls) == 2
        panel.hide()
        assert panel.bar.stop_calls == 2
        assert panel.bar.cget("mode") == "determinate"


# ------------------------------------------------------------------ Req 6: Async loading texts
def test_camera_enumeration_sets_scanning_and_completion_status() -> None:
    statuses: list[str] = []
    pending: list[Any] = []
    view = SimpleNamespace(
        camera_combo=FakeWidget(),
        camera_combo_2=FakeWidget(),
        refresh_btn=FakeWidget(),
        swap_btn=FakeWidget(),
        camera_choice=FakeVar(""),
        camera_choice_2=FakeVar("无（单摄像头）"),
        source_hint_var=FakeVar(""),
    )
    service = SimpleNamespace(
        refresh=lambda on_done: pending.append(on_done),
        prepare=lambda _specs: None,
    )
    ctrl = CameraController(
        view,
        service,
        modes=ModeManager(),
        flags=LiveFlags(),
        post=lambda cb: cb(),
        session_active=lambda: False,
        set_status=statuses.append,
    )

    ctrl.start_enumeration()
    assert statuses[-1] == "正在扫描可用摄像头…"
    pending.pop()(CatalogSnapshot((CameraEntry(label="摄像头 0", index=0),), ok=True))
    assert "1 个可用摄像头" in statuses[-1]

    ctrl.start_enumeration()
    assert statuses[-1] == "正在扫描可用摄像头…"
    pending.pop()(CatalogSnapshot((), ok=True))
    assert statuses[-1] == "未检测到可用摄像头"


def test_practice_export_and_history_refresh_display_loading_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.test_practice_history_async_ui import build_protocol_harness

    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, _history_mod):
        h.set_identity("001", "学员甲")
        rec = h.add_stored_record("001", "学员甲", "样例", tag="load_txt")
        h.controller.show_result(rec)

        # 1) 练习 HTML 导出：启动时展示加载文案，结束后替换为成功文案
        exp_entered, exp_release = threading.Event(), threading.Event()
        orig_export = h.store.export

        def blocked_export(rid: str, dest: Path, **kw: Any) -> Path:
            exp_entered.set()
            assert exp_release.wait(timeout=5.0)
            return orig_export(rid, dest, **kw)

        out = tmp_path / "report.html"
        monkeypatch.setattr(h.store, "export", blocked_export)
        monkeypatch.setattr(controls_mod.filedialog, "asksaveasfilename", lambda **_k: str(out))
        monkeypatch.setattr(controls_mod.messagebox, "showinfo", lambda *_a, **_k: None)

        h.controls.export()
        assert exp_entered.wait(timeout=5.0)
        assert "正在导出图文报告" in h.block.status_var.get()
        assert "report.html" in h.block.status_var.get()
        exp_release.set()
        h.drain_export()
        assert "已成功导出" in h.block.status_var.get()

        # 2) 历史窗刷新：扫描期间 history_title 展示加载文案，完成后替换为记录计数
        list_entered, list_release = threading.Event(), threading.Event()
        orig_list = h.store.list

        def blocked_list(sid: str) -> list[dict[str, Any]]:
            list_entered.set()
            assert list_release.wait(timeout=5.0)
            return orig_list(sid)

        monkeypatch.setattr(h.store, "list", blocked_list)
        h.controls.open_history()
        hist = h.controls.history_window
        assert hist is not None
        assert list_entered.wait(timeout=5.0)
        assert "正在加载历史记录" in str(hist.history_title.cget("text"))
        list_release.set()
        h.drain_history()
        assert "学号：001" in str(hist.history_title.cget("text"))
        hist.destroy()


# ------------------------------------------------------------------ Req 7: commit_typed feedback
def test_commit_typed_reverts_invalid_and_missing_paths_with_status(tmp_path: Path) -> None:
    confirmed = tmp_path / "confirmed"
    confirmed.mkdir()
    missing = tmp_path / "does_not_exist"
    flags = LiveFlags()
    saved: list[Path] = []
    statuses: list[str] = []
    panel = SimpleNamespace(record_dir_var=FakeVar(value=str(missing)), is_open=lambda: True)

    # 不存在路径：回退输入框并报告原因
    res = rec_dir.commit_typed(
        panel, confirmed, flags, save=lambda p: saved.append(Path(p)), on_status=statuses.append
    )
    assert res == confirmed
    assert panel.record_dir_var.get() == str(confirmed)
    assert saved == []
    assert statuses and "不存在" in statuses[-1]

    # 空路径：回退输入框并报告原因
    panel.record_dir_var.set("   ")
    res2 = rec_dir.commit_typed(
        panel, confirmed, flags, save=lambda p: saved.append(Path(p)), on_status=statuses.append
    )
    assert res2 == confirmed
    assert panel.record_dir_var.get() == str(confirmed)
    assert "不能为空" in statuses[-1]

    # 非法路径（含 NUL 字节）：回退输入框并报告原因
    panel.record_dir_var.set("bad\x00path")
    res3 = rec_dir.commit_typed(
        panel, confirmed, flags, save=lambda p: saved.append(Path(p)), on_status=statuses.append
    )
    assert res3 == confirmed
    assert panel.record_dir_var.get() == str(confirmed)
    assert "无效" in statuses[-1]
