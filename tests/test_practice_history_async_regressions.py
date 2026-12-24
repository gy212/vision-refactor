# -*- coding: utf-8 -*-
"""PR #157 并发退出竞态、异常/取消恢复与历史窗交互一致性回归测试。"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import apps.tk.controllers.async_loader as async_loader_mod
from apps.tk.controllers.practice_history import (
    HistoryListRequest,
    PracticeExportCoordinator,
    PracticeHistoryLoader,
    select_history_target,
)
from core.foundation import CancelToken, Cancelled, TaskGroup
from tests.test_practice_history_async_ui import (
    WAIT_S,
    _gate,
    _spy_box,
    build_protocol_harness,
)


class _TrackedLock:
    """跟踪持锁状态的非重入锁包装器，用于确定性捕获工作线程放锁退出边界。"""

    def __init__(self, real_lock: Any, state: list[bool]) -> None:
        self._lock, self._state = real_lock, state

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        acquired = bool(self._lock.acquire(*args, **kwargs))
        if acquired:
            self._state[0] = True
        return acquired

    def release(self) -> None:
        self._state[0] = False
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_exc: Any) -> None:
        self.release()


class _TracedTaskGroup(TaskGroup):
    """包装投递到工作线程的入口，在首个任务完成后于放锁退出边界触发门控事件。"""

    def __init__(
        self,
        name: str,
        held_state: list[bool],
        after_first: threading.Event,
        at_exit_window: threading.Event,
        allow_exit: threading.Event,
    ) -> None:
        super().__init__(name)
        self._held, self._after_first = held_state, after_first
        self._at_exit_window, self._allow_exit = at_exit_window, allow_exit

    def spawn(self, name: str, fn: Any, **kwargs: Any) -> Any:
        def wrapped(token: CancelToken) -> Any:
            saw_recheck = [False]
            armed = [True]

            def trace(frame: Any, event: str, _arg: Any) -> Any:
                if frame.f_code.co_name == "_worker_loop" and event == "line":
                    if armed[0] and self._after_first.is_set():
                        if self._held[0]:
                            saw_recheck[0] = True
                        elif saw_recheck[0]:
                            armed[0] = False
                            self._at_exit_window.set()
                            self._allow_exit.wait(timeout=WAIT_S)
                return trace

            sys.settrace(trace)
            try:
                return fn(token)
            finally:
                sys.settrace(None)

        return super().spawn(name, wrapped, **kwargs)


@pytest.mark.parametrize("second_kind", ["list", "record"])
def test_loader_normal_exit_window_does_not_lose_concurrent_request(
    monkeypatch: pytest.MonkeyPatch, second_kind: str
):
    """工作线程空队列放锁退出间隙并发提交列表或详情请求，不得丢失或使 ``wait_idle`` 超时。"""
    held = [False]
    orig_lock = threading.Lock
    monkeypatch.setattr(async_loader_mod.threading, "Lock", lambda: _TrackedLock(orig_lock(), held))
    after_first, at_exit_window, allow_exit = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    calls: list[tuple[str, str]] = []
    loaded: list[tuple[str, str]] = []

    class _FakeStore:
        def list(self, sid: str) -> list[dict[str, Any]]:
            calls.append(("list", sid))
            after_first.set()
            return [{"id": sid}]

        def get(self, rid: str) -> dict[str, Any]:
            calls.append(("record", rid))
            return {"id": rid}

    tasks = _TracedTaskGroup("race-exit", held, after_first, at_exit_window, allow_exit)
    loader = PracticeHistoryLoader(
        post=lambda cb: cb(),
        tasks=tasks,
        owner="hist-race",
        history_provider=_FakeStore,
        on_list_loaded=lambda req, _rows: loaded.append(("list", req.student_id)),
        on_list_error=lambda _req, exc: pytest.fail(f"unexpected list error: {exc}"),
        on_record_loaded=lambda rid, _rec: loaded.append(("record", rid)),
        on_record_error=lambda _rid, exc: pytest.fail(f"unexpected record error: {exc}"),
    )
    try:
        loader.request_list(HistoryListRequest("S1", None, None, None))
        assert at_exit_window.wait(timeout=WAIT_S), "未进入工作线程退出边界"
        if second_kind == "list":
            loader.request_list(HistoryListRequest("S2", None, None, None))
            expected = [("list", "S1"), ("list", "S2")]
        else:
            loader.request_record("rec-2")
            expected = [("list", "S1"), ("record", "rec-2")]
        allow_exit.set()
        assert loader.wait_idle(WAIT_S)
        assert calls == expected and loaded == expected
        assert not loader.loading_list and loader.loading_detail_id is None
        assert not loader.has_pending_list
    finally:
        allow_exit.set()
        loader.close()
        tasks.cancel(reason="test_done")
        tasks.join_until(time.monotonic() + WAIT_S)


def test_export_coordinator_releases_active_flag_when_post_rejected():
    """``post`` 返回 ``False`` 拒收完成回调时，导出协调器释放忙态而非永久卡死。"""
    tasks = TaskGroup("exp-reject")
    busy_events: list[bool] = []

    class _FakeStore:
        def export(self, _rid: str, dest: Path, **_kw: Any) -> Path:
            return dest

    coord = PracticeExportCoordinator(
        post=lambda _cb: False,
        tasks=tasks,
        history_provider=_FakeStore,
        current_student_id=lambda: "001",
        is_analysis_busy=lambda: False,
        on_busy_changed=busy_events.append,
        on_succeeded=lambda _res: pytest.fail("post 被拒时不应触发成功回调"),
        on_failed=lambda _fail: pytest.fail("post 被拒时不应触发失败回调"),
    )
    try:
        assert coord.start_export({"id": "r1", "revision": 1}, Path("/tmp/out.html"))
        assert coord.wait_idle(WAIT_S)
        assert not coord.exporting and busy_events == [True]
    finally:
        coord.close()
        tasks.cancel(reason="test_done")
        tasks.join_until(time.monotonic() + WAIT_S)


def test_loader_runtime_error_and_cancelled_keep_worker_alive_and_restore_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """``list``/``get`` 抛 ``RuntimeError`` 或 ``Cancelled`` 时不中断工作线程且正确恢复按钮。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "异常测试一", tag="err_1")
        rec2 = h.add_stored_record("001", "学员甲", "异常测试二", tag="err_2")
        h.controls.open_history()
        h.drain_history()
        hist = h.controls.history_window
        assert isinstance(hist, history_mod.HistoryWindow)
        hist.history_tree.selection_set(rec1["id"])
        h.drain_history()
        assert hist.selected_record is not None and hist.export_button.cget("state") == "normal"
        orig_list, orig_get = h.store.list, h.store.get
        list_mode, list_calls, get_mode = ["normal"], [], ["normal"]
        entered, release = _gate()

        def controlled_list(sid: str) -> list[dict[str, Any]]:
            list_calls.append((sid, list_mode[0]))
            mode = list_mode[0]
            if mode == "runtime":
                list_mode[0] = "normal"
                entered.set()
                assert release.wait(timeout=WAIT_S)
                raise RuntimeError("列表运行异常")
            if mode == "cancel":
                list_mode[0] = "normal"
                raise Cancelled("主动中止枚举")
            return orig_list(sid)

        def controlled_get(rid: str) -> dict[str, Any]:
            mode = get_mode[0]
            if mode == "runtime":
                get_mode[0] = "normal"
                raise RuntimeError("详情运行异常")
            if mode == "cancel":
                get_mode[0] = "normal"
                raise Cancelled("主动中止读取")
            return orig_get(rid)

        monkeypatch.setattr(h.store, "list", controlled_list)
        monkeypatch.setattr(h.store, "get", controlled_get)
        try:
            # 1) 首个 list 抛 RuntimeError 时排队在后的 refresh 仍须被执行。
            list_mode[0] = "runtime"
            hist.refresh()
            assert entered.wait(timeout=WAIT_S)
            hist.refresh()
            release.set()
            h.drain_history()
            assert [m for _s, m in list_calls] == ["runtime", "normal"]
            assert errors == [] and set(hist.history_tree.get_children()) == {
                rec1["id"],
                rec2["id"],
            }

            # 2) 单次 list 抛 RuntimeError：弹错且工作线程可继续服务后续刷新。
            list_calls.clear()
            entered.clear()
            release.clear()
            list_mode[0] = "runtime"
            hist.refresh()
            assert entered.wait(timeout=WAIT_S)
            release.set()
            h.drain_history()
            assert len(errors) == 1 and "列表运行异常" in str(errors[0][1])
            assert hist.export_button.cget("state") == "normal"

            # 3) list 抛 Cancelled：零弹错并复位按钮状态。
            errors.clear()
            list_mode[0] = "cancel"
            hist.refresh()
            h.drain_history()
            assert errors == [] and hist.export_button.cget("state") == "normal"

            # 4) get 抛 RuntimeError：弹错、清占位且后续选行正常恢复。
            hist.history_tree.selection_set(rec2["id"])
            get_mode[0] = "runtime"
            h.drain_history()
            assert len(errors) == 1 and "详情运行异常" in str(errors[0][1])
            assert "正在读取记录…" not in hist.detail.get("1.0", "end")
            assert hist.selected_record is None

            # 5) get 抛 Cancelled：零弹错、清占位且后续选行可加载。
            errors.clear()
            hist.history_tree.selection_set(rec1["id"])
            get_mode[0] = "cancel"
            h.drain_history()
            assert errors == [] and "正在读取记录…" not in hist.detail.get("1.0", "end")
            hist.history_tree.selection_set(rec2["id"])
            h.drain_history()
            assert hist.selected_record is not None and hist.selected_record["id"] == rec2["id"]
        finally:
            release.set()


def test_history_window_interrupted_load_and_refresh_error_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """覆盖分析打断详情加载、详情加载中刷新成功/失败与列表刷新中切行失败三种一致性路径。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "一致一", tag="cons_1")
        rec2 = h.add_stored_record("001", "学员甲", "一致二", tag="cons_2")
        orig_get, orig_list = h.store.get, h.store.list
        get_e, get_r = _gate()
        list_e, list_r = _gate()
        gate_get, fail_list, gate_list = [False], [False], [False]

        def gated_get(rid: str) -> dict[str, Any]:
            if gate_get[0] and rid == rec1["id"]:
                gate_get[0] = False
                get_e.set()
                assert get_r.wait(timeout=WAIT_S)
            return orig_get(rid)

        def gated_list(sid: str) -> list[dict[str, Any]]:
            if gate_list[0]:
                gate_list[0] = False
                list_e.set()
                assert list_r.wait(timeout=WAIT_S)
            if fail_list[0]:
                fail_list[0] = False
                raise OSError("模拟列表刷新失败")
            return orig_list(sid)

        monkeypatch.setattr(h.store, "get", gated_get)
        monkeypatch.setattr(h.store, "list", gated_list)
        h.controls.open_history()
        h.drain_history()
        hist = h.controls.history_window
        assert isinstance(hist, history_mod.HistoryWindow)
        ana_e, ana_r = _gate()
        front, side = h.make_videos("interrupt_ana")
        try:
            # 路径 1：详情加载中被 analysis.busy 打断，随后分析失败恢复选中与详情。
            hist.history_tree.selection_set(rec2["id"])
            h.drain_history()
            gate_get[0] = True
            hist.history_tree.selection_set(rec1["id"])
            assert hist.history_tree.drain_events() == 1 and get_e.wait(timeout=WAIT_S)
            assert "正在读取记录…" in hist.detail.get("1.0", "end")

            def failing_analyzer(*_a: Any, **_k: Any) -> dict[str, Any]:
                ana_e.set()
                assert ana_r.wait(timeout=WAIT_S)
                raise RuntimeError("模拟分析失败")

            h.analyzer_fn = failing_analyzer
            assert h.controls.analyze_recording(h.controls.identity(), front, side)
            assert ana_e.wait(timeout=WAIT_S)
            get_r.set()
            h.drain_history()
            assert "正在读取记录…" not in hist.detail.get("1.0", "end")
            before_ana = h.posted_count
            ana_r.set()
            h.wait_posts(before_ana + 1)
            h.drain_posts()
            h.drain_history()
            assert hist.selected_record is not None and hist.selected_record["id"] == rec1["id"]
            assert hist.history_tree.selection() == (rec1["id"],)
            assert hist.export_button.cget("state") == "normal"

            # 路径 2a：详情加载中点刷新失败，清除加载占位并同步清空树选区。
            get_e.clear()
            get_r.clear()
            gate_get[0] = True
            hist.history_tree.selection_set(rec2["id"])
            h.drain_history()
            hist.history_tree.selection_set(rec1["id"])
            assert hist.history_tree.drain_events() == 1 and get_e.wait(timeout=WAIT_S)
            errors.clear()
            fail_list[0] = True
            hist.refresh()
            get_r.set()
            h.drain_history()
            assert len(errors) == 1 and "模拟列表刷新失败" in str(errors[0][1])
            assert "正在读取记录…" not in hist.detail.get("1.0", "end")
            assert hist.selected_record is None and hist.history_tree.selection() == ()
            assert hist.export_button.cget("state") == "disabled"

            # 路径 2b：详情加载中点刷新成功，保留正在读取的 rec1 而不丢失目标行。
            tgt = select_history_target(
                [rec1, rec2], prev_record_id=rec1["id"], fallback_record_id=None
            )
            assert tgt == (rec1, True)
            get_e.clear()
            get_r.clear()
            gate_get[0] = True
            hist.history_tree.selection_set(rec1["id"])
            assert hist.history_tree.drain_events() == 1 and get_e.wait(timeout=WAIT_S)
            hist.refresh()
            get_r.set()
            h.drain_history()
            assert hist.selected_record is not None and hist.selected_record["id"] == rec1["id"]
            assert hist.history_tree.selection() == (rec1["id"],)

            # 路径 3：列表刷新中点击 rec2 后刷新失败，树选区回滚至 selected_record(rec1)。
            hist.history_tree.selection_set(rec1["id"])
            h.drain_history()
            errors.clear()
            gate_list[0] = fail_list[0] = True
            hist.refresh()
            assert list_e.wait(timeout=WAIT_S)
            hist.history_tree.selection_set(rec2["id"])
            hist.history_tree.drain_events()
            list_r.set()
            h.drain_history()
            assert len(errors) == 1 and "模拟列表刷新失败" in str(errors[0][1])
            assert hist.selected_record is not None and hist.selected_record["id"] == rec1["id"]
            assert hist.history_tree.selection() == (rec1["id"],)
        finally:
            get_r.set()
            list_r.set()
            ana_r.set()
