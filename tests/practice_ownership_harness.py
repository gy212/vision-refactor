# -*- coding: utf-8 -*-
"""学生练习结果归属与历史同步回归测试的共用无头测试台（含异步 Treeview 选择事件队列）。"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.evaluation import ACTIONS, STANCES
from core.live import LiveControls
from core.reporting import practice_report_renderers
from core.services import HistoryStore
from core.workflows import ModeManager, ScorebookRegistry, WorkflowHost

from apps.tk.controllers.flags import LiveFlags
from tests.tk_headless_doubles import (
    FakeVar,
    FakeWidget,
    HeadlessTclError,
    isolated_fake_tk_views,
    make_fake_tk,
)

CAND_ID = "check:start:front:a"
OTHER_ID = "check:motion:front:b"
ACTION_KEY, STANCE_KEY = "straight_combo", "left"


class TracingStringVar(FakeVar):
    """支持 ``trace_add('write')`` 回调与静默改写的假字符串变量。"""

    def __init__(self, master: Any = None, value: Any = "") -> None:
        super().__init__(master, value)
        self._callbacks: list[Callable[..., Any]] = []

    def get(self) -> str:
        return str(super().get() or "")

    def set(self, value: Any) -> None:
        super().set(value)
        for cb in list(self._callbacks):
            cb("var", "", "write")

    def set_silent(self, value: Any) -> None:
        super().set(value)

    def trace_add(self, mode: str, callback: Callable[..., Any]) -> str:
        if mode == "write":
            self._callbacks.append(callback)
        return f"trace-{len(self._callbacks)}"


class StatefulTreeview(FakeWidget):
    """维护行数据、选中态与异步排队 ``<<TreeviewSelect>>`` 事件的无头 Treeview 替身。"""

    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self._order: list[str] = []
        self._rows: dict[str, tuple[Any, ...]] = {}
        self._sel: tuple[str, ...] = ()
        self._bindings: dict[str, list[Callable[..., Any]]] = {}
        self._queued_events: deque[str] = deque()

    def bind(self, sequence: str, func: Callable[..., Any], *_args: Any) -> str:
        self._bindings.setdefault(sequence, []).append(func)
        return f"bind-{sequence}-{len(self._bindings[sequence])}"

    def drain_events(self) -> int:
        count = 0
        while self._queued_events:
            sequence = self._queued_events.popleft()
            for cb in list(self._bindings.get(sequence, ())):
                cb(SimpleNamespace(widget=self))
                count += 1
        return count

    def get_children(self) -> tuple[str, ...]:
        return tuple(self._order)

    def insert(
        self, _p: Any, _idx: Any, *, iid: str | None = None, values: Any = (), **_kw: Any
    ) -> str:
        self._require_alive()
        item_id = iid if iid is not None else f"row-{len(self._order)}"
        if item_id not in self._rows:
            self._order.append(item_id)
        self._rows[item_id] = tuple(values)
        return item_id

    def delete(self, *items: str) -> None:
        self._require_alive()
        drop = set(items)
        self._order = [i for i in self._order if i not in drop]
        for i in drop:
            self._rows.pop(i, None)
        new_sel = tuple(i for i in self._sel if i not in drop)
        if new_sel != self._sel:
            self._sel = new_sel
            self._queued_events.append("<<TreeviewSelect>>")

    def selection(self) -> tuple[str, ...]:
        return self._sel

    def selection_set(self, *items: Any) -> None:
        ids = [str(x) for i in items for x in (i if isinstance(i, (tuple, list)) else (i,))]
        new_sel = tuple(i for i in ids if i in self._rows)
        if new_sel != self._sel:
            self._sel = new_sel
            self._queued_events.append("<<TreeviewSelect>>")

    def item(self, iid: str, option: str | None = None, **kw: Any) -> Any:
        if option == "values":
            return self._rows[iid]
        if "values" in kw:
            self._rows[iid] = tuple(kw["values"])
        return {"values": self._rows[iid]}


class StatefulText(FakeWidget):
    """记录写入文本的无头 Text 替身。"""

    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.content = ""

    def delete(self, *_args: Any) -> None:
        self._require_alive()
        if self.attrs.get("state") != "disabled":
            self.content = ""

    def insert(self, _idx: Any, text: str, *_args: Any) -> None:
        self._require_alive()
        if self.attrs.get("state") != "disabled":
            self.content = str(text)

    def get(self, *_args: Any) -> str:
        self._require_alive()
        return self.content


class FakeResultPanel:
    """遵循 ``mode`` / ``record`` / ``set_record`` / ``clear`` 协议的结果页替身。"""

    def __init__(self) -> None:
        self.mode = "preview"
        self.record: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []

    def set_record(self, record: dict[str, Any]) -> None:
        self.mode, self.record = "practice", record
        self.history.append(record)

    def set_exam_marker(self, marker: dict[str, Any]) -> None:
        self.mode, self.record = "exam", marker

    def clear(self) -> None:
        self.mode, self.record = "preview", None


class FakeRecorder:
    """保留最近一次 ``start_segment`` 回调以驱动开录确认。"""

    def __init__(self) -> None:
        self.state = "idle"
        self.pending: tuple[Any, Callable[[Any, str | None], None]] | None = None
        self.next_segment: Any = None

    def start_segment(self, _payload: dict[str, Any], on_confirm: Callable[..., None]) -> Any:
        self.pending = (self.next_segment, on_confirm)
        return self.next_segment

    def finish(self, *, discard: bool = False) -> None:
        assert isinstance(discard, bool)
        self.state = "idle"


class SpyHistoryStore(HistoryStore):
    """包装真实 ``HistoryStore``，记录 ``get`` / ``list`` / ``review`` 调用次数。"""

    def __init__(self, root: Path) -> None:
        super().__init__(root, renderers=practice_report_renderers())
        self.get_calls: list[str] = []
        self.list_calls: list[str] = []
        self.review_calls: list[tuple[str, str, str, str, str]] = []

    def reset_counts(self) -> None:
        self.get_calls, self.list_calls, self.review_calls = [], [], []

    def get(self, record_id: str) -> dict:
        self.get_calls.append(record_id)
        return super().get(record_id)

    def list(self, student_id: str) -> list[dict]:
        self.list_calls.append(student_id)
        return super().list(student_id)

    def review(
        self, record_id: str, check_id: str, decision: str, teacher: str, reason: str
    ) -> dict:
        self.review_calls.append((record_id, check_id, decision, teacher, reason))
        return super().review(record_id, check_id, decision, teacher, reason)


def neutral_result(summary: str) -> dict[str, Any]:
    """生成符合 ``schemaVersion=1`` 的中性练习分析结果字典。"""
    specs = (
        (
            CAND_ID,
            "check_a",
            "中性检查项甲",
            "stance",
            "实战式",
            "start",
            "开始实战式",
            "candidate",
        ),
        (
            OTHER_ID,
            "check_b",
            "中性检查项乙",
            "front_straight",
            "前手直拳",
            "motion",
            "动作过程",
            "not_observed",
        ),
    )
    keys = ("id", "code", "name", "segment", "segmentLabel", "phase", "phaseLabel", "status")
    base = {
        "bodyPart": "部位",
        "standard": "中性标准",
        "source": "中性出处",
        "review": "pending",
        "reason": "中性依据",
        "role": "front",
        "measurements": [],
        "evidence": [],
    }
    return {
        "schemaVersion": 1,
        "ruleVersion": "neutral-test-v1",
        "action": ACTION_KEY,
        "stance": STANCE_KEY,
        "backend": "mediapipe",
        "poseVariant": "full",
        "delegate": "cpu",
        "needsRerecord": False,
        "summary": summary,
        "checks": [{**base, **dict(zip(keys, s, strict=True))} for s in specs],
        "evidence": [],
        "reviewHistory": [],
    }


class PracticeHarness:
    """装配真实练习状态机、分析控制器、主控制器、历史窗与真实 ``HistoryStore``。"""

    def __init__(
        self, tmp_path: Path, mp: pytest.MonkeyPatch, fake_tk: Any, mods: tuple[Any, ...]
    ) -> None:
        analysis_mod, practice_mod, controls_mod, history_mod = mods
        self.tmp_path, self.controls_mod = tmp_path, controls_mod
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._posts: deque[Callable[[], Any]] = deque()
        self.posted_count, self._dialog_path = 0, ""
        self._baseline_threads = set(threading.enumerate())
        self.store = SpyHistoryStore(tmp_path / "history")

        self.root, self.panel = fake_tk.Tk(), FakeResultPanel()
        self.block = SimpleNamespace(
            status_var=TracingStringVar(value=""), result_text="", buttons={}, controls=None
        )
        self.block.set_result_text = lambda t: setattr(self.block, "result_text", t)
        self.block.set_buttons = lambda **kw: self.block.buttons.update(kw)
        self.window = SimpleNamespace(
            root=self.root,
            practice=self.block,
            status=SimpleNamespace(status_var=TracingStringVar(value="")),
            result_panel=self.panel,
            show_practice=lambda _v: None,
            show_result_page=self.panel.set_record,
            show_preview_page=lambda: None,
        )
        self.recorder = FakeRecorder()
        self.controls = controls_mod.PracticeControls(
            self.root,
            root=self.root,
            post=self.enqueue_post,
            set_busy=lambda b: self.controller.analysis_busy(b),
            show_result=self.block.set_result_text,
            set_status=self.block.status_var.set,
            can_analyze=lambda: self.controller.can_analyze(),
            on_identity_changed=lambda: self.controller.identity_changed(),
            on_cancelled=lambda: self.controller.cancelled(),
        )
        self.controls.analysis.store = self.store
        self.block.controls = self.controls
        self.controller = practice_mod.PracticeController(
            self.window,
            session=SimpleNamespace(
                active=lambda: False, stop=lambda: None, set_running_controls=lambda _v: None
            ),
            cameras=SimpleNamespace(sync_warmup=lambda: None, dual_selection_problem=lambda: None),
            recording=self.recorder,
            modes=ModeManager(),
            workflows=WorkflowHost(ScorebookRegistry()),
            controls=LiveControls(),
            flags=LiveFlags(closing=False),
            exam=lambda: None,
            announcer_factory=lambda: SimpleNamespace(announce=lambda _t: None, close=lambda: None),
        )
        self.analyzer_fn: Callable[..., dict[str, Any]] = lambda *_a, **_k: neutral_result("默认")
        mp.setattr(analysis_mod, "analyze_feedback", lambda *a, **k: self.analyzer_fn(*a, **k))
        mp.setattr(controls_mod.filedialog, "asksaveasfilename", lambda **_k: self._dialog_path)
        for mod in (practice_mod, controls_mod, history_mod):
            for kind in ("showinfo", "showwarning", "showerror"):
                if hasattr(mod.messagebox, kind):
                    mp.setattr(mod.messagebox, kind, lambda *_a, **_kw: None)
        self.controller.enter()

    def enqueue_post(self, callback: Callable[[], Any]) -> None:
        with self._cond:
            self._posts.append(callback)
            self.posted_count += 1
            self._cond.notify_all()

    def wait_posts(self, expected: int = 1, timeout: float = 5.0) -> None:
        with self._cond:
            ok = self._cond.wait_for(lambda: self.posted_count >= expected, timeout=timeout)
        assert ok, f"等待后台回调超时（期望 {expected}，实际 {self.posted_count}）"

    def drain_posts(self) -> int:
        count = 0
        while True:
            with self._lock:
                if not self._posts:
                    return count
                cb = self._posts.popleft()
            cb()
            count += 1

    def make_videos(self, tag: str) -> tuple[Path, Path]:
        folder = self.tmp_path / f"videos_{tag}"
        folder.mkdir(parents=True, exist_ok=True)
        front, side = folder / "front.mp4", folder / "side.mp4"
        front.write_bytes(f"front-{tag}".encode())
        side.write_bytes(f"side-{tag}".encode())
        return front, side

    def set_identity(self, sid: str, name: str = "学员甲", *, silent: bool = False) -> None:
        (self.controls.student_id.set_silent if silent else self.controls.student_id.set)(sid)
        self.controls.student_name.set(name)
        self.controls.action.set(ACTIONS[ACTION_KEY])
        self.controls.stance.set(STANCES[STANCE_KEY])

    def seed_ready_recording(
        self, sid: str = "001", name: str = "学员甲", *, segment_id: str = "seg-1"
    ) -> tuple[Path, Path]:
        front, side = self.make_videos(segment_id)
        self.set_identity(sid, name)
        seg = SimpleNamespace(segment_id=segment_id, directory=front.parent)
        self.recorder.next_segment = seg
        self.controller.dispatch("start", now=0.0, session_ready=True)
        self.controller.dispatch("presence", present=True, now=0.0)
        self.controller.dispatch("presence", present=True, now=0.8)
        assert self.recorder.pending is not None
        self.recorder.pending[1](seg, None)
        self.controller.end()
        update = SimpleNamespace(
            segment_id=segment_id,
            status="completed",
            error_code=None,
            message="",
            front_video=front,
            side_video=side,
        )
        self.controller.dispatch("segment_update", update=update)
        assert self.controller.practice and self.controller.practice.phase == "ready_to_judge"
        return front, side

    def drain_history(self, timeout: float = 5.0) -> int:
        hist = self.controls.history_window
        if hist is None:
            return 0
        history_events = 0
        for _ in range(10):
            assert hist.wait_idle(timeout), "等待历史窗口后台任务超时"
            posts = self.drain_posts()
            if not hist.exists():
                break
            h_ev = hist.history_tree.drain_events()
            c_ev = hist.check_tree.drain_events()
            history_events += h_ev
            if posts == 0 and h_ev == 0 and c_ev == 0:
                break
        return history_events

    def drain_export(self, timeout: float = 5.0) -> None:
        assert self.controls.wait_export_idle(timeout), "等待报告导出超时"
        self.drain_posts()

    def open_and_select_history(self, record_id: str) -> Any:
        self.controls.open_history()
        self.drain_history()
        hist = self.controls.history_window
        hist.history_tree.selection_set(record_id)
        self.drain_history()
        return hist

    def run_and_drain(
        self, trigger: Callable[[], Any], analyzer: Callable[..., dict] | None = None
    ) -> None:
        if analyzer is not None:
            self.analyzer_fn = analyzer
        expected = self.posted_count + 1
        trigger()
        self.wait_posts(expected)
        self.drain_posts()

    def judge_and_drain(self, analyzer: Callable[..., dict[str, Any]] | None = None) -> None:
        self.run_and_drain(self.controller.judge, analyzer)

    def assert_idle(self) -> None:
        assert not self.controls.busy
        assert self.controller.practice is None or not self.controller.practice.busy
        assert self.controls.cancel_button.cget("state") == "disabled"

    def assert_exports_contain(self, prefix: str, *needles: str) -> None:
        for entry in ("toolbar", "result", "history"):
            html = self.export_html(entry, filename=f"{prefix}_{entry}.html")
            for needle in needles:
                assert needle in html

    def export_html(self, entry: str, *, filename: str, record: dict | None = None) -> str:
        target = self.tmp_path / filename
        self._dialog_path = str(target)
        if entry == "toolbar":
            self.controls.export_button.command()
        elif entry == "result":
            chosen = record if record is not None else self.panel.record
            assert chosen is not None
            self.controller.export_report(chosen)
        elif entry == "history":
            assert self.controls.history_window is not None
            self.controls.history_window.export_selected()
        else:
            raise ValueError(entry)
        self.drain_export()
        assert target.is_file(), f"{entry} 未导出 HTML：{target}"
        return target.read_text(encoding="utf-8")

    def add_stored_record(self, sid: str, name: str, summary: str, *, tag: str) -> dict[str, Any]:
        front, side = self.make_videos(tag)
        identity = {
            "studentId": sid,
            "studentName": name,
            "action": ACTION_KEY,
            "stance": STANCE_KEY,
        }
        return self.store.add(
            identity, front, side, analyzer=lambda *_a, **_k: neutral_result(summary)
        )

    def assert_no_leaked_threads(self, timeout: float = 2.0) -> None:
        spawned = [
            t
            for t in threading.enumerate()
            if t is not threading.main_thread() and t not in self._baseline_threads
        ]
        for t in spawned:
            t.join(timeout=timeout)
        leaked = [t.name for t in spawned if t.is_alive()]
        assert not leaked, f"存在残留后台线程：{leaked}"


@contextmanager
def build_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """隔离构建无头练习闭环测试台，退出时关闭并核验零后台线程泄漏。"""
    fake_tk = make_fake_tk(HeadlessTclError, ttk_overrides={"Treeview": StatefulTreeview})
    fake_tk.StringVar, fake_tk.Text = TracingStringVar, StatefulText
    with isolated_fake_tk_views(
        monkeypatch, fake_tk, "apps.tk.views.practice_controls", "apps.tk.views.practice_history"
    ) as (controls_mod, history_mod):
        import apps.tk.controllers.practice as practice_mod
        import apps.tk.controllers.practice_analysis as analysis_mod

        monkeypatch.setattr(practice_mod, "messagebox", fake_tk.messagebox)
        h = PracticeHarness(
            tmp_path, monkeypatch, fake_tk, (analysis_mod, practice_mod, controls_mod, history_mod)
        )
        try:
            yield h
        finally:
            h.controls.close()
            h.assert_no_leaked_threads()
