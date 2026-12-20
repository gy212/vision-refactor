# -*- coding: utf-8 -*-
"""学生练习结果归属确认、代次/学号拦截、历史选择独立性与双复核统一同步的无头闭环回归测试。"""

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
from core.reporting import REVIEW_LABELS, practice_report_renderers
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
    """维护行数据与选中的无头 Treeview 替身。"""

    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self._order: list[str] = []
        self._rows: dict[str, tuple[Any, ...]] = {}
        self._sel: tuple[str, ...] = ()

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
        self._sel = tuple(i for i in self._sel if i not in drop)

    def selection(self) -> tuple[str, ...]:
        return self._sel

    def selection_set(self, *items: Any) -> None:
        ids = [str(x) for i in items for x in (i if isinstance(i, (tuple, list)) else (i,))]
        self._sel = tuple(i for i in ids if i in self._rows)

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
        _ = discard
        self.state = "idle"


class SpyHistoryStore(HistoryStore):
    """包装真实 ``HistoryStore``，记录 ``get`` / ``list`` / ``review`` 调用次数。"""

    def __init__(self, root: Path) -> None:
        super().__init__(root, renderers=practice_report_renderers())
        self.get_calls: list[str] = []
        self.list_calls: list[str] = []
        self.review_calls: list[tuple[str, str, str, str, str]] = []

    def reset_counts(self) -> None:
        self.get_calls.clear()
        self.list_calls.clear()
        self.review_calls.clear()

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

    def open_and_select_history(self, record_id: str) -> Any:
        self.controls.open_history()
        hist = self.controls.history_window
        assert hist is not None
        hist.history_tree.selection_set(record_id)
        hist.select_record()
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


def _assert_five_views(
    h: PracticeHarness, *, record_id: str, revision: int, status_text: str, check_review: str
) -> None:
    session, hist = h.controller.practice, h.controls.history_window
    assert session is not None and hist is not None
    records = (h.controls.current, session.current_record, h.panel.record, hist.selected_record)
    for rec in records:
        assert rec is not None and rec["id"] == record_id and rec["revision"] == revision
        chk = next(c for c in rec["result"]["checks"] if c["id"] == CAND_ID)
        assert chk["review"] == check_review
    assert status_text in h.block.result_text
    assert status_text in hist.detail.get("1.0", "end")


def test_t1_identity_unchanged_publishes_and_exports_rev1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T1：身份不变（含空白归一化）在会话确认后统一发布，并经三入口导出 Rev 1 HTML。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t1")
        h.controls.student_id.set_silent(" 001 ")
        h.analyzer_fn = lambda *_a, **_k: neutral_result("主链路摘要")

        h.controller.judge()
        h.wait_posts(1)
        assert h.controls.current is None and h.panel.record is None
        assert "主链路摘要" not in h.block.result_text and h.controls.busy is True

        h.drain_posts()
        session = h.controller.practice
        assert session is not None
        disk = h.store.list("001")
        assert len(disk) == 1
        rec_id = disk[0]["id"]
        assert (disk[0]["schemaVersion"], disk[0]["studentId"], disk[0]["revision"]) == (
            1,
            "001",
            1,
        )
        assert session.current_record and session.current_record["id"] == rec_id
        assert session.phase == "showing_result"
        assert "001" in h.block.result_text and "主链路摘要" in h.block.result_text
        assert h.controls.current and h.controls.current["id"] == rec_id
        assert h.controls.export_button.cget("state") == "normal"
        assert h.panel.record and h.panel.record["id"] == rec_id and h.panel.record["revision"] == 1
        h.assert_idle()

        h.open_and_select_history(rec_id)
        h.assert_exports_contain("t1", "Rev 1", "001")


def test_t2_switch_student_after_stop_preserves_ownership_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T2：停录换人保留原片归属、新学号零接收且必恢复忙态；切回原人覆盖至 Rev 2。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t2")
        h.set_identity("002", "学员乙")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("甲的原片摘要"))
        session = h.controller.practice
        assert session is not None
        rec_a = h.store.list("001")[0]
        assert (rec_a["schemaVersion"], rec_a["studentId"], rec_a["revision"]) == (1, "001", 1)
        assert session.identity and session.identity["studentId"] == "001"
        assert session.record_id == rec_a["id"] and h.store.list("002") == []
        assert h.controls.current is None and h.panel.record is None
        assert session.current_record is None and "甲的原片摘要" not in h.block.result_text
        assert h.controls.export_button.cget("state") == "disabled"
        h.assert_idle()

        def fail_analyzer(*_a: Any, **_k: Any) -> dict[str, Any]:
            raise RuntimeError("分析失败")

        status_before, text_before = h.block.status_var.get(), h.block.result_text
        h.judge_and_drain(fail_analyzer)
        assert h.block.status_var.get() == status_before and h.block.result_text == text_before
        h.assert_idle()

        h.set_identity("001", "学员甲")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("回评摘要"))
        assert h.controls.current and h.controls.current["id"] == rec_a["id"]
        assert h.controls.current["revision"] == 2
        assert h.panel.record and h.panel.record["id"] == rec_a["id"]
        assert h.panel.record["revision"] == 2
        h.open_and_select_history(rec_a["id"])
        h.assert_exports_contain("t2", "Rev 2", "回评摘要")


def test_t3_mid_analysis_switch_queued_invalidate_and_cancel_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T3(a-c)：进行中换学号、已入队未执行前作废、取消后迟到完成并重试成功。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t3a")
        entered, release = threading.Event(), threading.Event()

        def gated(*_a: Any, **_k: Any) -> dict[str, Any]:
            entered.set()
            assert release.wait(timeout=5.0)
            return neutral_result("进行中旧结果")

        h.analyzer_fn = gated
        h.controller.judge()
        assert entered.wait(timeout=5.0)
        h.set_identity("002", "学员乙")
        release.set()
        h.wait_posts(1)
        h.drain_posts()
        assert h.controls.current is None and h.panel.record is None
        assert "进行中旧结果" not in h.block.result_text and not h.controls.busy

        h.set_identity("001", "学员甲")
        for label, cancel_fn in (
            ("入队作废结果", h.controls.analysis.invalidate),
            ("取消后迟到结果", h.controls.cancel),
        ):
            h.analyzer_fn = lambda *_a, _t=label, **_k: neutral_result(_t)
            expected = h.posted_count + 1
            h.controller.judge()
            h.wait_posts(expected)
            cancel_fn()
            h.drain_posts()
            assert h.controls.current is None and label not in h.block.result_text
            assert not h.controls.busy

        h.judge_and_drain(lambda *_a, **_k: neutral_result("重试成功摘要"))
        assert h.controls.current and h.controls.current["studentId"] == "001"
        assert "重试成功摘要" in h.block.result_text and not h.controls.busy


def test_t3_no_trace_race_duplicate_token_and_stale_record_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T3(d,f)：无 trace 学号竞态、同 token 重复投递与旧 token ``record_saved`` 晚到拦截。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t3d")
        h.analyzer_fn = lambda *_a, **_k: neutral_result("无通知竞态结果")
        h.controller.judge()
        h.wait_posts(1)
        h.controls.student_id.set_silent("002")
        h.drain_posts()
        session = h.controller.practice
        assert session is not None
        assert h.controls.current is None and h.panel.record is None
        assert session.current_record is None and session.active_token is None
        assert not h.controls.busy

        h.controls.student_id.set_silent("001")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("正常发布结果"))
        assert h.panel.record is not None
        first_token, first_rec_id = session.token, h.panel.record["id"]
        before_count = len(h.panel.history)
        h.controller.analysis_saved(
            token=first_token, student_id="001", record={**h.panel.record, "revision": 99}
        )
        assert len(h.panel.history) == before_count and h.panel.record["revision"] == 1

        h.controller.dispatch("record_saved", record_id="f" * 32, token=first_token - 1)
        assert session.record_id == first_rec_id
        h.controller.judge()
        assert session.active_token == first_token + 1
        h.controller.dispatch("record_saved", record_id="e" * 32, token=first_token)
        assert session.record_id == first_rec_id
        h.wait_posts(3)
        h.drain_posts()


def test_t3_sibling_entries_on_saved_error_and_closed_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T3(e,g)：导入/重分析/直接 ``start`` 换学号隔离，以及回调抛错与关窗后忙态必恢复。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.set_identity("001", "学员甲")
        front, side = h.make_videos("t3e")
        existing = h.add_stored_record("001", "学员甲", "历史原摘要", tag="t3e_hist")
        picks = iter([str(front), str(side)])
        monkeypatch.setattr(h.controls_mod.filedialog, "askopenfilename", lambda **_k: next(picks))
        for label, trigger in (
            ("导入旧结果", h.controls.import_video),
            ("重分析旧结果", lambda: h.controls.reanalyze(existing["id"])),
            (
                "直接任务旧结果",
                lambda: h.controls.analysis.start(
                    lambda: {**existing, "result": neutral_result("直接任务旧结果")},
                    expected_student_id="001",
                ),
            ),
        ):
            h.set_identity("001", "学员甲")
            expected = h.posted_count + 1
            h.analyzer_fn = lambda *_a, _t=label, **_k: neutral_result(_t)
            trigger()
            h.wait_posts(expected)
            h.set_identity("002", "学员乙")
            h.drain_posts()
            assert h.controls.current is None and label not in h.block.result_text
            assert not h.controls.busy

        def boom(_rec: dict[str, Any]) -> None:
            raise RuntimeError("on_saved 失败")

        h.set_identity("001", "学员甲")
        assert h.controls.analysis.start(lambda: existing, on_saved=boom) is True
        h.wait_posts(4)
        with pytest.raises(RuntimeError, match="on_saved 失败"):
            h.drain_posts()
        h.assert_idle()
        assert h.controls.analysis.start(lambda: existing) is True
        h.wait_posts(5)
        h.controls.close()
        h.drain_posts()
        assert not h.controls.analysis.busy


def test_t4_review_from_result_panel_syncs_all_views_and_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T4：双窗同开同一记录时，从结果页复核仅写盘一次、零额外读盘并同步五处与三份 HTML。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t4")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("复核前摘要"))
        assert h.panel.record is not None
        rec_id = h.panel.record["id"]
        h.open_and_select_history(rec_id)

        h.store.reset_counts()
        h.controls.analysis.busy = True
        h.controller.review(rec_id, CAND_ID, "confirmed", "王老师", "忙态应拦截")
        assert h.store.review_calls == []
        h.controls.analysis.busy = False

        h.store.reset_counts()
        h.controller.review(rec_id, CAND_ID, "confirmed", "王老师", "确认理由")
        assert len(h.store.review_calls) == 1 and h.store.get_calls == []
        _assert_five_views(
            h, record_id=rec_id, revision=2, status_text="已确认", check_review="confirmed"
        )
        h.assert_exports_contain("t4", "Rev 2", "已确认", "王老师")


def test_t5_review_from_history_window_syncs_all_views_and_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T5：双窗同开同一记录时，从历史窗撤销复核仅写盘一次、零额外读盘并同步五处与三份 HTML。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t5")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("历史复核摘要"))
        assert h.panel.record is not None
        rec_id = h.panel.record["id"]
        h.controller.review(rec_id, CAND_ID, "confirmed", "王老师", "先确认")

        hist = h.open_and_select_history(rec_id)
        hist.check_tree.selection_set(CAND_ID)
        hist.teacher.set("李老师")
        hist.review_reason.set("撤销理由")
        h.store.reset_counts()
        hist.review("revoked")
        assert len(h.store.review_calls) == 1 and h.store.get_calls == []
        _assert_five_views(
            h, record_id=rec_id, revision=3, status_text="已撤销", check_review="revoked"
        )
        assert hist.check_tree.item(CAND_ID, "values")[3] == REVIEW_LABELS["revoked"]
        h.assert_exports_contain("t5", "Rev 3", "已撤销", "李老师")


def test_t6_history_independence_cross_review_reanalyze_and_exam_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T6：历史选择独立、跨记录复核互不干扰、空选防回退、重分析同 ID 同步与考试模式隔离。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "记录一", tag="t6_r1")
        rec2 = h.add_stored_record("001", "学员甲", "记录二", tag="t6_r2")
        session = h.controller.practice
        assert session is not None
        session.record_id, session.current_record = rec1["id"], rec1
        h.controller.show_result(rec1)

        hist = h.open_and_select_history(rec2["id"])
        assert h.controls.current and h.controls.current["id"] == rec1["id"]
        assert "记录一" in h.block.result_text and session.record_id == rec1["id"]
        assert h.panel.record and h.panel.record["id"] == rec1["id"]

        h.controller.review(rec1["id"], CAND_ID, "confirmed", "王老师", "评一")
        assert h.panel.record["revision"] == 2 and session.current_record["revision"] == 2
        assert h.controls.current["revision"] == 2 and "已确认" in h.block.result_text
        assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 1

        hist.check_tree.selection_set(CAND_ID)
        hist.teacher.set("赵老师")
        hist.review_reason.set("评二")
        hist.review("revoked")
        assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 2
        assert h.panel.record["id"] == rec1["id"] and h.panel.record["revision"] == 2
        assert h.controls.current["id"] == rec1["id"] and "记录一" in h.block.result_text

        assert "记录一" in h.export_html("result", filename="t6_res.html")
        assert "Rev 2" in h.export_html("toolbar", filename="t6_bar.html")
        hist_html = h.export_html("history", filename="t6_hist.html")
        assert "记录二" in hist_html and "Rev 2" in hist_html

        hist.refresh()
        assert hist.selected_record["id"] == rec2["id"]
        assert hist.check_tree.selection() == (CAND_ID,)
        assert h.controls.current["id"] == rec1["id"]

        h.set_identity("001", "学员甲")
        h.store.reset_counts()
        h.run_and_drain(
            lambda: h.controls.reanalyze(rec2["id"]),
            lambda *_a, **_k: neutral_result("记录二再分析"),
        )
        assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 3
        assert hist.check_tree.selection() == (CAND_ID,)
        assert h.store.list_calls == [] and len(h.store.get_calls) == 3
        assert h.panel.record["id"] == rec1["id"] and h.panel.record["revision"] == 2

        h.run_and_drain(
            lambda: h.controls.reanalyze(rec1["id"]),
            lambda *_a, **_k: neutral_result("记录一再分析"),
        )
        assert h.panel.record["id"] == rec1["id"] and h.panel.record["revision"] == 3
        assert h.controls.current["revision"] == 3 and session.current_record["revision"] == 3
        assert "记录一再分析" in h.block.result_text
        assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 3

        export_calls: list[Any] = []
        with monkeypatch.context() as mp:
            mp.setattr(h.controls, "export", lambda rec=None: export_calls.append(rec))
            mp.setattr(h.store, "list", lambda _sid: [])
            hist.refresh()
            assert hist.selected_record is None and h.controls.current["id"] == rec1["id"]
            hist.export_selected()
            assert export_calls == []

        exam_marker = {"id": rec1["id"], "exam": True}
        h.panel.set_exam_marker(exam_marker)
        h.controller.review(rec1["id"], CAND_ID, "confirmed", "王老师", "不影响考试")
        assert h.panel.mode == "exam" and h.panel.record == exam_marker
