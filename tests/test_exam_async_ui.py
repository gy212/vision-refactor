# -*- coding: utf-8 -*-
"""考试异步 HTML 导出与历史场次弹窗端到端 UI 及真 Tk 并发验证测试。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import openpyxl  # noqa: F401 - 预加载避免 headless_tk 还原 sys.modules 竞态
import pytest

from apps.tk.controllers.exam import ExamController
from apps.tk.controllers.exam_async import inspect_exam_directory
from apps.tk.controllers.exam_review import ExamReviewController
from core.foundation import CancelToken, ExportTargetGuard, TaskGroup
from core.workflows import (
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    RosterError,
    WorkflowPorts,
    list_exam_sessions,
)
from core.workflows.exam import html_export as html_export_mod
from tests.test_exam_history_wiring import _HistoryTree
from tests.test_exam_html_export_async import _make_rich_row


class _MainPump:
    """线程安全的 UI 回调队列，模拟 Tk 事件循环 ``post`` 与主线程泵送。"""

    def __init__(self) -> None:
        self.queue: Queue[Callable[[], Any]] = Queue()

    def post(self, cb: Callable[[], Any]) -> bool:
        self.queue.put(cb)
        return True

    def drain(self) -> int:
        count = 0
        while True:
            try:
                cb = self.queue.get_nowait()
            except Empty:
                return count
            cb()
            count += 1


def _join_new_threads(baseline: set[threading.Thread], timeout: float = 2.0) -> list[str]:
    deadline = time.monotonic() + max(0.0, timeout)
    created = [t for t in threading.enumerate() if t not in baseline]
    for thread in created:
        if thread.is_alive():
            thread.join(max(0.0, deadline - time.monotonic()))
    return [t.name for t in created if t.is_alive()]


def _wait_until(predicate: Callable[[], bool], pump: _MainPump, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        pump.drain()
        if predicate():
            return True
        time.sleep(0.005)
    pump.drain()
    return predicate()


@contextmanager
def _ws_stack(headless_tk: Any):
    with headless_tk.modules(
        "apps.tk.views.widgets",
        "apps.tk.views.exam_workspace.setup_section",
        "apps.tk.views.exam_workspace.run_section",
        "apps.tk.views.exam_workspace.history_dialog",
        "apps.tk.views.exam_workspace.panel",
        "apps.tk.views.practice_checks_dialog",
    ) as (mods, tcl_error):
        headless_tk.patch_widgets(
            *mods,
            tcl_error=tcl_error,
            ttk_overrides={"Treeview": lambda m=None, **kw: _HistoryTree(m, tcl_error=tcl_error)},
        )
        root = headless_tk.widget(tcl_error=tcl_error)
        yield mods, root


def _seed_book(
    tmp_path: Path, rows: list[ExamResultRow], *, run_id: str = "exam_async_ui"
) -> ExamScorebook:
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    book = ExamScorebook(
        run_id=run_id,
        run_dir=run_dir,
        exam_config={"actions": ["front_straight"], "scoring_mode": "hybrid"},
    )
    book.restore_rows(rows)
    return book


def _make_review(
    book: ExamScorebook, out_dir: Path, *, panel: Any = None, name: str = "io"
) -> tuple[_MainPump, _ReviewHostStub, ExamReviewController]:
    pump, host = _MainPump(), _ReviewHostStub(book, book.run_dir or out_dir.parent, out_dir)
    if panel is not None:
        panel.set_rows(book.rows, has_scorebook=True)
        panel.set_phase("completed", has_scorebook=True)
    review = ExamReviewController(
        host,
        post=pump.post,
        tasks=TaskGroup(name),
        target_guard=ExportTargetGuard(),
        owner=f"owner-{name}",
        on_export_state_changed=panel.set_html_export_state if panel is not None else None,
    )
    return pump, host, review


class _ReviewHostStub:
    """实现 ``ExamReviewHost`` 协议的轻量测试宿主，记录状态文案与弹窗消息。"""

    def __init__(self, book: ExamScorebook | None, run_dir: Path, out_dir: Path) -> None:
        self.current_book, self.current_run_dir, self.batch_dir = book, run_dir, out_dir
        self.single_file, self.statuses, self.alerts, self.alive = out_dir / "s.html", [], [], True
        self.scorebook = lambda: self.current_book
        self.run_dir = lambda: self.current_run_dir
        self.record_dir = lambda: self.current_run_dir.parent
        self.session_phase = lambda: "completed"
        self.exam_config = lambda: {"actions": ["front_straight"], "scoring_mode": "hybrid"}
        self.is_alive = lambda: self.alive
        self.refresh_rows = self.show_detail_page = self.show_preview_page = lambda *_a, **_k: None
        self.set_status = self.statuses.append
        self.info = lambda title, text: self.alerts.append(("info", title, text))
        self.error = lambda title, text: self.alerts.append(("error", title, text))
        self.ask_export_excel = lambda *_a: ""
        self.ask_export_html = lambda *_a: str(self.single_file)
        self.ask_export_batch_dir = lambda *_a: str(self.batch_dir)


def _write_session_dir(record_dir: Path, name: str, *, can_resume: bool = False) -> Path:
    run_dir = record_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    book = ExamScorebook(
        run_id=name.removeprefix("exam_"),
        run_dir=run_dir,
        exam_config={"actions": ["front_straight"], "scoring_mode": "rules_only"},
    )
    rows = [_make_rich_row(run_dir, order=1, sid="2026001", name="甲")]
    if can_resume:
        rows.append(ExamResultRow(candidate=ExamCandidate(2, "2026002", "乙"), status="pending"))
    book.restore_rows(rows)
    book.save_session(phase="aborted" if can_resume else "completed")
    book.close(flush=False)
    return run_dir


def test_batch_export_reentry_progress_cancel_and_resume(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """批量导出防重入、逐人进度回投、取消保成文件并点亮继续未完成(2)，续导仅导出剩余项。"""
    with _ws_stack(headless_tk) as (mods, root):
        panel = mods[4].ExamWorkspacePanel(root)
        rows = [
            _make_rich_row(tmp_path, order=i, sid=f"S0{i}", name=nm)
            for i, nm in ((1, "甲"), (2, "乙"), (3, "丙"))
        ]
        book = _seed_book(tmp_path, rows)
        out_dir = tmp_path / "batch_out"
        pump, host, review = _make_review(book, out_dir, panel=panel, name="exam-ui-1")
        entered_r2, release_r2 = threading.Event(), threading.Event()
        orig_export = html_export_mod.export_exam_html
        written_names: list[str] = []

        def gated_export(model: Any, dest: Path, **kw: Any) -> Path:
            dest_path = Path(dest)
            if "S02" in dest_path.name and not release_r2.is_set():
                entered_r2.set()
                release_r2.wait(timeout=5.0)
            written_names.append(dest_path.name)
            return orig_export(model, dest_path, **kw)

        monkeypatch.setattr(html_export_mod, "export_exam_html", gated_export)
        assert review.export_batch_html() is True and entered_r2.wait(timeout=5.0)
        pump.drain()

        assert review.exporting is True
        btns = panel.run.buttons
        states = {
            k: str(btns[k].cget("state"))
            for k in ("export_batch_html", "export_html", "retry_failed_html", "cancel_html_export")
        }
        assert states == {
            "export_batch_html": "disabled",
            "export_html": "disabled",
            "retry_failed_html": "disabled",
            "cancel_html_export": "normal",
        }
        assert any("1/3" in s for s in host.statuses)
        assert review.export_batch_html() is False and review.export_row_html(0) is False

        assert review.cancel_html_export() is True
        assert str(btns["cancel_html_export"].cget("state")) == "disabled"
        release_r2.set()
        assert review.wait_export_idle(5.0)
        pump.drain()

        f1 = out_dir / "001_S01_甲.html"
        assert f1.is_file()
        f1_sig = (f1.read_bytes(), f1.stat().st_mtime_ns)
        assert not (out_dir / "002_S02_乙.html").exists()
        assert not (out_dir / "003_S03_丙.html").exists()
        assert str(btns["retry_failed_html"].cget("state")) == "normal"
        assert str(btns["retry_failed_html"].cget("text")) == "继续未完成(2)"

        written_names.clear()
        assert review.retry_failed_batch_html() is True and review.wait_export_idle(5.0)
        pump.drain()
        assert written_names == ["002_S02_乙.html", "003_S03_丙.html"]
        assert (f1.read_bytes(), f1.stat().st_mtime_ns) == f1_sig
        assert str(btns["retry_failed_html"].cget("state")) == "disabled"
        assert str(btns["retry_failed_html"].cget("text")) == "重试失败项"
        review.close()


def test_partial_failure_isolation_retry_convergence_and_single_failure_keeps_batch_state(
    headless_tk: Any, tmp_path: Path
) -> None:
    """单人失败隔离、重号 _2.html 重试不漂移、单人失败不覆盖批量重试态、二次失败收敛。"""
    with _ws_stack(headless_tk) as (mods, root):
        panel = mods[4].ExamWorkspacePanel(root)
        r1 = _make_rich_row(tmp_path, order=1, sid="2026/001", name="张三")
        r2 = _make_rich_row(tmp_path, order=1, sid="2026_001", name="张三")
        r3 = _make_rich_row(tmp_path, order=2, sid="2026002", name="李四")
        book = _seed_book(tmp_path, [r1, r2, r3])
        out_dir = tmp_path / "batch_fail"
        b2, b3 = out_dir / "001_2026_001_张三_2.html", out_dir / "002_2026002_李四.html"
        b2.mkdir(parents=True), b3.mkdir(parents=True)
        pump, host, review = _make_review(book, out_dir, panel=panel, name="exam-ui-2")

        assert review.export_batch_html() is True and review.wait_export_idle(5.0)
        pump.drain()
        f1 = out_dir / "001_2026_001_张三.html"
        f1_bytes = f1.read_bytes()
        retry_btn = panel.run.buttons["retry_failed_html"]
        assert str(retry_btn.cget("text")) == "重试失败项(2)"

        bad_single = tmp_path / "single_dir_blocker.html"
        bad_single.mkdir()
        host.single_file = bad_single
        assert review.export_row_html(0) is True and review.wait_export_idle(5.0)
        pump.drain()
        assert host.alerts[-1][0] == "error"
        assert str(retry_btn.cget("state")) == "normal"
        assert str(retry_btn.cget("text")) == "重试失败项(2)"

        b2.rmdir()
        assert review.retry_failed_batch_html() is True and review.wait_export_idle(5.0)
        pump.drain()
        assert b2.is_file() and f1.read_bytes() == f1_bytes
        assert str(retry_btn.cget("text")) == "重试失败项(1)"

        b3.rmdir()
        assert review.retry_failed_batch_html() is True and review.wait_export_idle(5.0)
        pump.drain()
        assert b3.is_file() and str(retry_btn.cget("state")) == "disabled"
        review.close()


def test_concurrent_review_override_and_retest_do_not_pollute_frozen_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """导出进行中并发复核改判与追加重考不污染冻结快照，也不触发并发字典异常。"""
    r1 = _make_rich_row(tmp_path, order=1, sid="S01", name="甲")
    r2 = _make_rich_row(tmp_path, order=2, sid="S02", name="乙")
    book = _seed_book(tmp_path, [r1, r2])
    out_dir = tmp_path / "batch_iso"
    pump, host, review = _make_review(book, out_dir, name="exam-ui-3")
    entered, release = threading.Event(), threading.Event()
    orig_export = html_export_mod.export_exam_html

    def gated_export(model: Any, dest: Path, **kw: Any) -> Path:
        if "S01" in Path(dest).name:
            entered.set()
            release.wait(timeout=5.0)
        return orig_export(model, dest, **kw)

    monkeypatch.setattr(html_export_mod, "export_exam_html", gated_export)
    assert review.export_batch_html() is True and entered.wait(timeout=5.0)

    r1_orig_name = r1.exam_scoring["actions"][0]["checks"][0]["name"]
    book.apply_review_override(
        0, "front_straight", "front_straight:start:front:elbow", "pass", "改"
    )
    r2.warnings.append("并发新增警告")
    r2.exam_scoring["actions"][0]["checks"][0]["name"] = "并发篡改检查项"
    book.append_retest(ExamCandidate(1, "S01", "甲"))

    release.set()
    assert review.wait_export_idle(5.0)
    pump.drain()

    r1_f, r2_f = out_dir / "001_S01_甲.html", out_dir / "002_S02_乙.html"
    assert sorted(p.name for p in out_dir.glob("*.html")) == [r1_f.name, r2_f.name]
    assert r1_orig_name in r1_f.read_text(encoding="utf-8")
    assert "并发篡改检查项" not in r2_f.read_text(encoding="utf-8")
    assert not any(kind == "error" for kind, _t, _m in host.alerts)
    review.close()


def _switch_fixture(
    tmp_path: Path, book: ExamScorebook, r1: ExamResultRow, pump: _MainPump
) -> tuple[ExamController, _ReviewHostStub, ExamReviewController]:
    noop = lambda *_a, **_k: None  # noqa: E731
    view_kw = dict.fromkeys(
        (
            "set_status",
            "show_rows",
            "set_phase",
            "set_present",
            "set_announce",
            "set_roi",
            "select_row",
            "info",
            "error",
        ),
        noop,
    )
    view = SimpleNamespace(
        **view_kw, is_open=lambda: True, selected=lambda: None, ask=lambda *_a: True
    )
    exam_host = SimpleNamespace(
        post=pump.post,
        flags=SimpleNamespace(closing=False),
        controls=SimpleNamespace(set_roi=noop, set_occupancy=noop),
        workflows=SimpleNamespace(activate=noop, deactivate=noop),
        recording=SimpleNamespace(set_exam_mode=noop, set_exam_config=noop),
        set_exam_mode=noop,
        lock_manual_record=noop,
        exam_scorebooks=SimpleNamespace(detach=lambda _b: True),
        exam_closed=noop,
        set_preview_roi=noop,
        exam_ports=lambda *, ui, announcer: WorkflowPorts(
            recorder=SimpleNamespace(),
            occupancy=SimpleNamespace(arm=noop),
            announcer=announcer,
            ui=ui,
        ),
    )
    exam = ExamController(
        exam_host,
        view,
        prefs={},
        restore=False,
        announcer=SimpleNamespace(say=noop, stop=noop, close=noop),
    )
    exam.scorebook, exam.run_dir = book, book.run_dir
    exam.session = ExamSession(ExamSessionConfig())
    exam.session.load_roster([r1.candidate])
    rhost = _ReviewHostStub(book, book.run_dir or tmp_path, tmp_path / "batch_switch")
    review = ExamReviewController(
        rhost, post=pump.post, tasks=TaskGroup("exam-ui-4"), target_guard=ExportTargetGuard()
    )
    exam.on_roster_replaced = review.on_session_changed
    return exam, rhost, review


def test_session_switch_cancels_stale_export_while_roster_error_keeps_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """换名单成功取消旧导出并丢弃迟到回调；RosterError 不误取消；挂载失败不误取消。"""
    r1 = _make_rich_row(tmp_path, order=1, sid="S01", name="甲")
    book = _seed_book(tmp_path, [r1])
    pump = _MainPump()
    exam, rhost, review = _switch_fixture(tmp_path, book, r1, pump)

    entered, release = threading.Event(), threading.Event()
    seen_tokens: list[CancelToken] = []
    orig_export = html_export_mod.export_exam_html

    def gated_export(model: Any, dest: Path, **kw: Any) -> Path:
        if kw.get("cancel_token") is not None:
            seen_tokens.append(kw["cancel_token"])
        entered.set()
        release.wait(timeout=5.0)
        return orig_export(model, dest, **kw)

    monkeypatch.setattr(html_export_mod, "export_exam_html", gated_export)
    assert review.export_batch_html() is True and entered.wait(timeout=5.0)

    bad_csv = tmp_path / "bad_roster.csv"
    bad_csv.write_text("bad_header\n123\n", encoding="utf-8")
    with pytest.raises(RosterError):
        exam.load_roster(bad_csv, persist=False)
    assert review.exporting is True and seen_tokens[0].cancelled is False

    # 历史场次挂载失败（未替换 scorebook）不得误取消在途导出
    from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController

    noop = lambda *_a, **_k: None  # noqa: E731
    ws_panel = SimpleNamespace(
        is_open=lambda: True,
        selected=lambda: None,
        ask=lambda *_a: True,
        ask_export_batch_dir=lambda _d: str(tmp_path / "mount_fail_out"),
        set_status=noop,
        set_present=noop,
        set_announce=noop,
        set_roi=noop,
        set_rows=noop,
        set_config=noop,
        set_timing=noop,
        set_phase=noop,
        select_row=noop,
        switch_tab=noop,
        info=noop,
        error=noop,
        reset_workspace=noop,
        close_dialogs=noop,
        connect=noop,
        set_session_banner=noop,
    )
    blocked = SimpleNamespace(released=False, released_books=(), blocked_ownership=None)
    ws_host = SimpleNamespace(
        post=pump.post,
        flags=SimpleNamespace(closing=False),
        io_tasks=TaskGroup("mount-fail-io"),
        export_targets=ExportTargetGuard(),
        controls=SimpleNamespace(set_roi=noop, set_occupancy=noop, roi=lambda: (0, 0, 1, 1)),
        workflows=SimpleNamespace(activate=noop, deactivate=noop),
        recording=SimpleNamespace(set_exam_mode=noop, set_exam_config=noop),
        exam_record_dir=lambda: tmp_path,
        exam_scorebooks=SimpleNamespace(
            detach=lambda _b: True,
            flush_detached=noop,
            release_idle_owner=lambda *_a, **_k: blocked,
        ),
        set_exam_mode=noop,
        lock_manual_record=noop,
        set_preview_roi=noop,
        exam_closed=noop,
        show_detail_page=noop,
        show_preview_page=noop,
        exam_primary_rotation=lambda: 0,
        exam_ports=lambda *, ui, announcer: WorkflowPorts(
            recorder=SimpleNamespace(),
            occupancy=SimpleNamespace(arm=noop),
            announcer=announcer,
            ui=ui,
        ),
    )
    ws_ctrl = ExamWorkspaceController(
        ws_host,
        ws_panel,
        restore=False,
        announcer=SimpleNamespace(say=noop, stop=noop, close=noop),
    )
    ws_ctrl.exam.scorebook, ws_ctrl.exam.run_dir = book, book.run_dir
    entered.clear()
    ws_tok_idx = len(seen_tokens)
    assert ws_ctrl.review.export_batch_html() is True and entered.wait(timeout=5.0)
    assert ws_ctrl.open_history_for_review(tmp_path / "missing_exam_dir") is False
    assert ws_ctrl.review.exporting is True and seen_tokens[ws_tok_idx].cancelled is False

    rhost.alerts.clear()
    rhost.statuses.clear()
    exam.replace_roster([ExamCandidate(1, "N01", "新考生")])
    assert review.exporting is False and seen_tokens[0].cancelled is True
    release.set()
    assert review.wait_export_idle(5.0) and ws_ctrl.review.wait_export_idle(5.0)
    pump.drain()
    assert rhost.alerts == [] and rhost.statuses == []
    ws_ctrl.destroy()
    review.close()


def test_history_dialog_coalesce_interleave_missing_marker_and_owner_isolation(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """连续刷新合并、取消旧扫盘不杀工作线程、list+inspect 交错、缺标记恢复、关窗仅取消本窗 owner。"""
    with _ws_stack(headless_tk) as (mods, root):
        hist_mod = mods[3]
        warnings: list[str] = []
        monkeypatch.setattr(
            hist_mod.messagebox, "showwarning", lambda _t, m, **_k: warnings.append(m)
        )
        rec1, rec2, rec3 = tmp_path / "rec1", tmp_path / "rec2", tmp_path / "rec3"
        missing_dir = tmp_path / "empty_manual"
        missing_dir.mkdir(), rec2.mkdir()
        _write_session_dir(rec1, "exam_1"), _write_session_dir(rec3, "exam_3")

        pump = _MainPump()
        tasks = TaskGroup("shared-exam-io")
        entered_1, release_1 = threading.Event(), threading.Event()
        calls: list[str] = []
        worker_tids: list[int] = []
        tokens_by_dir: dict[str, CancelToken] = {}

        def list_fn(record_dir: Path | None, tok: CancelToken) -> list[Any]:
            name = record_dir.name if record_dir else "none"
            calls.append(name)
            worker_tids.append(threading.get_ident())
            tokens_by_dir[name] = tok
            if name == "rec1":
                entered_1.set()
                release_1.wait(timeout=5.0)
            tok.raise_if_cancelled()
            return list_exam_sessions(record_dir, cancel_token=tok) if record_dir else []

        dlg = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=tasks,
            owner="hist-owner-1",
            record_dir=rec1,
            list_sessions=list_fn,
            inspect_session=lambda d, tok: inspect_exam_directory(d, cancel_token=tok),
        )
        assert entered_1.wait(timeout=5.0)
        dlg.refresh(rec2)
        dlg.refresh(rec3)
        release_1.set()
        assert _wait_until(lambda: "共 1 个场次" in dlg.info_var.get(), pump) and dlg.wait_idle(5.0)
        assert calls == ["rec1", "rec3"] and tokens_by_dir["rec1"].cancelled is True
        assert len(set(worker_tids)) == 1

        ent_l, rel_l = threading.Event(), threading.Event()
        ent_i, rel_i = threading.Event(), threading.Event()
        list_tok_box: list[CancelToken] = []
        dlg2 = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=tasks,
            owner="hist-owner-2",
            record_dir=rec3,
            list_sessions=lambda d, tok: (
                list_tok_box.append(tok),
                ent_l.set(),
                rel_l.wait(timeout=5.0),
                list_exam_sessions(d, cancel_token=tok) if d else [],
            )[-1],
            inspect_session=lambda d, tok: (
                ent_i.set(),
                rel_i.wait(timeout=5.0),
                inspect_exam_directory(d, cancel_token=tok),
            )[-1],
        )
        assert ent_l.wait(timeout=5.0)
        assert dlg2.browse_directory(missing_dir) is True and list_tok_box[0].cancelled is False
        rel_l.set()
        assert ent_i.wait(timeout=5.0)
        pump.drain()
        assert dlg2.info_var.get() == "正在读取场次目录…"
        assert str(dlg2.review_btn.cget("state")) == "disabled"
        rel_i.set()
        assert _wait_until(lambda: bool(warnings), pump) and dlg2.wait_idle(5.0)
        assert "exam_session.json" in warnings[-1] and "正在" not in dlg2.info_var.get()
        assert str(dlg2.review_btn.cget("state")) == "normal"

        export_gate = threading.Event()
        export_toks: list[CancelToken] = []
        handle = tasks.spawn(
            "peer-export",
            lambda tok: (export_toks.append(tok), export_gate.wait(timeout=5.0)),
            owner="exam-export-peer",
        )
        dlg_tok_box: list[CancelToken] = []
        ent_3 = threading.Event()
        dlg3 = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=tasks,
            owner="hist-owner-3",
            record_dir=rec3,
            list_sessions=lambda _d, tok: (
                dlg_tok_box.append(tok),
                ent_3.set(),
                tok.wait(5.0),
                [],
            )[-1],
        )
        assert ent_3.wait(timeout=5.0)
        dlg3.close()
        assert dlg_tok_box[0].cancelled is True and export_toks[0].cancelled is False
        dlg4 = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=tasks,
            owner="hist-owner-4",
            record_dir=rec3,
            list_sessions=lambda d, tok: list_exam_sessions(d, cancel_token=tok) if d else [],
        )
        assert _wait_until(lambda: "共 1 个场次" in dlg4.info_var.get(), pump)
        assert dlg4.wait_idle(5.0)
        export_gate.set()
        handle.join(timeout=2.0)
        assert handle.done
        for d in (dlg, dlg2, dlg4):
            d.close()


def test_real_tk_heartbeat_not_blocked_by_slow_batch_export_and_history_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """真实隐藏 Tk 下慢批量导出与慢历史扫描不阻塞 after(20, tick) 主线程心跳。"""
    tk = pytest.importorskip("tkinter")
    from apps.tk.dispatcher import UiDispatcher
    from apps.tk.views.exam_workspace.history_dialog import ExamHistoryDialog
    from tests.tk_app_doubles import tk_root

    root = tk_root()
    ui = UiDispatcher(root)
    ui.start()
    try:
        tasks = TaskGroup("real-tk-io")
        book = _seed_book(tmp_path, [_make_rich_row(tmp_path, order=1, sid="S01", name="甲")])
        rec_dir = tmp_path / "records"
        _write_session_dir(rec_dir, "exam_1")
        out_dir = tmp_path / "real_tk_out"
        review = ExamReviewController(
            _ReviewHostStub(book, book.run_dir or tmp_path, out_dir),
            post=ui.post,
            tasks=tasks,
            target_guard=ExportTargetGuard(),
        )
        exp_entered, exp_release = threading.Event(), threading.Event()
        hist_entered, hist_release = threading.Event(), threading.Event()
        orig_export = html_export_mod.export_exam_html
        monkeypatch.setattr(
            html_export_mod,
            "export_exam_html",
            lambda model, dest, **kw: (
                exp_entered.set(),
                exp_release.wait(timeout=5.0),
                orig_export(model, dest, **kw),
            )[-1],
        )
        assert review.export_batch_html() is True
        dlg = ExamHistoryDialog(
            root,
            post=ui.post,
            tasks=tasks,
            owner="tk-history",
            record_dir=rec_dir,
            list_sessions=lambda d, tok: (
                hist_entered.set(),
                hist_release.wait(timeout=5.0),
                list_exam_sessions(d, cancel_token=tok) if d else [],
            )[-1],
        )
        assert exp_entered.wait(timeout=5.0) and hist_entered.wait(timeout=5.0)

        ticks: list[float] = []
        done = threading.Event()

        def tick() -> None:
            ticks.append(time.monotonic())
            root.after(20, tick) if len(ticks) < 4 else done.set()

        root.after(20, tick)
        deadline = time.monotonic() + 3.0
        while not done.is_set() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.005)
        assert len(ticks) >= 4

        exp_release.set()
        hist_release.set()
        assert review.wait_export_idle(5.0) and dlg.wait_idle(5.0)
        wait_end = time.monotonic() + 3.0
        while time.monotonic() < wait_end and "共 1 个场次" not in dlg.info_var.get():
            root.update()
            time.sleep(0.005)
        root.update()
        assert (out_dir / "001_S01_甲.html").is_file() and "共 1 个场次" in dlg.info_var.get()
        dlg.close(), review.close()
    finally:
        ui.destroy()
        try:
            root.destroy()
        except tk.TclError:
            pass


def test_real_desktop_app_close_cancels_slow_export_and_history_with_no_leaked_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """真实 DesktopApp.close() 取消慢批量导出与慢历史扫描并洁净退出零残留线程。"""
    tk = pytest.importorskip("tkinter")
    from tests.tk_app_doubles import attach_queued_close, build_app, tk_root

    baseline = set(threading.enumerate())
    root = tk_root()
    app = build_app(root)
    queued = attach_queued_close(app)
    exp_entered, hist_entered = threading.Event(), threading.Event()
    exp_cancelled, hist_cancelled = threading.Event(), threading.Event()
    try:
        app.exam.open()
        ep = app.exam.exam_panel
        assert ep is not None
        book = _seed_book(tmp_path, [_make_rich_row(tmp_path, order=1, sid="S01", name="甲")])
        ep.scorebook, ep.run_dir = book, book.run_dir
        monkeypatch.setattr(
            app.window.exam_workspace, "ask_export_batch_dir", lambda _d: str(tmp_path / "out_cls")
        )
        orig_export = html_export_mod.export_exam_html

        def wait_cancel(tok: CancelToken | None, flag: threading.Event) -> None:
            if tok is not None and tok.wait(timeout=5.0):
                flag.set()
                tok.raise_if_cancelled()

        def slow_export(model: Any, dest: Path, **kw: Any) -> Path:
            exp_entered.set()
            wait_cancel(kw.get("cancel_token"), exp_cancelled)
            return orig_export(model, dest, **kw)

        def slow_list(_d: Path | None, *, cancel_token: CancelToken | None = None) -> list[Any]:
            hist_entered.set()
            wait_cancel(cancel_token, hist_cancelled)
            return []

        monkeypatch.setattr(html_export_mod, "export_exam_html", slow_export)
        monkeypatch.setattr("core.workflows.list_exam_sessions", slow_list)
        assert ep.view.review.export_batch_html() is True
        ep.view.on_open_history()
        assert exp_entered.wait(timeout=5.0) and hist_entered.wait(timeout=5.0)

        app.close()
        assert app.shutdown is not None and app.shutdown.join_release(timeout=5.0)
        while queued.after_calls:
            pending_after = list(queued.after_calls)
            queued.after_calls.clear()
            for _delay, cb in pending_after:
                cb()
        assert queued.destroy_calls == 1
        assert exp_cancelled.wait(timeout=2.0) and hist_cancelled.wait(timeout=2.0)
        assert app.exam.wait_background_idle(2.0)
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass
    assert _join_new_threads(baseline, timeout=2.0) == []
