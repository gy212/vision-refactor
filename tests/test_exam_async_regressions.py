# -*- coding: utf-8 -*-
"""考试异步调度回归与反例证伪测试：退出临界区并发、post 失败复位、异常存活、路径大小写与快照/取消证伪。"""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from apps.tk.controllers import exam_history_async as hist_async_mod
from apps.tk.controllers.exam_async import (
    ExamExportTargetGuard,
    ExamHtmlExportCoordinator,
    inspect_exam_directory,
)
from apps.tk.controllers.exam_history_async import ExamHistoryLoader, InspectDirOutcome
from apps.tk.controllers.exam_review import ExamReviewController
from core.foundation import Cancelled, CancelToken, TaskGroup
from core.reporting import build_exam_report_model, export_exam_html
import core.reporting.html.exam_report as exam_report_mod
import core.reporting.html.renderer as renderer_mod
from core.workflows import ExamScorebook, run_exam_batch_html_export
from tests.test_exam_async_ui import _MainPump, _ReviewHostStub, _seed_book, _wait_until
from tests.test_exam_history_wiring import _HistoryTree
from tests.test_exam_html_export_async import _make_rich_row


class _TrackedLock:
    """包装真实互斥锁，在后台线程释放锁的指定瞬间确定性触发注入点回调。"""

    def __init__(
        self,
        raw_lock_factory: Callable[[], Any],
        worker_tid_box: list[int],
        trigger: threading.Event,
        on_release: Callable[[], None],
    ) -> None:
        self.inner = raw_lock_factory()
        self.worker_tid_box = worker_tid_box
        self.trigger = trigger
        self.on_release = on_release
        self.release_count = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self.inner.acquire(blocking, timeout)

    def release(self) -> None:
        self.inner.release()

    def __enter__(self) -> bool:
        return self.inner.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.inner.release()
        if (
            self.worker_tid_box
            and threading.get_ident() == self.worker_tid_box[0]
            and self.trigger.is_set()
        ):
            self.release_count += 1
            self.on_release()


class _TracedTaskGroup(TaskGroup):
    """记录 ``spawn`` 次数，便于确认退出临界区并发提交是否被原子调度。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.spawn_count = 0

    def spawn(self, name: str, fn: Any, **kwargs: Any) -> Any:
        self.spawn_count += 1
        return super().spawn(name, fn, **kwargs)


def test_history_loader_exit_critical_section_drops_zero_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """确定性卡在 ExamHistoryLoader 空队列退出临界区并发提交 list/inspect，零丢请求且 wait_idle=True。"""
    orig_lock = threading.Lock
    target_releases = (1, 2, 3, 4)

    for fire_at in target_releases:
        worker_tid_box: list[int] = []
        job1_finished = threading.Event()
        injected = threading.Event()
        seen_lists: list[str] = []
        seen_inspects: list[str] = []
        lock_holder: list[_TrackedLock] = []
        loader_box: list[ExamHistoryLoader] = []

        def inject_on_release() -> None:
            tracked = lock_holder[0]
            if tracked.release_count == fire_at and not injected.is_set():
                injected.set()
                loader_box[0].request_list(tmp_path / "dir_after")
                loader_box[0].request_inspect(tmp_path / "insp_after")

        def make_lock() -> Any:
            if not lock_holder:
                tracked = _TrackedLock(orig_lock, worker_tid_box, job1_finished, inject_on_release)
                lock_holder.append(tracked)
                return tracked
            return orig_lock()

        tasks = _TracedTaskGroup(f"exit-race-{fire_at}")
        monkeypatch.setattr(
            hist_async_mod,
            "threading",
            SimpleNamespace(Lock=make_lock, Condition=threading.Condition),
        )

        def list_fn(record_dir: Path | None, _tok: CancelToken) -> list[Any]:
            label = record_dir.name if record_dir else "none"
            if not worker_tid_box:
                worker_tid_box.append(threading.get_ident())
            seen_lists.append(label)
            if label == "dir_first":
                job1_finished.set()
            return [label]

        def inspect_fn(target: Path, _tok: CancelToken) -> InspectDirOutcome:
            seen_inspects.append(target.name)
            return InspectDirOutcome(target, None, True)

        loader = ExamHistoryLoader(
            post=lambda cb: cb(),
            tasks=tasks,
            owner="exit-race-owner",
            list_sessions=list_fn,
            inspect_session=inspect_fn,
            on_list_loaded=lambda _d, _items: None,
            on_list_error=lambda _d, exc: (_ for _ in ()).throw(exc),
            on_inspect_loaded=lambda _out: None,
            on_inspect_error=lambda _d, exc: (_ for _ in ()).throw(exc),
        )
        loader_box.append(loader)
        loader.request_list(tmp_path / "dir_first")
        assert loader.wait_idle(3.0) is True
        monkeypatch.setattr(hist_async_mod, "threading", threading)
        assert injected.is_set()
        assert "dir_after" in seen_lists, f"release={fire_at} 丢失后续 list 请求"
        assert "insp_after" in seen_inspects, f"release={fire_at} 丢失后续 inspect 请求"
        loader.close()


def test_post_returning_false_resets_export_and_history_loading_state(tmp_path: Path) -> None:
    """post(...) 返回 False 时必须兜底复位导出活跃态、目标租约与历史加载态，不锁死后续调用。"""
    r1 = _make_rich_row(tmp_path, order=1, sid="S01", name="甲")
    book = _seed_book(tmp_path, [r1])
    snap = book.snapshot_html_export()
    guard = ExamExportTargetGuard()
    tasks = TaskGroup("post-false-io")

    # 1) ExamHtmlExportCoordinator: 批量与单人导出在 post 返回 False 后均复位活跃态与租约
    done_events: list[str] = []
    coord_dead = ExamHtmlExportCoordinator(
        post=lambda _cb: False,
        tasks=tasks,
        owner="exp-dead",
        target_guard=guard,
        on_state_changed=lambda: None,
        on_batch_progress=lambda _p: None,
        on_batch_done=lambda _o, _c: done_events.append("batch"),
        on_single_done=lambda _o, _c: done_events.append("single"),
    )
    out_dir = tmp_path / "pf_batch"
    assert coord_dead.start_batch(snap, out_dir, context=None)[0] is True
    assert coord_dead.wait_idle(3.0) is True
    assert coord_dead.exporting is False
    assert coord_dead.cancelling is False
    assert done_events == []

    single_dest = tmp_path / "pf_single.html"
    assert coord_dead.start_single(snap, single_dest, context=None)[0] is True
    assert coord_dead.wait_idle(3.0) is True
    assert coord_dead.exporting is False
    lease = guard.try_acquire(out_dir, is_dir=True)
    assert lease is not None
    guard.release(lease)

    # 2) ExamHistoryLoader: post 返回 False 后 loading_list / loading_inspect 均复位且后续请求正常
    use_live = False
    loaded_lists: list[str] = []
    loaded_insps: list[str] = []
    loader = ExamHistoryLoader(
        post=lambda cb: (cb(), True)[1] if use_live else False,
        tasks=tasks,
        owner="hist-dead",
        list_sessions=lambda d, _tok: [d.name if d else "none"],
        inspect_session=lambda d, _tok: InspectDirOutcome(d, d.name, False),
        on_list_loaded=lambda d, _items: loaded_lists.append(d.name if d else "none"),
        on_list_error=lambda _d, exc: (_ for _ in ()).throw(exc),
        on_inspect_loaded=lambda out: loaded_insps.append(out.target_dir.name),
        on_inspect_error=lambda _d, exc: (_ for _ in ()).throw(exc),
    )
    loader.request_list(tmp_path / "dead_list")
    assert loader.wait_idle(3.0) is True
    assert loader.loading_list is False
    loader.request_inspect(tmp_path / "dead_insp")
    assert loader.wait_idle(3.0) is True
    assert loader.loading_inspect is False
    assert loaded_lists == [] and loaded_insps == []

    use_live = True
    loader.request_list(tmp_path / "live_list")
    loader.request_inspect(tmp_path / "live_insp")
    assert loader.wait_idle(3.0) is True
    assert loaded_lists == ["live_list"] and loaded_insps == ["live_insp"]
    loader.close()
    coord_dead.close()


def _hist_entry(run_dir: Path, run_id: str) -> dict[str, Any]:
    return {
        "run_dir": str(run_dir),
        "run_id": run_id,
        "scoring_mode": "rules_only",
        "completed_count": 1,
        "total_count": 1,
        "phase": "completed",
        "can_resume": False,
    }


def test_errors_and_cancelled_keep_workers_alive_and_restore_dialog_ui(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """list/inspect/批量导出抛 RuntimeError 与 Cancelled 后线程存活、UI 恢复且后续请求正常。"""
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as ((widgets_mod, hist_mod), tcl_error):
        headless_tk.patch_widgets(
            widgets_mod,
            hist_mod,
            tcl_error=tcl_error,
            ttk_overrides={"Treeview": lambda m=None, **kw: _HistoryTree(m, tcl_error=tcl_error)},
        )
        errors: list[str] = []
        monkeypatch.setattr(hist_mod.messagebox, "showerror", lambda _t, m, **_k: errors.append(m))
        pump = _MainPump()
        list_mode, insp_mode = {"kind": "runtime"}, {"kind": "runtime"}

        def list_fn(_d: Path | None, _tok: CancelToken) -> list[Any]:
            if list_mode["kind"] == "runtime":
                raise RuntimeError("扫盘异常")
            if list_mode["kind"] == "cancel":
                raise Cancelled("主动取消扫盘")
            return [_hist_entry(tmp_path / "exam_ok", "ok")]

        def inspect_fn(target: Path, _tok: CancelToken) -> InspectDirOutcome:
            if insp_mode["kind"] == "runtime":
                raise RuntimeError("目录读取异常")
            if insp_mode["kind"] == "cancel":
                raise Cancelled("主动取消读取")
            return InspectDirOutcome(target, _hist_entry(target, "manual"), False)

        dlg = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            post=pump.post,
            tasks=TaskGroup("err-hist"),
            owner="err-hist-owner",
            record_dir=tmp_path,
            list_sessions=list_fn,
            inspect_session=inspect_fn,
        )
        assert _wait_until(lambda: bool(errors), pump) and dlg.wait_idle(3.0)
        assert "扫盘异常" in dlg.info_var.get() and "正在" not in dlg.info_var.get()

        list_mode["kind"] = "cancel"
        dlg.refresh(tmp_path)
        assert _wait_until(lambda: "已取消扫描" in dlg.info_var.get(), pump) and dlg.wait_idle(3.0)

        list_mode["kind"] = "ok"
        dlg.refresh(tmp_path)
        assert _wait_until(lambda: "共 1 个场次" in dlg.info_var.get(), pump) and dlg.wait_idle(3.0)
        assert str(dlg.review_btn.cget("state")) == "normal"

        errors.clear()
        dlg.browse_directory(tmp_path / "bad_insp")
        assert _wait_until(lambda: bool(errors), pump) and dlg.wait_idle(3.0)
        assert "失败" in dlg.info_var.get() and str(dlg.review_btn.cget("state")) == "normal"

        insp_mode["kind"] = "cancel"
        dlg.browse_directory(tmp_path / "cancel_insp")
        assert _wait_until(lambda: "已取消读取" in dlg.info_var.get(), pump) and dlg.wait_idle(3.0)

        insp_mode["kind"] = "ok"
        dlg.browse_directory(tmp_path / "ok_insp")
        assert _wait_until(lambda: dlg.selected_entry().run_id == "manual", pump) and dlg.wait_idle(
            3.0
        )
        dlg.close()

    # 批量导出抛 RuntimeError 与 Cancelled 后恢复空闲并支持后续正常导出
    r1 = _make_rich_row(tmp_path, order=1, sid="S01", name="甲")
    book = _seed_book(tmp_path, [r1])
    out_dir = tmp_path / "batch_recover"
    exp_pump = _MainPump()
    host = _ReviewHostStub(book, book.run_dir or tmp_path, out_dir)
    review = ExamReviewController(
        host,
        post=exp_pump.post,
        tasks=TaskGroup("err-exp"),
        target_guard=ExamExportTargetGuard(),
        owner="err-exp-owner",
    )
    orig_run = run_exam_batch_html_export
    mode = {"kind": "runtime"}

    def faulty_batch(*args: Any, **kwargs: Any) -> Any:
        if mode["kind"] == "runtime":
            raise RuntimeError("批量渲染崩溃")
        if mode["kind"] == "cancel":
            raise Cancelled("批量取消")
        return orig_run(*args, **kwargs)

    monkeypatch.setattr("apps.tk.controllers.exam_async.run_exam_batch_html_export", faulty_batch)
    assert review.export_batch_html() is True
    assert review.wait_export_idle(3.0) and exp_pump.drain()
    assert review.exporting is False and host.alerts[-1][0] == "error"

    mode["kind"] = "cancel"
    assert review.export_batch_html() is True
    assert review.wait_export_idle(3.0) and exp_pump.drain()
    assert review.exporting is False and any("已取消" in s for s in host.statuses)

    mode["kind"] = "ok"
    assert review.export_batch_html() is True
    assert review.wait_export_idle(3.0) and exp_pump.drain()
    assert (out_dir / "001_S01_甲.html").is_file()
    review.close()


def test_target_guard_prefix_parent_child_and_mixed_case_dedup(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """大写 basetemp 与大小写折叠下 ExamExportTargetGuard 与历史弹窗去重均准确判撞。"""
    guard = ExamExportTargetGuard()
    out_dir = tmp_path / "OUT"
    lookalike = tmp_path / "OUT2"
    sub_dir = out_dir / "SUB"
    file_in = out_dir / "a.html"
    file_other = out_dir / "b.html"

    lease = guard.try_acquire(out_dir, is_dir=True)
    assert lease is not None
    assert guard.try_acquire(sub_dir, is_dir=True) is None
    assert guard.try_acquire(file_in, is_dir=False) is None
    lease_lookalike = guard.try_acquire(lookalike, is_dir=True)
    assert lease_lookalike is not None
    guard.release(lease_lookalike)
    guard.release(lease)

    lf1 = guard.try_acquire(file_in, is_dir=False)
    lf2 = guard.try_acquire(file_other, is_dir=False)
    assert lf1 is not None and lf2 is not None
    guard.release(lf1)
    guard.release(lf2)

    monkeypatch.setattr(os.path, "normcase", str.lower)
    lc_lease = guard.try_acquire(tmp_path / "MixedDir", is_dir=True)
    assert lc_lease is not None
    assert guard.try_acquire(tmp_path / "mixeddir", is_dir=True) is None
    assert guard.try_acquire(tmp_path / "mixeddir" / "x.html", is_dir=False) is None
    guard.release(lc_lease)

    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as ((widgets_mod, hist_mod), tcl_error):
        headless_tk.patch_widgets(
            widgets_mod,
            hist_mod,
            tcl_error=tcl_error,
            ttk_overrides={"Treeview": lambda m=None, **kw: _HistoryTree(m, tcl_error=tcl_error)},
        )
        run_upper = tmp_path / "EXAM_CASE"
        run_lower = tmp_path / "exam_case"
        entry = {
            "run_dir": str(run_upper),
            "run_id": "upper",
            "scoring_mode": "rules_only",
            "completed_count": 1,
            "total_count": 1,
            "phase": "completed",
            "can_resume": False,
        }
        dlg = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            sessions=[entry],
            record_dir=tmp_path,
            inspect_session=lambda d, _tok: InspectDirOutcome(
                d, {**entry, "run_dir": str(d)}, False
            ),
        )
        assert dlg.wait_idle(3.0)
        assert dlg.browse_directory(run_lower) is True and dlg.wait_idle(3.0)
        assert dlg.tree.get_children() == ("session_0",)
        dlg.close()


def test_counterexamples_full_snapshot_cancel_no_tmp_and_no_bg_provider_call(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """显式反例证伪：HTML 快照非 Excel 轻量、解码/写前取消零 .tmp、后台绝不回调 record_dir_provider。"""
    # 1) HTML 完整快照 vs Excel 轻量快照差异
    row = _make_rich_row(tmp_path, with_video=True)
    book = ExamScorebook(run_id="ce", run_dir=tmp_path, exam_config={"actions": ["front_straight"]})
    book.restore_rows([row])
    xlsx_row = book.snapshot_xlsx_rows()[0]
    html_row = book.snapshot_html_export().items[0].row
    assert "evidence_catalog" not in xlsx_row.exam_scoring["actions"][0]["checks"][0]
    assert html_row.exam_scoring["actions"][0]["checks"][0]["evidence_catalog"]
    assert html_row.reviews == row.reviews and xlsx_row.reviews == {}

    # 2) 视频帧解码期与原子写盘前取消：均抛出 Cancelled，零空目录与 .tmp 残留
    model = build_exam_report_model(row.exam_scoring, student_id="S01", student_name="甲")
    videos = {"front": row.front_video_path, "side": row.side_video_path}
    tok_dec = CancelToken()

    def cancel_inside_annotate(*_a: Any, **_kw: Any) -> Any:
        raise Cancelled("decode")

    monkeypatch.setattr(renderer_mod, "annotate_evidence_frame", cancel_inside_annotate)
    out_dec = tmp_path / "ce_decode"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_dec / "r.html", video_paths=videos, cancel_token=tok_dec)
    assert not out_dec.exists() or list(out_dec.iterdir()) == []
    monkeypatch.undo()

    tok_wr = CancelToken()
    orig_render = exam_report_mod.render_exam_html
    monkeypatch.setattr(
        exam_report_mod,
        "render_exam_html",
        lambda *a, **kw: (orig_render(*a, **kw), tok_wr.cancel("write"))[0],
    )
    out_wr = tmp_path / "ce_write"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_wr / "r.html", video_paths=videos, cancel_token=tok_wr)
    assert list(out_wr.iterdir()) == []
    assert list(out_wr.glob("*.tmp")) == []

    # 3) 历史扫描后台线程绝不调用 record_dir_provider（仅主线程调用）
    main_tid = threading.get_ident()
    provider_tids: list[int] = []
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as ((widgets_mod, hist_mod), tcl_error):
        headless_tk.patch_widgets(
            widgets_mod,
            hist_mod,
            tcl_error=tcl_error,
            ttk_overrides={"Treeview": lambda m=None, **kw: _HistoryTree(m, tcl_error=tcl_error)},
        )
        dlg = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            record_dir_provider=lambda: (provider_tids.append(threading.get_ident()), tmp_path)[1],
            list_sessions=lambda _d, _tok: [],
            inspect_session=lambda d, tok: inspect_exam_directory(d, cancel_token=tok),
        )
        assert dlg.wait_idle(3.0)
        dlg.refresh()
        assert dlg.wait_idle(3.0)
        assert provider_tids and all(tid == main_tid for tid in provider_tids)
        dlg.close()
