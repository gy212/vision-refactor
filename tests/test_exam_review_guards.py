# -*- coding: utf-8 -*-
"""PR #158 审查修复回归测试：跨模式路径守卫、共享双槽加载器异常存活、重试刷新与 UI 联动。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from apps.tk.controllers.exam_async import (
    ExamHtmlExportCoordinator,
    ExamHtmlExportState,
    inspect_exam_directory,
)
from apps.tk.controllers.exam_history_async import ExamHistoryLoader, InspectDirOutcome
from apps.tk.controllers.exam_host import ExamHostAdapter
from apps.tk.controllers.exam_review import ExamReviewController, default_row_html_filename
from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
from apps.tk.controllers.practice_history import (
    HistoryListRequest,
    PracticeExportCoordinator,
    PracticeHistoryLoader,
)
from core.foundation import (
    DEFAULT_EXPORT_TARGET_GUARD,
    ExportTargetGuard,
    TaskGroup,
)
from core.reporting import practice_report_renderers
from core.services import HistoryStore
from core.workflows import ExamCandidate, ExamResultRow, WorkflowPorts, run_exam_batch_html_export
from tests.practice_ownership_harness import neutral_result
from tests.test_exam_async_ui import _MainPump, _ReviewHostStub, _seed_book, _wait_until, _ws_stack
from tests.test_exam_history_wiring import _HistoryTree
from tests.test_exam_html_export_async import _make_rich_row
from tests.test_exam_result_panel import _exam_check, _exam_model, _stateful_panel_modules


def test_p0_1_cross_mode_export_target_guard_shared(tmp_path: Path) -> None:
    """ExamHostAdapter 默认绑定 L0 DEFAULT_EXPORT_TARGET_GUARD，练考跨模式双向互斥。"""
    noop = lambda *_a, **_k: None  # noqa: E731
    host = ExamHostAdapter(
        None,
        workflows=SimpleNamespace(),  # type: ignore[arg-type]
        scorebooks=SimpleNamespace(),  # type: ignore[arg-type]
        modes=SimpleNamespace(),  # type: ignore[arg-type]
        controls=SimpleNamespace(),  # type: ignore[arg-type]
        flags=SimpleNamespace(closing=False),  # type: ignore[arg-type]
        post=noop,
        session_active=lambda: False,
    )
    assert host.export_targets is DEFAULT_EXPORT_TARGET_GUARD

    isolated = ExportTargetGuard()
    host_iso = ExamHostAdapter(
        None,
        workflows=SimpleNamespace(),  # type: ignore[arg-type]
        scorebooks=SimpleNamespace(),  # type: ignore[arg-type]
        modes=SimpleNamespace(),  # type: ignore[arg-type]
        controls=SimpleNamespace(),  # type: ignore[arg-type]
        flags=SimpleNamespace(closing=False),  # type: ignore[arg-type]
        post=noop,
        session_active=lambda: False,
        export_targets=isolated,
    )
    assert host_iso.export_targets is isolated

    store = HistoryStore(tmp_path / "hist", renderers=practice_report_renderers())
    src = tmp_path / "front.mp4"
    src.write_bytes(b"video")
    saved = store.add(
        {"studentId": "001", "studentName": "甲", "action": "stance", "stance": "left"},
        src,
        None,
        analyzer=lambda *_a, **_k: neutral_result("跨模式碰撞测试"),
    )
    shared_dir = tmp_path / "shared_export"
    shared_dir.mkdir()
    shared_file = shared_dir / "report.html"

    # 1) 考试持有目录租约 -> 练习写该目录下文件被拦截
    dir_lease = DEFAULT_EXPORT_TARGET_GUARD.try_acquire(shared_dir, is_dir=True)
    assert dir_lease is not None
    try:
        with pytest.raises(ValueError):
            store.export(saved["id"], shared_file)
    finally:
        DEFAULT_EXPORT_TARGET_GUARD.release(dir_lease)

    # 2) 练习持有文件租约 -> 考试批量目录导出被拦截
    file_lease = DEFAULT_EXPORT_TARGET_GUARD.try_acquire(shared_file, is_dir=False)
    assert file_lease is not None
    row = _make_rich_row(tmp_path, order=1, sid="S01", name="甲")
    book = _seed_book(tmp_path, [row])
    try:
        with pytest.raises(ValueError):
            run_exam_batch_html_export(book, shared_dir)
    finally:
        DEFAULT_EXPORT_TARGET_GUARD.release(file_lease)

    # 3) 协调器预占租约后通过 parent_lease 透传给 L5，自身不自撞且仍阻挡并发导出
    pump = _MainPump()
    rhost = _ReviewHostStub(book, book.run_dir or tmp_path, shared_dir)
    review = ExamReviewController(rhost, post=pump.post, tasks=TaskGroup("shared-guard-ok"))
    assert review.export_batch_html() is True
    assert review.wait_export_idle(5.0) and pump.drain()
    assert (shared_dir / "001_S01_甲.html").is_file()
    review.close()
    # 4) 多层嵌套 parent_lease 祖先链豁免，且非法/非祖先租约仍严格拦截
    nest_guard = ExportTargetGuard()
    top = tmp_path / "nest_top"
    sub = top / "sub"
    l1 = nest_guard.try_acquire(top, is_dir=True)
    assert l1 is not None
    l2 = nest_guard.try_acquire(sub, is_dir=True, parent_lease=l1)
    assert l2 is not None
    l3 = nest_guard.try_acquire(sub / "a.html", is_dir=False, parent_lease=l2)
    assert l3 is not None
    assert nest_guard.try_acquire(sub / "a.html", is_dir=False, parent_lease=9999) is None
    assert nest_guard.try_acquire(sub / "a.html", is_dir=False, parent_lease=l1) is None
    nest_guard.release(l3)
    nest_guard.release(l2)
    nest_guard.release(l1)


def test_p0_2_shared_loader_post_exception_keeps_queue_and_finishes(tmp_path: Path) -> None:
    """post() 抛异常时工作线程继续消费排队副槽作业，wait_idle 不挂起且加载态复位。"""
    tasks = TaskGroup("post-exc-io")
    list_entered, list_release = threading.Event(), threading.Event()
    insp_ran = threading.Event()

    def raising_post(_cb: Any) -> bool:
        raise RuntimeError("post TclError")

    loader = ExamHistoryLoader(
        post=raising_post,
        tasks=tasks,
        owner="exam-post-exc",
        list_sessions=lambda _d, _tok: (list_entered.set(), list_release.wait(5.0), ["a"])[-1],
        inspect_session=lambda d, _tok: (insp_ran.set(), InspectDirOutcome(d, "ok", False))[-1],
        on_list_loaded=lambda _d, _items: None,
        on_list_error=lambda _d, _exc: None,
        on_inspect_loaded=lambda _out: None,
        on_inspect_error=lambda _d, _exc: None,
    )
    loader.request_list(tmp_path / "list_dir")
    assert list_entered.wait(5.0)
    loader.request_inspect(tmp_path / "insp_dir")
    list_release.set()
    assert loader.wait_idle(2.0) is True
    assert insp_ran.is_set()
    assert loader.loading_list is False and loader.loading_inspect is False
    loader.close()

    # 练习侧 PracticeHistoryLoader 与 PracticeExportCoordinator 同样受 post 异常保护
    p_insp_ran = threading.Event()
    p_list_entered, p_list_release = threading.Event(), threading.Event()

    class _FakeStore:
        def list(self, _sid: str) -> list[dict[str, Any]]:
            p_list_entered.set()
            p_list_release.wait(5.0)
            return []

        def get(self, _rid: str) -> dict[str, Any]:
            p_insp_ran.set()
            return {"id": "r1"}

        def export(self, _rid: str, dest: Path, **_kw: Any) -> Path:
            return dest

    ploader = PracticeHistoryLoader(
        post=raising_post,
        tasks=tasks,
        owner="practice-post-exc",
        history_provider=_FakeStore,
        on_list_loaded=lambda _r, _v: None,
        on_list_error=lambda _r, _e: None,
        on_record_loaded=lambda _rid, _v: None,
        on_record_error=lambda _rid, _e: None,
    )
    ploader.request_list(HistoryListRequest("S1", None, None, None))
    assert p_list_entered.wait(5.0)
    ploader.request_record("r1")
    p_list_release.set()
    assert ploader.wait_idle(2.0) is True
    assert p_insp_ran.is_set()
    assert ploader.loading_list is False and ploader.loading_detail_id is None
    ploader.close()

    pexp = PracticeExportCoordinator(
        post=raising_post,
        tasks=tasks,
        history_provider=_FakeStore,
        current_student_id=lambda: "S1",
        is_analysis_busy=lambda: False,
        on_busy_changed=lambda _b: None,
        on_succeeded=lambda _r: None,
        on_failed=lambda _f: None,
    )
    assert pexp.start_export({"id": "r1", "revision": 1}, tmp_path / "x.html") is True
    assert pexp.wait_idle(2.0) is True
    assert pexp.exporting is False
    pexp.close()


def test_p1_1_retry_refreshes_after_review_and_retest_and_keeps_untouched_subset(
    tmp_path: Path,
) -> None:
    """复核改判/重考后重试导出最新分数、保留重号 _2.html 且部分子集重试不丢未重试项。"""
    r1 = _make_rich_row(tmp_path, order=1, sid="2026/001", name="张三")
    r2 = _make_rich_row(tmp_path, order=1, sid="2026_001", name="张三")
    r1_orig_score = r1.combined_percent
    book = _seed_book(tmp_path, [r1, r2])
    out_dir = tmp_path / "retry_refresh"
    b1 = out_dir / "001_2026_001_张三.html"
    b2 = out_dir / "001_2026_001_张三_2.html"
    b1.mkdir(parents=True)
    b2.mkdir(parents=True)

    pump = _MainPump()
    host = _ReviewHostStub(book, book.run_dir or tmp_path, out_dir)
    review = ExamReviewController(
        host, post=pump.post, tasks=TaskGroup("retry-refresh"), target_guard=ExportTargetGuard()
    )
    assert review.export_batch_html() is True and review.wait_export_idle(5.0)
    pump.drain()
    assert review.export_state().retry_count == 2

    # 复核改判 r1 并将 r2 保持失败占位，仅重试 r1 子集
    updated = book.apply_review_override(
        0, "front_straight", "front_straight:start:front:elbow", "pass", "复核撤销"
    )
    assert updated.combined_percent != r1_orig_score
    b1.rmdir()
    assert review.retry_failed_batch_html(row_ids=[r1.row_id]) is True
    assert review.wait_export_idle(5.0) and pump.drain()
    assert b1.is_file()
    r1_html = b1.read_text(encoding="utf-8")
    assert f"{updated.combined_percent}" in r1_html
    assert review.export_state().retry_count == 1

    # 对 r2 追加重考并经 update_row 完成评分（触发真实 superseded 流转），保持 _2.html 不漂移
    retest = book.append_retest(r2.candidate)
    fresh_r2 = _make_rich_row(tmp_path, order=1, sid="2026_001", name="张三")
    book.update_row(
        retest,
        status="completed",
        combined_percent=99,
        combined_score=99.0,
        exam_scoring={**fresh_r2.exam_scoring, "combined_percent": 99, "combined_score": 99.0},
    )
    assert retest.is_scoring_row is True and r2.status == "superseded"
    b2.rmdir()
    assert review.retry_failed_batch_html() is True
    assert review.wait_export_idle(5.0) and pump.drain()
    assert b2.is_file()
    assert "99" in b2.read_text(encoding="utf-8")
    assert review.export_state().retry_count == 0
    review.close()


def test_p1_2_terminal_order_modal_exception_prespawn_cancel_and_post_faults(
    headless_tk: Any, tmp_path: Path
) -> None:
    """终态先复位状态与按钮再弹模态框；模态/post/on_state_changed 异常与 spawn 前取消安全。"""
    with _ws_stack(headless_tk) as (mods, root):
        panel = mods[4].ExamWorkspacePanel(root)
        r1 = _make_rich_row(tmp_path, order=1, sid="S01", name="甲")
        book = _seed_book(tmp_path, [r1])
        out_dir = tmp_path / "order_out"
        panel.set_rows(book.rows, has_scorebook=True)
        panel.set_phase("completed", has_scorebook=True)
        pump = _MainPump()
        host = _ReviewHostStub(book, book.run_dir or tmp_path, out_dir)
        observed: list[tuple[Any, ...]] = []
        review = ExamReviewController(
            host,
            post=pump.post,
            tasks=TaskGroup("order-io"),
            target_guard=ExportTargetGuard(),
            on_export_state_changed=panel.set_html_export_state,
        )

        def check_on_info(_title: str, _text: str) -> None:
            observed.append(
                (
                    review.exporting,
                    str(panel.run.buttons["export_batch_html"].cget("state")),
                    str(panel.run.buttons["cancel_html_export"].cget("state")),
                    str(panel.run.buttons["retry_failed_html"].cget("state")),
                    host.statuses[-1] if host.statuses else "",
                )
            )
            raise RuntimeError("modal crash")

        host.info = check_on_info
        assert review.export_batch_html() is True and review.wait_export_idle(5.0)
        with pytest.raises(RuntimeError, match="modal crash"):
            pump.drain()
        assert observed and observed[0][:4] == (False, "normal", "disabled", "disabled")
        assert "已批量导出" in observed[0][4]
        assert review.exporting is False

        # 部分失败终态模态框出现瞬间：retry_failed_html 已提前就绪为 normal，cancel 已禁用
        fail_out = tmp_path / "order_partial_fail"
        (fail_out / "001_S01_甲.html").mkdir(parents=True)
        host_fail = _ReviewHostStub(book, book.run_dir or tmp_path, fail_out)
        fail_observed: list[tuple[Any, ...]] = []
        review_fail = ExamReviewController(
            host_fail,
            post=pump.post,
            tasks=TaskGroup("order-fail-io"),
            target_guard=ExportTargetGuard(),
            on_export_state_changed=panel.set_html_export_state,
        )
        host_fail.error = lambda _t, _m: fail_observed.append(
            (
                review_fail.exporting,
                str(panel.run.buttons["export_batch_html"].cget("state")),
                str(panel.run.buttons["cancel_html_export"].cget("state")),
                str(panel.run.buttons["retry_failed_html"].cget("state")),
                host_fail.statuses[-1] if host_fail.statuses else "",
            )
        )
        assert review_fail.export_batch_html() is True and review_fail.wait_export_idle(5.0)
        pump.drain()
        assert fail_observed and fail_observed[0][:4] == (False, "normal", "disabled", "normal")
        assert "失败 1" in fail_observed[0][4]
        review_fail.close()
        review.close()

    # spawn 前并发 cancel_active() 不落盘且零悬空句柄；瞬时同步完成不留悬空句柄
    r1 = _make_rich_row(tmp_path, order=1, sid="S02", name="乙")
    book2 = _seed_book(tmp_path, [r1], run_id="prespawn_book")
    snap = book2.snapshot_html_export()
    guard = ExportTargetGuard()
    tasks = TaskGroup("prespawn-io")
    events: list[tuple[Any, ...]] = []
    coord_box: list[ExamHtmlExportCoordinator] = []
    cancel_once = [True]

    def on_state() -> None:
        c = coord_box[0]
        if cancel_once[0] and c.exporting:
            cancel_once[0] = False
            events.append(("cancel_active", c.cancel_active("user_cancel")))

    coord = ExamHtmlExportCoordinator(
        post=lambda cb: cb(),
        tasks=tasks,
        owner="prespawn",
        target_guard=guard,
        on_state_changed=on_state,
        on_batch_progress=lambda _p: None,
        on_batch_done=lambda out, _c: events.append(
            ("done", bool(out.result and out.result.cancelled))
        ),
        on_single_done=lambda _out, _c: None,
    )
    coord_box.append(coord)
    ps_dir = tmp_path / "prespawn_out"
    assert coord.start_batch(snap, ps_dir, context=None)[0] is True
    assert coord.wait_idle(5.0) is True
    assert ("cancel_active", True) in events and ("done", True) in events
    assert not ps_dir.exists()
    assert coord.exporting is False and coord.cancel_active() is False
    # 再次启动验证无悬空句柄、租约已释放
    assert coord.start_batch(snap, ps_dir, context=None)[0] is True
    assert coord.wait_idle(5.0) is True
    assert (ps_dir / "001_S02_乙.html").is_file()
    coord.close()

    # _on_state_changed 抛异常与终态 post 抛异常均释放租约并复位 exporting
    def boom_state() -> None:
        raise RuntimeError("state boom")

    c_boom = ExamHtmlExportCoordinator(
        post=lambda _cb: (_ for _ in ()).throw(RuntimeError("post boom")),
        tasks=tasks,
        owner="boom-owner",
        target_guard=guard,
        on_state_changed=boom_state,
        on_batch_progress=lambda _p: None,
        on_batch_done=lambda _o, _c: None,
        on_single_done=lambda _o, _c: None,
    )
    b_dir = tmp_path / "boom_out"
    with pytest.raises(RuntimeError, match="state boom"):
        c_boom.start_batch(snap, b_dir, context=None)
    assert c_boom.exporting is False
    lease = guard.try_acquire(b_dir, is_dir=True)
    assert lease is not None
    guard.release(lease)
    c_boom.close()

    c_post_err = ExamHtmlExportCoordinator(
        post=lambda _cb: (_ for _ in ()).throw(RuntimeError("post boom")),
        tasks=tasks,
        owner="post-boom",
        target_guard=guard,
        on_state_changed=lambda: None,
        on_batch_progress=lambda _p: None,
        on_batch_done=lambda _o, _c: None,
        on_single_done=lambda _o, _c: None,
    )
    assert c_post_err.start_batch(snap, b_dir, context=None)[0] is True
    assert c_post_err.wait_idle(5.0) is True
    assert c_post_err.exporting is False
    lease2 = guard.try_acquire(b_dir, is_dir=True)
    assert lease2 is not None
    guard.release(lease2)
    c_post_err.close()


def test_p1_3_history_dialog_double_click_guard_explicit_post_and_spawn_recovery(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """加载期拦截双击/open_review/resume_selected；缺失 post 拒构；spawn 失败与子控件 Destroy 安全。"""
    with pytest.raises(ValueError, match="post"):
        ExamReviewController(SimpleNamespace())  # type: ignore[arg-type]

    with _ws_stack(headless_tk) as (mods, root):
        hist_mod = mods[3]
        with pytest.raises(ValueError, match="post"):
            hist_mod.ExamHistoryDialog(root, sessions=())

        errors: list[str] = []
        monkeypatch.setattr(hist_mod.messagebox, "showerror", lambda _t, m, **_k: errors.append(m))
        pump = _MainPump()
        gate_on = [False]
        gate_insp = [False]
        entered, release = threading.Event(), threading.Event()
        insp_ent, insp_rel = threading.Event(), threading.Event()
        opened: list[Path] = []
        resumed: list[Path] = []
        old_dir = tmp_path / "exam_old"
        entry = {
            "run_dir": str(old_dir),
            "run_id": "exam_old",
            "scoring_mode": "rules_only",
            "completed_count": 1,
            "total_count": 2,
            "phase": "aborted",
            "can_resume": True,
        }

        def list_fn(_d: Path | None, _tok: Any) -> list[Any]:
            if gate_on[0]:
                entered.set()
                release.wait(5.0)
            return [entry]

        def insp_fn(d: Path, tok: Any) -> InspectDirOutcome:
            if gate_insp[0]:
                insp_ent.set()
                insp_rel.wait(5.0)
                return InspectDirOutcome(d, entry, False)
            return inspect_exam_directory(d, cancel_token=tok)

        destroyed_hooks: list[Callable[..., Any]] = []
        orig_toplevel = hist_mod.Toplevel

        def tracked_toplevel(parent: Any) -> Any:
            win = orig_toplevel(parent)
            orig_bind = win.bind

            def bind(seq: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
                if seq == "<Destroy>":
                    destroyed_hooks.append(fn)
                return orig_bind(seq, fn, *args, **kwargs)

            win.bind = bind
            return win

        tree_bindings: dict[str, Callable[..., Any]] = {}
        orig_tree = hist_mod.ttk.Treeview

        def tracked_tree(master: Any = None, **kw: Any) -> Any:
            tree = orig_tree(master, **kw)
            orig_tbind = tree.bind

            def tbind(seq: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
                tree_bindings[seq] = fn
                return orig_tbind(seq, fn, *args, **kwargs)

            tree.bind = tbind
            return tree

        monkeypatch.setattr(hist_mod, "Toplevel", tracked_toplevel)
        monkeypatch.setattr(hist_mod.ttk, "Treeview", tracked_tree)
        dlg = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=TaskGroup("dlg-guard"),
            record_dir=tmp_path,
            list_sessions=list_fn,
            inspect_session=insp_fn,
            on_open_review=opened.append,
            on_resume=resumed.append,
        )
        assert _wait_until(lambda: dlg.selected_entry() is not None, pump) and dlg.wait_idle(3.0)

        # 子控件 <Destroy> 不得误关 loader（通过真实注册的 <Destroy> 回调触发）
        assert destroyed_hooks
        child_evt = SimpleNamespace(widget=dlg.tree)
        for hook in destroyed_hooks:
            hook(child_evt)

        gate_on[0] = True
        dlg.refresh(tmp_path)
        assert entered.wait(5.0)
        assert str(dlg.review_btn.cget("state")) == "disabled"
        # 触发双击、open_review、resume_selected 均须被拦截
        tree_bindings["<Double-1>"](None)
        dlg.open_review()
        dlg.resume_selected()
        assert dlg.is_open() is True and opened == [] and resumed == []
        release.set()
        assert _wait_until(lambda: str(dlg.review_btn.cget("state")) == "normal", pump)
        assert dlg.wait_idle(3.0)

        # loading_inspect 态同样拦截双击、open_review、resume_selected
        gate_on[0] = False
        gate_insp[0] = True
        assert dlg.browse_directory(old_dir) is True
        assert insp_ent.wait(5.0)
        assert str(dlg.review_btn.cget("state")) == "disabled"
        tree_bindings["<Double-1>"](None)
        dlg.open_review()
        dlg.resume_selected()
        assert dlg.is_open() is True and opened == [] and resumed == []
        insp_rel.set()
        assert _wait_until(lambda: str(dlg.review_btn.cget("state")) == "normal", pump)
        assert dlg.wait_idle(3.0)

        # tasks.spawn 抛异常时 refresh/browse_directory 恢复 UI 不卡「正在…」
        class _FailTasks(TaskGroup):
            def spawn(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("spawn fail")

        dlg2 = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=_FailTasks("fail-spawn"),
            record_dir=tmp_path,
            list_sessions=lambda _d, _tok: [],
        )
        assert errors and "正在" not in dlg2.info_var.get()
        errors.clear()
        assert dlg2.browse_directory(old_dir) is False
        assert errors and "正在" not in dlg2.info_var.get()
        dlg.close()
        dlg2.close()


def test_p1_3_history_dialog_bidirectional_interleave(headless_tk: Any, tmp_path: Path) -> None:
    """双向交错：list 中提交有效 inspect 不取消 list；inspect 中触发 list 取消旧 inspect。"""
    from core.workflows import list_exam_sessions
    from tests.test_exam_async_ui import _write_session_dir

    valid_rec = tmp_path / "rec_valid"
    _write_session_dir(valid_rec, "exam_valid")
    list_rec = tmp_path / "rec_list"
    _write_session_dir(list_rec, "exam_listed")
    with _ws_stack(headless_tk) as (mods, root):
        hist_mod = mods[3]
        pump = _MainPump()
        tasks = TaskGroup("bi-interleave-io")
        l_ent, l_rel = threading.Event(), threading.Event()
        i_ent, i_rel = threading.Event(), threading.Event()
        l_toks: list[Any] = []
        i_toks: list[Any] = []
        phase = [0]

        def bi_list(d: Path | None, tok: Any) -> list[Any]:
            l_toks.append(tok)
            if phase[0] == 0:
                l_ent.set()
                l_rel.wait(timeout=5.0)
            tok.raise_if_cancelled()
            return list_exam_sessions(d, cancel_token=tok) if d else []

        def bi_insp(d: Path, tok: Any) -> InspectDirOutcome:
            i_toks.append(tok)
            i_ent.set()
            if phase[0] == 1:
                i_rel.wait(timeout=5.0)
                tok.raise_if_cancelled()
            return inspect_exam_directory(d, cancel_token=tok)

        dlg = hist_mod.ExamHistoryDialog(
            root,
            post=pump.post,
            tasks=tasks,
            owner="hist-owner-bi",
            record_dir=list_rec,
            list_sessions=bi_list,
            inspect_session=bi_insp,
        )
        # 方向 1：list 进行中提交有效 inspect -> 不取消 list，随后交付有效 inspect 条目
        assert l_ent.wait(timeout=5.0)
        assert dlg.browse_directory(valid_rec / "exam_valid") is True
        assert l_toks[0].cancelled is False
        l_rel.set()
        assert _wait_until(
            lambda: (e := dlg.selected_entry()) is not None and e.run_id == "valid", pump
        )
        assert dlg.wait_idle(5.0)

        # 方向 2：inspect 进行中触发 list -> 取消旧 inspect，新 list 正常完成
        phase[0] = 1
        i_ent.clear()
        assert dlg.browse_directory(valid_rec / "exam_valid") is True
        assert i_ent.wait(timeout=5.0)
        dlg.refresh(list_rec)
        assert i_toks[-1].cancelled is True
        i_rel.set()
        assert _wait_until(
            lambda: (e := dlg.selected_entry()) is not None and e.run_id == "listed", pump
        )
        assert dlg.wait_idle(5.0)
        dlg.close()


def test_p1_4_single_default_filename_matches_l5_sanitization(tmp_path: Path) -> None:
    """含特殊字符学号/姓名的单人默认文件名与 L5 快照消毒规则完全一致。"""
    row = _make_rich_row(tmp_path, order=1, sid="2026/001", name="张:三")
    book = _seed_book(tmp_path, [row])
    assert default_row_html_filename(row) == "001_2026_001_张_三.html"
    assert default_row_html_filename(row) == book.snapshot_html_export().items[0].filename


def test_p1_5_and_p2_detail_export_btn_sync_destroy_finally_and_run_retry_guard(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """详情页顶栏导出按钮随导出态同步（含重绘）；destroy 异常仍关导出；retry 叠加 base_states。"""
    mod_names = (
        "apps.tk.views.practice_result.exam_view_types",
        "apps.tk.views.practice_result.style",
        "apps.tk.views.practice_result.header",
        "apps.tk.views.practice_result.overview",
        "apps.tk.views.practice_result.action_tabs",
        "apps.tk.views.practice_result.phase_bar",
        "apps.tk.views.practice_result.check_list",
        "apps.tk.views.practice_result.evidence_view",
        "apps.tk.views.practice_result.review_box",
        "apps.tk.views.practice_result.diagnostics",
        "apps.tk.views.practice_result.action_bar",
        "apps.tk.views.practice_result.panel",
    )
    with _stateful_panel_modules(monkeypatch, *mod_names) as (mods, root):
        panel = mods[-1].FeedbackResultPanel(root, on_switch_to_preview=lambda: None)
        check = _exam_check(
            "stance:start:front:elbow",
            action="stance",
            action_label="实战式",
            phase="start",
            phase_label="开始实战式",
            status="pass",
            deduction=5.0,
            applied=0.0,
        )
        model = _exam_model([check])

        def find_btn(widget: Any, label: str) -> Any:
            for child in widget.winfo_children():
                if child.cget("text") == label:
                    return child
                found = find_btn(child, label)
                if found is not None:
                    return found
            return None

        panel.set_exam_export_enabled(False)
        panel.set_exam_result(model, on_export_html=lambda: None, on_back=lambda: None)
        exp_btn = find_btn(panel, "导出 HTML 报告")
        assert exp_btn is not None and str(exp_btn.cget("state")) == "disabled"
        # 导出中重绘详情页仍保持禁用
        panel.set_exam_result(model, on_export_html=lambda: None, on_back=lambda: None)
        exp_btn_redrawn = find_btn(panel, "导出 HTML 报告")
        assert exp_btn_redrawn is not None and str(exp_btn_redrawn.cget("state")) == "disabled"
        panel.set_exam_export_enabled(True)
        assert str(exp_btn_redrawn.cget("state")) == "normal"

        # 导出中 destroy（含 close_dialogs 异常）-> clear -> 重建控制器打开详情页须复位为 normal
        with _ws_stack(headless_tk) as (ws_mods, ws_root):
            ws_panel = ws_mods[4].ExamWorkspacePanel(ws_root)
            ws_panel.run.apply_html_export_state(
                ExamHtmlExportState(retry_count=2, retry_is_resume=False),
                base_states={"export_batch_html": False, "export_html": False},
            )
            assert str(ws_panel.run.buttons["retry_failed_html"].cget("state")) == "disabled"

            enabled_log: list[bool] = []
            noop = lambda *_a, **_k: None  # noqa: E731

            def sync_export(en: bool) -> None:
                enabled_log.append(en)
                panel.set_exam_export_enabled(en)

            fake_host = SimpleNamespace(
                post=lambda cb: cb(),
                flags=SimpleNamespace(closing=False),
                io_tasks=TaskGroup("ws-sync-io"),
                export_targets=ExportTargetGuard(),
                controls=SimpleNamespace(
                    set_roi=noop, set_occupancy=noop, roi=lambda: (0, 0, 1, 1)
                ),
                workflows=SimpleNamespace(activate=noop, deactivate=noop),
                recording=SimpleNamespace(set_exam_mode=noop, set_exam_config=noop),
                exam_record_dir=lambda: tmp_path,
                exam_scorebooks=SimpleNamespace(detach=lambda _b: True),
                set_exam_mode=noop,
                lock_manual_record=noop,
                set_preview_roi=noop,
                set_exam_export_enabled=sync_export,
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
            announcer = SimpleNamespace(say=noop, stop=noop, close=noop)
            ctrl1 = ExamWorkspaceController(fake_host, ws_panel, restore=False, announcer=announcer)
            enabled_log.clear()
            ctrl1.set_html_export_state(ExamHtmlExportState(exporting=True))
            # 导出中重绘详情页仍保持禁用
            panel.set_exam_result(model, on_export_html=lambda: None, on_back=lambda: None)
            btn_mid = find_btn(panel, "导出 HTML 报告")
            assert btn_mid is not None and str(btn_mid.cget("state")) == "disabled"

            close_called: list[bool] = []
            orig_close = ctrl1.review.close
            ctrl1.review.close = lambda: (close_called.append(True), orig_close())[1]
            orig_close_dialogs = ws_panel.close_dialogs
            ws_panel.close_dialogs = lambda: (_ for _ in ()).throw(RuntimeError("tk destroyed"))
            with pytest.raises(RuntimeError, match="tk destroyed"):
                ctrl1.destroy()
            assert close_called == [True]
            assert enabled_log == [False, True]
            ws_panel.close_dialogs = orig_close_dialogs

            panel.clear()
            panel.set_exam_result(model, on_export_html=lambda: None, on_back=lambda: None)
            btn_after_exit = find_btn(panel, "导出 HTML 报告")
            assert btn_after_exit is not None and str(btn_after_exit.cget("state")) == "normal"

            # 即使宿主残留禁用态，重建控制器 _load_initial_state 亦须主动复位为 normal
            panel.set_exam_export_enabled(False)
            enabled_log.clear()
            ctrl2 = ExamWorkspaceController(fake_host, ws_panel, restore=False, announcer=announcer)
            assert enabled_log == [True]
            panel.set_exam_result(model, on_export_html=lambda: None, on_back=lambda: None)
            btn_s2 = find_btn(panel, "导出 HTML 报告")
            assert btn_s2 is not None and str(btn_s2.cget("state")) == "normal"
            ctrl2.destroy()
