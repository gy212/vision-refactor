# -*- coding: utf-8 -*-
"""练习历史异步枚举、双代次隔离、三入口导出编排与真实 Tk 心跳/关窗回归测试。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from apps.tk.controllers.practice_history import (
    HistoryListRequest,
    PracticeExportCoordinator,
    PracticeHistoryLoader,
)
from core.evaluation import ACTIONS, STANCES
from core.foundation import CancelToken, Cancelled
from core.reporting import practice_report_renderers
from core.services import HistoryStore
from tests.practice_ownership_harness import (
    CAND_ID,
    PracticeHarness,
    StatefulText,
    StatefulTreeview,
    TracingStringVar,
    neutral_result,
)
from tests.tk_headless_doubles import (
    FakeWidget,
    HeadlessTclError,
    isolated_fake_tk_views,
    make_fake_tk,
)

WAIT_S = 5.0


class ProtocolToplevel(FakeWidget):
    """记录 ``protocol`` 与 ``<Destroy>`` 绑定，支持模拟 ``WM_DELETE_WINDOW`` 关窗。"""

    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.protocols: dict[str, Callable[[], Any]] = {}
        self.bindings: dict[str, list[Callable[..., Any]]] = {}

    def protocol(self, name: str, func: Callable[[], Any] | None = None) -> Any:
        if func is not None:
            self.protocols[name] = func
        return self.protocols.get(name)

    def bind(self, sequence: str, func: Callable[..., Any], *_args: Any) -> str:
        self.bindings.setdefault(sequence, []).append(func)
        return f"bind-{sequence}-{len(self.bindings[sequence])}"

    def trigger_protocol(self, name: str) -> None:
        self.protocols[name]()

    def destroy(self) -> None:
        was_alive = self.alive
        super().destroy()
        if was_alive:
            event = type("DestroyEvent", (), {"widget": self})()
            for cb in list(self.bindings.get("<Destroy>", ())):
                cb(event)


@contextmanager
def build_protocol_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """构建支持 ``WM_DELETE_WINDOW`` 回调触发的无头练习测试台。"""
    fake_tk = make_fake_tk(HeadlessTclError, ttk_overrides={"Treeview": StatefulTreeview})
    fake_tk.StringVar = TracingStringVar
    fake_tk.Text = StatefulText
    fake_tk.Toplevel = ProtocolToplevel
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
            yield h, controls_mod, history_mod
        finally:
            h.controls.close()
            h.assert_no_leaked_threads()


def _gate() -> tuple[threading.Event, threading.Event]:
    return threading.Event(), threading.Event()


def _spy_box(mp: pytest.MonkeyPatch, kind: str, *mods: Any) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []
    for mod in mods:
        mp.setattr(mod.messagebox, kind, lambda *a, **_k: calls.append(a))
    return calls


def _set_dialog(mp: pytest.MonkeyPatch, controls_mod: Any, target: Path) -> None:
    mp.setattr(controls_mod.filedialog, "asksaveasfilename", lambda **_k: str(target))


def _seed_real_tk(tmp_path: Path, mp: pytest.MonkeyPatch, controls: Any, out: Path) -> Any:
    store = HistoryStore(tmp_path / "history", renderers=practice_report_renderers())
    src = tmp_path / "front.mp4"
    src.write_bytes(b"tk-sample")
    saved = store.add(
        {"studentId": "001", "studentName": "学员甲", "action": "stance", "stance": "left"},
        src,
        None,
        analyzer=lambda *_a, **_k: neutral_result("真 Tk 样例"),
    )
    controls.analysis.store = store
    controls.student_id.set("001")
    controls.student_name.set("学员甲")
    controls.action.set(ACTIONS["stance"])
    controls.stance.set(STANCES["left"])
    controls.set_current(saved)
    from apps.tk.views import practice_controls as controls_mod

    _set_dialog(mp, controls_mod, out)
    _spy_box(mp, "showinfo", controls_mod)
    _spy_box(mp, "showerror", controls_mod)
    return store


def _real_tk_window(tk: Any) -> Any:
    try:
        win = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display is unavailable: {exc}")
    win.withdraw()
    return win


def _pump_ticks(win: Any, ticks: list[float], minimum: int) -> None:
    deadline = time.monotonic() + WAIT_S
    while len(ticks) < minimum and time.monotonic() < deadline:
        win.update()
    assert len(ticks) >= minimum, f"Tk 心跳未达到 {minimum} 次（实际 {len(ticks)}）"


def _join_new_threads(baseline: set[threading.Thread], timeout: float = WAIT_S) -> list[str]:
    deadline = time.monotonic() + max(0.0, timeout)
    spawned = [t for t in threading.enumerate() if t not in baseline]
    for t in spawned:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    return [t.name for t in spawned if t.is_alive()]


def test_history_refresh_coalesces_drops_stale_list_errors_and_silent_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """历史窗连续快速刷新仅执行首尾请求，丢弃迟到结果/异常并隔离静默切学号。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        assert isinstance(HistoryListRequest("001", None, None, None), HistoryListRequest)
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        old_rec = h.add_stored_record("001", "学员甲", "旧快照", tag="r_old")
        new_rec = h.add_stored_record("001", "学员甲", "新快照", tag="r_new")
        orig_list, calls, mode = h.store.list, [], ["block_first"]
        entered, release = _gate()

        def controlled_list(sid: str) -> list[dict[str, Any]]:
            calls.append(sid)
            if len(calls) == 1 and mode[0] in ("block_first", "error_first"):
                entered.set()
                assert release.wait(timeout=WAIT_S)
                if mode[0] == "error_first":
                    raise OSError("迟到列表异常")
                return [old_rec]
            if mode[0] in ("silent_block", "silent_error"):
                entered.set()
                assert release.wait(timeout=WAIT_S)
                if mode[0] == "silent_error":
                    raise OSError("旧学号迟到异常")
                return [old_rec]
            return orig_list(sid)

        monkeypatch.setattr(h.store, "list", controlled_list)
        try:
            h.controls.open_history()
            hist = h.controls.history_window
            assert isinstance(hist, history_mod.HistoryWindow)
            assert entered.wait(timeout=WAIT_S)
            hist.refresh()
            hist.refresh()
            release.set()
            h.drain_history()
            assert len(calls) == 2
            assert set(hist.history_tree.get_children()) == {new_rec["id"], old_rec["id"]}

            calls.clear()
            entered.clear()
            release.clear()
            mode[0] = "error_first"
            hist.refresh()
            assert entered.wait(timeout=WAIT_S)
            hist.refresh()
            release.set()
            h.drain_history()
            assert len(calls) == 2 and errors == []
            assert set(hist.history_tree.get_children()) == {new_rec["id"], old_rec["id"]}

            for switch_mode in ("silent_block", "silent_error"):
                calls.clear()
                entered.clear()
                release.clear()
                mode[0] = switch_mode
                hist.history_title.configure(text="等待切换")
                h.controls.student_id.set_silent("001")
                hist.refresh()
                assert entered.wait(timeout=WAIT_S)
                h.controls.student_id.set_silent("002")
                release.set()
                h.drain_history()
                assert errors == [] and "001" not in hist.history_title.cget("text")
            hist.destroy()
            assert hist.wait_idle(WAIT_S)
        finally:
            release.set()
            monkeypatch.setattr(h.store, "list", orig_list)


def test_history_wm_delete_and_reopen_isolates_owner_from_new_window_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """经 ``WM_DELETE_WINDOW`` 关闭历史窗并立刻重开，旧取消仅作用于本窗且不误伤主窗导出。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        assert PracticeHistoryLoader is not None and PracticeExportCoordinator is not None
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        infos = _spy_box(monkeypatch, "showinfo", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "记录一", tag="wm_r1")
        rec2 = h.add_stored_record("001", "学员甲", "记录二", tag="wm_r2")
        h.controls.set_current(rec1)
        out = tmp_path / "main_export.html"
        _set_dialog(monkeypatch, controls_mod, out)
        orig_list, orig_get, orig_export = h.store.list, h.store.get, h.store.export
        list_e, list_r = _gate()
        get_e, get_r = _gate()
        exp_e, exp_r = _gate()
        exp_tokens: list[CancelToken] = []
        gate_list, gate_get = [True], [False]

        def gated_list(sid: str) -> list[dict[str, Any]]:
            if gate_list[0]:
                gate_list[0] = False
                list_e.set()
                assert list_r.wait(timeout=WAIT_S)
                return [rec1]
            return orig_list(sid)

        def gated_get(rid: str) -> dict[str, Any]:
            if gate_get[0] and rid == rec2["id"]:
                gate_get[0] = False
                get_e.set()
                assert get_r.wait(timeout=WAIT_S)
            return orig_get(rid)

        def gated_export(rid: str, dest: Path, **kw: Any) -> Path:
            if kw.get("cancel_token") is not None:
                exp_tokens.append(kw["cancel_token"])
            exp_e.set()
            assert exp_r.wait(timeout=WAIT_S)
            return orig_export(rid, dest, **kw)

        monkeypatch.setattr(h.store, "list", gated_list)
        monkeypatch.setattr(h.store, "get", gated_get)
        monkeypatch.setattr(h.store, "export", gated_export)
        try:
            h.controls.export()
            assert exp_e.wait(timeout=WAIT_S)
            h.controls.open_history()
            old_hist = h.controls.history_window
            assert isinstance(old_hist, history_mod.HistoryWindow)
            assert list_e.wait(timeout=WAIT_S)
            old_hist.window.trigger_protocol("WM_DELETE_WINDOW")
            assert not old_hist.exists() and exp_tokens and not exp_tokens[0].cancelled

            h.controls.open_history()
            new_hist = h.controls.history_window
            assert new_hist is not None and new_hist is not old_hist
            h.drain_history()
            assert set(new_hist.history_tree.get_children()) == {rec1["id"], rec2["id"]}
            assert not exp_tokens[0].cancelled
            list_r.set()
            assert old_hist.wait_idle(WAIT_S)
            h.drain_posts()
            assert set(new_hist.history_tree.get_children()) == {rec1["id"], rec2["id"]}

            gate_get[0] = True
            new_hist.history_tree.selection_set(rec2["id"])
            assert new_hist.history_tree.drain_events() == 1
            assert get_e.wait(timeout=WAIT_S)
            new_hist.window.trigger_protocol("WM_DELETE_WINDOW")
            assert not exp_tokens[0].cancelled

            h.controls.open_history()
            third_hist = h.controls.history_window
            assert third_hist is not None and third_hist is not new_hist
            h.drain_history()
            get_r.set()
            assert new_hist.wait_idle(WAIT_S)
            h.drain_posts()
            assert third_hist.selected_record is not None
            assert third_hist.selected_record["id"] == rec1["id"]

            exp_r.set()
            h.drain_export()
            assert out.is_file() and rec1["id"] in out.read_text(encoding="utf-8")
            assert errors == [] and len(infos) == 1
            assert "报告已成功导出至：main_export.html" in h.block.status_var.get()
        finally:
            for ev in (list_r, get_r, exp_r):
                ev.set()


def test_history_detail_dual_epoch_isolation_and_loading_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """详情加载双代次丢弃迟到数据/异常，且详情与列表加载期全部危险操作均被禁用拦截。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "详情一", tag="det_1")
        rec2 = h.add_stored_record("001", "学员甲", "详情二", tag="det_2")
        orig_get, orig_list = h.store.get, h.store.list
        export_calls, reanalyze_calls, get_hits = [], [], []
        monkeypatch.setattr(h.controls, "export", lambda rec=None: export_calls.append(rec))
        monkeypatch.setattr(h.controls, "reanalyze", lambda rid: reanalyze_calls.append(rid))
        h.controls.open_history()
        h.drain_history()
        hist = h.controls.history_window
        assert isinstance(hist, history_mod.HistoryWindow)
        e1, r1 = _gate()
        e2, r2 = _gate()
        list_e, list_r = _gate()
        fail_first = [False]

        def gated_get(rid: str) -> dict[str, Any]:
            if rid == rec1["id"]:
                e1.set()
                assert r1.wait(timeout=WAIT_S)
                if fail_first[0]:
                    raise OSError("迟到详情异常")
            elif rid == rec2["id"]:
                e2.set()
                assert r2.wait(timeout=WAIT_S)
            return orig_get(rid)

        monkeypatch.setattr(h.store, "get", gated_get)
        try:
            hist.history_tree.selection_set(rec1["id"])
            assert hist.history_tree.drain_events() == 1 and e1.wait(timeout=WAIT_S)
            assert hist.selected_record is None
            buttons = (
                hist.export_button,
                hist.confirm_button,
                hist.revoke_button,
                hist.reanalyze_button,
            )
            assert all(btn.cget("state") == "disabled" for btn in buttons)
            hist.export_selected()
            hist.review("confirmed")
            hist.reanalyze_selected()
            hist.show_evidence()
            assert export_calls == [] and h.store.review_calls == [] and reanalyze_calls == []

            for should_fail in (False, True):
                fail_first[0] = should_fail
                if should_fail:
                    for ev in (e1, r1, e2, r2):
                        ev.clear()
                    hist.history_tree.selection_set(rec1["id"])
                    assert hist.history_tree.drain_events() == 1 and e1.wait(timeout=WAIT_S)
                hist.history_tree.selection_set(rec2["id"])
                assert hist.history_tree.drain_events() == 1
                r1.set()
                assert e2.wait(timeout=WAIT_S)
                r2.set()
                h.drain_history()
                assert hist.selected_record is not None and hist.selected_record["id"] == rec2["id"]
                assert errors == []

            monkeypatch.setattr(
                h.store, "get", lambda rid: (get_hits.append(rid), orig_get(rid))[1]
            )
            monkeypatch.setattr(
                h.store,
                "list",
                lambda sid: (list_e.set(), list_r.wait(timeout=WAIT_S), orig_list(sid))[2],
            )
            hist.refresh()
            assert list_e.wait(timeout=WAIT_S)
            assert all(btn.cget("state") == "disabled" for btn in buttons)
            hist.history_tree.selection_set(rec1["id"])
            hist.history_tree.drain_events()
            hist.review("confirmed")
            hist.reanalyze_selected()
            hist.export_selected()
            assert get_hits == [] and export_calls == []
            assert h.store.review_calls == [] and reanalyze_calls == []
            list_r.set()
            h.drain_history()
        finally:
            for ev in (r1, r2, list_r):
                ev.set()


def test_history_apply_record_retriggers_refresh_and_supersedes_in_flight_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """在途 ``list()`` 读到旧修订时，``apply_record`` 重触发刷新并作废同 ID 在途详情。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, _controls_mod, history_mod):
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "修订一", tag="apply_r1")
        stale_rev1 = h.store.get(rec1["id"])
        hist = h.open_and_select_history(rec1["id"])
        assert isinstance(hist, history_mod.HistoryWindow)
        hist.check_tree.selection_set(CAND_ID)
        hist.check_tree.drain_events()
        h.controller.show_result(rec1)
        orig_list, orig_get = h.store.list, h.store.get
        list_e, list_r = _gate()
        get_e, get_r = _gate()
        list_count, gate_get = [0], [True]

        def gated_list(sid: str) -> list[dict[str, Any]]:
            list_count[0] += 1
            if list_count[0] == 1:
                list_e.set()
                assert list_r.wait(timeout=WAIT_S)
                return [stale_rev1]
            return orig_list(sid)

        monkeypatch.setattr(h.store, "list", gated_list)
        try:
            hist.refresh()
            assert list_e.wait(timeout=WAIT_S)
            h.controller.review(rec1["id"], CAND_ID, "confirmed", "王老师", "在途复核")
            assert hist.selected_record is not None and hist.selected_record["revision"] == 2
            list_r.set()
            h.drain_history()
            assert list_count[0] == 2 and hist.selected_record["revision"] == 2
            assert "已确认" in hist.detail.get("1.0", "end")

            rec2 = h.add_stored_record("001", "学员甲", "第二条", tag="apply_r2")
            monkeypatch.setattr(h.store, "list", orig_list)
            hist.refresh()
            h.drain_history()
            hist.history_tree.selection_set(rec2["id"])
            h.drain_history()
            old_rec1_rev2 = orig_get(rec1["id"])

            def gated_get(rid: str) -> dict[str, Any]:
                if gate_get[0] and rid == rec1["id"]:
                    gate_get[0] = False
                    get_e.set()
                    assert get_r.wait(timeout=WAIT_S)
                    return old_rec1_rev2
                return orig_get(rid)

            monkeypatch.setattr(h.store, "get", gated_get)
            hist.history_tree.selection_set(rec1["id"])
            assert hist.history_tree.drain_events() == 1 and get_e.wait(timeout=WAIT_S)
            h.controller.review(rec1["id"], CAND_ID, "revoked", "李老师", "覆盖在途详情")
            get_r.set()
            h.drain_history()
            assert hist.selected_record is not None and hist.selected_record["revision"] == 3
            assert "已撤销" in hist.detail.get("1.0", "end")
        finally:
            list_r.set()
            get_r.set()


def test_export_coordinator_three_entries_reentry_failure_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """三入口导出共用防重入状态机，失败后自动恢复按钮与忙态且可立即重试成功。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        infos = _spy_box(monkeypatch, "showinfo", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        rec = h.add_stored_record("001", "学员甲", "三入口摘要", tag="exp_3")
        h.controller.show_result(rec)
        hist = h.open_and_select_history(rec["id"])
        assert isinstance(h.controls.exporter, PracticeExportCoordinator)
        target = tmp_path / "three_entry.html"
        _set_dialog(monkeypatch, controls_mod, target)
        orig_export, calls, should_fail = h.store.export, [], [True]
        entered, release = _gate()

        def gated_export(rid: str, dest: Path, **kw: Any) -> Path:
            calls.append(rid)
            if should_fail[0]:
                entered.set()
                assert release.wait(timeout=WAIT_S)
                raise OSError("模拟磁盘写失败")
            return orig_export(rid, dest, **kw)

        monkeypatch.setattr(h.store, "export", gated_export)
        try:
            h.controls.export_button.command()
            assert entered.wait(timeout=WAIT_S) and h.controls.exporting is True
            assert h.controls.export_button.cget("state") == "disabled"
            assert hist.export_button.cget("state") == "disabled"
            h.controls.export_button.command()
            h.controller.export_report(rec)
            hist.export_selected()
            assert len(calls) == 1

            release.set()
            h.drain_export()
            assert not h.controls.exporting
            assert h.controls.export_button.cget("state") == "normal"
            assert hist.export_button.cget("state") == "normal"
            assert "报告导出失败：模拟磁盘写失败" in h.block.status_var.get()
            assert len(errors) == 1 and infos == [] and not target.exists()

            should_fail[0] = False
            h.controller.export_report(rec)
            h.drain_export()
            assert target.is_file() and rec["id"] in target.read_text(encoding="utf-8")
            assert len(calls) == 2 and len(infos) == 1
            assert "报告已成功导出至：three_entry.html" in h.block.status_var.get()
        finally:
            release.set()


def test_export_identity_switch_new_analysis_exit_and_close_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """换学号/静默换人/新分析/退出不丢已确认写盘但丢迟到 UI；关窗写前中止且零写盘。"""
    with build_protocol_harness(tmp_path, monkeypatch) as (h, controls_mod, history_mod):
        errors = _spy_box(monkeypatch, "showerror", controls_mod, history_mod)
        infos = _spy_box(monkeypatch, "showinfo", controls_mod, history_mod)
        h.set_identity("001", "学员甲")
        rec1 = h.add_stored_record("001", "学员甲", "学号一", tag="sw_1")
        rec2 = h.add_stored_record("002", "学员乙", "学号二", tag="sw_2")
        orig_export, seen_cancel = h.store.export, []
        gates: dict[Path, tuple[threading.Event, threading.Event]] = {}

        def routed_export(rid: str, dest: Path, **kw: Any) -> Path:
            pair = gates.get(dest)
            if pair is not None:
                pair[0].set()
                assert pair[1].wait(timeout=WAIT_S)
            token = kw.get("cancel_token")
            if token is not None and token.cancelled:
                seen_cancel.append(True)
            return orig_export(rid, dest, **kw)

        def arm(name: str) -> tuple[Path, threading.Event, threading.Event]:
            path, pair = tmp_path / name, _gate()
            gates[path] = pair
            _set_dialog(monkeypatch, controls_mod, path)
            return path, pair[0], pair[1]

        monkeypatch.setattr(h.store, "export", routed_export)
        ana_e, ana_r = _gate()
        try:
            out1, e1, r1 = arm("s1.html")
            h.controller.show_result(rec1)
            h.controls.export()
            assert e1.wait(timeout=WAIT_S)
            h.set_identity("002", "学员乙")
            assert not h.controls.exporting
            out2, e2, r2 = arm("s2.html")
            h.controller.show_result(rec2)
            h.controls.export()
            assert e2.wait(timeout=WAIT_S) and h.controls.exporting
            before_post = h.posted_count
            r1.set()
            h.wait_posts(before_post + 1)
            h.drain_posts()
            assert h.controls.exporting
            r2.set()
            h.drain_export()
            assert out1.is_file() and out2.is_file() and len(infos) == 1
            assert "s2.html" in h.block.status_var.get()

            infos.clear()
            out_sil, e_sil, r_sil = arm("silent.html")
            h.block.status_var.set("当前状态")
            h.controls.export()
            assert e_sil.wait(timeout=WAIT_S)
            h.controls.student_id.set_silent("003")
            r_sil.set()
            h.drain_export()
            assert out_sil.is_file() and not h.controls.exporting
            assert infos == [] and h.block.status_var.get() == "当前状态"

            h.set_identity("002", "学员乙")
            h.controller.show_result(rec2)
            out_ana, e_ana, r_ana = arm("during_analysis.html")
            h.controls.export()
            assert e_ana.wait(timeout=WAIT_S)
            front, side = h.make_videos("exp_ana")
            h.analyzer_fn = lambda *_a, **_k: (
                ana_e.set(),
                ana_r.wait(timeout=WAIT_S),
                neutral_result("新分析结果"),
            )[2]
            assert h.controls.analyze_recording(h.controls.identity(), front, side)
            assert ana_e.wait(timeout=WAIT_S)
            h.block.status_var.set("正在分析中")
            r_ana.set()
            h.drain_export()
            assert out_ana.is_file() and infos == [] and h.block.status_var.get() == "正在分析中"
            before_ana = h.posted_count
            ana_r.set()
            h.wait_posts(before_ana + 1)
            h.drain_posts()

            h.set_identity("002", "学员乙")
            h.controller.show_result(rec2)
            out_exit, e_exit, r_exit = arm("during_exit.html")
            h.controls.export()
            assert e_exit.wait(timeout=WAIT_S)
            h.block.status_var.set("已退出")
            h.controller.exit()
            r_exit.set()
            h.drain_export()
            assert out_exit.is_file() and infos == [] and h.block.status_var.get() == "已退出"

            out_close, e_close, r_close = arm("during_close.html")
            h.controller.enter()
            h.set_identity("002", "学员乙")
            h.controller.show_result(rec2)
            h.controls.export()
            assert e_close.wait(timeout=WAIT_S)
            h.controls.close()
            r_close.set()
            assert h.controls.wait_background_idle(WAIT_S)
            h.drain_posts()
            assert seen_cancel == [True] and not out_close.exists()
            assert infos == [] and errors == []
        finally:
            ana_r.set()
            for _ent, rel in gates.values():
                rel.set()


def test_real_tk_export_and_history_keep_heartbeat_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """真实隐藏 Tk 下慢导出与慢历史扫描不阻塞 ``after(20, tick)`` 主线程心跳且零报错。"""
    tk = pytest.importorskip("tkinter")
    from apps.tk.dispatcher import UiDispatcher
    from apps.tk.views.practice_controls import PracticeControls

    win = _real_tk_window(tk)
    dispatcher = UiDispatcher(win)
    dispatcher.start()
    statuses: list[str] = []
    controls = PracticeControls(
        win,
        root=win,
        post=dispatcher.post,
        set_busy=lambda _b: None,
        show_result=lambda _t: None,
        set_status=statuses.append,
        can_analyze=lambda: True,
    )
    out = tmp_path / "tk_heartbeat.html"
    store = _seed_real_tk(tmp_path, monkeypatch, controls, out)
    orig_export, orig_list = store.export, store.list
    exp_e, exp_r = _gate()
    list_e, list_r = _gate()
    monkeypatch.setattr(
        store,
        "export",
        lambda rid, dst, **kw: (exp_e.set(), exp_r.wait(WAIT_S), orig_export(rid, dst, **kw))[2],
    )
    monkeypatch.setattr(
        store, "list", lambda sid: (list_e.set(), list_r.wait(WAIT_S), orig_list(sid))[2]
    )
    ticks, stop_tick, after_id = [], [False], [None]

    def tick() -> None:
        ticks.append(time.monotonic())
        if not stop_tick[0]:
            after_id[0] = win.after(20, tick)

    baseline = set(threading.enumerate())
    try:
        after_id[0] = win.after(20, tick)
        controls.export()
        assert exp_e.wait(timeout=WAIT_S)
        _pump_ticks(win, ticks, 3)
        assert not out.exists()
        exp_r.set()
        assert controls.wait_export_idle(WAIT_S)
        dispatcher.pump()
        win.update()
        assert out.is_file() and any("tk_heartbeat.html" in s for s in statuses)

        ticks.clear()
        controls.open_history()
        hist = controls.history_window
        assert hist is not None and list_e.wait(timeout=WAIT_S)
        _pump_ticks(win, ticks, 3)
        hist.destroy()
        list_r.set()
        assert hist.wait_idle(WAIT_S)
        dispatcher.pump()
        win.update()
    finally:
        stop_tick[0] = True
        exp_r.set()
        list_r.set()
        if after_id[0] is not None:
            try:
                win.after_cancel(after_id[0])
            except tk.TclError:
                pass
        controls.close()
        controls.wait_background_idle(WAIT_S)
        dispatcher.destroy()
        win.destroy()
    assert _join_new_threads(baseline) == []


def test_real_tk_desktop_app_close_cancels_slow_export_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """真实隐藏 Tk ``DesktopApp.close()`` 非阻塞回收在途导出与历史枚举，零写盘零线程泄漏。"""
    tk = pytest.importorskip("tkinter")
    from apps.tk.app import DesktopApp
    from tests.tk_app_doubles import FinalizerDouble, attach_queued_close, bind_recording, build_app

    win = _real_tk_window(tk)
    app = build_app(win)
    assert isinstance(app, DesktopApp)
    bind_recording(app, FinalizerDouble(), plan_for=lambda _s: None)
    controls = app.window.practice.controls
    out = tmp_path / "app_close_export.html"
    store = _seed_real_tk(tmp_path, monkeypatch, controls, out)
    orig_export, orig_list = store.export, store.list
    exp_e, exp_r = _gate()
    list_e, list_r = _gate()
    exp_errors: list[BaseException] = []

    def slow_export(rid: str, dest: Path, **kw: Any) -> Path:
        exp_e.set()
        assert exp_r.wait(timeout=WAIT_S)
        try:
            return orig_export(rid, dest, **kw)
        except BaseException as exc:
            exp_errors.append(exc)
            raise

    monkeypatch.setattr(store, "export", slow_export)
    monkeypatch.setattr(
        store, "list", lambda sid: (list_e.set(), list_r.wait(WAIT_S), orig_list(sid))[2]
    )
    baseline = set(threading.enumerate())
    queued = attach_queued_close(app)
    try:
        controls.export()
        assert exp_e.wait(timeout=WAIT_S)
        controls.open_history()
        assert list_e.wait(timeout=WAIT_S)
        app.close()
        assert app.shutdown is not None and app.shutdown.releasing
        assert queued.destroy_calls == 0 and queued.after_calls
        exp_r.set()
        list_r.set()
        assert app.shutdown.join_release(timeout=WAIT_S)
        deadline = time.monotonic() + WAIT_S
        while queued.destroy_calls == 0 and queued.after_calls and time.monotonic() < deadline:
            queued.after_calls.pop(0)[1]()
        assert queued.destroy_calls == 1
        assert len(exp_errors) == 1 and isinstance(exp_errors[0], Cancelled)
        assert not out.exists()
    finally:
        exp_r.set()
        list_r.set()
        if app.shutdown is not None:
            app.shutdown.join_release(timeout=WAIT_S)
        app.ui.destroy()
        win.destroy()
    assert _join_new_threads(baseline) == []
