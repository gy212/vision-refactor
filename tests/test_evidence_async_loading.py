# -*- coding: utf-8 -*-
"""结果页选中项与放大取图异步复用专项回归测试（Issue #122, 1/3）。

双轨覆盖：无头显式队列（非阻塞占位、在途预取去重、同帧切项去重、局部缓存保护、预算截断
补读、按需异常收敛、异步放大回读与销毁防刷）及隐藏真 Tk 心跳对照、放大释放与零线程泄漏。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import gc
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pytest

from core.media import video_source as vs_mod
from core.reporting import EvidenceFramePrefetcher, build_report_model, evidence as report_ev_mod
from tests.test_evidence_frame_cache import _select_front_side
from tests.test_evidence_zoom_lifecycle import _sim_tk_env, _tcl_images
from tests.test_result_frame_batching import (
    _headless_panel_env,
    _make_record,
    _write_colored_avi,
)


class _ManualQueue:
    """线程安全的显式 UI 回调队列，供无头测试精确控制主线程排空时机。"""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.items: list[Callable[[], Any]] = []
        self.posted_total = 0

    def post(self, callback: Callable[[], Any], *_args: Any, **_kw: Any) -> bool:
        with self.cond:
            self.items.append(callback)
            self.posted_total += 1
            self.cond.notify_all()
        return True

    def wait_posted(self, target: int, timeout: float = 3.0) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: self.posted_total >= target, timeout=timeout)

    def reset(self) -> None:
        with self.cond:
            self.items.clear()
            self.posted_total = 0

    def drain(self) -> int:
        executed = 0
        while True:
            with self.cond:
                if not self.items:
                    return executed
                batch, self.items = list(self.items), []
            for cb in batch:
                cb()
                executed += 1


def _assert_no_prefetch_threads(timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        alive = [t for t in threading.enumerate() if "evidence-prefetch" in t.name and t.is_alive()]
        if not alive or time.monotonic() >= deadline:
            assert alive == []
            return
        threading.Event().wait(0.01)


def _patch_gate(
    monkeypatch: pytest.MonkeyPatch,
    should_gate: Callable[[Path, list[int]], bool],
    *,
    timeout: float = 3.0,
    raise_on_cancel: bool = False,
    fail_pred: Callable[[Path, list[int]], Exception | None] | None = None,
    empty_pred: Callable[[], bool] | None = None,
) -> tuple[threading.Event, threading.Event, list[tuple[str, list[int]]]]:
    entered, release = threading.Event(), threading.Event()
    calls: list[tuple[str, list[int]]] = []
    lock = threading.Lock()
    orig_iter = vs_mod.iter_frames_at

    def wrapped(path: Any, indices: Any, *, cancel: Any = None):
        p, pos = Path(path), list(indices)
        with lock:
            calls.append((p.name, pos))
        err = fail_pred(p, pos) if fail_pred is not None else None
        if err is not None:
            raise err
        if should_gate(p, pos):
            entered.set()
            release.wait(timeout=timeout)
            if raise_on_cancel and cancel is not None:
                cancel.raise_if_cancelled()
        if empty_pred is not None and empty_pred():
            return
        yield from orig_iter(p, pos, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", wrapped)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", wrapped)
    return entered, release, calls


def _front_fixture(
    tmp_path: Path,
    ch: str,
    specs: list[Any],
    *,
    frames: int = 6,
    base_b: int = 30,
    step_b: int = 30,
) -> tuple[dict[str, Any], Any, dict[str, Path]]:
    fv = _write_colored_avi(tmp_path / "front.avi", frames=frames, base_b=base_b, step_b=step_b)
    rec = _make_record(ch * 32, f"S{ch}", specs, videos={"front": "front.avi"})
    return rec, build_report_model(rec), {"front": fv}


def _sched(pf: Any, rec: Any, checks: Any, model: Any, views: Any, vpaths: Any, cur_id: str):
    kw = {"views": views, "select_views": _select_front_side, "video_paths": vpaths}
    return pf.schedule_checks(
        rec, checks, model.evidence_catalog, None, current_check_id=cur_id, **kw
    )


def _load(view: Any, rec: dict[str, Any], chk: Any, model: Any, vpaths: dict[str, Path]) -> None:
    view.load_frames(rec, chk, model.evidence_catalog, None, video_paths=vpaths)


def _pf_view(
    view: Any, rec: dict[str, Any], chks: Any, model: Any, vp: dict[str, Path], cur: Any
) -> None:
    view.prefetch_checks(
        rec, chks, model.evidence_catalog, None, video_paths=vp, current_check_id=cur.id
    )


def _settle(view: Any, queue: _ManualQueue | None = None) -> None:
    assert view.wait_prefetch_idle(timeout=3.0)
    if queue is not None:
        queue.drain()


def _prime_evicted(
    view: Any,
    rec: dict[str, Any],
    model: Any,
    vpaths: dict[str, Path],
    queue: _ManualQueue | None = None,
) -> None:
    chks = model.all_checks
    for chk in chks[:2]:
        _load(view, rec, chk, model, vpaths)
        _settle(view, queue)
    _pf_view(view, rec, chks[1:], model, vpaths, chks[1])
    _settle(view, queue)
    _load(view, rec, chks[0], model, vpaths)


def _req(pf: Any, rec: Any, view: str, frame: int, vpaths: dict[str, Path], **kw: Any):
    p, k = pf.resolve_target(rec, view, frame, None, video_paths=vpaths)
    assert p is not None and k is not None
    return pf.request_frames({view: (p, k)}, record_identity=k[0], **kw), k


def _pump_until(root: Any, pred: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if pred():
            return True
        threading.Event().wait(0.005)
    root.update()
    return pred()


def _check_heartbeat(root: Any, action: Callable[[], Any], limit_s: float = 0.15) -> Any:
    beat_at: list[float] = []
    start = time.monotonic()
    root.after(20, lambda: beat_at.append(time.monotonic() - start))
    result = action()
    assert _pump_until(root, lambda: bool(beat_at), timeout=1.0) and beat_at[0] < limit_s
    return result


def test_load_frames_nonblocking_placeholder_and_main_thread_photo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fv = _write_colored_avi(tmp_path / "front.avi", frames=4, base_b=35, step_b=30)
    sv = _write_colored_avi(tmp_path / "side.avi", frames=4, base_b=150, step_b=20)
    entered, release, _calls = _patch_gate(monkeypatch, lambda _p, _pos: True)
    rec = _make_record("1" * 32, "S1", [("candidate", "k0", 1, 2, [11])])
    model, vpaths, q = build_report_model(rec), {"front": fv, "side": sv}, _ManualQueue()
    main_thread = threading.current_thread()

    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, rendered, pthreads):
        view = ev_mod.EvidenceView(root, post=q.post)
        _load(view, rec, model.all_checks[0], model, vpaths)
        assert view.is_loading_frames()
        assert view.boxes["front"].image_label.cget("text") == "正在加载正面画面…"
        assert view.boxes["side"].image_label.cget("text") == "正在加载侧面画面…"
        assert entered.wait(timeout=3.0)
        release.set()
        assert q.wait_posted(2, timeout=3.0)
        assert view.boxes["front"].photo is None and view.boxes["side"].photo is None
        _settle(view, q)
        assert not view.is_loading_frames() and pthreads and all(t is main_thread for t in pthreads)
        assert all(view.boxes[v].image_label.cget("text") == "" for v in ("front", "side"))
        assert rendered[0][0, 0, 2] in range(58, 72) and rendered[1][0, 0, 2] in range(183, 197)
        view.close()
    _assert_no_prefetch_threads()


def test_in_flight_prefetch_and_same_frame_switch_deduplicate_streams(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gate_all = [False]
    entered, release, calls = _patch_gate(monkeypatch, lambda _p, pos: gate_all[0] or len(pos) > 1)
    specs_pf = [("candidate", f"k{i}", i, None, [11]) for i in range(3)]
    rec, model, vpaths = _front_fixture(tmp_path, "2", specs_pf, frames=5, step_b=40)
    q = _ManualQueue()

    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, rendered, _t):
        view = ev_mod.EvidenceView(root, post=q.post)
        _load(view, rec, model.all_checks[0], model, vpaths)
        _settle(view, q)
        _pf_view(view, rec, model.all_checks, model, vpaths, model.all_checks[0])
        assert entered.wait(timeout=3.0)
        _load(view, rec, model.all_checks[1], model, vpaths)
        assert view.is_loading_frames()
        assert view.boxes["front"].image_label.cget("text") == "正在加载正面画面…"
        release.set()
        _settle(view, q)
        assert calls == [("front.avi", [0]), ("front.avi", [1, 2])]
        assert rendered[-1][0, 0, 2] in range(63, 77)
        view.close()

    entered.clear(), release.clear(), calls.clear()
    gate_all[0] = True
    specs_hl = [
        ("candidate", "left", 3, None, [11, 13, 15]),
        ("candidate", "right", 3, None, [12, 14, 16]),
    ]
    hl_dir = tmp_path / "hl"
    hl_dir.mkdir()
    rec2, model2, vpaths2 = _front_fixture(hl_dir, "3", specs_hl, base_b=40, step_b=10)
    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, rendered2, _t):
        view = ev_mod.EvidenceView(root, post=q.post)
        _load(view, rec2, model2.all_checks[0], model2, vpaths2)
        assert entered.wait(timeout=3.0)
        _load(view, rec2, model2.all_checks[1], model2, vpaths2)
        release.set()
        _settle(view, q)
        assert calls == [("front.avi", [3])] and len(rendered2) == 1
        img = rendered2[-1]
        assert int(img[50, 85, 0]) > 200 and int(img[50, 85, 1]) < 100
        assert int(img[50, 25, 1]) > 180 and int(img[50, 25, 0]) < 130
        view.close()
    _assert_no_prefetch_threads()


def test_partial_photo_cache_protects_raw_and_detects_source_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fv = _write_colored_avi(tmp_path / "front.avi", frames=4, base_b=30, step_b=10)
    sv = _write_colored_avi(tmp_path / "side.avi", frames=4, base_b=100, step_b=10)
    _e, _r, calls = _patch_gate(monkeypatch, lambda _p, _pos: False)
    specs = [("candidate", "k0", 0, 0, [11]), ("candidate", "k1", 0, 1, [11])]
    rec = _make_record("4" * 32, "S4", specs)
    model, vpaths = build_report_model(rec), {"front": fv, "side": sv}

    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, rendered, _t):
        view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=100 * 120 * 3 * 2)
        _load(view, rec, model.all_checks[0], model, vpaths)
        _settle(view)
        calls.clear()
        _load(view, rec, model.all_checks[1], model, vpaths)
        _settle(view)
        assert calls == [("side.avi", [1])] and view.zoom_view("front") is not None
        assert calls == [("side.avi", [1])]
        _write_colored_avi(fv, frames=6, base_b=220, step_b=0)
        calls.clear()
        _load(view, rec, model.all_checks[1], model, vpaths)
        _settle(view)
        assert ("front.avi", [0]) in calls and rendered[-1][0, 0, 2] in range(210, 230)
        view.close()
    _assert_no_prefetch_threads()


def test_rapid_check_switch_out_of_order_and_empty_check_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    a_in, a_go, c_go = threading.Event(), threading.Event(), threading.Event()
    orig_iter = vs_mod.iter_frames_at

    def gated(path: Any, indices: Any, *, cancel: Any = None):
        pos = list(indices)
        if 1 in pos:
            a_in.set()
            a_go.wait(3.0)
        elif 3 in pos:
            c_go.wait(3.0)
        yield from orig_iter(Path(path), pos, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", gated)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", gated)
    specs = [("candidate", n, f, None, [11]) for n, f in (("a", 1), ("b", 2), ("c", 3))]
    rec, model, vpaths = _front_fixture(tmp_path, "5", specs, base_b=20, step_b=40)
    empty_chk = replace(model.all_checks[0], id="empty:0", evidence_refs=[], evidence_details=[])
    q = _ManualQueue()

    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, rendered, _t):
        view = ev_mod.EvidenceView(root, post=q.post)
        _load(view, rec, model.all_checks[0], model, vpaths)
        assert a_in.wait(timeout=3.0)
        _load(view, rec, model.all_checks[1], model, vpaths)
        _load(view, rec, model.all_checks[2], model, vpaths)
        c_go.set()
        a_go.set()
        _settle(view, q)
        assert len(rendered) == 1 and rendered[-1][0, 0, 2] in range(133, 148)

        a_in.clear()
        a_go.clear()
        _load(view, rec, model.all_checks[0], model, vpaths)
        assert a_in.wait(timeout=3.0)
        _load(view, rec, empty_chk, model, vpaths)
        a_go.set()
        _settle(view, q)
        assert view.boxes["front"].photo is None
        assert view.boxes["front"].image_label.cget("text") == "该项无正面有效证据帧"
        view.close()
    _assert_no_prefetch_threads()


def test_prefetch_budget_truncation_promotes_waiter_and_demand_error_converges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sv = _write_colored_avi(tmp_path / "side.avi", frames=2, size=(60, 50), base_b=80, step_b=0)
    fv = _write_colored_avi(tmp_path / "front.avi", frames=5, size=(120, 100), base_b=30, step_b=30)
    fail_mode = [False]

    def boom(p: Path, pos: list[int]) -> Exception | None:
        return (
            RuntimeError("decoder boom")
            if fail_mode[0] and p.name == "front.avi" and 2 in pos
            else None
        )

    entered_pf, release_pf, calls = _patch_gate(
        monkeypatch,
        lambda p, pos: not fail_mode[0] and p.name == "front.avi" and len(pos) > 1,
        fail_pred=boom,
    )
    specs = [("candidate", f"k{i}", i, 0 if i == 0 else None, [11]) for i in range(4)]
    rec = _make_record("6" * 32, "S6", specs)
    model, vpaths = build_report_model(rec), {"front": fv, "side": sv}
    pf = EvidenceFramePrefetcher(max_bytes=50 * 60 * 3 + 100 * 120 * 3)
    try:
        cur0 = model.all_checks[0].id
        _req(pf, rec, "side", 0, {"side": sv}, current_check_id=cur0)
        assert pf.wait_idle(timeout=3.0)
        assert _sched(pf, rec, model.all_checks, model, ("front", "side"), vpaths, cur0)
        assert entered_pf.wait(timeout=3.0)
        got: list[Any] = []
        res, _ = _req(
            pf, rec, "front", 3, {"front": fv}, on_view_ready=lambda _v, im: got.append(im)
        )
        assert res.pending_views == frozenset({"front"})
        release_pf.set()
        assert pf.wait_idle(timeout=3.0) and len(got) == 1 and got[0] is not None
    finally:
        pf.close(timeout=2.0)

    fail_mode[0] = True
    calls.clear()
    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, _r, _t):
        view = ev_mod.EvidenceView(root)
        _load(view, rec, model.all_checks[2], model, {"front": fv})
        _settle(view)
        assert not view.is_loading_frames()
        assert view.boxes["front"].image_label.cget("text") == "原视频不可用或无法解码"
        assert sum(1 for name, _ in calls if name == "front.avi") == 1
        view.close()
    _assert_no_prefetch_threads()


def test_evicted_zoom_async_dedup_cancel_failure_and_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gate_on, return_empty = [False], [False]
    entered, release, calls = _patch_gate(
        monkeypatch, lambda _p, pos: gate_on[0] and 0 in pos, empty_pred=lambda: return_empty[0]
    )
    specs = [("candidate", f"k{i}", i, None, [11]) for i in range(3)]
    rec, model, vpaths = _front_fixture(tmp_path, "7", specs, frames=5, base_b=25)
    budget = 100 * 120 * 3 * 2

    with _sim_tk_env(monkeypatch) as (_tk, state, ev_mod, _pm, root):
        view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=budget)
        _prime_evicted(view, rec, model, vpaths)
        calls.clear()
        gate_on[0] = True
        assert view.zoom_view("front") is None and view.zoom_view("front") is None
        assert view.has_pending_zoom() and entered.wait(timeout=3.0)
        release.set()
        _settle(view)
        assert calls == [("front.avi", [0])] and view.zoom_window_count == 1
        assert not view.has_pending_zoom()
        view.clear()
        gc.collect()
        assert view.zoom_window_count == 0 and state.tcl_images == set()

        for action in ("switch", "clear", "close"):
            entered.clear(), release.clear()
            gate_on[0] = False
            _prime_evicted(view, rec, model, vpaths)
            gate_on[0] = True
            assert view.zoom_view("front") is None and entered.wait(timeout=3.0)
            if action == "switch":
                _load(view, rec, model.all_checks[1], model, vpaths)
            elif action == "clear":
                view.clear()
            else:
                view.close()
            release.set()
            _settle(view)
            assert view.zoom_window_count == 0 and not view.has_pending_zoom()

    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, _r, _t):
        gate_on[0] = False
        view2 = ev_mod.EvidenceView(root, raw_cache_budget_bytes=budget)
        _prime_evicted(view2, rec, model, vpaths)
        return_empty[0] = True
        assert view2.zoom_view("front") is None
        _settle(view2)
        assert view2.zoom_window_count == 0
        view2.close()

    pf = EvidenceFramePrefetcher()
    try:
        pf.ensure_session("other_record", {})
        res, _ = _req(
            pf, rec, "front", 0, vpaths, update_current_protection=False, store_in_cache=False
        )
        assert res.ready == {"front": None} and res.pending_views == frozenset()
    finally:
        pf.close(timeout=2.0)
    _assert_no_prefetch_threads()


def test_destroy_close_callback_error_isolation_and_atomic_exit_stress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gate_first = [True]
    entered, release, _calls = _patch_gate(monkeypatch, lambda _p, _pos: gate_first[0])
    rec, model, vpaths = _front_fixture(
        tmp_path, "8", [("candidate", "k0", 0, None, [11])], frames=40, base_b=20, step_b=3
    )
    q = _ManualQueue()

    with _sim_tk_env(monkeypatch) as (tk_mod, state, ev_mod, _pm, root):
        page = tk_mod.Frame(root)
        view = ev_mod.EvidenceView(page, post=q.post)
        _load(view, rec, model.all_checks[0], model, vpaths)
        assert entered.wait(timeout=3.0)
        page.destroy()
        release.set()
        _settle(view, q)
        assert view.photo_count == 0 and state.tcl_images == set()
        view.close()

    gate_first[0] = False
    pf = EvidenceFramePrefetcher()
    try:
        delivered_ok: list[int] = []

        def boom(_view: str, _img: Any) -> None:
            raise ValueError("ui cb boom")

        _req(pf, rec, "front", 0, vpaths, on_view_ready=boom)
        assert pf.wait_idle(timeout=3.0)
        for idx in range(1, 36):

            def _rec(_v: str, im: Any, i: int = idx) -> None:
                if im is not None:
                    delivered_ok.append(i)

            res, _ = _req(pf, rec, "front", idx, vpaths, on_view_ready=_rec)
            if res.ready.get("front") is not None:
                delivered_ok.append(idx)
            assert pf.wait_idle(timeout=3.0)
        assert delivered_ok == list(range(1, 36))
    finally:
        pf.close(timeout=2.0)
    _assert_no_prefetch_threads()


def test_l4_prefetcher_standalone_cache_failed_overbudget_and_wrap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gate_pf = [False]
    entered_pf, release_pf, calls = _patch_gate(
        monkeypatch, lambda _p, pos: gate_pf[0] and len(pos) > 1, raise_on_cancel=True
    )
    specs = [("candidate", f"k{i}", i, None, [11]) for i in (0, 1, 2, 3, 9)]
    rec, model, vpaths = _front_fixture(tmp_path, "9", specs)
    pf = EvidenceFramePrefetcher()
    try:
        got: list[Any] = []
        _, k1 = _req(pf, rec, "front", 1, vpaths, on_view_ready=lambda _v, im: got.append(im))
        assert pf.wait_idle(timeout=3.0) and len(got) == 1 and got[0] is not None
        hit, _ = _req(pf, rec, "front", 1, vpaths)
        assert hit.pending_views == frozenset() and hit.ready["front"] is not None

        _req(pf, rec, "front", 9, vpaths)
        assert pf.wait_idle(timeout=3.0)
        n_before = len(calls)
        miss, _ = _req(pf, rec, "front", 9, vpaths)
        assert miss.ready == {"front": None} and miss.pending_views == frozenset()
        assert len(calls) == n_before

        pf.reset()
        gate_pf[0] = True
        cur1 = model.all_checks[1].id
        _req(pf, rec, "front", 1, vpaths, current_check_id=cur1)
        assert pf.wait_idle(timeout=3.0)
        assert _sched(pf, rec, model.all_checks[:3], model, ("front",), vpaths, cur1)
        assert entered_pf.wait(timeout=3.0)
        gate_pf[0] = False
        _req(pf, rec, "front", 3, vpaths)
        release_pf.set()
        assert pf.wait_idle(timeout=3.0) and pf.has_raw_frame((k1[0], k1[1], 0))
    finally:
        pf.close(timeout=2.0)

    tiny = EvidenceFramePrefetcher(max_bytes=1024)
    try:
        out: list[Any] = []
        _req(tiny, rec, "front", 1, vpaths, on_view_ready=lambda _v, im: out.append(im))
        assert tiny.wait_idle(timeout=3.0) and tiny.cache_bytes == 0
        assert len(out) == 1 and isinstance(out[0], np.ndarray)
    finally:
        tiny.close(timeout=2.0)
    _assert_no_prefetch_threads()


def test_real_tk_heartbeat_not_blocked_by_demand_or_in_flight_prefetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tk = pytest.importorskip("tkinter")
    from apps.tk.views.practice_result import FeedbackResultPanel

    mode_ref = [""]
    entered, release, _calls = _patch_gate(
        monkeypatch,
        lambda _p, pos: (mode_ref[0] == "prefetch" and len(pos) > 1 and 1 in pos)
        or (mode_ref[0] == "demand" and pos == [2]),
        timeout=0.45,
    )
    specs = [("not_observed" if i == 2 else "candidate", f"k{i}", i, None, [11]) for i in range(4)]
    rec, _model, _vpaths = _front_fixture(tmp_path, "a", specs)
    root = tk.Tk()
    root.withdraw()

    def _loaded(p: Any) -> bool:
        return p.evidence.boxes["front"].photo is not None and not p.evidence.is_loading_frames()

    try:
        for mode in ("prefetch", "demand"):
            release.clear(), entered.clear()
            mode_ref[0] = mode
            panel = FeedbackResultPanel(root)
            try:
                panel.set_record(rec, record_dir=tmp_path)
                if mode == "prefetch":
                    assert entered.wait(timeout=3.0)
                    cid = panel.check_tree.get_children()[1]
                else:
                    assert _pump_until(root, lambda p=panel: _loaded(p))
                    cid = panel.check_tree.get_children()[2]
                _check_heartbeat(root, lambda p=panel, c=cid: p.select_check(c))
                if mode != "prefetch":
                    assert entered.wait(timeout=3.0)
                release.set()
                assert _pump_until(root, lambda p=panel: _loaded(p))
            finally:
                release.set()
                panel.destroy()
    finally:
        root.destroy()
    _assert_no_prefetch_threads()


def test_real_tk_rapid_switch_async_zoom_and_destroy_no_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tk = pytest.importorskip("tkinter")
    from apps.tk.views.practice_result.evidence_view import EvidenceView

    delay_f0 = [False]
    entered, release, _calls = _patch_gate(monkeypatch, lambda _p, pos: delay_f0[0] and 0 in pos)
    specs = [("candidate", f"k{i}", i, None, [11]) for i in range(3)]
    rec, model, vpaths = _front_fixture(tmp_path, "b", specs, frames=5, step_b=35)
    root = tk.Tk()
    root.withdraw()
    before_page, page = _tcl_images(root), tk.Frame(root)
    view = EvidenceView(page, raw_cache_budget_bytes=100 * 120 * 3 * 2)
    try:
        chks = model.all_checks

        def _pump_check(chk: Any, marker: str) -> None:
            _load(view, rec, chk, model, vpaths)
            assert _pump_until(
                root, lambda: view.boxes["front"].photo is not None and not view.is_loading_frames()
            )
            assert marker in view.boxes["front"].title_var.get()

        _load(view, rec, chks[0], model, vpaths)
        _pump_check(chks[1], "第1帧")
        _pump_check(chks[0], "第0帧")
        _pump_check(chks[1], "第1帧")
        _pf_view(view, rec, chks[1:], model, vpaths, chks[1])
        _settle(view)
        _load(view, rec, chks[0], model, vpaths)
        root.update()
        thumb_base, delay_f0[0] = _tcl_images(root), True
        entered.clear(), release.clear()
        assert _check_heartbeat(root, lambda: view.zoom_view("front")) is None
        assert view.has_pending_zoom() and entered.wait(timeout=3.0)
        release.set()
        assert _pump_until(root, lambda: view.zoom_window_count == 1)
        view.clear()
        root.update()
        gc.collect()
        assert _tcl_images(root).issubset(thumb_base)

        entered.clear(), release.clear()
        _load(view, rec, chks[0], model, vpaths)
        assert entered.wait(timeout=3.0)
        page.destroy()
        release.set()
        _settle(view)
        root.update()
        gc.collect()
        assert _tcl_images(root) == before_page
    finally:
        release.set()
        view.close()
        root.destroy()
    _assert_no_prefetch_threads()


def test_zoom_fast_paths_cancel_in_flight_zoom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fv = _write_colored_avi(tmp_path / "front.avi", frames=5, base_b=35, step_b=30)
    sv = _write_colored_avi(tmp_path / "side.avi", frames=4, base_b=200, step_b=10)
    sv_big = _write_colored_avi(tmp_path / "side_big.avi", frames=2, size=(130, 100), base_b=200)
    gate_f0, frame_bytes, q = [False], 100 * 120 * 3, _ManualQueue()
    entered, release, calls = _patch_gate(
        monkeypatch, lambda p, pos: gate_f0[0] and p.name == "front.avi" and 0 in pos
    )

    def _side_case(
        rec: dict[str, Any], vp: dict[str, Path], budget: int, side_name: str, prime: bool
    ) -> None:
        entered.clear(), release.clear(), calls.clear(), q.reset()
        gate_f0[0] = False
        model = build_report_model(rec)
        with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, _r, _t):
            view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=budget, post=q.post)
            try:
                if prime:
                    _prime_evicted(view, rec, model, vp, q)
                else:
                    for chk in model.all_checks:
                        _load(view, rec, chk, model, vp)
                        _settle(view, q)
                calls.clear()
                gate_f0[0] = True
                assert view.zoom_view("front") is None and entered.wait(timeout=3.0)
                z_side = view.zoom_view("side")
                assert z_side is not None and not view.has_pending_zoom()
                release.set()
                _settle(view, q)
                assert view.zoom_window_count == 1 and all(n != side_name for n, _ in calls)
                assert int(z_side.zoom_photo.rgb[0, 0, 2]) in range(190, 215)
            finally:
                release.set()
                view.close()

    cv = [("candidate", f"k{i}", i, 0 if i < 2 else None, [11]) for i in range(3)]
    fb = [("candidate", "f0", 0, None, [11]), ("candidate", "f1", 1, None, [11])]
    fb.append(("candidate", "fs", 0, 0, [11]))
    fb_map = {"front": "front.avi", "side": "side_big.avi"}
    for ch, specs, vmap, vp, budget, sname, prime in (
        ("c", cv, None, {"front": fv, "side": sv}, frame_bytes * 3, "side.avi", True),
        ("e", fb, fb_map, {"front": fv, "side": sv_big}, frame_bytes, "side_big.avi", False),
    ):
        _side_case(_make_record(ch * 32, f"S{ch}", specs, videos=vmap), vp, budget, sname, prime)

    entered.clear(), release.clear(), calls.clear(), q.reset()
    gate_f0[0] = False
    specs_dc = [("candidate", f"d{i}", i, None, [11]) for i in range(3)]
    rec_dc = _make_record("d" * 32, "SDC", specs_dc, videos={"front": "front.avi"})
    m_dc, vp_dc = build_report_model(rec_dc), {"front": fv}
    with _headless_panel_env(monkeypatch) as (ev_mod, _pm, root, _r, _t):
        view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=frame_bytes * 2, post=q.post)
        try:
            _prime_evicted(view, rec_dc, m_dc, vp_dc, q)
            q.reset()
            gate_f0[0] = True
            assert view.zoom_view("front") is None and entered.wait(timeout=3.0)
            release.set()
            assert view.wait_prefetch_idle(timeout=3.0) and q.wait_posted(1, timeout=3.0)
            gate_f0[0] = False
            chks = m_dc.all_checks
            _pf_view(view, rec_dc, [chks[1], chks[0]], m_dc, vp_dc, chks[1])
            assert view.wait_prefetch_idle(timeout=3.0)
            calls.clear()
            assert view.zoom_view("front") is not None and not view.has_pending_zoom()
            assert calls == []
            q.drain()
            assert view.zoom_window_count == 1
        finally:
            release.set()
            view.close()
    _assert_no_prefetch_threads()


def test_zoom_loading_view_blocked_and_panel_messages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_colored_avi(tmp_path / "front.avi", frames=4, base_b=35, step_b=30)
    _write_colored_avi(tmp_path / "side.avi", frames=4, base_b=200, step_b=10)
    gate_target, q, msgs = ["side.avi"], _ManualQueue(), []
    entered, release, _calls = _patch_gate(monkeypatch, lambda p, _pos: p.name == gate_target[0])
    rec = _make_record("f" * 32, "SLD", [("candidate", "k0", 0, 0, [11])])
    loading_msg = "证据画面正在加载，请稍候再放大查看。"
    p_specs = [("candidate", f"p{i}", i, None, [11]) for i in range(2)]
    rec_p = _make_record("0" * 32, "SLP", p_specs, videos={"front": "front.avi"})

    with _headless_panel_env(monkeypatch) as (_ev_mod, pm, root, _r, _t):
        monkeypatch.setattr(pm.messagebox, "showinfo", lambda _t, msg, **_kw: msgs.append(msg))
        panel = pm.FeedbackResultPanel(root, post=q.post)
        try:
            panel.set_record(rec, record_dir=tmp_path)
            assert entered.wait(timeout=3.0)
            assert panel.zoom_evidence("side") is None and panel.zoom_evidence() is None
            assert panel.evidence.zoom_window_count == 0 and msgs == [loading_msg, loading_msg]
            assert q.wait_posted(1, timeout=3.0)
            q.drain()
            assert panel.evidence.boxes["front"].photo is not None
            assert panel.evidence.boxes["side"].image_label.cget("text") == "正在加载侧面画面…"
            assert panel.zoom_evidence("side") is None and panel.evidence.zoom_window_count == 0
            assert msgs[-1] == loading_msg
            zf = panel.zoom_evidence("front")
            assert zf is not None and int(zf.zoom_photo.rgb[0, 0, 2]) in range(25, 48)
            release.set()
            _settle(panel.evidence, q)
            panel.clear()
            assert panel.zoom_evidence() is None
            assert msgs[-1] == "当前检查项暂无可放大的有效证据画面。"

            entered.clear(), release.clear(), msgs.clear()
            gate_target[0] = ""
            ev = pm.EvidenceView(root, raw_cache_budget_bytes=100 * 120 * 3, post=q.post)
            panel.evidence.close()
            panel.evidence = ev
            panel.set_record(rec_p, record_dir=tmp_path)
            _settle(ev, q)
            c0, c1 = panel.check_tree.get_children()
            panel.select_check(c1)
            _settle(ev, q)
            panel.select_check(c0)
            gate_target[0] = "front.avi"
            assert panel.zoom_evidence("front") is None and ev.has_pending_zoom()
            assert entered.wait(timeout=3.0) and msgs == []
            release.set()
            _settle(ev, q)
            assert ev.zoom_window_count == 1
        finally:
            release.set()
            panel.destroy()
    _assert_no_prefetch_threads()
