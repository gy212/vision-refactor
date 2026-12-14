# -*- coding: utf-8 -*-
"""证据原帧缓存与预取协调器边界回归测试（关窗唤醒、混分辨率续批、考试改判/隔离、路径校验与视图隔离）。"""

from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from core.foundation import Cancelled
from core.media import video_source as vs_mod
from core.reporting import (
    EvidenceFramePrefetcher,
    RawFrameCache,
    build_report_model,
    evidence as report_ev_mod,
    resolve_record_identity,
    resolve_view_video_path,
    select_evidence,
)
from tests.test_exam_result_panel import _exam_check, _exam_model
from tests.test_practice_result_views import _ev_item, _fake_tk_namespace
from tests.test_result_frame_batching import (
    _headless_panel_env,
    _landmarks_two_arms,
    _make_record,
    _spy_opens,
    _write_colored_avi,
)
from tests.tk_headless_doubles import active_tcl_error, isolated_fake_tk_views


def _select_front_side(check: Any, catalog: Any) -> Any:
    picked: dict[str, Any] = {}
    for sel in select_evidence(check, catalog):
        if sel.view in {"front", "side"} and sel.view not in picked:
            picked[sel.view] = sel
    return picked


@pytest.mark.parametrize("action", ["close", "reset"])
def test_load_current_frames_woken_by_close_or_reset_never_opens_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, action: str
):
    """等待在途预取时触发 close() 或 reset()，唤醒后必须直接返回 None 且不得再打开视频。"""
    front_vid = _write_colored_avi(tmp_path / "front.avi", frames=6, size=(120, 100))
    record = _make_record(
        "a" * 32,
        "S101",
        [
            ("candidate", "k0", 0, None, [11]),
            ("candidate", "k1", 1, None, [11]),
            ("candidate", "k2", 2, None, [11]),
        ],
        videos={"front": "front.avi"},
    )
    model = build_report_model(record)
    entered_prefetch = threading.Event()
    calls: list[tuple[str, list[int]]] = []
    orig_iter = vs_mod.iter_frames_at

    def gated_iter(path: Path, indices: Any, *, cancel: Any = None):
        pos_list = list(indices)
        calls.append((Path(path).name, pos_list))
        if len(pos_list) > 1:
            entered_prefetch.set()
            while cancel is not None and not cancel.cancelled:
                threading.Event().wait(0.01)
            if cancel is not None:
                cancel.raise_if_cancelled()
        yield from orig_iter(path, pos_list, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", gated_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", gated_iter)

    prefetcher = EvidenceFramePrefetcher()
    try:
        path0, key0 = prefetcher.resolve_target(
            record, "front", 0, None, video_paths={"front": front_vid}
        )
        assert path0 is not None and key0 is not None
        prefetcher.load_current_frames({"front": (path0, key0)}, record_identity=key0[0])
        assert prefetcher.schedule_checks(
            record,
            model.all_checks,
            model.evidence_catalog,
            None,
            views=("front",),
            select_views=_select_front_side,
            video_paths={"front": front_vid},
            current_check_id=model.all_checks[0].id,
        )
        assert entered_prefetch.wait(timeout=3.0)

        path2, key2 = prefetcher.resolve_target(
            record, "front", 2, None, video_paths={"front": front_vid}
        )
        assert path2 is not None and key2 is not None

        waiter_out: dict[str, Any] = {}
        waiter_started = threading.Event()

        def _waiter() -> None:
            waiter_started.set()
            waiter_out["res"] = prefetcher.load_current_frames(
                {"front": (path2, key2)}, record_identity=key2[0]
            )

        t = threading.Thread(target=_waiter)
        t.start()
        assert waiter_started.wait(timeout=2.0)
        # 稍等进入 _cond.wait()
        threading.Event().wait(0.05)
        calls_before = len(calls)

        if action == "close":
            prefetcher.close(timeout=2.0)
        else:
            prefetcher.reset()

        t.join(timeout=3.0)
        assert not t.is_alive()
        assert waiter_out["res"] == ({"front": None}, False)
        assert len(calls) == calls_before
        if action == "close":
            assert prefetcher.get_raw_for_zoom(path2, key2) is None
            assert len(calls) == calls_before
    finally:
        prefetcher.close(timeout=2.0)


def test_mixed_resolution_tight_budget_continuation_is_forward_only_without_thrash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """紧预算混分辨率（front 36KB / side 360KB, 预算 500KB）：续批不得回卷重读已看项或驱逐未看项。"""
    front_vid = _write_colored_avi(tmp_path / "front.avi", frames=8, size=(120, 100))
    side_vid = _write_colored_avi(tmp_path / "side.avi", frames=8, size=(400, 300))
    calls = _spy_opens(monkeypatch)

    record = _make_record(
        "b" * 32,
        "S102",
        [
            ("candidate", "k0", 1, None, [11]),
            ("candidate", "k1", 2, 2, [11]),
            ("candidate", "k2", 3, 3, [11]),
            ("candidate", "k3", 4, 4, [11]),
            ("candidate", "k4", 5, 5, [11]),
        ],
    )
    model = build_report_model(record)
    budget = 500_000

    with _headless_panel_env(monkeypatch) as (ev_mod, _panel_mod, root, _rendered, _threads):
        view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=budget)
        checks = model.all_checks
        vpaths = {"front": front_vid, "side": side_vid}

        view.load_frames(record, checks[0], model.evidence_catalog, None, video_paths=vpaths)
        view.prefetch_checks(
            record,
            checks,
            model.evidence_catalog,
            None,
            video_paths=vpaths,
            current_check_id=checks[0].id,
        )
        assert view.wait_prefetch_idle(timeout=5.0)
        assert view.raw_cache_bytes <= budget

        for chk in checks[1:]:
            view.load_frames(record, chk, model.evidence_catalog, None, video_paths=vpaths)
            assert view.wait_prefetch_idle(timeout=5.0)
            assert view.raw_cache_bytes <= budget

        front_calls = [frames for name, frames in calls if name == "front.avi"]
        # 绝不回卷重读已浏览的首项 front:1，且即将浏览的 front:4/5 仅解码一次（不发生颠簸）
        assert sum(frames.count(1) for frames in front_calls) == 1
        assert sum(frames.count(4) for frames in front_calls) == 1
        assert sum(frames.count(5) for frames in front_calls) == 1
        assert len(front_calls) <= 3
        view.close()


def test_exam_mode_prefetch_respects_check_meta_overrides_and_isolates_same_run_students(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """考试模式：预取按 check_meta 改判后有效状态筛选，且同场不同考生的 cache_prefix/隔离键绝不碰撞。"""
    front_a = _write_colored_avi(tmp_path / "a_front.avi", frames=6, base_b=30, step_b=15)
    front_b = _write_colored_avi(tmp_path / "b_front.avi", frames=6, base_b=200, step_b=5)
    calls = _spy_opens(monkeypatch)
    lms = _landmarks_two_arms()

    c_overridden_pass = _exam_check(
        "stance:start:front:revoked_to_pass",
        action="stance",
        action_label="实战式",
        status="violation",
        evidence_refs=["front:1"],
    )
    c_overridden_viol = _exam_check(
        "stance:motion:front:pass_to_viol",
        action="stance",
        action_label="实战式",
        status="pass",
        evidence_refs=["front:3"],
    )
    c_unable = _exam_check(
        "stance:end:front:unable_item",
        action="stance",
        action_label="实战式",
        status="unable",
        evidence_refs=["front:5"],
    )
    catalog = {
        "front:1": _ev_item("front", 1, lms),
        "front:3": _ev_item("front", 3, lms),
        "front:5": _ev_item("front", 5, lms),
    }
    check_meta = {
        c_overridden_pass.id: {"effective_status": "pass", "applied_deduction": 0.0},
        c_overridden_viol.id: {"effective_status": "violation", "applied_deduction": 5.0},
        c_unable.id: {"effective_status": "unable", "applied_deduction": 0.0},
    }

    model_s1 = _exam_model(
        [c_overridden_pass, c_overridden_viol, c_unable],
        evidence_catalog=catalog,
    )
    model_s2 = _exam_model(
        [c_overridden_pass, c_overridden_viol, c_unable],
        evidence_catalog=catalog,
    )
    # 模拟同一 exam_run_id：两考生共享 header.record_id，但学号不同
    model_s1.header.record_id = "run_20261214"
    model_s1.header.student_id = "S001"
    model_s2.header.record_id = "run_20261214"
    model_s2.header.student_id = "S002"

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        picked = panel_mod.prioritize_visible_prefetch_checks(
            [c_overridden_pass, c_overridden_viol, c_unable],
            exam_mode=True,
            check_meta=check_meta,
        )
        assert [c.id for c in picked] == [c_overridden_viol.id, c_unable.id]

        panel = panel_mod.FeedbackResultPanel(root)
        seen_prefixes: list[str] = []
        orig_load = panel.evidence.load_frames

        def _capture_load(*args: Any, **kwargs: Any) -> Any:
            seen_prefixes.append(str(kwargs.get("cache_prefix", "")))
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(panel.evidence, "load_frames", _capture_load)

        panel.set_exam_result(model_s1, video_paths={"front": front_a}, check_meta=check_meta)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        # 默认选中 c_overridden_viol (帧 3)，后台只预取 c_unable (帧 5)，绝不误预取被改判通过的帧 1
        assert ("a_front.avi", [3]) in calls
        assert ("a_front.avi", [5]) in calls
        assert not any(1 in frames for name, frames in calls if name == "a_front.avi")

        panel.set_exam_result(model_s2, video_paths={"front": front_b}, check_meta=check_meta)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        assert len(seen_prefixes) >= 2
        assert seen_prefixes[0] != seen_prefixes[-1]
        assert resolve_record_identity({}, seen_prefixes[0]) != resolve_record_identity(
            {}, seen_prefixes[-1]
        )
        assert "S001" in seen_prefixes[0] and "S002" in seen_prefixes[-1]
        panel.destroy()


def test_resolve_view_video_path_rejects_missing_symlink_and_preserves_single_pass_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """record['videos'] 指向缺失文件、符号链接或越界路径时直接返回 None，不浪费预取字节预算。"""
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    outside = _write_colored_avi(tmp_path / "outside.avi", frames=6, size=(120, 100))
    _write_colored_avi(rec_dir / "front.avi", frames=6, size=(120, 100))
    sym_side = rec_dir / "side_link.avi"
    has_symlink = True
    try:
        sym_side.symlink_to(outside)
    except OSError:
        has_symlink = False

    rec_missing = {"videos": {"front": "front.avi", "side": "side_missing.avi"}}
    assert (
        resolve_view_video_path(rec_missing, "front", rec_dir) == (rec_dir / "front.avi").resolve()
    )
    assert resolve_view_video_path(rec_missing, "side", rec_dir) is None
    assert resolve_view_video_path({"videos": {"side": "../outside.avi"}}, "side", rec_dir) is None
    if has_symlink:
        assert (
            resolve_view_video_path({"videos": {"side": "side_link.avi"}}, "side", rec_dir) is None
        )

    calls = _spy_opens(monkeypatch)
    side_name = "side_link.avi" if has_symlink else "side_missing.avi"
    record = _make_record(
        "c" * 32,
        "S103",
        [("candidate", f"k{i}", i, i, [11]) for i in range(5)],
        videos={"front": "front.avi", "side": side_name},
    )
    model = build_report_model(record)

    with _headless_panel_env(monkeypatch) as (ev_mod, _panel_mod, root, _rendered, _threads):
        # 预算 1 MB（远小于未知视频默认 6.22 MB）：缺失/符号链接侧面绝不得进入计划拆碎正面单趟读取
        view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=1_000_000)
        checks = model.all_checks
        view.load_frames(record, checks[0], model.evidence_catalog, rec_dir)
        view.prefetch_checks(
            record, checks, model.evidence_catalog, rec_dir, current_check_id=checks[0].id
        )
        assert view.wait_prefetch_idle(timeout=5.0)
        assert calls == [("front.avi", [0]), ("front.avi", [1, 2, 3, 4])]
        assert view.boxes["front"].photo is not None
        assert view.boxes["side"].image_label.cget("text") == "原视频不可用"
        view.close()


def test_main_window_show_preview_page_cancels_prefetch_and_releases_raw_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """练习模式点击返回预览 / 再练一次时，MainWindow.show_preview_page 立即取消预取并释放原帧缓存。"""
    rec_id = "d" * 32
    rec_dir = tmp_path / rec_id
    rec_dir.mkdir()
    _write_colored_avi(rec_dir / "front.avi", frames=6, size=(120, 100))
    record = _make_record(
        rec_id,
        "S104",
        [("candidate", "k0", 0, None, [11]), ("candidate", "k1", 1, None, [11])],
        videos={"front": "front.avi"},
    )
    started = threading.Event()
    cancelled = threading.Event()
    orig_iter = vs_mod.iter_frames_at

    def gated_iter(path: Path, indices: Any, *, cancel: Any = None):
        pos_list = list(indices)
        if cancel is not None:
            started.set()
            try:
                while not cancel.cancelled:
                    threading.Event().wait(0.01)
                cancel.raise_if_cancelled()
            except Cancelled:
                cancelled.set()
                raise
        yield from orig_iter(path, pos_list, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", gated_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", gated_iter)

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        panel = panel_mod.FeedbackResultPanel(root, history_root=tmp_path)
        panel.set_record(record, record_dir=rec_dir)
        assert started.wait(timeout=3.0)
        assert panel.evidence.raw_cache_bytes > 0
        assert panel.photo_count > 0

        grid_events: list[str] = []
        fake_win = SimpleNamespace(
            result_panel=panel,
            left_container=SimpleNamespace(grid=lambda: grid_events.append("left")),
            preview=SimpleNamespace(frame=SimpleNamespace(grid=lambda: grid_events.append("prev"))),
        )
        monkeypatch.setattr(panel, "grid_remove", lambda: grid_events.append("hide_res"))
        tk_mod, _ttk_mod, _mb_mod = _fake_tk_namespace(active_tcl_error())
        main_mods = (
            "apps.tk.views.capture_panel",
            "apps.tk.views.status_panel",
            "apps.tk.views.recording_panel",
            "apps.tk.views.practice_controls",
            "apps.tk.views.practice_block",
            "apps.tk.views.preview_surface",
            "apps.tk.views.roi_overlay",
            "apps.tk.views.exam_workspace",
            "apps.tk.views.main_window",
        )
        with isolated_fake_tk_views(monkeypatch, tk_mod, *main_mods) as loaded:
            loaded[-1].MainWindow.show_preview_page(fake_win)

        assert cancelled.wait(timeout=3.0)
        assert panel.evidence.wait_prefetch_idle(timeout=3.0)
        assert grid_events == ["hide_res", "left", "prev"]
        assert panel.evidence.raw_cache_bytes == 0
        assert panel.photo_count == 0
        panel.destroy()


def test_anonymous_records_direct_switch_cancels_stale_prefetch_and_invalidates_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """无 id/学号/时间且同名动作的匿名记录直接切到另一目录时，必须取消在途预取并隔离画面。"""
    dir_a = tmp_path / "anon_a"
    dir_b = tmp_path / "anon_b"
    dir_a.mkdir()
    dir_b.mkdir()
    _write_colored_avi(dir_a / "front.avi", frames=6, base_b=30, step_b=5, size=(120, 100))
    _write_colored_avi(dir_b / "front.avi", frames=6, base_b=210, step_b=5, size=(120, 100))

    rec_a = _make_record(
        "",
        "",
        [("candidate", "k0", 0, None, [11]), ("candidate", "k1", 1, None, [11])],
        videos={"front": "front.avi"},
    )
    rec_b = _make_record(
        "",
        "",
        [("candidate", "k0", 0, None, [11]), ("candidate", "k1", 1, None, [11])],
        videos={"front": "front.avi"},
    )
    for rec in (rec_a, rec_b):
        rec.pop("id")
        rec.pop("studentId")
        rec.pop("createdAt")
    model_a = build_report_model(rec_a)
    model_b = build_report_model(rec_b)

    started_a = threading.Event()
    cancelled_a = threading.Event()
    orig_iter = vs_mod.iter_frames_at

    def slow_iter(path: Path, indices: Any, *, cancel: Any = None):
        pos_list = list(indices)
        if Path(path).parent == dir_a and cancel is not None:
            started_a.set()
            try:
                while not cancel.cancelled:
                    threading.Event().wait(0.01)
                cancel.raise_if_cancelled()
            except Cancelled:
                cancelled_a.set()
                raise
        yield from orig_iter(path, pos_list, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", slow_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", slow_iter)

    with _headless_panel_env(monkeypatch) as (ev_mod, _panel_mod, root, rendered, _threads):
        view = ev_mod.EvidenceView(root)
        # 1) 加载匿名记录 A 并启动后台预取
        view.load_frames(rec_a, model_a.all_checks[0], model_a.evidence_catalog, dir_a)
        view.prefetch_checks(
            rec_a,
            model_a.all_checks,
            model_a.evidence_catalog,
            dir_a,
            current_check_id=model_a.all_checks[0].id,
        )
        assert started_a.wait(timeout=3.0)

        # 2) 不调 clear() 直接切到同元信息、不同目录的匿名记录 B：旧预取必须立刻取消且渲染 B 的像素
        view.load_frames(rec_b, model_b.all_checks[0], model_b.evidence_catalog, dir_b)
        assert cancelled_a.wait(timeout=3.0)
        assert view.wait_prefetch_idle(timeout=3.0)
        assert rendered[-1][0, 0, 2] >= 180

        # 3) 即使切回已命中缩略图缓存的记录 A，也会同步会话取消 B 的在途预取
        started_b = threading.Event()
        cancelled_b = threading.Event()

        def slow_iter_b(path: Path, indices: Any, *, cancel: Any = None):
            if Path(path).parent == dir_b and cancel is not None:
                started_b.set()
                try:
                    while not cancel.cancelled:
                        threading.Event().wait(0.01)
                    cancel.raise_if_cancelled()
                except Cancelled:
                    cancelled_b.set()
                    raise
            yield from orig_iter(path, indices, cancel=cancel)

        monkeypatch.setattr(vs_mod, "iter_frames_at", slow_iter_b)
        monkeypatch.setattr(report_ev_mod, "iter_frames_at", slow_iter_b)
        view.prefetch_checks(
            rec_b,
            model_b.all_checks,
            model_b.evidence_catalog,
            dir_b,
            current_check_id=model_b.all_checks[0].id,
        )
        assert started_b.wait(timeout=3.0)
        view.load_frames(rec_a, model_a.all_checks[0], model_a.evidence_catalog, dir_a)
        assert cancelled_b.wait(timeout=3.0)
        view.close()


def test_raw_frame_cache_blocks_preexisting_view_mutation_and_keeps_readonly_zero_copy():
    """外部已持有的写视图不能篡改已入缓存的原帧；独占只读帧直接零拷贝入缓存。"""
    cache = RawFrameCache(max_bytes=1024 * 1024)
    key1 = ("rec1", ("front.mp4", 10, 1), 0)
    key2 = ("rec1", ("front.mp4", 10, 1), 1)
    key3 = ("rec1", ("front.mp4", 10, 1), 2)

    # 1) 写入前已有可写视图：改写旧视图绝不能污染缓存内原帧
    arr = np.full((16, 16, 3), 77, dtype=np.uint8)
    alias = arr[:]
    assert cache.put(key1, arr)
    alias[:] = 0
    cached1 = cache.get(key1)
    assert cached1 is not None and not cached1.flags.writeable
    assert int(cached1[0, 0, 0]) == 77

    # 2) 传入只读切片视图但父数组仍可写：修改父数组也不能污染缓存内原帧
    parent = np.full((16, 16, 3), 55, dtype=np.uint8)
    ro_slice = parent[:]
    ro_slice.setflags(write=False)
    assert cache.put(key2, ro_slice)
    parent[:] = 9
    cached2 = cache.get(key2)
    assert cached2 is not None and not cached2.flags.writeable
    assert int(cached2[0, 0, 0]) == 55

    # 3) 热路径：独占且已置只读的原帧（base is None）零拷贝入缓存
    owned_ro = np.full((16, 16, 3), 88, dtype=np.uint8)
    owned_ro.setflags(write=False)
    assert cache.put(key3, owned_ro)
    assert cache.get(key3) is owned_ro
