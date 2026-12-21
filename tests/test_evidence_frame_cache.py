# -*- coding: utf-8 -*-
"""证据原帧缓存与预取协调器边界回归测试（关窗唤醒、混分辨率续批、考试改判/隔离、路径校验与视图隔离）。"""

from __future__ import annotations

import base64
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from core.foundation import Cancelled
from core.media import video_source as vs_mod
from core.reporting import (
    EvidenceFramePrefetcher,
    RawFrameCache,
    build_report_model,
    evidence as report_ev_mod,
    render_exam_html,
    resolve_record_identity,
    resolve_view_video_path,
    select_evidence,
)
from core.workflows.exam import prepare_exam_pair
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
def test_request_frames_cancelled_by_close_or_reset_never_opens_video_or_delivers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, action: str
):
    """在途预取被订阅期间触发 close() 或 reset()，必须立即取消任务、零重开视频且零过期回调。"""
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
    delivered: list[tuple[str, Any]] = []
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
        res0 = prefetcher.request_frames(
            {"front": (path0, key0)},
            record_identity=key0[0],
            current_check_id=model.all_checks[0].id,
        )
        assert res0.pending_views == frozenset({"front"})
        assert prefetcher.wait_idle(timeout=3.0)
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
        calls_before = len(calls)
        res2 = prefetcher.request_frames(
            {"front": (path2, key2)},
            record_identity=key2[0],
            on_view_ready=lambda view, frame: delivered.append((view, frame)),
        )
        assert res2.pending_views == frozenset({"front"})
        assert len(calls) == calls_before

        if action == "close":
            prefetcher.close(timeout=2.0)
        else:
            prefetcher.reset()

        assert prefetcher.wait_idle(timeout=3.0)
        assert delivered == []
        assert len(calls) == calls_before
        if action == "close":
            assert prefetcher.get_cached_raw(key2) is None
            closed_res = prefetcher.request_frames(
                {"front": (path2, key2)}, record_identity=key2[0]
            )
            assert closed_res.ready == {"front": None}
            assert closed_res.pending_views == frozenset()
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
        if cancel is not None and 1 in pos_list:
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
        panel.evidence.pump_ui_callbacks()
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
        if Path(path).parent == dir_a and cancel is not None and 1 in pos_list:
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
        view.pump_ui_callbacks()

        # 2) 不调 clear() 直接切到同元信息、不同目录的匿名记录 B：旧预取必须立刻取消且渲染 B 的像素
        view.load_frames(rec_b, model_b.all_checks[0], model_b.evidence_catalog, dir_b)
        assert cancelled_a.wait(timeout=3.0)
        assert view.wait_prefetch_idle(timeout=3.0)
        assert rendered[-1][0, 0, 2] >= 180

        # 3) 即使切回已命中缩略图缓存的记录 A，也会同步会话取消 B 的在途预取
        started_b = threading.Event()
        cancelled_b = threading.Event()

        def slow_iter_b(path: Path, indices: Any, *, cancel: Any = None):
            pos_list = list(indices)
            if Path(path).parent == dir_b and cancel is not None and 1 in pos_list:
                started_b.set()
                try:
                    while not cancel.cancelled:
                        threading.Event().wait(0.01)
                    cancel.raise_if_cancelled()
                except Cancelled:
                    cancelled_b.set()
                    raise
            yield from orig_iter(path, pos_list, cancel=cancel)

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


def _write_two_phase_video(
    path: Path,
    *,
    fourcc: str,
    head_bgr: tuple[int, int, int],
    body_bgr: tuple[int, int, int],
    head_frames: int = 15,
    total_frames: int = 90,
    fps: float = 30.0,
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (120, 100))
    assert writer.isOpened()
    for idx in range(total_frames):
        bgr = head_bgr if idx < head_frames else body_bgr
        writer.write(np.full((100, 120, 3), bgr, dtype=np.uint8))
    writer.release()
    return path


def _decode_html_images_rgb(html_text: str) -> list[np.ndarray]:
    imgs: list[np.ndarray] = []
    for raw_b64 in re.findall(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=]+)", html_text):
        buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        assert bgr is not None
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return imgs


def _is_blue_rgb(rgb: np.ndarray) -> bool:
    r, g, b = (int(v) for v in rgb[2, 2])
    return b >= 165 and r <= 75 and g <= 90


def _is_green_rgb(rgb: np.ndarray) -> bool:
    r, g, b = (int(v) for v in rgb[2, 2])
    return g >= 165 and r <= 75 and b <= 90


def _is_red_rgb(rgb: np.ndarray) -> bool:
    r, g, b = (int(v) for v in rgb[2, 2])
    return r >= 165 and g <= 75 and b <= 75


def test_missing_exam_clip_never_falls_back_to_unclipped_original_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """P1-1：考试裁片缺失时，首项/预取/放大与 HTML 均不得退回时间起点不同的未裁原片。"""
    seg_dir = tmp_path / "seg_exam"
    seg_dir.mkdir()
    red_head = (15, 15, 235)  # 前 15 帧（0.5s）：亮红，代表被裁掉的未裁原片开头
    blue_front = (235, 25, 15)  # 裁后正面：亮蓝
    green_side = (25, 225, 15)  # 裁后侧面：亮绿
    orig_front = _write_two_phase_video(
        seg_dir / "front.mp4", fourcc="mp4v", head_bgr=red_head, body_bgr=blue_front
    )
    orig_side = _write_two_phase_video(
        seg_dir / "side.avi", fourcc="MJPG", head_bgr=red_head, body_bgr=green_side
    )
    clip = prepare_exam_pair(
        orig_front,
        orig_side,
        front_frames=90,
        side_frames=90,
        out_dir=seg_dir,
        trim_head_s=0.5,
        trim_tail_s=0.0,
        use_pixel_energy=False,
    )
    assert clip.trim_start == 15
    assert clip.front_path.is_file() and clip.side_path.is_file()

    # 3 个检查项均引用裁片第 2/5/8 帧（对应原片第 17/20/23 帧，绝非原片亮红的 2/5/8 帧）
    lms = _landmarks_two_arms()
    checks = [
        _exam_check(
            f"stance:motion:front:k{idx}",
            action="stance",
            action_label="实战式",
            evidence_refs=[f"front:{f_idx}", f"side:{f_idx}"],
        )
        for idx, f_idx in enumerate((2, 5, 8))
    ]
    catalog = {
        f"{view}:{f_idx}": _ev_item(view, f_idx, lms)
        for f_idx in (2, 5, 8)
        for view in ("front", "side")
    }
    model = _exam_model(checks, evidence_catalog=catalog)
    model.candidate_checks = list(checks)
    vpaths = {"front": str(clip.front_path), "side": str(clip.side_path)}
    calls = _spy_opens(monkeypatch)

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        panel = panel_mod.FeedbackResultPanel(root)

        # 1) 双侧裁片完整：正蓝侧绿，批量每路 2 次打开（首项 + 其余单趟），不触碰原片
        panel.set_exam_result(model, video_paths=vpaths, video_dir=seg_dir)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        base_front_title = panel.evidence.boxes["front"].title_var.get()
        base_front_rgb = panel.evidence.boxes["front"].photo.rgb.copy()
        base_side_title = panel.evidence.boxes["side"].title_var.get()
        base_side_rgb = panel.evidence.boxes["side"].photo.rgb.copy()
        assert _is_blue_rgb(base_front_rgb) and _is_green_rgb(base_side_rgb)
        for chk in checks[1:]:
            panel.select_check(chk.id)
            assert _is_blue_rgb(panel.evidence.boxes["front"].photo.rgb)
            assert _is_green_rgb(panel.evidence.boxes["side"].photo.rgb)
        assert [c for c in calls if c[0] in {"front.mp4", "side.avi"}] == []
        assert sum(1 for c in calls if c[0] == clip.front_path.name) == 2
        assert sum(1 for c in calls if c[0] == clip.side_path.name) == 2

        # 2) 仅移走侧面裁片（保留 side.avi 与 front.mp4）：侧面必须降级，绝不误读亮红原片
        side_backup = tmp_path / "side_exam_backup"
        clip.side_path.rename(side_backup)
        calls.clear()
        panel.set_exam_result(model, video_paths=vpaths, video_dir=seg_dir)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        assert panel.evidence.boxes["front"].title_var.get() == base_front_title
        assert np.array_equal(panel.evidence.boxes["front"].photo.rgb, base_front_rgb)
        assert panel.evidence.boxes["side"].photo is None
        assert panel.evidence.boxes["side"].image_label.cget("text") == "原视频不可用"
        for chk in checks[1:]:
            panel.select_check(chk.id)
            assert _is_blue_rgb(panel.evidence.boxes["front"].photo.rgb)
            assert panel.evidence.boxes["side"].photo is None
            assert panel.evidence.boxes["side"].image_label.cget("text") == "原视频不可用"
        zoom_f = panel.evidence.zoom_view("front")
        zoom_s = panel.evidence.zoom_view("side")
        assert zoom_f is not None and _is_blue_rgb(zoom_f.zoom_photo.rgb)
        assert zoom_s is not None and not _is_red_rgb(zoom_s.zoom_photo.rgb)
        assert [c for c in calls if c[0] == "side.avi"] == []
        # 重载后 side_video_path 被置空或两路均置空但同目录仍有正面裁片，也绝不退回 side.avi
        assert (
            resolve_view_video_path(
                {}, "side", seg_dir, video_paths={"front": str(clip.front_path), "side": ""}
            )
            is None
        )
        assert (
            resolve_view_video_path({}, "side", seg_dir, video_paths={"front": "", "side": ""})
            is None
        )
        html_no_side = render_exam_html(model, video_paths=vpaths)
        html_imgs_no_side = _decode_html_images_rgb(html_no_side)
        assert html_imgs_no_side and all(_is_blue_rgb(img) for img in html_imgs_no_side)
        assert "原录像文件不可用" in html_no_side

        # 3) 恢复侧面裁片，移走正面裁片（保留 front.mp4）：正面必须降级，侧面保持亮绿裁片
        side_backup.rename(clip.side_path)
        front_backup = tmp_path / "front_exam_backup"
        clip.front_path.rename(front_backup)
        calls.clear()
        panel.set_exam_result(model, video_paths=vpaths, video_dir=seg_dir)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        assert panel.evidence.boxes["front"].photo is None
        assert panel.evidence.boxes["front"].image_label.cget("text") == "原视频不可用"
        assert panel.evidence.boxes["side"].title_var.get() == base_side_title
        assert np.array_equal(panel.evidence.boxes["side"].photo.rgb, base_side_rgb)
        for chk in checks[1:]:
            panel.select_check(chk.id)
            assert panel.evidence.boxes["front"].photo is None
            assert _is_green_rgb(panel.evidence.boxes["side"].photo.rgb)
        zoom_only_side = panel.evidence.zoom_view("front")
        assert zoom_only_side is not None and _is_green_rgb(zoom_only_side.zoom_photo.rgb)
        assert [c for c in calls if c[0] == "front.mp4"] == []
        assert sum(1 for c in calls if c[0] == clip.side_path.name) == 2
        html_no_front = render_exam_html(model, video_paths=vpaths)
        html_imgs_no_front = _decode_html_images_rgb(html_no_front)
        assert html_imgs_no_front and all(_is_green_rgb(img) for img in html_imgs_no_front)
        assert "原录像文件不可用" in html_no_front
        panel.destroy()

    # 4) 未指定显式来源且无任何裁片的历史兼容目录仍可沿用目录原片
    legacy_dir = tmp_path / "legacy_unclipped"
    legacy_dir.mkdir()
    leg_f = _write_colored_avi(legacy_dir / "front.avi", frames=4)
    leg_s = _write_colored_avi(legacy_dir / "side.avi", frames=4)
    assert (
        resolve_view_video_path({}, "front", legacy_dir, video_paths={"front": "", "side": ""})
        == leg_f.resolve()
    )
    assert resolve_view_video_path({}, "side", legacy_dir, video_paths=None) == leg_s.resolve()
