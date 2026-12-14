# -*- coding: utf-8 -*-
"""练考结果页跨检查项批量取帧、原帧字节预算缓存、跨考生隔离、关窗清理与 HTML 共用回归测试。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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
    iter_planned_evidence_frames,
    plan_chunked_video_reads,
    plan_video_frame_reads,
    render_html_report,
    resolve_record_identity,
    resolve_video_identity,
)
from tests.test_exam_result_panel import _exam_check, _exam_model
from tests.test_practice_result_views import (
    _PANEL_MODS,
    _chk,
    _detail,
    _ev_item,
    _fake_tk_namespace,
    _subclass,
)
from tests.tk_headless_doubles import active_tcl_error, isolated_fake_tk_views


def _write_colored_avi(
    path: Path,
    *,
    frames: int = 8,
    base_b: int = 20,
    step_b: int = 25,
    size: tuple[int, int] = (120, 100),
) -> Path:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    assert writer.isOpened()
    for idx in range(frames):
        b_val = min(250, base_b + idx * step_b)
        writer.write(np.full((h, w, 3), (b_val, 60, 80), dtype=np.uint8))
    writer.release()
    return path


def _landmarks_two_arms() -> list[list[float]]:
    lms = [[0.05, 0.05, 0.0, 1.0] for _ in range(33)]
    lms[11] = [0.25, 0.30, 0.0, 1.0]
    lms[13] = [0.25, 0.50, 0.0, 1.0]
    lms[15] = [0.25, 0.70, 0.0, 1.0]
    lms[12] = [0.85, 0.30, 0.0, 1.0]
    lms[14] = [0.85, 0.50, 0.0, 1.0]
    lms[16] = [0.85, 0.70, 0.0, 1.0]
    return lms


def _make_record(
    rec_id: str,
    student_id: str,
    check_specs: list[tuple[str, str, int, int | None, list[int]]],
    *,
    lms: list[list[float]] | None = None,
    videos: dict[str, str] | None = None,
) -> dict[str, Any]:
    pts = lms or _landmarks_two_arms()
    checks: list[dict[str, Any]] = []
    evidence_by_ref: dict[str, dict[str, Any]] = {}
    for idx, (status, code, f_frame, s_frame, joints) in enumerate(check_specs):
        cid = f"front_straight:motion:front:{code}_{idx}"
        spec = (
            "front_straight",
            "前手直拳",
            "motion",
            "动作过程",
            f"{code}_{idx}",
            f"检查项{idx}",
            "前手",
            status,
            f"依据说明{idx}",
        )
        chk = _chk(spec)
        chk["id"] = cid
        refs = [f"front:{f_frame}"]
        details = [_detail(f"front:{f_frame}", cid, rep=1, joints=joints)]
        evidence_by_ref[f"front:{f_frame}"] = _ev_item("front", f_frame, pts)
        if s_frame is not None:
            refs.append(f"side:{s_frame}")
            details.append(
                _detail(
                    f"side:{s_frame}",
                    cid,
                    purpose="reference",
                    ref_for=f"front:{f_frame}",
                    rep=1,
                    joints=joints,
                )
            )
            evidence_by_ref[f"side:{s_frame}"] = _ev_item("side", s_frame, pts)
        chk["evidence"] = refs
        chk["evidenceDetails"] = details
        checks.append(chk)
    return {
        "schemaVersion": 1,
        "id": rec_id,
        "studentId": student_id,
        "studentName": f"学员{student_id}",
        "action": "step_straight_combo",
        "stance": "left",
        "createdAt": "2026-12-14T10:00:00Z",
        "expiresAt": "2026-12-28T10:00:00Z",
        "revision": 1,
        "videos": videos if videos is not None else {"front": "front.avi", "side": "side.avi"},
        "result": {
            "schemaVersion": 1,
            "action": "step_straight_combo",
            "stance": "left",
            "backend": "mediapipe",
            "needsRerecord": False,
            "checks": checks,
            "evidence": list(evidence_by_ref.values()),
            "reviewHistory": [],
        },
    }


@contextmanager
def _headless_panel_env(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, Any, Any, list[np.ndarray], list[threading.Thread]]]:
    rendered: list[np.ndarray] = []
    photo_threads: list[threading.Thread] = []

    def _fake_photo(img, **_kw):
        photo_threads.append(threading.current_thread())
        arr = np.asarray(img).copy()
        rendered.append(arr)
        return SimpleNamespace(width=img.width, height=img.height, rgb=arr)

    tk_mod, _ttk_mod, _mb_mod = _fake_tk_namespace(active_tcl_error())
    with isolated_fake_tk_views(
        monkeypatch, tk_mod, *_PANEL_MODS, photo_image_factory=_fake_photo
    ) as mods:
        ev_mod = mods[7]
        panel_mod = mods[-1]
        root = _subclass("frame")(None)
        yield ev_mod, panel_mod, root, rendered, photo_threads


def _spy_opens(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[int]]]:
    calls: list[tuple[str, list[int]]] = []
    orig_iter = vs_mod.iter_frames_at

    def spy_iter(path, indices, *, cancel=None):
        pos_list = list(indices)
        calls.append((Path(path).name, pos_list))
        return orig_iter(path, pos_list, cancel=cancel)

    def forbid_seek(*_a, **_k):
        raise AssertionError("批量结果页禁止退回随机寻帧 read_frame_at")

    monkeypatch.setattr(vs_mod, "iter_frames_at", spy_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", spy_iter)
    monkeypatch.setattr(vs_mod, "read_frame_at", forbid_seek)
    monkeypatch.setattr(report_ev_mod, "read_frame_at", forbid_seek)
    return calls


def test_planner_and_chunked_reads_dedup_sort_and_skip_oversized(tmp_path: Path):
    vid = _write_colored_avi(tmp_path / "front.avi", frames=8)
    side = tmp_path / "side.avi"
    plan = plan_video_frame_reads([(vid, 5), (side, 2), (vid, 1), (vid, 5), (vid, -1), (side, 0)])
    assert [(t.video_path, t.frame_indices) for t in plan] == [
        (vid, (1, 5)),
        (side, (0, 2)),
    ]

    # 按字节预算分批，且已知单帧超预算的视频被安全跳过
    chunks = plan_chunked_video_reads(
        [(vid, 4), (vid, 1), (vid, 3), (vid, 2), (vid, 1)],
        max_bytes=200,
        bytes_per_video={vid: 90},
    )
    assert [[(t.video_path, t.frame_indices) for t in ch] for ch in chunks] == [
        [(vid, (1, 4))],
        [(vid, (2, 3))],
    ]
    assert plan_chunked_video_reads([(vid, 0)], max_bytes=50, bytes_per_video={vid: 90}) == ()
    assert plan_chunked_video_reads([(vid, 0)], max_bytes=0) == ()


def test_raw_frame_cache_lru_readonly_protection_and_identity_isolation(tmp_path: Path):
    vid = _write_colored_avi(tmp_path / "v.avi", frames=3)
    id1 = resolve_video_identity(vid)
    # 同路径文件覆写（字节或 mtime 变化）须产生新视频身份
    _write_colored_avi(vid, frames=6, base_b=100)
    id2 = resolve_video_identity(vid)
    assert id1 != id2

    rec_a = resolve_record_identity({"id": "a" * 32, "studentId": "S1"})
    rec_b = resolve_record_identity({"id": "a" * 32, "studentId": "S2"})
    assert rec_a != rec_b

    arr0 = np.full((10, 10, 3), 10, dtype=np.uint8)  # 300 bytes
    arr1 = np.full((10, 10, 3), 20, dtype=np.uint8)
    arr2 = np.full((10, 10, 3), 30, dtype=np.uint8)
    big = np.full((20, 20, 3), 40, dtype=np.uint8)  # 1200 bytes > 600

    cache = RawFrameCache(max_bytes=600)
    k0, k1, k2, kbig = (rec_a, id1, 0), (rec_a, id1, 1), (rec_a, id1, 2), (rec_a, id1, 3)
    assert cache.put(k0, arr0) is True
    assert cache.put(k1, arr1) is True
    assert cache.total_bytes == 600 and len(cache) == 2

    # 缓存原帧设为只读，防调用方误改污染缓存
    got0 = cache.get(k0)
    assert got0 is not None and not got0.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        got0[0, 0, 0] = 99

    # 刚才 get(k0) 令 k0 成为 MRU，插入 k2 时驱逐 LRU k1 且绝不驱逐受保护键
    assert cache.put(k2, arr2, evict=False) is False
    assert cache.put(k2, arr2, evict=True, protected=(k0,)) is True
    assert cache.contains(k0) and cache.contains(k2) and not cache.contains(k1)
    assert cache.total_bytes == 600

    # 单帧超预算被拒收，总字节绝不超限
    assert cache.put(kbig, big) is False
    assert cache.total_bytes <= cache.max_bytes
    cache.clear()
    assert cache.total_bytes == 0 and len(cache) == 0


def test_result_panel_current_item_first_and_single_extra_pass_per_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _write_colored_avi(tmp_path / "front.avi", frames=10, base_b=15, step_b=20)
    _write_colored_avi(tmp_path / "side.avi", frames=10, base_b=25, step_b=20)
    calls = _spy_opens(monkeypatch)

    record = _make_record(
        "a" * 32,
        "S001",
        [
            ("candidate", "c0", 1, 1, [11, 13, 15]),
            ("candidate", "c1", 4, 3, [11, 13, 15]),
            ("candidate", "c2", 7, 6, [12, 14, 16]),
            ("unable", "u3", 2, 5, [11, 13]),
            ("unable", "u4", 4, 8, [12, 14]),
        ],
    )
    main_thread = threading.current_thread()

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, rendered, photo_threads):
        panel = panel_mod.FeedbackResultPanel(root)
        icons_count = len(rendered)
        panel.set_record(record, record_dir=tmp_path)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)

        # 首项优先读取 [1]，其余项每路至多一趟按升序合并读完 [2, 4, 7] / [3, 5, 6, 8]
        front_calls = [indices for name, indices in calls if name == "front.avi"]
        side_calls = [indices for name, indices in calls if name == "side.avi"]
        assert front_calls == [[1], [2, 4, 7]]
        assert side_calls == [[1], [3, 5, 6, 8]]

        # 依次点击其余所有检查项与二次复看：零额外视频打开
        calls_after_prefetch = len(calls)
        all_ids = list(panel.check_tree.get_children())
        assert len(all_ids) == 5
        for _round in range(2):
            for cid in all_ids:
                panel.select_check(cid)
                assert panel.evidence.has_zoomable_frames()
        assert len(calls) == calls_after_prefetch

        # PhotoImage 创建严格全部发生在主线程，后台预取线程不触碰任何 Tk 对象
        assert photo_threads and all(t is main_thread for t in photo_threads)
        assert panel.photo_count == 10
        assert len(rendered) - icons_count == 10  # 5 项 × 正侧 2 张；复看全命中 PhotoImage 缓存
        panel.destroy()


def test_exam_mode_multi_action_batches_per_video_without_reopen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    front_vid = _write_colored_avi(tmp_path / "front_exam.avi", frames=8)
    side_vid = _write_colored_avi(tmp_path / "side_exam.avi", frames=8)
    calls = _spy_opens(monkeypatch)
    lms = _landmarks_two_arms()

    c1 = _exam_check(
        "stance:start:front:e1",
        action="stance",
        action_label="实战式",
        evidence_refs=["front:1", "side:1"],
    )
    c2 = _exam_check(
        "front_straight:motion:front:e2",
        action="front_straight",
        action_label="前手直拳",
        evidence_refs=["front:3", "side:4"],
    )
    c3 = _exam_check(
        "front_straight:finish:front:e3",
        action="front_straight",
        action_label="前手直拳",
        status="unable",
        evidence_refs=["front:6", "side:5"],
    )
    catalog = {
        f"{v}:{f}": _ev_item(v, f, lms)
        for v, f in (
            ("front", 1),
            ("side", 1),
            ("front", 3),
            ("side", 4),
            ("front", 6),
            ("side", 5),
        )
    }
    model = _exam_model([c1, c2, c3], evidence_catalog=catalog)

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        panel = panel_mod.FeedbackResultPanel(root)
        panel.set_exam_result(model, video_paths={"front": front_vid, "side": side_vid})
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        assert [idx for name, idx in calls if name == "front_exam.avi"] == [[1], [3, 6]]
        assert [idx for name, idx in calls if name == "side_exam.avi"] == [[1], [4, 5]]

        before_browse = len(calls)
        for cid in (c2.id, c3.id, c1.id):
            panel.select_check(cid)
            assert panel.evidence.zoom_view("front") is not None
        assert len(calls) == before_browse
        panel.destroy()


def test_same_frame_different_highlights_and_zoom_reuse_raw_without_contamination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    front_vid = _write_colored_avi(tmp_path / "front.avi", frames=6, base_b=40, step_b=15)
    calls = _spy_opens(monkeypatch)
    lms = _landmarks_two_arms()

    record = _make_record(
        "b" * 32,
        "S002",
        [
            ("candidate", "left_arm", 3, None, [11, 13, 15]),
            ("candidate", "right_arm", 3, None, [12, 14, 16]),
            ("candidate", "no_hl", 3, None, []),
        ],
        lms=lms,
        videos={"front": "front.avi"},
    )
    model = build_report_model(record)

    with _headless_panel_env(monkeypatch) as (ev_mod, _panel_mod, root, rendered, _threads):
        view = ev_mod.EvidenceView(root)
        c_left, c_right, c_none = model.all_checks

        view.load_frames(
            record, c_left, model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        img_left = rendered[-1]
        view.load_frames(
            record, c_right, model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        img_right = rendered[-1]
        view.load_frames(
            record, c_none, model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        img_none = rendered[-1]

        # 三项共享同一原始帧：仅打开并解码 1 次，且各自高亮互不污染
        assert calls == [("front.avi", [3])]
        assert view.photo_count == 3

        # 关节 13 在 (x=25, y=50)，关节 14 在 (x=85, y=50)：高亮为红 (R>200, G<100)，普通点为绿 (G>180, R<130)
        def _is_red(px: np.ndarray) -> bool:
            return int(px[0]) > 200 and int(px[1]) < 100

        def _is_green(px: np.ndarray) -> bool:
            return int(px[1]) > 180 and int(px[0]) < 130

        assert _is_red(img_left[50, 25]) and _is_green(img_left[50, 85])
        assert _is_red(img_right[50, 85]) and _is_green(img_right[50, 25])
        assert _is_green(img_none[50, 25]) and _is_green(img_none[50, 85])

        # 复看左臂项并高清放大，再切右臂项并高清放大：依然 0 次重开视频，放大图精准隔离各自高亮
        view.load_frames(
            record, c_left, model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        win_left = view.zoom_view("front")
        assert win_left is not None
        zoom_left = win_left.zoom_photo.rgb

        view.load_frames(
            record, c_right, model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        win_right = view.zoom_view("front")
        assert win_right is not None
        zoom_right = win_right.zoom_photo.rgb

        assert calls == [("front.avi", [3])]
        assert _is_red(zoom_left[50, 25]) and _is_green(zoom_left[50, 85])
        assert _is_red(zoom_right[50, 85]) and _is_green(zoom_right[50, 25])

        # 验证 30 张 PhotoImage 上限保持生效
        for hl in range(35):
            extra_rec = _make_record(
                "b" * 32,
                "S002",
                [("candidate", f"h{hl}", 3, None, [hl % 33, (hl + 1) % 33])],
                lms=lms,
                videos={"front": "front.avi"},
            )
            extra_model = build_report_model(extra_rec)
            view.load_frames(
                extra_rec,
                extra_model.all_checks[0],
                extra_model.evidence_catalog,
                None,
                video_paths={"front": front_vid},
            )
        assert view.photo_count == 30
        assert calls == [("front.avi", [3])]
        view.close()


def test_byte_budget_chunks_prefetch_evicts_lru_and_preserves_zoom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    front_vid = _write_colored_avi(tmp_path / "front.avi", frames=8, size=(120, 100))
    frame_bytes = 100 * 120 * 3  # 36,000 bytes
    calls = _spy_opens(monkeypatch)

    record = _make_record(
        "c" * 32,
        "S003",
        [("candidate", f"k{i}", i, None, [11]) for i in range(6)],
        videos={"front": "front.avi"},
    )
    model = build_report_model(record)

    with _headless_panel_env(monkeypatch) as (ev_mod, _panel_mod, root, _rendered, _threads):
        # 预算恰好容纳 3 帧（首项 1 帧 + 每批预取 2 帧），绝不突破预算上限
        budget = frame_bytes * 3
        view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=budget)
        checks = model.all_checks

        view.load_frames(
            record, checks[0], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        view.prefetch_checks(
            record,
            checks,
            model.evidence_catalog,
            None,
            video_paths={"front": front_vid},
            current_check_id=checks[0].id,
        )
        assert view.wait_prefetch_idle(timeout=5.0)
        assert view.raw_cache_bytes <= budget
        assert calls == [("front.avi", [0]), ("front.avi", [1, 2])]

        # 检查项 1、2 直接命中第 1 批预取（0 次新打开）
        view.load_frames(
            record, checks[1], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        view.load_frames(
            record, checks[2], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        assert calls == [("front.avi", [0]), ("front.avi", [1, 2])]

        # 检查项 3 触发按需解码并自动续排第 2 批 [4, 5]（1 趟），同时严格遵守 3 帧字节预算
        view.load_frames(
            record, checks[3], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        assert view.wait_prefetch_idle(timeout=5.0)
        assert view.raw_cache_bytes <= budget
        assert calls == [
            ("front.avi", [0]),
            ("front.avi", [1, 2]),
            ("front.avi", [3]),
            ("front.avi", [4, 5]),
        ]

        view.load_frames(
            record, checks[4], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        view.load_frames(
            record, checks[5], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        assert calls == [
            ("front.avi", [0]),
            ("front.avi", [1, 2]),
            ("front.avi", [3]),
            ("front.avi", [4, 5]),
        ]

        # 回到已被原帧缓存驱逐的第 0 项（PhotoImage 仍命中）点击高清放大：按需单帧回读成功且像素准确
        view.load_frames(
            record, checks[0], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        zoom0 = view.zoom_view("front")
        assert zoom0 is not None
        assert zoom0.zoom_photo.rgb[0, 0, 2] in range(15, 28)
        assert view.raw_cache_bytes <= budget
        view.close()

        # 极端边界：预算小于单帧体积时，原帧缓存恒为 0 字节，但当前画面与高清放大均正常可用
        tiny_view = ev_mod.EvidenceView(root, raw_cache_budget_bytes=1024)
        tiny_view.load_frames(
            record, checks[0], model.evidence_catalog, None, video_paths={"front": front_vid}
        )
        assert tiny_view.raw_cache_bytes == 0
        assert tiny_view.zoom_view("front") is not None
        tiny_view.close()


def test_rapid_student_switch_cancels_stale_prefetch_with_zero_cross_bleed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    dir_a = tmp_path / "stu_a"
    dir_b = tmp_path / "stu_b"
    dir_a.mkdir()
    dir_b.mkdir()
    # 考生 A 为高蓝通道 (B≈220)，考生 B 为低蓝通道 (B≈25)
    _write_colored_avi(dir_a / "front.avi", frames=6, base_b=220, step_b=0)
    _write_colored_avi(dir_b / "front.avi", frames=6, base_b=25, step_b=0)

    entered_a_prefetch = threading.Event()
    release_a_prefetch = threading.Event()
    a_cancelled = threading.Event()
    orig_iter = vs_mod.iter_frames_at

    def gated_iter(path, indices, *, cancel=None):
        p = Path(path)
        pos_list = list(indices)
        # 在考生 A 后台批量预取（多帧请求）中途设栅栏，模拟快速切换考生
        if p.parent == dir_a and len(pos_list) > 1:
            entered_a_prefetch.set()
            release_a_prefetch.wait(timeout=3.0)
            try:
                for pos, frame in orig_iter(p, pos_list, cancel=cancel):
                    yield pos, frame
            except Cancelled:
                a_cancelled.set()
                raise
            return
        yield from orig_iter(p, pos_list, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", gated_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", gated_iter)

    rec_a = _make_record(
        "d" * 32,
        "STU_A",
        [("candidate", "k", i, None, [11]) for i in (1, 2, 3, 4)],
        videos={"front": "front.avi"},
    )
    rec_b = _make_record(
        "e" * 32,
        "STU_B",
        [("candidate", "k", i, None, [11]) for i in (1, 2, 3, 4)],
        videos={"front": "front.avi"},
    )

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        panel = panel_mod.FeedbackResultPanel(root)
        panel.set_record(rec_a, record_dir=dir_a)
        assert entered_a_prefetch.wait(timeout=3.0)

        # 在考生 A 后台预取卡在中途时立即切到考生 B，随后放行考生 A 的后台解码
        panel.set_record(rec_b, record_dir=dir_b)
        release_a_prefetch.set()
        assert a_cancelled.wait(timeout=3.0)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)

        # 遍历考生 B 全部检查项与高清放大：每一张像素都严格来自考生 B (B≈25)，零考生 A (B≈220) 串图
        for cid in panel.check_tree.get_children():
            panel.select_check(cid)
            photo = panel.evidence.boxes["front"].photo
            assert photo is not None
            assert photo.rgb[0, 0, 2] in range(18, 35)
            zoom = panel.evidence.zoom_view("front")
            assert zoom is not None and zoom.zoom_photo.rgb[0, 0, 2] in range(18, 35)
        # 考试模式同 record_id 快速切考生：同样彻底隔离原帧与缩略图缓存
        m_a = _exam_model(
            [
                _exam_check(
                    "stance:start:front:e1",
                    action="stance",
                    action_label="实战式",
                    evidence_refs=["front:1"],
                )
            ],
            evidence_catalog={"front:1": _ev_item("front", 1, _landmarks_two_arms())},
        )
        m_b = _exam_model(
            [
                _exam_check(
                    "stance:start:front:e1",
                    action="stance",
                    action_label="实战式",
                    evidence_refs=["front:1"],
                )
            ],
            evidence_catalog={"front:1": _ev_item("front", 1, _landmarks_two_arms())},
        )
        panel.set_exam_result(m_a, video_paths={"front": dir_a / "front.avi"})
        assert panel.evidence.boxes["front"].photo.rgb[0, 0, 2] in range(210, 230)
        panel.set_exam_result(m_b, video_paths={"front": dir_b / "front.avi"})
        assert panel.evidence.boxes["front"].photo.rgb[0, 0, 2] in range(18, 35)
        panel.destroy()

        # 直接复用同一 EvidenceView 不调 clear() 切记录：按 (record_identity, video_identity, frame) 隔离
        ev_mod = _ev_mod
        view = ev_mod.EvidenceView(root)
        model_a = build_report_model(rec_a)
        model_b = build_report_model(rec_b)
        view.load_frames(rec_a, model_a.all_checks[0], model_a.evidence_catalog, dir_a)
        assert view.boxes["front"].photo.rgb[0, 0, 2] in range(210, 230)
        view.load_frames(rec_b, model_b.all_checks[0], model_b.evidence_catalog, dir_b)
        assert view.boxes["front"].photo.rgb[0, 0, 2] in range(18, 35)
        view.close()


def test_window_close_cancels_and_joins_prefetch_with_zero_leaked_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _write_colored_avi(tmp_path / "front.avi", frames=6)
    entered = threading.Event()
    cancelled_seen = threading.Event()
    orig_iter = vs_mod.iter_frames_at

    def blocking_iter(path, indices, *, cancel=None):
        pos_list = list(indices)
        if len(pos_list) > 1 and cancel is not None:
            entered.set()
            cancel.wait(timeout=5.0)
            if cancel.cancelled:
                cancelled_seen.set()
                cancel.raise_if_cancelled()
        yield from orig_iter(path, pos_list, cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", blocking_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", blocking_iter)

    record = _make_record(
        "f" * 32,
        "S009",
        [("candidate", "k", i, None, [11]) for i in (1, 2, 3, 4)],
        videos={"front": "front.avi"},
    )

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        panel = panel_mod.FeedbackResultPanel(root)
        panel.set_record(record, record_dir=tmp_path)
        assert entered.wait(timeout=3.0)

        panel.destroy()
        assert cancelled_seen.is_set()
        assert panel.evidence.raw_cache_bytes == 0
        assert panel.photo_count == 0
        leaked = [
            t for t in threading.enumerate() if "evidence-prefetch" in t.name and t.is_alive()
        ]
        assert leaked == []


def test_single_view_missing_corrupt_symlink_and_oob_degrade_locally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    front_vid = _write_colored_avi(tmp_path / "front.avi", frames=5, base_b=30, step_b=20)
    corrupt_side = tmp_path / "side_corrupt.avi"
    corrupt_side.write_bytes(b"")
    calls = _spy_opens(monkeypatch)
    lms = _landmarks_two_arms()

    c1 = _exam_check(
        "stance:start:front:ok1",
        action="stance",
        action_label="实战式",
        evidence_refs=["front:1", "side:1"],
    )
    c2 = _exam_check(
        "stance:motion:front:ok2",
        action="stance",
        action_label="实战式",
        evidence_refs=["front:3", "side:2"],
    )
    c3 = _exam_check(
        "stance:end:front:oob",
        action="stance",
        action_label="实战式",
        status="unable",
        evidence_refs=["front:99", "side:3"],
    )
    catalog = {
        f"{v}:{f}": _ev_item(v, f, lms)
        for v, f in (
            ("front", 1),
            ("side", 1),
            ("front", 3),
            ("side", 2),
            ("front", 99),
            ("side", 3),
        )
    }
    model = _exam_model([c1, c2, c3], evidence_catalog=catalog)

    with _headless_panel_env(monkeypatch) as (_ev_mod, panel_mod, root, _rendered, _threads):
        # 1) 侧面文件损坏（0 字节）：正面正常显示与预取，侧面局部降级且不反复重开损坏文件
        panel = panel_mod.FeedbackResultPanel(root)
        panel.set_exam_result(model, video_paths={"front": front_vid, "side": corrupt_side})
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        side_opens_after_first = sum(1 for name, _ in calls if name == "side_corrupt.avi")

        assert panel.evidence.boxes["front"].photo is not None
        assert panel.evidence.boxes["side"].image_label.cget("text") == "原视频不可用或无法解码"

        panel.select_check(c2.id)
        assert panel.evidence.boxes["front"].photo is not None
        assert panel.evidence.boxes["side"].image_label.cget("text") == "原视频不可用或无法解码"

        # 越界帧号局部降级，不拖垮同视频其余有效帧，且损坏视频不再重复打开
        panel.select_check(c3.id)
        assert panel.evidence.boxes["front"].image_label.cget("text") == "原视频不可用或无法解码"
        assert panel.evidence.boxes["side"].image_label.cget("text") == "原视频不可用或无法解码"
        assert sum(1 for name, _ in calls if name == "side_corrupt.avi") == side_opens_after_first

        # 2) 单侧缺失视频 + 符号链接安全拒绝
        sym_side = tmp_path / "side_link.avi"
        try:
            sym_side.symlink_to(front_vid)
        except OSError:
            sym_side = tmp_path / "side_missing.avi"
        panel.set_exam_result(model, video_paths={"front": front_vid, "side": sym_side})
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        assert panel.evidence.boxes["front"].photo is not None
        assert panel.evidence.boxes["side"].image_label.cget("text") == "原视频不可用"
        panel.destroy()


def test_html_export_reuses_shared_l4_planner_single_pass_and_highlight_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    rec_id = "2" * 32
    rec_dir = tmp_path / rec_id
    rec_dir.mkdir(parents=True)
    _write_colored_avi(rec_dir / "front.avi", frames=8, base_b=30, step_b=20)
    _write_colored_avi(rec_dir / "side.avi", frames=8, base_b=40, step_b=20)
    calls = _spy_opens(monkeypatch)

    record = _make_record(
        rec_id,
        "S011",
        [
            ("candidate", "a", 2, 2, [11, 13, 15]),
            ("candidate", "b", 2, 5, [12, 14, 16]),
            ("unable", "c", 6, 5, [11, 12]),
        ],
    )
    html = render_html_report(record, history_root=tmp_path)
    uris = re.findall(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", html)
    assert len(uris) == 6
    # 每路视频严格单趟升序打开 1 次
    assert sorted(calls) == [("front.avi", [2, 6]), ("side.avi", [2, 5])]
    # 同一帧 front:2 叠加不同关节产出不同 JPEG
    assert uris[0] != uris[2]

    # 校验预取协调器独立闭环（不依赖 Tk）：创建 → 命中 → 重置 → 关闭
    prefetcher = EvidenceFramePrefetcher(max_bytes=1024 * 1024)
    planned = list(
        iter_planned_evidence_frames(plan_video_frame_reads([(rec_dir / "front.avi", 2)]))
    )
    assert len(planned) == 1 and planned[0][1] == 2
    prefetcher.reset()
    prefetcher.close()
