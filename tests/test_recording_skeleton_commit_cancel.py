# -*- coding: utf-8 -*-
"""录后骨架提交与关窗取消一致性回归（PR #112 P0-1）：验证 fsync、占用重试、单路已替换及临界点前后
的取消与落盘原子一致性，确保可回滚阶段完整恢复双路原片且零备份残留，越过临界点后终态真实反映提交结果。"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import core.foundation.atomic_io as atomic_io
import core.pose.annotate as annotate_mod
import core.pose.pair_extract as pair_extract
import core.recording.skeleton as skeleton_mod
from core.foundation.tasks import CancelToken
from core.media import open_recording_writer
from core.pose import EngineSpec
from core.recording import (
    FinishedSegment,
    ProcessingPlan,
    RenderSkeleton,
    ResultSpec,
    SegmentFinalizer,
    SegmentMeta,
    SegmentRef,
    SegmentUpdate,
    StepDeps,
    ViewRecording,
    dual_segment_steps,
    skeleton_engine,
)
from core.workflows import PlanSettings, build_segment_plan
from tests.segment_doubles import dual_segment

ENGINE = skeleton_engine("lite", False)


def _fix_abundant_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)


def _make_dual_job(
    tmp_path: Path,
    seg_id: str,
    *,
    auto_compare: bool = False,
    record_skeleton: bool = True,
    with_compare_gate: bool = True,
):
    seg_dir = tmp_path / seg_id
    seg_dir.mkdir(parents=True, exist_ok=True)
    front = seg_dir / "front.mp4"
    side = seg_dir / "side.mp4"
    front.write_bytes(b"RAW_FRONT_ORIGINAL_BYTES_0123456789")
    side.write_bytes(b"RAW_SIDE_ORIGINAL_BYTES_9876543210")

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        actual = target.with_suffix(".avi")
        actual.write_bytes(f"SKELETON_{source.stem.upper()}_PAYLOAD".encode())
        return actual

    def transcode(path: Path, _stop: threading.Event) -> Path:
        if ".skeleton." not in path.name:
            return path
        out = path.with_suffix(".mp4")
        out.write_bytes(path.read_bytes())
        path.unlink()
        return out

    seg = dual_segment(seg_id, seg_dir, front, side)
    skel = RenderSkeleton(
        ENGINE, render=render, transcode=transcode, validator=lambda p: p.is_file()
    )
    if with_compare_gate:
        deps = StepDeps(transcode=transcode, video_validator=lambda p: p.is_file())
        steps = dual_segment_steps(
            record_skeleton=record_skeleton,
            auto_compare=auto_compare,
            deps=deps,
            skeleton=skel,
        )
    else:
        steps = (skel,)
    plan = ProcessingPlan(
        steps,
        result=ResultSpec(record_skeleton=record_skeleton, auto_compare=auto_compare),
    )
    return seg_dir, front, side, seg, plan


def _terminal_updates(updates: list[SegmentUpdate]) -> list[SegmentUpdate]:
    return [u for u in updates if u.status in {"completed", "skipped", "failed", "cancelled"}]


def _assert_clean_cancelled_raw(
    seg_dir: Path,
    front: Path,
    side: Path,
    raw_front: bytes,
    raw_side: bytes,
    updates: list[SegmentUpdate],
) -> None:
    terms = _terminal_updates(updates)
    assert len(terms) == 1
    assert terms[0].status == "cancelled" and terms[0].error_code == "app_closing"
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert front.read_bytes() == raw_front
    assert side.read_bytes() == raw_side


def test_cancel_during_first_fsync_restores_both_raw_files_and_leaves_no_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """首次 fsync 期间接受关窗取消：事务中断，两路原片逐字节保留、零备份与临时残留、终态 cancelled。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(tmp_path, "seg_fsync_cancel")
    raw_front, raw_side = front.read_bytes(), side.read_bytes()
    fsync_entered = threading.Event()
    release_fsync = threading.Event()
    in_commit = threading.Event()
    real_commit = skeleton_mod.atomic_commit_staged
    real_fsync = atomic_io.os.fsync
    commit_fsync_calls = [0]

    def mark_commit(*args, **kwargs):
        in_commit.set()
        try:
            return real_commit(*args, **kwargs)
        finally:
            in_commit.clear()

    def gated_fsync(fd: int) -> None:
        real_fsync(fd)
        if in_commit.is_set():
            commit_fsync_calls[0] += 1
            if commit_fsync_calls[0] == 1:
                assert (seg_dir / "front.skeleton.mp4").is_file()
                assert (seg_dir / "side.skeleton.mp4").is_file()
                fsync_entered.set()
                assert release_fsync.wait(3.0)

    monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", mark_commit)
    monkeypatch.setattr(atomic_io.os, "fsync", gated_fsync)
    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert fsync_entered.wait(3.0)
        finalizer.cancel_all()
        release_fsync.set()
        assert finalizer.wait_idle(3.0)
    finally:
        release_fsync.set()
        finalizer.close(2.0)

    assert commit_fsync_calls[0] == 1
    _assert_clean_cancelled_raw(seg_dir, front, side, raw_front, raw_side, updates)


@pytest.mark.parametrize("lock_phase", ["backup_dst", "replace_src"])
def test_cancel_during_permission_retry_then_unlock_restores_both_raw_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock_phase: str
) -> None:
    """替换遇 WinError 32/PermissionError 重试期间取消并随后解锁：绝不继续覆盖，两路原片逐字节恢复。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(tmp_path, f"seg_perm_{lock_phase}")
    raw_front, raw_side = front.read_bytes(), side.read_bytes()
    locked = threading.Event()
    locked.set()
    retry_hit = threading.Event()
    real_replace = atomic_io.os.replace

    def locked_replace(src, dst) -> None:
        src_p, dst_p = Path(src), Path(dst)
        hit_backup = lock_phase == "backup_dst" and src_p == front and dst_p.suffix == ".bak"
        hit_src = (
            lock_phase == "replace_src" and src_p.name == "front.skeleton.mp4" and dst_p == front
        )
        if (hit_backup or hit_src) and locked.is_set():
            retry_hit.set()
            raise PermissionError(13, "WinError 32: file in use", str(src), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", locked_replace)
    monkeypatch.setattr(atomic_io, "REPLACE_RETRIES", 20)
    monkeypatch.setattr(atomic_io, "REPLACE_RETRY_DELAY_S", 0.05)

    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert retry_hit.wait(3.0)
        finalizer.cancel_all()
        locked.clear()  # 模拟取消后立即解除文件锁：重试前必须检测取消并中止，不得趁机覆盖原片
        assert finalizer.wait_idle(3.0)
    finally:
        locked.clear()
        finalizer.close(2.0)

    _assert_clean_cancelled_raw(seg_dir, front, side, raw_front, raw_side, updates)


def test_cancel_after_first_view_replaced_rolls_back_first_and_keeps_second_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """仅第一路已替换（备份仍在）、第二路替换前触发取消：两路均恢复原片且无 .bak/临时文件残留。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(tmp_path, "seg_after_front")
    raw_front, raw_side = front.read_bytes(), side.read_bytes()
    front_replaced = threading.Event()
    release_side = threading.Event()
    real_replace = atomic_io.os.replace

    def pause_after_front(src, dst) -> None:
        real_replace(src, dst)
        if Path(src).name == "front.skeleton.mp4" and Path(dst) == front:
            assert front.read_bytes() == b"SKELETON_FRONT_PAYLOAD"
            assert list(seg_dir.glob("_bak_*.bak"))
            front_replaced.set()
            assert release_side.wait(3.0)

    monkeypatch.setattr(atomic_io.os, "replace", pause_after_front)
    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert front_replaced.wait(3.0)
        finalizer.cancel_all()
        release_side.set()
        assert finalizer.wait_idle(3.0)
    finally:
        release_side.set()
        finalizer.close(2.0)

    _assert_clean_cancelled_raw(seg_dir, front, side, raw_front, raw_side, updates)


@pytest.mark.parametrize(
    ("auto_compare", "with_compare_gate", "expected_status"),
    [
        (False, True, "skipped"),
        (True, True, "skipped"),
        (False, False, "completed"),
    ],
)
def test_cancel_after_commit_point_publishes_committed_terminal_matching_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auto_compare: bool,
    with_compare_gate: bool,
    expected_status: str,
) -> None:
    """跨过不可回滚提交临界点（开始删备份）后触发关窗取消：终态真实反映已提交结果，不误标 cancelled。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(
        tmp_path,
        f"seg_post_commit_{auto_compare}_{with_compare_gate}",
        auto_compare=auto_compare,
        record_skeleton=True,
        with_compare_gate=with_compare_gate,
    )
    post_commit_hit = threading.Event()
    release_discard = threading.Event()
    real_unlink = Path.unlink

    def pause_on_first_backup_discard(self: Path, missing_ok: bool = False) -> None:
        if (
            self.parent == seg_dir
            and self.name.startswith("_bak_")
            and not post_commit_hit.is_set()
        ):
            post_commit_hit.set()
            assert release_discard.wait(3.0)
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", pause_on_first_backup_discard)
    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert post_commit_hit.wait(3.0)
        finalizer.cancel_all()
        release_discard.set()
        assert finalizer.wait_idle(3.0)
    finally:
        release_discard.set()
        finalizer.close(2.0)

    terms = _terminal_updates(updates)
    assert len(terms) == 1 and terms[0].status == expected_status
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == expected_status
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert front.read_bytes() == b"SKELETON_FRONT_PAYLOAD"
    assert side.read_bytes() == b"SKELETON_SIDE_PAYLOAD"


class _DeterministicMarkerEngine:
    """离线确定性假引擎：按帧号和视角尺寸在左上角绘制高亮色块，模拟真实 annotate_video 逐帧渲染。"""

    def __init__(self) -> None:
        self.closed = False

    def annotate(self, frame: np.ndarray, *, timestamp_ms: int | None = None):
        out = frame.copy()
        out[:12, :12] = (20, 240, 240)
        return out, []

    def close(self) -> None:
        self.closed = True


def _write_test_recording_pair(base_dir: Path, stamp: str, frames: int = 8) -> FinishedSegment:
    ref = SegmentRef(stamp, ("front", "side"), SegmentMeta(base_dir))
    assert ref.directory is not None
    ref.directory.mkdir(parents=True, exist_ok=True)
    specs = {"front": (48, 64, 30), "side": (64, 48, 90)}
    videos: dict[str, ViewRecording] = {}
    for view, (w, h, base_val) in specs.items():
        writer, actual, _codec = open_recording_writer(ref.target(view), fps=30.0, size=(w, h))
        for idx in range(frames):
            img = np.full((h, w, 3), base_val + idx * 10, dtype=np.uint8)
            writer.write(img)
        writer.release()
        videos[view] = ViewRecording(actual, frames, None)
    return FinishedSegment(ref, videos, True)


def _decoded_frames_sha256(path: Path) -> tuple[int, str]:
    cap = cv2.VideoCapture(str(path))
    hasher = hashlib.sha256()
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hasher.update(frame.tobytes())
        count += 1
    cap.release()
    return count, hasher.hexdigest()


def test_real_8frame_dual_pipeline_fsync_cancel_keeps_raw_and_normal_matches_h264(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端双路 8 帧真实录像→初次 H.264 转码→骨架渲染→二次转码：fsync 取消保双原片，正常成片逐帧一致。"""
    _fix_abundant_resources(monkeypatch)
    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _DeterministicMarkerEngine())

    # 1. 首次 skeleton 提交 fsync 期间取消：在 ValidateVideos 后快照初转原始 MP4，验证取消后逐字节零变动
    seg_cancel = _write_test_recording_pair(tmp_path / "cancel_run", "20261214_100000_000001", 8)
    plan_cancel = build_segment_plan(
        seg_cancel, PlanSettings(record_skeleton=True, auto_compare=False)
    )
    seg_dir = seg_cancel.directory
    assert seg_dir is not None
    raw_snapshots: dict[str, bytes] = {}
    in_commit = threading.Event()
    fsync_hit = threading.Event()
    release_fsync = threading.Event()
    real_commit = skeleton_mod.atomic_commit_staged
    real_fsync = atomic_io.os.fsync

    def on_update_cancel(update: SegmentUpdate) -> None:
        updates_cancel.append(update)
        if update.status == "rendering":
            raw_snapshots["front"] = (seg_dir / "front.mp4").read_bytes()
            raw_snapshots["side"] = (seg_dir / "side.mp4").read_bytes()

    def mark_commit(*args, **kwargs):
        in_commit.set()
        try:
            return real_commit(*args, **kwargs)
        finally:
            in_commit.clear()

    def hook_fsync_during_render(fd: int) -> None:
        real_fsync(fd)
        if in_commit.is_set() and not fsync_hit.is_set():
            assert (seg_dir / "front.skeleton.mp4").is_file()
            assert (seg_dir / "side.skeleton.mp4").is_file()
            fsync_hit.set()
            assert release_fsync.wait(5.0)

    monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", mark_commit)
    monkeypatch.setattr(atomic_io.os, "fsync", hook_fsync_during_render)
    updates_cancel: list[SegmentUpdate] = []
    pool_cancel = SegmentFinalizer(on_update=on_update_cancel)
    try:
        assert pool_cancel.submit(seg_cancel, plan_cancel)
        assert fsync_hit.wait(30.0)
        pool_cancel.cancel_all()
        release_fsync.set()
        assert pool_cancel.wait_idle(10.0)
    finally:
        release_fsync.set()
        pool_cancel.close(5.0)
    monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", real_commit)
    monkeypatch.setattr(atomic_io.os, "fsync", real_fsync)

    _assert_clean_cancelled_raw(
        seg_dir,
        seg_dir / "front.mp4",
        seg_dir / "side.mp4",
        raw_snapshots["front"],
        raw_snapshots["side"],
        updates_cancel,
    )

    # 2. 正常完成：并行模式 vs 顺序模式均交付有效 8 帧 H.264 MP4，文件与全部解码帧 SHA-256 完全一致
    outputs: dict[str, dict[str, tuple[str, int, str]]] = {}
    for mode, cpus in (("parallel", 8), ("sequential", 1)):
        monkeypatch.setattr(os, "cpu_count", lambda c=cpus: c)
        seg_ok = _write_test_recording_pair(tmp_path / f"ok_{mode}", "20261214_100000_000002", 8)
        plan_ok = build_segment_plan(seg_ok, PlanSettings(record_skeleton=True, auto_compare=False))
        ok_updates: list[SegmentUpdate] = []
        pool_ok = SegmentFinalizer(on_update=ok_updates.append)
        try:
            assert pool_ok.submit(seg_ok, plan_ok)
            assert pool_ok.wait_idle(30.0)
        finally:
            pool_ok.close(5.0)
        assert _terminal_updates(ok_updates)[-1].status == "skipped"
        ok_dir = seg_ok.directory
        assert ok_dir is not None
        assert sorted(p.name for p in ok_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
        outputs[mode] = {}
        for view in ("front", "side"):
            mp4 = ok_dir / f"{view}.mp4"
            file_sha = hashlib.sha256(mp4.read_bytes()).hexdigest()
            cnt, frames_sha = _decoded_frames_sha256(mp4)
            assert cnt == 8
            outputs[mode][view] = (file_sha, cnt, frames_sha)

    assert outputs["parallel"] == outputs["sequential"]
    assert outputs["parallel"]["front"][0] != hashlib.sha256(raw_snapshots["front"]).hexdigest()
    assert outputs["parallel"]["side"][0] != hashlib.sha256(raw_snapshots["side"]).hexdigest()
