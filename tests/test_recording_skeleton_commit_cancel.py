# -*- coding: utf-8 -*-
"""录后骨架提交与关窗取消一致性回归（PR #112 P0-1）：验证 fsync、占用重试、单路已替换及临界点前后
的取消与落盘原子一致性，确保可回滚阶段完整恢复双路原片且零备份残留，越过临界点后终态真实反映提交结果。"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import core.foundation.atomic_io as atomic_io
import core.pose.annotate as annotate_mod
import core.pose.pair_extract as pair_extract
import core.recording.skeleton as skeleton_mod
from core.foundation.tasks import CancelToken
from core.media import ffmpeg_executable, open_recording_writer
from core.media.ffmpeg import NO_WINDOW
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
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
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


def _finalizer_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name.startswith("finalizer/")}


def _assert_no_leaked_finalizer_threads(baseline: set[threading.Thread]) -> None:
    spawned = [t for t in _finalizer_threads() if t not in baseline]
    for thread in spawned:
        thread.join(timeout=1.0)
    alive = [t.name for t in spawned if t.is_alive()]
    assert not alive, f"finalizer 线程未释放：{alive}"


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
    baseline_threads = _finalizer_threads()
    locked = threading.Event()
    locked.set()
    retry_wait_entered = threading.Event()
    cancel_unlocked = threading.Event()
    replace_lock = threading.Lock()
    replace_calls: list[tuple[Path, Path]] = []
    calls_after_cancel: list[tuple[Path, Path]] = []
    locked_attempts = [0]
    wait_calls = [0]
    real_replace = atomic_io.os.replace
    real_commit = skeleton_mod.atomic_commit_staged

    def locked_replace(src, dst) -> None:
        src_p, dst_p = Path(src), Path(dst)
        with replace_lock:
            replace_calls.append((src_p, dst_p))
            if (
                cancel_unlocked.is_set()
                and dst_p != seg_dir / "result.json"
                and src_p.suffix != ".bak"
            ):
                calls_after_cancel.append((src_p, dst_p))
            hit_backup = lock_phase == "backup_dst" and src_p == front and dst_p.suffix == ".bak"
            hit_src = (
                lock_phase == "replace_src"
                and src_p.name == "front.skeleton.mp4"
                and dst_p == front
            )
            if (hit_backup or hit_src) and locked.is_set():
                locked_attempts[0] += 1
                raise PermissionError(13, "WinError 32: file in use", str(src), str(dst))
        real_replace(src, dst)

    def gated_commit(*args, **kwargs):
        real_wait_retry = kwargs.get("wait_retry")

        def wait_retry(delay_s: float) -> None:
            wait_calls[0] += 1
            if wait_calls[0] == 1:
                return
            if wait_calls[0] == 2:
                retry_wait_entered.set()
                assert cancel_unlocked.wait(3.0)
            if real_wait_retry is not None:
                real_wait_retry(delay_s)

        kwargs["wait_retry"] = wait_retry
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(atomic_io.os, "replace", locked_replace)
    monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", gated_commit)

    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert retry_wait_entered.wait(3.0)
        finalizer.cancel_all()
        locked.clear()  # 模拟取消后立即解除文件锁：重试前必须检测取消并中止，不得趁机覆盖原片
        cancel_unlocked.set()
        assert finalizer.wait_idle(3.0)
    finally:
        locked.clear()
        cancel_unlocked.set()
        finalizer.close(2.0)

    assert locked_attempts[0] == 2
    assert calls_after_cancel == []
    if lock_phase == "replace_src":
        assert any(src.suffix == ".bak" and dst == front for src, dst in replace_calls)
    _assert_clean_cancelled_raw(seg_dir, front, side, raw_front, raw_side, updates)
    assert finalizer.idle
    assert not finalizer.submit(seg, plan)
    _assert_no_leaked_finalizer_threads(baseline_threads)


def test_transient_permission_error_retries_replace_and_commits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """替换阶段遇前两次瞬态 PermissionError 时有界重试，第三次成功提交双路骨架且无残留。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(tmp_path, "seg_perm_transient_ok")
    baseline_threads = _finalizer_threads()
    target_attempts = [0]
    real_replace = atomic_io.os.replace
    real_commit = skeleton_mod.atomic_commit_staged

    def transient_replace(src, dst) -> None:
        src_p, dst_p = Path(src), Path(dst)
        if src_p.name == "front.skeleton.mp4" and dst_p == front:
            target_attempts[0] += 1
            if target_attempts[0] <= 2:
                raise PermissionError(13, "WinError 32: file in use", str(src), str(dst))
        real_replace(src, dst)

    def fast_retry_commit(*args, **kwargs):
        kwargs["wait_retry"] = lambda _delay_s: None
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(atomic_io.os, "replace", transient_replace)
    monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", fast_retry_commit)

    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert finalizer.wait_idle(3.0)
    finally:
        finalizer.close(2.0)

    assert target_attempts[0] == 3
    terms = _terminal_updates(updates)
    assert len(terms) == 1 and terms[0].status == "skipped"
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "skipped"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert front.read_bytes() == b"SKELETON_FRONT_PAYLOAD"
    assert side.read_bytes() == b"SKELETON_SIDE_PAYLOAD"
    assert finalizer.idle
    assert not finalizer.submit(seg, plan)
    _assert_no_leaked_finalizer_threads(baseline_threads)


def test_cancel_after_first_view_replaced_rolls_back_first_and_keeps_second_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """仅第一路已替换、第二路替换前触发取消：两路均恢复原片且无任何备份或临时文件残留。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(tmp_path, "seg_after_front")
    raw_front, raw_side = front.read_bytes(), side.read_bytes()
    baseline_threads = _finalizer_threads()
    front_replaced = threading.Event()
    release_side = threading.Event()
    real_replace = atomic_io.os.replace

    def pause_after_front(src, dst) -> None:
        real_replace(src, dst)
        if Path(src).name == "front.skeleton.mp4" and Path(dst) == front:
            assert front.read_bytes() == b"SKELETON_FRONT_PAYLOAD"
            assert side.read_bytes() == raw_side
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
    assert finalizer.idle
    assert not finalizer.submit(seg, plan)
    _assert_no_leaked_finalizer_threads(baseline_threads)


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
    """跨过不可回滚提交临界点后、清理备份前触发关窗取消：终态唯一且真实反映已提交骨架成片。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir, front, side, seg, plan = _make_dual_job(
        tmp_path,
        f"seg_post_commit_{auto_compare}_{with_compare_gate}",
        auto_compare=auto_compare,
        record_skeleton=True,
        with_compare_gate=with_compare_gate,
    )
    baseline_threads = _finalizer_threads()
    post_commit_hit = threading.Event()
    release_commit = threading.Event()
    real_commit = skeleton_mod.atomic_commit_staged

    def pause_after_on_commit(*args, **kwargs):
        real_on_commit = kwargs.get("on_commit")

        def wrapped_on_commit() -> None:
            if real_on_commit is not None:
                real_on_commit()
            post_commit_hit.set()
            assert release_commit.wait(3.0)

        kwargs["on_commit"] = wrapped_on_commit
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", pause_after_on_commit)
    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, plan)
        assert post_commit_hit.wait(3.0)
        finalizer.cancel_all()
        release_commit.set()
        assert finalizer.wait_idle(3.0)
    finally:
        release_commit.set()
        finalizer.close(2.0)

    terms = _terminal_updates(updates)
    assert len(terms) == 1 and terms[0].status == expected_status
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == expected_status
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert front.read_bytes() == b"SKELETON_FRONT_PAYLOAD"
    assert side.read_bytes() == b"SKELETON_SIDE_PAYLOAD"
    assert finalizer.idle
    assert not finalizer.submit(seg, plan)
    _assert_no_leaked_finalizer_threads(baseline_threads)


class _DeterministicMarkerEngine:
    """离线确定性假引擎：按帧号和视角尺寸在左上角绘制高亮色块，模拟真实 annotate_video 逐帧渲染。"""

    def __init__(self, *, color: tuple[int, int, int] = (20, 240, 240)) -> None:
        self.color = color
        self.closed = False

    def annotate(self, frame: np.ndarray, *, timestamp_ms: int | None = None):
        out = frame.copy()
        out[:12, :12] = self.color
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


def _h264_video_signature(path: Path) -> tuple[int, int, int, float, str, str]:
    """返回 (帧数, 宽, 高, 帧率, 全部解码 BGR 帧 SHA-256, 裸 H.264 码流 SHA-256)，不依赖 MP4 容器时间戳。"""
    cap = cv2.VideoCapture(str(path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = round(float(cap.get(cv2.CAP_PROP_FPS)), 3)
    hasher = hashlib.sha256()
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hasher.update(frame.tobytes())
        count += 1
    cap.release()
    proc = subprocess.run(
        [
            ffmpeg_executable(),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-f",
            "h264",
            "-",
        ],
        check=True,
        capture_output=True,
        creationflags=NO_WINDOW,
    )
    assert proc.stdout, f"未抽取到 H.264 裸视频码流：{path}"
    stream_sha = hashlib.sha256(proc.stdout).hexdigest()
    return count, width, height, fps, hasher.hexdigest(), stream_sha


def _assert_video_signatures_match(
    actual: tuple[int, int, int, float, str, str],
    expected: tuple[int, int, int, float, str, str],
    *,
    fps_tol: float = 0.0,
) -> None:
    """校验两份 H.264 成片签名一致：帧数/分辨率/全部解码 BGR 帧/裸 H.264 码流严格相等，帧率支持指定容差。"""
    assert (actual[0], actual[1], actual[2], actual[4], actual[5]) == (
        expected[0],
        expected[1],
        expected[2],
        expected[4],
        expected[5],
    )
    assert abs(actual[3] - expected[3]) <= fps_tol


def _remux_with_creation_time(src: Path, dst: Path, creation_time: str) -> None:
    subprocess.run(
        [
            ffmpeg_executable(),
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-metadata",
            f"creation_time={creation_time}",
            str(dst),
        ],
        check=True,
        capture_output=True,
        creationflags=NO_WINDOW,
    )


def test_real_8frame_dual_pipeline_fsync_cancel_keeps_raw_and_normal_matches_h264(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端双路 8 帧真实录像→初次 H.264 转码→骨架渲染→二次转码：fsync 取消保双原片，跨秒成片码流与逐帧一致。"""
    _fix_abundant_resources(monkeypatch)
    baseline_threads = _finalizer_threads()
    engines_lock = threading.Lock()
    active_engines: list[_DeterministicMarkerEngine] = []

    def make_engine(_spec, *, color: tuple[int, int, int] = (20, 240, 240)):
        engine = _DeterministicMarkerEngine(color=color)
        with engines_lock:
            active_engines.append(engine)
        return engine

    monkeypatch.setattr(annotate_mod, "create_engine", make_engine)

    # 1. 首次 skeleton 提交 fsync 期间取消：单趟直接读原始 AVI，快照原始 AVI 验证取消后逐字节零变动
    seg_cancel = _write_test_recording_pair(tmp_path / "cancel_run", "20261214_100000_000001", 8)
    plan_cancel = build_segment_plan(
        seg_cancel, PlanSettings(record_skeleton=True, auto_compare=False)
    )
    seg_dir = seg_cancel.directory
    assert seg_dir is not None
    raw_snapshots: dict[str, bytes] = {}
    raw_frame_hashes: dict[str, str] = {}
    in_commit = threading.Event()
    fsync_hit = threading.Event()
    release_fsync = threading.Event()
    real_commit = skeleton_mod.atomic_commit_staged
    real_fsync = atomic_io.os.fsync

    def _raw_frames_sha(path: Path) -> str:
        cap = cv2.VideoCapture(str(path))
        hasher = hashlib.sha256()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                hasher.update(frame.tobytes())
        finally:
            cap.release()
        return hasher.hexdigest()

    def on_update_cancel(update: SegmentUpdate) -> None:
        updates_cancel.append(update)
        if update.status == "rendering":
            for view in ("front", "side"):
                avi = seg_dir / f"{view}.avi"
                raw_snapshots[view] = avi.read_bytes()
                raw_frame_hashes[view] = _raw_frames_sha(avi)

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

    terms_cancel = _terminal_updates(updates_cancel)
    assert len(terms_cancel) == 1
    assert terms_cancel[0].status == "cancelled" and terms_cancel[0].error_code == "app_closing"
    payload_cancel = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload_cancel["status"] == "cancelled"
    assert payload_cancel["error"]["code"] == "app_closing"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.avi", "result.json", "side.avi"]
    assert (seg_dir / "front.avi").read_bytes() == raw_snapshots["front"]
    assert (seg_dir / "side.avi").read_bytes() == raw_snapshots["side"]
    assert pool_cancel.idle
    assert active_engines and all(engine.closed for engine in active_engines)
    _assert_no_leaked_finalizer_threads(baseline_threads)
    active_engines.clear()

    # 2. 正常完成（显式跨秒）：并行与顺序成片的帧数、尺寸、帧率、全部解码 BGR 帧及裸 H.264 码流 100% 一致
    outputs: dict[str, dict[str, tuple[int, int, int, float, str, str]]] = {}
    output_paths: dict[str, dict[str, Path]] = {}
    for idx, (mode, cpus) in enumerate((("parallel", 8), ("sequential", 1))):
        if idx > 0:
            time.sleep(1.1)  # 刻意跨秒触发容器 mvhd/tkhd/mdhd 时间差异
        monkeypatch.setattr(pair_extract, "process_available_cpus", lambda c=cpus: c)
        seg_ok = _write_test_recording_pair(tmp_path / f"ok_{mode}", "20261214_100000_000002", 8)
        plan_ok = build_segment_plan(seg_ok, PlanSettings(record_skeleton=True, auto_compare=False))
        ok_updates: list[SegmentUpdate] = []
        pool_ok = SegmentFinalizer(on_update=ok_updates.append)
        try:
            assert pool_ok.submit(seg_ok, plan_ok)
            assert pool_ok.wait_idle(30.0)
        finally:
            pool_ok.close(5.0)
        ok_terms = _terminal_updates(ok_updates)
        assert len(ok_terms) == 1 and ok_terms[0].status == "skipped"
        assert pool_ok.idle
        assert active_engines and all(engine.closed for engine in active_engines)
        _assert_no_leaked_finalizer_threads(baseline_threads)
        active_engines.clear()
        ok_dir = seg_ok.directory
        assert ok_dir is not None
        assert sorted(p.name for p in ok_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
        outputs[mode] = {}
        output_paths[mode] = {}
        for view, expected_wh in (("front", (48, 64)), ("side", (64, 48))):
            mp4 = ok_dir / f"{view}.mp4"
            sig = _h264_video_signature(mp4)
            assert sig[:4] == (8, expected_wh[0], expected_wh[1], 30.0)
            outputs[mode][view] = sig
            output_paths[mode][view] = mp4

    assert outputs["parallel"] == outputs["sequential"]
    for view in ("front", "side"):
        # 成片确已绘制标注：解码像素区别于原始 AVI
        assert outputs["parallel"][view][4] != raw_frame_hashes[view]

    # 3. 容差与敏感度反证：仅改 MP4 容器创建时间（整文件字节变化）仍判定一致；改动标注像素必检出差异
    front_mp4 = output_paths["parallel"]["front"]
    remux_a = tmp_path / "front_ts_a.mp4"
    remux_b = tmp_path / "front_ts_b.mp4"
    _remux_with_creation_time(front_mp4, remux_a, "2025-01-01T00:00:00Z")
    _remux_with_creation_time(front_mp4, remux_b, "2026-06-15T12:34:56Z")
    assert hashlib.sha256(remux_a.read_bytes()).hexdigest() != (
        hashlib.sha256(remux_b.read_bytes()).hexdigest()
    )
    remux_a_sig = _h264_video_signature(remux_a)
    remux_b_sig = _h264_video_signature(remux_b)
    _assert_video_signatures_match(remux_a_sig, remux_b_sig, fps_tol=0.1)
    _assert_video_signatures_match(remux_a_sig, outputs["parallel"]["front"], fps_tol=0.1)

    monkeypatch.setattr(
        annotate_mod,
        "create_engine",
        lambda spec: make_engine(spec, color=(240, 20, 20)),
    )
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    seg_alt = _write_test_recording_pair(tmp_path / "ok_alt", "20261214_100000_000003", 8)
    plan_alt = build_segment_plan(seg_alt, PlanSettings(record_skeleton=True, auto_compare=False))
    alt_updates: list[SegmentUpdate] = []
    pool_alt = SegmentFinalizer(on_update=alt_updates.append)
    try:
        assert pool_alt.submit(seg_alt, plan_alt) and pool_alt.wait_idle(30.0)
    finally:
        pool_alt.close(5.0)
    alt_terms = _terminal_updates(alt_updates)
    assert len(alt_terms) == 1 and alt_terms[0].status == "skipped"
    assert pool_alt.idle
    assert active_engines and all(engine.closed for engine in active_engines)
    _assert_no_leaked_finalizer_threads(baseline_threads)
    assert seg_alt.directory is not None
    alt_sig = _h264_video_signature(seg_alt.directory / "front.mp4")
    front_sig = outputs["parallel"]["front"]
    assert alt_sig[:4] == front_sig[:4]
    assert alt_sig[4] != front_sig[4]
    assert alt_sig[5] != front_sig[5]
    with pytest.raises(AssertionError):
        _assert_video_signatures_match(alt_sig, front_sig, fps_tol=0.1)

    # 4. 容差边界自检：Windows 典型 30.000 vs 30.004 重封装平均帧率漂移仅在容差内放行，其余字段或超限必拒
    drifted = (*front_sig[:3], round(front_sig[3] + 0.004, 3), front_sig[4], front_sig[5])
    _assert_video_signatures_match(drifted, front_sig, fps_tol=0.1)
    with pytest.raises(AssertionError):
        _assert_video_signatures_match(drifted, front_sig, fps_tol=0.0)
    for bad in (
        (front_sig[0] - 1, *front_sig[1:]),
        (front_sig[0], front_sig[1] + 16, *front_sig[2:]),
        (*front_sig[:2], front_sig[2] - 16, *front_sig[3:]),
        (*front_sig[:3], round(front_sig[3] - 0.2, 3), front_sig[4], front_sig[5]),
        (*front_sig[:3], float("nan"), front_sig[4], front_sig[5]),
        (*front_sig[:4], "0" * 64, front_sig[5]),
        (*front_sig[:5], "0" * 64),
    ):
        with pytest.raises(AssertionError):
            _assert_video_signatures_match(bad, front_sig, fps_tol=0.1)
