# -*- coding: utf-8 -*-
"""考试裁剪扫描途中前台开录时侧面让出并发、无缝续读及取消/异常唤醒回归测试（PR #113 P1-1）。"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import core.pose.pair_extract as pair_extract
import core.workflows.exam.clip_scan as clip_scan
from core.foundation.tasks import Cancelled, CancelToken
from core.media import open_recording_writer, open_video, transcode_to_h264
from core.media.video_source import DecodeOptions, Frame, VideoMeta
from core.recording import (
    ProcessingPlan,
    ResultSpec,
    SegmentFinalizer,
    SegmentUpdate,
    Transcode,
    ValidateVideos,
)
from core.workflows import ExamClipStep, prepare_exam_pair
from tests.segment_doubles import dual_segment


def _clip_worker_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("exam-clip/")]


def _encode_indexed_frame(
    idx: int, *, active: bool = False, base_color: tuple[int, int, int] = (20, 20, 20)
) -> np.ndarray:
    frame = np.full((48, 64, 3), base_color, dtype=np.uint8)
    for bit in range(8):
        frame[0:8, bit * 8 : (bit + 1) * 8] = 255 if (idx >> bit) & 1 else 0
    if active:
        shift = (idx * 7) % 40
        frame[20:44, shift : shift + 20] = (220, 180, 40)
    return frame


def _write_mjpeg_avi(
    path: Path,
    count: int,
    *,
    active_range: tuple[int, int] = (20, 72),
    base_color: tuple[int, int, int] = (20, 20, 20),
) -> Path:
    writer, actual, _codec = open_recording_writer(path, fps=30.0, size=(64, 48))
    for i in range(count):
        active = active_range[0] <= i < active_range[1]
        writer.write(_encode_indexed_frame(i, active=active, base_color=base_color))
    writer.release()
    return actual


def _video_pixel_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open_video(path) as source:
        for frame in source:
            digest.update(frame.bgr.tobytes())
    return digest.hexdigest()


class _InstrumentedSource:
    """支持同步事件、读帧时序观测、真实底层委托与关闭竞态检查的视频源。"""

    def __init__(
        self,
        path: Path,
        frames: list[np.ndarray],
        *,
        end: int | None = None,
        cancel: CancelToken | None = None,
        on_before_frame: Any = None,
        on_after_iter: Any = None,
    ) -> None:
        self.path = path
        self._frames = frames
        self._end = end
        self._cancel = cancel
        self._on_before_frame = on_before_frame
        self._on_after_iter = on_after_iter
        h, w = frames[0].shape[:2] if frames else (48, 64)
        self.meta = VideoMeta(path, 30.0, 30.0, len(frames), w, h)
        self.closed = False
        self.reading_active = False
        self.close_while_reading = False
        self.read_after_close = False
        self.reader_threads: set[int] = set()
        self.read_indices: list[int] = []

    def __enter__(self) -> "_InstrumentedSource":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.reading_active:
            self.close_while_reading = True
        self.closed = True

    def __iter__(self):
        limit = len(self._frames) if self._end is None else min(len(self._frames), self._end + 1)
        try:
            for idx in range(limit):
                if self.closed:
                    self.read_after_close = True
                    raise AssertionError(f"{self.path.name} read after close at {idx}")
                self.reading_active = True
                try:
                    self.reader_threads.add(threading.get_ident())
                    if self._on_before_frame is not None:
                        self._on_before_frame(idx, self)
                    if self._cancel is not None:
                        self._cancel.raise_if_cancelled()
                    self.read_indices.append(idx)
                    yield Frame(idx, int(idx * 1000.0 / 30.0), self._frames[idx], (64, 48))
                finally:
                    self.reading_active = False
        finally:
            if self._on_after_iter is not None:
                self._on_after_iter(self)


class _WrappedRealVideoSource:
    """包装真实 VideoSource，记录打开与逐帧读取时序但不改变真实解码结果。"""

    def __init__(self, inner: Any, *, on_read: Any = None, on_close: Any = None) -> None:
        self._inner = inner
        self.meta = inner.meta
        self._on_read = on_read
        self._on_close = on_close
        self.reader_threads: set[int] = set()
        self.read_indices: list[int] = []

    def __enter__(self) -> "_WrappedRealVideoSource":
        self._inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            self._inner.__exit__(*exc)
        finally:
            if self._on_close is not None:
                self._on_close(self)

    def __iter__(self):
        for frame in self._inner:
            self.reader_threads.add(threading.get_ident())
            self.read_indices.append(frame.index)
            if self._on_read is not None:
                self._on_read(frame.index, self)
            yield frame


@pytest.mark.parametrize(
    ("mode_name", "use_pixel_energy", "is_static"),
    [
        ("dynamic", True, False),
        ("static", True, True),
        ("pure_count", False, False),
    ],
)
def test_mid_scan_foreground_recording_yields_side_until_front_done_all_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_name: str,
    use_pixel_energy: bool,
    is_static: bool,
) -> None:
    """双路 100 帧并发扫描至第 5 帧时前台开录：侧面暂停至正面结束后续读，动态/静态/纯计数均与串行全等。"""
    front_path = tmp_path / f"front_{mode_name}.avi"
    side_path = tmp_path / f"side_{mode_name}.avi"
    front_frames = [_encode_indexed_frame(i, active=(20 <= i < 72)) for i in range(100)]
    side_frames = [_encode_indexed_frame(i, base_color=(30, 30, 30)) for i in range(100)]

    # 1. 基线串行结果
    def open_plain(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        return _InstrumentedSource(
            p, front_frames if p == front_path else side_frames, end=options.end, cancel=cancel
        )

    monkeypatch.setattr(clip_scan, "open_video", open_plain)
    serial = clip_scan.scan_exam_streams(
        front_path,
        side_path,
        100,
        use_pixel_energy=use_pixel_energy,
        is_static=is_static,
        parallel_scan=False,
        read_ahead=False,
    )

    # 2. 并发启动并在第 5 帧双路同步后翻开前台录像
    sync_at_5 = threading.Barrier(2, timeout=5.0)
    recording_on = threading.Event()
    front_finished = threading.Event()
    state_lock = threading.Lock()
    side_reads_during_front_after_flip: list[int] = []
    open_counts: dict[Path, int] = {front_path: 0, side_path: 0}
    opened_sources: dict[Path, _InstrumentedSource] = {}

    def on_front_frame(idx: int, _src: _InstrumentedSource) -> None:
        if idx == 5:
            sync_at_5.wait()
            with state_lock:
                recording_on.set()
            # 留出小窗口确认侧面不会趁正面继续跑时多读新帧
            time.sleep(0.02)
        elif idx == 40:
            time.sleep(0.02)

    def on_side_frame(idx: int, _src: _InstrumentedSource) -> None:
        if idx == 5:
            sync_at_5.wait()
            return
        with state_lock:
            if recording_on.is_set() and not front_finished.is_set():
                side_reads_during_front_after_flip.append(idx)

    def on_front_done(_src: _InstrumentedSource) -> None:
        front_finished.set()

    def open_tracked(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        open_counts[p] += 1
        if p == front_path:
            src = _InstrumentedSource(
                p,
                front_frames,
                end=options.end,
                cancel=cancel,
                on_before_frame=on_front_frame,
                on_after_iter=on_front_done,
            )
        else:
            src = _InstrumentedSource(
                p,
                side_frames,
                end=options.end,
                cancel=cancel,
                on_before_frame=on_side_frame,
            )
        opened_sources[p] = src
        return src

    monkeypatch.setattr(clip_scan, "open_video", open_tracked)
    actual = clip_scan.scan_exam_streams(
        front_path,
        side_path,
        100,
        use_pixel_energy=use_pixel_energy,
        is_static=is_static,
        parallel_scan=True,
        read_ahead=True,
        foreground_recording=recording_on.is_set,
    )

    assert recording_on.is_set() and front_finished.is_set()
    # 第 5 帧已在途，之后至正面结束前侧面绝不得启动新帧解码
    assert side_reads_during_front_after_flip == []
    assert open_counts == {front_path: 1, side_path: 1}
    front_src, side_src = opened_sources[front_path], opened_sources[side_path]
    assert front_src.read_indices == list(range(100))
    assert side_src.read_indices == list(range(100))
    assert len(front_src.reader_threads) == 1 and len(side_src.reader_threads) == 1
    assert front_src.closed and side_src.closed
    assert not front_src.close_while_reading and not side_src.close_while_reading
    assert not front_src.read_after_close and not side_src.read_after_close
    if serial[0] is None:
        assert actual[0] is None
    else:
        assert actual[0] is not None and np.array_equal(actual[0], serial[0])
    assert actual[1:] == serial[1:]
    assert not _clip_worker_threads()


@pytest.mark.parametrize("interrupt_kind", ["cancel", "front_error"])
def test_paused_side_wakes_immediately_on_cancel_or_front_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_kind: str
) -> None:
    """侧面因前台开录暂停等待正面期间，外部取消或正面抛异常必须即时唤醒退出、无死锁无泄漏。"""
    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    out_dir = tmp_path / f"out_{interrupt_kind}"
    frames = [_encode_indexed_frame(i, active=True) for i in range(100)]

    sync_at_5 = threading.Barrier(2, timeout=5.0)
    recording_on = threading.Event()
    side_entered_5 = threading.Event()
    cancel = CancelToken()
    opened: list[_InstrumentedSource] = []
    side_reads_after_flip: list[int] = []

    def on_front_frame(idx: int, _src: _InstrumentedSource) -> None:
        if idx == 5:
            sync_at_5.wait()
            recording_on.set()
            assert side_entered_5.wait(2.0)
        elif idx == 12:
            # 确认侧面已稳定暂停后触发取消或正面异常
            time.sleep(0.025)
            if interrupt_kind == "cancel":
                cancel.cancel("app_close")
            else:
                raise RuntimeError("front_mid_boom")

    def on_side_frame(idx: int, _src: _InstrumentedSource) -> None:
        if idx == 5:
            sync_at_5.wait()
            side_entered_5.set()
            return
        if recording_on.is_set():
            side_reads_after_flip.append(idx)

    def open_tracked(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        src = _InstrumentedSource(
            p,
            frames,
            end=options.end,
            cancel=cancel,
            on_before_frame=on_front_frame if p == front_path else on_side_frame,
        )
        opened.append(src)
        return src

    monkeypatch.setattr(clip_scan, "open_video", open_tracked)
    started = time.monotonic()
    expected_exc = Cancelled if interrupt_kind == "cancel" else RuntimeError
    with pytest.raises(expected_exc):
        prepare_exam_pair(
            front_path,
            side_path,
            front_frames=100,
            side_frames=100,
            out_dir=out_dir,
            cancel=cancel,
            parallel_scan=True,
            read_ahead=True,
            foreground_recording=recording_on.is_set,
        )
    assert time.monotonic() - started < 3.0
    assert side_reads_after_flip == []
    assert len(opened) == 2
    for src in opened:
        assert src.closed and not src.close_while_reading and not src.read_after_close
        assert len(src.reader_threads) <= 1
    assert not list(out_dir.glob("*_exam.*"))
    assert not _clip_worker_threads()


def test_idle_overlap_and_mid_scan_recording_resume_still_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空闲时动态/静态/纯计数仍真重叠；途中开录暂停后若录制提前结束可平滑恢复并发。"""
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)

    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    frames = [_encode_indexed_frame(i, active=(10 <= i < 40)) for i in range(60)]

    # 1. 空闲时（未开录）三条路径均通过 Barrier 证明正侧真重叠
    for use_energy, is_static in ((True, False), (True, True), (False, False)):
        idle_barrier = threading.Barrier(2, timeout=5.0)

        def open_idle(
            path: Path | str,
            options: DecodeOptions = DecodeOptions(),
            cancel=None,
            b=idle_barrier,
        ):
            return _InstrumentedSource(
                Path(path),
                frames,
                end=options.end,
                cancel=cancel,
                on_before_frame=lambda idx, _s, bar=b: bar.wait() if idx == 5 else None,
            )

        monkeypatch.setattr(clip_scan, "open_video", open_idle)
        res = clip_scan.scan_exam_streams(
            front_path,
            side_path,
            60,
            use_pixel_energy=use_energy,
            is_static=is_static,
            parallel_scan=True,
            read_ahead=True,
            foreground_recording=lambda: False,
        )
        assert res[1] == 60 and res[4] == 60

    # 2. 途中第 5 帧开录暂停侧面，第 25 帧录制结束 -> 侧面在第 30 帧前恢复并发（由第二道 Barrier 证明）
    pause_barrier = threading.Barrier(2, timeout=5.0)
    resume_barrier = threading.Barrier(2, timeout=5.0)
    recording_on = threading.Event()
    side_during_pause: list[int] = []

    def on_front(idx: int, _src: _InstrumentedSource) -> None:
        if idx == 5:
            pause_barrier.wait()
            recording_on.set()
            time.sleep(0.02)
        elif idx == 25:
            recording_on.clear()
        elif idx == 40:
            resume_barrier.wait()

    def on_side(idx: int, _src: _InstrumentedSource) -> None:
        if idx == 5:
            pause_barrier.wait()
        elif idx == 40:
            resume_barrier.wait()
        elif recording_on.is_set():
            side_during_pause.append(idx)

    def open_resume(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        return _InstrumentedSource(
            p,
            frames,
            end=options.end,
            cancel=cancel,
            on_before_frame=on_front if p == front_path else on_side,
        )

    monkeypatch.setattr(clip_scan, "open_video", open_resume)
    res_resume = clip_scan.scan_exam_streams(
        front_path,
        side_path,
        60,
        use_pixel_energy=True,
        is_static=False,
        parallel_scan=True,
        read_ahead=True,
        foreground_recording=recording_on.is_set,
    )
    assert side_during_pause == []
    assert res_resume[1] == 60 and res_resume[4] == 60
    assert not _clip_worker_threads()


@pytest.mark.parametrize("is_static", [False, True])
def test_segment_finalizer_exam_clip_step_mid_scan_recording_yield_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_static: bool
) -> None:
    """端到端 SegmentFinalizer → ExamClipStep → Transcode：扫描第 5 帧开录，侧面让出并产出与串行逐帧一致的 H.264 MP4。"""
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)

    seg_dir = tmp_path / f"seg_{is_static}"
    seg_dir.mkdir()
    front_avi = _write_mjpeg_avi(
        seg_dir / "front.avi", 100, active_range=(22, 72), base_color=(16, 16, 16)
    )
    side_avi = _write_mjpeg_avi(
        seg_dir / "side.avi", 100, active_range=(22, 72), base_color=(28, 28, 28)
    )

    # 先取得纯串行基线裁剪并转码为 H.264 MP4 的逐帧像素摘要
    serial = prepare_exam_pair(
        front_avi,
        side_avi,
        front_frames=100,
        side_frames=100,
        out_dir=tmp_path / f"serial_{is_static}",
        is_static=is_static,
        parallel_scan=False,
        read_ahead=False,
    )
    serial_front_mp4 = transcode_to_h264(serial.front_path)
    serial_side_mp4 = transcode_to_h264(serial.side_path)
    assert serial_front_mp4 is not None and serial_side_mp4 is not None
    serial_front_sha = _video_pixel_sha256(serial_front_mp4)
    serial_side_sha = _video_pixel_sha256(serial_side_mp4)

    # 端到端 SegmentFinalizer(is_recording=...)：包装真实 open_video 观测第 5 帧开录后的侧面暂停与续读
    real_open = clip_scan.open_video
    sync_at_5 = threading.Barrier(2, timeout=5.0)
    recording_active = threading.Event()
    front_closed = threading.Event()
    side_reads_after_flip_before_front_done: list[int] = []
    open_counts: dict[Path, int] = {front_avi: 0, side_avi: 0}
    side_wrappers: list[_WrappedRealVideoSource] = []

    def on_front_read(idx: int, _w: _WrappedRealVideoSource) -> None:
        if idx == 5:
            sync_at_5.wait()
            recording_active.set()
            time.sleep(0.02)

    def on_side_read(idx: int, _w: _WrappedRealVideoSource) -> None:
        if idx == 5:
            sync_at_5.wait()
            return
        if recording_active.is_set() and not front_closed.is_set():
            side_reads_after_flip_before_front_done.append(idx)

    def observing_open(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        inner = real_open(p, options, cancel=cancel)
        if p == front_avi:
            open_counts[p] += 1
            return _WrappedRealVideoSource(
                inner, on_read=on_front_read, on_close=lambda _w: front_closed.set()
            )
        if p == side_avi:
            open_counts[p] += 1
            wrapped = _WrappedRealVideoSource(inner, on_read=on_side_read)
            side_wrappers.append(wrapped)
            return wrapped
        return inner

    monkeypatch.setattr(clip_scan, "open_video", observing_open)

    class _CompleteStep:
        lane = "analysis"

        def run(self, ctx, cancel):
            from core.recording.steps import Terminal

            return Terminal("completed", "done")

    updates: list[SegmentUpdate] = []
    recording_was_active_at_transcode = threading.Event()

    def on_update(update: SegmentUpdate) -> None:
        updates.append(update)
        if update.status == "transcoding" and recording_active.is_set():
            recording_was_active_at_transcode.set()
            recording_active.clear()

    finalizer = SegmentFinalizer(on_update=on_update, is_recording=recording_active.is_set)
    try:
        seg = dual_segment(
            f"seg_{is_static}",
            seg_dir,
            front_avi,
            side_avi,
            front_frames=100,
            side_frames=100,
        )
        plan = ProcessingPlan(
            (ExamClipStep(is_static=is_static), Transcode(), ValidateVideos(), _CompleteStep()),
            result=ResultSpec(),
        )
        assert finalizer.submit(seg, plan)
        assert finalizer.wait_idle(60.0)
    finally:
        recording_active.clear()
        finalizer.close(5.0)

    assert updates and updates[-1].status == "completed"
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert not any("exam_clip_failed" in w for w in payload["warnings"])
    assert recording_was_active_at_transcode.is_set() and front_closed.is_set()
    assert side_reads_after_flip_before_front_done == []
    assert open_counts == {front_avi: 1, side_avi: 1}
    assert len(side_wrappers) == 1 and len(side_wrappers[0].reader_threads) == 1
    assert side_wrappers[0].read_indices == list(range(100))

    front_mp4 = seg_dir / "front_exam.mp4"
    side_mp4 = seg_dir / "side_exam.mp4"
    assert front_mp4.is_file() and side_mp4.is_file()
    assert _video_pixel_sha256(front_mp4) == serial_front_sha
    assert _video_pixel_sha256(side_mp4) == serial_side_sha
    assert not _clip_worker_threads()
