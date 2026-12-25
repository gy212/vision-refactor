# -*- coding: utf-8 -*-
"""RecordingController 并发与锁解耦回归测试。

验证 ``RecordingController`` 在 ``writer.write`` / ``writer.release`` 阻塞或抛错时：
  1. ``snapshot()`` / ``state`` 与 ``SegmentRecorder.snapshot()`` 不被编码或管道背压阻塞；
  2. ``release_writer`` / ``stop_recording`` / ``close_session`` 立即切回 ``idle``、
     等待在途 ``write`` 返回后再调用 ``writer.release``，且绝不出现 write-after-close；
  3. ``write`` 或懒创建 ``writer_factory`` 抛错（含与并发停止/关闭交织时）至多释放一次，
     保留干净的 ``idle`` 复位语义。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

from core.media import CapturedFrame, FrameQueue, PRIMARY, capture_clock_ns
from core.recording import RecordingController, SegmentMeta, SegmentRecorder

_FAKE_PATH = Path("fake_outputs") / "concurrent.mp4"


class BlockingWriter:
    """支持门控阻塞、错误注入与调用时序记录的假 writer。"""

    def __init__(
        self,
        *,
        block_write: bool = False,
        block_release: bool = False,
        write_delay_s: float = 0.0,
        raise_on_write: Optional[int] = None,
        raise_on_release: bool = False,
    ) -> None:
        self.block_write = block_write
        self.block_release = block_release
        self.write_delay_s = write_delay_s
        self.raise_on_write = raise_on_write
        self.raise_on_release = raise_on_release

        self.write_started = threading.Event()
        self.allow_write_finish = threading.Event()
        self.release_started = threading.Event()
        self.allow_release_finish = threading.Event()

        self._lock = threading.Lock()
        self.write_calls = 0
        self.release_calls = 0
        self.events: List[str] = []
        self.write_after_release = False
        self._released = False

    def write(self, frame) -> None:
        with self._lock:
            self.write_calls += 1
            call_idx = self.write_calls
            if self._released:
                self.write_after_release = True
            self.events.append("write_start")
        self.write_started.set()

        if self.write_delay_s > 0.0:
            time.sleep(self.write_delay_s)
        if self.block_write:
            self.allow_write_finish.wait(timeout=5.0)

        with self._lock:
            self.events.append("write_end")
            if self._released:
                self.write_after_release = True

        if self.raise_on_write is not None and call_idx == self.raise_on_write:
            raise RuntimeError(f"BlockingWriter: write #{call_idx} failed")

    def release(self) -> None:
        with self._lock:
            self.release_calls += 1
            self._released = True
            self.events.append("release_start")
        self.release_started.set()

        if self.block_release:
            self.allow_release_finish.wait(timeout=5.0)

        with self._lock:
            self.events.append("release_end")

        if self.raise_on_release:
            raise RuntimeError("BlockingWriter: release failed")


def _make_controller(writer: BlockingWriter) -> RecordingController:
    def _factory(path: Path, fps: float, size: Tuple[int, int]):
        return writer, Path(path), "fake"

    return RecordingController(
        writer_factory=_factory,
        path_provider=lambda: _FAKE_PATH,
    )


def test_snapshot_and_state_do_not_block_during_500ms_write() -> None:
    """writer.write 阻塞 500ms 期间，snapshot() 与 state 应在 10ms 内返回。"""
    writer = BlockingWriter(write_delay_s=0.5)
    rc = _make_controller(writer)
    rc.begin_session(fps=30.0, size=(64, 48))
    assert rc.request_toggle() == "recording"
    assert rc.attach_writer(writer, _FAKE_PATH) is True

    worker = threading.Thread(target=rc.write_frame, args=("frame-0",))
    worker.start()
    assert writer.write_started.wait(timeout=2.0)

    t0 = time.perf_counter()
    snap = rc.snapshot()
    state = rc.state
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 10.0, f"snapshot()/state 被写盘阻塞了 {elapsed_ms:.2f} ms"
    assert snap.state == "recording"
    assert state == "recording"
    assert snap.frames_written == 0
    assert snap.result_path == _FAKE_PATH

    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert rc.snapshot().frames_written == 1
    rc.close_session()
    assert writer.release_calls == 1


class _SingleRoleFeed:
    """最小假帧源：定时产出单路帧，供 SegmentRecorder 的 ViewWorker 驱动写盘。"""

    def __init__(self, role: str = PRIMARY, fps: float = 30.0) -> None:
        self._role = role
        self._fps = fps
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._taps: List[FrameQueue] = []
        self._thread = threading.Thread(target=self._produce, daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        seq = 0
        period = 1.0 / self._fps
        frame_img = np.zeros((6, 8, 3), dtype=np.uint8)
        while not self._stop.is_set():
            seq += 1
            frame = CapturedFrame(self._role, seq, capture_clock_ns(), frame_img, 1)
            with self._lock:
                taps = list(self._taps)
            for tap in taps:
                tap.put_nowait(frame)
            self._stop.wait(period)
        with self._lock:
            taps, self._taps = list(self._taps), []
        for tap in taps:
            tap.close()

    def subscribe(self, role: str, capacity: int, *, watermark=None) -> FrameQueue:
        tap = FrameQueue(capacity, watermark=watermark)
        with self._lock:
            self._taps.append(tap)
        return tap

    def unsubscribe(self, role: str, tap: FrameQueue) -> None:
        with self._lock:
            if tap in self._taps:
                self._taps.remove(tap)
        tap.close()

    def failure(self, role: str):
        return None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def test_segment_recorder_snapshot_does_not_block_during_write(tmp_path: Path) -> None:
    """摄像头模式下 ViewWorker.write 阻塞 500ms 期间，SegmentRecorder.snapshot() 应在 10ms 内返回。"""
    writer = BlockingWriter(write_delay_s=0.5)

    def _factory(path: Path, fps: float, size: Tuple[int, int], rotation: int):
        return writer, Path(path), "fake"

    feed = _SingleRoleFeed()
    recorder = SegmentRecorder(writer_factory=_factory)
    try:
        recorder.begin_session({"front": (8, 6)}, 30.0, feed=feed, rotation_of=lambda _role: 0)
        ref = recorder.start_segment(SegmentMeta(tmp_path))
        assert ref
        assert writer.write_started.wait(timeout=3.0)

        t0 = time.perf_counter()
        snap = recorder.snapshot()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert elapsed_ms < 10.0, f"SegmentRecorder.snapshot() 被写盘阻塞了 {elapsed_ms:.2f} ms"
        assert snap.state == "recording"
        assert snap.views["front"].state == "recording"
    finally:
        recorder.close_session()
        feed.close()

    assert writer.release_calls == 1


def test_snapshot_does_not_block_during_writer_release() -> None:
    """writer.release() 在锁外执行，阻塞期间 snapshot() 仍应在 10ms 内返回。"""
    writer = BlockingWriter(block_release=True)
    rc = _make_controller(writer)
    rc.begin_session(fps=30.0, size=(64, 48))
    assert rc.request_toggle() == "recording"
    assert rc.attach_writer(writer, _FAKE_PATH) is True

    stopper = threading.Thread(target=rc.stop_recording)
    stopper.start()
    assert writer.release_started.wait(timeout=2.0)

    t0 = time.perf_counter()
    snap = rc.snapshot()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 10.0, f"snapshot() 被 writer.release() 阻塞了 {elapsed_ms:.2f} ms"
    assert snap.state == "idle"

    writer.allow_release_finish.set()
    stopper.join(timeout=2.0)
    assert not stopper.is_alive()
    assert writer.release_calls == 1


@pytest.mark.parametrize("teardown_method", ["release_writer", "stop_recording", "close_session"])
def test_teardown_waits_for_in_flight_write_and_prevents_write_after_close(
    teardown_method: str,
) -> None:
    """release_writer / stop_recording / close_session 必等在途 write 返回后再 release，且无写后关竞态。"""
    writer = BlockingWriter(block_write=True)
    rc = _make_controller(writer)
    rc.begin_session(fps=30.0, size=(64, 48))
    assert rc.request_toggle() == "recording"
    assert rc.attach_writer(writer, _FAKE_PATH) is True

    write_thread = threading.Thread(target=rc.write_frame, args=("frame-in-flight",))
    write_thread.start()
    assert writer.write_started.wait(timeout=2.0)

    teardown_done = threading.Event()
    teardown_result: List[object] = []

    def _run_teardown() -> None:
        res = getattr(rc, teardown_method)()
        teardown_result.append(res)
        teardown_done.set()

    teardown_thread = threading.Thread(target=_run_teardown)
    teardown_thread.start()

    # teardown 立即将状态置为 idle（无需等待 write 返回），但不得提前调用 writer.release()。
    deadline = time.perf_counter() + 2.0
    while rc.state != "idle" and time.perf_counter() < deadline:
        time.sleep(0.002)
    assert rc.state == "idle"
    assert not teardown_done.is_set()
    assert writer.release_calls == 0

    # teardown 等待期间的后续 write_frame 直接跳过，不触碰 writer。
    rc.write_frame("frame-during-wait")
    assert writer.write_calls == 1

    # 放行在途 write 后，teardown 才调用 writer.release()。
    writer.allow_write_finish.set()
    write_thread.join(timeout=2.0)
    teardown_thread.join(timeout=2.0)
    assert not write_thread.is_alive()
    assert not teardown_thread.is_alive()

    # teardown 完成后的 write_frame 同样不触碰已释放的 writer。
    rc.write_frame("frame-after-close")

    assert writer.release_calls == 1
    assert writer.write_calls == 1
    assert not writer.write_after_release
    assert writer.events == ["write_start", "write_end", "release_start", "release_end"]

    snap = rc.snapshot()
    assert snap.state == "idle"
    if teardown_method == "stop_recording":
        assert teardown_result == [_FAKE_PATH]
        assert snap.frames_written == 0
        assert snap.result_path is None
    elif teardown_method == "close_session":
        assert teardown_result == [_FAKE_PATH]
        assert snap.frames_written == 1
    else:  # release_writer
        assert teardown_result == [None]
        assert snap.frames_written == 1
        assert snap.result_path == _FAKE_PATH


def test_write_exception_releases_once_sets_last_error_and_resets_idle() -> None:
    """write() 抛错时释放 writer 恰一次、记录 last_error 并复位 idle。"""
    writer = BlockingWriter(raise_on_write=1)
    rc = _make_controller(writer)
    rc.begin_session(fps=30.0, size=(64, 48))
    assert rc.request_toggle() == "recording"

    rc.write_frame("bad-frame")

    snap = rc.snapshot()
    assert snap.state == "idle"
    assert snap.last_error == "BlockingWriter: write #1 failed"
    assert snap.frames_written == 0
    assert writer.release_calls == 1

    # 后续关闭不再重复释放。
    rc.close_session()
    assert writer.release_calls == 1


def test_lazy_writer_factory_exception_releases_zero_sets_last_error_and_resets_idle() -> None:
    """懒创建 writer_factory() 抛错时不释放任何 writer、记录 last_error 并复位 idle。"""
    created: List[BlockingWriter] = []

    def _failing_factory(path: Path, fps: float, size: Tuple[int, int]):
        raise RuntimeError("factory boom")

    rc = RecordingController(
        writer_factory=_failing_factory,
        path_provider=lambda: _FAKE_PATH,
    )
    rc.begin_session(fps=30.0, size=(64, 48))
    assert rc.request_toggle() == "recording"

    rc.write_frame("frame-0")

    snap = rc.snapshot()
    assert snap.state == "idle"
    assert snap.last_error == "factory boom"
    assert snap.frames_written == 0
    assert created == []


@pytest.mark.parametrize("teardown_method", ["stop_recording", "close_session", "release_writer"])
def test_write_exception_while_detached_by_concurrent_teardown_avoids_double_release(
    teardown_method: str,
) -> None:
    """在途 write 抛错且被并发 teardown 摘除时，不二次 release 且保持干净 idle 复位语义。"""
    writer = BlockingWriter(block_write=True, raise_on_write=1)
    rc = _make_controller(writer)
    rc.begin_session(fps=30.0, size=(64, 48))
    assert rc.request_toggle() == "recording"
    assert rc.attach_writer(writer, _FAKE_PATH) is True

    write_thread = threading.Thread(target=rc.write_frame, args=("boom-frame",))
    write_thread.start()
    assert writer.write_started.wait(timeout=2.0)

    teardown_thread = threading.Thread(target=getattr(rc, teardown_method))
    teardown_thread.start()

    deadline = time.perf_counter() + 2.0
    while rc.state != "idle" and time.perf_counter() < deadline:
        time.sleep(0.002)
    assert rc.state == "idle"
    assert writer.release_calls == 0

    writer.allow_write_finish.set()
    write_thread.join(timeout=2.0)
    teardown_thread.join(timeout=2.0)
    assert not write_thread.is_alive()
    assert not teardown_thread.is_alive()

    assert writer.release_calls == 1
    assert not writer.write_after_release
    assert writer.events == ["write_start", "write_end", "release_start", "release_end"]

    snap = rc.snapshot()
    assert snap.state == "idle"
    if teardown_method in ("stop_recording", "close_session"):
        assert snap.last_error is None


def test_concurrent_write_snapshot_and_teardown_stress_has_no_write_after_close() -> None:
    """高频并发 write_frame / snapshot / release_writer / stop_recording / close_session 零写后关与零双释放。"""
    all_writers: List[BlockingWriter] = []
    writers_lock = threading.Lock()

    def _factory(path: Path, fps: float, size: Tuple[int, int]):
        w = BlockingWriter(write_delay_s=0.001)
        with writers_lock:
            all_writers.append(w)
        return w, Path(path), "fake"

    rc = RecordingController(
        writer_factory=_factory,
        path_provider=lambda: _FAKE_PATH,
    )

    stop_flag = threading.Event()
    errors: List[BaseException] = []

    def _writer_loop() -> None:
        try:
            while not stop_flag.is_set():
                rc.write_frame("frame")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _poller_loop() -> None:
        try:
            while not stop_flag.is_set():
                snap = rc.snapshot()
                assert snap.state in ("idle", "recording", "paused")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t_write = threading.Thread(target=_writer_loop)
    t_poll = threading.Thread(target=_poller_loop)
    t_write.start()
    t_poll.start()

    try:
        for i in range(15):
            rc.begin_session(fps=30.0, size=(64, 48))
            rc.request_toggle()
            time.sleep(0.005)
            if i % 3 == 0:
                rc.release_writer()
                rc.stop_recording()
            elif i % 3 == 1:
                rc.stop_recording()
            else:
                rc.close_session()
    finally:
        stop_flag.set()
        t_write.join(timeout=3.0)
        t_poll.join(timeout=3.0)
        rc.close_session()

    assert errors == []
    assert not t_write.is_alive()
    assert not t_poll.is_alive()
    assert all_writers, "压测期间应至少创建过一个 writer"
    for w in all_writers:
        assert not w.write_after_release
        assert w.release_calls == 1
