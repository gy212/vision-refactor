# -*- coding: utf-8 -*-
"""考试双摄裁剪的流式扫描与有界并发原语：至多 1 个侧面计数任务与 1 帧正面预读。

每个视频 reader 严格由单一线程顺序读取，且任何正常结束、提前退出、取消或异常路径都在
退出 ``open_video`` 上下文之前收回工作线程，确保不与底层句柄关闭产生竞态。
静态动作与纯计数同样真实逐帧解码，绝不以容器声明帧数替代实际可读帧数。
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.foundation.tasks import Cancelled, CancelToken, TaskGroup, TaskHandle
from core.media.video_source import DecodeOptions, open_video

_EOF = object()
_YIELD_POLL_S = 0.005

RecordingActiveFlag = Callable[[], bool] | bool
FrontScanResult = tuple[np.ndarray | None, int, float, tuple[int, int]]
DualScanResult = tuple[
    np.ndarray | None,
    int,
    float,
    tuple[int, int],
    int,
    float,
    tuple[int, int],
]


def is_foreground_recording(foreground_recording: RecordingActiveFlag | None) -> bool:
    """读取前台录制状态（支持布尔值或零参回调）。"""
    if callable(foreground_recording):
        return bool(foreground_recording())
    return bool(foreground_recording)


def _check_cancel(cancel: CancelToken | None) -> None:
    if cancel is not None:
        cancel.raise_if_cancelled()


def _raise_if_already_cancelled(cancel: CancelToken | None) -> None:
    if cancel is not None and cancel.cancelled:
        cancel.raise_if_cancelled()


@contextmanager
def _closing_iter(source: Any) -> Iterator[Iterator[Any]]:
    """确保退出循环前显式关闭生成器迭代器，早于外层 ``open_video`` 释放句柄。"""
    frames = iter(source)
    try:
        yield frames
    finally:
        if isinstance(frames, Generator):
            frames.close()


class FrontReadAhead:
    """单工作线程按需预读至多 1 帧；退出上下文前必收回线程，避免与 ``source.close()`` 竞态。"""

    def __init__(
        self,
        source: Any,
        *,
        cancel: CancelToken | None = None,
        foreground_recording: RecordingActiveFlag | None = False,
    ) -> None:
        self._source = source
        self._cancel = cancel
        self._foreground_recording = foreground_recording
        self._req = threading.Event()
        self._res = threading.Event()
        self._closed = False
        self._value: Any = None
        self._error: BaseException | None = None
        self._handle: TaskHandle | None = None

    def __enter__(self) -> Iterator[Any]:
        self._handle = TaskGroup("exam-clip").spawn(
            "front-read", self._worker, owner="prepare_exam_pair", daemon=True
        )
        return self._iterate()

    def __exit__(self, *_exc: Any) -> None:
        self._closed = True
        self._req.set()
        if self._handle is not None:
            self._handle.join()
            self._handle = None
        self._value = None
        self._error = None

    def _worker(self, _token: CancelToken) -> None:
        frames: Iterator[Any] | None = None
        try:
            while self._req.wait():
                self._req.clear()
                if self._closed:
                    return
                if frames is None:
                    frames = iter(self._source)
                frame = next(frames, _EOF)
                if self._closed:
                    return
                self._value = frame
                self._res.set()
                if frame is _EOF:
                    return
        except BaseException as exc:
            self._error = exc
            self._res.set()
        finally:
            if isinstance(frames, Generator):
                frames.close()

    def _iterate(self) -> Iterator[Any]:
        pending = False
        while True:
            if not pending:
                self._req.set()
            self._res.wait()
            self._res.clear()
            error, frame = self._error, self._value
            self._error = None
            self._value = None
            if error is not None:
                raise error
            if frame is _EOF:
                return
            pending = (
                frame.bgr is not None
                and not is_foreground_recording(self._foreground_recording)
                and (self._cancel is None or not self._cancel.cancelled)
            )
            if pending:
                self._req.set()
            yield frame


def stream_energy_first_n(
    path: Path,
    n: int,
    cancel: CancelToken | None = None,
    *,
    read_ahead: bool = False,
    foreground_recording: RecordingActiveFlag | None = False,
) -> tuple[np.ndarray, int, float, tuple[int, int]]:
    """流式读取前 n 帧，只保留上一灰度帧算能量；返回 energy、实际帧数、fps、尺寸。"""
    _raise_if_already_cancelled(cancel)
    diffs: list[float] = []
    prev: np.ndarray | None = None
    curr: np.ndarray | None = None
    diff: np.ndarray | None = None
    has_prev = False
    use_cvt_dst = True
    count = 0
    size = (0, 0)
    use_read_ahead = read_ahead and not is_foreground_recording(foreground_recording)
    with open_video(path, DecodeOptions(end=n - 1, max_edge=160), cancel=cancel) as source:
        fps = source.meta.fps
        stream: AbstractContextManager[Iterator[Any]] = (
            FrontReadAhead(
                source,
                cancel=cancel,
                foreground_recording=foreground_recording,
            )
            if use_read_ahead
            else _closing_iter(source)
        )
        with stream as frames:
            for frame in frames:
                _raise_if_already_cancelled(cancel)
                fr = frame.bgr
                if fr is None:
                    break
                if count == 0:
                    sw, sh = frame.source_size
                    if sw > 0 and sh > 0:
                        size = (int(sw), int(sh))
                    else:
                        h, w = fr.shape[:2]
                        size = (int(w), int(h))
                shape = fr.shape[:2]
                if curr is None or curr.shape != shape:
                    curr = np.empty(shape, dtype=np.uint8)
                    prev = np.empty(shape, dtype=np.uint8)
                    diff = np.empty(shape, dtype=np.uint8)
                    has_prev = False
                if use_cvt_dst:
                    try:
                        curr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY, dst=curr)
                    except TypeError:
                        use_cvt_dst = False
                        curr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                else:
                    curr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                if has_prev and prev is not None and diff is not None:
                    cv2.absdiff(curr, prev, dst=diff)
                    diffs.append(float(cv2.norm(diff, cv2.NORM_L2) / math.sqrt(diff.size)))
                prev, curr = curr, prev
                has_prev = True
                count += 1
                del fr
    return np.asarray(diffs, dtype=np.float32), count, fps, size


class _SideYieldGate:
    """扫描途中前台开录时暂停侧面继续读帧，待正面结束、录制结束或取消时立即唤醒。"""

    def __init__(
        self,
        foreground_recording: RecordingActiveFlag | None,
        cancel: CancelToken,
    ) -> None:
        self._foreground_recording = foreground_recording
        self._cancel = cancel
        self._cond = threading.Condition(threading.Lock())
        self._front_done = False

    def mark_front_done(self) -> None:
        with self._cond:
            self._front_done = True
            self._cond.notify_all()

    def wait_before_frame(self) -> None:
        self._cancel.raise_if_cancelled()
        if self._front_done or not is_foreground_recording(self._foreground_recording):
            return
        with self._cond:
            while not self._front_done:
                self._cancel.raise_if_cancelled()
                if not is_foreground_recording(self._foreground_recording):
                    return
                self._cond.wait(_YIELD_POLL_S)
        self._cancel.raise_if_cancelled()


def count_frames_up_to(
    path: Path,
    n: int,
    cancel: CancelToken | None = None,
    *,
    before_frame: Callable[[], None] | None = None,
) -> tuple[int, float, tuple[int, int]]:
    """流式计数，不保留像素。"""
    _raise_if_already_cancelled(cancel)
    if before_frame is not None:
        before_frame()
    count = 0
    size = (0, 0)
    with open_video(path, DecodeOptions(end=n - 1, grab_only=True), cancel=cancel) as source:
        fps = source.meta.fps
        with _closing_iter(source) as frames:
            while True:
                if before_frame is not None:
                    before_frame()
                frame = next(frames, _EOF)
                if frame is _EOF:
                    break
                _raise_if_already_cancelled(cancel)
                if frame.bgr is None:
                    break
                if count == 0:
                    sw, sh = frame.source_size
                    if sw > 0 and sh > 0:
                        size = (int(sw), int(sh))
                    elif frame.bgr.size > 0:
                        h, w = frame.bgr.shape[:2]
                        size = (int(w), int(h))
                count += 1
    return count, fps, size


def _scan_pair_parallel(
    front_scan: Callable[[CancelToken | None], FrontScanResult],
    side_source: Path,
    n: int,
    cancel: CancelToken | None,
    foreground_recording: RecordingActiveFlag | None = False,
) -> DualScanResult:
    """重叠执行正面扫描与至多 1 个侧面计数任务；途中开录时侧面让出至正面结束后续读，退出前必收回线程。"""
    _check_cancel(cancel)
    scan_cancel = cancel.child() if cancel is not None else CancelToken()
    gate = (
        _SideYieldGate(foreground_recording, scan_cancel)
        if callable(foreground_recording)
        else None
    )
    before_side_frame = gate.wait_before_frame if gate is not None else None
    side_result: list[tuple[int, float, tuple[int, int]]] = []
    side_error: list[BaseException] = []

    def _run_side(_token: CancelToken) -> None:
        try:
            side_result.append(
                count_frames_up_to(side_source, n, scan_cancel, before_frame=before_side_frame)
            )
        except Cancelled:
            return
        except BaseException as exc:
            side_error.append(exc)
            scan_cancel.cancel("side_error")

    handle = TaskGroup("exam-clip").spawn(
        "side-count", _run_side, owner="prepare_exam_pair", daemon=True
    )
    try:
        energy, front_n, fps_f, size_f = front_scan(scan_cancel)
    except Cancelled:
        scan_cancel.cancel("scan_cancelled")
        if gate is not None:
            gate.mark_front_done()
        handle.join()
        _check_cancel(cancel)
        if side_error:
            raise side_error[0] from None
        raise
    except BaseException:
        scan_cancel.cancel("front_error")
        if gate is not None:
            gate.mark_front_done()
        handle.join()
        raise
    if gate is not None:
        gate.mark_front_done()
    handle.join()
    _check_cancel(cancel)
    if side_error:
        raise side_error[0]
    if not side_result:
        scan_cancel.raise_if_cancelled()
        raise RuntimeError("侧面扫描未返回结果")
    side_n, fps_s, size_s = side_result[0]
    return energy, front_n, fps_f, size_f, side_n, fps_s, size_s


def scan_exam_streams(
    front_source: Path,
    side_source: Path,
    n: int,
    *,
    use_pixel_energy: bool,
    is_static: bool = False,
    cancel: CancelToken | None = None,
    parallel_scan: bool = False,
    read_ahead: bool = False,
    foreground_recording: RecordingActiveFlag | None = False,
) -> DualScanResult:
    """扫描正侧前 n 帧（可选重叠侧面计数与 1 帧正面预读），前台录制活跃时自动退回串行。"""
    recording_now = (
        is_foreground_recording(foreground_recording) if (parallel_scan or read_ahead) else False
    )
    effective_parallel = bool(parallel_scan) and not recording_now
    effective_read_ahead = bool(read_ahead) and not recording_now

    def front_scan(token: CancelToken | None) -> FrontScanResult:
        if use_pixel_energy and not is_static:
            return stream_energy_first_n(
                front_source,
                n,
                token,
                read_ahead=effective_read_ahead,
                foreground_recording=foreground_recording,
            )
        return (None, *count_frames_up_to(front_source, n, token))

    if effective_parallel:
        return _scan_pair_parallel(
            front_scan,
            side_source,
            n,
            cancel,
            foreground_recording=foreground_recording,
        )
    energy, front_n, fps_f, size_f = front_scan(cancel)
    side_n, fps_s, size_s = count_frames_up_to(side_source, n, cancel)
    return energy, front_n, fps_f, size_f, side_n, fps_s, size_s
