# -*- coding: utf-8 -*-
"""离线视频解码的唯一入口：``open_video`` 按 ``DecodeOptions`` 逐帧产出 ``Frame``（设计文档 §5.1）。

默认值复现正式评估（action_compare、rule_scoring、tech_eval）的读法：逐帧 ``read()``、不缩放、
``floor`` 时间戳、读取失败即视为结束。练习分析 v4 的长边缩放、``round_monotonic`` 时间戳、
抽帧与严格解码都是同一函数的参数。``cv2.VideoCapture(`` 只允许出现在 ``core/media/``。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from core.foundation.tasks import CancelToken

_logger = logging.getLogger(__name__)
DEFAULT_FPS = 30.0
NO_END = 10**9  # 帧数未知时的"读到结尾"
_EMPTY_FRAME = np.empty((0, 0, 3), dtype=np.uint8)
_EMPTY_FRAME.setflags(write=False)


class VideoError(RuntimeError):
    """解码失败的基类。"""


class VideoOpenError(VideoError):
    """视频无法打开。"""

    def __init__(self, path: Path | str) -> None:
        super().__init__(f"无法打开视频：{path}")
        self.path = Path(str(path))

    def __reduce__(self):
        # 默认 __reduce__ 会用 self.args（已拼成的提示文案）重新调用 __init__，
        # 相当于把 path 又套了一层"无法打开视频："。显式传回构造参数，使 pickle 往返保真。
        return (self.__class__, (self.path,))


class VideoFpsUnavailable(VideoError):
    """严格模式下容器没有给出有效帧率。"""


class UndecodableFrame(VideoError):
    """严格模式下某一帧 grab 成功但解码失败。"""


@dataclass(frozen=True)
class DecodeOptions:
    start: int = 0
    end: int | None = None  # 含端点；None 表示读到结尾
    sample_fps: float | None = None  # None/0：逐帧；否则步长 ceil(fps/sample_fps)，末帧总会保留
    max_edge: int | None = None  # 长边超过时按比例缩小（练习分析 v4：1920）
    timestamps: Literal["floor", "round_monotonic"] = "floor"
    strict: bool = False  # True：帧率无效或帧不可解码时报错；False：读取失败即结束
    seek: bool | Literal["verified"] = False
    # True：先定位到 start（分段并行）；"verified"：定位后核对位置，不准就重开并顺序跳过（考试裁剪）；
    # False：从 0 读并跳过 start 之前的帧
    decode_threads: int | None = (
        None  # 仅作用于本文件解码器的线程上限，绝不修改全局 cv2.setNumThreads
    )
    grab_only: bool = False  # True：仅 grab() 不解码像素，产出共享空帧与 source_size（帧计数）

    def __post_init__(self) -> None:
        _validate_decode_threads(self.decode_threads)


@dataclass(frozen=True)
class VideoMeta:
    path: Path
    fps: float  # 正式路径的帧率：容器值为 0 时取 30
    fps_reported: float  # 容器报告的原值（可能为 0 或 NaN）
    frame_count: int  # 容器报告的帧数，未知为 0
    width: int
    height: int


@dataclass(frozen=True)
class Frame:
    index: int
    t_ms: int
    bgr: np.ndarray
    source_size: tuple[int, int]  # 缩放前的 (width, height)


def _probe(capture, path: Path) -> VideoMeta:
    reported = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    count = int(count) if math.isfinite(count) else 0
    return VideoMeta(
        path=path,
        fps=reported or DEFAULT_FPS,
        fps_reported=reported,
        frame_count=count,
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    )


def _resize(frame: np.ndarray, max_edge: int | None) -> np.ndarray:
    if max_edge is None:
        return frame
    h, w = frame.shape[:2]
    if max(h, w) <= max_edge:
        return frame
    scale = max_edge / max(h, w)
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))


def _parse_optional_frame_index(index: object) -> int | None:
    """校验帧号为非布尔整型：非整型抛 ``TypeError``，负数返回 ``None``。"""
    if isinstance(index, bool) or not isinstance(index, Integral):
        raise TypeError(f"帧号必须为非布尔整数，收到：{type(index).__name__}")
    value = int(index)
    return value if value >= 0 else None


def _validate_frame_index(index: object) -> int:
    """校验帧号为非布尔非负整型并返回标准 ``int``；非整型抛 ``TypeError``，负数抛 ``ValueError``。"""
    value = _parse_optional_frame_index(index)
    if value is None:
        raise ValueError(f"帧号不能为负数：{index}")
    return value


def _parse_frame_indices(indices: Iterable[int]) -> list[int]:
    return sorted({_validate_frame_index(i) for i in indices})


def _validate_decode_threads(decode_threads: object) -> int | None:
    if decode_threads is None:
        return None
    if isinstance(decode_threads, bool) or not isinstance(decode_threads, Integral):
        raise TypeError(
            f"decode_threads 必须为正整数或 None，收到：{type(decode_threads).__name__}"
        )
    value = int(decode_threads)
    if value < 1:
        raise ValueError(f"decode_threads 必须 >= 1，收到：{value}")
    return value


def _open_capture(path: Path, decode_threads: int | None):
    """按可选 ``decode_threads`` 打开单个视频文件；后端拒绝参数或打开失败时记录日志并回退默认打开。"""
    threads = _validate_decode_threads(decode_threads)
    if threads is not None:
        backend = getattr(cv2, "CAP_FFMPEG", None)
        prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
        if backend is None or prop is None:
            _logger.warning(
                "当前 OpenCV 缺少 CAP_FFMPEG/CAP_PROP_N_THREADS，视频 %s 回退默认打开", path
            )
        else:
            cap = None
            try:
                cap = cv2.VideoCapture(str(path), backend, [prop, threads])
            except (TypeError, cv2.error) as exc:
                _logger.warning(
                    "视频后端拒绝按 decode_threads=%d 打开 %s（%s），回退默认打开",
                    threads,
                    path,
                    str(exc),
                )
            else:
                if cap.isOpened():
                    return cap
                cap.release()
                _logger.warning(
                    "视频后端按 decode_threads=%d 打开 %s 失败，回退默认打开", threads, path
                )
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoOpenError(path)
    return cap


class VideoSource:
    """一次打开的离线视频。迭代产出 ``Frame``；用完 ``close()``，或用 ``with``。"""

    def __init__(self, path: Path, options: DecodeOptions, cancel: CancelToken | None) -> None:
        self.path = Path(path)
        self.options = options
        self._cancel = cancel
        self._capture = _open_capture(self.path, options.decode_threads)
        try:
            self.meta = _probe(self._capture, self.path)
            if options.strict and (
                not math.isfinite(self.meta.fps_reported) or self.meta.fps_reported <= 0
            ):
                raise VideoFpsUnavailable("视频帧率不可用")
        except BaseException:
            self._capture.release()
            raise
        self.frames_scanned = 0  # 实际 grab/read 到的帧数（含抽帧跳过的）
        self.exhausted = False  # 是否因读不到帧（而非到达 end）结束，供缓存判断"读到结尾"
        self._cursor_dirty = False

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._capture.release()

    def stride(self) -> int:
        sample = self.options.sample_fps
        return max(1, math.ceil(self.meta.fps / sample)) if sample else 1

    def _timestamp(self, index: int, previous: int) -> int:
        fps = self.meta.fps
        if self.options.timestamps == "round_monotonic":
            return max(previous + 1, round(index * 1000 / fps))
        return int(index * 1000.0 / fps)

    def _capture_pos(self) -> float | None:
        raw = self._capture.get(cv2.CAP_PROP_POS_FRAMES)
        if raw is None:
            return None
        try:
            pos = float(raw)
        except (TypeError, ValueError):
            return None
        return pos if math.isfinite(pos) else None

    def _reopen_capture(self) -> None:
        self._capture.release()
        self._capture = _open_capture(self.path, self.options.decode_threads)

    def _rewind_to_start(self) -> None:
        if not self._cursor_dirty and self.frames_scanned == 0 and self._capture_pos() == 0.0:
            return
        if not self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0.0) or self._capture_pos() != 0.0:
            self._reopen_capture()
        self._cursor_dirty = False

    def __iter__(self) -> Iterator[Frame]:
        opts = self.options
        index = 0
        self._cursor_dirty = True
        if opts.seek == "verified":
            if opts.start > 0:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, float(opts.start))
                if int(self._capture.get(cv2.CAP_PROP_POS_FRAMES) or 0) == opts.start:
                    index = opts.start
                else:  # 定位不可靠：重开后从 0 顺序跳过
                    self._reopen_capture()
        elif opts.seek:
            # 定位失败时 OpenCV 通常从 0 继续读；帧序号仍按 start 计（与旧分段实现一致）。
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, float(opts.start))
            index = opts.start
        end = NO_END if opts.end is None else opts.end
        stride = self.stride()
        total = self.meta.frame_count
        use_grab = opts.strict or stride > 1
        grab_source_size = (int(self.meta.width), int(self.meta.height))
        need_size_probe = opts.grab_only and (grab_source_size[0] <= 0 or grab_source_size[1] <= 0)
        previous = -1
        while index <= end:
            if opts.grab_only:
                if not self._capture.grab():
                    self.exhausted = True
                    return
                self.frames_scanned += 1
                if self._cancel is not None:
                    self._cancel.raise_if_cancelled()
                if need_size_probe:
                    need_size_probe = False
                    ok, probed = self._capture.retrieve()
                    if ok and probed is not None:
                        shape = getattr(probed, "shape", None)
                        if shape is not None:
                            grab_source_size = (int(shape[1]), int(shape[0]))
                if index >= opts.start and (index % stride == 0 or index == total - 1):
                    previous = self._timestamp(index, previous)
                    yield Frame(index, previous, _EMPTY_FRAME, grab_source_size)
                index += 1
                continue
            if index < opts.start and not opts.strict:
                if not self._capture.grab():
                    self.exhausted = True
                    return
                self.frames_scanned += 1
                if self._cancel is not None:
                    self._cancel.raise_if_cancelled()
                index += 1
                continue
            if use_grab:
                if not self._capture.grab():
                    self.exhausted = True
                    return
            else:
                ok, frame = self._capture.read()
                if not ok:
                    self.exhausted = True
                    return
            self.frames_scanned += 1
            if self._cancel is not None:
                self._cancel.raise_if_cancelled()
            if use_grab:
                if index % stride != 0 and index != total - 1:
                    index += 1
                    continue
                ok, frame = self._capture.retrieve()
                if not ok or frame is None:
                    if opts.strict:
                        raise UndecodableFrame("视频存在不可解码的帧")
                    self.exhausted = True
                    return
            if index >= opts.start:
                shape = getattr(frame, "shape", None)
                source_size = (int(shape[1]), int(shape[0])) if shape is not None else (0, 0)
                previous = self._timestamp(index, previous)
                yield Frame(index, previous, _resize(frame, opts.max_edge), source_size)
            index += 1

    def read_at(self, index: int) -> np.ndarray | None:
        """定位到第 ``index`` 帧读一帧；越界、负数或解码失败返回 None，非整型抛 TypeError。"""
        target = _parse_optional_frame_index(index)
        if target is None:
            return None
        self._cursor_dirty = True
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, float(target))
        ok, frame = self._capture.read()
        if ok:
            self.frames_scanned += 1
        return frame if ok and frame is not None else None

    def iter_at(self, indices: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """按升序非负帧号单趟顺序解码目标帧：非目标帧仅 ``grab()``，命中帧号再 ``retrieve()``。"""
        targets = _parse_frame_indices(indices)
        return self._iter_targets(targets)

    def _iter_targets(self, targets: list[int]) -> Iterator[tuple[int, np.ndarray]]:
        if not targets:
            return
        if self._cancel is not None:
            self._cancel.raise_if_cancelled()
        self._rewind_to_start()
        self._cursor_dirty = True
        max_index = targets[-1]
        wanted = set(targets)
        index = 0
        while index <= max_index:
            if self._cancel is not None:
                self._cancel.raise_if_cancelled()
            if not self._capture.grab():
                return
            self.frames_scanned += 1
            if self._cancel is not None:
                self._cancel.raise_if_cancelled()
            if index in wanted:
                ok, frame = self._capture.retrieve()
                if ok and frame is not None:
                    yield index, frame
            index += 1


def open_video(
    path: Path | str, options: DecodeOptions = DecodeOptions(), cancel: CancelToken | None = None
) -> VideoSource:
    """打开离线视频；打不开抛 ``VideoOpenError``。"""
    return VideoSource(Path(str(path)), options, cancel)


def probe_video(path: Path | str) -> VideoMeta:
    """只读容器元数据（帧率、帧数、尺寸），不解码；单解码线程打开避免无谓拉起满额解码线程池。"""
    with open_video(path, DecodeOptions(decode_threads=1)) as source:
        return source.meta


def read_frame_at(path: Path | str, index: int) -> np.ndarray | None:
    """读取指定帧；视频打不开、帧号为负或读不到时返回 None，非整型帧号抛 TypeError。"""
    target = _parse_optional_frame_index(index)
    if target is None:
        return None
    try:
        source = open_video(path)
    except VideoOpenError:
        return None
    with source:
        return source.read_at(target)


def _iter_frames_from_path(
    path: Path | str,
    targets: list[int],
    cancel: CancelToken | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    if not targets:
        return
    if cancel is not None:
        cancel.raise_if_cancelled()
    try:
        source = open_video(path, cancel=cancel)
    except VideoOpenError:
        return
    with source:
        yield from source.iter_at(targets)


def iter_frames_at(
    path: Path | str,
    indices: Iterable[int],
    *,
    cancel: CancelToken | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """单次打开视频并按升序单趟产出目标帧号对应的 BGR 原帧，避免单 GOP 视频反复重开寻帧。"""
    targets = _parse_frame_indices(indices)
    return _iter_frames_from_path(path, targets, cancel=cancel)


def first_frame_ok(path: Path | str) -> bool:
    """能打开且第一帧可解码（录后处理的视频校验）。"""
    try:
        source = open_video(path)
    except VideoOpenError:
        return False
    with source:
        for frame in source:
            return getattr(frame.bgr, "size", 0) > 0
    return False
