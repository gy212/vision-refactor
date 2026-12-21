# -*- coding: utf-8 -*-
"""唯一的"解码 → 推理"循环 ``extract_pose_sequence``、提取预设 ``ExtractionProfile`` 与作用域缓存 ``pose_cache``（设计文档 §6.3）。

``workers > 1`` 时沿用旧的分段方案：每段从 ``seg_start - 15`` 定位开始读，前 15 帧只做跟踪预热，
结果标记 ``tracking="segmented"``。分段按分段边界定位读取，保不住 ``profile.decode`` 的
``start``/``end``/``sample_fps`` 语义，这些选项非默认值时退回顺序跟踪（和帧数未知时一样）。
``with pose_cache():`` 内同一视频、同一引擎与预设只推理一次；顺序跟踪的请求不会命中分段结果。
前缀复用只在"第 t 行 = 第 t 帧"成立时发生（``start=0``、不抽帧、不定位、不缩放），其余情形
只认终点相同的命中；是否读到结尾由 ``VideoSource.exhausted`` 判定，不从行数反推。
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from core.foundation.paths import models_dir as default_models_dir
from core.foundation.tasks import CancelToken, Cancelled, TaskGroup, from_stopped
from core.media.video_source import DecodeOptions, VideoOpenError, open_video, probe_video
from core.pose.engine import EngineSpec, create_engine
from core.pose.landmarks import LANDMARK_COUNT, landmarks_to_array
from core.pose.sequence import PoseSequence, SegmentWarmup, SourceMeta
from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY

SEGMENT_WARMUP_FRAMES = 15
ProgressFn = Callable[[int, int], None]
EngineFactory = Callable[[], object]
# (media.Frame, pose_landmarks 或 None)，顺序跟踪时逐帧回调
FrameHook = Callable[[object, object], None]


@dataclass(frozen=True)
class ExtractionProfile:
    """名称 + 解码选项 + 引擎构造方式。``lazy_engine``：读到第一帧才构造引擎（练习分析 v4）。"""

    name: str
    decode: DecodeOptions = DecodeOptions()
    lazy_engine: bool = False
    download_models: bool = True


FORMAL = ExtractionProfile("formal")


def profile_with_decode_threads(
    profile: ExtractionProfile, decode_threads: int | None
) -> ExtractionProfile:
    """返回附带文件解码线程预算的新预设；``decode_threads=None`` 时原样返回。"""
    if decode_threads is None:
        return profile
    return replace(profile, decode=replace(profile.decode, decode_threads=decode_threads))


def practice_v4_profile(*, sample_fps: float, max_edge: int) -> ExtractionProfile:
    """练习分析 v4：抽帧与长边上限取自 ``FeedbackConfig``（可被 ``feedback_config.json`` 覆盖）。"""
    return ExtractionProfile(
        "practice_v4",
        DecodeOptions(
            sample_fps=sample_fps or None,
            max_edge=max_edge,
            timestamps="round_monotonic",
            strict=True,
        ),
        lazy_engine=True,
        download_models=False,
    )


PRACTICE_V4 = practice_v4_profile(sample_fps=0.0, max_edge=1920)


def formal_engine(pose_variant: str) -> EngineSpec:
    """正式评估与模板特征：VIDEO 模式、不跑手部。"""
    return EngineSpec(pose_variant=pose_variant, running_mode="video", enable_hands=False)


def practice_engine(pose_variant: str) -> EngineSpec:
    """练习分析：CPU、VIDEO 模式、不跑手部。"""
    return EngineSpec(
        pose_variant=pose_variant, enable_hands=False, delegate="cpu", running_mode="video"
    )


# --------------------------------------------------------------------------- #
# 作用域缓存
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PoseCacheKey:
    """单次姿态提取请求的规范缓存键（忽略 decode.end 与 decode_threads）。"""

    file_id: tuple[object, ...]
    engine: EngineSpec
    profile_name: str
    decode: DecodeOptions
    lazy_engine: bool
    tracking: tuple[object, ...]

    @property
    def is_sequential(self) -> bool:
        return self.tracking == ("sequential",)


@dataclass(frozen=True)
class PoseCacheEntry:
    """作用域缓存中的单条姿态序列记录及其读帧终点与 EOF 边界。"""

    end: int | None
    reached_eof: bool
    sequence: PoseSequence


def file_cache_key(video: Path | str) -> tuple[object, ...]:
    """返回视频规范身份键：真文件走 inode，无 inode 回退规范路径，缺失走虚拟键。"""
    path = Path(str(video))
    try:
        st = path.stat()
    except OSError:
        return ("virtual", str(path))
    if st.st_ino:
        return ("inode", int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    return ("path", os.path.normcase(str(path.resolve())), int(st.st_size), int(st.st_mtime_ns))


def same_video_source(first: Path | str, second: Path | str) -> bool:
    """判断两路输入是否指向同一物理文件或同一虚拟回放源。"""
    p1, p2 = Path(str(first)), Path(str(second))
    return str(p1) == str(p2) or file_cache_key(p1) == file_cache_key(p2)


def pose_cache_key(
    video: Path | str, engine: EngineSpec, profile: ExtractionProfile, workers: int
) -> PoseCacheKey:
    decode = replace(profile.decode, end=None, decode_threads=None)
    tracking = ("segmented", workers) if workers > 1 else ("sequential",)
    return PoseCacheKey(
        file_cache_key(video), engine, profile.name, decode, profile.lazy_engine, tracking
    )


def _prefix_safe(decode: DecodeOptions) -> bool:
    """仅从 0 开始、不抽帧、不定位、不缩放时"第 t 行 = 第 t 帧"，允许前缀复用。"""
    return (
        decode.start == 0 and not decode.sample_fps and not decode.seek and decode.max_edge is None
    )


class PoseCache:
    """当前线程（ContextVar）的作用域姿态缓存：唯一管理条目读写、前缀/EOF 边界与退出清理。"""

    def __init__(self) -> None:
        self._entries: dict[PoseCacheKey, list[PoseCacheEntry]] = {}

    def lookup(self, key: PoseCacheKey, end: int | None) -> PoseSequence | None:
        """先查精确终点/EOF 命中，再对因果顺序且 ``end >= 0`` 的请求做安全前缀切片。"""
        bucket = self._entries.get(key)
        if not bucket:
            return None
        for entry in bucket:
            if entry.end == end or (end is None and entry.reached_eof):
                return entry.sequence
        if key.is_sequential and _prefix_safe(key.decode) and end is not None and end >= 0:
            for entry in bucket:
                if entry.reached_eof or (entry.end is not None and entry.end >= end):
                    return entry.sequence.prefix(end)
        return None

    def store(
        self,
        key: PoseCacheKey,
        sequence: PoseSequence,
        *,
        end: int | None,
        reached_eof: bool,
    ) -> None:
        """按 ``(end, reached_eof, id(sequence))`` 幂等写入缓存条目。"""
        bucket = self._entries.setdefault(key, [])
        sig = (end, reached_eof, id(sequence))
        if any((entry.end, entry.reached_eof, id(entry.sequence)) == sig for entry in bucket):
            return
        bucket.append(PoseCacheEntry(end=end, reached_eof=reached_eof, sequence=sequence))

    def find_complete(self, video: Path | str) -> PoseSequence | None:
        """按视频规范键查找非空完整序列，优先从头未抽帧条目。"""
        file_id = file_cache_key(video)
        fallback: PoseSequence | None = None
        for key, bucket in self._entries.items():
            if key.file_id != file_id:
                continue
            prefer = key.decode.start == 0 and not key.decode.sample_fps
            for entry in bucket:
                if (entry.reached_eof or entry.end is None) and len(entry.sequence) > 0:
                    if prefer:
                        return entry.sequence
                    if fallback is None:
                        fallback = entry.sequence
        return fallback

    def clear(self) -> None:
        """清空全部缓存条目，断开对 ``PoseSequence`` 的引用。"""
        self._entries.clear()

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._entries.values())

    def __bool__(self) -> bool:
        return bool(self._entries)


_CACHE: ContextVar[PoseCache | None] = ContextVar("pose_cache", default=None)


@contextmanager
def pose_cache(*, isolated: bool = False) -> Iterator[None]:
    """作用域内缓存提取结果，离开即清空；仅对当前线程（上下文）生效。

    默认可重入（沿用外层）；``isolated=True`` 强制开启独立作用域且退出即释放。
    """
    if not isolated and _CACHE.get() is not None:
        yield
        return
    cache = PoseCache()
    token = _CACHE.set(cache)
    try:
        yield
    finally:
        _CACHE.reset(token)
        cache.clear()


def current_pose_cache() -> PoseCache | None:
    """返回当前线程（上下文）的作用域姿态缓存；不在 ``pose_cache`` 作用域内时返回 None。"""
    return _CACHE.get()


def resolve_engine_factory(
    engine: EngineSpec, profile: ExtractionProfile, engine_factory: EngineFactory | None
) -> EngineFactory:
    """解析推理引擎构造工厂：外部未注入时在调用线程单次解析默认模型目录。"""
    if engine_factory is not None:
        return engine_factory
    directory = default_models_dir()
    return lambda: create_engine(engine, models_dir=directory, download=profile.download_models)


# --------------------------------------------------------------------------- #
# 提取
# --------------------------------------------------------------------------- #


def _close(engine) -> None:
    close = getattr(engine, "close", None)
    if callable(close):
        close()


def _meta(
    source_meta,
    engine: EngineSpec,
    profile: ExtractionProfile,
    tracking: str,
    *,
    frames_scanned: int = 0,
    stride: int = 1,
    inference_size=(0, 0),
) -> SourceMeta:
    return SourceMeta(
        video=str(source_meta.path),
        fps=source_meta.fps,
        fps_reported=source_meta.fps_reported,
        frame_count=source_meta.frame_count,
        width=source_meta.width,
        height=source_meta.height,
        engine=engine,
        profile=profile.name,
        tracking=tracking,
        validity_policy=MEDIAPIPE_VALIDITY_POLICY,
        valid_conf_thr=float(DEFAULT_VALID_CONF_THR),
        frames_scanned=frames_scanned,
        stride=stride,
        inference_size=inference_size,
    )


def extract_sequential(
    video: Path,
    engine: EngineSpec,
    profile: ExtractionProfile,
    factory: EngineFactory,
    cancel: CancelToken | None,
    progress: ProgressFn | None,
    on_frame: FrameHook | None = None,
    *,
    infer_gate: Any = None,
) -> tuple[PoseSequence, bool]:
    """返回 ``(序列, exhausted)``；``exhausted`` 为真表示因读不到帧结束，而非到达 ``decode.end``。"""
    rows: list[np.ndarray] = []
    detected, frame_index, t_ms, source_wh = [], [], [], []
    inference_size = (0, 0)
    pipe = None
    with open_video(video, profile.decode, cancel) as source:
        total = source.meta.frame_count
        try:
            if not profile.lazy_engine:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                pipe = factory()
            for frame in source:
                if pipe is None:
                    pipe = factory()
                with infer_gate.acquire(cancel) if infer_gate is not None else nullcontext():
                    pose_landmarks, _hands = pipe.infer(frame.bgr, timestamp_ms=frame.t_ms)
                hit = pose_landmarks is not None
                row = landmarks_to_array(pose_landmarks) if hit else np.zeros((LANDMARK_COUNT, 4))
                rows.append(row)
                detected.append(hit)
                frame_index.append(frame.index)
                t_ms.append(frame.t_ms)
                source_wh.append(frame.source_size)
                if on_frame is not None:
                    on_frame(frame, pose_landmarks)
                shape = getattr(frame.bgr, "shape", None)
                if shape is not None:
                    inference_size = (int(shape[1]), int(shape[0]))
                done = len(rows)
                if progress is not None and ((done % 10 == 0) or (total > 0 and done == total)):
                    progress(done, total)
        finally:
            if pipe is not None:
                _close(pipe)
        if cancel is not None:
            cancel.raise_if_cancelled()
        meta = _meta(
            source.meta,
            engine,
            profile,
            "sequential",
            frames_scanned=source.frames_scanned,
            stride=source.stride(),
            inference_size=inference_size,
        )
        exhausted = source.exhausted
    n = len(rows)
    return (
        PoseSequence(
            landmarks=np.stack(rows, axis=0) if rows else np.zeros((0, LANDMARK_COUNT, 4)),
            detected=np.asarray(detected, dtype=bool),
            decoded=np.ones((n,), dtype=bool),
            frame_index=np.asarray(frame_index, dtype=np.int64),
            t_ms=np.asarray(t_ms, dtype=np.int64),
            source_wh=np.asarray(source_wh, dtype=np.int64).reshape(n, 2),
            meta=meta,
        ),
        exhausted,
    )


def _segments(total: int, workers: int) -> list[tuple[int, int]]:
    segs = []
    for k in range(workers):
        s = (k * total) // workers
        e = ((k + 1) * total) // workers - 1
        if e >= s:
            segs.append((s, e))
    return segs


def _run_segment(
    video: Path,
    seg_range: tuple[int, int],
    decode,
    factory: EngineFactory,
    shared: CancelToken,
    buffers: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    callbacks: tuple[Callable[[], None], Callable[[BaseException], None]],
    warmups: dict[int, SegmentWarmup],
) -> None:
    seg_start, seg_end = seg_range
    landmarks, detected, decoded, t_ms, source_wh = buffers
    advance, fail = callbacks
    warm_start = max(0, seg_start - SEGMENT_WARMUP_FRAMES)
    options = replace(decode, start=warm_start, end=seg_end, seek=True)
    warm_rows: list[np.ndarray] = []
    warm_hit: list[bool] = []
    pipe = None
    try:
        if shared.cancelled:
            return
        try:
            source = open_video(video, options, shared)
        except VideoOpenError:
            raise RuntimeError(f"无法打开视频分段：{video}") from None
        with source:
            pipe = factory()
            for frame in source:
                pose_landmarks, _hands = pipe.infer(frame.bgr, timestamp_ms=frame.t_ms)
                hit = pose_landmarks is not None
                row = landmarks_to_array(pose_landmarks) if hit else np.zeros((LANDMARK_COUNT, 4))
                if frame.index >= seg_start:
                    landmarks[frame.index] = row
                    detected[frame.index] = hit
                    decoded[frame.index] = True
                    t_ms[frame.index] = frame.t_ms
                    source_wh[frame.index] = frame.source_size
                    advance()
                else:
                    warm_rows.append(row)
                    warm_hit.append(hit)
    except Cancelled:
        pass  # 其它段失败或外部取消：本段停止读帧，与旧实现跳出循环一致
    except BaseException as exc:  # 线程里的失败必须交给调用方
        fail(exc)
    finally:
        if pipe is not None:
            try:
                _close(pipe)
            except BaseException as exc:
                fail(exc)
        warmups[seg_start] = SegmentWarmup(
            seg_start,
            seg_end,
            np.stack(warm_rows, axis=0) if warm_rows else np.zeros((0, LANDMARK_COUNT, 4)),
            np.asarray(warm_hit, dtype=bool),
        )


def _segmented(
    video: Path,
    engine: EngineSpec,
    profile: ExtractionProfile,
    factory: EngineFactory,
    workers: int,
    source_meta,
    cancel: CancelToken | None,
    progress: ProgressFn | None,
) -> PoseSequence:
    total = source_meta.frame_count
    landmarks = np.zeros((total, LANDMARK_COUNT, 4))
    detected = np.zeros((total,), dtype=bool)
    decoded = np.zeros((total,), dtype=bool)
    t_ms = np.zeros((total,), dtype=np.int64)
    source_wh = np.zeros((total, 2), dtype=np.int64)
    buffers = (landmarks, detected, decoded, t_ms, source_wh)
    shared = from_stopped(lambda: cancel is not None and cancel.cancelled)
    errors: list[BaseException] = []
    warmups: dict[int, SegmentWarmup] = {}
    lock = threading.Lock()
    done = 0

    def advance() -> None:
        nonlocal done
        with lock:
            done += 1
            d = done
        if progress is not None and ((d % 10 == 0) or d == total):
            progress(d, total)

    def fail(exc: BaseException) -> None:
        with lock:
            errors.append(exc)
        shared.cancel("error")

    callbacks = (advance, fail)
    group = TaskGroup("pose-extract")
    handles = [
        group.spawn(
            f"segment-{s}",
            lambda _t, r=(s, e): _run_segment(
                video, r, profile.decode, factory, shared, buffers, callbacks, warmups
            ),
            owner="extract_pose_sequence",
        )
        for s, e in _segments(total, workers)
    ]
    for handle in handles:
        handle.join()
    if errors:
        raise errors[0]
    shared.raise_if_cancelled()
    return PoseSequence(
        landmarks=landmarks,
        detected=detected,
        decoded=decoded,
        frame_index=np.arange(total, dtype=np.int64),
        t_ms=t_ms,
        source_wh=source_wh,
        meta=_meta(source_meta, engine, profile, "segmented"),
        segments=tuple(warmups[s] for s in sorted(warmups)),
    )


def _segmentable(decode) -> bool:
    """分段方案（每段按 ``seg_start``/``seg_end`` 定位读取）无法保持 ``start``/``end``/``sample_fps``
    的语义：定位是按分段边界算的，不是按 ``decode.start``；抽帧的步长、保底末帧也是整段才有意义。
    这些选项非默认值时退回顺序跟踪，和"帧数未知退回顺序"一样处理（§6.3 实现补充）。
    """
    return decode.start == 0 and decode.end is None and not decode.sample_fps


def extract_pose_sequence(
    video: Path | str,
    engine: EngineSpec,
    profile: ExtractionProfile = FORMAL,
    *,
    workers: int = 1,
    decode_threads: int | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressFn | None = None,
    engine_factory: EngineFactory | None = None,
    on_frame: FrameHook | None = None,
) -> PoseSequence:
    """解码并逐帧推理，返回 ``PoseSequence``。取消抛 ``Cancelled``；打不开抛 ``VideoOpenError``。

    ``workers > 1`` 仅在已知帧数且 ``start``/``end``/``sample_fps`` 为默认值时分段并行，否则顺序跟踪。
    注入 ``engine_factory`` 或 ``on_frame`` 时绕过缓存（``on_frame`` 强制顺序跟踪并逐帧回调）。
    模型目录在调用线程单次解析后再交给各段引擎。
    """
    if cancel is not None:
        cancel.raise_if_cancelled()
    video = Path(str(video))
    effective_profile = profile_with_decode_threads(profile, decode_threads)
    workers = 1 if on_frame is not None else max(1, int(workers))
    factory = resolve_engine_factory(engine, effective_profile, engine_factory)
    cache = _CACHE.get() if engine_factory is None and on_frame is None else None
    source_meta = None
    if workers > 1 and _segmentable(effective_profile.decode):
        source_meta = probe_video(video)
        if source_meta.frame_count <= 0:
            workers = 1  # 帧数未知无法分段，退回顺序跟踪
    else:
        workers = 1  # start/end/sample_fps 非默认值，分段保不住语义，退回顺序跟踪
    key = pose_cache_key(video, engine, effective_profile, workers) if cache is not None else None
    if cache is not None and key is not None:
        hit = cache.lookup(key, effective_profile.decode.end)
        if hit is not None:
            return hit
    if workers > 1:
        seq = _segmented(
            video, engine, effective_profile, factory, workers, source_meta, cancel, progress
        )
        reached_eof = True  # 分段方案要求容器给出帧数，覆盖全部帧即读到结尾
    else:
        seq, reached_eof = extract_sequential(
            video, engine, effective_profile, factory, cancel, progress, on_frame
        )
    if cache is not None and key is not None:
        if cancel is not None:
            cancel.raise_if_cancelled()
        cache.store(key, seq, end=effective_profile.decode.end, reached_eof=reached_eof)
    return seq
