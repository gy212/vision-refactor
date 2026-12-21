# -*- coding: utf-8 -*-
"""模板预览的有界只读帧缓存与后台顺读核对会话，并重导出 ``template_preview_frames`` 纯契约。

主线程仅执行轻量 ``read_at`` 快速预览；精确帧号核对经独立 ``TaskGroup("template-preview")``
单工作线程调用 ``core.media.iter_frames_at`` 完成，与模板生成 ``busy`` 状态完全解耦。
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from apps.tk.controllers.template_preview_frames import (
    NUDGE_DELTAS as NUDGE_DELTAS,
    ExactFramesIter as ExactFramesIter,
    PreviewFrame as PreviewFrame,
    PreviewStatus as PreviewStatus,
    format_preview_title as format_preview_title,
    frame_ranges_for_times as frame_ranges_for_times,
    min_duration_seconds as min_duration_seconds,
    min_step_seconds as min_step_seconds,
    nudge_time as nudge_time,
    sec_to_frame as sec_to_frame,
)
from core.foundation import CancelToken, Cancelled, Epoch, TaskGroup
from core.media import VideoMeta, iter_frames_at

logger = logging.getLogger(__name__)
DEFAULT_EXACT_CACHE_MAX_BYTES: int = 64 * 1024 * 1024
DEFAULT_EXACT_CACHE_MAX_ENTRIES: int = 24
_CLOSE_BUDGET_S: float = 1.0
Post = Callable[[Callable[[], Any]], Any]
CacheKey = tuple[int, str, int]


class _ViewTarget(NamedTuple):
    view: str
    path: Path
    norm_path: str
    frame_index: int
    frame_count: int


class _ConfirmJob(NamedTuple):
    source_epoch: int
    request_epoch: int
    cancel: CancelToken
    target_key: tuple[tuple[str, str, int], ...]
    targets: tuple[_ViewTarget, ...]


def _freeze_frame(bgr: Any) -> Any:
    if not isinstance(bgr, np.ndarray):
        return bgr
    arr = bgr if bgr.flags.owndata else bgr.copy()
    if arr.flags.writeable:
        arr.setflags(write=False)
    return arr


class _BoundedFrameCache:
    """按字节与条目双上界维护的只读精确帧 LRU 缓存（由调用方持锁访问）。"""

    def __init__(self, *, max_bytes: int, max_entries: int) -> None:
        self._max_bytes = max(0, int(max_bytes))
        self._max_entries = max(0, int(max_entries))
        self.entries: OrderedDict[CacheKey, tuple[Any, int]] = OrderedDict()
        self.total_bytes = 0

    def get(self, key: CacheKey) -> tuple[bool, Any]:
        item = self.entries.get(key)
        if item is None:
            return False, None
        self.entries.move_to_end(key)
        return True, item[0]

    def put(self, key: CacheKey, bgr: Any) -> None:
        if bgr is None:
            return
        frozen = _freeze_frame(bgr)
        size = int(frozen.nbytes) if isinstance(frozen, np.ndarray) else 0
        old = self.entries.pop(key, None)
        if old is not None:
            self.total_bytes -= old[1]
        if self._max_entries <= 0 or self._max_bytes <= 0 or size > self._max_bytes:
            return
        self.entries[key] = (frozen, size)
        self.total_bytes += size
        while len(self.entries) > self._max_entries or self.total_bytes > self._max_bytes:
            self.total_bytes -= self.entries.popitem(last=False)[1][1]

    def clear(self) -> None:
        self.entries.clear()
        self.total_bytes = 0


def _build_targets(t_s: float, metas: Mapping[str, VideoMeta]) -> tuple[_ViewTarget, ...]:
    items: list[_ViewTarget] = []
    for view, meta in metas.items():
        path = Path(meta.path)
        count = int(meta.frame_count)
        norm = os.path.normcase(str(path.resolve(strict=False)))
        items.append(_ViewTarget(view, path, norm, sec_to_frame(t_s, meta.fps, count), count))
    return tuple(items)


class TemplatePreviewSession:
    """管理模板预览的快速近似读取、单线程最新覆盖顺读核对与双代次防覆盖。"""

    def __init__(
        self,
        post: Post,
        on_frames: Callable[[dict[str, PreviewFrame]], Any],
        *,
        iter_frames: ExactFramesIter | None = None,
        max_cache_bytes: int = DEFAULT_EXACT_CACHE_MAX_BYTES,
        max_cache_entries: int = DEFAULT_EXACT_CACHE_MAX_ENTRIES,
        prefetch_deltas: Sequence[int] = NUDGE_DELTAS,
    ) -> None:
        self._post = post
        self._on_frames = on_frames
        self._iter_frames: ExactFramesIter = iter_frames_at if iter_frames is None else iter_frames
        self._prefetch_deltas = tuple(int(d) for d in prefetch_deltas)
        self._cache = _BoundedFrameCache(max_bytes=max_cache_bytes, max_entries=max_cache_entries)
        self._source_epoch = Epoch()
        self._request_epoch = Epoch()
        self._tasks = TaskGroup("template-preview")
        self._lock = threading.Lock()
        self._active_job: _ConfirmJob | None = None
        self._pending_job: _ConfirmJob | None = None
        self._worker_running = False
        self._closed = False

    @property
    def busy(self) -> bool:
        with self._lock:
            if self._worker_running:
                return True
        return bool(self._tasks.pending())

    @property
    def cache_bytes(self) -> int:
        with self._lock:
            return self._cache.total_bytes

    @property
    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache.entries)

    def _cancel_jobs_locked(self, reason: str) -> None:
        if self._pending_job is not None:
            self._pending_job.cancel.cancel(reason)
            self._pending_job = None
        if self._active_job is not None:
            self._active_job.cancel.cancel(reason)

    def _is_current_locked(self, job: _ConfirmJob) -> bool:
        return (
            not self._closed
            and not job.cancel.cancelled
            and self._source_epoch.is_current(job.source_epoch)
            and self._request_epoch.is_current(job.request_epoch)
        )

    def _is_current(self, job: _ConfirmJob) -> bool:
        with self._lock:
            return self._is_current_locked(job)

    def _lookup_locked(
        self, source_stamp: int, targets: Sequence[_ViewTarget]
    ) -> tuple[dict[str, PreviewFrame], list[_ViewTarget]]:
        out: dict[str, PreviewFrame] = {}
        misses: list[_ViewTarget] = []
        for t in targets:
            hit, bgr = self._cache.get((source_stamp, t.norm_path, t.frame_index))
            if hit:
                out[t.view] = PreviewFrame(t.frame_index, bgr, "exact")
            else:
                misses.append(t)
        return out, misses

    def read_fast(
        self, t_s: float, metas: Mapping[str, VideoMeta], sources: Mapping[str, Any]
    ) -> dict[str, PreviewFrame]:
        """快速预览：推进请求代次并取消在途核对，缓存命中返 ``exact``，未命中走 ``read_at``。"""
        if not metas:
            return {}
        targets = _build_targets(t_s, metas)
        with self._lock:
            if self._closed:
                return {}
            self._request_epoch.advance()
            self._cancel_jobs_locked("scrub")
            out, misses = self._lookup_locked(self._source_epoch.current, targets)
        for t in misses:
            bgr = sources[t.view].read_at(t.frame_index)
            out[t.view] = PreviewFrame(t.frame_index, bgr, "preview")
        return out

    def confirm(
        self, t_s: float, metas: Mapping[str, VideoMeta], sources: Mapping[str, Any]
    ) -> dict[str, PreviewFrame]:
        """精确确认：全命中 0ms 直出；同目标在途去重；否则返占位并派发单线程顺读。"""
        if not metas:
            return {}
        targets = _build_targets(t_s, metas)
        target_key = tuple(sorted((t.view, t.norm_path, t.frame_index) for t in targets))
        with self._lock:
            if self._closed:
                return {}
            source_stamp = self._source_epoch.current
            out, misses = self._lookup_locked(source_stamp, targets)
            if not misses:
                self._request_epoch.advance()
                self._cancel_jobs_locked("superseded")
                return out
        for t in misses:
            bgr = sources[t.view].read_at(t.frame_index)
            out[t.view] = PreviewFrame(t.frame_index, bgr, "confirming")
        need_spawn = False
        with self._lock:
            if self._closed or not self._source_epoch.is_current(source_stamp):
                return {}
            cur = self._pending_job if self._pending_job is not None else self._active_job
            same = (
                cur is not None
                and not cur.cancel.cancelled
                and cur.source_epoch == source_stamp
                and cur.target_key == target_key
            )
            if not same:
                req_epoch = self._request_epoch.advance()
                self._cancel_jobs_locked("superseded")
                self._pending_job = _ConfirmJob(
                    source_stamp, req_epoch, CancelToken(), target_key, targets
                )
                if not self._worker_running:
                    self._worker_running = need_spawn = True
        if need_spawn:
            try:
                self._tasks.spawn(
                    "confirm-preview",
                    self._worker_loop,
                    owner="preview",
                    close_budget_s=_CLOSE_BUDGET_S,
                )
            except Exception:
                with self._lock:
                    self._worker_running = False
                    self._pending_job = None
                raise
        return out

    def _worker_loop(self, group_token: CancelToken) -> None:
        exited_cleanly = False
        try:
            while True:
                with self._lock:
                    self._active_job = None
                    if self._closed or group_token.cancelled:
                        self._pending_job = None
                        job = None
                    else:
                        job, self._pending_job = self._pending_job, None
                    if job is None:
                        exited_cleanly = True
                        self._worker_running = False
                        return
                    if not self._is_current_locked(job):
                        continue
                    self._active_job = job
                self._execute_job(job)
        finally:
            if not exited_cleanly:
                with self._lock:
                    self._active_job = None
                    self._pending_job = None
                    self._worker_running = False

    def _execute_job(self, job: _ConfirmJob) -> None:
        results: dict[str, PreviewFrame] = {}
        for target in job.targets:
            frame = self._confirm_target(job, target)
            if frame is None:
                return
            results[target.view] = frame
        if self._is_current(job):
            self._post(lambda j=job, f=results: self._is_current(j) and self._on_frames(f))

    def _confirm_target(self, job: _ConfirmJob, target: _ViewTarget) -> PreviewFrame | None:
        key = (job.source_epoch, target.norm_path, target.frame_index)
        with self._lock:
            if not self._is_current_locked(job):
                return None
            hit, cached_bgr = self._cache.get(key)
            if hit:
                return PreviewFrame(target.frame_index, cached_bgr, "exact")
            upper = max(target.frame_index, target.frame_count - 1)
            candidates = {target.frame_index} | {
                max(0, min(upper, target.frame_index + d)) for d in self._prefetch_deltas
            }
            indices = [
                i
                for i in sorted(candidates)
                if i == target.frame_index
                or (job.source_epoch, target.norm_path, i) not in self._cache.entries
            ]
        target_bgr: Any = None
        try:
            stream = self._iter_frames(target.path, indices, cancel=job.cancel)
            ctx = (
                contextlib.closing(stream)
                if isinstance(stream, Generator)
                else contextlib.nullcontext(stream)
            )
            with ctx as it:
                for f_idx, bgr in it:
                    if not self._is_current(job):
                        return None
                    if f_idx == target.frame_index:
                        target_bgr = _freeze_frame(bgr)
                    elif bgr is not None:
                        with self._lock:
                            if not self._is_current_locked(job):
                                return None
                            self._cache.put((job.source_epoch, target.norm_path, f_idx), bgr)
        except Cancelled:
            return None
        except Exception as exc:
            logger.warning("模板预览精确核对失败：%s", exc)
            return (
                PreviewFrame(target.frame_index, None, "unavailable")
                if self._is_current(job)
                else None
            )
        with self._lock:
            if not self._is_current_locked(job):
                return None
            if target_bgr is None:
                return PreviewFrame(target.frame_index, None, "unavailable")
            self._cache.put(key, target_bgr)
        return PreviewFrame(target.frame_index, target_bgr, "exact")

    def cancel(self, reason: str = "cancelled") -> None:
        """取消在途核对并推进请求代次（保留已核实帧缓存）。"""
        with self._lock:
            self._request_epoch.advance()
            self._cancel_jobs_locked(reason)

    def invalidate(self, reason: str = "invalidated") -> None:
        """因切视角或开始生成使在途核对失效（保留帧缓存以便同帧 0ms 复用）。"""
        self.cancel(reason)

    def reset_source(self, reason: str = "source_changed") -> None:
        """切换视频源成功或清空来源时推进双代次、清空缓存并异步取消旧任务。"""
        with self._lock:
            self._source_epoch.advance()
            self._request_epoch.advance()
            self._cache.clear()
            self._cancel_jobs_locked(reason)

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """等待后台核对工作线程彻底退出；超时返回 ``False``。"""
        deadline = time.monotonic() + max(0.0, float(timeout))
        waiter = threading.Event()
        while True:
            with self._lock:
                running = self._worker_running
            if not running and not self._tasks.pending():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            waiter.wait(min(0.01, remaining))

    def close(self) -> None:
        """关闭会话：推进双代次、清空缓存、取消并在关窗预算内等待工作线程退出。"""
        with self._lock:
            self._closed = True
            self._source_epoch.advance()
            self._request_epoch.advance()
            self._cache.clear()
            self._cancel_jobs_locked("dialog_close")
        self._tasks.cancel(reason="dialog_close")
        unfinished = self._tasks.join_until(self._tasks.close_deadline())
        if unfinished:
            logger.warning("模板预览核对线程在关窗预算内未退出：%s", unfinished)
