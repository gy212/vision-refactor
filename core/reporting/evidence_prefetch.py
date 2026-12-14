# -*- coding: utf-8 -*-
"""证据原始帧的后台分批预取与代次隔离协调器：后台线程仅解码只读 BGR 原帧，主线程按需取帧。

严格不依赖 Tk 或图像控件；经 ``core.foundation.TaskGroup`` / ``CancelToken`` / ``Epoch`` 管控单工作线程，
确保快速切换考生或关闭窗口时即时取消在途解码、不泄漏线程与视频句柄、不串写跨记录原帧。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from core.foundation.epoch import Epoch
from core.foundation.tasks import Cancelled, CancelToken, TaskGroup
from core.reporting.evidence_frames import (
    DEFAULT_RAW_FRAME_BUDGET_BYTES,
    RawFrameCache,
    RawFrameKey,
    VideoFrameReadTask,
    VideoIdentity,
    iter_planned_evidence_frames,
    plan_chunked_video_reads,
    plan_video_frame_reads,
    resolve_record_identity,
    resolve_video_identity,
    resolve_view_video_path,
)
from core.reporting.evidence_selection import EvidenceSelection
from core.reporting.practice_types import NormalizedCheck, parse_nonneg_int

_logger = logging.getLogger(__name__)

CheckViewSelector = Callable[
    [NormalizedCheck, Mapping[str, Mapping[str, Any]]],
    Mapping[str, EvidenceSelection],
]


@dataclass
class _PrefetchJob:
    epoch_stamp: int
    record_identity: str
    cancel: CancelToken
    tasks: tuple[VideoFrameReadTask, ...]
    key_by_target: dict[tuple[Path, int], RawFrameKey]
    remaining_keys: set[RawFrameKey]
    chunk_budget_bytes: int
    protected_keys: frozenset[RawFrameKey]


@dataclass(frozen=True)
class _BatchContext:
    epoch_stamp: int
    record_identity: str
    record: Mapping[str, Any]
    checks: tuple[NormalizedCheck, ...]
    catalog: Mapping[str, Mapping[str, Any]]
    video_dir: Path | None
    video_paths: Mapping[str, Path | str] | None
    cache_prefix: str
    views: tuple[str, ...]
    select_views: CheckViewSelector


def _order_remaining_checks(
    checks: Sequence[NormalizedCheck],
    current_check_id: str | None,
    *,
    wrap: bool = True,
) -> list[NormalizedCheck]:
    if not current_check_id:
        return list(checks) if wrap else []
    for idx, check in enumerate(checks):
        if check.id == current_check_id:
            if wrap:
                return [*checks[idx + 1 :], *checks[:idx]]
            return list(checks[idx + 1 :])
    if not wrap:
        return []
    return [check for check in checks if check.id != current_check_id]


def _freeze_decoded_frame(frame: np.ndarray) -> np.ndarray:
    """将刚解码的独占帧就地置为只读，避免入缓存时额外拷贝。"""
    if isinstance(frame, np.ndarray) and frame.flags.writeable and frame.base is None:
        frame.setflags(write=False)
    return frame


class EvidenceFramePrefetcher:
    """管理单结果页实例的只读原帧字节预算缓存与单工作线程分批预取。"""

    def __init__(self, *, max_bytes: int = DEFAULT_RAW_FRAME_BUDGET_BYTES) -> None:
        self._cond = threading.Condition()
        self._epoch = Epoch()
        self._tasks = TaskGroup("evidence-prefetch")
        self._raw_cache = RawFrameCache(max_bytes=max_bytes)
        self._failed_keys: set[RawFrameKey] = set()
        self._known_frame_bytes: dict[Path, int] = {}
        self._active_record_identity: str | None = None
        self._active_view_identities: dict[str, VideoIdentity] = {}
        self._active_video_dir: Path | None = None
        self._current_check_keys: frozenset[RawFrameKey] = frozenset()
        self._batch_context: _BatchContext | None = None
        self._active_job: _PrefetchJob | None = None
        self._queued_job: _PrefetchJob | None = None
        self._worker_running = False
        self._closed = False

    @property
    def cache_bytes(self) -> int:
        with self._cond:
            return self._raw_cache.total_bytes

    @property
    def max_bytes(self) -> int:
        return self._raw_cache.max_bytes

    @property
    def cached_frame_count(self) -> int:
        with self._cond:
            return len(self._raw_cache)

    def has_raw_frame(self, key: RawFrameKey) -> bool:
        with self._cond:
            return self._raw_cache.contains(key)

    def resolve_target(
        self,
        record: Mapping[str, Any],
        view: str,
        frame_idx: int,
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
    ) -> tuple[Path, RawFrameKey] | tuple[None, None]:
        """解析视图本地路径与原帧隔离键 ``(record_identity, video_identity, frame_idx)``。"""
        video_path = resolve_view_video_path(record, view, video_dir, video_paths=video_paths)
        if video_path is None:
            return None, None
        record_identity = resolve_record_identity(record, cache_prefix)
        video_identity = resolve_video_identity(video_path)
        return video_path, (record_identity, video_identity, frame_idx)

    def ensure_session(
        self,
        record_identity: str,
        targets: Mapping[str, tuple[Path, RawFrameKey]],
    ) -> None:
        """同步当前记录/视频源会话；即便缩略图命中缓存，切到另一记录或视频目录也立即取消旧预取。"""
        with self._cond:
            if self._closed:
                return
            self._ensure_session_locked(record_identity, targets)

    def load_current_frames(
        self,
        targets: Mapping[str, tuple[Path, RawFrameKey]],
        *,
        record_identity: str,
    ) -> tuple[dict[str, np.ndarray | None], bool]:
        """当前项优先取帧：先命中缓存或协同等待在途预取，未命中再仅解码当前项所需帧。"""
        results: dict[str, np.ndarray | None] = {}
        missing: dict[str, tuple[Path, RawFrameKey]] = {}
        with self._cond:
            if self._closed:
                return {view: None for view in targets}, False
            self._ensure_session_locked(record_identity, targets)
            epoch_stamp = self._epoch.current
            new_current = frozenset(raw_key for _, raw_key in targets.values())
            self._raw_cache.demote(self._current_check_keys - new_current)
            self._current_check_keys = new_current
            for view, (video_path, raw_key) in targets.items():
                while (
                    not self._closed
                    and self._epoch.is_current(epoch_stamp)
                    and not self._raw_cache.contains(raw_key)
                    and raw_key not in self._failed_keys
                    and self._is_key_in_flight_locked(raw_key)
                ):
                    self._cond.wait(timeout=0.5)
                if self._closed or not self._epoch.is_current(epoch_stamp):
                    return {v: None for v in targets}, False
                cached = self._raw_cache.get(raw_key)
                if cached is not None:
                    results[view] = cached
                elif raw_key in self._failed_keys:
                    results[view] = None
                else:
                    missing[view] = (video_path, raw_key)
        if not missing:
            return results, False
        plan = plan_video_frame_reads([(path, raw_key[2]) for path, raw_key in missing.values()])
        decoded = {
            (video_path, pos): _freeze_decoded_frame(raw_bgr)
            for video_path, pos, raw_bgr in iter_planned_evidence_frames(plan)
        }
        with self._cond:
            stale = self._closed or not self._epoch.is_current(epoch_stamp)
            for view, (video_path, raw_key) in missing.items():
                raw_bgr = decoded.get((video_path, raw_key[2]))
                if raw_bgr is None:
                    if not stale:
                        self._failed_keys.add(raw_key)
                    results[view] = None
                    continue
                if stale:
                    results[view] = None
                    continue
                self._known_frame_bytes[video_path] = int(raw_bgr.nbytes)
                stored = self._raw_cache.put(
                    raw_key,
                    raw_bgr,
                    evict=True,
                    protected=self._current_check_keys,
                )
                results[view] = self._raw_cache.get(raw_key) if stored else raw_bgr
        return results, True

    def get_raw_for_zoom(self, video_path: Path, raw_key: RawFrameKey) -> np.ndarray | None:
        """高清放大优先复用只读原帧缓存；已被预算驱逐时仅按需单帧回读。"""
        with self._cond:
            if self._closed:
                return None
            cached = self._raw_cache.get(raw_key)
            if cached is not None:
                return cached
        plan = plan_video_frame_reads([(video_path, raw_key[2])])
        for _path, _pos, raw_bgr in iter_planned_evidence_frames(plan):
            return raw_bgr
        return None

    def schedule_checks(
        self,
        record: Mapping[str, Any],
        checks: Sequence[NormalizedCheck],
        catalog: Mapping[str, Mapping[str, Any]],
        video_dir: Path | None,
        *,
        views: Sequence[str],
        select_views: CheckViewSelector,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
        current_check_id: str | None = None,
    ) -> bool:
        """对当前记录其余可见检查项按字节预算分批规划，并在单后台线程升序预读原帧。"""
        record_identity = resolve_record_identity(record, cache_prefix)
        view_identities: dict[str, VideoIdentity] = {}
        for view in views:
            resolved = resolve_view_video_path(record, view, video_dir, video_paths=video_paths)
            if resolved is not None:
                view_identities[view] = resolve_video_identity(resolved)
        resolved_dir = (
            video_dir.resolve(strict=False)
            if video_dir is not None and video_paths is None
            else None
        )
        with self._cond:
            if self._closed:
                return False
            self._ensure_session_locked(
                record_identity,
                view_identities=view_identities,
                video_dir=resolved_dir,
            )
            epoch_stamp = self._epoch.current
            self._batch_context = _BatchContext(
                epoch_stamp=epoch_stamp,
                record_identity=record_identity,
                record=record,
                checks=tuple(checks),
                catalog=catalog,
                video_dir=video_dir,
                video_paths=dict(video_paths) if video_paths is not None else None,
                cache_prefix=cache_prefix,
                views=tuple(views),
                select_views=select_views,
            )
        return self._enqueue_next_chunk(
            current_check_id=current_check_id, epoch_stamp=epoch_stamp, wrap=True
        )

    def maybe_continue_chunk(self, *, current_check_id: str | None) -> bool:
        """当紧预算下的某次切项触发按需解码后，仅沿当前浏览位置向前续排下一批预取。"""
        with self._cond:
            ctx = self._batch_context
            if (
                self._closed
                or ctx is None
                or not self._epoch.is_current(ctx.epoch_stamp)
                or self._active_job is not None
                or self._queued_job is not None
            ):
                return False
            epoch_stamp = ctx.epoch_stamp
        return self._enqueue_next_chunk(
            current_check_id=current_check_id, epoch_stamp=epoch_stamp, wrap=False
        )

    def reset(self) -> None:
        """切换记录或清空结果页时立即推进代次、取消旧任务并清空原帧缓存（非阻塞）。"""
        with self._cond:
            self._clear_state_locked("superseded")

    def close(self, *, timeout: float = 2.0) -> None:
        """关闭窗口时取消并等待后台预取线程退出，确保零线程与视频句柄泄漏。"""
        with self._cond:
            self._closed = True
            self._clear_state_locked("window_close")
        self._tasks.cancel(reason="window_close")
        self._tasks.join_until(time.monotonic() + max(0.0, float(timeout)))

    def _clear_state_locked(self, reason: str) -> None:
        self._epoch.advance()
        self._cancel_jobs_locked(reason)
        self._raw_cache.clear()
        self._failed_keys.clear()
        self._known_frame_bytes.clear()
        self._active_record_identity = None
        self._active_view_identities.clear()
        self._active_video_dir = None
        self._current_check_keys = frozenset()
        self._batch_context = None
        self._cond.notify_all()

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """等待在途及排队预取任务完成（用于测试与基准观测）。"""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while (
                self._worker_running or self._active_job is not None or self._queued_job is not None
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
        return not self._tasks.join_until(deadline)

    # ------------------------------------------------------------------ 内部协调
    def _ensure_session_locked(
        self,
        record_identity: str,
        targets: Mapping[str, tuple[Path, RawFrameKey]] | None = None,
        *,
        view_identities: Mapping[str, VideoIdentity] | None = None,
        video_dir: Path | None = None,
    ) -> None:
        incoming_views = (
            {view: raw_key[1] for view, (_path, raw_key) in targets.items()}
            if targets is not None
            else dict(view_identities or {})
        )
        record_changed = (
            self._active_record_identity is not None
            and self._active_record_identity != record_identity
        )
        source_changed = any(
            view in self._active_view_identities and self._active_view_identities[view] != vid
            for view, vid in incoming_views.items()
        )
        if not source_changed and self._active_video_dir is not None:
            if video_dir is not None and video_dir != self._active_video_dir:
                source_changed = True
            elif targets is not None and any(
                path.resolve(strict=False).parent != self._active_video_dir
                for path, _raw_key in targets.values()
            ):
                source_changed = True
        if record_changed or source_changed:
            self._switch_record_locked(record_identity)
        else:
            self._active_record_identity = record_identity
        if video_dir is not None:
            self._active_video_dir = video_dir
        self._active_view_identities.update(incoming_views)

    def _switch_record_locked(self, new_record_identity: str) -> None:
        self._epoch.advance()
        self._cancel_jobs_locked("record_switch")
        self._failed_keys.clear()
        self._batch_context = None
        self._active_view_identities.clear()
        self._active_video_dir = None
        self._active_record_identity = new_record_identity
        self._cond.notify_all()

    def _cancel_jobs_locked(self, reason: str) -> None:
        if self._queued_job is not None:
            self._queued_job.cancel.cancel(reason)
            self._queued_job.remaining_keys.clear()
            self._queued_job = None
        if self._active_job is not None:
            self._active_job.cancel.cancel(reason)
            self._active_job.remaining_keys.clear()

    def _is_key_in_flight_locked(self, key: RawFrameKey) -> bool:
        for job in (self._active_job, self._queued_job):
            if (
                job is not None
                and not job.cancel.cancelled
                and self._epoch.is_current(job.epoch_stamp)
                and key in job.remaining_keys
            ):
                return True
        return False

    def _collect_uncached_targets(
        self,
        ctx: _BatchContext,
        current_check_id: str | None,
        *,
        wrap: bool,
    ) -> tuple[list[tuple[Path, int]], dict[tuple[Path, int], RawFrameKey], set[RawFrameKey]]:
        resolved_paths: dict[str, Path | None] = {}
        identities: dict[Path, VideoIdentity] = {}
        ordered_pairs: list[tuple[Path, int]] = []
        key_by_target: dict[tuple[Path, int], RawFrameKey] = {}
        seen_pairs: set[tuple[Path, int]] = set()
        remaining_checks = _order_remaining_checks(ctx.checks, current_check_id, wrap=wrap)
        for check in remaining_checks:
            picked = ctx.select_views(check, ctx.catalog)
            for view in ctx.views:
                selected = picked.get(view)
                ev = ctx.catalog.get(selected.ref) if selected is not None else None
                if ev is None:
                    continue
                frame_idx = parse_nonneg_int(ev.get("frame", 0))
                if frame_idx is None:
                    continue
                if view not in resolved_paths:
                    resolved_paths[view] = resolve_view_video_path(
                        ctx.record, view, ctx.video_dir, video_paths=ctx.video_paths
                    )
                video_path = resolved_paths[view]
                if video_path is None:
                    continue
                pair = (video_path, frame_idx)
                if pair in seen_pairs:
                    continue
                if video_path not in identities:
                    identities[video_path] = resolve_video_identity(video_path)
                raw_key: RawFrameKey = (ctx.record_identity, identities[video_path], frame_idx)
                seen_pairs.add(pair)
                ordered_pairs.append(pair)
                key_by_target[pair] = raw_key
        with self._cond:
            filtered_pairs: list[tuple[Path, int]] = []
            cached_remaining: set[RawFrameKey] = set()
            for pair in ordered_pairs:
                key = key_by_target[pair]
                if self._raw_cache.contains(key):
                    cached_remaining.add(key)
                elif key not in self._failed_keys:
                    filtered_pairs.append(pair)
        return filtered_pairs, key_by_target, cached_remaining

    def _enqueue_next_chunk(
        self, *, current_check_id: str | None, epoch_stamp: int, wrap: bool
    ) -> bool:
        with self._cond:
            ctx = self._batch_context
            if self._closed or ctx is None or not self._epoch.is_current(epoch_stamp):
                return False
        ordered_pairs, key_by_target, cached_remaining = self._collect_uncached_targets(
            ctx, current_check_id, wrap=wrap
        )
        if not ordered_pairs:
            return False
        with self._cond:
            if self._closed or not self._epoch.is_current(epoch_stamp):
                return False
            protected_keys = self._current_check_keys | frozenset(cached_remaining)
            protected_bytes = sum(self._raw_cache.peek_nbytes(key) for key in protected_keys)
            chunk_budget = max(0, self._raw_cache.max_bytes - protected_bytes)
            if chunk_budget <= 0:
                return False
            known_bytes = dict(self._known_frame_bytes)
        chunks = plan_chunked_video_reads(
            ordered_pairs, max_bytes=chunk_budget, bytes_per_video=known_bytes
        )
        if not chunks:
            return False
        first_chunk = chunks[0]
        chunk_keys = {
            key_by_target[(task.video_path, pos)]
            for task in first_chunk
            for pos in task.frame_indices
        }
        job = _PrefetchJob(
            epoch_stamp=epoch_stamp,
            record_identity=ctx.record_identity,
            cancel=CancelToken(),
            tasks=first_chunk,
            key_by_target=key_by_target,
            remaining_keys=chunk_keys,
            chunk_budget_bytes=chunk_budget,
            protected_keys=protected_keys,
        )
        with self._cond:
            if self._closed or not self._epoch.is_current(epoch_stamp):
                return False
            self._cancel_jobs_locked("superseded")
            self._queued_job = job
            if not self._worker_running:
                self._worker_running = True
                self._tasks.spawn(
                    "prefetch", self._worker_loop, owner="prefetch", close_budget_s=1.0
                )
            self._cond.notify_all()
        return True

    def _worker_loop(self, group_token: CancelToken) -> None:
        while True:
            with self._cond:
                job = self._queued_job
                self._queued_job = None
                if job is None or self._closed or group_token.cancelled:
                    self._worker_running = False
                    self._active_job = None
                    self._cond.notify_all()
                    return
                self._active_job = job
                self._cond.notify_all()
            try:
                self._run_job(job, group_token)
            except Cancelled:
                _logger.debug("后台预取证据原帧已取消：%s", job.cancel.reason)
            except Exception:
                _logger.debug("后台预取证据原帧异常退出", exc_info=True)
            finally:
                with self._cond:
                    job.remaining_keys.clear()
                    if self._active_job is job:
                        self._active_job = None
                    self._cond.notify_all()

    def _run_job(self, job: _PrefetchJob, group_token: CancelToken) -> None:
        chunk_bytes_stored = 0
        stored_in_job: set[RawFrameKey] = set()
        for task in job.tasks:
            group_token.raise_if_cancelled()
            job.cancel.raise_if_cancelled()
            if not self._epoch.is_current(job.epoch_stamp):
                return
            decoded_indices: set[int] = set()
            for _video_path, pos, raw_bgr in iter_planned_evidence_frames(
                (task,), cancel=job.cancel
            ):
                group_token.raise_if_cancelled()
                job.cancel.raise_if_cancelled()
                raw_key = job.key_by_target.get((task.video_path, pos))
                if raw_key is None:
                    continue
                decoded_indices.add(pos)
                raw_bgr = _freeze_decoded_frame(raw_bgr)
                nbytes = int(raw_bgr.nbytes)
                with self._cond:
                    if self._closed or not self._epoch.is_current(job.epoch_stamp):
                        return
                    self._known_frame_bytes[task.video_path] = nbytes
                    if chunk_bytes_stored + nbytes > job.chunk_budget_bytes:
                        job.remaining_keys.clear()
                        self._cond.notify_all()
                        return
                    protected = job.protected_keys | self._current_check_keys | stored_in_job
                    if not self._raw_cache.put(raw_key, raw_bgr, evict=True, protected=protected):
                        job.remaining_keys.clear()
                        self._cond.notify_all()
                        return
                    chunk_bytes_stored += nbytes
                    stored_in_job.add(raw_key)
                    job.remaining_keys.discard(raw_key)
                    self._cond.notify_all()
            if not job.cancel.cancelled and not group_token.cancelled:
                with self._cond:
                    if self._closed or not self._epoch.is_current(job.epoch_stamp):
                        return
                    for pos in task.frame_indices:
                        if pos not in decoded_indices:
                            missing_key = job.key_by_target.get((task.video_path, pos))
                            if missing_key is not None:
                                self._failed_keys.add(missing_key)
                                job.remaining_keys.discard(missing_key)
                    self._cond.notify_all()
