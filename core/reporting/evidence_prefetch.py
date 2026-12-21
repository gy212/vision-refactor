# -*- coding: utf-8 -*-
"""证据原始帧的单工作线程异步取帧与分批预取引擎，严格不依赖 Tk 或图像控件。

所有视频解码（选中项按需取帧、放大驱逐回读、后台分批预取）经 ``TaskGroup`` 管控的唯一工作线程
按两级优先级（按需 > 预取）串行调度；主线程仅持锁查缓存或登记订阅，所有回调均在锁外执行。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import logging
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from core.foundation.tasks import Cancelled, CancelToken, TaskGroup
from core.reporting import evidence_frames as ef
from core.reporting.evidence_frames import CheckViewSelector, RawFrameKey
from core.reporting.evidence_queue import (
    Delivery,
    EvidencePrefetchQueue,
    FrameDeliveryCallback,
    FrameJob,
    FrameRequestResult,
    PrefetchPlan,
    collect_batch_targets,
    plan_first_prefetch_chunk,
    resolve_view_identities,
)
from core.reporting.practice_types import NormalizedCheck

__all__ = [
    "CheckViewSelector",
    "EvidenceFramePrefetcher",
    "FrameDeliveryCallback",
    "FrameRequestResult",
]

_logger = logging.getLogger(__name__)


def _dispatch_deliveries(deliveries: Sequence[Delivery]) -> None:
    for callback, view, frame in deliveries:
        try:
            callback(view, frame)
        except Exception:
            _logger.debug("证据帧回调执行异常：view=%s", view, exc_info=True)


class EvidenceFramePrefetcher:
    """管理单结果页实例的只读原帧字节预算缓存与单工作线程两级优先异步取帧。"""

    def __init__(self, *, max_bytes: int = ef.DEFAULT_RAW_FRAME_BUDGET_BYTES) -> None:
        self._cond = threading.Condition()
        self._tasks = TaskGroup("evidence-prefetch")
        self._queue = EvidencePrefetchQueue(max_bytes=max_bytes)
        self._worker_running = False
        self._closed = False

    @property
    def cache_bytes(self) -> int:
        with self._cond:
            return self._queue.raw_cache.total_bytes

    @property
    def max_bytes(self) -> int:
        return self._queue.raw_cache.max_bytes

    @property
    def cached_frame_count(self) -> int:
        with self._cond:
            return len(self._queue.raw_cache)

    def has_raw_frame(self, key: RawFrameKey) -> bool:
        with self._cond:
            return self._queue.raw_cache.contains(key)

    def get_cached_raw(self, raw_key: RawFrameKey) -> np.ndarray | None:
        """持锁查询只读原帧缓存，绝不打开视频文件。"""
        with self._cond:
            return None if self._closed else self._queue.raw_cache.get(raw_key)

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
        vp = ef.resolve_view_video_path(record, view, video_dir, video_paths=video_paths)
        if vp is None:
            return None, None
        rec_id = ef.resolve_record_identity(record, cache_prefix)
        return vp, (rec_id, ef.resolve_video_identity(vp), frame_idx)

    def ensure_session(
        self,
        record_identity: str,
        targets: Mapping[str, tuple[Path, RawFrameKey]],
        *,
        protected_keys: Iterable[RawFrameKey] | None = None,
    ) -> None:
        """同步当前记录/视频源会话并更新保护集；切记录或换源立刻取消旧任务并丢弃旧订阅。"""
        with self._cond:
            if not self._closed:
                self._queue.ensure_session(
                    record_identity, targets, protected_keys=protected_keys, apply_protection=True
                )
                self._cond.notify_all()

    def request_frames(
        self,
        targets: Mapping[str, tuple[Path, RawFrameKey]],
        *,
        record_identity: str,
        on_view_ready: FrameDeliveryCallback | None = None,
        current_check_id: str | None = None,
        session_targets: Mapping[str, tuple[Path, RawFrameKey]] | None = None,
        protected_keys: Iterable[RawFrameKey] | None = None,
        replace_request_ids: Iterable[int] = (),
        store_in_cache: bool = True,
        update_current_protection: bool = True,
    ) -> FrameRequestResult:
        """非阻塞提交按需取帧请求：同锁原子替换旧订阅与同帧去重，缺失项由工作线程回调投递。"""
        need_spawn = False
        with self._cond:
            if self._closed:
                return FrameRequestResult(
                    0, self._queue.epoch, {v: None for v in targets}, frozenset()
                )
            result, has_missing = self._queue.register_request(
                targets,
                record_identity=record_identity,
                on_view_ready=on_view_ready,
                current_check_id=current_check_id,
                session_targets=session_targets,
                protected_keys=protected_keys,
                replace_request_ids=replace_request_ids,
                store_in_cache=store_in_cache,
                update_current_protection=update_current_protection,
            )
            if has_missing and not self._worker_running:
                self._worker_running = need_spawn = True
            self._cond.notify_all()
        if need_spawn:
            self._spawn_worker(rollback_req_id=result.request_id)
        return result

    def cancel_request(self, request_id: int) -> None:
        """移除指定请求订阅；若无其他订阅依赖当前按需解码任务则立即取消。"""
        if request_id <= 0:
            return
        with self._cond:
            self._queue.cancel_request(request_id)
            self._cond.notify_all()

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
        """登记当前记录的后台预取计划并交由单工作线程按优先级分批规划与解码。"""
        if not checks or self._queue.raw_cache.max_bytes <= 0:
            return False
        rec_id = ef.resolve_record_identity(record, cache_prefix)
        view_ids = resolve_view_identities(record, views, video_dir, video_paths=video_paths)
        res_dir = (
            video_dir.resolve(strict=False)
            if video_dir is not None and video_paths is None
            else None
        )
        need_spawn = False
        with self._cond:
            if self._closed or self._queue.raw_cache.max_bytes <= 0:
                return False
            plan_req = self._queue.register_prefetch_plan(
                rec_id,
                view_ids,
                res_dir,
                record,
                checks,
                catalog,
                video_dir,
                video_paths,
                cache_prefix,
                views,
                select_views,
                current_check_id,
            )
            if not self._worker_running:
                self._worker_running = need_spawn = True
            self._cond.notify_all()
        if need_spawn:
            self._spawn_worker(rollback_plan=plan_req)
        return True

    def reset(self) -> None:
        """切换记录或清空结果页时推进代次、取消旧任务、丢弃订阅并清空原帧缓存。"""
        with self._cond:
            self._queue.reset_session("superseded", clear_cache=True, record_identity=None)
            self._cond.notify_all()

    def close(self, *, timeout: float = 2.0) -> None:
        """关闭窗口时取消并等待后台取帧线程退出，确保零线程与视频句柄泄漏。"""
        with self._cond:
            self._closed = True
            self._queue.reset_session("window_close", clear_cache=True, record_identity=None)
            self._cond.notify_all()
        self._tasks.cancel(reason="window_close")
        self._tasks.join_until(time.monotonic() + max(0.0, float(timeout)))

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """等待在途及排队取帧任务完成（返回时全部回调均已完成派发）。"""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._worker_running or self._queue.has_pending_work():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
        return not self._tasks.join_until(deadline)

    # ------------------------------------------------------------------ 工作线程
    def _spawn_worker(
        self, *, rollback_req_id: int = 0, rollback_plan: PrefetchPlan | None = None
    ) -> None:
        try:
            self._tasks.spawn("prefetch", self._worker_loop, owner="prefetch", close_budget_s=1.0)
        except Exception:
            with self._cond:
                self._worker_running = False
                self._queue.rollback_spawn(
                    rollback_req_id=rollback_req_id, rollback_plan=rollback_plan
                )
                self._cond.notify_all()
            raise

    def _worker_loop(self, group_token: CancelToken) -> None:
        exited_cleanly = False
        try:
            while True:
                with self._cond:
                    if self._closed or group_token.cancelled:
                        self._queue.pending_prefetch_plan = None
                        immediate, demand_job, plan_req = [], None, None
                    else:
                        immediate, demand_job, plan_req = self._queue.take_next_work()
                        if demand_job is not None:
                            self._cond.notify_all()
                    if not immediate and demand_job is None and plan_req is None:
                        exited_cleanly = True
                        self._worker_running = False
                        self._queue.active_job = None
                        self._cond.notify_all()
                        return
                if immediate:
                    _dispatch_deliveries(immediate)
                    continue
                job = demand_job if demand_job is not None else self._prepare_prefetch_job(plan_req)
                if job is not None:
                    self._execute_active_job(job, group_token)
        finally:
            if not exited_cleanly:
                with self._cond:
                    self._queue.active_job = None
                    self._worker_running = False
                    self._cond.notify_all()

    def _prepare_prefetch_job(self, plan_req: PrefetchPlan | None) -> FrameJob | None:
        if plan_req is None:
            return None
        epoch_stamp, check_id, wrap = plan_req
        with self._cond:
            ctx = self._queue.batch_context
            if self._closed or ctx is None or self._queue.epoch != epoch_stamp:
                return None
        ordered_pairs, key_by_target = collect_batch_targets(ctx, check_id, wrap=wrap)
        if not ordered_pairs:
            return None
        with self._cond:
            if self._closed or not self._queue.can_proceed_prefetch(epoch_stamp, plan_req):
                return None
            budget = self._queue.filter_prefetch_budget(ordered_pairs, key_by_target)
            if budget is None:
                return None
            filtered, protected_keys, chunk_budget, known_bytes = budget
        planned = plan_first_prefetch_chunk(filtered, key_by_target, chunk_budget, known_bytes)
        if planned is None:
            return None
        first_chunk, chunk_keys = planned
        job = FrameJob(
            "prefetch",
            epoch_stamp,
            CancelToken(),
            first_chunk,
            key_by_target,
            chunk_keys,
            chunk_budget,
            protected_keys,
            check_id=check_id,
            origin_wrap=wrap,
        )
        with self._cond:
            if self._closed or not self._queue.install_prefetch_job(job, plan_req):
                return None
            self._cond.notify_all()
        return job

    def _execute_active_job(self, job: FrameJob, group_token: CancelToken) -> None:
        try:
            self._run_job(job, group_token)
        except Cancelled:
            _logger.debug("后台取帧任务已取消：%s/%s", job.kind, job.cancel.reason)
        except Exception:
            _logger.debug("后台取帧任务异常退出：kind=%s", job.kind, exc_info=True)
            if job.kind == "demand":
                with self._cond:
                    deliveries = [] if self._closed else self._queue.fail_demand_on_error(job)
                    self._cond.notify_all()
                _dispatch_deliveries(deliveries)
        else:
            if not group_token.cancelled:
                with self._cond:
                    if not self._closed:
                        self._queue.schedule_continuation(job)
        finally:
            with self._cond:
                self._queue.finish_job(job)
                self._cond.notify_all()

    def _run_job(self, job: FrameJob, group_token: CancelToken) -> None:
        chunk_bytes = 0
        stored_in_job: set[RawFrameKey] = set()
        for task in job.tasks:
            group_token.raise_if_cancelled()
            job.cancel.raise_if_cancelled()
            with self._cond:
                if self._closed or self._queue.epoch != job.epoch_stamp:
                    return
                if self._queue.should_yield_prefetch(job, task):
                    self._cond.notify_all()
                    return
            decoded: set[int] = set()
            for _vp, pos, raw_bgr in ef.iter_planned_evidence_frames((task,), cancel=job.cancel):
                group_token.raise_if_cancelled()
                job.cancel.raise_if_cancelled()
                raw_key = job.key_by_target.get((task.video_path, pos))
                if raw_key is None:
                    continue
                decoded.add(pos)
                frozen = ef.freeze_raw_frame(raw_bgr)
                with self._cond:
                    if self._closed or self._queue.epoch != job.epoch_stamp:
                        return
                    deliveries, chunk_bytes, stop = self._queue.commit_frame(
                        job, task.video_path, raw_key, frozen, chunk_bytes, stored_in_job
                    )
                    self._cond.notify_all()
                if deliveries:
                    _dispatch_deliveries(deliveries)
                if stop:
                    return
            if not job.cancel.cancelled and not group_token.cancelled:
                missing_keys = [
                    mk
                    for pos in task.frame_indices
                    if pos not in decoded and (mk := job.key_by_target.get((task.video_path, pos)))
                ]
                if missing_keys:
                    with self._cond:
                        if self._closed or self._queue.epoch != job.epoch_stamp:
                            return
                        fail_deliveries = self._queue.fail_keys(job, missing_keys)
                        self._cond.notify_all()
                    _dispatch_deliveries(fail_deliveries)
