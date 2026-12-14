# -*- coding: utf-8 -*-
"""批处理入口共用的后端/布局 CLI 参数与保序并发执行。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from threading import Event, Lock
from typing import Any, TypeVar, cast

from core.foundation import BudgetMode, ConcurrencyBudget, resolve_concurrency_budget
from core.pose import ParallelFlag, can_parallel_pose_pair
from core.pose.backends import (
    BACKEND_MEDIAPIPE,
    BACKEND_YOLO,
    FEATURE_LAYOUT_BODY_CORE,
    FEATURE_LAYOUT_POSE33,
    mediapipe_body_core_metadata,
    validate_backend_layout,
    yolo_metadata,
)
from core.pose.backends.yolo import DEFAULT_YOLO26L_MODEL_NAME

_T = TypeVar("_T")
_R = TypeVar("_R")

BATCH_META_FIELDS: tuple[str, ...] = (
    "backend",
    "model_name",
    "raw_layout",
    "feature_layout",
    "capability",
    "confidence_kind",
    "validity_policy",
    "valid_conf_thr",
    "calibration_status",
    "score_authorized",
    "display_scope",
    "review_required",
)


def add_backend_layout_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--backend",
        default=BACKEND_MEDIAPIPE,
        choices=[BACKEND_MEDIAPIPE, BACKEND_YOLO],
        help="Pose backend (default: mediapipe). YOLO is debug/calibration only.",
    )
    ap.add_argument(
        "--feature-layout",
        dest="feature_layout",
        default=FEATURE_LAYOUT_POSE33,
        choices=[FEATURE_LAYOUT_POSE33, FEATURE_LAYOUT_BODY_CORE],
        help="Feature layout (default: pose33_v3).",
    )


def normalize_backend_layout(backend: str, feature_layout: str) -> tuple[str, str]:
    backend = str(backend or BACKEND_MEDIAPIPE).lower()
    feature_layout = str(feature_layout or FEATURE_LAYOUT_POSE33)
    decision = validate_backend_layout(backend, feature_layout)
    return decision.backend, decision.feature_layout


def is_default_pose33_path(backend: str, feature_layout: str) -> bool:
    backend, feature_layout = normalize_backend_layout(backend, feature_layout)
    return backend == BACKEND_MEDIAPIPE and feature_layout == FEATURE_LAYOUT_POSE33


def yolo_batch_meta(source_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    source_meta = dict(source_meta or {})
    source_meta.setdefault("model_name", DEFAULT_YOLO26L_MODEL_NAME)
    return yolo_metadata(source_meta)


def mediapipe_body_core_meta(
    source_meta: dict[str, Any] | None = None, *, pose_variant: str = "full"
) -> dict[str, Any]:
    return mediapipe_body_core_metadata(source_meta, pose_variant=pose_variant)


def meta_for_backend(
    backend: str, source_meta: dict[str, Any] | None = None, *, pose_variant: str = "full"
) -> dict[str, Any]:
    if backend == BACKEND_YOLO:
        return yolo_batch_meta(source_meta)
    return mediapipe_body_core_meta(source_meta, pose_variant=pose_variant)


def csv_meta_fields(meta: dict[str, Any]) -> dict[str, Any]:
    return {field: meta.get(field, "") for field in BATCH_META_FIELDS}


def resolve_batch_budget(
    *,
    paired_mode: bool,
    requested_workers: int | None = None,
    foreground_recording: bool = False,
    mode: BudgetMode = "offline_batch",
    cpu_count: int | None = None,
    available_gb: float | None = None,
) -> ConcurrencyBudget:
    """按单路/双路真实流数、前台录制状态与宿主机可用资源解析批处理统一并发预算。"""
    return resolve_concurrency_budget(
        foreground_recording=foreground_recording,
        requested_workers=requested_workers,
        streams_per_task=2 if paired_mode else 1,
        mode=mode,
        cpu_count=cpu_count,
        available_gb=available_gb,
    )


class BatchBudgetController:
    """在途学员计数与动态前台录制退让策略（空闲离线档 <-> 前台录制单任务退让）。"""

    def __init__(
        self,
        *,
        paired_mode: bool,
        requested_workers: int | None,
        fg_source: bool | Callable[[], bool],
    ) -> None:
        self._fg_source = fg_source
        self._dynamic = callable(fg_source)
        self.idle = resolve_batch_budget(
            paired_mode=paired_mode,
            requested_workers=requested_workers,
            foreground_recording=False,
            mode="offline_batch",
        )
        self.recording = resolve_batch_budget(
            paired_mode=paired_mode,
            requested_workers=requested_workers,
            foreground_recording=True,
            mode="offline_batch",
        )
        self._lock = Lock()
        self._in_flight = 0

    def is_recording(self) -> bool:
        return bool(self._fg_source()) if callable(self._fg_source) else bool(self._fg_source)

    @property
    def pool_workers(self) -> int:
        if self._dynamic:
            return self.idle.max_tasks
        return self.recording.max_tasks if self._fg_source else self.idle.max_tasks

    @property
    def max_in_flight(self) -> Callable[[], int] | None:
        if not self._dynamic:
            return None
        return lambda: self.recording.max_tasks if self.is_recording() else self.idle.max_tasks

    def current_decode_threads(self) -> int:
        return (self.recording if self.is_recording() else self.idle).decode_threads

    def parallel_flag(self) -> ParallelFlag:
        if not self._dynamic:
            active_budget = self.recording if self._fg_source else self.idle
            return active_budget.parallel_views >= 2
        if self.idle.parallel_views < 2 and self.recording.parallel_views < 2:
            return False

        def allow() -> bool:
            if self.is_recording():
                with self._lock:
                    active_students = self._in_flight
                if active_students > 1:
                    return False
                return self.recording.parallel_views >= 2 and can_parallel_pose_pair(
                    foreground_recording=True
                )
            return self.idle.parallel_views >= 2

        return allow

    @contextmanager
    def track_student(self):
        with self._lock:
            self._in_flight += 1
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= 1


def _prefer_root_error(current: BaseException | None, incoming: BaseException) -> BaseException:
    if current is None:
        return incoming
    if isinstance(current, InterruptedError) and not isinstance(incoming, InterruptedError):
        return incoming
    return current


def _drain_pending_after_cancel(
    pending: dict[Future[_R], int],
    first_error: BaseException | None,
) -> BaseException | None:
    for fut in list(pending):
        fut.cancel()
    while pending:
        done_after, _ = wait(pending, return_when=FIRST_COMPLETED)
        for fut in done_after:
            pending.pop(fut)
            if fut.cancelled():
                continue
            try:
                fut.result()
            except BaseException as exc:
                first_error = _prefer_root_error(first_error, exc)
    return first_error


def run_in_order(
    items: Sequence[_T],
    process: Callable[[_T], _R],
    workers: int,
    *,
    stop_evt: Event | None = None,
    max_in_flight: Callable[[], int] | None = None,
) -> list[_R]:
    """按有界在途上限执行任务并严格按输入顺序返回结果；遇异常或取消立即停止补交并快速失败。"""
    total = len(items)
    if total == 0:
        return []
    max_workers = max(1, int(workers))
    if max_workers <= 1:
        out: list[_R] = []
        for item in items:
            if stop_evt is not None and stop_evt.is_set():
                raise InterruptedError("批处理任务已取消")
            out.append(process(item))
        if stop_evt is not None and stop_evt.is_set():
            raise InterruptedError("批处理任务已取消")
        return out

    limit = min(max_workers, total)

    def current_cap() -> int:
        if max_in_flight is None:
            return limit
        return max(1, min(limit, int(max_in_flight())))

    results: list[_R | None] = [None] * total
    todo = iter(enumerate(items))
    pending: dict[Future[_R], int] = {}
    executor = ThreadPoolExecutor(max_workers=limit)
    first_error: BaseException | None = None
    try:
        while True:
            while len(pending) < current_cap():
                if stop_evt is not None and stop_evt.is_set():
                    break
                entry = next(todo, None)
                if entry is None:
                    break
                idx, item = entry
                pending[executor.submit(process, item)] = idx
            if not pending:
                if stop_evt is not None and stop_evt.is_set():
                    raise InterruptedError("批处理任务已取消")
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                idx = pending.pop(fut)
                try:
                    results[idx] = fut.result()
                except BaseException as exc:
                    first_error = _prefer_root_error(first_error, exc)
                    if stop_evt is not None:
                        stop_evt.set()
            if first_error is not None:
                if stop_evt is not None:
                    stop_evt.set()
                first_error = _drain_pending_after_cancel(pending, first_error)
                raise first_error
            if stop_evt is not None and stop_evt.is_set():
                first_error = _drain_pending_after_cancel(pending, first_error)
                if first_error is not None:
                    raise first_error
                raise InterruptedError("批处理任务已取消")
    except BaseException:
        for fut in pending:
            fut.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    return cast(list[_R], results)
