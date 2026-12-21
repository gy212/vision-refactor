# -*- coding: utf-8 -*-
"""证据帧异步取帧的纯同步状态与优先级调度队列（零线程、零锁、零 Tk 依赖）。

由 ``EvidenceFramePrefetcher`` 在同一 ``Condition`` 锁内驱动：负责记录/视频源会话同步、保护集降级、
订阅去重与原子替换、两级优先待办挑选、预取预算过滤及解码帧入缓存决策。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.foundation.tasks import CancelToken
from core.reporting import evidence_frames as ef
from core.reporting.evidence_frames import (
    CheckViewSelector,
    RawFrameKey,
    VideoFrameReadTask,
    VideoIdentity,
)
from core.reporting.practice_types import NormalizedCheck

FrameDeliveryCallback = Callable[[str, np.ndarray | None], None]
Delivery = tuple[FrameDeliveryCallback, str, np.ndarray | None]
PrefetchPlan = tuple[int, str | None, bool]


@dataclass(frozen=True)
class FrameRequestResult:
    """异步取帧提交结果：已就绪帧立即返回，缺失视角待后台回调投递。"""

    request_id: int
    epoch: int
    ready: dict[str, np.ndarray | None]
    pending_views: frozenset[str]


@dataclass(frozen=True)
class FrameWaiter:
    """单个异步视角订阅者的不可变描述。"""

    request_id: int
    epoch_stamp: int
    view: str
    video_path: Path
    raw_key: RawFrameKey
    on_view_ready: FrameDeliveryCallback | None
    store_in_cache: bool
    current_check_id: str | None


@dataclass
class FrameJob:
    """单次按需或后台预取读帧任务的执行描述。"""

    kind: str  # "demand" | "prefetch"
    epoch_stamp: int
    cancel: CancelToken
    tasks: tuple[VideoFrameReadTask, ...]
    key_by_target: dict[tuple[Path, int], RawFrameKey]
    remaining_keys: set[RawFrameKey]
    chunk_budget_bytes: int = 0
    protected_keys: frozenset[RawFrameKey] = frozenset()
    cache_keys: frozenset[RawFrameKey] = frozenset()
    check_id: str | None = None
    origin_wrap: bool = True


@dataclass(frozen=True)
class BatchPrefetchContext:
    """单记录后台预取的不可变规划上下文。"""

    epoch_stamp: int
    record: Mapping[str, Any]
    checks: tuple[NormalizedCheck, ...]
    catalog: Mapping[str, Mapping[str, Any]]
    video_dir: Path | None
    video_paths: Mapping[str, Path | str] | None
    cache_prefix: str
    views: tuple[str, ...]
    select_views: CheckViewSelector


def queue_deliveries(
    out: list[Delivery], waiters: Sequence[FrameWaiter], frame: np.ndarray | None
) -> None:
    """将待回调的订阅者追加到锁外派发列表。"""
    out.extend((w.on_view_ready, w.view, frame) for w in waiters if w.on_view_ready is not None)


def resolve_view_identities(
    record: Mapping[str, Any],
    views: Sequence[str],
    video_dir: Path | None,
    *,
    video_paths: Mapping[str, Path | str] | None = None,
) -> dict[str, VideoIdentity]:
    """仅解析最多前两路视角的视频身份，避免主线程遍历全量检查项执行 ``stat``。"""
    identities: dict[str, VideoIdentity] = {}
    for view in views[:2]:
        resolved = ef.resolve_view_video_path(record, view, video_dir, video_paths=video_paths)
        if resolved is not None:
            identities[view] = ef.resolve_video_identity(resolved)
    return identities


def collect_batch_targets(
    ctx: BatchPrefetchContext, current_check_id: str | None, *, wrap: bool
) -> tuple[list[tuple[Path, int]], dict[tuple[Path, int], RawFrameKey]]:
    """从不可变预取上下文中无锁收集待预取目标及键映射。"""
    return ef.collect_check_frame_targets(
        ctx.record,
        ctx.checks,
        ctx.catalog,
        ctx.video_dir,
        views=ctx.views,
        select_views=ctx.select_views,
        video_paths=ctx.video_paths,
        cache_prefix=ctx.cache_prefix,
        current_check_id=current_check_id,
        wrap=wrap,
    )


def plan_first_prefetch_chunk(
    filtered_pairs: Sequence[tuple[Path, int]],
    key_by_target: Mapping[tuple[Path, int], RawFrameKey],
    chunk_budget: int,
    known_bytes: Mapping[Path, int],
) -> tuple[tuple[VideoFrameReadTask, ...], set[RawFrameKey]] | None:
    """按字节预算切出首段预取计划及其涵盖的原帧键集合。"""
    chunks = ef.plan_chunked_video_reads(
        filtered_pairs, max_bytes=chunk_budget, bytes_per_video=known_bytes
    )
    if not chunks:
        return None
    first = chunks[0]
    keys = {key_by_target[(t.video_path, p)] for t in first for p in t.frame_indices}
    return first, keys


class EvidencePrefetchQueue:
    """无锁状态机：由外层协调器持 ``Condition`` 串行调用，绝不创建线程或执行回调。"""

    def __init__(self, *, max_bytes: int = ef.DEFAULT_RAW_FRAME_BUDGET_BYTES) -> None:
        self.epoch = 0
        self.raw_cache = ef.RawFrameCache(max_bytes=max_bytes)
        self.failed_keys: set[RawFrameKey] = set()
        self.known_frame_bytes: dict[Path, int] = {}
        self.active_record_identity: str | None = None
        self.active_view_identities: dict[str, VideoIdentity] = {}
        self.active_video_dir: Path | None = None
        self.current_check_keys: frozenset[RawFrameKey] = frozenset()
        self.batch_context: BatchPrefetchContext | None = None
        self.active_job: FrameJob | None = None
        self.pending_prefetch_plan: PrefetchPlan | None = None
        self.waiters: dict[RawFrameKey, list[FrameWaiter]] = {}
        self.next_request_id = 0

    def has_pending_work(self) -> bool:
        """当前是否仍有活跃任务、存活订阅或待规划预取。"""
        return (
            self.active_job is not None
            or bool(self.waiters)
            or self.pending_prefetch_plan is not None
        )

    def reset_session(self, reason: str, *, clear_cache: bool, record_identity: str | None) -> None:
        """推进代次、取消活跃任务并丢弃旧订阅；可选同时清空原帧缓存。"""
        self.epoch += 1
        self.pending_prefetch_plan = None
        if self.active_job is not None:
            self.active_job.cancel.cancel(reason)
            self.active_job.remaining_keys.clear()
        self.waiters.clear()
        self.failed_keys.clear()
        if clear_cache:
            self.raw_cache.clear()
            self.known_frame_bytes.clear()
        self.active_record_identity = record_identity
        self.active_view_identities.clear()
        self.active_video_dir = None
        self.current_check_keys = frozenset()
        self.batch_context = None

    def ensure_session(
        self,
        record_identity: str,
        targets: Mapping[str, tuple[Path, RawFrameKey]] | None = None,
        *,
        view_identities: Mapping[str, VideoIdentity] | None = None,
        video_dir: Path | None = None,
        protected_keys: Iterable[RawFrameKey] | None = None,
        apply_protection: bool = False,
    ) -> None:
        """同步记录与视频源会话；切记录或换源立刻推进代次并取消旧任务。"""
        incoming = (
            {view: raw_key[1] for view, (_p, raw_key) in targets.items()}
            if targets is not None
            else dict(view_identities or {})
        )
        changed = (
            self.active_record_identity is not None
            and self.active_record_identity != record_identity
        ) or any(
            view in self.active_view_identities and self.active_view_identities[view] != vid
            for view, vid in incoming.items()
        )
        if not changed and self.active_video_dir is not None:
            if video_dir is not None and video_dir != self.active_video_dir:
                changed = True
            elif targets is not None and any(
                p.resolve(strict=False).parent != self.active_video_dir for p, _ in targets.values()
            ):
                changed = True
        if changed:
            self.reset_session("record_switch", clear_cache=False, record_identity=record_identity)
        else:
            self.active_record_identity = record_identity
        if video_dir is not None:
            self.active_video_dir = video_dir
        self.active_view_identities.update(incoming)
        if apply_protection:
            new_current = (
                frozenset(protected_keys)
                if protected_keys is not None
                else frozenset(rk for _, rk in (targets or {}).values())
            )
            self.raw_cache.demote(self.current_check_keys - new_current)
            self.current_check_keys = new_current

    def matches_active_session(
        self, record_identity: str, targets: Mapping[str, tuple[Path, RawFrameKey]]
    ) -> bool:
        """校验不改会话的请求（如异步放大回读）是否仍属当前记录与视频源。"""
        if self.active_record_identity not in (None, record_identity):
            return False
        return all(
            self.active_view_identities.get(view) in (None, raw_key[1])
            and (
                self.active_video_dir is None
                or path.resolve(strict=False).parent == self.active_video_dir
            )
            for view, (path, raw_key) in targets.items()
        )

    def register_request(
        self,
        targets: Mapping[str, tuple[Path, RawFrameKey]],
        *,
        record_identity: str,
        on_view_ready: FrameDeliveryCallback | None,
        current_check_id: str | None,
        session_targets: Mapping[str, tuple[Path, RawFrameKey]] | None,
        protected_keys: Iterable[RawFrameKey] | None,
        replace_request_ids: Iterable[int],
        store_in_cache: bool,
        update_current_protection: bool,
    ) -> tuple[FrameRequestResult, bool]:
        """登记取帧请求并执行原子旧订阅替换与同帧在途去重，返回 ``(结果, 是否有缺失)``。"""
        if update_current_protection:
            full = session_targets if session_targets is not None else targets
            self.ensure_session(
                record_identity, full, protected_keys=protected_keys, apply_protection=True
            )
        elif not self.matches_active_session(record_identity, targets):
            return FrameRequestResult(0, self.epoch, {v: None for v in targets}, frozenset()), False
        replace_ids = {rid for rid in replace_request_ids if rid > 0}
        if replace_ids:
            self.remove_waiters(replace_ids)
        ready: dict[str, np.ndarray | None] = {}
        missing: dict[str, tuple[Path, RawFrameKey]] = {}
        for view, (vp, raw_key) in targets.items():
            cached = self.raw_cache.get(raw_key)
            if cached is not None:
                ready[view] = cached
            elif raw_key in self.failed_keys:
                ready[view] = None
            else:
                missing[view] = (vp, raw_key)
        if not missing:
            self.cancel_unneeded_active("demand", "superseded")
            return FrameRequestResult(0, self.epoch, ready, frozenset()), False
        self.next_request_id += 1
        req_id = self.next_request_id
        for view, (vp, raw_key) in missing.items():
            waiter = FrameWaiter(
                req_id,
                self.epoch,
                view,
                vp,
                raw_key,
                on_view_ready,
                store_in_cache,
                current_check_id,
            )
            self.waiters.setdefault(raw_key, []).append(waiter)
        self._coordinate_active_job({rk for _, rk in missing.values()})
        return FrameRequestResult(req_id, self.epoch, ready, frozenset(missing)), True

    def cancel_request(self, request_id: int) -> None:
        """移除指定请求订阅；若无其他订阅依赖当前按需任务则立即取消。"""
        self.remove_waiters({request_id})
        self.cancel_unneeded_active("demand", "superseded")

    def remove_waiters(self, request_ids: set[int]) -> None:
        for raw_key in list(self.waiters):
            kept = [w for w in self.waiters[raw_key] if w.request_id not in request_ids]
            if kept:
                self.waiters[raw_key] = kept
            else:
                del self.waiters[raw_key]

    def cancel_unneeded_active(self, kind: str, reason: str) -> None:
        active = self.active_job
        if (
            active is not None
            and active.kind == kind
            and not any(k in self.waiters for k in active.remaining_keys)
        ):
            active.cancel.cancel(reason)
            active.remaining_keys.clear()

    def register_prefetch_plan(
        self,
        record_identity: str,
        view_ids: Mapping[str, VideoIdentity],
        resolved_dir: Path | None,
        record: Mapping[str, Any],
        checks: Sequence[NormalizedCheck],
        catalog: Mapping[str, Mapping[str, Any]],
        video_dir: Path | None,
        video_paths: Mapping[str, Path | str] | None,
        cache_prefix: str,
        views: Sequence[str],
        select_views: CheckViewSelector,
        current_check_id: str | None,
    ) -> PrefetchPlan:
        """登记后台预取上下文与计划，且仅取消无存活订阅依赖的旧预取任务。"""
        self.ensure_session(record_identity, view_identities=view_ids, video_dir=resolved_dir)
        vp_copy = dict(video_paths) if video_paths is not None else None
        self.batch_context = BatchPrefetchContext(
            self.epoch,
            record,
            tuple(checks),
            catalog,
            video_dir,
            vp_copy,
            cache_prefix,
            tuple(views),
            select_views,
        )
        plan_req: PrefetchPlan = (self.epoch, current_check_id, True)
        self.pending_prefetch_plan = plan_req
        self.cancel_unneeded_active("prefetch", "superseded")
        return plan_req

    def rollback_spawn(
        self, *, rollback_req_id: int = 0, rollback_plan: PrefetchPlan | None = None
    ) -> None:
        if rollback_req_id > 0:
            self.remove_waiters({rollback_req_id})
        if rollback_plan is not None and self.pending_prefetch_plan == rollback_plan:
            self.pending_prefetch_plan = None

    def save_prefetch_plan_if_empty(self, job: FrameJob) -> None:
        ctx = self.batch_context
        if (
            job.kind == "prefetch"
            and job.remaining_keys
            and self.pending_prefetch_plan is None
            and ctx is not None
            and ctx.epoch_stamp == self.epoch
            and job.epoch_stamp == self.epoch
        ):
            self.pending_prefetch_plan = (job.epoch_stamp, job.check_id, job.origin_wrap)

    def _coordinate_active_job(self, missing_keys: set[RawFrameKey]) -> None:
        active = self.active_job
        if active is None or active.cancel.cancelled or active.epoch_stamp != self.epoch:
            return
        if missing_keys & active.remaining_keys:
            return
        if active.kind == "prefetch":
            self.save_prefetch_plan_if_empty(active)
        active.cancel.cancel("demand_preempt" if active.kind == "prefetch" else "superseded")
        active.remaining_keys.clear()

    def has_uncovered_waiters(self) -> bool:
        active = self.active_job
        covered = (
            active.remaining_keys
            if active is not None
            and not active.cancel.cancelled
            and active.epoch_stamp == self.epoch
            else set()
        )
        return any(
            raw_key not in covered and any(w.epoch_stamp == self.epoch for w in ws)
            for raw_key, ws in self.waiters.items()
        )

    def take_next_work(self) -> tuple[list[Delivery], FrameJob | None, PrefetchPlan | None]:
        """按「立即投递 → 按需任务 → 预取计划」顺序挑选下一项工作。"""
        immediate: list[Delivery] = []
        for raw_key in list(self.waiters):
            cached = self.raw_cache.get(raw_key)
            if cached is not None or raw_key in self.failed_keys:
                queue_deliveries(immediate, self.waiters.pop(raw_key), cached)
        if immediate:
            return immediate, None, None
        demand_job = self._build_demand_job()
        if demand_job is not None:
            self.active_job = demand_job
            return [], demand_job, None
        if self.pending_prefetch_plan is not None:
            plan_req = self.pending_prefetch_plan
            self.pending_prefetch_plan = None
            return [], None, plan_req
        return [], None, None

    def _build_demand_job(self) -> FrameJob | None:
        pairs: list[tuple[Path, int]] = []
        key_by_target: dict[tuple[Path, int], RawFrameKey] = {}
        remaining_keys: set[RawFrameKey] = set()
        cache_keys: set[RawFrameKey] = set()
        best_req_id = -1
        continue_check_id: str | None = None
        for raw_key, waiters in self.waiters.items():
            alive = [w for w in waiters if w.epoch_stamp == self.epoch]
            if not alive:
                continue
            pair = (alive[0].video_path, raw_key[2])
            pairs.append(pair)
            key_by_target[pair] = raw_key
            remaining_keys.add(raw_key)
            for waiter in alive:
                if waiter.store_in_cache:
                    cache_keys.add(raw_key)
                    if waiter.current_check_id and waiter.request_id > best_req_id:
                        best_req_id = waiter.request_id
                        continue_check_id = waiter.current_check_id
        if not pairs:
            return None
        return FrameJob(
            "demand",
            self.epoch,
            CancelToken(),
            ef.plan_video_frame_reads(pairs),
            key_by_target,
            remaining_keys,
            protected_keys=self.current_check_keys,
            cache_keys=frozenset(cache_keys),
            check_id=continue_check_id,
        )

    def can_proceed_prefetch(self, epoch_stamp: int, plan_req: PrefetchPlan) -> bool:
        if epoch_stamp != self.epoch:
            return False
        if self.has_uncovered_waiters():
            if self.pending_prefetch_plan is None:
                self.pending_prefetch_plan = plan_req
            return False
        return True

    def filter_prefetch_budget(
        self,
        ordered_pairs: Sequence[tuple[Path, int]],
        key_by_target: Mapping[tuple[Path, int], RawFrameKey],
    ) -> tuple[list[tuple[Path, int]], frozenset[RawFrameKey], int, dict[Path, int]] | None:
        filtered: list[tuple[Path, int]] = []
        cached_remaining: set[RawFrameKey] = set()
        for pair in ordered_pairs:
            key = key_by_target[pair]
            if self.raw_cache.contains(key):
                cached_remaining.add(key)
            elif key not in self.failed_keys:
                filtered.append(pair)
        if not filtered:
            return None
        protected_keys = self.current_check_keys | frozenset(cached_remaining)
        protected_bytes = sum(self.raw_cache.peek_nbytes(key) for key in protected_keys)
        chunk_budget = max(0, self.raw_cache.max_bytes - protected_bytes)
        if chunk_budget <= 0:
            return None
        return filtered, protected_keys, chunk_budget, dict(self.known_frame_bytes)

    def install_prefetch_job(self, job: FrameJob, plan_req: PrefetchPlan) -> bool:
        if not self.can_proceed_prefetch(job.epoch_stamp, plan_req):
            return False
        if self.pending_prefetch_plan is not None:
            return False
        self.active_job = job
        return True

    def should_yield_prefetch(self, job: FrameJob, task: VideoFrameReadTask) -> bool:
        if job.kind != "prefetch" or not self.has_uncovered_waiters():
            return False
        needed = any(
            job.key_by_target.get((task.video_path, p)) in self.waiters for p in task.frame_indices
        )
        if needed:
            return False
        self.save_prefetch_plan_if_empty(job)
        job.remaining_keys.clear()
        return True

    def commit_frame(
        self,
        job: FrameJob,
        video_path: Path,
        raw_key: RawFrameKey,
        raw_bgr: np.ndarray,
        chunk_bytes: int,
        stored_in_job: set[RawFrameKey],
    ) -> tuple[list[Delivery], int, bool]:
        """更新已测帧大小、按策略写入缓存并弹出订阅；返回 ``(待派发回调, 新字节数, 是否停止)``。"""
        nbytes = int(raw_bgr.nbytes)
        self.known_frame_bytes[video_path] = nbytes
        matched = self.waiters.pop(raw_key, [])
        deliveries: list[Delivery] = []
        delivered = raw_bgr
        stop = False
        if job.kind == "demand":
            if any(w.store_in_cache for w in matched) or raw_key in job.cache_keys:
                if self.raw_cache.put(
                    raw_key, raw_bgr, evict=True, protected=self.current_check_keys
                ):
                    stored_in_job.add(raw_key)
                    cached = self.raw_cache.get(raw_key)
                    delivered = raw_bgr if cached is None else cached
            job.remaining_keys.discard(raw_key)
        else:
            protected = job.protected_keys | self.current_check_keys | stored_in_job
            if chunk_bytes + nbytes <= job.chunk_budget_bytes and self.raw_cache.put(
                raw_key, raw_bgr, evict=True, protected=protected
            ):
                stored_in_job.add(raw_key)
                job.remaining_keys.discard(raw_key)
                chunk_bytes += nbytes
                cached = self.raw_cache.get(raw_key)
                delivered = raw_bgr if cached is None else cached
            else:
                job.remaining_keys.clear()
                stop = True
        queue_deliveries(deliveries, matched, delivered)
        return deliveries, chunk_bytes, stop

    def fail_keys(self, job: FrameJob, keys: Iterable[RawFrameKey]) -> list[Delivery]:
        """将未入缓存的目标键标记为失败并弹出对应订阅以便锁外交付 ``None``。"""
        deliveries: list[Delivery] = []
        for key in keys:
            if not self.raw_cache.contains(key):
                self.failed_keys.add(key)
                queue_deliveries(deliveries, self.waiters.pop(key, []), None)
            job.remaining_keys.discard(key)
        return deliveries

    def fail_demand_on_error(self, job: FrameJob) -> list[Delivery]:
        if job.epoch_stamp != self.epoch or job.cancel.cancelled:
            return []
        return self.fail_keys(job, list(job.remaining_keys))

    def schedule_continuation(self, job: FrameJob) -> None:
        ctx = self.batch_context
        if (
            job.kind == "demand"
            and job.check_id is not None
            and job.cache_keys
            and not job.cancel.cancelled
            and job.epoch_stamp == self.epoch
            and self.pending_prefetch_plan is None
            and ctx is not None
            and ctx.epoch_stamp == self.epoch
        ):
            self.pending_prefetch_plan = (job.epoch_stamp, job.check_id, False)

    def finish_job(self, job: FrameJob) -> None:
        job.remaining_keys.clear()
        if self.active_job is job:
            self.active_job = None
