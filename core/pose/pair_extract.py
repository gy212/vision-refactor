# -*- coding: utf-8 -*-
"""双摄正/侧两路视频提点唯一公共原语 ``extract_pose_pair`` 与并发度守卫 ``can_parallel_pose_pair``。

固定按 ``workers=1`` 顺序跟踪执行两路独立 ``PoseEngine`` 推理（与串行 0 ULP 全等）：
先查父线程 ``pose_cache``（含同物理文件硬链接双键互通），允许并发时经 ``TaskGroup`` 并行并在结束后
统一写回父线程 ``pose_cache``；``parallel`` 为动态回调时通过 ``_InferGate`` 支持运行期逐帧退避至单路。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from core.foundation.memory import available_memory_gb
from core.foundation.resources import (
    MIN_AVAILABLE_GB_FOR_PARALLEL,
    MIN_CPUS_FOR_PARALLEL,
    MIN_CPUS_FOR_RECORDING_PARALLEL,
    plan_concurrency_budget,
    process_available_cpus,
)
from core.foundation.tasks import Cancelled, CancelToken, TaskGroup
from core.pose.engine import EngineSpec
from core.pose.extract import (
    FORMAL,
    EngineFactory,
    ExtractionProfile,
    ProgressFn,
    current_pose_cache,
    extract_sequential,
    file_cache_key,
    pose_cache_key,
    pose_cache_lookup,
    profile_with_decode_threads,
    resolve_engine_factory,
)
from core.pose.sequence import PoseSequence

ParallelFlag = bool | Callable[[], bool]


def can_parallel_pose_pair(
    *,
    foreground_recording: bool = False,
    cpu_count: int | None = None,
    available_gb: float | None = None,
    min_available_gb: float = MIN_AVAILABLE_GB_FOR_PARALLEL,
) -> bool:
    """判断当前是否允许双摄两路并发提点（统一委托 L0 ``plan_concurrency_budget``）。

    - 进程实际可用逻辑核数（含亲和性与 cgroup 配额）不足时（前台录制需 ``>= 8`` 核，平时需 ``>= 2`` 核）退回单路串行；
    - 可用物理内存低于 ``min_available_gb``（默认 1.0 GiB；取不到时不阻断）时退回单路串行，
      避免两路独立 MediaPipe 引擎并跑在资源紧张时引发换页或内存峰值过高。
    """
    cpus = process_available_cpus() if cpu_count is None else cpu_count
    avail = available_memory_gb() if available_gb is None else available_gb
    budget = plan_concurrency_budget(
        cpu_count=cpus,
        available_gb=avail,
        foreground_recording=foreground_recording,
        streams_per_task=2,
        mode="interactive_single",
        min_available_gb=min_available_gb,
    )
    return budget.parallel_views >= 2


def _same_video_path(first: Path, second: Path) -> bool:
    """判断两路路径是否指向同一物理文件（或同一虚拟回放键）。"""
    if str(first) == str(second):
        return True
    try:
        return first.samefile(second)
    except OSError:
        return file_cache_key(first) == file_cache_key(second)


def _parallel_enabled(parallel: ParallelFlag) -> bool:
    return bool(parallel()) if callable(parallel) else bool(parallel)


def _record_elapsed(elapsed_out: list[float] | None, first_s: float, second_s: float) -> None:
    if elapsed_out is not None:
        elapsed_out[0] = float(first_s)
        elapsed_out[1] = float(second_s)


def _mirror_cache_entries(store: dict, src_key: tuple, dst_key: tuple) -> None:
    """把硬链接同一物理文件的缓存项同步登记到另一路径键，避免下游按另一路径重提。"""
    if dst_key == src_key or src_key not in store:
        return
    dst = store.setdefault(dst_key, [])
    existing = {(end, eof, id(seq)) for end, eof, seq in dst}
    for entry in store[src_key]:
        sig = (entry[0], entry[1], id(entry[2]))
        if sig not in existing:
            dst.append(entry)
            existing.add(sig)


class _DualProgress:
    """双路进度聚合器（并行与串行共用）：两路总帧数均确认 > 0 且未越界前报不定进度（total=0）。"""

    def __init__(self, progress: ProgressFn) -> None:
        self._progress = progress
        self._lock = threading.Lock()
        self._done, self._total, self._last_done = [0, 0], [0, 0], 0

    def for_slot(self, slot: int) -> ProgressFn:
        def report(done: int, total: int) -> None:
            with self._lock:
                done_i, total_i = int(done), int(total)
                self._done[slot] = max(self._done[slot], done_i)
                if total_i <= 0 or done_i > total_i:
                    self._total[slot] = -1
                elif self._total[slot] >= 0:
                    self._total[slot] = total_i
                combined_done = max(self._last_done, self._done[0] + self._done[1])
                self._last_done = combined_done
                combined_total = self._total[0] + self._total[1]
                valid = (
                    self._total[0] > 0 and self._total[1] > 0 and combined_done <= combined_total
                )
                self._progress(combined_done, combined_total if valid else 0)

        return report


class _InferGate:
    """动态并发推理闸门：谓词为真时双路并发直通，切为假时等在途帧退出且同时至多 1 路推理。"""

    def __init__(self, allow_parallel: Callable[[], bool]) -> None:
        self._allow_parallel = allow_parallel
        self._cond = threading.Condition(threading.Lock())
        self._active = 0

    @contextmanager
    def acquire(self, cancel: CancelToken | None) -> Iterator[None]:
        with self._cond:
            while self._active > 0 and not self._allow_parallel():
                if cancel is not None:
                    cancel.raise_if_cancelled()
                self._cond.wait(0.05)
            if cancel is not None:
                cancel.raise_if_cancelled()
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()


def _ordered_factories(
    factory: EngineFactory, shared: CancelToken
) -> tuple[EngineFactory, EngineFactory, threading.Event, list[float]]:
    """保证 slot 0 首次调用注入工厂（或 0 帧提前结束）严格早于 slot 1，首帧后两路无锁并行。"""
    lock = threading.Lock()
    first_done = threading.Event()
    wait_s = [0.0]

    def first() -> object:
        try:
            with lock:
                return factory()
        finally:
            first_done.set()

    def second() -> object:
        t_wait = time.monotonic()
        while not first_done.wait(0.05):
            shared.raise_if_cancelled()
        shared.raise_if_cancelled()
        with lock:
            wait_s[0] += time.monotonic() - t_wait
            return factory()

    return first, second, first_done, wait_s


@dataclass(frozen=True)
class _PairPlan:
    engine: EngineSpec
    profile: ExtractionProfile
    factory: EngineFactory
    store: dict | None
    keys: tuple[tuple | None, tuple | None]
    cancel: CancelToken | None
    progress: ProgressFn | None
    elapsed_out: list[float] | None

    def save(self, slot: int, eof: bool, seq: PoseSequence) -> None:
        if self.store is not None and self.keys[slot] is not None:
            self.store.setdefault(self.keys[slot], []).append((self.profile.decode.end, eof, seq))


def _extract_pair_sequential(
    first: Path,
    second: Path,
    plan: _PairPlan,
    hits: tuple[PoseSequence | None, PoseSequence | None],
    *,
    same_file: bool,
) -> tuple[PoseSequence, PoseSequence]:
    hit1, hit2 = hits
    dual = (
        _DualProgress(plan.progress)
        if plan.progress is not None and not same_file and hit1 is None and hit2 is None
        else None
    )

    def run_one(
        video: Path, hit: PoseSequence | None, slot: int
    ) -> tuple[PoseSequence, bool, float]:
        if hit is not None:
            return hit, False, 0.0
        prog = dual.for_slot(slot) if dual is not None else plan.progress
        started = time.monotonic()
        seq, eof = extract_sequential(
            video, plan.engine, plan.profile, plan.factory, plan.cancel, prog
        )
        dur = time.monotonic() - started
        if plan.cancel is not None:
            plan.cancel.raise_if_cancelled()
        return seq, eof, dur

    seq1, eof1, elapsed1 = run_one(first, hit1, 0)
    if same_file:
        if hit1 is None:
            plan.save(0, eof1, seq1)
            if plan.store is not None and plan.keys[0] is not None and plan.keys[1] is not None:
                _mirror_cache_entries(plan.store, plan.keys[0], plan.keys[1])
        _record_elapsed(plan.elapsed_out, elapsed1, 0.0)
        return seq1, seq1

    seq2, eof2, elapsed2 = run_one(second, hit2, 1)
    if hit1 is None:
        plan.save(0, eof1, seq1)
    if hit2 is None:
        plan.save(1, eof2, seq2)
    _record_elapsed(plan.elapsed_out, elapsed1, elapsed2)
    return seq1, seq2


def _extract_pair_parallel(
    first: Path,
    second: Path,
    plan: _PairPlan,
    *,
    order_factory: bool,
    allow_parallel: Callable[[], bool] | None,
) -> tuple[PoseSequence, PoseSequence]:
    shared = plan.cancel.child() if plan.cancel is not None else CancelToken()
    results: list[PoseSequence | None] = [None, None]
    exhausted, elapsed = [False, False], [0.0, 0.0]
    errors: list[BaseException | None] = [None, None]
    dual = _DualProgress(plan.progress) if plan.progress is not None else None
    infer_gate = _InferGate(allow_parallel) if allow_parallel is not None else None
    if order_factory:
        f0, f1, first_done, second_wait = _ordered_factories(plan.factory, shared)
        factories: tuple[EngineFactory, EngineFactory] = (f0, f1)
    else:
        first_done, second_wait, factories = None, [0.0], (plan.factory, plan.factory)

    def run_view(slot: int, video: Path) -> None:
        try:
            started = time.monotonic()
            slot_prog = dual.for_slot(slot) if dual is not None else None
            results[slot], exhausted[slot] = extract_sequential(
                video,
                plan.engine,
                plan.profile,
                factories[slot],
                shared,
                slot_prog,
                infer_gate=infer_gate,
            )
            dur = time.monotonic() - started
            elapsed[slot] = max(0.0, dur - second_wait[0]) if slot == 1 else dur
        except Cancelled as exc:
            shared.cancel(exc.reason or "cancelled")
        except BaseException as exc:
            errors[slot] = exc
            shared.cancel("error")
        finally:
            if slot == 0 and first_done is not None:
                first_done.set()

    group = TaskGroup("pose-pair")
    handles = []
    try:
        for slot, video in ((0, first), (1, second)):
            handles.append(
                group.spawn(
                    f"view-{slot}",
                    lambda _t, s=slot, v=video: run_view(s, v),
                    owner="extract_pose_pair",
                )
            )
    except BaseException:
        shared.cancel("error")
        for handle in handles:
            try:
                handle.join()
            except Cancelled:
                continue
        results.clear()
        raise
    for handle in handles:
        handle.join()
    try:
        if plan.cancel is not None:
            plan.cancel.raise_if_cancelled()
        for exc in errors:
            if exc is not None:
                raise exc
        shared.raise_if_cancelled()
        if results[0] is None or results[1] is None:
            raise RuntimeError("双摄并行提点未返回完整结果")
        seq0, seq1 = results[0], results[1]
    finally:
        results.clear()
    plan.save(0, exhausted[0], seq0)
    plan.save(1, exhausted[1], seq1)
    _record_elapsed(plan.elapsed_out, elapsed[0], elapsed[1])
    return seq0, seq1


def extract_pose_pair(
    first_video: Path | str,
    second_video: Path | str,
    engine: EngineSpec,
    profile: ExtractionProfile = FORMAL,
    *,
    parallel: ParallelFlag = True,
    decode_threads: int | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressFn | None = None,
    engine_factory: EngineFactory | None = None,
    elapsed_out: list[float] | None = None,
) -> tuple[PoseSequence, PoseSequence]:
    """双摄正/侧两路视频提点唯一公共原语（固定 ``workers=1`` 顺序跟踪，与串行 0 ULP 一致）。

    先查当前调用线程的 ``pose_cache``（含同物理文件硬链接双键互通）：若任一路已命中、两路指向
    同一物理文件或并发开关/谓词 ``parallel`` 为假，直接顺序提取不额外起线程；两路均未缓存且允许并发时
    通过 ``TaskGroup`` 并发跑两路独立引擎（``parallel`` 为动态回调时支持运行期逐帧退避至单路），
    完成后按精确缓存键写回父线程 ``pose_cache``，并可选将两路独立墙钟耗时写入 ``elapsed_out``。
    """
    if elapsed_out is not None and len(elapsed_out) < 2:
        raise ValueError(f"elapsed_out 长度至少为 2，实际 {len(elapsed_out)}")
    if cancel is not None:
        cancel.raise_if_cancelled()
    effective_profile = profile_with_decode_threads(profile, decode_threads)
    first, second = Path(str(first_video)), Path(str(second_video))
    same_file = _same_video_path(first, second)
    store = current_pose_cache() if engine_factory is None else None
    key1 = key2 = hit1 = hit2 = None
    if store is not None:
        key1 = pose_cache_key(first, engine, effective_profile, 1)
        key2 = (
            key1
            if str(first) == str(second)
            else pose_cache_key(second, engine, effective_profile, 1)
        )
        hit1 = pose_cache_lookup(store, key1, effective_profile.decode.end)
        if same_file:
            if hit1 is None and key2 != key1:
                hit1 = pose_cache_lookup(store, key2, effective_profile.decode.end)
                if hit1 is not None:
                    _mirror_cache_entries(store, key2, key1)
            elif hit1 is not None:
                _mirror_cache_entries(store, key1, key2)
            if hit1 is not None:
                _record_elapsed(elapsed_out, 0.0, 0.0)
                return hit1, hit1
        else:
            hit2 = pose_cache_lookup(store, key2, effective_profile.decode.end)
            if hit1 is not None and hit2 is not None:
                _record_elapsed(elapsed_out, 0.0, 0.0)
                return hit1, hit2
    factory = resolve_engine_factory(engine, effective_profile, engine_factory)
    plan = _PairPlan(
        engine, effective_profile, factory, store, (key1, key2), cancel, progress, elapsed_out
    )
    if (not _parallel_enabled(parallel)) or same_file or (hit1 is not None) or (hit2 is not None):
        return _extract_pair_sequential(first, second, plan, (hit1, hit2), same_file=same_file)
    allow = parallel if callable(parallel) else None
    return _extract_pair_parallel(
        first, second, plan, order_factory=engine_factory is not None, allow_parallel=allow
    )


__all__ = [
    "MIN_AVAILABLE_GB_FOR_PARALLEL",
    "MIN_CPUS_FOR_PARALLEL",
    "MIN_CPUS_FOR_RECORDING_PARALLEL",
    "ParallelFlag",
    "can_parallel_pose_pair",
    "extract_pose_pair",
]
