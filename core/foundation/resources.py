# -*- coding: utf-8 -*-
"""进程级可用逻辑 CPU 探测与离线/练考/前台录像统一并发与解码资源预算（L0 纯基座）。

综合 ``os.cpu_count()``、Linux ``os.sched_getaffinity(0)`` 与 cgroup v2（``cpu.max``）/
v1（``cpu.cfs_quota_us``、``cpu.cfs_period_us``）配额以及 Windows ``GetProcessAffinityMask``
解析进程实际可用逻辑 CPU 数，结合 ``core.foundation.memory.available_memory_gb`` 确定性计算
在途任务数、单任务视角并发、总在途流数与每文件解码线程预算，避免跨层重复读取核数或无界超订。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import sys
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from threading import Lock
from typing import Literal

from core.foundation import memory as _memory
from core.foundation import winapi as _winapi

_WIN_AFFINITY_LOCK = Lock()

MIN_CPUS_FOR_PARALLEL = 2
MIN_CPUS_FOR_RECORDING_PARALLEL = 8
MIN_AVAILABLE_GB_FOR_PARALLEL = 1.0
OFFLINE_MAX_STREAMS = 8
MEMORY_GB_PER_STREAM = 0.5
MAX_DECODE_THREADS_PER_STREAM = 2

BudgetMode = Literal["offline_batch", "interactive_single"]
_VALID_MODES = ("offline_batch", "interactive_single")


@dataclass(frozen=True)
class ConcurrencyBudget:
    """进程级统一并发与解码预算：所有字段均为确定性正整数或探测值。"""

    max_tasks: int
    parallel_views: int
    max_streams: int
    decode_threads: int
    available_cpus: int | None
    available_memory_gb: float | None
    foreground_recording: bool = False
    mode: BudgetMode = "offline_batch"


def _safe_rel_parts(raw_path: str) -> tuple[str, ...] | None:
    """将 ``/proc/self/cgroup`` 中的路径规整为相对段；拒绝 ``..`` 防止路径穿越。"""
    parts = [part for part in raw_path.strip().split("/") if part and part != "."]
    if any(part == ".." for part in parts):
        return None
    return tuple(parts)


def _ancestor_dirs(base: Path, rel_parts: tuple[str, ...]) -> list[Path]:
    """返回从叶节点到基目录（含基目录）的祖先路径链，兼容宿主机嵌套与容器挂载两种视图。"""
    dirs: list[Path] = []
    current = base.joinpath(*rel_parts) if rel_parts else base
    for depth in range(len(rel_parts), -1, -1):
        dirs.append(current)
        if depth > 0:
            current = current.parent
    return dirs


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii", errors="ignore").strip()
    except OSError:
        return None


def _parse_cgroup_v2_cpu_max(directory: Path) -> int | None:
    raw = _read_text(directory / "cpu.max")
    if not raw:
        return None
    parts = raw.split()
    if len(parts) < 2 or parts[0] == "max":
        return None
    try:
        quota = int(parts[0])
        period = int(parts[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def _parse_cgroup_v1_cpu_cfs(directory: Path) -> int | None:
    quota_raw = _read_text(directory / "cpu.cfs_quota_us")
    period_raw = _read_text(directory / "cpu.cfs_period_us")
    if not quota_raw or not period_raw:
        return None
    try:
        quota = int(quota_raw)
        period = int(period_raw)
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def _cgroup_entries(proc_cgroup: Path) -> tuple[tuple[str, ...] | None, list[tuple[str, ...]]]:
    """解析 ``/proc/self/cgroup``，返回 ``(v2_rel_parts, v1_cpu_rel_parts_list)``。"""
    raw = _read_text(proc_cgroup)
    if not raw:
        return None, []
    v2_rel: tuple[str, ...] | None = None
    v1_rels: list[tuple[str, ...]] = []
    for line in raw.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, cg_path = parts
        rel = _safe_rel_parts(cg_path)
        if rel is None:
            continue
        if hierarchy == "0" and controllers == "":
            v2_rel = rel
            continue
        ctrl_set = {c.strip() for c in controllers.split(",") if c.strip()}
        if "cpu" in ctrl_set:
            v1_rels.append(rel)
    return v2_rel, v1_rels


def cgroup_cpu_limit(
    *,
    proc_cgroup: Path | str = "/proc/self/cgroup",
    cgroup_root: Path | str = "/sys/fs/cgroup",
) -> int | None:
    """解析 Linux cgroup v2（``cpu.max``）或 v1（``cpu.cfs_quota_us``）有效 CPU 配额上限。

    自叶 cgroup 逐级向上回溯至 ``cgroup_root`` 取最紧有限配额；无配额限制或目录不可读时返回 ``None``。
    """
    root = Path(cgroup_root)
    v2_rel, v1_rels = _cgroup_entries(Path(proc_cgroup))
    limits: list[int] = []

    v2_candidates = _ancestor_dirs(root, v2_rel) if v2_rel is not None else [root]
    for directory in v2_candidates:
        limit = _parse_cgroup_v2_cpu_max(directory)
        if limit is not None:
            limits.append(limit)

    v1_bases = (root / "cpu", root / "cpu,cpuacct", root)
    rels_to_scan = v1_rels or [()]
    for base in v1_bases:
        for rel in rels_to_scan:
            for directory in _ancestor_dirs(base, rel):
                limit = _parse_cgroup_v1_cpu_cfs(directory)
                if limit is not None:
                    limits.append(limit)

    return min(limits) if limits else None


def windows_process_affinity_cpus() -> int | None:
    """在 Windows 上通过 ``GetProcessAffinityMask`` 查询当前进程允许调度的逻辑核数。

    非 Windows、系统 API 不可用、多处理器组返回零掩码或调用失败时返回 ``None``，由调用方优雅回落其余探针。
    """
    if not _winapi.is_windows():
        return None
    try:
        kernel32 = _winapi.library("kernel32")
        get_current_process = kernel32.GetCurrentProcess
        get_affinity_mask = kernel32.GetProcessAffinityMask
        with _WIN_AFFINITY_LOCK:
            if hasattr(get_current_process, "argtypes"):
                get_current_process.argtypes = []
                get_current_process.restype = wintypes.HANDLE
            if hasattr(get_affinity_mask, "argtypes"):
                get_affinity_mask.argtypes = [
                    wintypes.HANDLE,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                get_affinity_mask.restype = wintypes.BOOL
        process_mask = ctypes.c_size_t(0)
        system_mask = ctypes.c_size_t(0)
        ok = get_affinity_mask(
            get_current_process(),
            ctypes.byref(process_mask),
            ctypes.byref(system_mask),
        )
    except (OSError, AttributeError, TypeError, ValueError, ctypes.ArgumentError):
        return None
    if not ok:
        return None
    count = int(process_mask.value).bit_count()
    return count if count > 0 else None


def process_available_cpus() -> int | None:
    """返回当前进程实际可用的逻辑 CPU 上限。

    综合 ``os.cpu_count()``、进程亲和性 ``os.sched_getaffinity(0)``（支持该接口的平台）、
    Windows ``GetProcessAffinityMask`` 与 Linux cgroup v2/v1 CPU 配额取最小值；
    任一探针不可用或失败时优雅回落其余探针。
    """
    limits: list[int] = []
    host_cpus = os.cpu_count()
    if host_cpus is not None and host_cpus > 0:
        limits.append(int(host_cpus))

    getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(getaffinity):
        try:
            affinity = getaffinity(0)
        except OSError:
            affinity = None
        if affinity:
            limits.append(len(affinity))

    win_affinity = windows_process_affinity_cpus()
    if win_affinity is not None and win_affinity > 0:
        limits.append(win_affinity)

    if sys.platform == "linux":
        cg_limit = cgroup_cpu_limit()
        if cg_limit is not None and cg_limit > 0:
            limits.append(cg_limit)

    return min(limits) if limits else None


def _validate_required_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} 必须为整数，实际 {type(value).__name__}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，实际 {result}")
    return result


def _validate_optional_int(value: object, name: str, *, minimum: int) -> int | None:
    if value is None:
        return None
    return _validate_required_int(value, name, minimum=minimum)


def _validate_required_gb(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} 必须为数字，实际 {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} 必须为非负有限数字，实际 {value!r}")
    return result


def _validate_optional_gb(value: object, name: str) -> float | None:
    if value is None:
        return None
    return _validate_required_gb(value, name)


def _decode_threads_for(
    *,
    cpus: int | None,
    max_streams: int,
    foreground_recording: bool,
    low_memory: bool = False,
) -> int:
    if foreground_recording or low_memory or cpus is None or cpus <= 1:
        return 1
    return max(1, min(MAX_DECODE_THREADS_PER_STREAM, cpus // max(1, max_streams)))


def plan_concurrency_budget(
    *,
    cpu_count: int | None,
    available_gb: float | None,
    foreground_recording: bool = False,
    requested_workers: int | None = None,
    streams_per_task: int = 2,
    mode: BudgetMode = "offline_batch",
    min_available_gb: float = MIN_AVAILABLE_GB_FOR_PARALLEL,
) -> ConcurrencyBudget:
    """根据显式给定的 CPU/内存/模式纯计算统一并发与解码预算（零外部 I/O）。"""
    cpus = _validate_optional_int(cpu_count, "cpu_count", minimum=0)
    avail = _validate_optional_gb(available_gb, "available_gb")
    min_gb = _validate_required_gb(min_available_gb, "min_available_gb")
    req_workers = _validate_optional_int(requested_workers, "requested_workers", minimum=1)
    streams = _validate_required_int(streams_per_task, "streams_per_task", minimum=1)
    if mode not in _VALID_MODES:
        raise ValueError(f"mode 必须为 {_VALID_MODES} 之一，实际 {mode!r}")

    fg = bool(foreground_recording)
    mem_allows_pair = avail is None or avail >= min_gb

    if fg:
        can_dual = (
            streams >= 2 and (cpus or 0) >= MIN_CPUS_FOR_RECORDING_PARALLEL and mem_allows_pair
        )
        parallel_views = 2 if can_dual else 1
        return ConcurrencyBudget(
            max_tasks=1,
            parallel_views=parallel_views,
            max_streams=parallel_views,
            decode_threads=1,
            available_cpus=cpus,
            available_memory_gb=avail,
            foreground_recording=True,
            mode=mode,
        )

    if mode == "interactive_single":
        can_dual = (
            streams >= 2 and (cpus is None or cpus >= MIN_CPUS_FOR_PARALLEL) and mem_allows_pair
        )
        parallel_views = 2 if can_dual else 1
        return ConcurrencyBudget(
            max_tasks=1,
            parallel_views=parallel_views,
            max_streams=parallel_views,
            decode_threads=_decode_threads_for(
                cpus=cpus,
                max_streams=parallel_views,
                foreground_recording=False,
                low_memory=not mem_allows_pair,
            ),
            available_cpus=cpus,
            available_memory_gb=avail,
            foreground_recording=False,
            mode=mode,
        )

    cpu_cap = 2 if cpus is None else max(1, min(OFFLINE_MAX_STREAMS, cpus))
    if avail is None:
        mem_cap = OFFLINE_MAX_STREAMS
    elif avail < min_gb:
        mem_cap = 1
    else:
        mem_cap = max(2, min(OFFLINE_MAX_STREAMS, int(avail // MEMORY_GB_PER_STREAM)))
    stream_cap = max(1, min(OFFLINE_MAX_STREAMS, cpu_cap, mem_cap))

    if streams == 1:
        parallel_views = 1
        auto_tasks = stream_cap
    elif stream_cap < 2:
        parallel_views = 1
        auto_tasks = 1
    else:
        parallel_views = min(streams, stream_cap)
        auto_tasks = max(1, stream_cap // parallel_views)

    max_tasks = auto_tasks if req_workers is None else max(1, min(req_workers, auto_tasks))
    max_streams = max_tasks * parallel_views
    return ConcurrencyBudget(
        max_tasks=max_tasks,
        parallel_views=parallel_views,
        max_streams=max_streams,
        decode_threads=_decode_threads_for(
            cpus=cpus,
            max_streams=max_streams,
            foreground_recording=False,
            low_memory=not mem_allows_pair,
        ),
        available_cpus=cpus,
        available_memory_gb=avail,
        foreground_recording=False,
        mode=mode,
    )


def resolve_concurrency_budget(
    *,
    foreground_recording: bool = False,
    requested_workers: int | None = None,
    streams_per_task: int = 2,
    mode: BudgetMode = "offline_batch",
    cpu_count: int | None = None,
    available_gb: float | None = None,
    min_available_gb: float = MIN_AVAILABLE_GB_FOR_PARALLEL,
) -> ConcurrencyBudget:
    """探测本机进程可用 CPU 与物理内存，计算统一并发与解码预算。"""
    resolved_cpus = process_available_cpus() if cpu_count is None else cpu_count
    resolved_gb = _memory.available_memory_gb() if available_gb is None else available_gb
    return plan_concurrency_budget(
        cpu_count=resolved_cpus,
        available_gb=resolved_gb,
        foreground_recording=foreground_recording,
        requested_workers=requested_workers,
        streams_per_task=streams_per_task,
        mode=mode,
        min_available_gb=min_available_gb,
    )


__all__ = [
    "BudgetMode",
    "ConcurrencyBudget",
    "MAX_DECODE_THREADS_PER_STREAM",
    "MEMORY_GB_PER_STREAM",
    "MIN_AVAILABLE_GB_FOR_PARALLEL",
    "MIN_CPUS_FOR_PARALLEL",
    "MIN_CPUS_FOR_RECORDING_PARALLEL",
    "OFFLINE_MAX_STREAMS",
    "cgroup_cpu_limit",
    "plan_concurrency_budget",
    "process_available_cpus",
    "resolve_concurrency_budget",
    "windows_process_affinity_cpus",
]
