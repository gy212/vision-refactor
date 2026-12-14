# -*- coding: utf-8 -*-
"""L0 进程可用 CPU 探测、cgroup v2/v1 配额解析与统一并发资源预算单测（Issue #94）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from core.foundation import (
    MAX_DECODE_THREADS_PER_STREAM,
    OFFLINE_MAX_STREAMS,
    cgroup_cpu_limit,
    plan_concurrency_budget,
    process_available_cpus,
    resolve_concurrency_budget,
)
from core.pose import can_parallel_pose_pair


# --------------------------------------------------------------------------- #
# 1) cgroup v2 / v1 配额解析与进程可用 CPU 探测
# --------------------------------------------------------------------------- #


def test_cgroup_v2_cpu_max_parses_leaf_ancestor_container_and_unlimited(tmp_path: Path) -> None:
    root = tmp_path / "sys_cgroup"
    proc = tmp_path / "proc_cgroup"

    # 1) 叶节点有限配额：400000 / 100000 -> 4
    leaf = root / "user.slice" / "app.scope"
    leaf.mkdir(parents=True)
    (leaf / "cpu.max").write_text("400000 100000\n", encoding="ascii")
    proc.write_text("0::/user.slice/app.scope\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) == 4

    # 2) 祖先节点比叶节点更紧：取最紧配额 2
    (root / "user.slice" / "cpu.max").write_text("200000 100000\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) == 2

    # 3) 小于 1 核配额向下保底为 1（不返回 0）
    (leaf / "cpu.max").write_text("50000 100000\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) == 1

    # 4) 小数核数保守向下取整：250000 / 100000 -> 2
    (root / "user.slice" / "cpu.max").write_text("max 100000\n", encoding="ascii")
    (leaf / "cpu.max").write_text("250000 100000\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) == 2

    # 5) 全链 max（无限制）返回 None
    (leaf / "cpu.max").write_text("max 100000\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) is None

    # 6) 容器挂载视图：/proc/self/cgroup 路径在根下不存在时回溯到 cgroup_root/cpu.max
    container_root = tmp_path / "container_cg"
    container_root.mkdir()
    (container_root / "cpu.max").write_text("300000 100000\n", encoding="ascii")
    proc.write_text("0::/docker/deadbeef\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=container_root) == 3


def test_cgroup_v1_cfs_quota_and_hybrid_and_traversal_guard(tmp_path: Path) -> None:
    root = tmp_path / "sys_cg1"
    proc = tmp_path / "proc_cg1"

    # 1) cgroup v1 cpu,cpuacct 有限配额 300000 / 100000 -> 3
    cg_dir = root / "cpu,cpuacct" / "kubepods" / "pod1"
    cg_dir.mkdir(parents=True)
    (cg_dir / "cpu.cfs_quota_us").write_text("300000\n", encoding="ascii")
    (cg_dir / "cpu.cfs_period_us").write_text("100000\n", encoding="ascii")
    proc.write_text("4:cpu,cpuacct:/kubepods/pod1\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) == 3

    # 2) v1 quota=-1 表示无配额限制 -> None
    (cg_dir / "cpu.cfs_quota_us").write_text("-1\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) is None

    # 3) 混合 v1+v2 时取两者最小值
    (cg_dir / "cpu.cfs_quota_us").write_text("600000\n", encoding="ascii")
    v2_dir = root / "app.slice"
    v2_dir.mkdir(parents=True)
    (v2_dir / "cpu.max").write_text("200000 100000\n", encoding="ascii")
    proc.write_text("4:cpu,cpuacct:/kubepods/pod1\n0::/app.slice\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=root) == 2

    # 4) 拒绝路径穿越（..）与损坏文件内容
    escape_root = tmp_path / "escape_root"
    escape_root.mkdir()
    (tmp_path / "cpu.max").write_text("100000 100000\n", encoding="ascii")
    proc.write_text("0::/..\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=escape_root) is None

    (escape_root / "cpu.max").write_text("corrupted 0\n", encoding="ascii")
    proc.write_text("0::/\n", encoding="ascii")
    assert cgroup_cpu_limit(proc_cgroup=proc, cgroup_root=escape_root) is None


def test_process_available_cpus_combines_affinity_cgroup_and_windows_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "cpu_count", lambda: 22)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    monkeypatch.setattr("core.foundation.resources.cgroup_cpu_limit", lambda: 6)
    assert process_available_cpus() == 4

    # cgroup 比亲和性更紧时取 cgroup
    monkeypatch.setattr("core.foundation.resources.cgroup_cpu_limit", lambda: 2)
    assert process_available_cpus() == 2

    # 模拟 Windows：无 sched_getaffinity 且跳过 cgroup，优雅回落 os.cpu_count()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(
        "core.foundation.resources.cgroup_cpu_limit",
        lambda: pytest.fail("非 Linux 平台不应读取 cgroup"),
    )
    assert process_available_cpus() == 22

    # 全部探针均不可得时返回 None
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert process_available_cpus() is None


# --------------------------------------------------------------------------- #
# 2) 统一资源预算：离线批处理 / 4 核收敛 / 低内存退回单视角 / 前台录像保护 / 单双路计费
# --------------------------------------------------------------------------- #


def test_offline_batch_dual_stream_budget_matrix() -> None:
    # 22 核 15 GiB 自动：4 学员 × 2 视角 = 8 路，每路 2 解码线程
    auto_22 = plan_concurrency_budget(
        cpu_count=22, available_gb=15.0, streams_per_task=2, mode="offline_batch"
    )
    assert (auto_22.max_tasks, auto_22.parallel_views, auto_22.max_streams) == (4, 2, 8)
    assert auto_22.decode_threads == 2

    # 显式请求 --workers 8 受统一预算钳制，避免 8×2×16 线程/内存爆炸
    req8 = plan_concurrency_budget(
        cpu_count=22,
        available_gb=15.0,
        requested_workers=8,
        streams_per_task=2,
        mode="offline_batch",
    )
    assert req8 == auto_22

    # 显式 --workers 1 严格保持单学员上限生效
    req1 = plan_concurrency_budget(
        cpu_count=22,
        available_gb=15.0,
        requested_workers=1,
        streams_per_task=2,
        mode="offline_batch",
    )
    assert (req1.max_tasks, req1.parallel_views, req1.max_streams, req1.decode_threads) == (
        1,
        2,
        2,
        2,
    )

    # 显式 --workers 2 保留用户更紧的上限
    req2 = plan_concurrency_budget(
        cpu_count=22,
        available_gb=15.0,
        requested_workers=2,
        streams_per_task=2,
        mode="offline_batch",
    )
    assert (req2.max_tasks, req2.parallel_views, req2.max_streams, req2.decode_threads) == (
        2,
        2,
        4,
        2,
    )

    # 4 核机器自动收敛至 2 学员 × 2 视角 = 4 路、每路 1 解码线程（即使请求 8）
    cpu4 = plan_concurrency_budget(
        cpu_count=4,
        available_gb=15.0,
        requested_workers=8,
        streams_per_task=2,
        mode="offline_batch",
    )
    assert (cpu4.max_tasks, cpu4.parallel_views, cpu4.max_streams, cpu4.decode_threads) == (
        2,
        2,
        4,
        1,
    )

    # 2 核自动收敛为 1×2
    cpu2 = plan_concurrency_budget(
        cpu_count=2, available_gb=15.0, streams_per_task=2, mode="offline_batch"
    )
    assert (cpu2.max_tasks, cpu2.parallel_views, cpu2.max_streams, cpu2.decode_threads) == (
        1,
        2,
        2,
        1,
    )


def test_tight_cpu_and_low_memory_fallback_to_single_view() -> None:
    # 1 核退回每次 1 视角
    cpu1 = plan_concurrency_budget(
        cpu_count=1, available_gb=15.0, requested_workers=4, streams_per_task=2
    )
    assert (cpu1.max_tasks, cpu1.parallel_views, cpu1.max_streams, cpu1.decode_threads) == (
        1,
        1,
        1,
        1,
    )

    # 内存低于 1.0 GiB 即使 22 核也退回 1×1 与 1 解码线程
    low_mem = plan_concurrency_budget(
        cpu_count=22, available_gb=0.6, requested_workers=8, streams_per_task=2
    )
    assert (
        low_mem.max_tasks,
        low_mem.parallel_views,
        low_mem.max_streams,
        low_mem.decode_threads,
    ) == (1, 1, 1, 1)

    # 2.0 GiB 内存按每流 0.5 GiB 约束在 4 路（2×2）
    mid_mem = plan_concurrency_budget(
        cpu_count=22, available_gb=2.0, requested_workers=8, streams_per_task=2
    )
    assert (mid_mem.max_tasks, mid_mem.parallel_views, mid_mem.max_streams) == (2, 2, 4)

    # 内存探针不可用时不阻断并发；CPU 探针不可用时走保守 2 路
    unknown = plan_concurrency_budget(
        cpu_count=None, available_gb=None, streams_per_task=2, mode="offline_batch"
    )
    assert (
        unknown.max_tasks,
        unknown.parallel_views,
        unknown.max_streams,
        unknown.decode_threads,
    ) == (1, 2, 2, 1)


def test_single_vs_dual_stream_billing_and_foreground_recording_yield() -> None:
    # 单路任务按 1 路/任务计费，双路按 2 路/任务计费
    single_22 = plan_concurrency_budget(cpu_count=22, available_gb=15.0, streams_per_task=1)
    dual_22 = plan_concurrency_budget(cpu_count=22, available_gb=15.0, streams_per_task=2)
    assert single_22.max_tasks == OFFLINE_MAX_STREAMS
    assert single_22.parallel_views == 1
    assert single_22.max_streams == dual_22.max_streams == OFFLINE_MAX_STREAMS
    assert dual_22.max_tasks == OFFLINE_MAX_STREAMS // 2

    single_4 = plan_concurrency_budget(cpu_count=4, available_gb=15.0, streams_per_task=1)
    dual_4 = plan_concurrency_budget(cpu_count=4, available_gb=15.0, streams_per_task=2)
    assert (single_4.max_tasks, single_4.max_streams) == (4, 4)
    assert (dual_4.max_tasks, dual_4.max_streams) == (2, 4)

    # 前台录制存在时禁止套用离线高并发档：即使 22 核 + requested_workers=8 也锁定 max_tasks=1, decode_threads=1
    fg_high = plan_concurrency_budget(
        cpu_count=22,
        available_gb=15.0,
        foreground_recording=True,
        requested_workers=8,
        streams_per_task=2,
        mode="offline_batch",
    )
    assert (
        fg_high.max_tasks,
        fg_high.parallel_views,
        fg_high.max_streams,
        fg_high.decode_threads,
    ) == (1, 2, 2, 1)

    # 前台录制 + < 8 核：进一步退到单视角串行
    fg_low_cpu = plan_concurrency_budget(
        cpu_count=7,
        available_gb=15.0,
        foreground_recording=True,
        requested_workers=8,
        streams_per_task=2,
        mode="offline_batch",
    )
    assert (
        fg_low_cpu.max_tasks,
        fg_low_cpu.parallel_views,
        fg_low_cpu.max_streams,
        fg_low_cpu.decode_threads,
    ) == (1, 1, 1, 1)

    # 单次练考模式优先一人双路，恒为 max_tasks=1
    interactive = plan_concurrency_budget(
        cpu_count=4, available_gb=8.0, streams_per_task=2, mode="interactive_single"
    )
    assert (interactive.max_tasks, interactive.parallel_views, interactive.max_streams) == (1, 2, 2)
    assert 1 <= interactive.decode_threads <= MAX_DECODE_THREADS_PER_STREAM


def test_budget_validation_and_l2_can_parallel_reuses_l0_cpu_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError):
        plan_concurrency_budget(cpu_count=True, available_gb=8.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        plan_concurrency_budget(cpu_count=4, available_gb=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        plan_concurrency_budget(cpu_count=4, available_gb=8.0, min_available_gb=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        plan_concurrency_budget(cpu_count=4, available_gb=8.0, requested_workers=0)
    with pytest.raises(ValueError):
        plan_concurrency_budget(cpu_count=4, available_gb=8.0, streams_per_task=0)
    with pytest.raises(ValueError):
        plan_concurrency_budget(cpu_count=4, available_gb=float("nan"))
    with pytest.raises(ValueError):
        plan_concurrency_budget(cpu_count=4, available_gb=8.0, mode="unknown")  # type: ignore[arg-type]

    # 验证 resolve_concurrency_budget 与 L2 can_parallel_pose_pair 共享 L0 探针（受亲和性/cgroup 约束）
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    monkeypatch.setattr("core.foundation.resources.cgroup_cpu_limit", lambda: None)
    monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: 8.0)
    monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: 8.0)

    resolved = resolve_concurrency_budget(streams_per_task=2, mode="offline_batch")
    assert resolved.available_cpus == 4
    assert (resolved.max_tasks, resolved.parallel_views, resolved.max_streams) == (2, 2, 4)
    # 宿主机 16 核但亲和性仅 4 核：前台录制下 L2 守卫必须退回串行
    assert can_parallel_pose_pair(foreground_recording=True) is False
    assert can_parallel_pose_pair(foreground_recording=False) is True
