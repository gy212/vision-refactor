# -*- coding: utf-8 -*-
"""录制性能测试：在实际机器上测各路 1080p 采集、写盘与识别同时运行时能否稳定 30 fps，只生成报告、不改任何设置（D-18、D-27）。

分五段依次运行，每段结束删除临时录像：

1. ``capture``：只采集，得到各路真实采集率与帧间隔；
2. ``record``：采集并各路一个写盘线程，写法与第 6 层的录像线程相同（每路一个有界队列、用生产的录像 writer 写出）；
3. ``record_lite``：再加 Lite 站位检测（约每秒 10 次取最新主路画面，D-30）；
4. ``record_skeleton``：再加骨架识别（各路最新画面逐路推理并绘制）；
5. ``production``：按当前设置录像——写盘之外运行与正式双摄录制相同的处理循环（``BenchmarkSetup.session_load``，
   由入口层注入：转正、按"开启骨架"推理与绘制、预览画到主窗口，骨架关时加站位检测）。总结论只看这一段，
   前四段是分项诊断（判定与结论文字见 ``benchmark_verdict``）。

写盘队列按 16 帧开（内存有界），同时统计"到达时已有 8 帧排队"的次数：按生产的 8 帧容量运行时，
这些帧会让该段录制失败（D-27）。writer 的打开与生产的录像线程相同：先订阅、帧已经在流动，收到首帧后按它转正后的
尺寸与旋转在任务线程里打开（``WriterOpener``），期间写盘线程照常取帧、按序积压，打开后每轮先取一帧再写一帧积压；
writer 收未转正的源帧（转正在 writer 里，D-31），报告记下编码、打开耗时、打开完成时的积压、追平耗时与每帧写出耗时。

开始时先测整机项（``benchmark_probes``：内存复制带宽、录制目录所在盘的顺序读写），每段另记内存与换页；
这些系统查询经 ``BenchmarkSetup.system`` 注入。测试不下载模型：入口层先查好本机缺哪些模型（``BenchmarkSetup.missing_models``，键 ``lite``、``skeleton``），
用到缺失模型的段跳过，报告记下 ``missing_models``，总结论把缺模型的提示放在最前面并判"测试不完整"。
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from core.foundation import (
    CancelToken,
    Cancelled,
    TaskGroup,
    atomic_write_json,
    cpu_percent,
    ms_summary,
    system_cpu_times,
)
from core.media import (
    NS_PER_S,
    PRIMARY,
    CameraStream,
    FrameQueue,
    capture_clock_ns,
    open_recording_writer,
    view_for_role,
)
from core.pose import EngineSpec
from core.services.benchmark_probes import MemoryWatch, SystemProbes, disk_test, memory_bandwidth
from core.services.benchmark_verdict import (
    BACKLOG_LIMIT,
    PRODUCTION_OPEN_BUDGET_S,
    PRODUCTION_QUEUE,
    TARGET_FPS,
    conclusion,
    phase_verdict,
    summary_lines,
)
from core.services.benchmark_workers import (
    SESSION_START_S,
    Progress,
    WriterFactory,
    count_frames as _count_frames,
    run_lite as _run_lite,
    run_skeleton as _run_skeleton,
    start_session as _start_session,
    write_frames as _write_frames,
)

_logger = logging.getLogger(__name__)

BENCH_QUEUE = 16  # 测试用的队列容量：两路 1080p 约 200 MB 上限
REPORT_SCHEMA = (
    2  # 2：加 production 段、总结论 conclusion、host.power/memory，整机项 memory_bandwidth、disk，
)
# 每段 memory，写盘用录像 writer
REPORT_PREFIX = "录制性能测试"

EngineFactory = Callable[[EngineSpec], Any]
# 正式录制时的处理循环负载：在已接管的摄像头上运行，直到 token 取消；开始逐帧处理时调用一次 ``on_running``；
# 返回循环统计（``frames``、``fps``、``error``、``settings`` 等，原样写进报告）。
SessionLoad = Callable[[CameraStream, CancelToken, Callable[[], None]], Mapping[str, Any]]


@dataclass(frozen=True)
class Phase:
    key: str
    label: str
    seconds: float
    write: bool = False
    lite: bool = False
    skeleton: bool = False
    session: bool = False


PHASES: tuple[Phase, ...] = (
    Phase("capture", "只采集", 10.0),
    Phase("record", "采集 + 写盘", 30.0, write=True),
    Phase("record_lite", "采集 + 写盘 + 站位检测（Lite）", 30.0, write=True, lite=True),
    Phase("record_skeleton", "采集 + 写盘 + 骨架识别", 30.0, write=True, skeleton=True),
    Phase("production", "按当前设置录像（与正式录制相同的负载）", 30.0, write=True, session=True),
)


def _default_writer_factory(
    path: Path, fps: float, size: tuple[int, int], rotation: int
) -> tuple[Any, Path, str]:
    """默认 writer 工厂：绑定 ``open_recording_writer``（生产录像线程用的同一个）。"""
    return open_recording_writer(path, fps=fps, size=size, rotation=rotation)


@dataclass
class BenchmarkSetup:
    """一次测试的输入。``stream`` 未接管；``rotations``、``labels`` 按角色；``work_dir`` 放临时录像（测完删除）；
    ``writer_factory`` 打开各路 writer，默认 ``open_recording_writer``；``session_load`` 是 ``production`` 段的
    处理循环，没有时跳过该段；``missing_models`` 是本机缺的模型（``lite``/``skeleton`` → 给用户看的提示），
    需要它们的段跳过；``system`` 是整机项与内存监测用的系统查询（默认真实查询）。"""

    stream: CameraStream
    rotations: Mapping[str, int]
    labels: Mapping[str, str]
    work_dir: Path
    engine_factory: EngineFactory
    pose_variant: str = "full"
    enable_hands: bool = False
    phases: tuple[Phase, ...] = PHASES
    extra: Mapping[str, Any] = field(default_factory=dict)
    writer_factory: WriterFactory = _default_writer_factory
    session_load: SessionLoad | None = None
    missing_models: Mapping[str, str] = field(default_factory=dict)
    system: SystemProbes = field(default_factory=SystemProbes)


def _rate(count: int, seconds: float) -> float | None:
    return round(count / seconds, 2) if seconds > 0 else None


# --------------------------------------------------------------------------- #
# 一段
# --------------------------------------------------------------------------- #


def _capture_stats(
    stamps: list[int], window: tuple[int, int], failure: BaseException | None
) -> dict[str, Any]:
    """一路在本段窗口 ``(开始, 结束)`` 内的采集：采集率按整段窗口算（中途停止的那路不会因剩下的帧间隔正常而达标），
    ``covered_s`` 是最后一帧离段首的秒数，``error`` 是 reader 停止的原因。"""
    start, end = window
    inside = [t for t in stamps if start < t <= end]
    gaps = [(b - a) / 1e6 for a, b in zip(inside, inside[1:])]
    seconds = (end - start) / NS_PER_S
    return {
        "frames": len(inside),
        "fps": _rate(len(inside), seconds),
        "interval_ms": ms_summary(gaps),
        "covered_s": round(((inside[-1] if inside else start) - start) / NS_PER_S, 2),
        "error": None if failure is None else str(failure),
    }


def _start_phase_workers(
    setup: BenchmarkSetup,
    phase: Phase,
    sizes: Mapping[str, tuple[int, int]],
    engines: Mapping[str, Any],
    tasks: TaskGroup,
    phase_dir: Path,
) -> dict:
    stream, state = setup.stream, {"roles": {}, "queues": {}, "window": [capture_clock_ns(), None]}
    for role in sizes:  # 先让各路都开始计数，段的窗口对各路相同
        role_state: dict[str, Any] = {"stamps": []}
        state["roles"][role] = role_state
        counter = stream.subscribe(role, 64)
        state["queues"][(role, "count")] = counter
        tasks.spawn(
            f"count-{role}",
            lambda t, q=counter, s=role_state["stamps"]: _count_frames(q, s, t),
            owner="benchmark",
        )
    for role in sizes:
        rotation, role_state = setup.rotations.get(role, 0), state["roles"][role]
        if phase.write:
            result = role_state["writer"] = {}
            path = phase_dir / f"{view_for_role(role)}.mp4"
            queue = stream.subscribe(role, BENCH_QUEUE, watermark=PRODUCTION_QUEUE)
            state["queues"][(role, "write")] = queue
            tasks.spawn(
                f"write-{role}",
                lambda t, q=queue, p=path, r=rotation, w=result: _write_frames(
                    q, setup.writer_factory, p, r, tasks, w, t
                ),
                owner="benchmark",
            )
    if phase.lite:
        state["lite"] = {}
        tasks.spawn(
            "lite",
            lambda t: _run_lite(
                stream, PRIMARY, setup.rotations.get(PRIMARY, 0), engines["lite"], state["lite"], t
            ),
            owner="benchmark",
        )
    if phase.skeleton:
        state["skeleton"] = {}
        pose_engines = {role: engines[role] for role in sizes}
        tasks.spawn(
            "skeleton",
            lambda t: _run_skeleton(stream, setup.rotations, pose_engines, state["skeleton"], t),
            owner="benchmark",
        )
    return state


def _wait_phase(
    phase: Phase, index: int, total: int, progress: Progress, cancel: CancelToken
) -> None:
    started = time.monotonic()
    while (elapsed := time.monotonic() - started) < phase.seconds:
        cancel.raise_if_cancelled()
        done = (index + elapsed / phase.seconds) / total
        progress(
            f"第 {index + 1}/{total} 段：{phase.label}（{int(phase.seconds - elapsed)} 秒）", done
        )
        cancel.wait(min(0.5, phase.seconds - elapsed))


def _write_entry(writer: Mapping[str, Any], queue: FrameQueue) -> dict[str, Any]:
    written = len(writer.get("write_ms", []))
    stamps = writer.get("stamps", [])
    seconds = (stamps[-1] - stamps[0]) / NS_PER_S if len(stamps) > 1 else 0.0
    return {
        "error": writer.get("error"),
        "codec": writer.get("codec"),
        "open_ms": writer.get("open_ms"),
        "open_backlog": writer.get("open_backlog"),
        "backlog_peak": writer.get("backlog_peak", 0),
        "backlog_dropped": writer.get("backlog_dropped", 0),
        "catch_up_ms": writer.get("catch_up_ms"),
        "frames": written,
        "write_ms": ms_summary(writer.get("write_ms", [])),
        "queue_peak": queue.peak,
        "over_production_queue": queue.over_watermark,
        "dropped": queue.overflows,
        "mb_per_s": round(writer.get("bytes", 0) / 2**20 / seconds, 1) if seconds > 0 else None,
    }


def _collect_phase(phase: Phase, state: dict) -> dict[str, Any]:
    result: dict[str, Any] = {
        "key": phase.key,
        "label": phase.label,
        "seconds": phase.seconds,
        "roles": {},
    }
    window = tuple(state["window"])
    for role, role_state in state["roles"].items():
        entry = {
            "capture": _capture_stats(role_state["stamps"], window, state["failures"].get(role))
        }
        writer = role_state.get("writer")
        if writer is not None:
            entry["write"] = _write_entry(writer, state["queues"][(role, "write")])
        result["roles"][view_for_role(role)] = entry
    if "lite" in state:
        times = state["lite"].get("infer_ms", [])
        result["lite"] = {
            "runs": len(times),
            "per_s": _rate(len(times), phase.seconds),
            "infer_ms": ms_summary(times),
            "error": state["lite"].get("error"),
        }
    if "skeleton" in state:
        times = state["skeleton"].get("loop_ms", [])
        result["skeleton"] = {
            "loops": len(times),
            "fps": _rate(len(times), phase.seconds),
            "loop_ms": ms_summary(times),
            "error": state["skeleton"].get("error"),
        }
    if "session" in state:
        result["session"] = {"error": None, **state["session"]}
    return result


def run_phase(
    setup: BenchmarkSetup,
    phase: Phase,
    index: int,
    sizes: Mapping[str, tuple[int, int]],
    engines: Mapping[str, Any],
    progress: Progress,
    cancel: CancelToken,
) -> dict[str, Any]:
    """运行一段并返回它的结果；有处理循环的一段先等循环开始再开计时。临时录像在段末删除。"""
    phase_dir = setup.work_dir / phase.key
    phase_dir.mkdir(parents=True, exist_ok=True)
    tasks = TaskGroup(f"benchmark-{phase.key}")
    session = None
    try:
        if phase.session:
            session = _start_session(
                setup,
                tasks,
                cancel,
                progress,
                index / len(setup.phases),
                start_timeout_s=SESSION_START_S,
            )
        cpu_start = system_cpu_times()
        state = _start_phase_workers(setup, phase, sizes, engines, tasks, phase_dir)
        memory = MemoryWatch(setup.system, tasks).start()
        if session is not None:
            state["session"] = session
        try:
            _wait_phase(phase, index, len(setup.phases), progress, cancel)
        finally:
            cpu_end = system_cpu_times()
            state["memory"] = memory.stop()
            state["window"][1] = capture_clock_ns()
            state["failures"] = {role: setup.stream.failure(role) for role in sizes}
            for (role, _kind), queue in state["queues"].items():
                setup.stream.unsubscribe(role, queue)
    finally:
        tasks.cancel(reason="phase_end")
        tasks.join_until(time.monotonic() + 10.0)
        shutil.rmtree(phase_dir, ignore_errors=True)
    result = _collect_phase(phase, state)
    result["system_cpu_percent"] = cpu_percent(cpu_start, cpu_end)
    result["memory"] = state["memory"]
    result["verdict"] = phase_verdict(result)
    return result


# --------------------------------------------------------------------------- #
# 整体
# --------------------------------------------------------------------------- #


def _open_engines(
    setup: BenchmarkSetup, roles: tuple[str, ...], progress: Progress
) -> dict[str, Any]:
    engines: dict[str, Any] = {}
    if any(phase.lite for phase in setup.phases):
        progress("正在加载 Lite 模型…", 0.0)
        engines["lite"] = setup.engine_factory(
            EngineSpec(pose_variant="lite", running_mode="video", enable_hands=False)
        )
    if any(phase.skeleton for phase in setup.phases):
        progress(f"正在加载骨架模型（{setup.pose_variant}）…", 0.0)
        for role in roles:
            engines[role] = setup.engine_factory(
                EngineSpec(pose_variant=setup.pose_variant, enable_hands=setup.enable_hands)
            )
    return engines


def _camera_entries(setup: BenchmarkSetup, sizes: Mapping[str, tuple[int, int]]) -> dict[str, Any]:
    specs = setup.stream.specs
    return {
        view_for_role(role): {
            "label": setup.labels.get(role, ""),
            "index": specs[role].index,
            "device_name": specs[role].expected_name,
            "device_id": specs[role].device_id,
            "requested": list(specs[role].size),
            "actual": list(size),
            "driver_fps": setup.stream.fps(role),
            "rotation": setup.rotations.get(role, 0),
        }
        for role, size in sizes.items()
    }


def run_recording_benchmark(
    setup: BenchmarkSetup, cancel: CancelToken, progress: Progress
) -> dict[str, Any]:
    """接管摄像头、加载模型、依次运行各段，返回报告字典（出错或取消时也返回已完成的部分，并写明原因）。
    ``report["conclusion"]`` 是总结论，``report["ok"]`` 与它一致。"""
    missing = dict(setup.missing_models)
    setup = replace(
        setup,
        phases=tuple(
            phase
            for phase in setup.phases
            if not (
                phase.session and setup.session_load is None
            )  # 没有注入处理循环（如测试）时不测 production 段
            and not (phase.lite and "lite" in missing)
            and not (phase.skeleton and "skeleton" in missing)
        ),
    )
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "kind": "recording_benchmark",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "target_fps": TARGET_FPS,
        "production_queue": PRODUCTION_QUEUE,
        "production_open_budget_ms": PRODUCTION_OPEN_BUDGET_S * 1000.0,
        "host": dict(setup.system.host()),
        **dict(setup.extra),
        "missing_models": missing,
        "phases": [],
    }
    engines: dict[str, Any] = {}
    stream = setup.stream
    try:
        progress(f"正在测内存（约 {setup.system.memory_seconds:g} 秒）…", 0.0)
        report["memory_bandwidth"] = memory_bandwidth(setup.system, cancel)
        report["disk"] = disk_test(
            setup.work_dir, setup.system, cancel, lambda text: progress(text, 0.0)
        )
        progress("正在打开摄像头…", 0.0)
        stream.wait_ready(cancel)
        stream.claim(cancel)
        sizes = stream.actual_sizes()
        report["cameras"] = _camera_entries(setup, sizes)
        engines = _open_engines(setup, tuple(sizes), progress)
        for index, phase in enumerate(setup.phases):
            report["phases"].append(
                run_phase(setup, phase, index, sizes, engines, progress, cancel)
            )
    except Cancelled:
        report["error"] = "已取消"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for engine in engines.values():
            try:
                engine.close()
            except Exception:
                _logger.debug("关闭基准测试推理引擎失败", exc_info=True)
        try:
            stream.close(keep_warm=True)
        except Exception:
            _logger.debug("关闭基准测试摄像头流失败", exc_info=True)
        shutil.rmtree(setup.work_dir, ignore_errors=True)
    report["conclusion"] = conclusion(report)
    report["ok"] = report["conclusion"]["ok"]
    report["summary"] = summary_lines(report)
    progress("测试完成" if report["ok"] else "测试结束", 1.0)
    return report


def save_report(report: Mapping[str, Any], directory: Path, now: datetime | None = None) -> Path:
    """把报告写成 ``<directory>/录制性能测试_<YYYYMMDD_HHMMSS>.json``（UTF-8，原子写出），返回完整路径。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{REPORT_PREFIX}_{(now or datetime.now()).strftime('%Y%m%d_%H%M%S')}.json"
    atomic_write_json(path, dict(report), indent=2, trailing_newline=True)
    return path


__all__ = [
    "BACKLOG_LIMIT",
    "BenchmarkSetup",
    "PHASES",
    "PRODUCTION_OPEN_BUDGET_S",
    "PRODUCTION_QUEUE",
    "Phase",
    "SessionLoad",
    "WriterFactory",
    "phase_verdict",
    "run_phase",
    "REPORT_PREFIX",
    "run_recording_benchmark",
    "save_report",
    "summary_lines",
]
