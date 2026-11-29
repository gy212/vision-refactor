# -*- coding: utf-8 -*-
"""录制性能测试的各段工作线程原语：帧率计数、写盘积压与后台开 writer、Lite 站位推理、骨架推理与正式处理循环启动。"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from core.foundation import CancelToken, TaskGroup
from core.media import (
    PRESENCE_INTERVAL_S,
    CameraStream,
    CapturedFrame,
    FrameQueue,
    WriterOpener,
    apply_rotation,
    rotated_size,
)
from core.services.benchmark_verdict import BACKLOG_LIMIT, TARGET_FPS

SESSION_START_S = 60.0  # 处理循环加载模型、开始逐帧处理的上限

WriterFactory = Callable[[Path, float, tuple[int, int], int], tuple[Any, Path, str]]
Progress = Callable[[str, float], None]


def count_frames(queue: FrameQueue, stamps: list[int], token: CancelToken) -> None:
    """只记采集时刻（不持有像素），得到真实采集率与帧间隔。"""
    while not token.cancelled:
        frame = queue.get(0.2)
        if frame is None:
            if queue.closed:
                return
            continue
        stamps.append(frame.captured_at_ns)


def _start_open(
    factory: WriterFactory, path: Path, frame: CapturedFrame, rotation: int, tasks: TaskGroup
) -> WriterOpener:
    """按首帧转正后的尺寸与旋转在任务线程里打开 writer（与生产的录像线程相同）。"""
    height, width = frame.bgr.shape[:2]
    size = rotated_size(int(width), int(height), rotation)
    return WriterOpener(
        lambda: factory(path, TARGET_FPS, size, rotation),
        tasks,
        name=f"open-{path.stem}",
        owner="benchmark",
        close_budget_s=10.0,
    )


def _take_writer(opener: WriterOpener, backlog: deque, result: dict) -> Any | None:
    """打开完成时记下编码、打开耗时与此刻的积压，返回 writer；仍在打开返回 None；失败抛出。"""
    opened = opener.take(0.0)
    if opened is None:
        return None
    result.update(
        codec=opened.codec,
        open_ms=opened.open_ms,
        actual=opened.path,
        open_backlog=len(backlog),
        opened_at=time.perf_counter(),
    )
    return opened.writer


def _write_one(writer: Any, frame: CapturedFrame, result: dict) -> None:
    started = time.perf_counter()
    writer.write(frame.bgr)
    result["write_ms"].append((time.perf_counter() - started) * 1000.0)
    result["stamps"].append(frame.captured_at_ns)


def _close_writer(writer: Any | None, opener: WriterOpener | None, result: dict) -> None:
    """释放 writer（没打开完就放弃，由打开任务释放）；记下文件大小，释放失败或没打开完时记下原因。"""
    if writer is not None:
        try:
            writer.release()
        except Exception as exc:
            result.setdefault("error", f"关闭录像文件失败：{exc}")
    elif opener is not None:
        opener.abandon()
        result.setdefault("error", f"打开录像文件 {opener.elapsed_s():.1f} 秒仍未完成")
    actual: Path | None = result.get("actual")
    result["bytes"] = actual.stat().st_size if actual is not None and actual.is_file() else 0


def write_frames(
    queue: FrameQueue,
    factory: WriterFactory,
    path: Path,
    rotation: int,
    tasks: TaskGroup,
    result: dict,
    token: CancelToken,
) -> None:
    """按序取帧、写出（第 6 层录像线程的写法）：首帧到达后在后台打开 writer，打开期间按序积压
    （超过生产允许的帧数就丢弃并计数），打开后每轮先取一帧再写一帧积压；记每帧耗时，出错时记下原因并停止取帧。"""
    result.update(write_ms=[], stamps=[], backlog_peak=0, backlog_dropped=0)
    backlog: deque[CapturedFrame] = deque()
    opener: WriterOpener | None = None
    writer: Any | None = None
    try:
        while not token.cancelled:
            frame = queue.get(0.0 if writer is not None and backlog else 0.2)
            if frame is not None:
                opener = opener or _start_open(factory, path, frame, rotation, tasks)
                if len(backlog) < BACKLOG_LIMIT:
                    backlog.append(frame)
                    result["backlog_peak"] = max(result["backlog_peak"], len(backlog))
                else:
                    result["backlog_dropped"] += 1
            elif queue.closed and (writer is None or not backlog):
                return
            if writer is None and opener is not None:
                writer = _take_writer(opener, backlog, result)
            if writer is not None and backlog:
                _write_one(writer, backlog.popleft(), result)
                if not backlog and "catch_up_ms" not in result:
                    result["catch_up_ms"] = round(
                        (time.perf_counter() - result["opened_at"]) * 1000.0, 1
                    )
    except Exception as exc:
        result["error"] = f"打开录像文件失败：{exc}" if writer is None else f"写出失败：{exc}"
    finally:
        _close_writer(writer, opener, result)


def run_lite(
    stream: CameraStream, role: str, rotation: int, engine: Any, result: dict, token: CancelToken
) -> None:
    """约每秒 10 次取最新主路画面做 Lite 推理（站位检测的负载）。"""
    result["infer_ms"] = []
    next_at = time.perf_counter()
    try:
        while not token.cancelled:
            frame = stream.latest(role)
            if frame is not None:
                started = time.perf_counter()
                engine.infer(
                    apply_rotation(frame.bgr, rotation),
                    timestamp_ms=engine.next_timestamp_ms(is_file=False, fps_for_ts=TARGET_FPS),
                )
                result["infer_ms"].append((time.perf_counter() - started) * 1000.0)
            next_at += PRESENCE_INTERVAL_S
            token.wait(max(0.0, next_at - time.perf_counter()))
    except Exception as exc:
        result["error"] = f"Lite 推理失败：{exc}"


def run_skeleton(
    stream: CameraStream,
    rotations: Mapping[str, int],
    engines: Mapping[str, Any],
    result: dict,
    token: CancelToken,
) -> None:
    """各路最新画面逐路推理并绘制（普通模式骨架开时处理循环的负载）。"""
    result["loop_ms"] = []
    try:
        while not token.cancelled:
            started = time.perf_counter()
            for role, engine in engines.items():
                frame = stream.latest(role)
                if frame is None:
                    continue
                image = apply_rotation(frame.bgr, rotations.get(role, 0))
                pose, hands = engine.infer(
                    image,
                    timestamp_ms=engine.next_timestamp_ms(is_file=False, fps_for_ts=TARGET_FPS),
                )
                engine.draw(image.copy(), pose, hands)
            result["loop_ms"].append((time.perf_counter() - started) * 1000.0)
    except Exception as exc:
        result["error"] = f"骨架推理失败：{exc}"


def start_session(
    setup: Any,
    tasks: TaskGroup,
    cancel: CancelToken,
    progress: Progress,
    done: float,
    *,
    start_timeout_s: float = SESSION_START_S,
) -> dict[str, Any]:
    """启动注入的处理循环，等它开始逐帧处理（最多 ``start_timeout_s``）；返回它的状态（结束后含统计或错误）。"""
    state: dict[str, Any] = {}
    running = threading.Event()

    def run(token: CancelToken) -> None:
        try:
            result = dict(setup.session_load(setup.stream, token, running.set))
            result["error"] = state.get("error") or result.get("error")
            state.update(result)
        except Exception as exc:
            state["error"] = f"处理循环失败：{exc}"
        finally:
            running.set()

    tasks.spawn("session", run, owner="benchmark", close_budget_s=10.0)
    deadline = time.monotonic() + start_timeout_s
    progress("正在按当前设置启动处理循环（加载模型）…", done)
    while not running.wait(0.2):
        cancel.raise_if_cancelled()
        if time.monotonic() >= deadline:
            state.setdefault("error", f"处理循环 {start_timeout_s:g} 秒内没有开始")
            break
    return state
