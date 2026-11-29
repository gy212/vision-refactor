# -*- coding: utf-8 -*-
"""帧契约：``is_valid_bgr`` 是帧有效性的唯一判定，``CapturedFrame`` 是采集帧的身份，``capture_clock_ns`` 是采集时钟。

``FrameSet`` 是按角色组织的一组帧。采集时钟用 ``time.perf_counter_ns``：Windows 上 ``time.monotonic`` 是
``GetTickCount64``，分辨率 15.6 ms，约半个 30 fps 帧周期；``perf_counter`` 基于系统范围的 QPC，
采集子进程与主进程取到的值可以直接比较（设计文档 §8.8）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

FrameSet = dict[str, np.ndarray]
NS_PER_S = 1_000_000_000
# 跨 L4（recording / live / services 基准压测）共用的实时采集与录制运行预算（D-27、D-30）。
RECORDING_QUEUE_CAPACITY = 8  # 每路录像队列容量（甲方实测峰值 2 帧）
WRITER_OPEN_TIMEOUT_S = 1.5  # 开录后台打开 writer 超时上限（超限即判开录失败）
PRESENCE_INTERVAL_S = 0.1  # 站位采样间隔（约 10 次/秒）


def capture_clock_ns() -> int:
    """采集时间戳的时钟（纳秒）；预热帧、会话帧与采集子进程都用它。"""
    return time.perf_counter_ns()


def monotonic_of_capture(captured_at_ns: int) -> float:
    """把采集时刻换算到 ``time.monotonic`` 的秒数（工作流与界面用的时钟），误差在 ``monotonic`` 的分辨率以内。"""
    return time.monotonic() - (capture_clock_ns() - captured_at_ns) / NS_PER_S


@dataclass(frozen=True)
class CapturedFrame:
    """一路摄像头采到的一帧。``captured_at_ns`` 是主机取帧完成的时刻（不是曝光时刻），
    ``seq`` 在同一 ``generation``（一次设备打开）内递增；``bgr`` 发布后只读，绘制要用副本。"""

    role: str
    seq: int
    captured_at_ns: int
    bgr: np.ndarray
    generation: int = 0


def is_valid_bgr(frame: Any) -> bool:
    """非空的 ``uint8`` 三通道 BGR 数组才算有效帧。"""
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
    )


__all__ = [
    "CapturedFrame",
    "FrameSet",
    "NS_PER_S",
    "PRESENCE_INTERVAL_S",
    "RECORDING_QUEUE_CAPACITY",
    "WRITER_OPEN_TIMEOUT_S",
    "capture_clock_ns",
    "is_valid_bgr",
    "monotonic_of_capture",
]
