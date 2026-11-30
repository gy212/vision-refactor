# -*- coding: utf-8 -*-
"""实时会话的纯配置与站位端口：界面状态快照、会话配置组装、线程数与旋转计算、工作流站位检测端口。

本模块不依赖 ``tkinter``，供桌面会话控制器、视图默认项、工作流宿主与无头单元测试直接复用。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from core.live import LiveControls, SessionConfig, camera_session, video_session
from core.media import PRIMARY, SECONDARY, CaptureSpec
from core.workflows import NORMAL

ROTATIONS = (0, 90, 180, 270)


def clamp_workers(n: int) -> int:
    """将离线线程数钳制到闭区间 [1, os.cpu_count()]；无法确定核心数时上界回退为 1。"""
    cpu = os.cpu_count()
    upper = cpu if cpu and cpu >= 1 else 1
    try:
        value = int(n)
    except (TypeError, ValueError):
        value = 1
    return min(max(value, 1), upper)


def default_workers() -> int:
    """主预览默认并行 worker 数：留 2 个核给 UI/采集/系统，上限 8（6 worker 已达 ~57fps，再多只换来内存占用）。"""
    cpu = os.cpu_count() or 4
    return max(2, min(8, cpu - 2))


def next_rotation_cw(degrees: int) -> int:
    """顺时针旋转 90°（0→90→180→270→0）；非法值按 0 处理。"""
    return ((degrees if degrees in ROTATIONS else 0) + 90) % 360


@dataclass(frozen=True)
class UiState:
    """开始时冻结的界面设置；模式要求经 ``ModeManager.session_settings`` 叠加在它上面。"""

    source: str
    pose_variant: str
    workers: int
    enable_hands: bool
    source2: str | None = None
    online_match_enabled: bool = True
    rotate: int = 0
    rotate2: int = 0
    record_skeleton: bool = False
    auto_compare: bool = True  # 双摄录制结束后是否自动比对；False 为仅录制
    capture_size: tuple[int, int] = NORMAL.requirements.fmt.size
    capture_policy: str = NORMAL.requirements.fmt.policy  # 驱动给不出请求尺寸时的处理（D-6、D-17）
    camera_names: tuple[tuple[int, str], ...] = ()  # 按编号记下的设备名（V-3）


def session_spec(state: UiState, source: str) -> CaptureSpec:
    width, height = state.capture_size
    return CaptureSpec(
        int(source),
        int(width),
        int(height),
        expected_name=dict(state.camera_names).get(int(source)),
        policy=state.capture_policy,
    )


def session_config(state: UiState) -> SessionConfig:
    """把冻结的界面状态换成会话配置；四种循环的差异由设计文档 §8.2 的表决定。"""
    if not state.source.isdigit():
        return video_session(
            state.source,
            pose_variant=state.pose_variant,
            enable_hands=state.enable_hands,
            workers=state.workers,
        )
    cameras = {PRIMARY: session_spec(state, state.source)}
    if state.source2:
        cameras[SECONDARY] = session_spec(state, state.source2)
    return camera_session(
        cameras,
        pose_variant=state.pose_variant,
        enable_hands=state.enable_hands,
        workers=state.workers,
        skeleton=bool(state.record_skeleton),
        online_match=bool(state.online_match_enabled),
    )


class OccupancyPort:
    """工作流的站位检测端口（``OccupancyControl``）：按所有者武装会话内的站位检测。"""

    def __init__(self, controls: LiveControls, owner: str) -> None:
        self._controls = controls
        self._owner = owner

    def arm(self, armed: bool) -> None:
        self._controls.arm_occupancy(self._owner, bool(armed))

    def set_roi(self, roi) -> None:
        self._controls.set_roi(roi)
