# -*- coding: utf-8 -*-
"""摄像头采集的请求与结果定义：角色名、请求时冻结的 ``CaptureSpec``和池的错误类型；采集帧的身份是 ``media.frames.CapturedFrame``。"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Final, Literal

from core.foundation import normalize_camera_device_id

PRIMARY: Final = "primary"
SECONDARY: Final = "secondary"
ROLES: Final = (PRIMARY, SECONDARY)
DEFAULT_CAPTURE_SIZE: Final = (1920, 1080)  # D-17：与各模式的采集格式一致
CapturePolicy = Literal["prefer", "require"]
CAPTURE_POLICIES: Final = ("prefer", "require")


class CameraWarmupError(RuntimeError):
    """Base error raised by the camera pool."""


class CameraWarmupTimeout(CameraWarmupError, TimeoutError):
    """The requested cameras did not become ready before their deadline."""


class CameraWarmupStopped(CameraWarmupError):
    """The caller cancelled a wait through its stop event."""


@dataclass(frozen=True)
class CaptureSpec:
    """一次打开请求的完整采集配置；请求时冻结，打开过程中不再读取模式标志。

    ``expected_name``：打开时在采集进程内复核设备名，不符即失败并提示刷新（V-3）。
    ``policy``：驱动给不出请求尺寸时，``prefer`` 接受实际尺寸，``require`` 直接失败（D-6）。
    """

    index: int
    width: int = DEFAULT_CAPTURE_SIZE[0]
    height: int = DEFAULT_CAPTURE_SIZE[1]
    expected_name: str | None = None
    policy: CapturePolicy = "prefer"
    device_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("index", "width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"camera {name} must be an integer")
        if self.index < 0:
            raise ValueError("camera index must be a non-negative integer")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera size must be positive")
        if self.policy not in CAPTURE_POLICIES:
            raise ValueError(f"camera policy must be one of {CAPTURE_POLICIES!r}")
        if self.expected_name is not None and not isinstance(self.expected_name, str):
            raise ValueError("camera expected_name must be a string")
        if self.device_id is not None:
            if not isinstance(self.device_id, str):
                raise ValueError("camera device_id must be a string")
            object.__setattr__(self, "device_id", normalize_camera_device_id(self.device_id))

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


__all__ = [
    "CAPTURE_POLICIES",
    "CameraWarmupError",
    "CameraWarmupStopped",
    "CameraWarmupTimeout",
    "CapturePolicy",
    "CaptureSpec",
    "DEFAULT_CAPTURE_SIZE",
    "PRIMARY",
    "ROLES",
    "SECONDARY",
]
