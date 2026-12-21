# -*- coding: utf-8 -*-
"""Tk 输入源状态与唯一设备请求纯转换（``InputSourceState``、``InputRequest``、``device_to_capture_spec``）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from core.foundation import normalize_camera_device_id
from core.media import PRIMARY, SECONDARY, CameraDevice, CaptureSpec, make_label


class InputSourceState:
    """输入源状态模型：camera / video / none 三态互斥。

    需求 3.3、3.4。不变式：
    - kind == "camera" ⇒ value.isdigit()
    - kind == "video"  ⇒ 按 kind == "video" 区分（允许纯数字文件名，如 "0"）
    - kind == "none"   ⇒ value == ""
    任一时刻至多存在一个生效输入源。
    """

    __slots__ = ("kind", "value")

    def __init__(self) -> None:
        self.kind: str = "none"
        self.value: str = ""

    def select_camera(self, index: int) -> None:
        """选择摄像头编号，清除任何视频残留。需求 3.3。"""
        self.kind = "camera"
        self.value = str(int(index))

    def select_video(self, path: str) -> None:
        """选择视频文件路径，清除摄像头选中语义。需求 3.4。"""
        self.kind = "video"
        self.value = path

    def clear(self) -> None:
        """清除输入源（无生效源）。"""
        self.kind = "none"
        self.value = ""

    def hint_text(self) -> str:
        """当前输入源的指示文本。需求 3.5。"""
        if self.kind == "camera":
            return f"当前输入源：摄像头 {self.value}"
        if self.kind == "video":
            return f"当前输入源：视频文件 {self.value}"
        return "当前输入源：未选择"


def same_camera_device(first: CameraDevice, second: CameraDevice) -> bool:
    """判断两条枚举设备是否指向同一路摄像头（同编号，或规范化后的非空硬件标识相同）。"""
    if int(first.index) == int(second.index):
        return True
    a, b = normalize_camera_device_id(first.device_id), normalize_camera_device_id(second.device_id)
    return a is not None and a == b


def device_for_index(entries: Sequence[CameraDevice], index: int) -> CameraDevice:
    """按枚举编号取完整 ``CameraDevice``；未命中时回退为仅含编号与默认标签的设备。"""
    idx = int(index)
    return next((e for e in entries if int(e.index) == idx), CameraDevice(make_label(idx), idx))


def device_to_capture_spec(
    device: CameraDevice,
    *,
    size: tuple[int, int],
    policy: Literal["prefer", "require"] = "prefer",
) -> CaptureSpec:
    """Tk 侧唯一的「选定设备 → ``CaptureSpec``」纯转换入口。"""
    width, height = size
    raw_name = device.name.strip() if isinstance(device.name, str) else ""
    return CaptureSpec(
        int(device.index),
        int(width),
        int(height),
        expected_name=raw_name or None,
        policy=policy,
        device_id=device.device_id,
    )


@dataclass(frozen=True)
class InputRequest:
    """冻结的输入源请求：预热、正式会话与诊断共享同一份设备或视频语义。"""

    kind: Literal["camera", "video"]
    primary_device: CameraDevice | None = None
    secondary_device: CameraDevice | None = None
    video_path: Path | None = None

    def __post_init__(self) -> None:
        if self.kind == "camera":
            if self.primary_device is None or self.video_path is not None:
                raise ValueError("摄像头输入请求必须包含主摄像头且不能包含视频路径")
            if self.secondary_device is not None and same_camera_device(
                self.primary_device, self.secondary_device
            ):
                raise ValueError("两个摄像头不能选同一个")
        elif self.kind == "video":
            if self.primary_device is not None or self.secondary_device is not None:
                raise ValueError("视频输入请求不能包含摄像头设备")
            path = self.video_path
            if not isinstance(path, Path) or not str(path).strip() or path == Path("."):
                raise ValueError("视频路径不能为空")
        else:
            raise ValueError(f"非法输入源类型：{self.kind!r}")

    @classmethod
    def camera(cls, primary: CameraDevice, secondary: CameraDevice | None = None) -> InputRequest:
        return cls(kind="camera", primary_device=primary, secondary_device=secondary)

    @classmethod
    def video(cls, path: str | Path) -> InputRequest:
        if isinstance(path, str) and not path.strip():
            raise ValueError("视频路径不能为空")
        return cls(kind="video", video_path=path if isinstance(path, Path) else Path(path))

    @property
    def is_file(self) -> bool:
        return self.kind == "video"

    @property
    def dual(self) -> bool:
        return self.kind == "camera" and self.secondary_device is not None

    @property
    def primary_ref(self) -> str:
        if self.video_path is not None:
            return str(self.video_path)
        assert self.primary_device is not None
        return str(int(self.primary_device.index))

    @property
    def secondary_ref(self) -> str | None:
        return None if self.secondary_device is None else str(int(self.secondary_device.index))

    def capture_specs(
        self,
        *,
        size: tuple[int, int],
        policy: Literal["prefer", "require"] = "prefer",
    ) -> dict[str, CaptureSpec]:
        if self.is_file:
            return {}
        assert self.primary_device is not None
        specs = {PRIMARY: device_to_capture_spec(self.primary_device, size=size, policy=policy)}
        if self.secondary_device is not None:
            specs[SECONDARY] = device_to_capture_spec(
                self.secondary_device, size=size, policy=policy
            )
        return specs


def resolve_input_request(
    source: InputSourceState,
    entries: Sequence[CameraDevice],
    *,
    secondary_label: str = "",
    on_conflict: Literal["skip", "raise"] = "raise",
) -> InputRequest | None:
    """按 ``InputSourceState.kind`` 与枚举快照解析唯一 ``InputRequest``（绝不对视频调用 ``isdigit``）。"""
    raw = source.value.strip()
    if source.kind == "none" or not raw:
        return None
    if source.kind == "video":
        return InputRequest.video(raw)
    if source.kind != "camera" or not (raw.isascii() and raw.isdigit()):
        return None
    primary = device_for_index(entries, int(raw))
    sec_label = secondary_label.strip()
    secondary = (
        next((entry for entry in entries if entry.label == sec_label), None) if sec_label else None
    )
    if secondary is not None and same_camera_device(primary, secondary):
        if on_conflict == "raise":
            raise ValueError("两个摄像头不能选同一个")
        secondary = None
    return InputRequest.camera(primary, secondary)
