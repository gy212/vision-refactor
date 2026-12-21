# -*- coding: utf-8 -*-
"""模板预览的纯数据契约、四态精度标题格式化与时间↔帧换算（零线程、零缓存、零 I/O）。

作为 ``template_preview`` 与 ``template_builder`` 的无副作用底层契约，避免纯换算逻辑与后台
顺读会话耦合，同时保持 ``NUDGE_DELTAS`` 作为微调按钮与邻域预取的单一事实来源。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

from core.foundation import CancelToken
from core.media import VideoMeta

NUDGE_DELTAS: tuple[int, ...] = (-5, -1, 1, 5)
PreviewStatus = Literal["preview", "confirming", "exact", "unavailable"]


class PreviewFrame(NamedTuple):
    """单路模板预览帧：前两项保持 (frame_index, bgr) 位置兼容，status 显式声明精度。"""

    frame_index: int
    bgr: Any
    status: PreviewStatus = "preview"

    @property
    def exact(self) -> bool:
        return self.status == "exact"

    @property
    def confirming(self) -> bool:
        return self.status == "confirming"


class ExactFramesIter(Protocol):
    """按路径与升序帧号单趟顺读精确帧的函数契约（``cancel`` 为 keyword-only）。"""

    def __call__(
        self, path: Path, indices: Iterable[int], *, cancel: CancelToken | None = None
    ) -> Iterable[tuple[int, Any]]: ...


def sec_to_frame(t_s: float, fps: float, frame_count: int) -> int:
    """秒数换算到合法闭区间帧号 ``[0, frame_count - 1]``。"""
    if frame_count <= 0:
        return 0
    rate = float(fps) if fps and fps > 0 else 30.0
    idx = int(round(max(0.0, float(t_s)) * rate))
    return max(0, min(idx, int(frame_count) - 1))


def frame_ranges_for_times(
    metas: Mapping[str, VideoMeta],
    start_s: float,
    end_s: float,
) -> dict[str, tuple[int, int]]:
    """按各路实际 fps 把时间区间转为含端点的 ``(start_frame, end_frame)``，保底 ``start < end``。"""
    ranges: dict[str, tuple[int, int]] = {}
    for view, meta in metas.items():
        n = int(meta.frame_count)
        s = sec_to_frame(start_s, meta.fps, n)
        e = sec_to_frame(end_s, meta.fps, n)
        if e <= s and n > 1:
            if s < n - 1:
                e = s + 1
            else:
                s = max(0, e - 1)
        ranges[view] = (s, e)
    return ranges


def min_duration_seconds(metas: Mapping[str, VideoMeta]) -> float:
    """已加载各路视频的公共时长（秒）。"""
    if not metas:
        return 0.0
    return min(float(m.frame_count) / (float(m.fps) or 30.0) for m in metas.values())


def min_step_seconds(metas: Mapping[str, VideoMeta]) -> float:
    """一帧的最小时间间隔（用于滑块保底拉开 start < end）。"""
    if not metas:
        return 1.0 / 30.0
    min_fps = min(float(m.fps) or 30.0 for m in metas.values())
    return 1.0 / max(1.0, min_fps)


def nudge_time(
    current_s: float,
    delta_frames: int,
    fps: float,
    min_s: float,
    max_s: float,
) -> float:
    """按帧步进调整秒数并夹紧到 ``[min_s, max_s]``。"""
    rate = float(fps) if fps and fps > 0 else 30.0
    target = float(current_s) + (float(delta_frames) / rate)
    return max(float(min_s), min(float(max_s), target))


def format_preview_title(frame: PreviewFrame, fps: float) -> str:
    """按预览精度状态生成槽位标题，杜绝给未核实帧直接标注精确帧号。"""
    rate = float(fps) if fps and fps > 0 else 30.0
    t_s = float(frame.frame_index) / rate
    if frame.status == "preview":
        return f"快速预览（约 {t_s:.2f}s，帧号未核对）"
    if frame.status == "confirming":
        return f"快速预览（约 {t_s:.2f}s，正在核对帧 {frame.frame_index}…）"
    if frame.status == "exact":
        return f"帧 {frame.frame_index}（{t_s:.2f}s，已核对）"
    if frame.status == "unavailable":
        return f"帧 {frame.frame_index}（{t_s:.2f}s，无法解码）"
    raise ValueError(f"未知预览帧状态：{frame.status!r}")
