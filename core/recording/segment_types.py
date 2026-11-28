# -*- coding: utf-8 -*-
"""多路录制片段的不可变数据契约：片段元信息、引用、起止快照、错误与回调类型别名。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from core.media.segment_layout import SegmentLayout, segment_id_for_stamp
from core.recording.controller import RecordingSnapshot

RotationOf = Callable[[str], int]
SegmentState = Literal["idle", "recording", "paused", "stopping"]

_BEGIN_MESSAGES = {
    "session_inactive": "录制会话未就绪",
    "not_idle": "已有进行中的录制",
    "stopping": "上一段录制还在结束，请稍后重试",
}


@dataclass(frozen=True)
class SegmentMeta:
    """开始片段时由调用方给出：录制根目录，以及构建处理计划时要用的上下文（recorder 不解读）。"""

    base_dir: Path
    context: Any = None


@dataclass(frozen=True)
class SegmentRef:
    """一个已开始的片段：id、时间戳、视角与路径形状。"""

    stamp: str
    views: tuple[str, ...]
    meta: SegmentMeta

    @property
    def segment_id(self) -> str:
        return segment_id_for_stamp(self.stamp)

    @property
    def layout(self) -> SegmentLayout:
        return SegmentLayout(Path(self.meta.base_dir))

    @property
    def multi(self) -> bool:
        return len(self.views) > 1

    @property
    def directory(self) -> Path | None:
        """多路片段目录；单路片段没有自己的目录。"""
        return self.layout.segment_dir(self.stamp) if self.multi else None

    def target(self, view: str) -> Path:
        """某一路的计划写出路径（编码回退时实际后缀可能不同）。"""
        if self.multi:
            return self.layout.view_path(self.stamp, view)
        return self.layout.single_path(self.stamp)

    @property
    def capture_path(self) -> Path:
        """片段的采集记录 ``capture.json``。"""
        return self.layout.capture_path(self.stamp, multi=self.multi)


@dataclass(frozen=True)
class BeginError:
    """开始片段失败的原因：``session_inactive``、``not_idle`` 或 ``stopping``（上一段还在结束）。"""

    reason: str

    def __bool__(self) -> bool:
        return False

    @property
    def message(self) -> str:
        return _BEGIN_MESSAGES.get(self.reason, self.reason)


@dataclass(frozen=True)
class ViewRecording:
    path: Path | None
    frames: int
    error: str | None


@dataclass(frozen=True)
class FinishedSegment:
    """已结束的片段：每路的实际路径、帧数与写错误。"""

    ref: SegmentRef
    views: Mapping[str, ViewRecording]
    started: bool
    discarded: bool = False

    @property
    def segment_id(self) -> str:
        return self.ref.segment_id

    @property
    def directory(self) -> Path | None:
        return self.ref.directory

    @property
    def multi(self) -> bool:
        return self.ref.multi

    def source(self, view: str) -> Path:
        """该路的录像文件；没有实际写出时取计划路径。"""
        return self.views[view].path or self.ref.target(view)

    @property
    def errors(self) -> dict[str, str]:
        return {view: rec.error for view, rec in self.views.items() if rec.error}

    @property
    def has_activity(self) -> bool:
        return bool(
            self.started or any(r.path or r.frames > 0 or r.error for r in self.views.values())
        )


StartConfirm = Callable[[SegmentRef, "str | None"], None]  # (片段, None 或开录失败原因)
FinishedCallback = Callable[[FinishedSegment], None]


@dataclass(frozen=True)
class RecorderSnapshot:
    state: SegmentState
    session_active: bool
    segment: SegmentRef | None
    views: Mapping[str, RecordingSnapshot] = field(default_factory=dict)

    @property
    def errors(self) -> dict[str, str]:
        return {view: snap.last_error for view, snap in self.views.items() if snap.last_error}
