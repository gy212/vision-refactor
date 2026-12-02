# -*- coding: utf-8 -*-
"""站位判定：髋中点是否在 ROI 内、去抖闸门 ``PresenceGate``，以及考试与练习共用的到位/离场录制周期。

``PresenceGate`` 只消费布尔 present 序列，输出进场稳定 / 空场稳定事件；``PresenceRecordingCycle``
在它上面维护"等待进入 → 录制中 → 结束"的阶段（设计文档 §8.6）。强制结束不经过闸门。P7 从
``core/presence_gate.py`` 迁入。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Literal


CyclePhase = Literal["idle", "wait_enter", "recording"]
PresenceEventKind = Literal["enter_stable", "empty_stable"]


@dataclass(frozen=True)
class PresenceEvent:
    kind: PresenceEventKind
    at: float


@dataclass
class PresenceGateConfig:
    enter_stable_s: float = 0.8
    empty_hold_s: float = 2.0
    min_record_s: float = 3.0
    presence_vis_thr: float = 0.3  # 上层用于判 present，本闸门不直接用


class PresenceGate:
    """wait_enter / recording 两阶段使用方式由调用方选择 mode。"""

    def __init__(self, config: PresenceGateConfig | None = None) -> None:
        self.config = config or PresenceGateConfig()
        self.reset()

    def reset(self) -> None:
        self._present_since: float | None = None
        self._empty_since: float | None = None
        self._record_started_at: float | None = None
        self._enter_fired = False
        self._empty_fired = False

    def begin_wait_enter(self) -> None:
        self._present_since = None
        self._empty_since = None
        self._enter_fired = False
        self._empty_fired = False
        self._record_started_at = None

    def begin_recording(self, now: float) -> None:
        self._present_since = None
        self._empty_since = None
        self._enter_fired = True  # 已进场
        self._empty_fired = False
        self._record_started_at = float(now)

    def update(
        self,
        present: bool,
        now: float,
        *,
        mode: Literal["wait_enter", "recording"],
        still: bool = True,
    ) -> list[PresenceEvent]:
        now = float(now)
        events: list[PresenceEvent] = []
        cfg = self.config

        if mode == "wait_enter":
            if present and still:
                if self._present_since is None:
                    self._present_since = now
                elif not self._enter_fired and (now - self._present_since) >= cfg.enter_stable_s:
                    self._enter_fired = True
                    events.append(PresenceEvent("enter_stable", now))
            else:
                self._present_since = None
            return events

        # recording：录制期间允许大幅动作，只判是否在场，不要求静止
        if self._record_started_at is None:
            self._record_started_at = now

        if present:
            self._empty_since = None
            return events

        # absent
        if self._empty_since is None:
            self._empty_since = now
        elapsed_empty = now - self._empty_since
        elapsed_record = now - self._record_started_at
        if (
            not self._empty_fired
            and elapsed_empty >= cfg.empty_hold_s
            and elapsed_record >= cfg.min_record_s
        ):
            self._empty_fired = True
            events.append(PresenceEvent("empty_stable", now))
        return events


class PresenceRecordingCycle:
    """一次到位录制的纯状态机：等待进入 → 站稳 ``enter_stable_s`` 开录 → 连续离开 ``empty_hold_s`` 结束。

    最短录制时长 ``min_record_s`` 只挡离场结束（考试与练习默认均 3 s）；强制结束由拥有者调用 ``disarm``，
    不受它约束。``enter_stable`` 发出后停在 wait_enter，直到拥有者确认开录（``recording_started``）
    或重新武装；``empty_stable`` 发出后回到 idle。样本时刻是源帧的采集时刻（D-30）：``ignore_before``
    丢弃武装前采到的旧样本，开录后同样丢弃采集于开录之前的样本。
    """

    def __init__(self, config: PresenceGateConfig | None = None) -> None:
        self.gate = PresenceGate(config)
        self.phase: CyclePhase = "idle"
        self._ignore_before: float | None = None

    @property
    def config(self) -> PresenceGateConfig:
        return self.gate.config

    def arm_enter(self, *, ignore_before: float | None = None) -> None:
        """开始（或重新开始）等待进入。"""
        self.phase = "wait_enter"
        self._ignore_before = ignore_before
        self.gate.begin_wait_enter()

    def recording_started(self, now: float) -> None:
        """拥有者已开录：从 ``now`` 起计最短录制时长并等待离场；采集于 ``now`` 之前的样本不再计入。"""
        self.phase = "recording"
        self._ignore_before = now
        self.gate.begin_recording(now)

    def disarm(self) -> None:
        """停止检测（结束、跳过、暂停、中止与强制结束都走这里）。"""
        self.phase = "idle"
        self._ignore_before = None

    def update(self, present: bool, now: float, *, still: bool = True) -> list[PresenceEvent]:
        if self.phase == "idle":
            return []
        if self._ignore_before is not None and now < self._ignore_before:
            return []
        events = self.gate.update(present, now, mode=self.phase, still=still)
        if any(ev.kind == "empty_stable" for ev in events):
            self.phase = "idle"
        return events


def _extract_landmark(landmarks: Any, idx: int) -> tuple[float, float, float] | None:
    """读取单个 MediaPipe 对象或数组关键点的 ``(x, y, vis)``。"""
    try:
        if hasattr(landmarks, "__getitem__") and not hasattr(landmarks[0], "x"):
            pt = landmarks[idx]
            if len(pt) >= 4:
                return float(pt[0]), float(pt[1]), float(pt[3])
            return float(pt[0]), float(pt[1]), 1.0
        lm = landmarks[idx]
        vis = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)))
        return float(lm.x), float(lm.y), vis
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        return None


def hip_midpoint_in_roi(
    landmarks: Any,
    roi: tuple[float, float, float, float],
    *,
    left_hip_idx: int = 23,
    right_hip_idx: int = 24,
    vis_thr: float = 0.3,
) -> bool:
    """从 MediaPipe 风格 landmark 列表判定髋部是否在归一化 ROI 内。

    双髋均可见时取髋中点；侧身或踢腿致远侧单髋暂时遮挡时退化为可见单髋坐标，
    避免动作过程中误判离场停录；双髋均不可见则返回 False。
    """
    if landmarks is None:
        return False
    x0, y0, x1, y1 = roi
    if x1 <= x0 or y1 <= y0:
        return False

    left = _extract_landmark(landmarks, left_hip_idx)
    right = _extract_landmark(landmarks, right_hip_idx)
    left_ok = left is not None and left[2] >= vis_thr
    right_ok = right is not None and right[2] >= vis_thr
    if left_ok and right_ok:
        assert left is not None and right is not None
        mx = 0.5 * (left[0] + right[0])
        my = 0.5 * (left[1] + right[1])
    elif left_ok and left is not None:
        mx, my = left[0], left[1]
    elif right_ok and right is not None:
        mx, my = right[0], right[1]
    else:
        return False
    return x0 <= mx <= x1 and y0 <= my <= y1


_STILLNESS_HIPS = (23, 24)
_STILLNESS_SHOULDERS = (11, 12)
_STILLNESS_LEGS = (25, 26, 27, 28)
_STILLNESS_JOINTS = (*_STILLNESS_SHOULDERS, *_STILLNESS_HIPS, *_STILLNESS_LEGS)


class PresenceStillnessProbe:
    """实时站位与静止度探针：返回 ``(present, still)``，进场等稳期间拒绝走动/跨步穿框触发开录。"""

    def __init__(
        self,
        *,
        vis_thr: float = 0.3,
        window_samples: int = 4,
        hip_step_ratio: float = 0.08,
        shoulder_step_ratio: float = 0.10,
        leg_step_ratio: float = 0.12,
        hip_span_ratio: float = 0.14,
        leg_span_ratio: float = 0.18,
    ) -> None:
        self._vis_thr = float(vis_thr)
        self._hip_step_ratio = float(hip_step_ratio)
        self._shoulder_step_ratio = float(shoulder_step_ratio)
        self._leg_step_ratio = float(leg_step_ratio)
        self._hip_span_ratio = float(hip_span_ratio)
        self._leg_span_ratio = float(leg_span_ratio)
        self._history: deque[dict[int, tuple[float, float]]] = deque(maxlen=max(2, window_samples))

    def reset(self) -> None:
        """清空历史采样，避免跨学生或重新武装时残留旧姿态位移。"""
        self._history.clear()

    def _snapshot(self, landmarks: Any) -> dict[int, tuple[float, float]]:
        pts: dict[int, tuple[float, float]] = {}
        for idx in _STILLNESS_JOINTS:
            pt = _extract_landmark(landmarks, idx)
            if (
                pt is not None
                and pt[2] >= self._vis_thr
                and math.isfinite(pt[0])
                and math.isfinite(pt[1])
            ):
                pts[idx] = (pt[0], pt[1])
        return pts

    @staticmethod
    def _torso_scale(pts: dict[int, tuple[float, float]]) -> float:
        lengths = [
            math.hypot(pts[sh][0] - pts[hip][0], pts[sh][1] - pts[hip][1])
            for sh, hip in ((11, 23), (12, 24))
            if sh in pts and hip in pts
        ]
        if not lengths:
            return 0.25
        return max(0.05, sum(lengths) / len(lengths))

    @staticmethod
    def _within_limit(
        cur: dict[int, tuple[float, float]],
        ref: dict[int, tuple[float, float]],
        joints: tuple[int, ...],
        limit: float,
    ) -> bool:
        for idx in joints:
            if idx in cur and idx in ref:
                if math.hypot(cur[idx][0] - ref[idx][0], cur[idx][1] - ref[idx][1]) > limit:
                    return False
        return True

    def __call__(self, landmarks: Any, roi: tuple[float, float, float, float]) -> tuple[bool, bool]:
        present = hip_midpoint_in_roi(landmarks, roi, vis_thr=self._vis_thr)
        if not present:
            self.reset()
            return False, False
        cur = self._snapshot(landmarks)
        if not self._history:
            self._history.append(cur)
            return True, True
        torso = self._torso_scale(cur)
        prev = self._history[-1]
        still = (
            self._within_limit(cur, prev, _STILLNESS_HIPS, self._hip_step_ratio * torso)
            and self._within_limit(
                cur, prev, _STILLNESS_SHOULDERS, self._shoulder_step_ratio * torso
            )
            and self._within_limit(cur, prev, _STILLNESS_LEGS, self._leg_step_ratio * torso)
        )
        if still:
            for older in self._history:
                if not (
                    self._within_limit(cur, older, _STILLNESS_HIPS, self._hip_span_ratio * torso)
                    and self._within_limit(
                        cur, older, _STILLNESS_LEGS, self._leg_span_ratio * torso
                    )
                ):
                    still = False
                    break
        if not still:
            # 停步后立即以当前静止帧重新起算，不被先前进框走动帧拖延。
            self._history.clear()
        self._history.append(cur)
        return True, still
