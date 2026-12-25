# -*- coding: utf-8 -*-
"""摄像头租约句柄 ``CameraLease`` 与池侧租约接管/归还/回池协议 ``LeaseClaimMixin``。

作为 :class:`~core.media.camera.pool.CameraPool` 的混入基类使用：负责原子停下预热 reader、
移交独占 ``CameraLease``、释放失败隔离以及会话正常结束时把设备交回池继续预热（V-1）。
"""

from __future__ import annotations

import threading
from typing import Any
from collections.abc import Mapping

from core.media.camera.slot import WarmupSlot
from core.media.camera.spec import (
    CameraWarmupError,
    CameraWarmupStopped,
    CameraWarmupTimeout,
    CaptureSpec,
)


class CameraLease:
    """会话独占的已就绪采集；release() 成功前设备保持占用，失败可再次调用重试。"""

    def __init__(self, pool: Any, slot: WarmupSlot, capture: Any) -> None:
        self._pool = pool
        self._slot = slot
        self._capture = capture

    @property
    def spec(self) -> CaptureSpec:
        return self._slot.spec

    @property
    def capture(self) -> Any:
        return self._capture

    def read(self):
        return self._capture.read()

    def get(self, prop):
        return self._capture.get(prop)

    def isOpened(self) -> bool:
        is_opened = getattr(self._capture, "isOpened", None)
        return bool(is_opened()) if callable(is_opened) else True

    def __getattr__(self, name: str):
        return getattr(self._capture, name)

    def release(self) -> None:
        self._pool.return_lease(self._slot, self._capture)

    def restore(self) -> bool:
        """会话正常结束：把仍打开的设备交回池继续预热（V-1）；池不接收时返回 False，调用方改为 release()。"""
        return self._pool.restore_lease(self._slot, self._capture)


class LeaseClaimMixin:
    """租约接管、归还、回池与中止回滚协议（由 ``CameraPool`` 混入）。"""

    def _claim(
        self,
        wants: Mapping[str, CaptureSpec | int],
        timeout: float,
        generations: tuple[int, ...] | None,
        stop_event: threading.Event | None,
    ) -> tuple[CameraLease, ...]:
        timeout = self._validate_timeout(timeout)
        if stop_event is not None and not hasattr(stop_event, "is_set"):
            raise TypeError("stop_event must provide is_set()")
        if stop_event is not None and stop_event.is_set():
            raise CameraWarmupStopped("camera warmup was stopped")
        deadline = self._clock() + timeout
        claim_token = object()

        with self._condition:
            expected = self._matching(wants)
            if expected is None:
                raise CameraWarmupError("camera warmup pair is not ready for claim")
            if (
                generations is not None
                and tuple(slot.generation for slot in expected) != generations
            ):
                raise CameraWarmupError("camera warmup pair generation changed before claim")
            if stop_event is not None and stop_event.is_set():
                raise CameraWarmupStopped("camera warmup was stopped")
            if any(slot.claimed for slot in expected):
                raise CameraWarmupError("camera warmup pair is already being claimed")
            claim_error = None
            retired_on_error: list[WarmupSlot] = []
            if not all(self._ready_for_claim(slot) for slot in expected):
                claim_error = CameraWarmupError("camera warmup pair is not transferable")
                retired_on_error = self._detach_matching_locked(expected, expected_claim_token=None)
            else:
                for slot in expected:
                    slot.claim_token = claim_token
                    slot.stop_event.set()
                self._condition.notify_all()

        if claim_error is not None:
            for slot in retired_on_error:
                self._detach_slot(slot)
            raise claim_error

        try:
            for slot in expected:
                thread = slot.thread
                while thread is not None and thread.is_alive():
                    if stop_event is not None and stop_event.is_set():
                        raise CameraWarmupStopped("camera warmup was stopped")
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        raise CameraWarmupTimeout("timed out stopping camera readers")
                    thread.join(min(remaining, self._stop_poll_interval))

            with self._condition:
                if stop_event is not None and stop_event.is_set():
                    raise CameraWarmupStopped("camera warmup was stopped")
                if (
                    self._closed
                    or not all(self._slot_is_current(slot) for slot in expected)
                    or not all(self._completed_claim(slot, claim_token) for slot in expected)
                ):
                    raise CameraWarmupError("camera warmup pair changed while being claimed")
                leases = []
                for slot in expected:
                    cap = slot.cap
                    self._detach_active_slot_locked(
                        slot, leased=True, expected_claim_token=claim_token
                    )
                    leases.append(CameraLease(self, slot, cap))
                self._condition.notify_all()
        except BaseException:
            self._exit_matching_slots(expected, expected_claim_token=claim_token)
            raise
        for slot in expected:
            self._emit("lease", slot)
        return tuple(leases)

    def return_lease(self, slot: WarmupSlot, cap: Any) -> None:
        released, error = self._release_once(slot, cap, from_lease=True)
        if not released:
            raise CameraWarmupError(
                f"摄像头 {slot.index} 释放失败，已隔离；重新开始时会再次尝试释放"
            ) from error

    def restore_lease(self, old: WarmupSlot, cap: Any) -> bool:
        """租约转回预热 reader：只在池未关闭、该角色没有新的预热声明、设备无其他占用时接收。"""
        slot = self._restore_lease_slot(old, cap)
        if slot is None:
            return False
        self._emit("restore", slot)
        return True

    @staticmethod
    def _ready_for_claim(slot: WarmupSlot) -> bool:
        return (
            slot.error is None
            and slot.cap is not None
            and slot.latest is not None
            and slot.thread is not None
            and slot.thread.is_alive()
            and not slot.stop_event.is_set()
            and not slot.claimed
        )

    @staticmethod
    def _completed_claim(slot: WarmupSlot, claim_token: object) -> bool:
        return (
            slot.error is None
            and slot.cap is not None
            and slot.latest is not None
            and slot.thread is not None
            and not slot.thread.is_alive()
            and slot.claim_token is claim_token
        )


__all__ = ["CameraLease", "LeaseClaimMixin"]
