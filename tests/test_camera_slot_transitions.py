# -*- coding: utf-8 -*-
"""摄像头槽位受锁状态转换、并发接管与单次回收的确定性回归测试。

仅通过 ``core.media.camera`` 公共 API 与可控假设备验证 T1-T7 等价类与竞态边界，
全程使用 ``Event`` / ``Barrier`` 钉死交错点并确保无后台线程残留。
"""

from __future__ import annotations

import sys
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.media.camera import (  # noqa: E402
    PRIMARY,
    SECONDARY,
    CameraPool,
    CameraWarmupError,
    CameraWarmupStopped,
)

_TIMEOUT_S = 2.0


def _frame(value: int) -> np.ndarray:
    return np.full((2, 3, 3), value, dtype=np.uint8)


def _value(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0])


class GateCapture:
    """支持按读帧序号门控、慢释放门控与读取/释放故障注入的可控假设备。"""

    def __init__(
        self,
        *initial_values: int,
        hold_at_read: int | None = None,
        gate_release: bool = False,
        fail_release_times: int = 0,
    ) -> None:
        self._cond = threading.Condition()
        self._frames: deque[np.ndarray] = deque(_frame(v) for v in initial_values)
        self._last_frame: np.ndarray | None = None
        self._hold_at_read = hold_at_read
        self._read_allowed = hold_at_read is None
        self._release_allowed = not gate_release
        self._fail_release_remaining = fail_release_times
        self._released = False
        self._interrupted = False
        self._read_error: BaseException | None = None
        self.read_count = 0
        self.release_attempts = 0
        self.release_calls = 0
        self.interrupt_calls = 0
        self.read_entered = threading.Event()
        self.release_entered = threading.Event()
        self._pending_commit: int | None = None
        self._committed_values: set[int] = set()
        self._commit_waiters: list[tuple[int, threading.Event]] = []

    def isOpened(self) -> bool:
        with self._cond:
            return not self._released

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._cond:
            if self._pending_commit is not None:
                val = self._pending_commit
                self._pending_commit = None
                self._committed_values.add(val)
                keep = []
                for target, ev in self._commit_waiters:
                    (ev.set() if target == val else keep.append((target, ev)))
                self._commit_waiters = keep
            self.read_count += 1
            unblocked = False
            if self._hold_at_read is not None and self.read_count >= self._hold_at_read:
                if not self._read_allowed:
                    self.read_entered.set()
                    while (
                        not self._read_allowed
                        and not self._interrupted
                        and not self._released
                        and self._read_error is None
                    ):
                        self._cond.wait()
                    unblocked = True
            if (
                not unblocked
                and not self._frames
                and self._read_error is None
                and not self._interrupted
                and not self._released
            ):
                # 短等待后重放末帧，模拟持续出帧以响应 stop_event（兼容 restore 换新 slot）。
                self._cond.wait(0.005 if self._last_frame is not None else None)
            if self._read_error is not None:
                raise self._read_error
            if self._interrupted or self._released:
                return False, None
            if self._frames:
                frame = self._frames.popleft()
                self._last_frame = frame
                self._pending_commit = _value(frame)
                return True, frame
            if self._last_frame is not None:
                return True, self._last_frame
            return False, None

    def allow_read(self) -> None:
        with self._cond:
            self._read_allowed = True
            self._cond.notify_all()

    def allow_release(self) -> None:
        with self._cond:
            self._release_allowed = True
            self._cond.notify_all()

    def push(self, value: int) -> None:
        with self._cond:
            self._frames.append(_frame(value))
            self._cond.notify_all()

    def wait_frame_committed(self, value: int, timeout: float = _TIMEOUT_S) -> bool:
        ev = threading.Event()
        with self._cond:
            if value in self._committed_values:
                return True
            self._commit_waiters.append((value, ev))
        return ev.wait(timeout)

    def fail_read(self, exc: BaseException) -> None:
        with self._cond:
            self._read_error = exc
            self._cond.notify_all()

    def interrupt(self) -> None:
        with self._cond:
            self.interrupt_calls += 1
            self._interrupted = True
            self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self.release_attempts += 1
            self.release_entered.set()
            while not self._release_allowed:
                self._cond.wait()
            if self._fail_release_remaining > 0:
                self._fail_release_remaining -= 1
                raise RuntimeError("injected release failure")
            self.release_calls += 1
            self._released = True
            self._cond.notify_all()


class EventLog:
    """线程安全的事件记录器，支持按谓词事件等待而不使用 sleep 轮询。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self._waiters: list[tuple[Callable[[dict[str, Any]], bool], threading.Event]] = []

    def __call__(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(payload)
            keep = []
            for pred, ev in self._waiters:
                (ev.set() if pred(payload) else keep.append((pred, ev)))
            self._waiters = keep

    def wait_for(self, pred: Callable[[dict[str, Any]], bool], timeout: float = _TIMEOUT_S) -> bool:
        ev = threading.Event()
        with self._lock:
            if any(pred(item) for item in self.events):
                return True
            self._waiters.append((pred, ev))
        return ev.wait(timeout)

    def of(self, event_name: str, *, index: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [
                e
                for e in self.events
                if e.get("event") == event_name and (index is None or e.get("index") == index)
            ]


def _run_in_thread(fn: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    return thread, box


def _assert_released_once(
    pool: CameraPool, events: EventLog, cap: GateCapture, index: int, *, attempts: int = 1
) -> None:
    assert (cap.release_attempts, cap.release_calls) == (attempts, 1)
    assert events.wait_for(
        lambda e: e.get("event") == "released" and e.get("index") == index,
        timeout=_TIMEOUT_S,
    )
    assert len(events.of("released", index=index)) == 1
    assert not pool.device_busy(index)


def _assert_not_released(pool: CameraPool, cap: GateCapture, index: int) -> None:
    assert (cap.release_attempts, cap.release_calls) == (0, 0)
    assert pool.device_busy(index)


def _wait_role_threads_exit(prefix: str, timeout: float = _TIMEOUT_S) -> None:
    for thread in list(threading.enumerate()):
        if thread.name.startswith(prefix) and thread.is_alive():
            thread.join(timeout=timeout)
            assert not thread.is_alive(), f"thread did not exit: {thread.name}"


def _cleanup_pool(pool: CameraPool, *captures: GateCapture) -> None:
    for cap in captures:
        cap.allow_release()
        cap.allow_read()
    pool.close()
    assert pool.wait_released(_TIMEOUT_S)
    leaked = []
    for thread in list(threading.enumerate()):
        if thread.name.startswith("camera-warmup-") and thread.is_alive():
            thread.join(timeout=1.0)
            if thread.is_alive():
                leaked.append(thread.name)
    assert leaked == [], f"leaked warmup threads: {leaked}"


# ---- T1: 设备切换后旧代次晚到 ----


def test_stale_open_finishing_after_switch_releases_only_old_capture() -> None:
    events = EventLog()
    old_cap, new_cap = GateCapture(10), GateCapture(20)
    old_open_entered, allow_old_open = threading.Event(), threading.Event()

    def factory(index: int) -> GateCapture:
        if index == 0:
            old_open_entered.set()
            assert allow_old_open.wait(_TIMEOUT_S)
            return old_cap
        return new_cap

    pool = CameraPool(factory, log=events)
    try:
        pool.warm(PRIMARY, 0)
        assert old_open_entered.wait(_TIMEOUT_S)
        pool.warm(PRIMARY, 2)
        assert events.wait_for(lambda e: e["event"] == "ready" and e["index"] == 2)

        allow_old_open.set()
        assert events.wait_for(lambda e: e["event"] == "released" and e["index"] == 0)
        assert pool.wait_released(_TIMEOUT_S)
        _assert_released_once(pool, events, old_cap, 0)
        _assert_not_released(pool, new_cap, 2)

        first = pool.snapshot_one(2)
        assert first is not None and _value(first.bgr) == 20
        new_cap.push(21)
        assert new_cap.wait_frame_committed(21)
        second = pool.snapshot_one(2, after=first.seq)
        assert second is not None and _value(second.bgr) == 21
    finally:
        allow_old_open.set()
        _cleanup_pool(pool, old_cap, new_cap)


@pytest.mark.parametrize("op", ["cancel", "claim"])
def test_stale_generation_call_does_not_affect_new_slot(op: str) -> None:
    events = EventLog()
    cap0, cap2 = GateCapture(10), GateCapture(20)
    captures = {0: cap0, 2: cap2}
    pool = CameraPool(captures.__getitem__, log=events)
    try:
        old_gen = pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event()).generation
        new_gen = pool.wait_one(2, timeout=_TIMEOUT_S, stop_event=threading.Event()).generation
        assert pool.wait_released(_TIMEOUT_S)

        if op == "cancel":
            pool.cancel(PRIMARY, generation=old_gen)
        else:
            with pytest.raises(CameraWarmupError, match="generation changed"):
                pool.claim_one(2, timeout=_TIMEOUT_S, expected_generation=old_gen)

        assert events.of("cancel") == []
        _assert_not_released(pool, cap2, 2)
        lease2 = pool.claim_one(2, timeout=_TIMEOUT_S, expected_generation=new_gen)
        lease2.release()
        _assert_released_once(pool, events, cap2, 2)
    finally:
        _cleanup_pool(pool, cap0, cap2)


# ---- T2: 成对双摄接管中途取消/中断/关池/单路读错 ----


@pytest.mark.parametrize("fault", ["cancel_and_rewarm", "stop_event", "close", "secondary_error"])
def test_claim_pair_abort_releases_both_once_without_leaking_lease(fault: str) -> None:
    events = EventLog()
    prim_cap = GateCapture(10, hold_at_read=2)
    sec_cap = GateCapture(20, hold_at_read=2)
    repl_cap = GateCapture(30)
    stop_events: dict[int, threading.Event] = {}
    captures = {0: prim_cap, 1: sec_cap, 2: repl_cap}

    def factory(index: int, *, stop_event: threading.Event) -> GateCapture:
        stop_events[index] = stop_event
        return captures[index]

    pool = CameraPool(factory, log=events)
    claim_stop = threading.Event()
    try:
        pool.wait_pair(0, 1, timeout=_TIMEOUT_S, stop_event=threading.Event())
        assert prim_cap.read_entered.wait(_TIMEOUT_S)
        assert sec_cap.read_entered.wait(_TIMEOUT_S)

        claim_thread, box = _run_in_thread(
            lambda: pool.claim_pair(0, 1, timeout=5.0, stop_event=claim_stop)
        )
        assert stop_events[0].wait(_TIMEOUT_S) and stop_events[1].wait(_TIMEOUT_S)

        # 主路先退出进入 preserve_for_claim，副路继续停在 read() 门控内。
        prim_cap.allow_read()
        _wait_role_threads_exit("camera-warmup-primary-")
        assert (prim_cap.release_calls, sec_cap.release_calls) == (0, 0)

        if fault == "cancel_and_rewarm":
            pool.cancel(PRIMARY)
            pool.warm(PRIMARY, 2)
            assert events.wait_for(lambda e: e["event"] == "ready" and e["index"] == 2)
            sec_cap.allow_read()
        elif fault == "stop_event":
            claim_stop.set()
        elif fault == "close":
            pool.close()
        else:
            sec_cap.fail_read(RuntimeError("secondary driver read boom"))

        claim_thread.join(_TIMEOUT_S)
        assert not claim_thread.is_alive() and "result" not in box
        expected_exc = CameraWarmupStopped if fault == "stop_event" else CameraWarmupError
        assert isinstance(box.get("error"), expected_exc)
        assert pool.wait_released(_TIMEOUT_S)
        _assert_released_once(pool, events, prim_cap, 0)
        _assert_released_once(pool, events, sec_cap, 1)
        if fault == "cancel_and_rewarm":
            _assert_not_released(pool, repl_cap, 2)
    finally:
        _cleanup_pool(pool, prim_cap, sec_cap, repl_cap)


# ---- T3: 并发 claim vs claim 与 wait vs claim 互不破坏 ----


def test_concurrent_claim_and_wait_do_not_corrupt_active_claim() -> None:
    events = EventLog()
    prim_cap = GateCapture(10, hold_at_read=2)
    sec_cap = GateCapture(20, hold_at_read=2)
    stop_events: dict[int, threading.Event] = {}
    captures = {0: prim_cap, 1: sec_cap}

    def factory(index: int, *, stop_event: threading.Event) -> GateCapture:
        stop_events[index] = stop_event
        return captures[index]

    pool = CameraPool(factory, log=events)
    try:
        pool.wait_pair(0, 1, timeout=_TIMEOUT_S, stop_event=threading.Event())
        assert prim_cap.read_entered.wait(_TIMEOUT_S)
        assert sec_cap.read_entered.wait(_TIMEOUT_S)

        thread_a, box_a = _run_in_thread(lambda: pool.claim_pair(0, 1, timeout=_TIMEOUT_S))
        assert stop_events[0].wait(_TIMEOUT_S) and stop_events[1].wait(_TIMEOUT_S)

        with pytest.raises(CameraWarmupError, match="being claimed"):
            pool.claim_pair(0, 1, timeout=_TIMEOUT_S)
        with pytest.raises(CameraWarmupError, match="being claimed"):
            pool.wait_pair(0, 1, timeout=_TIMEOUT_S, stop_event=threading.Event())
        assert (prim_cap.release_calls, sec_cap.release_calls) == (0, 0)
        assert (prim_cap.interrupt_calls, sec_cap.interrupt_calls) == (0, 0)

        prim_cap.allow_read()
        sec_cap.allow_read()
        thread_a.join(_TIMEOUT_S)
        assert not thread_a.is_alive() and "error" not in box_a
        lease0, lease1 = box_a["result"]
        assert (lease0.spec.index, lease1.spec.index) == (0, 1)
        lease0.release()
        lease1.release()
        _assert_released_once(pool, events, prim_cap, 0)
        _assert_released_once(pool, events, sec_cap, 1)
        assert pool.wait_released(_TIMEOUT_S)
    finally:
        _cleanup_pool(pool, prim_cap, sec_cap)


def test_wait_pair_hitting_concurrent_claim_cancels_only_unclaimed_role() -> None:
    events = EventLog()
    prim_cap = GateCapture(10, hold_at_read=2)
    sec_cap = GateCapture(20, hold_at_read=1)
    stop_events: dict[int, threading.Event] = {}
    captures = {0: prim_cap, 1: sec_cap}

    def factory(index: int, *, stop_event: threading.Event) -> GateCapture:
        stop_events[index] = stop_event
        return captures[index]

    pool = CameraPool(factory, log=events)
    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        assert prim_cap.read_entered.wait(_TIMEOUT_S)

        thread_c, box_c = _run_in_thread(
            lambda: pool.wait_pair(0, 1, timeout=5.0, stop_event=threading.Event())
        )
        # 副摄进入首次 read() 说明 wait_pair 已完成 _apply、复用主摄并进入等待。
        assert sec_cap.read_entered.wait(_TIMEOUT_S)

        thread_a, box_a = _run_in_thread(lambda: pool.claim_one(0, timeout=_TIMEOUT_S))
        assert stop_events[0].wait(_TIMEOUT_S)

        thread_c.join(_TIMEOUT_S)
        assert not thread_c.is_alive()
        assert isinstance(box_c.get("error"), CameraWarmupError)
        assert pool.wait_released(_TIMEOUT_S)
        _assert_released_once(pool, events, sec_cap, 1)
        _assert_not_released(pool, prim_cap, 0)

        prim_cap.allow_read()
        thread_a.join(_TIMEOUT_S)
        assert not thread_a.is_alive() and "error" not in box_a
        lease0 = box_a["result"]
        assert lease0.spec.index == 0 and prim_cap.release_calls == 0
        lease0.release()
        _assert_released_once(pool, events, prim_cap, 0)
        assert pool.wait_released(_TIMEOUT_S)
    finally:
        _cleanup_pool(pool, prim_cap, sec_cap)


# ---- T4: restore_lease 线程启动失败保活后单次释放与重开 ----


def test_restore_thread_start_failure_keeps_lease_busy_until_single_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = EventLog()
    cap0, fresh_cap = GateCapture(10), GateCapture(20)
    queue: deque[GateCapture] = deque([cap0, fresh_cap])
    pool = CameraPool(lambda _index: queue.popleft(), log=events)
    orig_start = threading.Thread.start
    injected = False

    def flaky_start(self: threading.Thread) -> None:
        nonlocal injected
        if not injected and self.name.startswith("camera-warmup-primary-"):
            injected = True
            raise RuntimeError("cannot spawn restore thread")
        orig_start(self)

    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease = pool.claim_one(0, timeout=_TIMEOUT_S)
        monkeypatch.setattr(threading.Thread, "start", flaky_start)

        assert lease.restore() is False and injected
        assert events.of("restore") == []
        _assert_not_released(pool, cap0, 0)

        lease.release()
        _assert_released_once(pool, events, cap0, 0)
        assert pool.wait_released(_TIMEOUT_S)

        monkeypatch.undo()
        frame = pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        assert _value(frame.bgr) == 20 and fresh_cap.release_calls == 0
    finally:
        _cleanup_pool(pool, cap0, fresh_cap)


# ---- T5: 并发 release vs restore 与并发重复 release ----


def test_restore_during_in_flight_release_returns_false_and_releases_once() -> None:
    events = EventLog()
    cap0 = GateCapture(10, gate_release=True)
    pool = CameraPool(lambda _index: cap0, log=events)
    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease = pool.claim_one(0, timeout=_TIMEOUT_S)

        rel_thread, rel_box = _run_in_thread(lease.release)
        assert cap0.release_entered.wait(_TIMEOUT_S)
        assert lease.restore() is False
        assert events.of("restore") == []
        assert pool.device_busy(0) and cap0.release_calls == 0

        cap0.allow_release()
        rel_thread.join(_TIMEOUT_S)
        assert not rel_thread.is_alive() and "error" not in rel_box
        _assert_released_once(pool, events, cap0, 0)
        assert pool.wait_released(_TIMEOUT_S)
    finally:
        _cleanup_pool(pool, cap0)


def test_concurrent_duplicate_lease_release_executes_once_and_waits() -> None:
    events = EventLog()
    cap0 = GateCapture(10, gate_release=True)
    pool = CameraPool(lambda _index: cap0, log=events)
    barrier = threading.Barrier(2)
    done_a, done_b = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def release_worker(done: threading.Event) -> None:
        try:
            barrier.wait(_TIMEOUT_S)
            lease.release()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease = pool.claim_one(0, timeout=_TIMEOUT_S)
        thread_a = threading.Thread(target=release_worker, args=(done_a,), daemon=True)
        thread_b = threading.Thread(target=release_worker, args=(done_b,), daemon=True)
        thread_a.start()
        thread_b.start()
        assert cap0.release_entered.wait(_TIMEOUT_S)
        assert pool.device_busy(0) and not done_a.is_set() and not done_b.is_set()

        cap0.allow_release()
        thread_a.join(_TIMEOUT_S)
        thread_b.join(_TIMEOUT_S)
        assert not thread_a.is_alive() and not thread_b.is_alive() and errors == []
        _assert_released_once(pool, events, cap0, 0)
        assert pool.wait_released(_TIMEOUT_S)
    finally:
        _cleanup_pool(pool, cap0)


def test_release_after_successful_restore_is_noop() -> None:
    events = EventLog()
    cap0 = GateCapture(10)
    pool = CameraPool(lambda _index: cap0, log=events)
    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease = pool.claim_one(0, timeout=_TIMEOUT_S)
        assert lease.restore() is True
        assert events.wait_for(lambda e: e["event"] == "restore" and e["index"] == 0)

        lease.release()
        lease.release()
        assert events.of("released", index=0) == []
        _assert_not_released(pool, cap0, 0)

        cap0.push(11)
        assert cap0.wait_frame_committed(11)
        latest = pool.snapshot_one(0)
        assert latest is not None and _value(latest.bgr) == 11
    finally:
        _cleanup_pool(pool, cap0)
    assert cap0.release_calls == 1


# ---- T6: 归还释放失败隔离 -> 重开重试成功 -> 重复释放旧租约 ----


def test_release_failure_isolates_retries_on_reopen_and_ignores_stale_release() -> None:
    events = EventLog()
    old_cap = GateCapture(10, fail_release_times=1)
    fresh_cap = GateCapture(20)
    queue: deque[GateCapture] = deque([old_cap, fresh_cap])
    pool = CameraPool(lambda _index: queue.popleft(), release_retry_interval=0.0, log=events)
    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        old_lease = pool.claim_one(0, timeout=_TIMEOUT_S)

        with pytest.raises(CameraWarmupError, match="隔离"):
            old_lease.release()
        assert (old_cap.release_attempts, old_cap.release_calls) == (1, 0)
        assert pool.device_busy(0)
        assert len(events.of("release_failed", index=0)) == 1
        assert events.of("released", index=0) == []

        frame = pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        assert _value(frame.bgr) == 20
        assert (old_cap.release_attempts, old_cap.release_calls) == (2, 1)
        assert len(events.of("released", index=0)) == 1

        old_lease.release()
        old_lease.release()
        assert (old_cap.release_attempts, old_cap.release_calls) == (2, 1)
        _assert_not_released(pool, fresh_cap, 0)
        latest = pool.snapshot_one(0)
        assert latest is not None and _value(latest.bgr) == 20
    finally:
        _cleanup_pool(pool, old_cap, fresh_cap)
    assert len(events.of("released", index=0)) == 2


# ---- T7: 锁外回调防死锁、close 遇慢释放有界返回 ----


def test_log_callback_reentry_does_not_deadlock() -> None:
    cap_a, cap_b = GateCapture(10), GateCapture(20, fail_release_times=1)
    queue: deque[GateCapture] = deque([cap_a, cap_b])
    watched = {"cancel", "release_failed", "released", "restore", "lease"}
    seen_events: set[str] = set()
    callback_errors: list[BaseException] = []
    reentry_lease: list[Any] = []
    retried_release = False
    pool_ref: list[CameraPool] = []

    def on_event(payload: dict[str, Any]) -> None:
        nonlocal retried_release
        name = payload.get("event")
        if name not in watched or not pool_ref:
            return
        pool = pool_ref[0]
        try:
            seen_events.add(str(name))
            pool.device_busy(0)
            pool.snapshot_one(0)
            if name == "release_failed" and not retried_release and reentry_lease:
                retried_release = True
                reentry_lease[0].release()
        except BaseException as exc:
            callback_errors.append(exc)

    pool = CameraPool(lambda _index: queue.popleft(), log=on_event)
    pool_ref.append(pool)
    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease_a = pool.claim_one(0, timeout=_TIMEOUT_S)
        assert lease_a.restore() is True
        pool.cancel(PRIMARY)
        assert pool.wait_released(_TIMEOUT_S)

        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease_b = pool.claim_one(0, timeout=_TIMEOUT_S)
        reentry_lease.append(lease_b)

        # 有界 join 防止旧实现在 release_lock 内发事件导致自锁挂死。
        rel_thread, rel_box = _run_in_thread(lease_b.release)
        rel_thread.join(_TIMEOUT_S)
        assert not rel_thread.is_alive(), "log callback reentrant release deadlocked"
        assert isinstance(rel_box.get("error"), CameraWarmupError)
        assert retried_release and callback_errors == [] and watched <= seen_events
        assert (cap_b.release_attempts, cap_b.release_calls) == (2, 1)
        assert not pool.device_busy(0)
    finally:
        _cleanup_pool(pool, cap_a, cap_b)


def test_close_returns_bounded_while_release_blocks_and_keeps_other_device_running() -> None:
    events = EventLog()
    cap0, cap1 = GateCapture(10, gate_release=True), GateCapture(20)
    captures = {0: cap0, 1: cap1}
    pool = CameraPool(captures.__getitem__, log=events)
    try:
        pool.wait_one(0, timeout=_TIMEOUT_S, stop_event=threading.Event())
        lease0 = pool.claim_one(0, timeout=_TIMEOUT_S)

        rel_thread, rel_box = _run_in_thread(lease0.release)
        assert cap0.release_entered.wait(_TIMEOUT_S) and pool.device_busy(0)

        pool.warm(SECONDARY, 1)
        assert events.wait_for(lambda e: e["event"] == "ready" and e["index"] == 1)

        close_thread, close_box = _run_in_thread(pool.close)
        close_thread.join(_TIMEOUT_S)
        assert not close_thread.is_alive(), "pool.close() blocked on in-flight release"
        assert "error" not in close_box
        assert pool.wait_released(0.05) is False and cap0.release_calls == 0

        cap0.allow_release()
        rel_thread.join(_TIMEOUT_S)
        assert not rel_thread.is_alive() and "error" not in rel_box
        assert pool.wait_released(1.0) is True
        assert (cap0.release_attempts, cap0.release_calls) == (1, 1)
        assert (cap1.release_attempts, cap1.release_calls) == (1, 1)
    finally:
        _cleanup_pool(pool, cap0, cap1)
