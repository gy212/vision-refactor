# -*- coding: utf-8 -*-
"""``ProcessCamera``：每台摄像头一个 spawn 子进程执行原生 open/read/release，驱动卡死时可单独回收整个进程。

子进程入口 ``_capture_worker`` 是模块顶层函数，参数都可 pickle，冻结 EXE 中由 ``freeze_support()`` 启动。
打开时在子进程内复核设备名与硬件标识（V-3），``policy="require"`` 时驱动给不出请求尺寸即失败（D-6）。
采集时刻在子进程里 ``read()`` 返回后立即取（``capture_clock_ns``，跨进程可比），随帧元数据回传，不含管道往返与像素拷贝。
"""

from __future__ import annotations

import multiprocessing as mp
import struct
import threading
import time

import numpy as np

from core.foundation import diag, normalize_camera_device_id
from core.media.camera.devices import backend_candidates, verify_camera_identity
from core.media.camera.spec import DEFAULT_CAPTURE_SIZE
from core.media.frames import capture_clock_ns, is_valid_bgr

_SLOT_COUNT = 3
_NO_SLOT = 0xFF
_STATE_PINNED = 0
_STATE_STOP = 1
_STATE_NOTIFY = 2
_STATE_META_GEN = 3
_STATE_SLOT_GEN_BASE = 4
_META_OFFSET = 8
_META_STRUCT = struct.Struct("<QQIIBB")
_HEADER_SIZE = 48


def _select_write_slot(last_published: int, pinned: int) -> int:
    """按轮转顺序挑最旧的未读槽，跳过最新已发布槽与主进程正在拷贝的槽。"""
    for offset in range(1, _SLOT_COUNT + 1):
        slot = (last_published + offset) % _SLOT_COUNT
        if slot != last_published and slot != pinned:
            return slot
    raise RuntimeError("采集环形缓冲没有可用写槽")


def _write_slot_frame(
    storage: np.ndarray, state, slot: int, slot_bytes: int, frame: np.ndarray
) -> int:
    """用每槽顺序锁写出完整 BGR 像素，返回写入完成后的偶数代次。"""
    gen_idx = _STATE_SLOT_GEN_BASE + slot
    state[gen_idx] = (state[gen_idx] + 1) & 0xFF
    offset = slot * slot_bytes
    storage[offset : offset + frame.size] = frame.reshape(-1)
    done_gen = (state[gen_idx] + 1) & 0xFF
    state[gen_idx] = done_gen
    return done_gen


def _publish_meta(
    state,
    *,
    seq: int,
    captured_at_ns: int,
    height: int,
    width: int,
    slot: int,
    slot_gen: int,
) -> None:
    """用顺序锁原子更新最新帧元数据，供主进程无锁读取。"""
    state[_STATE_META_GEN] = (state[_STATE_META_GEN] + 1) & 0xFF
    _META_STRUCT.pack_into(state, _META_OFFSET, seq, captured_at_ns, height, width, slot, slot_gen)
    state[_STATE_META_GEN] = (state[_STATE_META_GEN] + 1) & 0xFF


def _read_meta(state) -> tuple[int, int, int, int, int, int]:
    """读取一致的最新帧元数据；若子进程恰好在更新，短暂自旋重试。"""
    while True:
        gen_before = state[_STATE_META_GEN]
        if gen_before & 1:
            continue
        meta = _META_STRUCT.unpack_from(state, _META_OFFSET)
        if state[_STATE_META_GEN] == gen_before:
            return meta


def _worker_should_stop(connection, state) -> bool:
    if state[_STATE_STOP]:
        return True
    try:
        while connection.poll(0):
            command = connection.recv()
            if command == "close":
                return True
    except (EOFError, BrokenPipeError, OSError):
        return True
    return False


def _notify_parent(connection, state) -> None:
    """合并式非阻塞管道唤醒：在途至多一枚通知，慢消费者不会塞满管道缓冲。"""
    if state[_STATE_NOTIFY] == 0:
        state[_STATE_NOTIFY] = 1
        connection.send(("notify", None))


def _read_frame(capture):
    """短暂空帧可重试；异常帧不进入预览、推理或录像。"""
    for _ in range(5):
        ok, frame = capture.read()
        if ok and is_valid_bgr(frame):
            return np.ascontiguousarray(frame)
        time.sleep(0.03)
    raise RuntimeError("连续读不到有效 BGR 画面，请检查设备连接后重试")


def _check_size(frame, width: int, height: int, policy: str) -> None:
    """D-6：``require`` 时实际尺寸必须等于请求尺寸。"""
    actual = (int(frame.shape[1]), int(frame.shape[0]))
    if policy == "require" and actual != (width, height):
        raise RuntimeError(
            f"设备不支持 {width}×{height}（实际 {actual[0]}×{actual[1]}），请更换支持该分辨率的摄像头"
        )


def _open_native(index: int, width: int, height: int, policy: str = "prefer"):
    import cv2

    # 整组格式在首次 read 前设置，禁止对正在预热的 native capture 热切尺寸。
    error = None
    for backend, device in backend_candidates(index):
        for mjpg in (True, False):
            capture = cv2.VideoCapture(device, backend)
            try:
                if not capture.isOpened():
                    raise RuntimeError("无法打开设备，可能被其他程序占用")
                if mjpg:
                    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                first = _read_frame(capture)
                _check_size(first, width, height, policy)
                return capture, first
            except Exception as exc:
                error = exc
                capture.release()
    raise RuntimeError(f"摄像头 {index} 格式协商/首帧失败：{error}") from error


def _capture_worker(
    connection,
    buffer,
    state,
    slot_bytes,
    index,
    width,
    height,
    factory,
    expected_name=None,
    policy="prefer",
    expected_device_id=None,
):
    capture = None
    phase = "open/first-frame"
    try:
        if factory is None:
            actual_name, actual_device_id = verify_camera_identity(
                index,
                expected_name=expected_name,
                expected_device_id=expected_device_id,
            )
            capture, first = _open_native(index, width, height, policy)
            first_ns = capture_clock_ns()
        else:
            actual_name = (
                expected_name.strip()
                if isinstance(expected_name, str) and expected_name.strip()
                else None
            )
            actual_device_id = normalize_camera_device_id(expected_device_id)
            capture = factory(index, width=width, height=height)
            first = _read_frame(capture)
            first_ns = capture_clock_ns()
            _check_size(first, width, height, policy)
        storage = np.frombuffer(buffer, dtype=np.uint8)
        if first.size > slot_bytes or slot_bytes * _SLOT_COUNT > storage.size:
            raise RuntimeError("设备返回的画面超过采集缓冲区，请降低摄像头分辨率")
        slot_gen = _write_slot_frame(storage, state, 0, slot_bytes, first)
        seq = 1
        last_published = 0
        _publish_meta(
            state,
            seq=seq,
            captured_at_ns=first_ns,
            height=int(first.shape[0]),
            width=int(first.shape[1]),
            slot=0,
            slot_gen=slot_gen,
        )
        connection.send(
            (
                "ready",
                {
                    3: first.shape[1],
                    4: first.shape[0],
                    5: float(capture.get(5) or 0.0),
                    "device_name": actual_name,
                    "device_id": actual_device_id,
                    "_first_shape": first.shape,
                    "_first_ns": first_ns,
                },
            )
        )
        phase = "read"
        while not _worker_should_stop(connection, state):
            frame = _read_frame(capture)
            captured_at_ns = capture_clock_ns()
            if _worker_should_stop(connection, state):
                return
            if frame.size > slot_bytes:
                raise RuntimeError("设备返回的画面超过采集缓冲区")
            write_slot = _select_write_slot(last_published, state[_STATE_PINNED])
            slot_gen = _write_slot_frame(storage, state, write_slot, slot_bytes, frame)
            seq += 1
            _publish_meta(
                state,
                seq=seq,
                captured_at_ns=captured_at_ns,
                height=int(frame.shape[0]),
                width=int(frame.shape[1]),
                slot=write_slot,
                slot_gen=slot_gen,
            )
            last_published = write_slot
            _notify_parent(connection, state)
    except (EOFError, BrokenPipeError, OSError):
        pass
    except Exception as exc:
        try:
            connection.send(("error", f"{phase}: {type(exc).__name__}: {exc}"))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        try:
            if capture is not None:
                capture.release()
        finally:
            connection.close()


class ProcessCamera:
    """3 槽共享内存环形缓冲 + 后台连续采集；每次 read 返回独立连续数组。"""

    def __init__(
        self,
        index: int,
        *,
        width: int = DEFAULT_CAPTURE_SIZE[0],
        height: int = DEFAULT_CAPTURE_SIZE[1],
        stop_event=None,
        startup_timeout: float = 12.0,
        read_timeout: float = 2.0,
        expected_name: str | None = None,
        policy: str = "prefer",
        expected_device_id: str | None = None,
        _factory=None,
    ):
        if index < 0 or width <= 0 or height <= 0:
            raise ValueError("摄像头编号和画面尺寸无效")
        self.index = index
        self._timeout = read_timeout
        self._interrupted = threading.Event()
        self._io_lock = threading.RLock()
        self._closed = False
        self._properties = {}
        self._first_frame: tuple[tuple[int, int, int], int] | None = None
        self._last_seq = 0
        context = mp.get_context("spawn")
        # 3 槽覆盖最高请求尺寸或 1080p；子进程与主进程流水线重叠，避免锁步等待。
        self._slot_bytes = max(width * height, 1920 * 1080) * 3
        self._buffer = context.RawArray("B", _SLOT_COUNT * self._slot_bytes)
        self._state = context.RawArray("B", _HEADER_SIZE)
        # 预钉 0 号槽保存已验证首帧，直到主进程首次 read 消费后再交回环形缓冲。
        self._state[_STATE_PINNED] = 0
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_capture_worker,
            args=(
                child,
                self._buffer,
                self._state,
                self._slot_bytes,
                index,
                width,
                height,
                _factory,
                expected_name,
                policy,
                expected_device_id,
            ),
            name=f"camera-{index}",
            daemon=True,
        )
        try:
            self._process.start()
            child.close()
            kind, props = self._receive(startup_timeout, stop_event)
            if kind != "ready":
                raise RuntimeError("摄像头启动响应无效")
            first_shape = props.pop("_first_shape")
            first_ns = int(props.pop("_first_ns"))
            self._properties = props
            self._first_frame = (first_shape, first_ns)
            diag.event(
                "camera.open",
                device=index,
                requested=f"{width}x{height}",
                actual=f"{self._properties[3]}x{self._properties[4]}@{self._properties[5]}",
                policy=policy,
            )
        except BaseException:
            self.release()
            raise
        finally:
            child.close()

    def _receive(self, timeout, stop_event=None):
        deadline = time.monotonic() + timeout
        while True:
            if self._interrupted.is_set() or (stop_event is not None and stop_event.is_set()):
                raise RuntimeError(f"摄像头 {self.index} 采集已取消")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"摄像头 {self.index} 响应超时，采集进程将重置，可重新开始")
            if self._connection.poll(min(0.05, remaining)):
                try:
                    kind, value = self._connection.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"摄像头 {self.index} 采集进程已退出，可重新开始") from exc
                if kind == "error":
                    raise RuntimeError(f"摄像头 {self.index}：{value}")
                return kind, value
            if not self._process.is_alive():
                raise RuntimeError(f"摄像头 {self.index} 采集进程已退出，可重新开始")

    def _drain_pipe_nowait(self) -> None:
        while self._connection.poll(0):
            try:
                kind, value = self._connection.recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError(f"摄像头 {self.index} 采集进程已退出，可重新开始") from exc
            if kind == "error":
                raise RuntimeError(f"摄像头 {self.index}：{value}")

    def _copy_slot(self, slot: int, height: int, width: int) -> np.ndarray:
        if slot < 0 or slot >= _SLOT_COUNT or min(height, width) <= 0:
            raise RuntimeError("摄像头返回了无效帧尺寸")
        nbytes = height * width * 3
        if nbytes > self._slot_bytes:
            raise RuntimeError("摄像头返回了无效帧尺寸")
        return (
            np.frombuffer(
                self._buffer,
                dtype=np.uint8,
                count=nbytes,
                offset=slot * self._slot_bytes,
            )
            .reshape((height, width, 3))
            .copy()
        )

    def _try_copy_latest(self) -> tuple[np.ndarray, int, int, int] | None:
        seq, captured_at_ns, height, width, slot, slot_gen = _read_meta(self._state)
        if seq <= self._last_seq:
            return None
        if slot < 0 or slot >= _SLOT_COUNT:
            raise RuntimeError("摄像头返回了无效帧格式")
        self._state[_STATE_PINNED] = slot
        try:
            gen_idx = _STATE_SLOT_GEN_BASE + slot
            if self._state[gen_idx] != slot_gen:
                return None
            frame = self._copy_slot(slot, height, width)
            if self._state[gen_idx] != slot_gen:
                return None
        finally:
            self._state[_STATE_PINNED] = _NO_SLOT
        self._last_seq = seq
        return frame, int(captured_at_ns), width, height

    def isOpened(self):
        return not self._closed and not self._interrupted.is_set() and self._process.is_alive()

    def get(self, prop):
        return self._properties.get(prop, 0.0)

    @property
    def device_name(self) -> str | None:
        value = self._properties.get("device_name")
        return value if isinstance(value, str) and value.strip() else None

    @property
    def device_id(self) -> str | None:
        return normalize_camera_device_id(self._properties.get("device_id"))

    def read(self):
        ok, frame, _ = self.read_with_time()
        return ok, frame

    def read_with_time(self):
        """读一帧，同时返回子进程取帧完成的时刻（``capture_clock_ns``）。"""
        with self._io_lock:
            if self._closed:
                return False, None, 0
            try:
                if self._first_frame is not None:
                    shape, first_ns = self._first_frame
                    if len(shape) != 3 or shape[2] != 3:
                        raise RuntimeError("摄像头返回了无效帧格式")
                    height, width, _ = shape
                    try:
                        frame = self._copy_slot(0, height, width)
                    finally:
                        self._state[_STATE_PINNED] = _NO_SLOT
                        self._first_frame = None
                    self._last_seq = 1
                    self._properties.update({3: width, 4: height})
                    return True, frame, first_ns

                deadline = time.monotonic() + self._timeout
                while True:
                    if self._interrupted.is_set():
                        raise RuntimeError(f"摄像头 {self.index} 采集已取消")
                    copied = self._try_copy_latest()
                    if copied is not None:
                        frame, captured_at_ns, width, height = copied
                        self._properties.update({3: width, 4: height})
                        return True, frame, captured_at_ns
                    self._drain_pipe_nowait()
                    self._state[_STATE_NOTIFY] = 0
                    copied = self._try_copy_latest()
                    if copied is not None:
                        frame, captured_at_ns, width, height = copied
                        self._properties.update({3: width, 4: height})
                        return True, frame, captured_at_ns
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"摄像头 {self.index} 响应超时，采集进程将重置，可重新开始"
                        )
                    if self._connection.poll(min(0.05, remaining)):
                        self._drain_pipe_nowait()
                    elif not self._process.is_alive():
                        self._drain_pipe_nowait()
                        copied = self._try_copy_latest()
                        if copied is not None:
                            frame, captured_at_ns, width, height = copied
                            self._properties.update({3: width, 4: height})
                            return True, frame, captured_at_ns
                        raise RuntimeError(f"摄像头 {self.index} 采集进程已退出，可重新开始")
            except BaseException:
                self.release()
                raise

    def interrupt(self):
        # 不跨线程 release native capture；通知子进程停采，读帧等待看到标志后回收整个子进程。
        self._interrupted.set()
        self._state[_STATE_STOP] = 1

    def release(self):
        self.interrupt()
        with self._io_lock:
            if self._closed:
                return
            self._state[_STATE_PINNED] = _NO_SLOT
            process = self._process
            if process.pid is not None:
                if process.is_alive():
                    try:
                        self._connection.send("close")
                    except (BrokenPipeError, EOFError, OSError):
                        pass
                    process.join(0.2)
                if process.is_alive():
                    process.terminate()
                    process.join(0.5)
                if process.is_alive():
                    process.kill()
                    process.join(0.5)
                if process.is_alive():
                    raise RuntimeError(f"摄像头 {self.index} 采集进程未退出，禁止重复打开")
                process.close()
            self._connection.close()
            self._closed = True


__all__ = ["ProcessCamera"]
