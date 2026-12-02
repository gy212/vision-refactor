# -*- coding: utf-8 -*-
"""``ProcessCamera``：每台摄像头一个 spawn 子进程执行原生 open/read/release，驱动卡死时可单独回收整个进程。

子进程入口 ``_capture_worker`` 是模块顶层函数，参数都可 pickle，冻结 EXE 中由 ``freeze_support()`` 启动。
打开时在子进程内复核设备名（V-3），``policy="require"`` 时驱动给不出请求尺寸即失败（D-6）。
采集时刻在子进程里 ``read()`` 返回后立即取（``capture_clock_ns``，跨进程可比），随帧元数据回传，不含管道往返与像素拷贝。
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time

import numpy as np

from core.foundation import diag, normalize_camera_device_id
from core.media.camera.devices import backend_candidates, device_identity, device_name
from core.media.camera.spec import DEFAULT_CAPTURE_SIZE
from core.media.frames import capture_clock_ns, is_valid_bgr


def _read_frame(capture):
    """短暂空帧可重试；异常帧不进入预览、推理或录像。"""
    for _ in range(5):
        ok, frame = capture.read()
        if ok and is_valid_bgr(frame):
            return np.ascontiguousarray(frame)
        time.sleep(0.03)
    raise RuntimeError("连续读不到有效 BGR 画面，请检查设备连接后重试")


def _check_device_name(index: int, expected_name: str | None) -> None:
    """V-3：编号漂移（拔插、重启后顺序变化）时不静默打开另一台设备。"""
    if not expected_name:
        return
    actual = device_name(index)
    if actual is not None and actual.strip() != expected_name.strip():
        raise RuntimeError(
            f"摄像头 {index} 已不是所选设备（应为「{expected_name}」，实际为「{actual}」），"
            "请刷新设备列表后重新选择"
        )


def _verify_observed_identity(
    index: int,
    expected_name: str | None,
    expected_device_id: str | None,
    actual_name: str | None,
    actual_id: str | None,
) -> None:
    """基于单次 MF 观测快照同时复核设备名与硬件标识，消除重复 COM 枚举与 TOCTOU。"""
    if expected_name and actual_name is not None and actual_name.strip() != expected_name.strip():
        raise RuntimeError(
            f"摄像头 {index} 已不是所选设备（应为「{expected_name}」，实际为「{actual_name}」），"
            "请刷新设备列表后重新选择"
        )
    expected_id = normalize_camera_device_id(expected_device_id)
    if expected_id is not None and actual_id is not None and actual_id != expected_id:
        raise RuntimeError(
            f"摄像头 {index} 硬件标识已变化（可能发生编号漂移），请刷新设备列表后重新选择"
        )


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
        actual_name = (
            expected_name.strip()
            if isinstance(expected_name, str) and expected_name.strip()
            else None
        )
        actual_device_id = normalize_camera_device_id(expected_device_id)
        if factory is None:
            live_name, live_id = device_identity(index)
            _verify_observed_identity(index, expected_name, expected_device_id, live_name, live_id)
            if live_name is not None:
                actual_name = live_name
            if live_id is not None:
                actual_device_id = live_id
            capture, first = _open_native(index, width, height, policy)
            first_ns = capture_clock_ns()
        else:
            capture = factory(index, width=width, height=height)
            first = _read_frame(capture)
            first_ns = capture_clock_ns()
            _check_size(first, width, height, policy)
        storage = np.frombuffer(buffer, dtype=np.uint8)
        if first.size > storage.size:
            raise RuntimeError("设备返回的画面超过采集缓冲区，请降低摄像头分辨率")
        connection.send(
            (
                "ready",
                {
                    3: first.shape[1],
                    4: first.shape[0],
                    5: float(capture.get(5) or 0.0),
                    "device_name": actual_name,
                    "device_id": actual_device_id,
                },
            )
        )
        phase = "read"
        while True:
            command = connection.recv()
            if command == "close":
                return
            if command != "read":
                raise ValueError(f"unsupported camera command: {command}")
            if first is not None:
                frame, captured_at_ns = first, first_ns
            else:
                frame = _read_frame(capture)
                captured_at_ns = capture_clock_ns()
            first = None
            if frame.size > storage.size:
                raise RuntimeError("设备返回的画面超过采集缓冲区")
            storage[: frame.size] = frame.reshape(-1)
            connection.send(("frame", (frame.shape, captured_at_ns)))
    except (EOFError, BrokenPipeError):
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
    """只传递帧元数据；像素走固定共享内存，每次 read 返回独立连续数组。"""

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
        context = mp.get_context("spawn")
        # ponytail: 单槽覆盖最高请求尺寸或 1080p；需要 4K 时按请求尺寸分配。
        self._buffer = context.RawArray("B", max(width * height, 1920 * 1080) * 3)
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_capture_worker,
            args=(
                child,
                self._buffer,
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
            kind, self._properties = self._receive(startup_timeout, stop_event)
            if kind != "ready":
                raise RuntimeError("摄像头启动响应无效")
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
                self._connection.send("read")
                kind, value = self._receive(self._timeout)
                if kind != "frame":
                    raise RuntimeError("摄像头返回了无效帧格式")
                shape, captured_at_ns = value
                if len(shape) != 3 or shape[2] != 3:
                    raise RuntimeError("摄像头返回了无效帧格式")
                height, width, _ = shape
                if min(height, width) <= 0 or height * width * 3 > len(self._buffer):
                    raise RuntimeError("摄像头返回了无效帧尺寸")
                frame = (
                    np.frombuffer(self._buffer, dtype=np.uint8, count=height * width * 3)
                    .reshape(shape)
                    .copy()
                )
                self._properties.update({3: width, 4: height})
                return True, frame, int(captured_at_ns)
            except BaseException:
                self.release()
                raise

    def interrupt(self):
        # 不跨线程 release native capture；读帧等待看到标志后回收整个子进程。
        self._interrupted.set()

    def release(self):
        self.interrupt()
        with self._io_lock:
            if self._closed:
                return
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
