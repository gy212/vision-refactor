# -*- coding: utf-8 -*-
"""CameraService / CameraStream（P5）：取消适配、租约归还池（V-1）、名称复核（V-3）、
1080p 严格模式（D-6）、刷新跳过占用设备（V-6）、诊断行与 CLI 冒烟（模拟驱动 + 真实 spawn）。"""

from __future__ import annotations

import functools
import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.foundation import Cancelled, CancelToken
from core.media import (
    CapturedFrame,
    PRIMARY,
    SECONDARY,
    CameraPool,
    CameraService,
    CaptureSpec,
    DeviceCatalog,
)
from core.media.camera import (
    capture_process,
    devices,
    pool as pool_module,
    service as service_module,
)


def _eventually(predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


class StreamingCapture:
    """持续出帧的假驱动；记录打开与释放，用于观察设备是否被重新打开。"""

    opened: list["StreamingCapture"] = []

    def __init__(self, index, *, width=1280, height=720, **_kwargs) -> None:
        self.index, self.size = index, (width, height)
        self.release_calls = 0
        self.reads = 0
        StreamingCapture.opened.append(self)

    def isOpened(self) -> bool:
        return self.release_calls == 0

    def get(self, prop):
        return {3: self.size[0], 4: self.size[1], 5: 30.0}.get(prop, 0.0)

    def read(self):
        if self.release_calls:
            return False, None
        time.sleep(0.002)
        self.reads += 1
        return True, np.full(
            (self.size[1] // 80, self.size[0] // 80, 3), self.reads % 255, np.uint8
        )

    def release(self) -> None:
        self.release_calls += 1


@pytest.fixture
def service():
    StreamingCapture.opened = []
    svc = CameraService(pool=CameraPool(StreamingCapture, join_timeout=0.2))
    try:
        yield svc
    finally:
        svc.close(2.0)


def _session(svc, specs, *, keep_warm):
    stream = svc.open_stream(specs)
    stream.wait_ready(CancelToken())
    stream.claim(CancelToken())
    frames = stream.read()
    stream.close(keep_warm=keep_warm)
    return frames


# --------------------------------------------------------------------------- #
# CameraStream：取消适配与代次
# --------------------------------------------------------------------------- #


def test_cancelled_token_turns_pool_stop_into_cancelled(service):
    token = CancelToken()
    token.cancel("mode_switch")
    stream = service.open_stream({PRIMARY: CaptureSpec(0)})

    with pytest.raises(Cancelled) as info:
        stream.wait_ready(token)

    assert info.value.reason == "mode_switch"


def test_unclaimed_stream_cancels_only_its_observed_generations():
    class _Pool:
        def __init__(self) -> None:
            self.cancel_calls = []

        def wait_pair(self, primary, secondary, *, timeout, stop_event):
            frame = np.zeros((2, 3, 3), np.uint8)
            return (
                CapturedFrame("primary", 1, 0, frame, 3),
                CapturedFrame("secondary", 1, 0, frame, 7),
            )

        def cancel(self, role, *, generation=None):
            self.cancel_calls.append((role, generation))

    fake = _Pool()
    stream = CameraService(pool=fake).open_stream(
        {PRIMARY: CaptureSpec(0), SECONDARY: CaptureSpec(1)}
    )
    stream.wait_ready(CancelToken())
    stream.close()
    stream.close()  # 幂等

    assert fake.cancel_calls == [(PRIMARY, 3), (SECONDARY, 7)]


def test_read_failure_names_the_failed_role_in_dual_stream(service):
    stream = service.open_stream({PRIMARY: CaptureSpec(0), SECONDARY: CaptureSpec(1)})
    stream.wait_ready(CancelToken())
    stream.claim(CancelToken())
    try:
        # 两路预热线程的打开顺序不确定，按设备号找第二路。
        next(cap for cap in StreamingCapture.opened if cap.index == 1).release()  # 第二路断流

        # 断流前已采到的帧照常交出；reader 读到断流后关闭槽，之后的 read 抛出该路的错误。
        with pytest.raises(service_module.CameraReadError, match="第2路"):
            for _ in range(100):
                stream.read()
    finally:
        stream.close()


# --------------------------------------------------------------------------- #
# V-1：会话正常结束且规格不变时，租约归还池继续预热
# --------------------------------------------------------------------------- #


def test_normal_end_returns_lease_to_pool_without_reopening(service):
    specs = {PRIMARY: CaptureSpec(0), SECONDARY: CaptureSpec(1)}
    _session(service, specs, keep_warm=True)

    # 设备没有释放，仍由池的预热 reader 持有，并继续出新帧。
    assert [cap.release_calls for cap in StreamingCapture.opened] == [0, 0]
    _eventually(lambda: service.open_stream(specs).snapshot() is not None)
    service.prepare(specs)  # 会话结束后的 rewarm：规格一致即复用

    _session(service, specs, keep_warm=True)
    assert len(StreamingCapture.opened) == 2


def test_failed_or_explicit_release_closes_the_device(service):
    _session(service, {PRIMARY: CaptureSpec(0)}, keep_warm=False)

    assert StreamingCapture.opened[0].release_calls == 1
    assert not service.device_busy(0)


def test_spec_change_after_return_reopens_with_new_format(service):
    _session(service, {PRIMARY: CaptureSpec(0, 1280, 720)}, keep_warm=True)
    service.prepare({PRIMARY: CaptureSpec(0, 1920, 1080)})

    stream = service.open_stream({PRIMARY: CaptureSpec(0, 1920, 1080)})
    stream.wait_ready(CancelToken())

    assert StreamingCapture.opened[0].release_calls == 1
    assert StreamingCapture.opened[-1].size == (1920, 1080)
    stream.close()


def test_return_is_refused_when_role_was_redeclared_during_session(service):
    stream = service.open_stream({PRIMARY: CaptureSpec(0)})
    stream.wait_ready(CancelToken())
    stream.claim(CancelToken())
    service.prepare({PRIMARY: CaptureSpec(1)})  # 会话期间角色已换成另一台设备

    stream.close(keep_warm=True)

    assert StreamingCapture.opened[0].release_calls == 1


def test_closed_pool_never_takes_lease_back(service):
    stream = service.open_stream({PRIMARY: CaptureSpec(0)})
    stream.wait_ready(CancelToken())
    stream.claim(CancelToken())
    service.close(1.0)

    stream.close(keep_warm=True)

    assert StreamingCapture.opened[0].release_calls == 1


# --------------------------------------------------------------------------- #
# V-3 身份复核（唯一原语 + 采集进程端到端）与 D-6 严格尺寸
# --------------------------------------------------------------------------- #


class _InProcessConn:
    """线程内双端队列连接：按引用计数模拟 ``mp.Pipe`` 语义，父端关闭副本不提前发 EOF。"""

    _EOF = object()

    def __init__(self, rx: queue.Queue, tx: queue.Queue, tx_refs: list[int] | None = None) -> None:
        self._rx, self._tx = rx, tx
        self._tx_refs = [1] if tx_refs is None else tx_refs
        self._closed, self._peek = False, []

    def send(self, value) -> None:
        if self._closed:
            raise BrokenPipeError("closed")
        self._tx.put(value)

    def poll(self, timeout: float = 0.0) -> bool:
        if self._peek:
            return True
        try:
            self._peek.append(self._rx.get(timeout=max(0.0, timeout)))
            return True
        except queue.Empty:
            return False

    def recv(self):
        value = self._peek.pop(0) if self._peek else self._rx.get(timeout=5.0)
        if value is self._EOF:
            raise EOFError
        return value

    def duplicate(self) -> "_InProcessConn":
        self._tx_refs[0] += 1
        return _InProcessConn(self._rx, self._tx, self._tx_refs)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._tx_refs[0] -= 1
            if self._tx_refs[0] <= 0:
                self._tx.put(self._EOF)


class _InProcessChild:
    """用后台线程运行 ``_capture_worker``，令 ``monkeypatch`` 可直接覆写原生采集与 MF 探针。"""

    def __init__(self, *, target, args, name, daemon) -> None:
        self._thread = threading.Thread(
            target=target, args=(args[0].duplicate(), *args[1:]), name=name, daemon=daemon
        )
        self.pid: int | None = None

    def start(self) -> None:
        self.pid = 1
        self._thread.start()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def terminate(self) -> None:
        return None

    kill = close = terminate


class _InProcessSpawnContext:
    @staticmethod
    def RawArray(_typecode: str, size: int) -> bytearray:
        return bytearray(size)

    @staticmethod
    def Pipe() -> tuple[_InProcessConn, _InProcessConn]:
        a_to_b: queue.Queue = queue.Queue()
        b_to_a: queue.Queue = queue.Queue()
        return _InProcessConn(b_to_a, a_to_b), _InProcessConn(a_to_b, b_to_a)

    @staticmethod
    def Process(*, target, args, name, daemon) -> _InProcessChild:
        return _InProcessChild(target=target, args=args, name=name, daemon=daemon)


def test_verify_camera_identity_checks_name_and_device_id_and_skips_without_mf(monkeypatch):
    monkeypatch.setattr(
        devices,
        "media_foundation_devices",
        lambda: [("1080P USB", r"\\?\usb#side"), ("1080P USB", r"\\?\usb#front")],
    )
    assert devices.verify_camera_identity(
        1, expected_name="  1080P USB  ", expected_device_id=r"\\?\USB#FRONT"
    ) == ("1080P USB", r"\\?\usb#front")
    assert devices.verify_camera_identity(0) == ("1080P USB", r"\\?\usb#side")

    with pytest.raises(RuntimeError, match="刷新设备列表"):
        devices.verify_camera_identity(0, expected_name="Logitech Front")
    with pytest.raises(RuntimeError, match="硬件标识已变化"):
        devices.verify_camera_identity(
            0, expected_name="1080P USB", expected_device_id=r"\\?\usb#front"
        )

    # 传入 observed 快照时不触发 COM 枚举
    calls: list[int] = []
    monkeypatch.setattr(devices, "media_foundation_devices", lambda: calls.append(1) or None)
    assert devices.verify_camera_identity(
        0,
        expected_name="Front",
        expected_device_id=r"\\?\USB#F",
        observed=(" Front ", r"\\?\usb#f"),
    ) == ("Front", r"\\?\usb#f")
    assert calls == []

    # MF 不可用或设备缺符号链接时不抛错，且如实返回 None（不回填未核验预期值）
    assert devices.verify_camera_identity(
        0, expected_name="Front", expected_device_id=r"\\?\usb#front"
    ) == (None, None)
    assert calls == [1]
    assert devices.verify_camera_identity(
        0, expected_name="Front", expected_device_id=r"\\?\usb#front", observed=("Front", None)
    ) == ("Front", None)


def test_process_camera_native_path_verifies_identity_and_propagates_metadata(monkeypatch):
    open_calls: list[int] = []

    class _NativeStubCapture:
        def get(self, prop: int) -> float:
            return {3: 64.0, 4: 48.0, 5: 30.0}.get(prop, 0.0)

        def read(self):
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    def fake_open_native(index: int, _w: int, _h: int, _policy: str = "prefer"):
        open_calls.append(index)
        return _NativeStubCapture(), np.zeros((48, 64, 3), dtype=np.uint8)

    monkeypatch.setattr(capture_process.mp, "get_context", lambda _m: _InProcessSpawnContext())
    monkeypatch.setattr(capture_process, "_open_native", fake_open_native)
    monkeypatch.setattr(
        devices,
        "media_foundation_devices",
        lambda: [("1080P USB", r"\\?\usb#side"), ("1080P USB", r"\\?\usb#front")],
    )

    # 1. 编号漂移：硬件标识与设备名不符均在打开原生设备前拦截
    with pytest.raises(RuntimeError, match="硬件标识已变化"):
        capture_process.ProcessCamera(
            0, width=64, height=48, expected_name="1080P USB", expected_device_id=r"\\?\usb#front"
        )
    with pytest.raises(RuntimeError, match="刷新设备列表"):
        capture_process.ProcessCamera(0, width=64, height=48, expected_name="Other Cam")
    assert open_calls == []

    # 2. 匹配成功：真实观测身份经 "ready" -> ProcessCamera -> CameraStream.camera_metadata() 端到端回传
    svc = CameraService(pool=CameraPool(capture_process.ProcessCamera, join_timeout=0.5))

    def _opened_meta(spec: CaptureSpec) -> dict[str, object]:
        stream = svc.open_stream({PRIMARY: spec})
        try:
            stream.wait_ready(CancelToken())
            stream.claim(CancelToken())
            return stream.camera_metadata(PRIMARY)
        finally:
            stream.close(keep_warm=False)

    try:
        assert _opened_meta(CaptureSpec(1, 64, 48)) == {
            "index": 1,
            "device_name": "1080P USB",
            "device_id": r"\\?\usb#front",
        }

        # 3. 缺符号链接（live_id is None）与 MF 不可用：严禁把未核验的 expected_device_id 当作实测身份回传
        monkeypatch.setattr(devices, "media_foundation_devices", lambda: [("1080P USB", None)])
        cam_no_id = capture_process.ProcessCamera(
            0, width=64, height=48, expected_name="1080P USB", expected_device_id=r"\\?\usb#front"
        )
        try:
            assert (cam_no_id.device_name, cam_no_id.device_id) == ("1080P USB", None)
        finally:
            cam_no_id.release()

        spec = CaptureSpec(0, 64, 48, expected_name="1080P USB", device_id=r"\\?\usb#front")
        assert _opened_meta(spec) == {"index": 0, "device_name": "1080P USB", "device_id": None}

        monkeypatch.setattr(devices, "media_foundation_devices", lambda: None)
        assert _opened_meta(spec) == {"index": 0, "device_name": None, "device_id": None}
    finally:
        svc.close(2.0)


def test_require_policy_rejects_smaller_frames_prefer_accepts():
    frame = np.zeros((720, 1280, 3), np.uint8)

    capture_process._check_size(frame, 1920, 1080, "prefer")
    capture_process._check_size(frame, 1280, 720, "require")
    with pytest.raises(RuntimeError, match="设备不支持 1920×1080"):
        capture_process._check_size(frame, 1920, 1080, "require")


def test_native_require_tries_every_format_before_failing(monkeypatch):
    import cv2

    opened = []

    class SmallCapture:
        def __init__(self, device, backend) -> None:
            opened.append(self)
            self.released = False

        def isOpened(self):
            return True

        def set(self, prop, value):
            return False  # 驱动拒绝 1080p

        def read(self):
            return True, np.zeros((720, 1280, 3), np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", SmallCapture)
    monkeypatch.setattr(
        capture_process, "backend_candidates", lambda index: [(cv2.CAP_MSMF, index)]
    )

    with pytest.raises(RuntimeError, match="设备不支持"):
        capture_process._open_native(0, 1920, 1080, "require")
    assert len(opened) == 2 and all(cap.released for cap in opened)  # MJPG 与默认格式都试过


class SmallDriver:
    """子进程里的模拟驱动：无论请求多大都只给 640×360。"""

    def __init__(self, index, *, width, height):
        pass

    def get(self, prop):
        return 30

    def read(self):
        return True, np.zeros((360, 640, 3), np.uint8)

    def release(self):
        pass


def test_process_camera_require_fails_and_reaps_child():
    before = {p.pid for p in mp.active_children()}
    with pytest.raises(RuntimeError, match="设备不支持 1920×1080"):
        capture_process.ProcessCamera(
            0, width=1920, height=1080, policy="require", _factory=SmallDriver
        )
    assert {p.pid for p in mp.active_children()} == before

    camera = capture_process.ProcessCamera(0, width=1920, height=1080, _factory=SmallDriver)
    try:
        assert (camera.get(3), camera.get(4)) == (640, 360)  # prefer 接受实际尺寸
    finally:
        camera.release()


def test_pool_forwards_name_and_policy_only_to_factories_that_accept_them():
    seen = []

    def factory(index, *, width, height, stop_event, expected_name=None, policy="prefer"):
        seen.append((index, expected_name, policy))
        return StreamingCapture(index, width=width, height=height)

    def legacy(index, *, width, height):
        seen.append((index, "legacy"))
        return StreamingCapture(index, width=width, height=height)

    for capture_factory, spec in (
        (factory, CaptureSpec(0, 1920, 1080, expected_name="Front", policy="require")),
        (legacy, CaptureSpec(1, expected_name="Side", policy="require")),
    ):
        svc = CameraService(pool=CameraPool(capture_factory, join_timeout=0.2))
        try:
            svc.open_stream({PRIMARY: spec}).wait_ready(CancelToken())
        finally:
            svc.close(1.0)

    assert seen == [(0, "Front", "require"), (1, "legacy")]


def test_capture_spec_rejects_unknown_policy():
    with pytest.raises(ValueError):
        CaptureSpec(0, policy="strict")


# --------------------------------------------------------------------------- #
# V-6：刷新跳过本程序占用的设备
# --------------------------------------------------------------------------- #


def test_fallback_probe_skips_busy_devices_and_marks_them():
    probed = []

    def probe(index):
        probed.append(index)
        return index == 2

    found = devices.enumerate_cameras(3, probe, lambda: [], busy=lambda index: index == 0)

    assert probed == [1, 2, 3]
    assert [(d.index, d.label, d.busy) for d in found] == [
        (0, "摄像头 0（使用中）", True),
        (2, "摄像头 2", False),
    ]


def test_named_enumeration_records_identity_without_probing():
    found = devices.enumerate_cameras(
        5, lambda _i: pytest.fail("no probe"), lambda: ["USB", "USB", "Side"]
    )

    assert [(d.index, d.name, d.name_unique) for d in found] == [
        (0, "USB", False),
        (1, "USB", False),
        (2, "Side", True),
    ]


def test_service_refresh_uses_pool_occupancy_and_keeps_warm_reader(service):
    service.prepare({PRIMARY: CaptureSpec(0)})
    _eventually(lambda: StreamingCapture.opened and StreamingCapture.opened[0].reads > 0)
    probed = []
    service._catalog = DeviceCatalog(
        names=lambda: [], probe=lambda i: probed.append(i) or False, scan_limit=1
    )
    delivered = []

    handle = service.refresh(on_done=delivered.append)

    assert handle.join(2.0)
    assert probed == [1]
    assert [(d.index, d.busy) for d in delivered[0].devices] == [(0, True)]
    assert service.catalog() == delivered[0]
    assert StreamingCapture.opened[0].release_calls == 0  # 刷新没有打断预热


def test_catalog_failure_keeps_previous_snapshot():
    def boom(*_args):
        raise RuntimeError("driver crashed")

    catalog = DeviceCatalog(names=lambda: ["Front"])
    first = catalog.refresh()
    catalog._names, catalog._probe = (lambda: []), boom

    failed = catalog.refresh()

    assert first.ok and first.name_of(0) == "Front"
    assert not failed.ok and failed.devices == first.devices
    assert catalog.snapshot() == first


# --------------------------------------------------------------------------- #
# 诊断行
# --------------------------------------------------------------------------- #


def test_pool_events_are_written_as_diag_lines(capsys):
    service_module.log_pool_event(
        {
            "event": "ready",
            "role": PRIMARY,
            "index": 0,
            "requested": "1280x720",
            "generation": 2,
            "actual": "1280x720",
            "open_ms": 812.5,
        }
    )
    service_module.log_pool_event(
        {
            "event": "release_failed",
            "role": SECONDARY,
            "index": 1,
            "requested": "1280x720",
            "generation": 4,
            "error": "stuck",
        }
    )

    lines = capsys.readouterr().err.splitlines()
    assert "event=camera.ready role=primary device=0 generation=2" in lines[0]
    assert "elapsed_ms=812.5" in lines[0]
    assert "event=device.state to=quarantined cause=release_failed" in lines[1]
    assert "error=stuck" in lines[1]


# --------------------------------------------------------------------------- #
# CLI 实时冒烟：模拟驱动 + 真实 spawn，经 CameraService 打开
# --------------------------------------------------------------------------- #


class CliDriver:
    def __init__(self, index, *, width, height):
        self.size = (width, height)
        self.calls = 0

    def get(self, prop):
        return 30

    def read(self):
        self.calls += 1
        return True, np.full((self.size[1], self.size[0], 3), self.calls % 255, np.uint8)

    def release(self):
        pass


def test_cli_camera_source_opens_through_camera_service(monkeypatch):
    from apps.cli import main as cli
    from core.live import CameraInput

    monkeypatch.setattr(
        pool_module,
        "ProcessCamera",
        functools.partial(capture_process.ProcessCamera, _factory=CliDriver),
    )
    before = {p.pid for p in mp.active_children()}

    source = cli.open_input(cli.build_session_config("0"))
    token = CancelToken()
    try:
        assert isinstance(source, CameraInput)
        source.wait_ready(token)
        source.start(token)
        # CLI 按默认采集尺寸打开（D-17：1080p，策略仍为 prefer）
        assert source.actual_sizes() == {PRIMARY: (1920, 1080)}
        got = source.read(token)
        assert got.frames[PRIMARY].shape == (1080, 1920, 3)
        assert got.captured_at_ns > 0
    finally:
        source.close(keep_warm=True)

    assert not source.stream.claimed
    _eventually(lambda: {p.pid for p in mp.active_children()} == before, timeout=5.0)


def test_cli_camera_open_failure_is_reported_and_service_closed(monkeypatch):
    from apps.cli import main as cli

    monkeypatch.setattr(
        pool_module,
        "ProcessCamera",
        functools.partial(capture_process.ProcessCamera, policy="require", _factory=SmallDriver),
    )
    before = {p.pid for p in mp.active_children()}

    with pytest.raises(RuntimeError, match="打开输入源失败"):
        cli.run("0", show=False)
    _eventually(lambda: {p.pid for p in mp.active_children()} == before, timeout=5.0)


class DisconnectingCliDriver(CliDriver):
    """出几帧后断流（之后一直读不到画面）。"""

    def read(self):
        self.calls += 1
        if self.calls > 20:
            return False, None
        return True, np.full((self.size[1], self.size[0], 3), self.calls % 255, np.uint8)


def test_cli_run_releases_capture_writer_and_windows_on_disconnect(monkeypatch, tmp_path):
    from apps.cli import main as cli
    import core.live.stages as live_stages

    monkeypatch.setattr(
        pool_module,
        "ProcessCamera",
        functools.partial(capture_process.ProcessCamera, _factory=DisconnectingCliDriver),
    )
    before = {p.pid for p in mp.active_children()}

    class _Pipe:
        def next_timestamp_ms(self, **_kwargs):
            return 0

        def infer(self, frame, *, timestamp_ms):
            return None, []

        def close(self):
            pass

    class _Writer:
        def __init__(self):
            self.release_calls = 0

        def write(self, _frame):
            pass

        def release(self):
            self.release_calls += 1

    inputs, writers, destroyed = [], [], []
    cli_open = cli.open_input
    monkeypatch.setattr(
        cli, "open_input", lambda config: inputs.append(cli_open(config)) or inputs[-1]
    )
    monkeypatch.setattr(live_stages, "create_engine", lambda *_a, **_k: _Pipe())

    def open_writer(path, *, fps, size, rotation):  # 摄像头导出经录像 writer（D-31）写临时 AVI
        writers.append(_Writer())
        return writers[-1], Path(path), "MJPG"

    monkeypatch.setattr(cli, "open_recording_writer", open_writer)
    monkeypatch.setattr(cli.cv2, "destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.chdir(tmp_path)  # 片段的 capture.json 写在输出目录下，不留在仓库根目录

    with pytest.raises(RuntimeError, match="运行失败"):
        cli.run("0", show=False, out_path="unused.mp4")

    assert [w.release_calls for w in writers] == [1]
    assert destroyed == [True]
    assert not inputs[0].stream.claimed
    _eventually(lambda: {p.pid for p in mp.active_children()} == before, timeout=5.0)


def test_no_thread_left_running_after_service_close(service):
    _session(service, {PRIMARY: CaptureSpec(0)}, keep_warm=True)

    assert service.close(2.0)
    _eventually(
        lambda: not any(
            t.name.startswith("camera-warmup-") and t.is_alive() for t in threading.enumerate()
        )
    )


def test_capture_spec_device_id_validation_and_pool_forwarding():
    spec = CaptureSpec(0, 1920, 1080, expected_name="USB Cam", device_id=r"  \\?\USB#A  ")
    assert spec.device_id == r"\\?\usb#a"
    assert CaptureSpec(0, device_id="   ").device_id is None
    with pytest.raises(ValueError, match="device_id"):
        CaptureSpec(0, device_id=123)  # type: ignore[arg-type]

    seen = []

    def factory(
        index,
        *,
        width,
        height,
        stop_event,
        expected_name=None,
        expected_device_id=None,
        policy="prefer",
    ):
        seen.append((index, expected_name, expected_device_id, policy))
        return StreamingCapture(index, width=width, height=height)

    svc = CameraService(pool=CameraPool(factory, join_timeout=0.2))
    try:
        stream = svc.open_stream({PRIMARY: spec})
        stream.wait_ready(CancelToken())
        stream.claim(CancelToken())
        assert stream.camera_metadata(PRIMARY) == {
            "index": 0,
            "device_name": "USB Cam",
            "device_id": r"\\?\usb#a",
        }
        stream.close(keep_warm=True)
        # 硬件 ID 变化时规格不等，池不得复用旧预热句柄
        other = CaptureSpec(0, 1920, 1080, expected_name="USB Cam", device_id=r"\\?\usb#b")
        stream2 = svc.open_stream({PRIMARY: other})
        stream2.wait_ready(CancelToken())
        stream2.close(keep_warm=False)
    finally:
        svc.close(1.0)

    assert seen == [
        (0, "USB Cam", r"\\?\usb#a", "prefer"),
        (0, "USB Cam", r"\\?\usb#b", "prefer"),
    ]
