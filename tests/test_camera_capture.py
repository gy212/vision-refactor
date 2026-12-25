"""真实 spawn + 模拟驱动：不访问摄像头，覆盖原生阻塞和重开。"""

import multiprocessing as mp
import threading
import time

import numpy as np
import pytest

from core.media.camera import capture_process as camera_capture
from core.media.camera import devices


class FakeCapture:
    def __init__(self, index, **kwargs):
        self.index = index
        self.calls = 0
        if index == 1:
            time.sleep(60)  # 模拟 native open 永不返回

    def get(self, prop):
        return 30

    def read(self):
        self.calls += 1
        if self.calls > 1 and self.index == 2:
            time.sleep(60)  # 模拟 native read 永不返回
        if self.calls > 1 and self.index == 4:
            raise RuntimeError("(-215:Assertion failed) _step >= minstep in cv::Mat::Mat")
        # 负 stride 只用于检查跨进程输出必定是独立连续数组；截断到 uint8 上限避免后台连续采集溢出。
        return True, np.full((3, 4, 3), min(self.calls, 255), np.uint8)[:, ::-1]

    def release(self):
        if self.index == 3:
            time.sleep(60)  # 模拟 native release 卡死


class HealthyCapture(FakeCapture):
    def __init__(self, index, **kwargs):
        super().__init__(0, **kwargs)


class PacedRampCapture:
    """按固定节拍输出递增纯色帧，用于验证后台流水线采集与慢消费者取最新帧。"""

    def __init__(self, index, *, width=64, height=48):
        self.width = width
        self.height = height
        self.calls = 0

    def get(self, prop):
        return 30

    def read(self):
        self.calls += 1
        if self.calls > 1:
            time.sleep(0.01)
        value = ((self.calls - 1) % 250) + 1
        return True, np.full((self.height, self.width, 3), value, np.uint8)

    def release(self):
        pass


class FastUniformCapture:
    """全速输出大尺寸纯色帧，验证主进程慢读时不会读到撕裂帧。"""

    def __init__(self, index, *, width=320, height=240):
        self.width = width
        self.height = height
        self.calls = 0

    def get(self, prop):
        return 60

    def read(self):
        self.calls += 1
        value = ((self.calls - 1) % 250) + 1
        return True, np.full((self.height, self.width, 3), value, np.uint8)

    def release(self):
        pass


def test_frames_own_memory_and_capture_can_reopen():
    for _ in range(2):
        camera = camera_capture.ProcessCamera(0, _factory=FakeCapture)
        try:
            _, first = camera.read()
            _, second = camera.read()
            assert first.flags.c_contiguous and first.flags.owndata
            assert second.flags.c_contiguous and second.flags.owndata
            assert np.all(first == 1)
            assert int(second[0, 0, 0]) >= 2 and np.all(second == second[0, 0, 0])
            assert (camera.get(3), camera.get(4)) == (4, 3)
        finally:
            camera.release()
        assert not camera.isOpened()


def test_ring_buffer_allocates_three_slots():
    camera = camera_capture.ProcessCamera(0, width=64, height=48, _factory=FakeCapture)
    try:
        assert len(camera._buffer) == 3 * 1920 * 1080 * 3
    finally:
        camera.release()


def test_continuous_background_capture_delivers_freshest_frame():
    camera = camera_capture.ProcessCamera(0, width=64, height=48, _factory=PacedRampCapture)
    try:
        ok1, first, ts1 = camera.read_with_time()
        assert ok1 and np.all(first == 1)
        # 主进程暂停期间，子进程持续在后台采集并覆盖最旧未读槽；恢复后直接拿到最新完成帧。
        time.sleep(0.08)
        t0 = time.monotonic()
        ok2, latest, ts2 = camera.read_with_time()
        elapsed = time.monotonic() - t0
        assert ok2 and latest.flags.c_contiguous and latest.flags.owndata
        assert int(latest[0, 0, 0]) >= 3 and np.all(latest == latest[0, 0, 0])
        assert ts2 > ts1
        assert elapsed < 0.05
    finally:
        camera.release()


def test_slow_parent_never_observes_torn_frames():
    camera = camera_capture.ProcessCamera(0, width=320, height=240, _factory=FastUniformCapture)
    try:
        for _ in range(12):
            ok, frame, _ = camera.read_with_time()
            assert ok and frame.flags.c_contiguous and frame.flags.owndata
            assert frame.shape == (240, 320, 3)
            assert np.all(frame == frame[0, 0, 0])
            time.sleep(0.005)
    finally:
        camera.release()


@pytest.mark.parametrize("index", [2, 4])
def test_read_hang_or_stride_error_reaps_process_and_allows_reopen(index):
    camera = camera_capture.ProcessCamera(index, read_timeout=0.2, _factory=FakeCapture)
    pid = camera._process.pid
    camera.read()  # 已验证的首帧
    try:
        with pytest.raises((TimeoutError, RuntimeError)):
            camera.read()
        assert not camera.isOpened()
        assert pid not in {child.pid for child in mp.active_children()}
        recovered = camera_capture.ProcessCamera(index, _factory=HealthyCapture)
        try:
            assert recovered.read()[0]
        finally:
            recovered.release()
    finally:
        camera.release()


def test_cancel_blocked_open_reaps_child():
    stop = threading.Event()
    before = {p.pid for p in mp.active_children()}
    timer = threading.Timer(0.8, stop.set)
    timer.start()
    try:
        with pytest.raises(RuntimeError, match="取消"):
            camera_capture.ProcessCamera(1, stop_event=stop, _factory=FakeCapture)
        assert {p.pid for p in mp.active_children()} == before
    finally:
        timer.cancel()


def test_blocked_release_is_bounded_and_idempotent():
    camera = camera_capture.ProcessCamera(3, _factory=FakeCapture)
    pid = camera._process.pid
    started = time.monotonic()
    camera.release()
    camera.release()
    assert time.monotonic() - started < 3
    assert not camera.isOpened()
    assert pid not in {child.pid for child in mp.active_children()}


def test_native_stride_failure_retries_format_before_exposing_capture(monkeypatch):
    import cv2

    opened = []

    class FormatCapture:
        def __init__(self, index, backend):
            self.fail = not opened
            self.released = False
            self.settings = []
            opened.append(self)

        def isOpened(self):
            return True

        def set(self, prop, value):
            self.settings.append((prop, value))

        def read(self):
            if self.fail:
                raise cv2.error("(-215:Assertion failed) _step >= minstep in cv::Mat::Mat")
            return True, np.zeros((2, 3, 3), np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", FormatCapture)
    monkeypatch.setattr(camera_capture, "backend_candidates", lambda index: [(cv2.CAP_MSMF, index)])
    cap, first = camera_capture._open_native(0, 1920, 1080)
    assert opened[0].released and cap is opened[1]
    assert all((cv2.CAP_PROP_FRAME_WIDTH, 1920) in c.settings for c in opened)
    assert first.flags.c_contiguous
    cap.release()


def test_transient_empty_frames_do_not_end_session(monkeypatch):
    class StartupCapture:
        calls = 0

        def read(self):
            self.calls += 1
            if self.calls < 3:
                return False, None
            return True, np.zeros((2, 3, 3), np.uint8)

    monkeypatch.setattr(camera_capture.time, "sleep", lambda _: None)
    capture = StartupCapture()
    assert camera_capture._read_frame(capture).shape == (2, 3, 3)
    assert capture.calls == 3


def test_ambiguous_camera_names_never_fall_back_to_another_index(monkeypatch):
    import cv2

    monkeypatch.setattr(devices, "media_foundation_names", lambda: ["USB Camera", "USB Camera"])
    assert list(devices.backend_candidates(1)) == [(cv2.CAP_MSMF, 1)]


def test_process_pair_survives_warmup_thread_handoff_and_reopens():
    from core.media.camera import CameraPool, CaptureSpec

    def factory(index, *, width, height, stop_event):
        return camera_capture.ProcessCamera(
            index, width=width, height=height, stop_event=stop_event, _factory=HealthyCapture
        )

    pool = CameraPool(capture_factory=factory, join_timeout=0.1)
    try:
        for size in ((1280, 720), (1920, 1080)):
            specs = (CaptureSpec(0, *size), CaptureSpec(1, *size))
            pool.wait_pair(*specs, timeout=10, stop_event=threading.Event())
            leases = pool.claim_pair(*specs, timeout=3)
            try:
                # claim 已设置预热 stop_event；新线程接管后仍须能正常读帧。
                for lease in leases:
                    assert lease.read()[0]
                    assert pool.device_busy(lease.spec.index)
            finally:
                for lease in leases:
                    lease.release()
            assert not pool.device_busy(0) and not pool.device_busy(1)
    finally:
        pool.close()


def test_tk_preview_student_switch_with_process_cameras(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    from apps.tk import self_check
    from apps.tk import app as tk_app
    from apps.tk.controllers import cameras, recording
    from core.foundation import paths

    monkeypatch.setattr(cameras.CameraController, "start_enumeration", lambda self: None)
    monkeypatch.setattr(paths, "outputs_dir", lambda: tmp_path)
    monkeypatch.setattr(recording, "outputs_dir", lambda: tmp_path)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display is unavailable: {exc}")
    root.withdraw()
    app = None
    try:
        app = tk_app.DesktopApp(root)
        root.update()
        self_check.check_camera_mode_switch(app, root)
    finally:
        if app is not None:
            app.close()
        try:
            root.destroy()
        except tk.TclError:
            pass
