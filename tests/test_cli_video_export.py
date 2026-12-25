# -*- coding: utf-8 -*-
"""CLI 视频导出（文件顺序/并行路径与摄像头先录后绘路径）的统一 H.264 MP4 交付与故障恢复契约测试（Issue #116）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import apps.cli.main as cli_main
import core.live.stages as live_stages
import core.media.writer as media_writer
import core.pose.annotate as annotate_mod
import core.pose.parallel as pose_parallel
from core.live import InputFrames
from core.media import (
    PRIMARY,
    FrameQueue,
    is_h264_mp4,
    mp4_video_codecs,
    open_video,
    open_video_writer,
)
from core.recording import skeleton_engine
from tests.test_recording_worker import FakeFeed

_ENGINE = skeleton_engine("lite", False)
_H264_ENTRIES = frozenset({"avc1", "avc3"})


def _make_synthetic_video(
    path: Path,
    *,
    frames: int,
    fps: float = 15.0,
    size: tuple[int, int] = (64, 48),
) -> Path:
    """写出带逐帧递增亮度梯度的合成视频，用于真实解码与帧序校验。"""
    w, h = size
    writer, actual, _codec = open_video_writer(path, fps=fps, size=(w, h))
    try:
        for i in range(frames):
            level = 30 + int((i * 180) / max(1, frames - 1)) if frames > 1 else 100
            frame = np.full((h, w, 3), level, dtype=np.uint8)
            cv2.rectangle(frame, (4 + (i * 4) % 24, 10), (16 + (i * 4) % 24, 30), (20, 220, 40), -1)
            writer.write(frame)
    finally:
        writer.release()
    return actual


def _decode_frames(path: Path) -> list[np.ndarray]:
    with open_video(path) as source:
        return [frame.bgr.copy() for frame in source]


def _temp_artifacts_in(directory: Path) -> list[Path]:
    found: list[Path] = []
    if not directory.exists():
        return found
    for path in directory.iterdir():
        if not path.is_file():
            continue
        name = path.name
        if (
            name.startswith("_tmp_")
            or name.endswith(".tmp.mp4")
            or name.endswith(".raw.avi")
            or path.suffix.lower() == ".avi"
        ):
            found.append(path)
    return found


def _assert_h264_delivered(delivered: Path, *, expected_frames: int) -> list[np.ndarray]:
    assert delivered.is_file() and delivered.stat().st_size > 0
    codecs = mp4_video_codecs(delivered)
    assert any(tag in _H264_ENTRIES for tag in codecs), f"期望 H.264 样本条目，实际={codecs}"
    assert "mp4v" not in codecs
    assert is_h264_mp4(delivered)
    decoded = _decode_frames(delivered)
    assert len(decoded) == expected_frames
    assert _temp_artifacts_in(delivered.parent) == []
    return decoded


class _FakePoseEngine:
    """确定性无模型假引擎：支持实时推理（infer）与录后成片（annotate），并在左上角绘制高光标记。"""

    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.calls = 0
        self.closed = False

    def next_timestamp_ms(self, **_kwargs) -> int:
        return self.calls * 33

    def infer(self, frame: np.ndarray, *, timestamp_ms: int | None = None):
        self.calls += 1
        if self.fail_on_call is not None and self.calls >= self.fail_on_call:
            raise RuntimeError("fake pose infer failed")
        return None, []

    def annotate(
        self,
        frame: np.ndarray,
        *,
        timestamp_ms: int | None = None,
        in_place: bool = False,
        classify_actions: bool = True,
    ):
        self.calls += 1
        if self.fail_on_call is not None and self.calls >= self.fail_on_call:
            raise RuntimeError("fake pose annotate failed")
        out = frame if in_place else frame.copy()
        out[:12, :12] = 250
        return out, []

    def close(self) -> None:
        self.closed = True


class _ZeroFrameFileInput:
    """视频文件形态的 0 帧输入替身：打开成功但首帧即 EOF。"""

    is_file = True
    roles = (PRIMARY,)

    def wait_ready(self, cancel):
        return {}

    def first_cursor(self):
        return {}

    def snapshot(self, after):
        return None

    def start(self, cancel):
        return None

    def actual_sizes(self):
        return {PRIMARY: (64, 48)}

    def fps(self):
        return 15.0

    def total_frames(self):
        return 0

    def read(self, cancel):
        return None

    def capture_feed(self):
        return None

    def close(self, *, keep_warm):
        return None


class _ClosedVideoWriter:
    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        pass


def _force_avi_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """强制 OpenCV 对 ``.mp4`` 返回未打开句柄，确保各平台稳定走 AVI 回退与 ffmpeg 转码链路。"""
    real_vw = media_writer.cv2.VideoWriter

    def fake_vw(path: str, *args, **kwargs):
        if Path(path).suffix.lower() == ".mp4":
            return _ClosedVideoWriter()
        return real_vw(path, *args, **kwargs)

    monkeypatch.setattr(media_writer.cv2, "VideoWriter", fake_vw)


class _ObservedFeed:
    """包装 ``FakeFeed``，通过公开 ``FrameQueue.accepted`` 观测录制订阅端已收到的帧数。"""

    def __init__(self, inner: FakeFeed) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._taps: list[FrameQueue] = []

    def subscribe(self, role, capacity, *, watermark=None) -> FrameQueue:
        tap = self._inner.subscribe(role, capacity, watermark=watermark)
        with self._lock:
            self._taps.append(tap)
        return tap

    def unsubscribe(self, role, tap: FrameQueue) -> None:
        self._inner.unsubscribe(role, tap)

    def failure(self, role):
        return self._inner.failure(role)

    def has_subscribers(self) -> bool:
        with self._lock:
            return bool(self._taps)

    def accepted_frames(self) -> int:
        with self._lock:
            taps = tuple(self._taps)
        return sum(tap.accepted for tap in taps)

    def close(self) -> None:
        self._inner.close()


class _FakeCameraInput:
    """摄像头输入替身：内置 ``FakeFeed`` 供录制线程实时录屏，首次 ``read()`` 后才计停并确认录制已收帧。"""

    is_file = False
    roles = (PRIMARY,)

    def __init__(
        self,
        *,
        shape: tuple[int, int, int] = (48, 64, 3),
        duration_s: float = 0.3,
        min_frames: int = 8,
        min_feed_frames: int = 8,
        max_wait_s: float = 5.0,
    ):
        self._shape = shape
        self._duration_s = duration_s
        self._min_frames = min_frames
        self._min_feed_frames = min_feed_frames
        self._max_wait_s = max_wait_s
        self._feed = _ObservedFeed(FakeFeed(roles=(PRIMARY,), fps=30.0, shape=shape))
        self._started = False
        self._first_read_at: float | None = None
        self._baseline_feed_frames = 0
        self._reads = 0
        self.closed = False

    def wait_ready(self, cancel):
        return {}

    def first_cursor(self):
        return {}

    def snapshot(self, after):
        return None

    def start(self, cancel):
        # 不在 start() 开启倒计时：SessionRunner 随后才执行 begin_session()（含录制线程首帧预热），
        # 倒计时与收帧确认推迟到首次 read()，避免高负载环境下启动偏慢导致 0 帧退出。
        self._started = True
        self._first_read_at = None
        self._baseline_feed_frames = 0
        self._reads = 0

    def actual_sizes(self):
        return {PRIMARY: (self._shape[1], self._shape[0])}

    def fps(self):
        return 30.0

    def total_frames(self):
        return 0

    def read(self, cancel):
        assert self._started
        if cancel.cancelled:
            return None
        now = time.monotonic()
        if self._first_read_at is None:
            self._first_read_at = now
            self._baseline_feed_frames = self._feed.accepted_frames()
        elapsed = now - self._first_read_at
        feed_ready = (
            not self._feed.has_subscribers()
            or (self._feed.accepted_frames() - self._baseline_feed_frames) >= self._min_feed_frames
        )
        if (
            self._reads >= self._min_frames and elapsed >= self._duration_s and feed_ready
        ) or elapsed >= self._max_wait_s:
            return None
        time.sleep(0.03)
        self._reads += 1
        return InputFrames({PRIMARY: np.full(self._shape, 60, dtype=np.uint8)})

    def capture_feed(self):
        return self._feed

    def close(self, *, keep_warm):
        self.closed = True
        self._feed.close()


def _patch_fake_engines(monkeypatch: pytest.MonkeyPatch, *, fail_on_call: int | None = None):
    monkeypatch.setattr(
        live_stages,
        "create_engine",
        lambda _spec, **_kw: _FakePoseEngine(fail_on_call=fail_on_call),
    )
    monkeypatch.setattr(
        pose_parallel,
        "create_engine",
        lambda _spec, **_kw: _FakePoseEngine(fail_on_call=fail_on_call),
    )
    monkeypatch.setattr(
        annotate_mod,
        "create_engine",
        lambda _spec, **_kw: _FakePoseEngine(fail_on_call=fail_on_call),
    )
    monkeypatch.setattr(cli_main.cv2, "destroyAllWindows", lambda: None)


def _record_camera_raw(tmp_path: Path) -> tuple[cli_main.CliExport, Path, Path, int]:
    """用摄像头替身跑完实时原始录像阶段，返回 ``(export, target_mp4, raw_avi, raw_frames)``。"""
    out = tmp_path / "cam_out.mp4"
    export = cli_main.CliExport(str(out), _ENGINE)
    feed = _ObservedFeed(FakeFeed(roles=(PRIMARY,), fps=30.0, shape=(48, 64, 3)))
    try:
        export.begin_session({"front": (64, 48)}, 30.0, feed=feed)
        baseline = feed.accepted_frames()
        started_at = time.monotonic()
        deadline = started_at + 5.0
        while time.monotonic() < deadline and export.error is None:
            if feed.accepted_frames() - baseline >= 8 and time.monotonic() - started_at >= 0.25:
                break
            time.sleep(0.02)
        export.close_session()
    finally:
        feed.close()
    raw = out.with_name(".cam_out.raw.avi")
    assert export.error is None and raw.is_file()
    raw_frames = len(_decode_frames(raw))
    assert raw_frames > 0
    return export, out, raw, raw_frames


# --------------------------------------------------------------------------- #
# 文件输入导出路径（顺序 / 并行 / 异常边界）
# --------------------------------------------------------------------------- #


def test_cli_file_export_sequential_delivers_h264_mp4_without_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    src = _make_synthetic_video(tmp_path / "input.avi", frames=6, fps=15.0)
    out = tmp_path / "export" / "seq_out.mp4"

    cli_main.run(str(src), show=False, out_path=str(out))

    decoded = _assert_h264_delivered(out, expected_frames=6)
    assert decoded[0].shape == (48, 64, 3)


def test_cli_file_export_parallel_workers_delivers_h264_mp4_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    src = _make_synthetic_video(tmp_path / "input.avi", frames=8, fps=15.0)
    out = tmp_path / "export" / "par_out.mp4"

    cli_main.run_parallel(str(src), show=False, out_path=str(out), workers=2)

    decoded = _assert_h264_delivered(out, expected_frames=8)
    # 采样右下角无 HUD/矩形遮挡区域验证帧序单调递增
    means = [float(frame[32:44, 44:60].mean()) for frame in decoded]
    assert means == sorted(means) and means[-1] > means[0] + 100.0


def test_cli_file_export_transcode_failure_preserves_existing_target_and_cleans_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    src = _make_synthetic_video(tmp_path / "input.avi", frames=5, fps=15.0)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing = out_dir / "keep.mp4"
    existing.write_bytes(b"KEEP_EXISTING_MP4")

    _force_avi_fallback(monkeypatch)
    monkeypatch.setattr(
        media_writer, "ffmpeg_executable", lambda: str(tmp_path / "missing-ffmpeg-bin")
    )

    with pytest.raises(RuntimeError, match="视频导出失败") as exc_info:
        cli_main.run(str(src), show=False, out_path=str(existing))

    assert "转码失败" in str(exc_info.value)
    assert existing.read_bytes() == b"KEEP_EXISTING_MP4"
    assert not existing.with_suffix(".avi").exists()
    assert _temp_artifacts_in(out_dir) == []


def test_cli_file_export_session_failure_aborts_writer_and_cleans_staging_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch, fail_on_call=2)
    src = _make_synthetic_video(tmp_path / "input.avi", frames=6, fps=15.0)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing = out_dir / "target.mp4"
    existing.write_bytes(b"ORIGINAL_TARGET")

    with pytest.raises(RuntimeError, match="运行失败"):
        cli_main.run(str(src), show=False, out_path=str(existing))

    assert existing.read_bytes() == b"ORIGINAL_TARGET"
    assert _temp_artifacts_in(out_dir) == []


def test_cli_file_export_zero_frames_fails_cleanly_without_corrupt_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    monkeypatch.setattr(cli_main, "open_input", lambda _source: _ZeroFrameFileInput())
    out_dir = tmp_path / "out"
    out = out_dir / "empty.mp4"

    with pytest.raises(RuntimeError, match="视频导出失败"):
        cli_main.run("zero.mp4", show=False, out_path=str(out))

    assert not out.exists()
    assert _temp_artifacts_in(out_dir) == []


def test_cli_file_export_normalizes_non_mp4_suffix_and_creates_parent_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    src = _make_synthetic_video(tmp_path / "input.avi", frames=5, fps=15.0)
    requested = tmp_path / "nested" / "sub" / "clip.avi"

    cli_main.run(str(src), show=False, out_path=str(requested))

    delivered = requested.with_suffix(".mp4")
    assert not requested.exists()
    _assert_h264_delivered(delivered, expected_frames=5)


def test_cli_export_discard_is_idempotent_and_preserves_camera_raw(tmp_path: Path) -> None:
    file_out = tmp_path / "file_dir" / "aborted.mp4"
    file_export = cli_main.CliExport(str(file_out), _ENGINE)
    file_export.begin_session({"front": (64, 48)}, 15.0, feed=None)
    file_export.write({"front": np.full((48, 64, 3), 90, dtype=np.uint8)})
    file_export.close_session()
    assert _temp_artifacts_in(file_out.parent)  # close_session 保留暂存待 finish 或 discard

    file_export.discard()
    file_export.discard()  # 幂等
    file_export.finish(progress=False)  # 已丢弃后 finish 为空操作
    assert file_export.error is None and file_export.delivered_path is None
    assert not file_out.exists() and _temp_artifacts_in(file_out.parent) == []

    cam_dir = tmp_path / "cam_dir"
    cam_export, _cam_out, raw, raw_frames = _record_camera_raw(cam_dir)
    cam_export.discard()
    cam_export.discard()
    assert raw.is_file() and len(_decode_frames(raw)) == raw_frames


# --------------------------------------------------------------------------- #
# 摄像头先录后绘导出路径（正常交付 + 故障保留原始录像）
# --------------------------------------------------------------------------- #


def test_cli_camera_run_end_to_end_delivers_h264_mp4_and_removes_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """经 ``cli_main.run("0", out_path=...)`` 完整跑通摄像头先录后绘、H.264 转码交付与临时件清理。"""
    _patch_fake_engines(monkeypatch)
    cam = _FakeCameraInput(shape=(48, 64, 3), duration_s=0.3)
    monkeypatch.setattr(cli_main, "open_input", lambda _source: cam)
    out = tmp_path / "live_out.mp4"

    cli_main.run("0", show=False, out_path=str(out))

    assert cam.closed
    assert out.is_file() and out.stat().st_size > 0
    codecs = mp4_video_codecs(out)
    assert any(tag in _H264_ENTRIES for tag in codecs) and "mp4v" not in codecs
    decoded = _decode_frames(out)
    assert len(decoded) > 0
    # 确认录后成片确实经过 annotate_video 绘制了左上角高光块
    assert float(decoded[0][:12, :12].mean()) > 200.0
    assert _temp_artifacts_in(tmp_path) == []


def test_cli_camera_export_finish_matches_raw_frame_count_and_cleans_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    export, out, raw, raw_frames = _record_camera_raw(tmp_path)

    export.finish(progress=False)

    assert export.error is None
    assert export.delivered_path == out
    assert not raw.exists()
    decoded = _assert_h264_delivered(out, expected_frames=raw_frames)
    assert float(decoded[0][:12, :12].mean()) > 200.0


def test_cli_camera_export_render_failure_preserves_raw_and_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch, fail_on_call=2)
    export, out, raw, raw_frames = _record_camera_raw(tmp_path)
    out.write_bytes(b"PREVIOUS_DELIVERED_MP4")

    export.finish(progress=False)

    assert export.delivered_path is None
    assert export.error is not None
    assert "骨架成片失败" in export.error and str(raw) in export.error
    assert raw.is_file() and len(_decode_frames(raw)) == raw_frames
    assert out.read_bytes() == b"PREVIOUS_DELIVERED_MP4"
    # 仅保留原始录像，不得残留暂存件
    assert _temp_artifacts_in(tmp_path) == [raw]


def test_cli_camera_export_transcode_failure_preserves_raw_and_blocks_avi_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_engines(monkeypatch)
    export, out, raw, raw_frames = _record_camera_raw(tmp_path)
    out.write_bytes(b"PREVIOUS_DELIVERED_MP4")

    # 原始录像已落盘，再强制 OpenCV 回退 AVI 并将转码期 ffmpeg 置为不可用
    _force_avi_fallback(monkeypatch)
    monkeypatch.setattr(
        media_writer, "ffmpeg_executable", lambda: str(tmp_path / "missing-ffmpeg-bin")
    )

    export.finish(progress=False)

    assert export.delivered_path is None
    assert export.error is not None
    assert (
        "骨架成片失败" in export.error and "转码失败" in export.error and str(raw) in export.error
    )
    assert raw.is_file() and len(_decode_frames(raw)) == raw_frames
    assert out.read_bytes() == b"PREVIOUS_DELIVERED_MP4"
    assert not out.with_suffix(".avi").exists()
    assert _temp_artifacts_in(tmp_path) == [raw]


def test_cli_camera_export_rejects_non_h264_mp4v_artifact_and_preserves_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """即使下游写出非 H.264（mp4v）MP4 且未传编码标签，也须按容器样本条目拦截并保留原始录像。"""
    export, out, raw, raw_frames = _record_camera_raw(tmp_path)

    def write_mp4v(_raw, work, _engine, *, progress):
        writer = cv2.VideoWriter(str(work), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
        assert writer.isOpened()
        try:
            for val in (40, 80, 120):
                writer.write(np.full((48, 64, 3), val, dtype=np.uint8))
        finally:
            writer.release()
        assert mp4_video_codecs(work) == ("mp4v",)
        return Path(work), "", 3

    monkeypatch.setattr(cli_main, "annotate_video", write_mp4v)

    export.finish(progress=False)

    assert export.delivered_path is None
    assert export.error is not None
    assert "骨架成片失败" in export.error and "H.264" in export.error and str(raw) in export.error
    assert raw.is_file() and len(_decode_frames(raw)) == raw_frames
    assert not out.exists()
    assert _temp_artifacts_in(tmp_path) == [raw]
