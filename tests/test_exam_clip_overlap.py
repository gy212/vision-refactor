# -*- coding: utf-8 -*-
"""考试裁剪重叠扫描与正面单帧预读的回归、边界与并发安全测试（Issue #95）。"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import core.pose.pair_extract as pair_extract
import core.workflows.exam.clip_scan as clip_scan
from core.foundation.tasks import Cancelled, CancelToken
from core.media import open_recording_writer, open_video
from core.media.video_source import DecodeOptions, Frame, VideoMeta, VideoOpenError
from core.recording import StepContext
from core.workflows import ExamClipStep, prepare_exam_pair


def _encode_indexed_frame(
    idx: int, *, active: bool = False, base_color: tuple[int, int, int] = (20, 20, 20)
) -> np.ndarray:
    frame = np.full((48, 64, 3), base_color, dtype=np.uint8)
    for bit in range(8):
        frame[0:8, bit * 8 : (bit + 1) * 8] = 255 if (idx >> bit) & 1 else 0
    if active:
        shift = (idx * 7) % 40
        frame[20:44, shift : shift + 20] = (220, 180, 40)
    return frame


def _write_mjpeg_avi(
    path: Path,
    count: int,
    *,
    fps: float = 30.0,
    active_range: tuple[int, int] = (0, 0),
    base_color: tuple[int, int, int] = (20, 20, 20),
) -> Path:
    writer, actual, _codec = open_recording_writer(path, fps=fps, size=(64, 48))
    for i in range(count):
        active = active_range[0] <= i < active_range[1]
        writer.write(_encode_indexed_frame(i, active=active, base_color=base_color))
    writer.release()
    return actual


def _write_mp4_pair(root: Path, front_n: int, side_n: int) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    front, side = root / "front.mp4", root / "side.mp4"
    for path, count, color in ((front, front_n, (15, 15, 15)), (side, side_n, (30, 30, 30))):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
        for i in range(count):
            writer.write(_encode_indexed_frame(i, active=(18 <= i < 45), base_color=color))
        writer.release()
    return front, side


def _video_pixel_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open_video(path) as source:
        for frame in source:
            digest.update(frame.bgr.tobytes())
    return digest.hexdigest()


def _clip_signature(result: Any) -> tuple[Any, ...]:
    return (
        result.trim_start,
        result.trim_end,
        result.front_frames,
        result.side_frames,
        tuple(result.warnings),
        result.meta,
        _video_pixel_sha256(result.front_path),
        _video_pixel_sha256(result.side_path),
    )


def _clip_worker_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("exam-clip/")]


def _assert_sources_clean(sources: Any) -> None:
    for src in sources:
        assert src.closed and not src.close_while_reading and not src.read_after_close
        assert len(src.reader_threads) <= 1
    assert not _clip_worker_threads()


def _make_ctx(
    seg_dir: Path,
    front: Path,
    side: Path,
    *,
    front_frames: int,
    side_frames: int,
    foreground_recording: Any = lambda: False,
) -> StepContext:
    return StepContext(
        segment_id=seg_dir.name,
        segment_dir=seg_dir,
        views=("front", "side"),
        sources={"front": front, "side": side},
        frames={"front": front_frames, "side": side_frames},
        errors={},
        stop_evt=threading.Event(),
        publish=lambda _s, _m: None,
        foreground_recording=foreground_recording,
    )


class _StrictTrackingSource:
    """严格检验单线程顺序读取、关闭前无在途访问、异常/取消与预读深度的虚拟视频源。"""

    def __init__(
        self,
        path: Path,
        frames: list[np.ndarray | None],
        *,
        fps: float = 30.0,
        end: int | None = None,
        delay_s: float = 0.0,
        fail_at: int | None = None,
        fail_exc: BaseException | None = None,
        on_read: Any = None,
    ) -> None:
        self.path = path
        self._frames = frames
        self._end = end
        self._delay_s = delay_s
        self._fail_at = fail_at
        self._fail_exc = fail_exc
        self._on_read = on_read
        h, w = next(((fr.shape[0], fr.shape[1]) for fr in frames if fr is not None), (48, 64))
        self.meta = VideoMeta(path, fps, fps, len(frames), w, h)
        self.closed = self.reading_active = self.close_while_reading = self.read_after_close = False
        self.reader_threads: set[int] = set()
        self.reader_daemons: list[bool] = []
        self.read_indices: list[int] = []

    def __enter__(self) -> "_StrictTrackingSource":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.reading_active:
            self.close_while_reading = True
        self.closed = True

    def __iter__(self):
        limit = len(self._frames) if self._end is None else min(len(self._frames), self._end + 1)
        for idx in range(limit):
            if self.closed:
                self.read_after_close = True
                raise AssertionError(f"{self.path.name} read after close at frame {idx}")
            self.reading_active = True
            try:
                self.reader_threads.add(threading.get_ident())
                self.reader_daemons.append(threading.current_thread().daemon)
                if self._delay_s > 0:
                    time.sleep(self._delay_s)
                if self._on_read is not None:
                    self._on_read(idx, self)
                if self._fail_at is not None and idx == self._fail_at:
                    raise (self._fail_exc or RuntimeError(f"decode error at {idx}"))
                self.read_indices.append(idx)
                yield Frame(idx, int(idx * 1000.0 / self.meta.fps), self._frames[idx], (64, 48))  # type: ignore[arg-type]
            finally:
                self.reading_active = False


@pytest.mark.parametrize(
    ("is_static", "use_pixel_energy"), [(False, True), (True, True), (False, False)]
)
def test_prepare_exam_pair_overlap_modes_match_serial_pixel_for_pixel(
    tmp_path: Path, is_static: bool, use_pixel_energy: bool
) -> None:
    front = _write_mjpeg_avi(
        tmp_path / "front.avi", 90, active_range=(20, 62), base_color=(15, 15, 15)
    )
    side = _write_mjpeg_avi(
        tmp_path / "side.avi", 85, active_range=(20, 62), base_color=(30, 30, 30)
    )
    modes = [
        ("serial", False, False),
        ("parallel", True, False),
        ("ahead", False, True),
        ("both", True, True),
    ]
    sigs = [
        _clip_signature(
            prepare_exam_pair(
                front,
                side,
                front_frames=90,
                side_frames=85,
                out_dir=tmp_path / f"out_{name}",
                use_pixel_energy=use_pixel_energy,
                is_static=is_static,
                parallel_scan=p_scan,
                read_ahead=r_ahead,
            )
        )
        for name, p_scan, r_ahead in modes
    ]
    assert all(sig == sigs[0] for sig in sigs[1:])
    assert not _clip_worker_threads()


def test_prepare_exam_pair_short_read_and_unequal_lengths_match_serial(tmp_path: Path) -> None:
    # 声明 202 帧，实际正面可读 164 帧、侧面可读 180 帧：两路均不得跳过真实解码
    front = _write_mjpeg_avi(
        tmp_path / "front_short.avi", 164, active_range=(22, 130), base_color=(18, 18, 18)
    )
    side = _write_mjpeg_avi(
        tmp_path / "side_short.avi", 180, active_range=(22, 130), base_color=(28, 28, 28)
    )

    for is_static, use_pixel_energy in ((False, True), (True, True), (False, False)):
        common = dict(
            front_frames=202,
            side_frames=202,
            use_pixel_energy=use_pixel_energy,
            is_static=is_static,
        )
        serial = prepare_exam_pair(
            front, side, out_dir=tmp_path / f"s_{is_static}_{use_pixel_energy}", **common
        )
        overlap = prepare_exam_pair(
            front,
            side,
            out_dir=tmp_path / f"o_{is_static}_{use_pixel_energy}",
            parallel_scan=True,
            read_ahead=True,
            **common,
        )
        assert _clip_signature(overlap) == _clip_signature(serial)
        assert overlap.meta["aligned_n"] == 164
        assert any("read_short: expected 202 got front=164 side=180" in w for w in overlap.warnings)

    # 非 MJPG MP4 同样保持逐帧像素与字段一致
    mp4_front, mp4_side = _write_mp4_pair(tmp_path / "mp4_src", 60, 52)
    serial_mp4 = prepare_exam_pair(
        mp4_front, mp4_side, front_frames=60, side_frames=52, out_dir=tmp_path / "mp4_serial"
    )
    overlap_mp4 = prepare_exam_pair(
        mp4_front,
        mp4_side,
        front_frames=60,
        side_frames=52,
        out_dir=tmp_path / "mp4_overlap",
        parallel_scan=True,
        read_ahead=True,
    )
    assert _clip_signature(overlap_mp4) == _clip_signature(serial_mp4)
    assert not _clip_worker_threads()


def test_exam_clip_step_respects_foreground_recording_and_resource_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front = _write_mjpeg_avi(tmp_path / "front.avi", 40, active_range=(10, 30))
    side = _write_mjpeg_avi(tmp_path / "side.avi", 40, active_range=(10, 30))
    recorded_calls: list[dict[str, Any]] = []

    def spy_clip(front_src: Path, side_src: Path, **kwargs: Any):
        recorded_calls.append(dict(kwargs))
        return prepare_exam_pair(front_src, side_src, **kwargs)

    for name, cpus, mem_gb, rec_flag, expected in (
        ("seg_ok", 8, 8.0, False, True),
        ("seg_rec", 16, 16.0, True, False),
        ("seg_cpu", 1, 8.0, False, False),
        ("seg_mem", 8, 0.5, False, False),
    ):
        monkeypatch.setattr(pair_extract, "process_available_cpus", lambda c=cpus: c)
        monkeypatch.setattr(pair_extract, "available_memory_gb", lambda m=mem_gb: m)
        ctx = _make_ctx(
            tmp_path / name,
            front,
            side,
            front_frames=40,
            side_frames=40,
            foreground_recording=lambda f=rec_flag: f,
        )
        ExamClipStep(clip=spy_clip).run(ctx, CancelToken())
        assert recorded_calls[-1]["parallel_scan"] is expected
        assert recorded_calls[-1]["read_ahead"] is expected

    # 旧签名与仅声明部分新参数的自定义 clip 不得触发 TypeError 被静默降级为 exam_clip_failed
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)
    legacy_seen: list[tuple[Path, Path, bool]] = []
    partial_seen: list[bool] = []

    def legacy_clip(
        f: Path,
        s: Path,
        *,
        front_frames: int,
        side_frames: int,
        out_dir: Path,
        cancel=None,
        is_static: bool = False,
    ):
        legacy_seen.append((f, s, is_static))
        return prepare_exam_pair(
            f,
            s,
            front_frames=front_frames,
            side_frames=side_frames,
            out_dir=out_dir,
            cancel=cancel,
            is_static=is_static,
        )

    def partial_clip(
        f: Path,
        s: Path,
        *,
        front_frames: int,
        side_frames: int,
        out_dir: Path,
        cancel=None,
        parallel_scan: bool = False,
    ):
        partial_seen.append(parallel_scan)
        return prepare_exam_pair(
            f,
            s,
            front_frames=front_frames,
            side_frames=side_frames,
            out_dir=out_dir,
            cancel=cancel,
            parallel_scan=parallel_scan,
        )

    ctx_legacy = _make_ctx(tmp_path / "seg_legacy", front, side, front_frames=40, side_frames=40)
    ExamClipStep(clip=legacy_clip, is_static=True).run(ctx_legacy, CancelToken())
    assert legacy_seen == [(front, side, True)]
    assert not any("exam_clip_failed" in note for note in ctx_legacy.notes)
    assert ctx_legacy.sources["front"] == tmp_path / "seg_legacy" / "front_exam.avi"
    assert ctx_legacy.sources["side"] == tmp_path / "seg_legacy" / "side_exam.avi"

    ctx_partial = _make_ctx(tmp_path / "seg_partial", front, side, front_frames=40, side_frames=40)
    ExamClipStep(clip=partial_clip).run(ctx_partial, CancelToken())
    assert partial_seen == [True]
    assert not any("exam_clip_failed" in note for note in ctx_partial.notes)


def test_exam_clip_overlap_barrier_bounded_concurrency_and_single_thread_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """固定宿主机资源配额，用 Barrier 证明正侧真重叠、单帧预读不越界且每个 reader 严格单线程读取。"""
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)

    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    front_frames = [_encode_indexed_frame(i, active=(6 <= i < 16)) for i in range(20)]
    side_frames = [_encode_indexed_frame(i, base_color=(30, 30, 30)) for i in range(20)]

    barrier = threading.Barrier(2, timeout=5.0)
    sources: dict[Path, _StrictTrackingSource] = {}
    front_reads_seen = 0
    front_consumed = 0
    max_ahead = 0
    front_lock = threading.Lock()
    frame1_prefetched = threading.Event()

    def on_front_read(idx: int, _src: _StrictTrackingSource) -> None:
        nonlocal front_reads_seen, max_ahead
        if idx == 0:
            barrier.wait()
        with front_lock:
            front_reads_seen += 1
            ahead = front_reads_seen - front_consumed
            max_ahead = max(max_ahead, ahead)
            if idx == 1:
                frame1_prefetched.set()

    def on_side_read(idx: int, _src: _StrictTrackingSource) -> None:
        if idx == 0:
            barrier.wait()

    def fake_open_video(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        if p == front_path:
            src = _StrictTrackingSource(p, front_frames, end=options.end, on_read=on_front_read)
        elif p == side_path:
            src = _StrictTrackingSource(p, side_frames, end=options.end, on_read=on_side_read)
        else:
            raise AssertionError(f"unexpected path {p}")
        sources[p] = src
        return src

    real_cvt = clip_scan.cv2.cvtColor

    def slow_cvt(img: np.ndarray, code: int) -> np.ndarray:
        nonlocal front_consumed
        if front_consumed == 0:
            assert frame1_prefetched.wait(2.0), (
                "front read-ahead should prefetch frame 1 during frame 0"
            )
        with front_lock:
            front_consumed += 1
        return real_cvt(img, code)

    monkeypatch.setattr(clip_scan, "open_video", fake_open_video)
    monkeypatch.setattr(clip_scan.cv2, "cvtColor", slow_cvt)

    energy, front_n, fps_f, size_f, side_n, fps_s, size_s = clip_scan.scan_exam_streams(
        front_path,
        side_path,
        20,
        use_pixel_energy=True,
        is_static=False,
        parallel_scan=True,
        read_ahead=True,
    )
    assert front_n == 20 and side_n == 20
    assert energy is not None and energy.size == 19
    assert fps_f == 30.0 and fps_s == 30.0 and size_f == (64, 48) and size_s == (64, 48)
    # 最多预读 1 帧（当前帧尚未消费完 + 预读下一帧 => 读数 - 已消费 <= 2；至少重叠达到 2）
    assert max_ahead == 2
    front_src = sources[front_path]
    side_src = sources[side_path]
    assert len(front_src.reader_threads) == 1
    assert len(side_src.reader_threads) == 1
    assert front_src.reader_threads != side_src.reader_threads
    assert all(front_src.reader_daemons) and all(side_src.reader_daemons)
    _assert_sources_clean((front_src, side_src))


def test_read_ahead_downgrades_to_sync_when_foreground_recording_starts_mid_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """正面预读中途前台突然开录时立即停止超前预读，且不更换读帧线程、输出与串行完全一致。"""
    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    frames = [_encode_indexed_frame(i, active=(4 <= i < 12)) for i in range(16)]
    recording = [False]
    reads_after_record: list[tuple[int, int]] = []
    consumed = [0]
    read_count = [0]
    lock = threading.Lock()
    sources: list[_StrictTrackingSource] = []

    def on_read(idx: int, _src: _StrictTrackingSource) -> None:
        with lock:
            read_count[0] += 1

    def fake_open_video(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        src = _StrictTrackingSource(Path(path), frames, end=options.end, on_read=on_read)
        sources.append(src)
        return src

    real_cvt = clip_scan.cv2.cvtColor

    def tracked_cvt(img: np.ndarray, code: int) -> np.ndarray:
        idx = consumed[0]
        if idx == 3:
            recording[0] = True
        if idx >= 5:
            time.sleep(0.01)
            with lock:
                reads_after_record.append((idx, read_count[0]))
        consumed[0] += 1
        return real_cvt(img, code)

    monkeypatch.setattr(clip_scan, "open_video", fake_open_video)
    serial_energy, serial_n, *_ = clip_scan.stream_energy_first_n(front_path, 16, read_ahead=False)

    sources.clear()
    read_count[0] = 0
    consumed[0] = 0
    monkeypatch.setattr(clip_scan.cv2, "cvtColor", tracked_cvt)
    overlap_energy, overlap_n, *_ = clip_scan.stream_energy_first_n(
        front_path,
        16,
        read_ahead=True,
        foreground_recording=lambda: recording[0],
    )
    assert overlap_n == serial_n == 16
    assert np.array_equal(overlap_energy, serial_energy)
    # 切换到录像中后（idx >= 5）：处理第 idx 帧时已读帧数恰等于 idx + 1（零在途超前预读）
    assert reads_after_record
    assert all(total_read == idx + 1 for idx, total_read in reads_after_record)
    _assert_sources_clean(sources[:1])

    # 入口已在前台录制中：direct prepare_exam_pair 也不启动任何额外线程
    sources.clear()
    monkeypatch.setattr(clip_scan.cv2, "cvtColor", real_cvt)
    main_tid = threading.get_ident()
    clip_scan.scan_exam_streams(
        front_path,
        side_path,
        10,
        use_pixel_energy=True,
        parallel_scan=True,
        read_ahead=True,
        foreground_recording=lambda: True,
    )
    assert len(sources) == 2
    assert all(src.reader_threads == {main_tid} for src in sources)
    assert not _clip_worker_threads()


@pytest.mark.parametrize("failing_view", ["front", "side"])
def test_parallel_scan_propagates_view_exception_closes_readers_and_leaks_no_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_view: str
) -> None:
    """正/侧任一路扫描异常（含打开失败与解码中途失败）均完整传播，收回线程后再关 reader，连续两次零泄漏。"""
    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    frames = [_encode_indexed_frame(i, active=True) for i in range(40)]
    out_dir = tmp_path / f"out_{failing_view}"

    for run_idx in range(2):
        opened: dict[Path, _StrictTrackingSource] = {}

        def fake_open_video(
            path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None
        ):
            p = Path(path)
            is_bad = (p == front_path and failing_view == "front") or (
                p == side_path and failing_view == "side"
            )
            if is_bad and run_idx == 0:
                raise VideoOpenError(p)
            src = _StrictTrackingSource(
                p,
                frames,
                end=options.end,
                delay_s=0.005,
                fail_at=3 if (is_bad and run_idx == 1) else None,
                fail_exc=RuntimeError(f"{failing_view}_decode_boom"),
            )
            opened[p] = src
            return src

        monkeypatch.setattr(clip_scan, "open_video", fake_open_video)
        expected_exc = VideoOpenError if run_idx == 0 else RuntimeError
        with pytest.raises(expected_exc):
            prepare_exam_pair(
                front_path,
                side_path,
                front_frames=40,
                side_frames=40,
                out_dir=out_dir,
                parallel_scan=True,
                read_ahead=True,
            )
        _assert_sources_clean(opened.values())
        assert not list(out_dir.glob("*_exam.*"))


def test_parallel_scan_cancel_and_none_frame_and_empty_source_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """取消、中途空帧（frame.bgr is None）与 0 帧视频均在关闭 reader 前收回线程，连续跑两次零残留。"""
    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    out_dir = tmp_path / "out_cancel"

    # 1. 扫描中途取消（连续跑两次）
    for _ in range(2):
        cancel = CancelToken()
        opened: list[_StrictTrackingSource] = []

        def on_front_read(idx: int, _src: _StrictTrackingSource) -> None:
            if idx == 4:
                cancel.cancel("app_close")

        def open_for_cancel(
            path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None
        ):
            p = Path(path)
            src = _StrictTrackingSource(
                p,
                [_encode_indexed_frame(i, active=True) for i in range(40)],
                end=options.end,
                delay_s=0.004,
                on_read=on_front_read if p == front_path else None,
            )
            opened.append(src)
            return src

        monkeypatch.setattr(clip_scan, "open_video", open_for_cancel)
        with pytest.raises(Cancelled):
            prepare_exam_pair(
                front_path,
                side_path,
                front_frames=40,
                side_frames=40,
                out_dir=out_dir,
                cancel=cancel,
                parallel_scan=True,
                read_ahead=True,
            )
        _assert_sources_clean(opened)
        assert not list(out_dir.glob("*_exam.*"))

    # 2. 正面中途遇到 frame.bgr is None：立刻停止且不超读后续帧，计数与串行一致
    frames_with_none: list[np.ndarray | None] = [
        _encode_indexed_frame(i, active=True) for i in range(6)
    ] + [None, _encode_indexed_frame(7)]
    side_ok = [_encode_indexed_frame(i) for i in range(10)]
    none_opened: list[_StrictTrackingSource] = []

    def open_with_none(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        src = _StrictTrackingSource(
            p, frames_with_none if p == front_path else side_ok, end=options.end
        )
        none_opened.append(src)
        return src

    monkeypatch.setattr(clip_scan, "open_video", open_with_none)
    serial_res = clip_scan.scan_exam_streams(
        front_path, side_path, 10, use_pixel_energy=True, parallel_scan=False, read_ahead=False
    )
    none_opened.clear()
    overlap_res = clip_scan.scan_exam_streams(
        front_path, side_path, 10, use_pixel_energy=True, parallel_scan=True, read_ahead=True
    )
    assert serial_res[1] == overlap_res[1] == 6
    assert serial_res[4] == overlap_res[4] == 10
    assert np.array_equal(serial_res[0], overlap_res[0])  # type: ignore[arg-type]
    front_none_src = next(s for s in none_opened if s.path == front_path)
    assert front_none_src.read_indices == list(range(7))  # 读到 index=6 的 None 即停，不读 index=7
    _assert_sources_clean(none_opened)

    # 3. 任一路 0 帧视频 -> 抛 RuntimeError("无法读取录制帧") 且零线程残留
    def open_empty(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        p = Path(path)
        return _StrictTrackingSource(p, [] if p == side_path else side_ok, end=options.end)

    monkeypatch.setattr(clip_scan, "open_video", open_empty)
    with pytest.raises(RuntimeError, match="无法读取录制帧"):
        prepare_exam_pair(
            front_path,
            side_path,
            front_frames=10,
            side_frames=10,
            out_dir=tmp_path / "out_empty",
            parallel_scan=True,
            read_ahead=True,
        )
    assert not _clip_worker_threads()


def test_read_ahead_waits_for_in_flight_next_before_closing_reader_and_precancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """确定性证明：工作线程正在 next() 解码下一帧时主线程取消或抛错，必等其退出后才关闭 reader。"""
    front_path = tmp_path / "front.avi"
    side_path = tmp_path / "side.avi"
    frames = [_encode_indexed_frame(i, active=True) for i in range(10)]
    events: list[str] = []
    worker_in_frame1 = threading.Event()

    class _OrderedCloseSource(_StrictTrackingSource):
        def close(self) -> None:
            events.append("close")
            super().close()

    def on_front_read(idx: int, src: _StrictTrackingSource) -> None:
        if idx == 1:
            events.append("next1_enter")
            worker_in_frame1.set()
            time.sleep(0.04)
            assert not src.closed, "reader closed while worker was still in next()"
            events.append("next1_exit")

    opened: list[_OrderedCloseSource] = []

    def fake_open(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        src = _OrderedCloseSource(Path(path), frames, end=options.end, on_read=on_front_read)
        opened.append(src)
        return src

    real_cvt = clip_scan.cv2.cvtColor

    def fail_while_worker_reads(img: np.ndarray, code: int) -> np.ndarray:
        assert worker_in_frame1.wait(2.0)
        raise RuntimeError("energy_boom")

    monkeypatch.setattr(clip_scan, "open_video", fake_open)
    monkeypatch.setattr(clip_scan.cv2, "cvtColor", fail_while_worker_reads)
    with pytest.raises(RuntimeError, match="energy_boom"):
        clip_scan.stream_energy_first_n(front_path, 10, read_ahead=True)
    assert events == ["next1_enter", "next1_exit", "close"]
    _assert_sources_clean(opened)

    # 预取消 token：全部 4 种并发/预读组合与静态路径均不打开视频、不启动线程
    monkeypatch.setattr(clip_scan.cv2, "cvtColor", real_cvt)
    monkeypatch.setattr(
        clip_scan,
        "open_video",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not open video")),
    )
    pre_cancel = CancelToken()
    pre_cancel.cancel("already_cancelled")
    for p_scan, r_ahead, static in (
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (False, False, True),
    ):
        with pytest.raises(Cancelled):
            prepare_exam_pair(
                front_path,
                side_path,
                front_frames=10,
                side_frames=10,
                out_dir=tmp_path / f"precancel_{p_scan}_{r_ahead}_{static}",
                cancel=pre_cancel,
                is_static=static,
                parallel_scan=p_scan,
                read_ahead=r_ahead,
            )
    assert not _clip_worker_threads()

    # cancel 透传至 open_video：VideoSource 底层在预读工作线程抛 Cancelled 时正常传播且收回后再关 reader
    passed_tokens: list[CancelToken | None] = []
    decode_cancel = CancelToken()
    cancel_sources: list[_StrictTrackingSource] = []

    def on_read_check_token(idx: int, _src: _StrictTrackingSource) -> None:
        if idx == 1:
            decode_cancel.cancel("decode_cancel")
            tok = passed_tokens[-1]
            assert tok is not None
            tok.raise_if_cancelled()

    def open_record_token(path: Path | str, options: DecodeOptions = DecodeOptions(), cancel=None):
        passed_tokens.append(cancel)
        src = _StrictTrackingSource(
            Path(path), frames, end=options.end, on_read=on_read_check_token
        )
        cancel_sources.append(src)
        return src

    monkeypatch.setattr(clip_scan, "open_video", open_record_token)
    with pytest.raises(Cancelled, match="decode_cancel"):
        clip_scan.stream_energy_first_n(front_path, 10, decode_cancel, read_ahead=True)
    assert passed_tokens == [decode_cancel]
    _assert_sources_clean(cancel_sources)


def test_force_finish_and_consecutive_double_runs_match_serial_without_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """全程动作（强制结束无尾空场）及连续两次重入裁剪：输出逐帧一致且零残留线程或临时文件。"""
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)

    front = _write_mjpeg_avi(
        tmp_path / "front_force.avi", 70, active_range=(0, 70), base_color=(16, 16, 16)
    )
    side = _write_mjpeg_avi(
        tmp_path / "side_force.avi", 70, active_range=(0, 70), base_color=(26, 26, 26)
    )
    serial = prepare_exam_pair(
        front, side, front_frames=70, side_frames=70, out_dir=tmp_path / "serial_force"
    )
    assert serial.trim_end >= 60  # 强制结束不吞末段动作

    same_out = tmp_path / "overlap_repeat"
    sigs = []
    for _ in range(2):
        res = prepare_exam_pair(
            front,
            side,
            front_frames=70,
            side_frames=70,
            out_dir=same_out,
            parallel_scan=True,
            read_ahead=True,
        )
        sigs.append(_clip_signature(res))
        assert not list(same_out.glob(".*.tmp.*"))
        assert not _clip_worker_threads()
    assert sigs[0] == sigs[1] == _clip_signature(serial)
