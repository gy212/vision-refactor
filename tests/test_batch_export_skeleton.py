# -*- coding: utf-8 -*-
"""``batch/batch_export_skeleton.py`` 统一 H.264 MP4 骨架视频导出契约回归测试（Issue #116）。"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from batch import batch_export_skeleton as bes
from core.foundation import load_npz, npz_meta
from core.media import (
    VideoExportError,
    VideoMeta,
    ffmpeg_executable,
    is_h264_mp4,
    mp4_video_codecs,
    open_video,
)
from core.media import writer as media_writer
from core.pose import extract as extract_mod

_FIXTURE_NPZ = Path(__file__).resolve().parent / "fixtures" / "pose33_v3" / "student_raw.npz"


def _has_real_ffmpeg() -> bool:
    exe = ffmpeg_executable()
    return Path(exe).is_file() or shutil.which(exe) is not None


def _write_synthetic_avi(
    path: Path,
    frame_count: int,
    *,
    size: tuple[int, int] = (64, 48),
    fps: float = 15.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened(), f"无法写出合成测试视频：{path}"
    try:
        for idx in range(frame_count):
            frame = np.full((size[1], size[0], 3), (idx * 35 + 20) % 240, dtype=np.uint8)
            frame[:8, :8] = (20, 40 + idx * 20, 220)
            writer.write(frame)
    finally:
        writer.release()
    return path


class _DeterministicPoseEngine:
    """确定性假姿态引擎：第 2 帧模拟未检出，其余帧回放 fixture 关键点。"""

    def __init__(
        self,
        *,
        fail_on_frame: int | None = None,
        wait_before_frame: tuple[int, threading.Event, float] | None = None,
        on_wait_result: list[bool] | None = None,
    ) -> None:
        self._raw = np.load(_FIXTURE_NPZ, allow_pickle=True)["landmarks"]
        self._fail_on_frame = fail_on_frame
        self._wait_before_frame = wait_before_frame
        self._on_wait_result = on_wait_result
        self._index = 0

    def infer(self, _frame, *, timestamp_ms):
        idx = self._index
        if self._wait_before_frame is not None and idx == self._wait_before_frame[0]:
            _, gate_evt, timeout_s = self._wait_before_frame
            reached = gate_evt.wait(timeout=timeout_s)
            if self._on_wait_result is not None:
                self._on_wait_result.append(reached)
        self._index += 1
        if self._fail_on_frame is not None and idx == self._fail_on_frame:
            raise RuntimeError(f"pose inference boom at frame {idx}")
        if idx == 1:
            return None, []
        row = self._raw[idx % len(self._raw)]
        return [
            SimpleNamespace(
                x=float(pt[0]),
                y=float(pt[1]),
                z=float(pt[2]),
                visibility=float(pt[3]),
            )
            for pt in row
        ], []

    def close(self) -> None:
        pass


class _ClosedVideoWriter:
    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        pass


def _force_avi_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """强制 OpenCV 仅回退 AVI，保证测试在各平台稳定走 L1 ffmpeg H.264 转码链路。"""
    real_vw = media_writer.cv2.VideoWriter

    def fake_vw(path: str, fourcc: int, fps: float, size: tuple[int, int]):
        if Path(path).suffix.lower() == ".mp4":
            return _ClosedVideoWriter()
        return real_vw(path, fourcc, fps, size)

    monkeypatch.setattr(media_writer.cv2, "VideoWriter", fake_vw)


def _temp_artifacts_under(root: Path) -> list[Path]:
    return [
        p
        for p in root.rglob("*")
        if p.is_file()
        and (
            p.suffix.lower() == ".avi"
            or p.name.startswith("_tmp_")
            or p.name.endswith(".tmp.mp4")
            or p.name.endswith(".tmp.avi")
        )
    ]


def _assert_exported_item(
    video_path: Path,
    expected_frames: int,
    row: dict[str, str],
    *,
    src_dir: Path,
    out_dir: Path,
) -> None:
    rel_dir = video_path.parent.relative_to(src_dir)
    expected_npz = out_dir / rel_dir / f"{video_path.stem}_pose33_full.npz"
    expected_mp4 = out_dir / rel_dir / f"{video_path.stem}_skeleton_full.mp4"

    assert Path(row["skeleton_npz"]) == expected_npz
    assert Path(row["skeleton_video"]) == expected_mp4
    assert expected_npz.is_file()
    assert expected_mp4.is_file() and expected_mp4.stat().st_size > 0

    codecs = mp4_video_codecs(expected_mp4)
    assert any(tag in {"avc1", "avc3"} for tag in codecs), codecs
    assert "mp4v" not in codecs
    assert is_h264_mp4(expected_mp4)

    with open_video(expected_mp4) as decoded_source:
        decoded_frames = [frame.bgr for frame in decoded_source]
    assert len(decoded_frames) == expected_frames
    assert all(img.shape == (48, 64, 3) for img in decoded_frames)

    npz_data = load_npz(expected_npz)
    meta = npz_meta(npz_data)
    assert npz_data["landmarks"].shape == (expected_frames, 33, 4)
    assert meta["skeleton_video"] == str(expected_mp4)


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
@pytest.mark.parametrize("workers", [1, 2])
def test_batch_export_skeleton_delivers_h264_mp4_preserves_order_and_single_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    videos = [
        (src_dir / "action_a" / "01_slow.avi", 5),
        (src_dir / "action_a" / "02_fast.avi", 7),
        (src_dir / "action_b" / "中文 样本.avi", 6),
    ]
    for video_path, count in videos:
        _write_synthetic_avi(video_path, count)

    opened_counts: dict[Path, int] = {}
    active_video: dict[int, str] = {}
    completed_order: list[str] = []
    slow_gate_results: list[bool] = []
    fast_done = threading.Event()
    state_lock = threading.Lock()
    real_open = extract_mod.open_video
    real_run_in_order = bes.run_in_order

    def counting_open(video, *args, **kwargs):
        resolved = Path(video).resolve()
        with state_lock:
            opened_counts[resolved] = opened_counts.get(resolved, 0) + 1
            active_video[threading.get_ident()] = resolved.name
        return real_open(video, *args, **kwargs)

    def make_engine(_spec, **_kwargs):
        # 并发模式下让 01_slow 等 02_fast 完成后再继续，确定性验证乱序完成但 manifest 严格保序。
        with state_lock:
            current_name = active_video.get(threading.get_ident())
        if workers > 1 and current_name == "01_slow.avi":
            return _DeterministicPoseEngine(
                wait_before_frame=(1, fast_done, 15.0),
                on_wait_result=slow_gate_results,
            )
        return _DeterministicPoseEngine()

    def tracking_run_in_order(items, process, max_workers, **kwargs):
        def tracked_process(item):
            name = item.video_path.name
            try:
                row = process(item)
                with state_lock:
                    completed_order.append(name)
                return row
            finally:
                if name == "02_fast.avi":
                    fast_done.set()

        return real_run_in_order(items, tracked_process, max_workers, **kwargs)

    monkeypatch.setattr(extract_mod, "open_video", counting_open)
    monkeypatch.setattr(extract_mod, "create_engine", make_engine)
    monkeypatch.setattr(bes, "run_in_order", tracking_run_in_order)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_export_skeleton.py",
            "--source_dir",
            str(src_dir),
            "--out_dir",
            str(out_dir),
            "--pose",
            "full",
            "--workers",
            str(workers),
        ],
    )

    bes.main()

    if workers > 1:
        assert slow_gate_results == [True]
        assert completed_order[0] == "02_fast.avi"
        assert completed_order.index("02_fast.avi") < completed_order.index("01_slow.avi")
    else:
        assert completed_order == ["01_slow.avi", "02_fast.avi", "中文 样本.avi"]

    manifest = out_dir / "manifest.csv"
    assert manifest.is_file()
    rows = list(csv.DictReader(manifest.open(encoding="utf-8-sig")))
    assert [row["video_name"] for row in rows] == ["01_slow.avi", "02_fast.avi", "中文 样本.avi"]

    for (video_path, expected_frames), row in zip(videos, rows):
        assert opened_counts[video_path.resolve()] == 1
        _assert_exported_item(video_path, expected_frames, row, src_dir=src_dir, out_dir=out_dir)

    assert _temp_artifacts_under(out_dir) == []


def test_batch_export_skeleton_no_video_writes_only_npz_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    video_path = _write_synthetic_avi(src_dir / "clip.avi", 4)

    writer_calls: list[Path] = []

    class _ForbidWriter:
        def __init__(self, target_path, **_kwargs) -> None:
            writer_calls.append(Path(target_path))
            raise AssertionError("--no_video 不得创建 H264VideoWriter")

    monkeypatch.setattr(bes, "H264VideoWriter", _ForbidWriter)
    monkeypatch.setattr(
        extract_mod, "create_engine", lambda _spec, **_kw: _DeterministicPoseEngine()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_export_skeleton.py",
            "--source_dir",
            str(src_dir),
            "--out_dir",
            str(out_dir),
            "--no_video",
        ],
    )

    bes.main()

    assert writer_calls == []
    npz_path = out_dir / "clip_pose33_full.npz"
    assert npz_path.is_file()
    meta = npz_meta(load_npz(npz_path))
    assert meta["skeleton_video"] is None
    assert meta["video"] == str(video_path)

    rows = list(csv.DictReader((out_dir / "manifest.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 1
    assert rows[0]["skeleton_video"] == ""
    assert rows[0]["skeleton_npz"] == str(npz_path)
    assert list(out_dir.rglob("*.mp4")) == []
    assert _temp_artifacts_under(out_dir) == []


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_batch_export_skeleton_transcode_failure_preserves_target_cleans_temps_and_allows_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    _write_synthetic_avi(src_dir / "sample.avi", 5)

    monkeypatch.setattr(
        extract_mod, "create_engine", lambda _spec, **_kw: _DeterministicPoseEngine()
    )

    # 场景 1：先产出已有 .npz（模拟之前 --no_video），再在 ffmpeg 失败时补导出视频 ->
    # 失败后不得残留半成品 .mp4，且恢复 ffmpeg 后重跑（不加 --overwrite）不会被误跳过。
    npz_path = out_dir / "sample_pose33_full.npz"
    mp4_path = out_dir / "sample_skeleton_full.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        landmarks=np.zeros((5, 33, 4), dtype=np.float32),
        meta=np.array({"skeleton_video": None}, dtype=object),
    )

    with monkeypatch.context() as mp:
        _force_avi_fallback(mp)
        mp.setattr(
            media_writer.subprocess,
            "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("ffmpeg not found")),
        )
        mp.setattr(
            sys,
            "argv",
            ["batch_export_skeleton.py", "--source_dir", str(src_dir), "--out_dir", str(out_dir)],
        )
        with pytest.raises(VideoExportError):
            bes.main()

    assert not mp4_path.exists()
    assert _temp_artifacts_under(out_dir) == []

    # 恢复 ffmpeg 后不传 --overwrite 重跑：因为上次未留残缺 .mp4，必须真正完成视频导出。
    monkeypatch.setattr(
        sys,
        "argv",
        ["batch_export_skeleton.py", "--source_dir", str(src_dir), "--out_dir", str(out_dir)],
    )
    bes.main()
    assert mp4_path.is_file() and is_h264_mp4(mp4_path)
    assert _temp_artifacts_under(out_dir) == []

    # 场景 2：已有目标文件时使用 --overwrite 但转码失败 -> 保留既有目标字节并清空暂存件。
    mp4_path.write_bytes(b"EXISTING_TARGET_SENTINEL")
    with monkeypatch.context() as mp:
        _force_avi_fallback(mp)
        mp.setattr(
            media_writer.subprocess,
            "run",
            lambda cmd, **_kw: (_ for _ in ()).throw(subprocess.CalledProcessError(1, cmd)),
        )
        mp.setattr(
            sys,
            "argv",
            [
                "batch_export_skeleton.py",
                "--source_dir",
                str(src_dir),
                "--out_dir",
                str(out_dir),
                "--overwrite",
            ],
        )
        with pytest.raises(VideoExportError):
            bes.main()

    assert mp4_path.read_bytes() == b"EXISTING_TARGET_SENTINEL"
    assert _temp_artifacts_under(out_dir) == []


def test_batch_export_skeleton_midstream_error_and_zero_frames_leave_no_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out_err"
    _write_synthetic_avi(src_dir / "broken.avi", 6)

    # 1) 提取中途抛异常：不得落盘 .mp4 / .npz，也不得残留暂存文件。
    monkeypatch.setattr(
        extract_mod,
        "create_engine",
        lambda _spec, **_kw: _DeterministicPoseEngine(fail_on_frame=2),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["batch_export_skeleton.py", "--source_dir", str(src_dir), "--out_dir", str(out_dir)],
    )
    with pytest.raises(RuntimeError, match="pose inference boom at frame 2"):
        bes.main()

    assert not (out_dir / "broken_skeleton_full.mp4").exists()
    assert not (out_dir / "broken_pose33_full.npz").exists()
    assert _temp_artifacts_under(out_dir) == []

    # 2) 视频头有效但实际解码出 0 帧：不得生成空 .mp4 或残留暂存文件。
    out_zero = tmp_path / "out_zero"

    class _EmptySource:
        def __init__(self, path: Path) -> None:
            self.meta = VideoMeta(
                path=path, fps=15.0, fps_reported=15.0, frame_count=0, width=64, height=48
            )
            self.frames_scanned = 0
            self.exhausted = True

        def stride(self) -> int:
            return 1

        def __iter__(self):
            return iter(())

    @contextmanager
    def empty_open(path, *_args, **_kwargs):
        yield _EmptySource(Path(path))

    monkeypatch.setattr(extract_mod, "open_video", empty_open)
    monkeypatch.setattr(
        extract_mod, "create_engine", lambda _spec, **_kw: _DeterministicPoseEngine()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["batch_export_skeleton.py", "--source_dir", str(src_dir), "--out_dir", str(out_zero)],
    )
    with pytest.raises(RuntimeError, match="未能从视频提取姿态"):
        bes.main()

    assert not (out_zero / "broken_skeleton_full.mp4").exists()
    assert not (out_zero / "broken_pose33_full.npz").exists()
    assert _temp_artifacts_under(out_zero) == []


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_batch_export_skeleton_propagates_actual_delivered_path_to_npz_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """确认 .npz 元信息与 manifest.csv 均写入 H264VideoWriter.close() 确认的实际交付路径，而非预设路径。"""
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    _write_synthetic_avi(src_dir / "input.avi", 5)

    requested_avi = out_dir / "normalized_actual.avi"
    expected_mp4 = out_dir / "normalized_actual.mp4"
    real_writer_cls = bes.H264VideoWriter

    class _NormalizedTargetWriter(real_writer_cls):
        def __init__(self, target_path, **kwargs) -> None:
            super().__init__(Path(target_path).with_name(requested_avi.name), **kwargs)

    monkeypatch.setattr(bes, "H264VideoWriter", _NormalizedTargetWriter)
    monkeypatch.setattr(
        extract_mod, "create_engine", lambda _spec, **_kw: _DeterministicPoseEngine()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["batch_export_skeleton.py", "--source_dir", str(src_dir), "--out_dir", str(out_dir)],
    )

    bes.main()

    assert not requested_avi.exists()
    assert not (out_dir / "input_skeleton_full.mp4").exists()
    assert expected_mp4.is_file() and expected_mp4.stat().st_size > 0

    codecs = mp4_video_codecs(expected_mp4)
    assert any(tag in {"avc1", "avc3"} for tag in codecs), codecs
    assert "mp4v" not in codecs
    assert is_h264_mp4(expected_mp4)
    with open_video(expected_mp4) as decoded_source:
        assert sum(1 for _ in decoded_source) == 5

    npz_path = out_dir / "input_pose33_full.npz"
    npz_data = load_npz(npz_path)
    meta = npz_meta(npz_data)
    assert npz_data["landmarks"].shape == (5, 33, 4)
    assert Path(meta["skeleton_video"]) == expected_mp4

    rows = list(csv.DictReader((out_dir / "manifest.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 1
    assert Path(rows[0]["skeleton_video"]) == expected_mp4
    assert _temp_artifacts_under(out_dir) == []
