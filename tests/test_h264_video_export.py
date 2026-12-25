# -*- coding: utf-8 -*-
"""统一 H.264 MP4 视频导出与容器样本条目探测（``core.media``）契约回归测试。"""

from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.media import (
    ExportedVideo,
    H264VideoWriter,
    VideoExportError,
    ffmpeg_executable,
    finalize_h264_video,
    is_h264_mp4,
    mp4_video_codecs,
    open_video,
    staged_video_path,
)
from core.media import writer as media_writer


def _has_real_ffmpeg() -> bool:
    exe = ffmpeg_executable()
    return Path(exe).is_file() or shutil.which(exe) is not None


def _box(box_type: bytes, payload: bytes, *, large: bool = False, to_eof: bool = False) -> bytes:
    if to_eof:
        return struct.pack(">I4s", 0, box_type) + payload
    if large:
        return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _stsd(entries: list[bytes]) -> bytes:
    body = b"".join(struct.pack(">I4s", 8 + 8, tag) + (b"\x00" * 8) for tag in entries)
    return _box(b"stsd", struct.pack(">II", 0, len(entries)) + body)


def _hdlr(handler_type: bytes) -> bytes:
    return _box(b"hdlr", struct.pack(">II4s", 0, 0, handler_type) + (b"\x00" * 12))


def _trak(entries: list[bytes], *, handler: bytes | None = b"vide") -> bytes:
    stbl = _box(b"stbl", _stsd(entries))
    minf = _box(b"minf", stbl)
    mdia_body = (_hdlr(handler) if handler is not None else b"") + minf
    return _box(b"trak", _box(b"mdia", mdia_body))


def _synthetic_frame(value: int, *, width: int = 64, height: int = 48) -> np.ndarray:
    frame = np.full((height, width, 3), value, dtype=np.uint8)
    frame[:8, :8] = (255, value, 0)
    return frame


def _write_mp4v_video(path: Path, frames: int = 4) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    assert vw.isOpened(), "测试环境 OpenCV 无法打开 mp4v 作为反例对照"
    try:
        for idx in range(frames):
            vw.write(_synthetic_frame(30 + idx * 40))
    finally:
        vw.release()
    return path


def _write_avi(path: Path, frames: int = 3) -> Path:
    vw, actual, _codec = media_writer.open_video_writer(path, fps=25.0, size=(64, 48))
    try:
        for idx in range(frames):
            vw.write(_synthetic_frame(40 + idx * 60))
    finally:
        vw.release()
    assert actual == path
    return actual


def _try_symlink(link: Path, target: Path) -> bool:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        return False
    return True


class _RecordingStubWriter:
    def __init__(self, on_release=None) -> None:
        self.frames: list[np.ndarray] = []
        self.release_calls = 0
        self._on_release = on_release

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame)

    def release(self) -> None:
        self.release_calls += 1
        if self._on_release is not None:
            self._on_release()


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_h264_writer_delivers_decodable_avc1_mp4_and_cleans_temps(tmp_path: Path) -> None:
    target = tmp_path / "中文 导出.mp4"
    values = [20, 70, 120, 170, 220]
    with H264VideoWriter(target, fps=25.0, size=(64, 48)) as writer:
        for val in values:
            writer.write(_synthetic_frame(val))
        assert writer.frames_written == len(values)
        assert writer.delivered_path is None

    assert writer.delivered_path == target
    assert target.is_file() and target.stat().st_size > 0
    codecs = mp4_video_codecs(target)
    assert any(tag in {"avc1", "avc3"} for tag in codecs)
    assert "mp4v" not in codecs
    assert is_h264_mp4(target)

    with open_video(target) as source:
        decoded = [frame.bgr for frame in source]
    assert len(decoded) == len(values)
    assert all(img.shape == (48, 64, 3) for img in decoded)
    means = [float(img[16:, 16:].mean()) for img in decoded]
    assert means == pytest.approx(values, abs=6)
    assert [p.name for p in tmp_path.iterdir()] == [target.name]


def test_mp4_video_codecs_distinguishes_mp4v_h264_64bit_multitrack_and_corrupt(
    tmp_path: Path,
) -> None:
    mp4v_path = _write_mp4v_video(tmp_path / "legacy_mp4v.mp4")
    assert mp4_video_codecs(mp4v_path) == ("mp4v",)
    assert not is_h264_mp4(mp4v_path)

    # 64-bit largesize mdat 跳过 + to-EOF moov + 视频/音频双轨过滤 + 无 hdlr 最小箱体
    ftyp = _box(b"ftyp", b"isom\x00\x00\x02\x00isomavc1")
    mdat = _box(b"mdat", b"\xaa" * 256, large=True)
    moov_avc3 = _box(
        b"moov",
        _trak([b"avc3"], handler=b"vide") + _trak([b"mp4a"], handler=b"soun"),
        to_eof=True,
    )
    avc3_path = tmp_path / "avc3_large.mp4"
    avc3_path.write_bytes(ftyp + mdat + moov_avc3)
    assert mp4_video_codecs(avc3_path) == ("avc3",)
    assert is_h264_mp4(avc3_path)

    minimal_no_hdlr = tmp_path / "minimal.mp4"
    minimal_no_hdlr.write_bytes(ftyp + _box(b"moov", _trak([b"avc1"], handler=None)))
    assert mp4_video_codecs(minimal_no_hdlr) == ("avc1",)
    assert is_h264_mp4(minimal_no_hdlr)

    # 非 MP4、缺失、目录与各类损坏/恶意长度头均安全返回空元组
    assert mp4_video_codecs(tmp_path / "missing.mp4") == ()
    assert mp4_video_codecs(tmp_path) == ()
    bad_payloads = {
        "empty.mp4": b"",
        "short.mp4": b"ftyp",
        "avi.mp4": b"RIFF\x24\x00\x00\x00AVI ",
        "no_ftyp.mp4": _box(b"moov", _trak([b"avc1"])),
        "bad_size.mp4": ftyp + struct.pack(">I4s", 4, b"moov"),
        "trunc_large.mp4": ftyp + struct.pack(">I4s", 1, b"mdat") + b"\x00\x01",
        "oversize_box.mp4": ftyp + struct.pack(">I4s", 99999, b"moov") + b"\x00" * 16,
        "huge_entry_count.mp4": ftyp
        + _box(
            b"moov",
            _box(
                b"trak",
                _box(
                    b"mdia",
                    _box(b"minf", _box(b"stbl", _box(b"stsd", struct.pack(">II", 0, 0xFFFFFFFF)))),
                ),
            ),
        ),
        "non_ascii_tag.mp4": ftyp + _box(b"moov", _trak([b"\x00\xff\x01\x02"])),
    }
    for name, content in bad_payloads.items():
        bad = tmp_path / name
        bad.write_bytes(content)
        assert mp4_video_codecs(bad) == (), f"损坏样本未返回空元组：{name}"
        assert not is_h264_mp4(bad)


@pytest.mark.parametrize(
    ("raw_name", "expected_name"),
    [
        ("clip.mp4", "clip.mp4"),
        ("clip.MP4", "clip.MP4"),
        ("clip.avi", "clip.mp4"),
        ("clip.mkv", "clip.mp4"),
        ("clip.mov", "clip.mp4"),
        ("clip.m4v", "clip.mp4"),
        ("clip.webm", "clip.mp4"),
        ("clip.wmv", "clip.mp4"),
        ("clip.flv", "clip.mp4"),
        ("run.2026", "run.2026.mp4"),
        ("plain", "plain.mp4"),
    ],
)
def test_target_suffix_normalization_and_directory_rejection(
    tmp_path: Path, raw_name: str, expected_name: str
) -> None:
    stub = _RecordingStubWriter()
    writer = H264VideoWriter(
        tmp_path / raw_name,
        fps=25.0,
        size=(64, 48),
        open_writer=lambda p, **_k: (stub, Path(p), "avc1"),
    )
    try:
        assert writer.target_path == tmp_path / expected_name
    finally:
        writer.abort()

    dir_target = tmp_path / "existing_dir"
    dir_target.mkdir()
    with pytest.raises(IsADirectoryError):
        H264VideoWriter(dir_target, fps=25.0, size=(64, 48))

    # .avi 归一化后的 .mp4 恰好是既有目录时同样快速失败
    mp4_dir = tmp_path / "collide.mp4"
    mp4_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        H264VideoWriter(tmp_path / "collide.avi", fps=25.0, size=(64, 48))


def test_zero_frames_cleans_empty_stub_skips_ffmpeg_and_preserves_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "keep.mp4"
    target.write_bytes(b"KEEP_EXISTING_TARGET")
    monkeypatch.setattr(
        media_writer.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("0 帧时严禁调用 ffmpeg"),
    )
    writer = H264VideoWriter(target, fps=25.0, size=(64, 48))
    with pytest.raises(VideoExportError, match="未写出任何有效帧"):
        writer.close()

    assert target.read_bytes() == b"KEEP_EXISTING_TARGET"
    assert [p.name for p in tmp_path.iterdir()] == ["keep.mp4"]

    # finalize_h264_video 同样在 frames=0 时清理暂存并保留既有目标
    staged = tmp_path / "_tmp_zero.avi"
    staged.write_bytes(b"empty-header")
    with pytest.raises(VideoExportError, match="未写出任何有效帧"):
        finalize_h264_video(staged, target, frames=0)
    assert not staged.exists()
    assert target.read_bytes() == b"KEEP_EXISTING_TARGET"


@pytest.mark.parametrize("failure_mode", ["missing_ffmpeg", "ffmpeg_nonzero", "cancelled"])
def test_transcode_failure_and_cancel_preserve_target_and_clean_staging_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    target = tmp_path / "result.mp4"
    target.write_bytes(b"PREVIOUS_MP4")
    stop_evt = threading.Event()
    if failure_mode == "cancelled":
        stop_evt.set()
    elif failure_mode == "missing_ffmpeg":
        monkeypatch.setattr(
            media_writer.subprocess,
            "run",
            lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("no ffmpeg")),
        )
    else:
        monkeypatch.setattr(
            media_writer.subprocess,
            "run",
            lambda cmd, **_k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, cmd)),
        )

    def open_avi(staged: Path, *, fps: float, size: tuple[int, int]):
        avi = staged.with_suffix(".avi")
        avi.write_bytes(b"avi-bytes")
        return _RecordingStubWriter(), avi, "MJPG"

    writer = H264VideoWriter(
        target,
        fps=25.0,
        size=(64, 48),
        stop_evt=stop_evt if stop_evt.is_set() else None,
        open_writer=open_avi,
    )
    writer.write(_synthetic_frame(80))
    if failure_mode == "cancelled":
        with pytest.raises(InterruptedError):
            writer.close()
    else:
        with pytest.raises(VideoExportError, match="H.264 转码失败"):
            writer.close()

    assert target.read_bytes() == b"PREVIOUS_MP4"
    assert [p.name for p in tmp_path.iterdir()] == ["result.mp4"]


def test_finalize_rejects_mp4v_even_without_or_with_misleading_codec_tag(tmp_path: Path) -> None:
    target = tmp_path / "final.mp4"
    target.write_bytes(b"UNCHANGED")

    for tag in ("mp4v", "", "avc1"):
        bad = _write_mp4v_video(tmp_path / f"_tmp_bad_{tag or 'empty'}.mp4")
        with pytest.raises(VideoExportError):
            finalize_h264_video(bad, target, codec=tag, frames=4)
        assert not bad.exists()
        assert target.read_bytes() == b"UNCHANGED"


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_direct_h264_mp4_skips_transcode_and_delivers_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 先生成一份真实 H.264 MP4 作为模拟 Windows 直出 avc1 的暂存内容
    seed = tmp_path / "seed.mp4"
    with H264VideoWriter(seed, fps=25.0, size=(64, 48)) as w:
        for val in (40, 120, 200):
            w.write(_synthetic_frame(val))
    h264_bytes = seed.read_bytes()
    seed.unlink()

    monkeypatch.setattr(
        media_writer,
        "transcode_to_h264",
        lambda *_a, **_k: pytest.fail("直出 H.264 MP4 不应触发转码"),
    )
    target = tmp_path / "direct.mp4"

    def open_direct(staged: Path, *, fps: float, size: tuple[int, int]):
        stub = _RecordingStubWriter(on_release=lambda: staged.write_bytes(h264_bytes))
        return stub, staged, "avc1"

    writer = H264VideoWriter(target, fps=25.0, size=(64, 48), open_writer=open_direct)
    for val in (40, 120, 200):
        writer.write(_synthetic_frame(val))
    result = writer.close()

    assert result == ExportedVideo(path=target, codec="avc1", frames=3, transcoded=False)
    assert is_h264_mp4(target)
    assert [p.name for p in tmp_path.iterdir()] == ["direct.mp4"]


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_stop_writing_close_and_abort_idempotency(tmp_path: Path) -> None:
    target = tmp_path / "two_phase.mp4"
    writer = H264VideoWriter(target, fps=25.0, size=(64, 48))
    writer.write(_synthetic_frame(60))
    writer.write(_synthetic_frame(140))

    writer.stop_writing()
    writer.stop_writing()
    assert not target.exists()
    with pytest.raises(VideoExportError, match="已关闭"):
        writer.write(_synthetic_frame(180))

    first = writer.close()
    second = writer.close()
    assert first == second
    assert first.path == target and first.frames == 2 and is_h264_mp4(target)

    # close 后再 abort 必须是无副作用 no-op，绝不删除已交付文件
    writer.abort()
    assert target.is_file() and writer.delivered_path == target

    # abort 路径：清理暂存、保留既有目标、再次 abort 幂等、后续 write/close 拒绝
    keep = tmp_path / "keep_on_abort.mp4"
    keep.write_bytes(b"KEEP_ME")
    aborted = H264VideoWriter(keep, fps=25.0, size=(64, 48))
    aborted.write(_synthetic_frame(90))
    aborted.abort()
    aborted.abort()
    assert keep.read_bytes() == b"KEEP_ME"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep_on_abort.mp4", "two_phase.mp4"]
    with pytest.raises(VideoExportError, match="已中止"):
        aborted.write(_synthetic_frame(100))
    with pytest.raises(VideoExportError, match="已中止"):
        aborted.close()

    # with 语句异常时自动 abort 且不覆盖既有文件
    with pytest.raises(RuntimeError, match="boom"):
        with H264VideoWriter(keep, fps=25.0, size=(64, 48)) as ctx_writer:
            ctx_writer.write(_synthetic_frame(50))
            raise RuntimeError("boom")
    assert keep.read_bytes() == b"KEEP_ME"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep_on_abort.mp4", "two_phase.mp4"]

    # with 块内显式 abort 后正常退出不抛二次错误
    with H264VideoWriter(keep, fps=25.0, size=(64, 48)) as manual_abort:
        manual_abort.write(_synthetic_frame(50))
        manual_abort.abort()
    assert keep.read_bytes() == b"KEEP_ME"

    with pytest.raises(ValueError):
        H264VideoWriter(tmp_path / "bad_size.mp4", fps=25.0, size=(0, 48))


def test_staged_video_path_cleans_mp4_and_avi_on_exception_and_keeps_target(tmp_path: Path) -> None:
    target = tmp_path / "final.mp4"
    target.write_bytes(b"ORIGINAL")

    with pytest.raises(RuntimeError, match="render failed"):
        with staged_video_path(target) as work:
            assert work.parent == tmp_path
            assert work.name.startswith("_tmp_") and work.suffix == ".mp4"
            assert work.name.isascii()
            work.write_bytes(b"half-mp4")
            work.with_suffix(".avi").write_bytes(b"half-avi")
            raise RuntimeError("render failed")

    assert target.read_bytes() == b"ORIGINAL"
    assert [p.name for p in tmp_path.iterdir()] == ["final.mp4"]


def test_finalize_preserves_frozen_bundle_ffmpeg_lookup_and_verbatim_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "meipass"
    bundled_exe = bundle / "ffmpeg" / "ffmpeg-bundled.exe"
    bundled_exe.parent.mkdir(parents=True)
    bundled_exe.write_bytes(b"exe")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)

    seen_commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs):
        seen_commands.append(list(command))
        Path(command[-1]).write_bytes(b"transcoded-h264")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(media_writer.subprocess, "run", fake_run)
    out_dir = tmp_path / "export"
    out_dir.mkdir()
    ffmpeg_executable.cache_clear()
    try:
        staged_avi = out_dir / "_tmp_case.avi"
        staged_avi.write_bytes(b"avi-data")
        target = out_dir / "out.mp4"
        res = finalize_h264_video(
            staged_avi, target, codec="MJPG", frames=5, validator=lambda p: p.is_file()
        )
    finally:
        ffmpeg_executable.cache_clear()

    assert res == ExportedVideo(path=target, codec="H264", frames=5, transcoded=True)
    assert target.read_bytes() == b"transcoded-h264"
    assert len(seen_commands) == 1
    assert seen_commands[0][:-1] == [
        str(bundled_exe),
        "-y",
        "-i",
        str(staged_avi),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(media_writer.ffmpeg_encode_threads()),
    ]
    assert [p.name for p in out_dir.iterdir()] == ["out.mp4"]


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_finalize_probes_frames_when_omitted_and_rejects_bad_artifacts(tmp_path: Path) -> None:
    target = tmp_path / "probed.mp4"
    with staged_video_path(target) as work:
        vw, actual, codec = media_writer.open_video_writer(work, fps=25.0, size=(64, 48))
        try:
            for val in (30, 90, 150, 210):
                vw.write(_synthetic_frame(val))
        finally:
            vw.release()
        res = finalize_h264_video(actual, target, codec=codec)
    assert res.path == target and res.frames == 4 and is_h264_mp4(target)
    assert [p.name for p in tmp_path.iterdir()] == ["probed.mp4"]

    # 不支持的后缀与 0 字节文件、打开失败均清理暂存并保留既有目标
    target.write_bytes(b"KEEP_PROBED")
    bad_ext = tmp_path / "_tmp_weird.mkv"
    bad_ext.write_bytes(b"mkv")
    with pytest.raises(VideoExportError, match="不支持的视频暂存格式"):
        finalize_h264_video(bad_ext, target, frames=3)
    assert not bad_ext.exists() and target.read_bytes() == b"KEEP_PROBED"

    empty_mp4 = tmp_path / "_tmp_empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(VideoExportError, match="不存在或为空"):
        finalize_h264_video(empty_mp4, target, codec="avc1", frames=3)
    assert not empty_mp4.exists() and target.read_bytes() == b"KEEP_PROBED"

    def broken_open(staged: Path, **_kwargs):
        staged.write_bytes(b"stub")
        raise RuntimeError("encoder init failed")

    with pytest.raises(RuntimeError, match="encoder init failed"):
        H264VideoWriter(target, fps=25.0, size=(64, 48), open_writer=broken_open)
    assert target.read_bytes() == b"KEEP_PROBED"
    assert [p.name for p in tmp_path.iterdir()] == ["probed.mp4"]


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
def test_finalize_same_stem_avi_isolates_staging_before_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) 同名目标 MP4 已存在且校验失败：必须先隔离暂存再转码，绝不覆盖原目标
    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    existing_mp4 = existing_dir / "out.mp4"
    existing_mp4.write_bytes(b"PRE_EXISTING_GOOD_MP4")
    same_stem_avi = _write_avi(existing_dir / "out.avi")
    with pytest.raises(VideoExportError, match="校验失败"):
        finalize_h264_video(
            same_stem_avi,
            existing_mp4,
            codec="MJPG",
            frames=3,
            validator=lambda _p: False,
        )
    assert existing_mp4.read_bytes() == b"PRE_EXISTING_GOOD_MP4"
    assert [p.name for p in existing_dir.iterdir()] == ["out.mp4"]

    # 2) 同名目标 MP4 原先不存在且校验失败：不得残留未校验通过的 out.mp4 或临时件
    absent_dir = tmp_path / "absent"
    absent_dir.mkdir()
    absent_avi = _write_avi(absent_dir / "out.avi")
    with pytest.raises(VideoExportError, match="校验失败"):
        finalize_h264_video(
            absent_avi,
            absent_dir / "out.mp4",
            codec="MJPG",
            frames=3,
            validator=lambda _p: False,
        )
    assert not (absent_dir / "out.mp4").exists()
    assert list(absent_dir.iterdir()) == []

    # 3) 同名回退 AVI 校验通过时正常交付合法 H.264 MP4 且无残留
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    ok_avi = _write_avi(ok_dir / "out.avi")
    ok_mp4 = ok_dir / "out.mp4"
    delivered = finalize_h264_video(ok_avi, ok_mp4, codec="MJPG", frames=3)
    assert delivered == ExportedVideo(path=ok_mp4, codec="H264", frames=3, transcoded=True)
    assert is_h264_mp4(ok_mp4)
    assert [p.name for p in ok_dir.iterdir()] == ["out.mp4"]

    # 4) 模拟大小写不敏感文件系统（Windows）：out.avi -> out.MP4 同样隔离暂存
    ci_dir = tmp_path / "case_insensitive"
    ci_dir.mkdir()
    upper_mp4 = ci_dir / "out.MP4"
    upper_mp4.write_bytes(b"UPPER_TARGET")
    ci_avi = _write_avi(ci_dir / "out.avi")
    monkeypatch.setattr("core.media.h264_export.os.path.normcase", str.lower)
    with pytest.raises(VideoExportError, match="校验失败"):
        finalize_h264_video(
            ci_avi,
            upper_mp4,
            codec="MJPG",
            frames=3,
            validator=lambda _p: False,
        )
    assert upper_mp4.read_bytes() == b"UPPER_TARGET"
    assert [p.name for p in ci_dir.iterdir()] == ["out.MP4"]


def test_stop_evt_cancels_direct_mp4_and_pre_commit_without_clobbering_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) 直出 .mp4 路径（如 Windows Media Foundation avc1）在入口响应已置位的 stop_evt
    d1 = tmp_path / "direct_cancel"
    d1.mkdir()
    target1 = d1 / "direct.mp4"
    target1.write_bytes(b"KEEP_DIRECT_TARGET")
    staged1 = d1 / "_tmp_direct.mp4"
    staged1.write_bytes(b"direct-mp4-data")
    stop1 = threading.Event()
    stop1.set()
    with pytest.raises(InterruptedError, match="取消"):
        finalize_h264_video(
            staged1,
            target1,
            codec="avc1",
            frames=3,
            stop_evt=stop1,
            validator=lambda _p: pytest.fail("已取消时不应继续校验"),
        )
    assert target1.read_bytes() == b"KEEP_DIRECT_TARGET"
    assert [p.name for p in d1.iterdir()] == ["direct.mp4"]

    # 2) H264VideoWriter 直出 .mp4 路径在 close() 前已取消：清理暂存、保留原目标
    def open_direct(staged: Path, *, fps: float, size: tuple[int, int]):
        stub = _RecordingStubWriter(on_release=lambda: staged.write_bytes(b"direct-h264"))
        return stub, staged, "avc1"

    writer = H264VideoWriter(
        target1, fps=25.0, size=(64, 48), stop_evt=stop1, open_writer=open_direct
    )
    writer.write(_synthetic_frame(80))
    with pytest.raises(InterruptedError, match="取消"):
        writer.close()
    assert target1.read_bytes() == b"KEEP_DIRECT_TARGET"
    assert [p.name for p in d1.iterdir()] == ["direct.mp4"]

    # 3) 转码完成后、最终原子替换前收到 stop_evt：中止提交、保留原目标并清理暂存 MP4
    d2 = tmp_path / "pre_commit_cancel"
    d2.mkdir()
    target2 = d2 / "out.mp4"
    target2.write_bytes(b"KEEP_PRE_COMMIT")
    staged_avi = d2 / "_tmp_src.avi"
    staged_avi.write_bytes(b"avi-data")
    stop2 = threading.Event()

    def fake_transcode(src: Path, *, stop_evt=None) -> Path:
        out = src.with_suffix(".mp4")
        out.write_bytes(b"transcoded-mp4")
        src.unlink()
        return out

    def cancel_during_validate(_path: Path) -> bool:
        stop2.set()
        return True

    monkeypatch.setattr(media_writer, "transcode_to_h264", fake_transcode)
    with pytest.raises(InterruptedError, match="取消"):
        finalize_h264_video(
            staged_avi,
            target2,
            codec="MJPG",
            frames=3,
            stop_evt=stop2,
            validator=cancel_during_validate,
        )
    assert target2.read_bytes() == b"KEEP_PRE_COMMIT"
    assert [p.name for p in d2.iterdir()] == ["out.mp4"]


@pytest.mark.skipif(not _has_real_ffmpeg(), reason="本机缺少可用 ffmpeg")
@pytest.mark.parametrize("sibling_kind", ["regular", "symlink", "dangling_symlink"])
def test_finalize_preserves_unrelated_sibling_mp4_across_delivery_validation_and_cancel(
    tmp_path: Path, sibling_kind: str
) -> None:
    def prepare(case_name: str):
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        sibling = case_dir / "clip.mp4"
        if sibling_kind == "regular":
            sibling.write_bytes(b"UNRELATED_CLIP_MP4")

            def verify() -> None:
                assert not sibling.is_symlink() and sibling.read_bytes() == b"UNRELATED_CLIP_MP4"

        elif sibling_kind == "symlink":
            external = tmp_path / f"{case_name}_external.mp4"
            external.write_bytes(b"LINKED_CLIP_MP4")
            if not _try_symlink(sibling, external):
                pytest.skip("当前环境不支持创建符号链接")

            def verify() -> None:
                assert sibling.is_symlink() and sibling.resolve() == external.resolve()
                assert external.read_bytes() == b"LINKED_CLIP_MP4"

        else:
            dangling_target = tmp_path / f"{case_name}_missing.mp4"
            if not _try_symlink(sibling, dangling_target):
                pytest.skip("当前环境不支持创建符号链接")

            def verify() -> None:
                assert sibling.is_symlink() and not sibling.exists()

        return case_dir, _write_avi(case_dir / "clip.avi"), case_dir / "out.mp4", verify

    # 1) 成功交付：out.mp4 为合法 H.264，unrelated clip.mp4 毫发无损，无暂存残留
    ok_dir, ok_avi, ok_out, check_ok = prepare("deliver")
    res = finalize_h264_video(ok_avi, ok_out, codec="MJPG", frames=3)
    assert res == ExportedVideo(path=ok_out, codec="H264", frames=3, transcoded=True)
    assert any(tag in {"avc1", "avc3"} for tag in mp4_video_codecs(ok_out)) and is_h264_mp4(ok_out)
    check_ok()
    assert sorted(p.name for p in ok_dir.iterdir()) == ["clip.mp4", "out.mp4"]

    # 2) 校验失败（目标不存在 / 目标已存在）：抛 VideoExportError，clip.mp4 与目标均不受影响
    fail_dir, fail_avi, fail_out, check_fail = prepare("validate_absent")
    with pytest.raises(VideoExportError, match="校验失败"):
        finalize_h264_video(fail_avi, fail_out, codec="MJPG", frames=3, validator=lambda _p: False)
    assert not fail_out.exists()
    check_fail()
    assert [p.name for p in fail_dir.iterdir()] == ["clip.mp4"]

    keep_dir, keep_avi, keep_out, check_keep = prepare("validate_existing")
    keep_out.write_bytes(b"EXISTING_OUT_MP4")
    with pytest.raises(VideoExportError, match="校验失败"):
        finalize_h264_video(keep_avi, keep_out, codec="MJPG", frames=3, validator=lambda _p: False)
    assert keep_out.read_bytes() == b"EXISTING_OUT_MP4"
    check_keep()
    assert sorted(p.name for p in keep_dir.iterdir()) == ["clip.mp4", "out.mp4"]

    # 3) 取消（入口已置位 + 隔离转码后校验期置位）：抛 InterruptedError，clip.mp4 不受损且零残留
    pre_dir, pre_avi, pre_out, check_pre = prepare("cancel_pre")
    pre_stop = threading.Event()
    pre_stop.set()
    with pytest.raises(InterruptedError, match="取消"):
        finalize_h264_video(pre_avi, pre_out, codec="MJPG", frames=3, stop_evt=pre_stop)
    assert not pre_out.exists()
    check_pre()
    assert [p.name for p in pre_dir.iterdir()] == ["clip.mp4"]

    mid_dir, mid_avi, mid_out, check_mid = prepare("cancel_mid")
    mid_out.write_bytes(b"KEEP_MID_CANCEL")
    mid_stop = threading.Event()
    with pytest.raises(InterruptedError, match="取消"):
        finalize_h264_video(
            mid_avi,
            mid_out,
            codec="MJPG",
            frames=3,
            stop_evt=mid_stop,
            validator=lambda _p: (mid_stop.set() or True),
        )
    assert mid_out.read_bytes() == b"KEEP_MID_CANCEL"
    check_mid()
    assert sorted(p.name for p in mid_dir.iterdir()) == ["clip.mp4", "out.mp4"]


def test_finalize_isolation_uses_source_dir_cleans_on_interrupt_and_skips_extra_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_sources: list[Path] = []

    def fake_transcode(src: Path, *, stop_evt=None) -> Path:
        seen_sources.append(Path(src))
        out = Path(src).with_suffix(".mp4")
        out.write_bytes(b"h264-bytes")
        Path(src).unlink()
        return out

    monkeypatch.setattr(media_writer, "transcode_to_h264", fake_transcode)
    monkeypatch.setattr("core.media.h264_export.is_h264_mp4", lambda _p: True)
    monkeypatch.setattr("core.media.h264_export.first_frame_ok", lambda _p: True)

    # 1) H264VideoWriter 与 staged_video_path 均使用唯一 UUID 暂存名，无同名 .mp4 时不触发额外改名
    direct_dir = tmp_path / "no_extra_move"
    direct_dir.mkdir()
    created_avi: list[Path] = []

    def open_avi(staged: Path, *, fps: float, size: tuple[int, int]):
        avi = staged.with_suffix(".avi")
        avi.write_bytes(b"avi-data")
        created_avi.append(avi)
        return _RecordingStubWriter(), avi, "MJPG"

    with H264VideoWriter(direct_dir / "a.mp4", fps=25.0, size=(64, 48), open_writer=open_avi) as w:
        w.write(_synthetic_frame(60))
    with staged_video_path(direct_dir / "b.mp4") as work:
        staged_avi = work.with_suffix(".avi")
        staged_avi.write_bytes(b"avi-data")
        finalize_h264_video(staged_avi, direct_dir / "b.mp4", codec="MJPG", frames=1)
    assert seen_sources == [created_avi[0], staged_avi]
    assert sorted(p.name for p in direct_dir.iterdir()) == ["a.mp4", "b.mp4"]

    # 2) 跨目录隔离留在源目录，且转码中断（KeyboardInterrupt）时完整清理隔离 .avi/.mp4 并保护 clip.mp4
    src_dir, dst_dir = tmp_path / "src_dir", tmp_path / "dst_dir"
    src_dir.mkdir()
    clip_avi, clip_mp4, out_mp4 = src_dir / "clip.avi", src_dir / "clip.mp4", dst_dir / "out.mp4"
    clip_avi.write_bytes(b"avi-data")
    clip_mp4.write_bytes(b"KEEP_SIBLING")

    def interrupt_transcode(src: Path, *, stop_evt=None) -> Path:
        assert src.parent == src_dir and src != clip_avi and src.suffix == ".avi"
        src.with_suffix(".mp4").write_bytes(b"partial-isolated-mp4")
        raise KeyboardInterrupt("ctrl-c")

    monkeypatch.setattr(media_writer, "transcode_to_h264", interrupt_transcode)
    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        finalize_h264_video(clip_avi, out_mp4, codec="MJPG", frames=2)
    assert clip_mp4.read_bytes() == b"KEEP_SIBLING"
    assert [p.name for p in src_dir.iterdir()] == ["clip.mp4"]
    assert not out_mp4.exists()
