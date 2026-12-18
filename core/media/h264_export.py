# -*- coding: utf-8 -*-
"""统一 H.264 MP4 视频交付与容器样本条目探测（L1）：``H264VideoWriter``、``finalize_h264_video``、``staged_video_path``、``mp4_video_codecs`` 与 ``is_h264_mp4``。

逐帧导出与整段成片统一经同目录 ASCII 暂存文件写出（复用 ``writer.open_video_writer``），
回退 AVI 自动调用 ``writer.transcode_to_h264``（保持既定 libx264 参数与随包 ffmpeg 查找），
在确认 MP4 样本条目为 H.264（``avc1``/``avc3``）且首帧可解码、有效帧数 > 0 后原子替换目标路径；
任一阶段失败或取消均完整清理暂存件，绝不破坏既有目标文件或调用方原始素材。
"""

from __future__ import annotations

import logging
import os
import struct
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, BinaryIO

from core.foundation.atomic_io import replace_file
from core.media import writer as _writer
from core.media.video_source import VideoError, first_frame_ok, probe_video

_logger = logging.getLogger(__name__)

_H264_CODEC_TAGS = frozenset({"avc1", "avc3", "h264"})
_H264_SAMPLE_ENTRIES = frozenset({"avc1", "avc3"})
_VIDEO_TARGET_SUFFIXES = frozenset({".avi", ".mkv", ".mov", ".m4v", ".webm", ".wmv", ".flv"})


class VideoExportError(RuntimeError):
    """H.264 MP4 视频导出、转码或成片校验失败。"""


@dataclass(frozen=True)
class ExportedVideo:
    """统一 H.264 MP4 导出的最终交付结果。"""

    path: Path
    codec: str
    frames: int
    transcoded: bool


def _iter_mp4_boxes(fh: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """按 ISO BMFF 盒子头遍历 ``[start, end)``，通过 ``seek`` 跳过载荷区（O(headers)）。"""
    pos = start
    while pos + 8 <= end:
        fh.seek(pos)
        header = fh.read(8)
        if len(header) < 8:
            return
        raw_size, box_type = struct.unpack(">I4s", header)
        hdr_len = 8
        if raw_size == 1:
            if pos + 16 > end:
                return
            ext = fh.read(8)
            if len(ext) < 8:
                return
            box_size = struct.unpack(">Q", ext)[0]
            hdr_len = 16
        elif raw_size == 0:
            box_size = end - pos
        else:
            box_size = raw_size
        if box_size < hdr_len or pos + box_size > end:
            return
        box_end = pos + box_size
        yield box_type, pos + hdr_len, box_end
        pos = box_end


def _read_stsd_entries(fh: BinaryIO, start: int, end: int) -> list[str]:
    if start + 8 > end:
        return []
    fh.seek(start)
    prefix = fh.read(8)
    if len(prefix) < 8:
        return []
    entry_count = struct.unpack(">I", prefix[4:8])[0]
    pos = start + 8
    if entry_count == 0 or entry_count > (end - pos) // 8:
        return []
    entries: list[str] = []
    for _ in range(entry_count):
        if pos + 8 > end:
            return []
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return []
        esize, efmt = struct.unpack(">I4s", hdr)
        if esize < 8 or pos + esize > end or not all(32 <= b < 127 for b in efmt):
            return []
        entries.append(efmt.decode("ascii"))
        pos += esize
    return entries


def _read_mdia_video_codecs(fh: BinaryIO, start: int, end: int) -> list[str]:
    handler: bytes | None = None
    minfs: list[tuple[int, int]] = []
    for box_type, bstart, bend in _iter_mp4_boxes(fh, start, end):
        if box_type == b"hdlr" and bstart + 12 <= bend:
            fh.seek(bstart + 8)
            raw_handler = fh.read(4)
            if len(raw_handler) == 4:
                handler = raw_handler
        elif box_type == b"minf":
            minfs.append((bstart, bend))
    if handler is not None and handler != b"vide":
        return []
    found: list[str] = []
    for minf_s, minf_e in minfs:
        for stbl_type, stbl_s, stbl_e in _iter_mp4_boxes(fh, minf_s, minf_e):
            if stbl_type != b"stbl":
                continue
            for stsd_type, stsd_s, stsd_e in _iter_mp4_boxes(fh, stbl_s, stbl_e):
                if stsd_type == b"stsd":
                    found.extend(_read_stsd_entries(fh, stsd_s, stsd_e))
    return found


def mp4_video_codecs(path: Path | str) -> tuple[str, ...]:
    """解析 MP4 容器头中视频轨 ``stsd`` 样本条目四字符编码（如 ``('avc1',)``）；非 MP4 或损坏返回空元组。"""
    p = Path(path)
    if not p.is_file():
        return ()
    try:
        file_size = p.stat().st_size
        if file_size < 8:
            return ()
        with p.open("rb") as fh:
            top = _iter_mp4_boxes(fh, 0, file_size)
            first = next(top, None)
            if first is None or first[0] != b"ftyp":
                return ()
            codecs: list[str] = []
            for box_type, bstart, bend in top:
                if box_type != b"moov":
                    continue
                for trak_type, tstart, tend in _iter_mp4_boxes(fh, bstart, bend):
                    if trak_type != b"trak":
                        continue
                    for mdia_type, mstart, mend in _iter_mp4_boxes(fh, tstart, tend):
                        if mdia_type == b"mdia":
                            codecs.extend(_read_mdia_video_codecs(fh, mstart, mend))
            return tuple(codecs)
    except (OSError, struct.error):
        return ()


def is_h264_mp4(path: Path | str) -> bool:
    """判断路径是否为包含 H.264（``avc1`` / ``avc3``）视频轨样本条目的真实 MP4 文件。"""
    return any(tag in _H264_SAMPLE_ENTRIES for tag in mp4_video_codecs(path))


def _normalize_mp4_target(path: Path | str) -> Path:
    target = Path(path)
    if target.is_dir():
        raise IsADirectoryError(f"导出视频目标路径是目录：{target}")
    suf = target.suffix.lower()
    if suf == ".mp4":
        return target
    normalized = (
        target.with_suffix(".mp4")
        if suf in _VIDEO_TARGET_SUFFIXES
        else target.with_name(f"{target.name}.mp4")
    )
    if normalized.is_dir():
        raise IsADirectoryError(f"导出视频目标路径是目录：{normalized}")
    return normalized


def _new_staging_mp4(target: Path) -> Path:
    return target.with_name(f"_tmp_{uuid.uuid4().hex}.mp4")


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve(strict=False)))


def _same_path(a: Path, b: Path) -> bool:
    return _path_key(a) == _path_key(b)


def _unlink_staging(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _logger.warning("清理暂存视频文件失败（%s）：%s", path, exc)


def _discard_if_not_target(paths: Iterable[Path], *, target: Path) -> None:
    target_key = _path_key(target)
    for path in dict.fromkeys(paths):
        if _path_key(path) != target_key:
            _unlink_staging(path)


def _raise_if_cancelled(stop_evt: Event | None) -> None:
    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("视频导出已取消")


@contextmanager
def staged_video_path(target_path: Path | str) -> Iterator[Path]:
    """在目标同目录分配唯一 ASCII 暂存 ``.mp4`` 路径，退出时清理未提交的 ``.mp4``/``.avi`` 暂存件。"""
    target = _normalize_mp4_target(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    work = _new_staging_mp4(target)
    try:
        yield work
    finally:
        _unlink_staging(work)
        _unlink_staging(work.with_suffix(".avi"))


def _verify_h264_artifact(
    candidate: Path,
    final_target: Path,
    *,
    frames: int | None,
    validator: Callable[[Path], bool] | None,
) -> int:
    if not candidate.is_file() or candidate.stat().st_size <= 0:
        raise VideoExportError(f"导出视频不存在或为空：{final_target}")
    if validator is not None:
        if not validator(candidate):
            raise VideoExportError(f"导出视频校验失败：{final_target}")
    else:
        if not is_h264_mp4(candidate):
            codecs = mp4_video_codecs(candidate)
            raise VideoExportError(
                f"导出 MP4 不是 H.264 编码（实际样本条目={codecs or '未知'}）：{final_target}"
            )
        if not first_frame_ok(candidate):
            raise VideoExportError(f"导出视频首帧不可解码：{final_target}")
    if frames is not None:
        frame_count = int(frames)
    else:
        try:
            frame_count = int(probe_video(candidate).frame_count)
        except VideoError as exc:
            raise VideoExportError(f"无法读取导出视频元信息：{final_target}") from exc
    if frame_count <= 0:
        raise VideoExportError(f"导出视频有效帧数为 0：{final_target}")
    return frame_count


def finalize_h264_video(
    written_path: Path | str,
    target_path: Path | str,
    *,
    codec: str = "",
    frames: int | None = None,
    stop_evt: Event | None = None,
    validator: Callable[[Path], bool] | None = None,
) -> ExportedVideo:
    """将已写出的视频暂存件转码（如回退 AVI）、校验 H.264 可解码后原子交付到目标 ``.mp4`` 路径。"""
    written = Path(written_path)
    final_target = _normalize_mp4_target(target_path)
    temps: list[Path] = [written]
    try:
        _raise_if_cancelled(stop_evt)
        if frames is not None and int(frames) <= 0:
            raise VideoExportError(f"未写出任何有效帧，未生成视频：{final_target}")
        suf = written.suffix.lower()
        if suf == ".avi":
            transcode_src = written
            sibling_mp4 = written.with_suffix(".mp4")
            if written.is_file():
                if (
                    _same_path(sibling_mp4, final_target)
                    or sibling_mp4.exists()
                    or sibling_mp4.is_symlink()
                ):
                    isolated_avi = _new_staging_mp4(written).with_suffix(".avi")
                    temps.extend((isolated_avi, isolated_avi.with_suffix(".mp4")))
                    replace_file(written, isolated_avi, durable=False)
                    transcode_src = isolated_avi
                else:
                    temps.append(sibling_mp4)
            transcoded_path = _writer.transcode_to_h264(transcode_src, stop_evt=stop_evt)
            if transcoded_path is not None:
                temps.append(Path(transcoded_path))
            if transcoded_path is None or Path(transcoded_path).suffix.lower() != ".mp4":
                raise VideoExportError(
                    f"H.264 转码失败（ffmpeg={_writer.ffmpeg_executable()}），"
                    f"禁止交付非 MP4 文件：{final_target}"
                )
            candidate = Path(transcoded_path)
            delivered_codec = "H264"
            transcoded = True
        elif suf == ".mp4":
            tag = str(codec or "").strip()
            if tag and tag.lower() not in _H264_CODEC_TAGS:
                raise VideoExportError(
                    f"禁止交付非 H.264 编码的 MP4（codec={tag}）：{final_target}"
                )
            candidate = written
            delivered_codec = tag or "H264"
            transcoded = False
        else:
            raise VideoExportError(
                f"不支持的视频暂存格式（{written.suffix or '无后缀'}）：{written}"
            )

        _raise_if_cancelled(stop_evt)
        frame_count = _verify_h264_artifact(
            candidate, final_target, frames=frames, validator=validator
        )
        _raise_if_cancelled(stop_evt)
        final_target.parent.mkdir(parents=True, exist_ok=True)
        if not _same_path(candidate, final_target):
            replace_file(candidate, final_target)
    except BaseException:
        _discard_if_not_target(temps, target=final_target)
        raise
    _discard_if_not_target(temps, target=final_target)
    return ExportedVideo(
        path=final_target, codec=delivered_codec, frames=frame_count, transcoded=transcoded
    )


class H264VideoWriter:
    """统一逐帧 H.264 MP4 写出器：先写同目录 ASCII 暂存件，关闭时按需转码、校验并原子替换目标。"""

    def __init__(
        self,
        target_path: Path | str,
        *,
        fps: float,
        size: tuple[int, int],
        stop_evt: Event | None = None,
        open_writer: Callable[..., tuple[Any, Path, str]] | None = None,
    ) -> None:
        w, h = int(size[0]), int(size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid frame size: {size}")
        self._target_path = _normalize_mp4_target(target_path)
        self._target_path.parent.mkdir(parents=True, exist_ok=True)
        self._staging_path = _new_staging_mp4(self._target_path)
        self._stop_evt = stop_evt
        self._frames_written = 0
        self._result: ExportedVideo | None = None
        self._stopped = False
        self._closed = False
        self._aborted = False
        opener = _writer.open_video_writer if open_writer is None else open_writer
        try:
            writer, staged_path, raw_codec = opener(self._staging_path, fps=fps, size=(w, h))
        except BaseException:
            _discard_if_not_target(
                (self._staging_path, self._staging_path.with_suffix(".avi")),
                target=self._target_path,
            )
            raise
        self._writer: Any = writer
        self._staged_path = Path(staged_path)
        self._raw_codec = str(raw_codec)

    @property
    def target_path(self) -> Path:
        return self._target_path

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def delivered_path(self) -> Path | None:
        return None if self._result is None else self._result.path

    def write(self, frame: Any) -> None:
        if self._aborted:
            raise VideoExportError("视频写入器已中止")
        if self._closed or self._stopped or self._writer is None:
            raise VideoExportError("视频写入器已关闭")
        self._writer.write(frame)
        self._frames_written += 1

    def stop_writing(self) -> None:
        """幂等释放底层编码器句柄，但不执行转码也不清理暂存件。"""
        self._stopped = True
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.release()

    def _staging_temps(self) -> tuple[Path, ...]:
        return (
            self._staging_path,
            self._staging_path.with_suffix(".avi"),
            self._staged_path,
            self._staged_path.with_suffix(".mp4"),
            self._staged_path.with_suffix(".avi"),
        )

    def close(self) -> ExportedVideo:
        """幂等收尾：释放句柄、按需转码 H.264、校验成片并原子交付到目标路径。"""
        if self._closed and self._result is not None:
            return self._result
        if self._aborted:
            raise VideoExportError("视频写入器已中止，无法完成导出")
        try:
            self.stop_writing()
            result = finalize_h264_video(
                self._staged_path,
                self._target_path,
                codec=self._raw_codec,
                frames=self._frames_written,
                stop_evt=self._stop_evt,
            )
        except BaseException:
            self._aborted = True
            _discard_if_not_target(self._staging_temps(), target=self._target_path)
            raise
        self._closed = True
        self._result = result
        _discard_if_not_target(self._staging_temps(), target=result.path)
        return result

    def abort(self) -> None:
        """幂等中止：释放句柄并清理所有暂存件，不转码也不触碰目标路径。"""
        if self._closed:
            return
        self._aborted = True
        try:
            self.stop_writing()
        finally:
            _discard_if_not_target(self._staging_temps(), target=self._target_path)

    def __enter__(self) -> H264VideoWriter:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if exc_type is None and not self._aborted:
            self.close()
        else:
            self.abort()


__all__ = [
    "ExportedVideo",
    "H264VideoWriter",
    "VideoExportError",
    "finalize_h264_video",
    "is_h264_mp4",
    "mp4_video_codecs",
    "staged_video_path",
]
