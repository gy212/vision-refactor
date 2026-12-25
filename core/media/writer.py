"""视频写出：open_video_writer 编码回退（离线导出与视频文件会话用；摄像头录像用 ``mjpeg_writer``）、MJPG AVI 包级无损裁剪与 ffmpeg H.264 转码。"""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
import time
from collections.abc import Callable
from numbers import Integral
from pathlib import Path
from threading import Event
from typing import IO

import cv2
import numpy as np

from core.foundation.atomic_io import replace_file
from core.foundation.resources import process_available_cpus
from core.foundation.tasks import CancelToken, TaskGroup, TaskHandle
from core.media.ffmpeg import NO_WINDOW, ffmpeg_executable, read_stderr_tail
from core.media.video_source import first_frame_ok, probe_video

_logger = logging.getLogger(__name__)

FFMPEG_TRANSCODE_TIMEOUT_S = 30 * 60
FFMPEG_MAX_ENCODE_THREADS = 4
_FFMPEG_POLL_INTERVAL_S = 0.05
_FFMPEG_TERMINATE_TIMEOUT_S = 1.0
_PIPE_CANCEL_POLL_S = 0.02


def _validate_threads(threads: object) -> int:
    if isinstance(threads, bool) or not isinstance(threads, Integral):
        raise TypeError(f"threads 必须为正整数，实际 {type(threads).__name__}")
    value = int(threads)
    if value < 1:
        raise ValueError(f"threads 必须 >= 1，实际 {value}")
    return value


def ffmpeg_encode_threads(cpu_count: int | None = None) -> int:
    """根据进程可用逻辑 CPU 数计算确定性、有界的 ffmpeg libx264 编码线程上限。"""
    cpus = process_available_cpus() if cpu_count is None else cpu_count
    if cpus is None or cpus <= 1:
        return 1
    return max(1, min(FFMPEG_MAX_ENCODE_THREADS, int(cpus) // 2))


def _fourcc(code: str) -> int:
    return cv2.VideoWriter_fourcc(*code)


def open_video_writer(
    preferred_path: Path, *, fps: float, size: tuple[int, int]
) -> tuple[cv2.VideoWriter, Path, str]:
    """
    Open a VideoWriter with best-effort codec/container compatibility.

    Returns: (writer, actual_path, codec_tag)
    """
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid frame size: {size}")

    fps = float(fps) if fps and fps > 1e-6 else 30.0
    p = Path(preferred_path)
    suf = p.suffix.lower()

    candidates: list[tuple[Path, str]] = []
    if suf == ".mp4":
        # H.264 is widely supported, but may be unavailable in some OpenCV builds.
        # Keep every non-H.264 fallback in AVI so it can be transcoded reliably.
        avi_path = p.with_suffix(".avi")
        candidates = [
            (p, "avc1"),
            (p, "H264"),
            (avi_path, "MJPG"),
            (avi_path, "XVID"),
        ]
    elif suf == ".avi":
        candidates = [(p, "MJPG"), (p, "XVID")]
    else:
        # Unknown containers are not safe codec signals; normalize fallbacks to AVI.
        avi_path = p.with_suffix(".avi")
        candidates = [(avi_path, "MJPG"), (avi_path, "XVID")]

    last_err: str | None = None
    for out_path, codec in candidates:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        existed_before = out_path.exists()
        vw = cv2.VideoWriter(str(out_path), _fourcc(codec), fps, (w, h))
        if vw.isOpened():
            return vw, out_path, codec
        vw.release()
        if not existed_before and out_path.exists():
            _discard_temp(out_path)
        last_err = f"VideoWriter open failed: path={out_path}, codec={codec}"

    raise RuntimeError(last_err or "VideoWriter open failed")


def _terminate_process(
    process: subprocess.Popen, *, timeout_s: float = _FFMPEG_TERMINATE_TIMEOUT_S
) -> None:
    if process.poll() is not None:
        return
    grace = max(0.01, float(timeout_s))
    try:
        process.terminate()
        process.wait(timeout=grace)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
            process.wait(timeout=_FFMPEG_TERMINATE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _is_cancelled(
    stop_evt: Event | None,
    cancel_check: Callable[[], bool] | None,
) -> bool:
    if stop_evt is not None and stop_evt.is_set():
        return True
    return cancel_check is not None and bool(cancel_check())


def _discard_temp(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _logger.warning("清理临时视频文件失败（%s）：%s", path, exc)


def _run_ffmpeg_cancellable(
    command: list[str],
    stop_evt: Event | None = None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    timeout_s: float = FFMPEG_TRANSCODE_TIMEOUT_S,
    cancel_message: str = "视频转码已取消",
) -> None:
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=NO_WINDOW,
    )
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            if _is_cancelled(stop_evt, cancel_check):
                _terminate_process(process)
                raise InterruptedError(cancel_message)

            return_code = process.poll()
            if return_code is not None:
                if return_code != 0:
                    raise subprocess.CalledProcessError(return_code, command)
                return

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process(process)
                raise subprocess.TimeoutExpired(command, timeout_s)
            wait_s = min(_FFMPEG_POLL_INTERVAL_S, remaining)
            if stop_evt is not None:
                stop_evt.wait(wait_s)
            else:
                try:
                    process.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    pass
    except BaseException:
        _terminate_process(process)
        raise


def _fourcc_code(value: float | int) -> str:
    fourcc_int = int(value) if value and math.isfinite(float(value)) else 0
    return "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))


def _probe_mjpeg_avi(path: Path) -> tuple[float, int] | None:
    """探测是否为带有效帧率的全关键帧 MJPG AVI；返回 ``(fps, frame_count)``，否则返回 None。"""
    if not path.is_file() or path.suffix.lower() != ".avi":
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        if _fourcc_code(cap.get(cv2.CAP_PROP_FOURCC)).upper() != "MJPG":
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            return None
        raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        frame_count = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else 0
        return fps, frame_count
    finally:
        cap.release()


def is_mjpeg_avi(path: Path | str) -> bool:
    """判断路径是否为带有效帧率的全关键帧 MJPG AVI。"""
    return _probe_mjpeg_avi(Path(path)) is not None


def _validate_frame_range(start_frame: int, end_frame: int) -> tuple[int, int]:
    if isinstance(start_frame, bool) or not isinstance(start_frame, int):
        raise TypeError(f"start_frame 必须为整数：{start_frame!r}")
    if isinstance(end_frame, bool) or not isinstance(end_frame, int):
        raise TypeError(f"end_frame 必须为整数：{end_frame!r}")
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError(f"裁剪帧区间无效：[{start_frame}, {end_frame})")
    return start_frame, end_frame


def _verify_trimmed_avi(path: Path) -> int:
    """校验无损裁剪输出的 AVI 非空、首帧可读且含有效帧数，返回实际帧数。"""
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"ffmpeg 裁剪未产出有效文件：{path}")
    if not first_frame_ok(path):
        raise RuntimeError(f"裁剪输出首帧不可解码：{path}")
    written = probe_video(path).frame_count
    if written <= 0:
        raise RuntimeError(f"裁剪输出帧数无效：{path}")
    return written


def trim_mjpeg_avi(
    src: Path | str,
    dst: Path | str,
    *,
    start_frame: int,
    end_frame: int,
    stop_evt: Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> int:
    """对全关键帧 MJPG AVI 按精确帧区间 ``[start_frame, end_frame)`` 执行包级无损流拷贝裁剪。

    复用随包 ffmpeg（``-c:v copy -an``）先写入同目录临时 AVI，校验非空且首帧可解码后原子替换 ``dst``。
    返回实际写出帧数；响应 ``stop_evt`` / ``cancel_check`` 取消（抛 ``InterruptedError`` 并清理临时文件）。
    """
    start_frame, end_frame = _validate_frame_range(start_frame, end_frame)
    src_path = Path(src)
    dst_path = Path(dst)
    if dst_path.suffix.lower() != ".avi":
        raise ValueError(f"MJPG 无损裁剪输出路径必须为 .avi：{dst_path}")
    if dst_path.is_dir():
        raise IsADirectoryError(f"裁剪输出路径是目录：{dst_path}")

    probed = _probe_mjpeg_avi(src_path)
    if probed is None:
        raise ValueError(f"源视频不是有效的 MJPG AVI：{src_path}")
    fps, src_frames = probed
    if src_frames > 0 and start_frame >= src_frames:
        raise ValueError(f"裁剪起始帧越界：start={start_frame}, total={src_frames}")
    effective_end = min(end_frame, src_frames) if src_frames > 0 else end_frame
    target_frames = effective_end - start_frame
    if target_frames <= 0:
        raise ValueError(f"裁剪帧区间为空：[{start_frame}, {effective_end})")

    if _is_cancelled(stop_evt, cancel_check):
        raise InterruptedError("视频裁剪已取消")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{dst_path.stem}.",
        suffix=".tmp.avi",
        dir=dst_path.parent,
        delete=False,
    ) as temporary_file:
        temporary_dst = Path(temporary_file.name)

    command = [ffmpeg_executable(), "-y", "-hide_banner", "-loglevel", "error"]
    if start_frame > 0:
        command.extend(["-ss", f"{start_frame / fps:.9f}"])
    command.extend(
        [
            "-i",
            str(src_path),
            "-frames:v",
            str(target_frames),
            "-c:v",
            "copy",
            "-an",
            "-f",
            "avi",
            str(temporary_dst),
        ]
    )

    try:
        if stop_evt is None and cancel_check is None:
            subprocess.run(
                command,
                check=True,
                timeout=FFMPEG_TRANSCODE_TIMEOUT_S,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
            )
        else:
            _run_ffmpeg_cancellable(
                command,
                stop_evt,
                cancel_check=cancel_check,
                cancel_message="视频裁剪已取消",
            )
            if _is_cancelled(stop_evt, cancel_check):
                raise InterruptedError("视频裁剪已取消")
        written = _verify_trimmed_avi(temporary_dst)
        if _is_cancelled(stop_evt, cancel_check):
            raise InterruptedError("视频裁剪已取消")
        replace_file(temporary_dst, dst_path)
    except BaseException:
        _discard_temp(temporary_dst)
        raise
    return written


def _h264_transcode_command(src: Path, dst: Path) -> list[str]:
    return [
        ffmpeg_executable(),
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(ffmpeg_encode_threads()),
        str(dst),
    ]


def _transcode_avi_to_path(
    src: Path,
    dst: Path,
    *,
    stop_evt: Event | None = None,
) -> bool:
    """将 ``src``（AVI）转码为临时文件并原子替换到 ``dst``，不删源文件；返回是否成功。"""
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=f".{dst.stem}.",
            suffix=".tmp.mp4",
            dir=dst.parent,
            delete=False,
        ) as temporary_file:
            temporary_dst = Path(temporary_file.name)
    except OSError:
        return False

    try:
        command = _h264_transcode_command(src, temporary_dst)
        if stop_evt is None:
            subprocess.run(
                command,
                check=True,
                timeout=FFMPEG_TRANSCODE_TIMEOUT_S,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
            )
        else:
            _run_ffmpeg_cancellable(command, stop_evt)
            if stop_evt.is_set():
                raise InterruptedError("视频转码已取消")
        if not temporary_dst.is_file() or temporary_dst.stat().st_size <= 0:
            raise OSError("ffmpeg produced no output")
        replace_file(temporary_dst, dst)
    except InterruptedError:
        _discard_temp(temporary_dst)
        raise
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        _discard_temp(temporary_dst)
        return False
    except BaseException:
        _discard_temp(temporary_dst)
        raise
    return True


def transcode_to_h264_staged(
    src: Path | None,
    dst: Path,
    *,
    stop_evt: Event | None = None,
) -> Path | None:
    """将原始 AVI 转码到指定暂存 MP4 路径，不修改且不删除源文件。"""
    if src is None:
        return None
    src = Path(src)
    if not src.exists() or src.suffix.lower() != ".avi":
        return None
    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("视频转码已取消")
    target = Path(dst).with_suffix(".mp4")
    if target.resolve(strict=False) == src.resolve(strict=False):
        return None
    return target if _transcode_avi_to_path(src, target, stop_evt=stop_evt) else None


def transcode_to_h264(
    src: Path | None,
    *,
    stop_evt: Event | None = None,
) -> Path | None:
    """Transcode an AVI recording to H.264 MP4 without risking the source."""
    if src is None:
        return None

    src = Path(src)
    if not src.exists() or src.suffix.lower() != ".avi":
        return src
    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("视频转码已取消")

    dst = src.with_suffix(".mp4")
    if dst == src:
        return src

    if not _transcode_avi_to_path(src, dst, stop_evt=stop_evt):
        return src

    try:
        src.unlink()
    except OSError as exc:
        _logger.warning("清理已转码原始 AVI 失败（%s）：%s", src, exc)
    return dst


def h264_pipe_command(
    executable: str,
    *,
    fps: float,
    size: tuple[int, int],
    out_path: Path,
    threads: int | None = None,
) -> list[str]:
    """构造从 stdin 接收 raw BGR24 帧并直接编码为 H.264 MP4（yuv420p）的 ffmpeg 命令。"""
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame size: {size}")
    fps_val = float(fps) if fps and math.isfinite(fps) and fps > 1e-6 else 30.0
    resolved_threads = ffmpeg_encode_threads() if threads is None else _validate_threads(threads)
    return [
        executable,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps_val:.6g}",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(resolved_threads),
        "-f",
        "mp4",
        str(out_path),
    ]


class H264PipeWriter:
    """将 BGR 帧直接通过 stdin 管道送入单个 thread-capped ffmpeg 进程写出 H.264 MP4。"""

    def __init__(
        self,
        process: subprocess.Popen,
        stderr: IO[bytes],
        path: Path,
        *,
        size: tuple[int, int],
        command: list[str],
        stop_evt: Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_s: float = FFMPEG_TRANSCODE_TIMEOUT_S,
    ) -> None:
        self.path = Path(path)
        self._process = process
        self._stderr = stderr
        self._size = (int(size[0]), int(size[1]))
        self._command = list(command)
        self._stop_evt = stop_evt
        self._cancel_check = cancel_check
        self._timeout_s = float(timeout_s)
        self._released = False
        self._aborted = False
        self._timed_out = False
        self._write_deadline: float | None = None
        self._done_evt = Event()
        self.frames = 0
        self._watcher: TaskHandle | None = None
        if stop_evt is not None or cancel_check is not None or self._timeout_s > 0:
            tasks = TaskGroup(f"h264-pipe-{self.path.stem}")
            self._watcher = tasks.spawn("cancel-watch", self._watch_cancel, owner="h264-pipe")

    def _terminate_grace_s(self) -> float:
        return min(_FFMPEG_TERMINATE_TIMEOUT_S, max(0.05, self._timeout_s))

    def _watch_cancel(self, _token: CancelToken) -> None:
        while not self._done_evt.is_set():
            if _is_cancelled(self._stop_evt, self._cancel_check):
                _terminate_process(self._process)
                return
            deadline = self._write_deadline
            if deadline is not None and time.monotonic() >= deadline:
                self._timed_out = True
                _terminate_process(self._process, timeout_s=self._terminate_grace_s())
                return
            self._done_evt.wait(_PIPE_CANCEL_POLL_S)

    def _close_io(self, *, close_stderr: bool = False) -> None:
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        if close_stderr:
            try:
                self._stderr.close()
            except OSError:
                pass

    def _stop_watcher(self) -> None:
        self._done_evt.set()
        if self._watcher is not None:
            self._watcher.join(_FFMPEG_TERMINATE_TIMEOUT_S + 1.0)
            self._watcher = None

    def write(self, frame: np.ndarray) -> None:
        """写入一帧 BGR 图像到 ffmpeg stdin；响应取消并校验尺寸。"""
        if self._released or self._aborted:
            raise RuntimeError("H.264 管道写入器已关闭")
        if _is_cancelled(self._stop_evt, self._cancel_check):
            self.abort()
            raise InterruptedError("视频编码已取消")
        if self._process.poll() is not None:
            detail = read_stderr_tail(self._process, self._stderr)
            raise RuntimeError(
                f"ffmpeg H.264 管道已提前退出（退出码 {self._process.returncode}）"
                + (f"：{detail}" if detail else "")
            )
        height, width = frame.shape[:2]
        if (width, height) != self._size or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"帧尺寸 {frame.shape} 与 H.264 管道预期 {self._size[0]}x{self._size[1]}x3 不符"
            )
        raw = np.ascontiguousarray(frame, dtype=np.uint8)
        stdin = self._process.stdin
        if stdin is None:
            raise RuntimeError("ffmpeg stdin 管道不可用")
        self._write_deadline = time.monotonic() + self._timeout_s if self._timeout_s > 0 else None
        try:
            stdin.write(memoryview(raw))
        except (BrokenPipeError, OSError, ValueError) as exc:
            if _is_cancelled(self._stop_evt, self._cancel_check):
                self.abort()
                raise InterruptedError("视频编码已取消") from exc
            if self._timed_out:
                self.abort()
                raise subprocess.TimeoutExpired(self._command, self._timeout_s) from exc
            try:
                self._process.wait(timeout=_FFMPEG_TERMINATE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                pass
            detail = read_stderr_tail(self._process, self._stderr)
            raise RuntimeError(f"写入 ffmpeg H.264 管道失败：{detail or exc}") from exc
        finally:
            self._write_deadline = None
        if self._timed_out:
            self.abort()
            raise subprocess.TimeoutExpired(self._command, self._timeout_s)
        self.frames += 1

    def abort(self) -> None:
        """幂等中止：立即终止 ffmpeg 子进程、回收监控线程并删除暂存输出。"""
        if self._released:
            return
        self._aborted = True
        self._released = True
        try:
            self._close_io()
            _terminate_process(self._process)
        finally:
            self._stop_watcher()
            self._close_io(close_stderr=True)
            _discard_temp(self.path)

    def _wait_for_exit(self) -> int:
        deadline = time.monotonic() + self._timeout_s
        while True:
            if _is_cancelled(self._stop_evt, self._cancel_check):
                _terminate_process(self._process)
                raise InterruptedError("视频编码已取消")
            code = self._process.poll()
            if code is not None:
                return code
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process(self._process, timeout_s=self._terminate_grace_s())
                raise subprocess.TimeoutExpired(self._command, self._timeout_s)
            wait_s = min(_FFMPEG_POLL_INTERVAL_S, remaining)
            if self._stop_evt is not None:
                self._stop_evt.wait(wait_s)
            else:
                try:
                    self._process.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    pass

    def release(self) -> None:
        """关闭 stdin 并等待 ffmpeg 完成封装；取消时安静清理以免覆盖上层 ``Cancelled``。"""
        if self._released:
            return
        if _is_cancelled(self._stop_evt, self._cancel_check):
            self.abort()
            return
        self._released = True
        try:
            self._close_io()
            code = self._wait_for_exit()
            detail = read_stderr_tail(self._process, self._stderr)
        except BaseException:
            _terminate_process(self._process)
            _discard_temp(self.path)
            raise
        finally:
            self._stop_watcher()
            self._close_io(close_stderr=True)
        if code != 0:
            _discard_temp(self.path)
            raise RuntimeError(
                f"ffmpeg H.264 管道编码失败（退出码 {code}）" + (f"：{detail}" if detail else "")
            )
        if self.frames == 0:
            _discard_temp(self.path)


def open_h264_pipe_writer(
    preferred_path: Path,
    *,
    fps: float,
    size: tuple[int, int],
    threads: int | None = None,
    stop_evt: Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    timeout_s: float = FFMPEG_TRANSCODE_TIMEOUT_S,
) -> tuple[H264PipeWriter, Path, str]:
    """启动单趟 thread-capped ffmpeg H.264 管道编码器，返回 ``(writer, mp4_path, "H264")``。"""
    if _is_cancelled(stop_evt, cancel_check):
        raise InterruptedError("视频编码已取消")
    out_path = Path(preferred_path).with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = h264_pipe_command(
        ffmpeg_executable(), fps=fps, size=size, out_path=out_path, threads=threads
    )
    stderr = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            creationflags=NO_WINDOW,
        )
    except OSError as exc:
        stderr.close()
        raise RuntimeError(f"无法启动 ffmpeg H.264 管道（{command[0]}）：{exc}") from exc
    writer = H264PipeWriter(
        process,
        stderr,
        out_path,
        size=size,
        command=command,
        stop_evt=stop_evt,
        cancel_check=cancel_check,
        timeout_s=timeout_s,
    )
    return writer, out_path, "H264"
