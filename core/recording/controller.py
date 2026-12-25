# -*- coding: utf-8 -*-
"""单路录制的状态机 ``RecordingController``（idle⇄recording⇄paused、懒创建 writer、写错误复位），与 Tk 解耦。

UI 线程经 ``request_toggle()`` 切换状态；采集线程每帧调用 ``write_frame()``，由控制器按状态决定写或跳过；
会话结束时 ``close_session()`` 释放 writer 并复位 idle。真实 I/O 经注入的 ``writer_factory`` 完成，
内部以 ``threading.Lock`` + ``threading.Condition`` 仅保护状态转换与在途写入计数，在锁外执行
``writer.write`` 与 ``writer.release``，避免阻塞 UI 轮询 ``snapshot()`` / ``state``。
多路同边界录制由 ``SegmentRecorder`` 组合本类。
writer 默认在首个 ``write_frame`` 里懒创建；摄像头录像线程改为在别的线程用自己的 writer 工厂预先打开，
再经 ``attach_writer`` 交给控制器（打开不能占着取帧的线程，D-18），段末经 ``release_writer`` 释放并取回释放时的错误。
P4 从 ``core/recording_controller.py`` 原样迁入。
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal, Optional, Protocol, Tuple

from core.foundation.paths import outputs_dir
from core.media.writer import open_video_writer

_logger = logging.getLogger(__name__)

# 录制状态：空闲 / 录制中 / 已暂停
RecordingState = Literal["idle", "recording", "paused"]


class VideoWriterLike(Protocol):
    """writer 句柄的最小协议：写帧与释放。

    真实实现为 ``cv2.VideoWriter``；属性测试可注入记录调用的假对象。
    """

    def write(self, frame) -> None: ...

    def release(self) -> None: ...


# writer 工厂签名：给定目标路径 / fps / size，返回 (writer, 实际落盘路径, codec 标签)。
# 默认绑定到 core.media.writer.open_video_writer。
WriterFactory = Callable[[Path, float, Tuple[int, int]], Tuple[VideoWriterLike, Path, str]]


@dataclass(frozen=True)
class RecordingSnapshot:
    """不可变快照，供 UI 线程刷新状态显示。"""

    state: RecordingState
    result_path: Optional[Path]
    frames_written: int
    last_error: Optional[str]


def _default_path_provider() -> Path:
    """默认保存路径：``outputs_dir()/record_<timestamp>.mp4``。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return outputs_dir() / f"record_{timestamp}.mp4"


def _default_writer_factory(
    path: Path, fps: float, size: Tuple[int, int]
) -> Tuple[VideoWriterLike, Path, str]:
    """默认 writer 工厂：绑定 ``core.media.writer.open_video_writer``。"""
    return open_video_writer(path, fps=fps, size=size)


class RecordingController:
    """录制状态机控制器（线程安全）。"""

    def __init__(
        self,
        writer_factory: WriterFactory = _default_writer_factory,
        path_provider: Callable[[], Path] = _default_path_provider,
    ) -> None:
        self._writer_factory: WriterFactory = writer_factory
        self._path_provider: Callable[[], Path] = path_provider

        self._state: RecordingState = "idle"
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._writer: Optional[VideoWriterLike] = None
        self._writer_gen: int = 0
        self._segment_gen: int = 0
        self._in_flight: dict[int, int] = {}
        self._result_path: Optional[Path] = None
        self._session_active: bool = False
        self._fps: float = 30.0
        self._size: Tuple[int, int] = (0, 0)
        self._frames_written: int = 0
        self._last_error: Optional[str] = None

    @property
    def state(self) -> RecordingState:
        """返回当前录制状态。"""
        with self._lock:
            return self._state

    def begin_session(self, *, fps: float, size: Tuple[int, int]) -> None:
        """会话启动：登记本次会话写入参数，状态保持 idle，不创建 writer（懒创建）。"""
        with self._lock:
            self._fps = fps
            self._size = size
            self._session_active = True
            self._state = "idle"
            self._writer = None
            self._writer_gen += 1
            self._segment_gen += 1
            self._result_path = None
            self._frames_written = 0
            self._last_error = None

    def update_session_size(self, *, size: Tuple[int, int]) -> bool:
        """在 writer 懒创建前用首帧真实尺寸修正会话参数。

        摄像头驱动上报的 ``CAP_PROP_FRAME_WIDTH/HEIGHT`` 可能与实际帧不一致。
        会话未启动或 writer 已创建时拒绝修改，避免中途改变输出尺寸。
        """
        with self._lock:
            if not self._session_active or self._writer is not None:
                return False
            self._size = size
            return True

    @property
    def session_size(self) -> Tuple[int, int]:
        """当前会话登记的输出尺寸（writer 目标宽高）。"""
        with self._lock:
            return self._size

    def request_toggle(self) -> RecordingState:
        """UI 线程调用：idle→recording / recording→paused / paused→recording 循环切换。

        会话未运行（``_session_active`` 为 False）时为 no-op 并保持 ``idle``。
        ``idle→recording`` 仅切换状态：writer 保持 ``None`` 表示"需懒创建"，真正的
        创建延迟到首个 ``write_frame``（任务 2.3）。返回切换后的状态。
        """
        with self._lock:
            if not self._session_active:
                # 会话未运行：no-op，保持 idle（需求 5.1）
                return self._state

            if self._state == "idle":
                # idle→recording：仅置状态，不在此创建 writer（懒创建语义）。
                # writer 仍为 None，首个 write_frame 时再创建。
                self._state = "recording"
            elif self._state == "recording":
                # recording→paused：停止写新帧，保留已写帧与同一 writer。
                self._state = "paused"
            else:  # self._state == "paused"
                # paused→recording：续写同一文件（复用现有 writer，不新建）。
                self._state = "recording"

            return self._state

    def attach_writer(self, writer: VideoWriterLike, actual_path: Path) -> bool:
        """接收一个已打开的 writer，之后的 ``write_frame`` 写入它（不再懒创建）。

        只在录制中且尚无 writer 时接收并返回 True；否则不接收、返回 False，调用方负责释放该 writer。
        """
        with self._lock:
            if not self._session_active or self._state != "recording" or self._writer is not None:
                return False
            self._writer = writer
            self._writer_gen += 1
            self._result_path = Path(actual_path)
            return True

    def write_frame(self, frame) -> None:
        """Worker 线程每帧调用：仅当状态为 recording 时写盘（首帧懒创建 writer）。

        - 短持锁判定状态、捕获或懒创建 writer 并登记在途写入计数；``paused``/``idle``
          直接跳过且不丢弃已写帧（需求 5.5/I4）。
        - 释放锁后执行 ``writer.write(frame)``，确保 ``snapshot()`` / ``state`` 不被编码
          或管道背压阻塞。
        - 写盘完成后重新持锁递减在途计数并唤醒等待释放的调用方：成功时递增
          ``_frames_written``；抛异常时若仍持有该 writer，则摘除句柄、置 ``_last_error``、
          状态复位 ``idle`` 并在锁外释放，异常不外泄到 worker 主循环（需求 5.11）。
        """
        with self._cond:
            # 仅录制中写盘；paused/idle 跳过，保留已写帧不丢弃（I4）。
            if self._state != "recording":
                return

            # 首帧懒创建 writer：取工厂返回的 actual_path 作为落盘路径（编码回退可能改后缀）。
            if self._writer is None:
                try:
                    writer, actual_path, _codec = self._writer_factory(
                        self._path_provider(), self._fps, self._size
                    )
                except Exception as exc:  # noqa: BLE001 - 创建失败需复位并记录
                    self._last_error = str(exc)
                    self._state = "idle"
                    return
                self._writer = writer
                self._writer_gen += 1
                self._result_path = actual_path

            writer = self._writer
            gen = self._writer_gen
            seg_gen = self._segment_gen
            self._in_flight[gen] = self._in_flight.get(gen, 0) + 1

        write_exc: Optional[Exception] = None
        completed = False
        try:
            writer.write(frame)
            completed = True
        except Exception as exc:  # noqa: BLE001 - 任何写入失败都需复位并记录
            write_exc = exc
        finally:
            writer_to_release: Optional[VideoWriterLike] = None
            with self._cond:
                remaining = self._in_flight.get(gen, 1) - 1
                if remaining <= 0:
                    self._in_flight.pop(gen, None)
                    self._cond.notify_all()
                else:
                    self._in_flight[gen] = remaining

                still_owner = self._writer is writer and self._writer_gen == gen
                if completed:
                    if still_owner or self._segment_gen == seg_gen:
                        self._frames_written += 1
                elif write_exc is not None and still_owner:
                    # 释放任何半开资源：摘除句柄、复位状态并在锁外释放，避免与并发停止重复释放。
                    writer_to_release = self._writer
                    self._writer = None
                    self._writer_gen += 1
                    self._last_error = str(write_exc)
                    self._state = "idle"
                    while self._in_flight.get(gen, 0) > 0:
                        self._cond.wait()

            if writer_to_release is not None:
                self._release_writer_outside_lock(writer_to_release, "写帧异常复位")

    @staticmethod
    def _release_writer_outside_lock(writer: VideoWriterLike, stage: str) -> None:
        try:
            writer.release()
        except Exception:
            _logger.warning("录制%s阶段释放 writer 失败", stage, exc_info=True)

    def _detach_writer_locked(self) -> Tuple[Optional[VideoWriterLike], int]:
        writer = self._writer
        gen = self._writer_gen
        self._writer = None
        if writer is not None:
            self._writer_gen += 1
        return writer, gen

    def _wait_in_flight_locked(self, writer: Optional[VideoWriterLike], gen: int) -> None:
        while writer is not None and self._in_flight.get(gen, 0) > 0:
            self._cond.wait()

    def release_writer(self) -> Optional[str]:
        """释放当前 writer 并回到 idle（之后的 ``write_frame`` 跳过，不再懒创建），返回释放时的错误文字；
        没有错误或没有 writer 时为 None。

        录像 writer 在释放时才写完文件（如 ffmpeg 封装进程写 AVI 索引），这一步失败说明文件不完整，
        调用方据此判这一段失败；``stop_recording`` 的释放仍然吞掉错误。路径与帧数保留到 ``stop_recording``。
        """
        with self._cond:
            writer, gen = self._detach_writer_locked()
            if self._session_active:
                self._state = "idle"
            self._wait_in_flight_locked(writer, gen)

        if writer is None:
            return None
        try:
            writer.release()
        except Exception as exc:  # noqa: BLE001 - 释放失败交给调用方判定
            return str(exc) or type(exc).__name__
        return None

    def stop_recording(self) -> Optional[Path]:
        """结束当前录制片段：释放 writer 并将状态复位为 ``idle``，但**保持会话运行**。

        与 ``close_session`` 的区别：本方法不结束会话（``_session_active`` 保持 True），
        因此用户可在同一识别会话内再次「开始录制」生成新的文件片段。用于 UI 上独立的
        「结束录制」按钮（与会话级「停止」解耦）。

        - 锁内原子摘除 writer 并复位状态，等待在途写入结束后在锁外释放 writer；
          无论当前为 ``recording``、``paused`` 还是 ``idle`` 都安全。
        - 复位 ``_state='idle'``，并清空本片段的 ``_result_path``、``_frames_written`` 与
          ``_last_error``，使同一会话内的下次录制干净开始。
        - 会话未运行时为 no-op，返回 ``None``。
        - 返回本片段实际写入路径（曾录制过则为该路径，否则 ``None``）。
        """
        with self._cond:
            if not self._session_active:
                return None
            result_path = self._result_path
            writer, gen = self._detach_writer_locked()
            self._segment_gen += 1
            self._state = "idle"
            self._result_path = None
            self._frames_written = 0
            self._last_error = None
            self._wait_in_flight_locked(writer, gen)

        if writer is not None:
            self._release_writer_outside_lock(writer, "停止录制")
        return result_path

    def close_session(self) -> Optional[Path]:
        """会话结束/停止：释放 writer、复位 idle，返回本会话实际写入路径或 None。

        - 锁内原子摘除 writer、置 ``_session_active=False``、状态复位 ``idle`` 并清空
          ``last_error``，等待在途写入结束后在锁外释放 writer（需求 4.4/5.8）。
        - ``release()`` 自身可能抛异常：防御性吞掉，确保 state/_writer 始终被复位。
        - 清空 ``last_error``，防止已结束会话的错误污染下一种输入模式。
        - 返回本会话实际写入路径：曾录制过则为 ``_result_path``，否则 ``None``。
        """
        with self._cond:
            result_path = self._result_path
            writer, gen = self._detach_writer_locked()
            self._session_active = False
            self._state = "idle"
            self._last_error = None
            self._wait_in_flight_locked(writer, gen)

        if writer is not None:
            self._release_writer_outside_lock(writer, "关闭会话")
        return result_path

    def snapshot(self) -> RecordingSnapshot:
        """返回不可变快照（state、result_path、frames_written、last_error）。"""
        with self._lock:
            return RecordingSnapshot(
                state=self._state,
                result_path=self._result_path,
                frames_written=self._frames_written,
                last_error=self._last_error,
            )
