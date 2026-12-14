# -*- coding: utf-8 -*-
"""考试片段的裁剪步骤：正侧帧数截齐与动作段裁剪，写出 ``front_exam`` / ``side_exam``，作为考试处理计划的第一步。

``ExamClipStep`` 实现 ``core.recording`` 的 ``Step`` 协议，由考试计划的构建方放进计划（``recording`` 不导入本模块）。
裁剪失败不中断片段：记一条 ``exam_clip_failed`` 说明，后续步骤继续用原始录像（与迁移前一致）。

内存约束：禁止把整段双路帧装进 list（1080p×30fps×60s 双路可达数十 GiB）。
一律流式：在非前台录制且资源充足时（复用 ``can_parallel_pose_pair``）允许至多 1 个侧面计数任务
与 1 帧正面预读重叠执行，其余情况退回串行；每个 reader 严格单线程顺序读取并在关闭前收回任务。
P4 从 ``core/exam_clip.py`` 迁入。
取消：逐帧检查 ``cancel``，取消时抛 ``Cancelled`` 并删除写了一半的裁剪产物（关窗不再等裁剪做完，issue #10）。
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.evaluation.segmentation import estimate_action_range
from core.foundation.tasks import Cancelled, CancelToken, translate_interrupted
from core.media.video_source import DecodeOptions, open_video
from core.media.writer import is_mjpeg_avi, open_video_writer, trim_mjpeg_avi
from core.pose.pair_extract import can_parallel_pose_pair
from core.recording import StepContext
from core.workflows.exam.clip_scan import (
    RecordingActiveFlag,
    is_foreground_recording,
    scan_exam_streams,
)

_logger = logging.getLogger(__name__)


# 关窗时为进行中的考试裁剪预留的等待时间（迁移前关窗对裁剪线程的追加预算）
EXAM_CLOSE_BUDGET_S = 30.0


@dataclass
class ClipResult:
    front_path: Path
    side_path: Path
    front_frames: int
    side_frames: int
    warnings: list[str] = field(default_factory=list)
    trim_start: int = 0
    trim_end: int = 0  # exclusive
    meta: dict[str, Any] = field(default_factory=dict)


def align_frame_counts(front_n: int, side_n: int) -> tuple[int, list[str]]:
    """返回截齐后的目标帧数 n = min(front, side)。"""
    warnings: list[str] = []
    front_n = int(front_n)
    side_n = int(side_n)
    if front_n <= 0 or side_n <= 0:
        return 0, ["empty_recording"]
    n = min(front_n, side_n)
    if front_n != side_n:
        warnings.append(f"frame_align: front={front_n} side={side_n} -> n={n} (trim longer tail)")
    return n, warnings


def energy_from_gray_frames(frames: list[np.ndarray]) -> np.ndarray:
    """简易帧差能量，供无 pose 特征时裁剪（仅小样本/测试路径）。"""
    if len(frames) < 2:
        return np.zeros(0, dtype=np.float32)
    diffs: list[float] = []
    prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    for fr in frames[1:]:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = float(np.mean((g - prev) ** 2) ** 0.5)
        diffs.append(d)
        prev = g
    return np.asarray(diffs, dtype=np.float32)


def _check_cancel(cancel: CancelToken | None) -> None:
    if cancel is not None:
        cancel.raise_if_cancelled()


def _allow_clip_overlap(foreground_recording: RecordingActiveFlag | None = False) -> bool:
    """复用双摄容量守卫决策是否允许重叠扫描与单帧预读；前台录制中一律退回串行。"""
    if is_foreground_recording(foreground_recording):
        return False
    return can_parallel_pose_pair(foreground_recording=False)


def _clip_overlap_kwargs(
    clip: Callable[..., ClipResult],
    *,
    allow_overlap: bool,
    foreground_recording: RecordingActiveFlag,
) -> dict[str, Any]:
    """仅向默认 ``prepare_exam_pair`` 或声明支持相应参数的自定义 ``clip`` 透传重叠开关。"""
    extras: dict[str, Any] = {
        "parallel_scan": allow_overlap,
        "read_ahead": allow_overlap,
        "foreground_recording": foreground_recording,
    }
    if clip is prepare_exam_pair:
        return extras
    try:
        params = tuple(inspect.signature(clip).parameters.values())
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return extras
    accepted = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in extras.items() if k in accepted}


def _cancel_predicate(cancel: CancelToken | None) -> Callable[[], bool] | None:
    if cancel is None:
        return None

    def _is_cancelled() -> bool:
        try:
            cancel.raise_if_cancelled()
        except Cancelled:
            return True
        return False

    return _is_cancelled


def _discard_partial(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _logger.warning("清理考试裁剪半成品失败（%s）：%s", path, exc)


def _stream_write_range(
    path: Path,
    out_path: Path,
    *,
    start: int,
    end: int,
    fps: float,
    size_hint: tuple[int, int] | None = None,
    cancel: CancelToken | None = None,
) -> tuple[Path, int]:
    """流式写出 [start, end) 帧到 out_path；返回实际路径与写出帧数。取消或异常时删除写了一半的文件。"""
    if end <= start:
        raise RuntimeError("裁剪区间为空")
    writer = None
    opened = False
    out = out_path
    written = 0
    # 尽量 seek 并核对位置；不可靠时重开顺序跳过
    source = open_video(path, DecodeOptions(start=start, end=end - 1, seek="verified"))
    try:
        for frame in source:
            _check_cancel(cancel)
            fr = frame.bgr
            if fr is None:
                break
            if writer is None:
                h, w = fr.shape[:2]
                if size_hint and size_hint[0] > 0 and size_hint[1] > 0:
                    w, h = size_hint
                out.parent.mkdir(parents=True, exist_ok=True)
                writer, out, _codec = open_video_writer(out_path, fps=float(fps), size=(w, h))
                opened = True
            writer.write(fr)
            written += 1
            del fr
    except BaseException:
        if writer is not None:
            writer.release()
            writer = None
            _discard_partial(out)
        raise
    finally:
        if writer is not None:
            writer.release()
        source.close()
    if written <= 0:
        if opened:
            _discard_partial(out)
        raise RuntimeError(f"裁剪写出 0 帧：{path}")
    return out, written


def _aligned_range(
    front_source: Path,
    side_source: Path,
    n: int,
    warnings: list[str],
    *,
    trim_head_s: float,
    trim_tail_s: float,
    use_pixel_energy: bool,
    is_static: bool = False,
    cancel: CancelToken | None = None,
    parallel_scan: bool = False,
    read_ahead: bool = False,
    foreground_recording: RecordingActiveFlag | None = False,
) -> tuple[int, int, int, float, tuple[int, int], tuple[int, int]]:
    """读出两路实际可读帧数并估计动作区间；返回 (start, end, 截齐帧数, fps, 正面尺寸, 侧面尺寸)。"""
    energy, front_n, fps_f, size_f, side_n, fps_s, size_s = scan_exam_streams(
        front_source,
        side_source,
        n,
        use_pixel_energy=use_pixel_energy,
        is_static=is_static,
        cancel=cancel,
        parallel_scan=parallel_scan,
        read_ahead=read_ahead,
        foreground_recording=foreground_recording,
    )
    if front_n <= 0 or side_n <= 0:
        raise RuntimeError("无法读取录制帧")

    n2 = min(front_n, side_n)
    if n2 < n:
        warnings.append(f"read_short: expected {n} got front={front_n} side={side_n}")
    if energy is not None and energy.size > max(0, n2 - 1):
        energy = energy[: max(0, n2 - 1)]

    fps = float(fps_f or fps_s or 30.0)
    start, end, trim_warnings = estimate_action_range(
        n2,
        fps=fps,
        energy=energy,
        is_static=is_static,
        trim_head_s=trim_head_s,
        trim_tail_s=trim_tail_s,
    )
    warnings.extend(trim_warnings)
    if end <= start:
        start, end = 0, n2
        warnings.append("clip_empty_fallback_full")
    return start, end, n2, fps, size_f, size_s


def _write_single_range(
    path: Path,
    out_dir: Path,
    view: str,
    *,
    start: int,
    end: int,
    fps: float,
    size_hint: tuple[int, int] | None,
    cancel: CancelToken | None,
) -> tuple[Path, int, bool]:
    """写出单路 [start, end)；MJPG AVI 走包级无损流拷贝输出 .avi，其余格式优先直写 H.264 .mp4（无编码器时自动回退 .avi）。"""
    if is_mjpeg_avi(path):
        avi_out = out_dir / f"{view}_exam.avi"
        _check_cancel(cancel)
        with translate_interrupted(cancel):
            written = trim_mjpeg_avi(
                path,
                avi_out,
                start_frame=start,
                end_frame=end,
                cancel_check=_cancel_predicate(cancel),
            )
        return avi_out, written, True
    mp4_out = out_dir / f"{view}_exam.mp4"
    out, written = _stream_write_range(
        path,
        mp4_out,
        start=start,
        end=end,
        fps=fps,
        size_hint=size_hint,
        cancel=cancel,
    )
    return out, written, False


def _write_aligned_pair(
    sources: tuple[Path, Path],
    out_dir: Path,
    sizes: tuple[tuple[int, int], tuple[int, int]],
    *,
    start: int,
    end: int,
    fps: float,
    warnings: list[str],
    cancel: CancelToken | None = None,
) -> tuple[Path, Path, int, bool]:
    """写出两路 [start, end) 并保证写出帧数一致（不一致时按较短一路重写），返回 (正面, 侧面, 帧数, 是否全无损直裁)。

    取消或异常时删除本次已写完的产物（写了一半的那一路由底层写出函数删除），不留半套裁剪结果。
    """
    created: list[Path] = []
    try:
        return _write_pair_outputs(
            sources,
            out_dir,
            sizes,
            created,
            start=start,
            end=end,
            fps=fps,
            warnings=warnings,
            cancel=cancel,
        )
    except BaseException:
        for path in dict.fromkeys(created):
            _discard_partial(path)
        raise


def _write_pair_outputs(
    sources: tuple[Path, Path],
    out_dir: Path,
    sizes: tuple[tuple[int, int], tuple[int, int]],
    created: list[Path],
    *,
    start: int,
    end: int,
    fps: float,
    warnings: list[str],
    cancel: CancelToken | None,
) -> tuple[Path, Path, int, bool]:
    """``_write_aligned_pair`` 的写出与再截齐；每写完一路把产物路径记进 ``created``。"""
    views = ("front", "side")
    copied = [False, False]

    def write(i: int, stop: int) -> tuple[Path, int]:
        size = sizes[i]
        out, count, stream_copy = _write_single_range(
            sources[i],
            out_dir,
            views[i],
            start=start,
            end=stop,
            fps=fps,
            size_hint=size if size[0] > 0 else None,
            cancel=cancel,
        )
        copied[i] = stream_copy
        created.append(out)
        return out, count

    (front_out, front_written), (side_out, side_written) = write(0, end), write(1, end)
    # 再次截齐：元数据与文件必须一致，禁止「假帧数 + 完整长文件」绕过 postprocess 校验
    written = min(front_written, side_written)
    if front_written != side_written:
        warnings.append(
            f"clip_write_mismatch: front={front_written} side={side_written} -> retrim {written}"
        )
        if front_written > written:
            front_out, front_written = write(0, start + written)
        if side_written > written:
            side_out, side_written = write(1, start + written)
        written = min(front_written, side_written)
        if front_written != side_written:
            # 仍不一致则失败，避免错误评分
            raise RuntimeError(
                f"clip re-trim still mismatched: front={front_written} side={side_written}"
            )
    source_resolved = {src.resolve(strict=False) for src in sources}
    for view, out in (("front", front_out), ("side", side_out)):
        opposite_suffix = ".avi" if out.suffix.lower() == ".mp4" else ".mp4"
        sibling = out_dir / f"{view}_exam{opposite_suffix}"
        if sibling != out and sibling.resolve(strict=False) not in source_resolved:
            _discard_partial(sibling)
    return front_out, side_out, written, all(copied)


def prepare_exam_pair(
    front_source: Path,
    side_source: Path,
    *,
    front_frames: int,
    side_frames: int,
    out_dir: Path,
    trim_head_s: float = 0.5,
    trim_tail_s: float = 0.8,
    use_pixel_energy: bool = True,
    is_static: bool = False,
    cancel: CancelToken | None = None,
    parallel_scan: bool = False,
    read_ahead: bool = False,
    foreground_recording: RecordingActiveFlag | None = False,
) -> ClipResult:
    """截齐 + 裁剪，写出 front_exam / side_exam（MJPG AVI 走无损流拷贝，其余流式写出，峰值内存 O(1 帧)）。``cancel`` 取消时抛 ``Cancelled``。"""
    front_source = Path(front_source)
    side_source = Path(side_source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n, warnings = align_frame_counts(front_frames, side_frames)
    if n <= 0:
        raise RuntimeError("录制帧数为 0，无法派发")
    start, end, n2, fps, size_f, size_s = _aligned_range(
        front_source,
        side_source,
        n,
        warnings,
        trim_head_s=trim_head_s,
        trim_tail_s=trim_tail_s,
        use_pixel_energy=use_pixel_energy,
        is_static=is_static,
        cancel=cancel,
        parallel_scan=parallel_scan,
        read_ahead=read_ahead,
        foreground_recording=foreground_recording,
    )
    front_out, side_out, written, stream_copied = _write_aligned_pair(
        (front_source, side_source),
        out_dir,
        (size_f, size_s),
        start=start,
        end=end,
        fps=fps,
        warnings=warnings,
        cancel=cancel,
    )
    return ClipResult(
        front_path=front_out,
        side_path=side_out,
        front_frames=written,
        side_frames=written,
        warnings=warnings,
        trim_start=start,
        trim_end=start + written,
        meta={
            "aligned_n": n2,
            "fps": fps,
            "source_front_frames": front_frames,
            "source_side_frames": side_frames,
            "streamed": True,
            "stream_copy": stream_copied,
        },
    )


@dataclass(frozen=True)
class ExamClipStep:
    """考试计划的第一步（io 线）：截齐并裁剪正侧录像，后续步骤改用裁剪产物。

    裁剪逐帧响应取消：关窗取消时抛 ``Cancelled``，由 finalizer 发布唯一的取消终态（issue #10）。
    ``EXAM_CLOSE_BUDGET_S`` 是关窗等待的上限；考试任务跑在守护执行线上，超出预算也不会拖住进程退出。
    """

    clip: Callable[..., ClipResult] = prepare_exam_pair
    is_static: bool = False
    lane: str = "io"

    def run(self, ctx: StepContext, cancel: CancelToken) -> None:
        if ctx.segment_dir is None:
            return None
        try:
            allow_overlap = _allow_clip_overlap(ctx.foreground_recording)
            kwargs: dict[str, Any] = {
                "front_frames": ctx.frames.get("front", 0),
                "side_frames": ctx.frames.get("side", 0),
                "out_dir": ctx.segment_dir,
                "cancel": cancel,
                **_clip_overlap_kwargs(
                    self.clip,
                    allow_overlap=allow_overlap,
                    foreground_recording=ctx.foreground_recording,
                ),
            }
            if self.is_static:
                kwargs["is_static"] = True
            result = self.clip(
                ctx.sources["front"],
                ctx.sources["side"],
                **kwargs,
            )
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - 裁剪失败时退回原始录像，由后续步骤校验
            ctx.notes.append(f"exam_clip_failed: {exc}")
            return None
        ctx.sources["front"] = Path(result.front_path)
        ctx.sources["side"] = Path(result.side_path)
        ctx.frames["front"] = int(result.front_frames)
        ctx.frames["side"] = int(result.side_frames)
        ctx.notes.extend(result.warnings)
        return None
