# -*- coding: utf-8 -*-
"""骨架视频导出 ``annotate_video``：逐帧推理、画骨架与手部，写成新视频；匹配预览与录后骨架成片（D-26）共用。

每帧用 ``PoseEngine.annotate``（VIDEO 模式，时间戳取解码帧的 ``t_ms``），与实时预览的 ``render_pose`` 绘制一致；
不画 HUD。writer 由 ``open_writer`` 打开（默认 ``open_video_writer``，H.264 不可用时回退 AVI），帧率与尺寸取源视频。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.foundation.tasks import Cancelled, CancelToken
from core.media.video_source import DecodeOptions, open_video
from core.media.writer import open_video_writer
from core.pose.engine import EngineSpec, create_engine
from core.pose.render import draw_joint_angles, draw_skeleton
from core.pose.sequence import PoseSequence

WriterOpener = Callable[
    ..., tuple[Any, Path, str]
]  # (path, *, fps, size) -> (writer, 实际路径, 编码)
Progress = Callable[[int, int], None]  # (已写帧数, 预计总帧数；未知为 0)


def _build_landmark_lookup(pose_sequence: PoseSequence) -> dict[int, int]:
    """构建已解码帧号到 ``PoseSequence`` 行号的 O(1) 映射。"""
    return {
        int(frame_idx): row_idx
        for row_idx, (frame_idx, is_decoded) in enumerate(
            zip(pose_sequence.frame_index, pose_sequence.decoded)
        )
        if bool(is_decoded)
    }


def annotate_video(
    video: Path | str,
    out_path: Path | str,
    engine: EngineSpec,
    *,
    decode: DecodeOptions = DecodeOptions(),
    cancel: CancelToken | None = None,
    progress: Progress | None = None,
    open_writer: WriterOpener = open_video_writer,
    keep_partial: bool = False,
    pose_sequence: PoseSequence | None = None,
) -> tuple[Path, str, int]:
    """把 ``video`` 画上骨架写到 ``out_path``；返回 ``(实际路径, 编码, 帧数)``。

    提供 ``pose_sequence`` 且 ``engine.enable_hands`` 为 False 时，已覆盖帧直接复用缓存关键点原地绘制，
    免去二次推理；缺失帧或启用手部时回退到 ``PoseEngine.annotate``。
    取消时抛 ``Cancelled``（writer 已释放，部分输出留给调用方处理）；``keep_partial`` 时改为停止并返回已写部分。
    视频打不开抛 ``VideoOpenError``；推理或写出出错原样抛出。
    """
    lookup = (
        _build_landmark_lookup(pose_sequence)
        if pose_sequence is not None and not engine.enable_hands
        else None
    )
    with open_video(video, decode, cancel) as source:
        meta = source.meta
        total = (
            meta.frame_count
            if decode.end is None
            else max(0, int(decode.end) - int(decode.start) + 1)
        )
        writer, actual_path, codec = open_writer(
            Path(out_path), fps=meta.fps, size=(meta.width, meta.height)
        )
        pipe = None
        done = 0
        try:
            if lookup is None:
                pipe = create_engine(engine)
            for frame in source:
                row_idx = lookup.get(frame.index) if lookup is not None else None
                if row_idx is not None and pose_sequence is not None:
                    if bool(pose_sequence.detected[row_idx]):
                        landmarks = pose_sequence.landmarks[row_idx]
                        draw_skeleton(frame.bgr, landmarks, draw_face=engine.draw_pose_face)
                        if engine.draw_joint_angles:
                            draw_joint_angles(frame.bgr, landmarks)
                    annotated = frame.bgr
                else:
                    if pipe is None:
                        pipe = create_engine(engine)
                    annotated, _actions = pipe.annotate(frame.bgr, timestamp_ms=frame.t_ms)
                writer.write(annotated)
                done += 1
                if progress is not None and (done % 5 == 0 or done == total):
                    progress(done, total)
        except Cancelled:
            if not keep_partial:
                raise
        finally:
            writer.release()
            if pipe is not None:
                pipe.close()
    return actual_path, codec, done


__all__ = ["annotate_video"]
