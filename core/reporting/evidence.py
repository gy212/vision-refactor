# -*- coding: utf-8 -*-
"""练习证据帧：从历史录像取出指定帧并叠加相关关节，供结果页与图文报告共用（原 ``feedback_report`` 的截帧部分）。

解码只经 ``media.video_source``（单帧 ``read_frame_at`` / 批量单趟 ``iter_frames_at``）；录像路径只经 ``SegmentLayout.resolve_contained`` 定位。
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Mapping
import inspect
import io
import logging
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

from core.foundation.tasks import Cancelled, CancelToken
from core.media.segment_layout import SegmentLayout
from core.media.video_source import iter_frames_at, read_frame_at
from core.reporting.practice_types import finite_float

_logger = logging.getLogger(__name__)
_DEFAULT_ITER_FRAMES_AT = iter_frames_at

SKELETON_BONES = [
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32),
    (9, 10),
    (0, 9),
    (0, 10),
]


def is_valid_point(pt: Any) -> bool:
    """Validate that pt is a sequence of at least 2 finite numeric coordinates."""
    if not isinstance(pt, (list, tuple, np.ndarray)):
        return False
    if len(pt) < 2:
        return False
    return (
        finite_float(pt[0], allow_str=True) is not None
        and finite_float(pt[1], allow_str=True) is not None
    )


def resolve_explicit_video_path(
    video_paths: Mapping[str, Path | str] | None, view: str
) -> Path | None:
    """从显式视频路径映射解析指定视角的本地视频文件（拒绝空值、非文件与符号链接）。"""
    if not isinstance(video_paths, Mapping):
        return None
    raw = video_paths.get(view)
    if not raw or not isinstance(raw, (str, Path)):
        return None
    path = Path(raw)
    if not path.is_file() or path.is_symlink():
        return None
    return path


def resolve_record_video_path(
    history_root: Path | None,
    record_id: str,
    view: str,
    videos: Mapping[str, Any] | None = None,
    *,
    video_paths: Mapping[str, Path | str] | None = None,
) -> Path | None:
    """解析某一视角的原录像：显式 ``video_paths`` 优先，否则按 32-hex 历史记录目录受管路径解析。"""
    if video_paths is not None:
        return resolve_explicit_video_path(video_paths, view)
    if (
        history_root is None
        or not isinstance(record_id, str)
        or not re.fullmatch(r"[0-9a-f]{32}", record_id)
    ):
        return None
    filename = (videos or {}).get(view)
    if not filename or not isinstance(filename, str):
        return None
    return SegmentLayout.resolve_contained(history_root, record_id, filename)


def _pixel(pt: Any, h: int) -> tuple[int, int]:
    """高度归一坐标 → 像素：x、y 都乘画面高度。"""
    return int(round(float(pt[0]) * h)), int(round(float(pt[1]) * h))


def _draw_bones(frame: np.ndarray, pts: Any, vmask: list, highlight_joints: set[int]) -> None:
    h, w = frame.shape[:2]
    for j1, j2 in SKELETON_BONES:
        if (
            j1 in highlight_joints
            and j2 in highlight_joints
            and j1 < len(vmask)
            and j2 < len(vmask)
            and vmask[j1]
            and vmask[j2]
            and j1 < len(pts)
            and j2 < len(pts)
        ):
            p1 = pts[j1]
            p2 = pts[j2]
            if is_valid_point(p1) and is_valid_point(p2):
                x1, y1 = _pixel(p1, h)
                x2, y2 = _pixel(p2, h)
                if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
                    cv2.line(frame, (x1, y1), (x2, y2), (235, 99, 37), max(2, h // 250))


def _draw_joints(
    frame: np.ndarray, pts: Any, vmask: list, highlight_joints: set[int] | None
) -> None:
    h, w = frame.shape[:2]
    for idx in range(min(len(pts), len(vmask))):
        if not vmask[idx] or not is_valid_point(pts[idx]):
            continue
        px, py = _pixel(pts[idx], h)
        if not (0 <= px < w and 0 <= py < h):
            continue
        if highlight_joints and idx in highlight_joints:
            rad = max(4, h // 140)
            cv2.circle(frame, (px, py), rad + 2, (255, 255, 255), 2)
            cv2.circle(frame, (px, py), rad, (14, 64, 235), -1)
        else:
            rad = max(2, h // 300)
            cv2.circle(frame, (px, py), rad, (0, 220, 100), -1)


def annotate_evidence_frame(
    frame: np.ndarray,
    *,
    landmarks: Any = None,
    valid_mask: list | None = None,
    highlight_joints: set[int] | None = None,
) -> np.ndarray:
    """在原始 BGR 帧副本上绘制高度归一化关键点与高亮骨架，不修改调用方持有的原帧。"""
    canvas = frame.copy()
    if landmarks is not None and len(landmarks) > 0:
        pts = (
            landmarks if isinstance(landmarks, (list, tuple, np.ndarray)) else np.asarray(landmarks)
        )
        vmask = valid_mask if valid_mask is not None else [True] * len(pts)
        if highlight_joints:
            _draw_bones(canvas, pts, vmask, highlight_joints)
        _draw_joints(canvas, pts, vmask, highlight_joints)
    return canvas


def _accepts_cancel_kwarg(fn: Any) -> bool:
    if fn is _DEFAULT_ITER_FRAMES_AT:
        return True
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "cancel" or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def iter_evidence_raw_frames(
    video_path: Path,
    frame_indices: Iterable[int],
    *,
    cancel: CancelToken | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """校验受管视频路径（非目录、非符号链接）后，按升序单趟流式产出唯一原始 BGR 帧。"""
    if cancel is not None:
        cancel.raise_if_cancelled()
    path = video_path if isinstance(video_path, Path) else Path(video_path)
    if not path.is_file() or path.is_symlink():
        return
    try:
        if cancel is not None and _accepts_cancel_kwarg(iter_frames_at):
            yield from iter_frames_at(path, frame_indices, cancel=cancel)
            return
        for pos, frame in iter_frames_at(path, frame_indices):
            if cancel is not None:
                cancel.raise_if_cancelled()
            yield pos, frame
    except Cancelled:
        raise
    except Exception:
        _logger.debug("批量读取证据帧失败：%s", path, exc_info=True)


def extract_evidence_frame(
    video_path: Path,
    frame_idx: int,
    landmarks: list | None = None,
    valid_mask: list | None = None,
    highlight_joints: set[int] | None = None,
    *,
    cancel: CancelToken | None = None,
) -> np.ndarray | None:
    """Extract single frame from OpenCV video, paint height-normalized landmarks and skeleton.

    Coordinates scaling strictly enforces height-normalization:
    pixel_x = round(point[0] * h)
    pixel_y = round(point[1] * h)
    """
    if cancel is not None:
        cancel.raise_if_cancelled()
    if not isinstance(video_path, Path):
        video_path = Path(video_path)
    if not video_path.is_file() or video_path.is_symlink():
        return None
    try:
        frame = read_frame_at(video_path, frame_idx)
    except Cancelled:
        raise
    except Exception:
        _logger.debug("读取证据帧失败：%s#%s", video_path, frame_idx, exc_info=True)
        return None
    if cancel is not None:
        cancel.raise_if_cancelled()
    if frame is None:
        return None
    return annotate_evidence_frame(
        frame,
        landmarks=landmarks,
        valid_mask=valid_mask,
        highlight_joints=highlight_joints,
    )


def frame_to_data_uri(frame: np.ndarray, max_edge: int = 480, quality: int = 80) -> str:
    """Convert OpenCV BGR image to JPEG Base64 Data URI."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    if max(pil_img.size) > max_edge:
        pil_img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_str}"
