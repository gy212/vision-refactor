# -*- coding: utf-8 -*-
"""证据原始帧的统一读取计划、单趟批量解码与字节预算缓存，供 HTML 导出、历史窗与桌面结果页共用。

按视频路径聚合唯一非负帧号并升序交由 L1 ``iter_frames_at`` 单趟解码；提供按字节预算分批规划、
目标收集与剩余检查项排序及按 ``(记录身份, 视频身份, 帧号)`` 隔离的只读原帧 LRU 缓存，不涉及任何线程、锁或 Tk 对象。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.foundation.tasks import CancelToken
from core.media.segment_layout import SegmentLayout
from core.reporting.evidence import iter_evidence_raw_frames, resolve_explicit_video_path
from core.reporting.evidence_selection import EvidenceSelection
from core.reporting.practice_types import NormalizedCheck, parse_nonneg_int

DEFAULT_RAW_FRAME_BUDGET_BYTES = 128 * 1024 * 1024  # 128 MiB 原帧字节预算
DEFAULT_ESTIMATED_FRAME_BYTES = 1920 * 1080 * 3  # 未知分辨率时按 1080p BGR 估算

VideoIdentity = tuple[str, int, int]
RawFrameKey = tuple[str, VideoIdentity, int]
CheckViewSelector = Callable[
    [NormalizedCheck, Mapping[str, Mapping[str, Any]]],
    Mapping[str, EvidenceSelection],
]


@dataclass(frozen=True)
class VideoFrameReadTask:
    """单路视频的一次升序批量读帧计划。"""

    video_path: Path
    frame_indices: tuple[int, ...]


def resolve_video_identity(path: Path) -> VideoIdentity:
    """将本地视频路径解析为包含规范路径、字节大小与修改时间的身份键，防止同名覆写串图。"""
    resolved = path.resolve(strict=False)
    try:
        stat = path.stat()
    except OSError:
        return (str(resolved), -1, -1)
    return (str(resolved), int(stat.st_size), int(stat.st_mtime_ns))


def resolve_record_identity(record: Mapping[str, Any], cache_prefix: str = "") -> str:
    """生成记录级隔离标识：显式前缀优先，其次记录 id 与学号，无 id 时按学员与动作元信息隔离。"""
    if cache_prefix:
        return cache_prefix
    rec_id = record.get("id")
    student_id = str(record.get("studentId") or "")
    if rec_id:
        return f"{rec_id}:{student_id}" if student_id else str(rec_id)
    parts = (
        student_id,
        str(record.get("action") or ""),
        str(record.get("stance") or ""),
        str(record.get("createdAt") or ""),
    )
    if any(parts):
        return "anon:" + ":".join(parts)
    return "exam"


def _has_explicit_path_entry(video_paths: Mapping[str, Path | str] | None, view: str) -> bool:
    if not isinstance(video_paths, Mapping) or view not in video_paths:
        return False
    raw = video_paths.get(view)
    if isinstance(raw, Path):
        return bool(str(raw).strip())
    if isinstance(raw, str):
        return bool(raw.strip())
    return raw is not None


def resolve_view_video_path(
    record: Mapping[str, Any],
    view: str,
    video_dir: Path | None,
    *,
    video_paths: Mapping[str, Path | str] | None = None,
) -> Path | None:
    """解析结果页某一视角的本地视频路径，区分显式评分来源与未指定来源的兼容目录查找。

    一旦 ``video_paths`` 提供了显式评分来源，或 ``record["videos"]`` 为当前视角声明显式文件名，
    对应文件缺失、越界或为符号链接时立即返回 ``None`` 仅降级该侧，绝不回退读取时间起点不同的原片。
    仅对未指定来源的兼容记录才按 ``video_dir`` 查找；若同目录已存在 ``*_exam`` 裁片则绝不退回未裁原片。
    """
    if isinstance(video_paths, Mapping):
        if _has_explicit_path_entry(video_paths, view):
            return resolve_explicit_video_path(video_paths, view)
        if any(_has_explicit_path_entry(video_paths, key) for key in video_paths):
            return None
    if video_dir is None:
        return None
    videos = record.get("videos")
    explicit_name = videos.get(view) if isinstance(videos, Mapping) else None
    if isinstance(explicit_name, str) and explicit_name.strip():
        return SegmentLayout.resolve_contained(video_dir, explicit_name)
    for exam_name in (f"{view}_exam.mp4", f"{view}_exam.avi"):
        resolved = SegmentLayout.resolve_contained(video_dir, exam_name)
        if resolved is not None:
            return resolved
    if any(
        SegmentLayout.resolve_contained(video_dir, f"{other}_exam{ext}") is not None
        for other in ("front", "side")
        if other != view
        for ext in (".mp4", ".avi")
    ):
        return None
    for fallback in (f"{view}.mp4", f"{view}.avi"):
        resolved = SegmentLayout.resolve_contained(video_dir, fallback)
        if resolved is not None:
            return resolved
    return None


def plan_video_frame_reads(
    requests: Iterable[tuple[Path, int]],
) -> tuple[VideoFrameReadTask, ...]:
    """将跨检查项的 ``(视频路径, 帧号)`` 请求合并为每路视频升序、去重的单趟读取计划。"""
    grouped: dict[Path, set[int]] = {}
    for video_path, raw_index in requests:
        frame_idx = parse_nonneg_int(raw_index)
        if frame_idx is None:
            continue
        path = video_path if isinstance(video_path, Path) else Path(video_path)
        grouped.setdefault(path, set()).add(frame_idx)
    return tuple(
        VideoFrameReadTask(video_path=path, frame_indices=tuple(sorted(indices)))
        for path, indices in grouped.items()
        if indices
    )


def plan_chunked_video_reads(
    ordered_requests: Sequence[tuple[Path, int]],
    *,
    max_bytes: int,
    bytes_per_video: Mapping[Path, int] | None = None,
    default_frame_bytes: int = DEFAULT_ESTIMATED_FRAME_BYTES,
) -> tuple[tuple[VideoFrameReadTask, ...], ...]:
    """按浏览顺序去重并依字节预算分批，每批内部按视频合并为升序单趟计划。"""
    if max_bytes <= 0:
        return ()
    known = bytes_per_video or {}
    fallback_bytes = max(known.values()) if known else max(1, int(default_frame_bytes))
    deduped: list[tuple[Path, int]] = []
    seen: set[tuple[Path, int]] = set()
    for video_path, raw_index in ordered_requests:
        frame_idx = parse_nonneg_int(raw_index)
        if frame_idx is None:
            continue
        path = video_path if isinstance(video_path, Path) else Path(video_path)
        pair = (path, frame_idx)
        if pair in seen:
            continue
        seen.add(pair)
        deduped.append(pair)
    if not deduped:
        return ()
    chunks: list[tuple[VideoFrameReadTask, ...]] = []
    current: list[tuple[Path, int]] = []
    used_bytes = 0
    for path, frame_idx in deduped:
        if path in known and int(known[path]) > max_bytes:
            continue
        est = int(known.get(path, fallback_bytes))
        if current and used_bytes + est > max_bytes:
            chunks.append(plan_video_frame_reads(current))
            current = []
            used_bytes = 0
        current.append((path, frame_idx))
        used_bytes += est
    if current:
        chunks.append(plan_video_frame_reads(current))
    return tuple(chunks)


def iter_planned_evidence_frames(
    tasks: Sequence[VideoFrameReadTask],
    *,
    cancel: CancelToken | None = None,
) -> Iterator[tuple[Path, int, np.ndarray]]:
    """按读取计划逐路顺序解码原始 BGR 帧，响应 ``CancelToken`` 取消。"""
    for task in tasks:
        if cancel is not None:
            cancel.raise_if_cancelled()
        for pos, raw_bgr in iter_evidence_raw_frames(
            task.video_path, task.frame_indices, cancel=cancel
        ):
            yield task.video_path, pos, raw_bgr


def freeze_raw_frame(frame: np.ndarray) -> np.ndarray:
    """将刚解码的独占帧就地置为只读，避免入缓存时额外拷贝。"""
    if isinstance(frame, np.ndarray) and frame.flags.writeable and frame.base is None:
        frame.setflags(write=False)
    return frame


def order_remaining_checks(
    checks: Sequence[NormalizedCheck],
    current_check_id: str | None,
    *,
    wrap: bool = True,
) -> list[NormalizedCheck]:
    """按当前浏览位置排列其余检查项；``wrap=False`` 时仅向后延续不回卷。"""
    if not current_check_id:
        return list(checks) if wrap else []
    for idx, check in enumerate(checks):
        if check.id == current_check_id:
            if wrap:
                return [*checks[idx + 1 :], *checks[:idx]]
            return list(checks[idx + 1 :])
    if not wrap:
        return []
    return [check for check in checks if check.id != current_check_id]


def collect_check_frame_targets(
    record: Mapping[str, Any],
    checks: Sequence[NormalizedCheck],
    catalog: Mapping[str, Mapping[str, Any]],
    video_dir: Path | None,
    *,
    views: Sequence[str],
    select_views: CheckViewSelector,
    video_paths: Mapping[str, Path | str] | None = None,
    cache_prefix: str = "",
    current_check_id: str | None = None,
    wrap: bool = True,
) -> tuple[list[tuple[Path, int]], dict[tuple[Path, int], RawFrameKey]]:
    """无锁提取其余检查项的去重 ``(视频路径, 帧号)`` 列表及对应 ``RawFrameKey`` 映射。"""
    record_identity = resolve_record_identity(record, cache_prefix)
    resolved_paths: dict[str, Path | None] = {}
    identities: dict[Path, VideoIdentity] = {}
    ordered_pairs: list[tuple[Path, int]] = []
    key_by_target: dict[tuple[Path, int], RawFrameKey] = {}
    seen_pairs: set[tuple[Path, int]] = set()
    for check in order_remaining_checks(checks, current_check_id, wrap=wrap):
        picked = select_views(check, catalog)
        for view in views:
            selected = picked.get(view)
            ev = catalog.get(selected.ref) if selected is not None else None
            if ev is None:
                continue
            frame_idx = parse_nonneg_int(ev.get("frame", 0))
            if frame_idx is None:
                continue
            if view not in resolved_paths:
                resolved_paths[view] = resolve_view_video_path(
                    record, view, video_dir, video_paths=video_paths
                )
            video_path = resolved_paths[view]
            if video_path is None:
                continue
            pair = (video_path, frame_idx)
            if pair in seen_pairs:
                continue
            if video_path not in identities:
                identities[video_path] = resolve_video_identity(video_path)
            seen_pairs.add(pair)
            ordered_pairs.append(pair)
            key_by_target[pair] = (record_identity, identities[video_path], frame_idx)
    return ordered_pairs, key_by_target


class RawFrameCache:
    """按 ``RawFrameKey`` 索引、受字节预算约束的只读原始 BGR 帧 LRU 缓存。"""

    def __init__(self, max_bytes: int = DEFAULT_RAW_FRAME_BUDGET_BYTES) -> None:
        if max_bytes < 0:
            raise ValueError(f"原帧缓存字节预算不能为负：{max_bytes}")
        self._max_bytes = int(max_bytes)
        self._entries: OrderedDict[RawFrameKey, np.ndarray] = OrderedDict()
        self._total_bytes = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def contains(self, key: RawFrameKey) -> bool:
        return key in self._entries

    def get(self, key: RawFrameKey) -> np.ndarray | None:
        frame = self._entries.get(key)
        if frame is None:
            return None
        self._entries.move_to_end(key)
        return frame

    def peek_nbytes(self, key: RawFrameKey) -> int:
        """在不改变 LRU 顺序的前提下查询已缓存帧的字节数。"""
        frame = self._entries.get(key)
        return int(frame.nbytes) if frame is not None else 0

    def demote(self, keys: Iterable[RawFrameKey]) -> None:
        """将已浏览过的帧移至 LRU 淘汰端，避免紧预算下先驱逐尚未浏览的预取帧。"""
        for key in keys:
            if key in self._entries:
                self._entries.move_to_end(key, last=False)

    def can_fit_without_eviction(self, nbytes: int) -> bool:
        return self._total_bytes + int(nbytes) <= self._max_bytes

    def put(
        self,
        key: RawFrameKey,
        frame: np.ndarray,
        *,
        evict: bool = True,
        protected: Iterable[RawFrameKey] = (),
    ) -> bool:
        """存入只读原帧；单帧超预算或禁止驱逐且余量不足时返回 False，绝不突破 ``max_bytes``。"""
        nbytes = int(frame.nbytes)
        if nbytes > self._max_bytes:
            return False
        existing = self._entries.pop(key, None)
        if existing is not None:
            self._total_bytes -= int(existing.nbytes)
        if not evict and self._total_bytes + nbytes > self._max_bytes:
            if existing is not None:
                self._entries[key] = existing
                self._total_bytes += int(existing.nbytes)
            return False
        protected_set = set(protected)
        if self._total_bytes + nbytes > self._max_bytes:
            evictable = [k for k in self._entries if k not in protected_set]
            for victim in evictable:
                if self._total_bytes + nbytes <= self._max_bytes:
                    break
                removed = self._entries.pop(victim)
                self._total_bytes -= int(removed.nbytes)
        if self._total_bytes + nbytes > self._max_bytes:
            if existing is not None:
                self._entries[key] = existing
                self._total_bytes += int(existing.nbytes)
            return False
        stored = frame
        if isinstance(stored, np.ndarray) and (stored.flags.writeable or stored.base is not None):
            stored = stored.copy()
            stored.setflags(write=False)
        self._entries[key] = stored
        self._total_bytes += nbytes
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0
