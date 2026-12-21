# -*- coding: utf-8 -*-
"""批处理原始骨架（``.npz``）按任务临时暂存、输入顺序去重与失败清理。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from core.foundation import temporary_sibling
from core.pose import extract_pose_raw

ExtractRawFn = Callable[..., tuple[np.ndarray, dict[str, Any]]]
_logger = logging.getLogger(__name__)


def _unlink_temp(path: Path, action: str) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _logger.warning("%s（%s）：%s", action, path, exc)


def save_raw_npz(path: Path, arr: np.ndarray, meta: dict[str, Any]) -> None:
    """以显式二进制句柄写入压缩 ``.npz``，避免临时 ``.tmp`` 路径被 numpy 自动追加 ``.npz``。"""
    with open(path, "wb") as fh:
        np.savez_compressed(fh, landmarks=arr, meta=np.array(meta, dtype=object))


class RawSkeletonStager:
    """将各并发任务的原始骨架先写入唯一临时文件，收尾按输入顺序去重并交由调用方成组提交。"""

    def __init__(self, skeleton_dir: Path) -> None:
        self._skeleton_dir = Path(skeleton_dir)
        self._lock = threading.Lock()
        self._created: list[Path] = []

    def stage(self, filename: str, arr: np.ndarray, meta: dict[str, Any]) -> tuple[Path, Path]:
        self._skeleton_dir.mkdir(parents=True, exist_ok=True)
        target = self._skeleton_dir / filename
        tmp = temporary_sibling(target)
        with self._lock:
            self._created.append(tmp)
        save_raw_npz(tmp, arr, meta)
        return tmp, target

    def resolve_in_order(
        self, staged_pairs: Sequence[tuple[Path, Path]]
    ) -> list[tuple[Path, Path]]:
        """按输入顺序去重同名目标（后序覆盖前序，清理不同源路径的被覆盖临时文件）。"""
        if not staged_pairs:
            return []
        chosen: dict[str, tuple[Path, Path]] = {}
        order: list[str] = []
        for src, dst in staged_pairs:
            key = os.path.normcase(str(dst.resolve(strict=False)))
            if key in chosen:
                old_src, _old_dst = chosen[key]
                old_key = os.path.normcase(str(old_src.resolve(strict=False)))
                new_key = os.path.normcase(str(src.resolve(strict=False)))
                if old_key != new_key:
                    _unlink_temp(old_src, "清理被覆盖的旧原始骨架临时文件失败")
            else:
                order.append(key)
            chosen[key] = (src, dst)
        return [chosen[key] for key in order]

    def cleanup(self) -> None:
        """清理所有尚未提交或失败残留的临时文件。"""
        with self._lock:
            paths = list(self._created)
            self._created.clear()
        for path in dict.fromkeys(paths):
            _unlink_temp(path, "清理原始骨架临时文件失败")


def stage_student_raw(
    res: Any,
    pose: str,
    stager: RawSkeletonStager,
    *,
    extract_raw: ExtractRawFn = extract_pose_raw,
) -> list[tuple[Path, Path]]:
    """在单学员 ``pose_cache`` 内按匹配区间切出原始骨架并暂存；跳过空区间与负区间。"""
    staged: list[tuple[Path, Path]] = []
    video = Path(res.video_path)
    for kind in ("front", "side"):
        seg = getattr(res, f"{kind}_segment")
        if not seg:
            continue
        start_i, end_i = int(seg[0]), int(seg[1])
        if end_i < start_i or end_i < 0:
            continue
        arr, meta = extract_raw(video, pose_variant=pose, start_frame=start_i, end_frame=end_i)
        meta["segment_kind"] = kind
        staged.append(stager.stage(f"{video.stem}_{kind}_raw_{pose}.npz", arr, meta))
    return staged
