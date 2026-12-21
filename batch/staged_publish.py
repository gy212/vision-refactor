# -*- coding: utf-8 -*-
"""批处理产物统一暂存与成组原子提交协调器。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import json
import logging
from pathlib import Path
from threading import Event
from types import TracebackType
from typing import Any, Literal

from core.foundation import atomic_commit_staged, temporary_sibling, to_jsonable, write_dict_csv

_logger = logging.getLogger(__name__)


def write_jsonl_records(
    path: Path | str,
    records: Iterable[Any],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> None:
    """以无 BOM UTF-8 逐行写出 JSONL 记录，每行前按需校验取消。"""
    if check_cancelled is not None:
        check_cancelled()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for record in records:
            if check_cancelled is not None:
                check_cancelled()
            fh.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")


class BatchPublishGroup:
    """将同批报表与可选骨架先写入同目录临时文件，再经单一事务一次性原子提交。"""

    def __init__(self, *, stop_evt: Event | None = None) -> None:
        self._stop_evt = stop_evt
        self._temps: list[Path] = []
        self._pairs: list[tuple[Path, Path]] = []

    def __enter__(self) -> BatchPublishGroup:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.cleanup()

    def _check_cancelled(self) -> None:
        if self._stop_evt is not None and self._stop_evt.is_set():
            raise InterruptedError("批处理任务已取消")

    def _wait_retry(self, delay_s: float) -> None:
        if self._stop_evt is not None and self._stop_evt.wait(delay_s):
            self._check_cancelled()

    def _allocate_temp(self, target: Path) -> Path:
        self._check_cancelled()
        if target.is_dir():
            raise IsADirectoryError(f"替换目标是目录：{target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = temporary_sibling(target)
        self._temps.append(tmp)
        return tmp

    def add_staged(self, pairs: Sequence[tuple[Path | str, Path | str]]) -> None:
        """登记外部已暂存的 ``(src, dst)`` 文件对；先纳管清理列表再检取消。"""
        normalized = [(Path(src), Path(dst)) for src, dst in pairs]
        self._temps.extend(src for src, _dst in normalized)
        self._check_cancelled()
        self._pairs.extend(normalized)

    def stage_jsonl(self, target: Path | str, records: Iterable[Any]) -> Path:
        """将记录序列暂存到 ``target`` 同目录临时 JSONL 文件并纳入提交组。"""
        dst = Path(target)
        tmp = self._allocate_temp(dst)
        write_jsonl_records(tmp, records, check_cancelled=self._check_cancelled)
        self._pairs.append((tmp, dst))
        return dst

    def stage_csv(
        self,
        target: Path | str,
        rows: Iterable[Mapping[str, Any]],
        fieldnames: Sequence[str] | None = None,
        *,
        extrasaction: Literal["raise", "ignore"] = "raise",
    ) -> Path | None:
        """将字典行暂存为 UTF-8-SIG CSV；无列名且空行时跳过不创建空文件。"""
        self._check_cancelled()
        if isinstance(fieldnames, (str, bytes)):
            raise TypeError("fieldnames 必须为列名序列（如 Sequence[str]），不能直接传字符串")
        row_list = list(rows)
        self._check_cancelled()
        if fieldnames is None and not row_list:
            return None
        dst = Path(target)
        tmp = self._allocate_temp(dst)
        write_dict_csv(tmp, row_list, fieldnames, extrasaction=extrasaction)
        self._pairs.append((tmp, dst))
        return dst

    def commit(self, *, durable: bool = True) -> list[Path]:
        """一次性原子提交全部已暂存产物；失败保留待清理暂存路径交由 ``cleanup`` 删除。"""
        self._check_cancelled()
        if not self._pairs:
            return []
        if self._stop_evt is None:
            check_cancelled: Callable[[], None] | None = None
            wait_retry: Callable[[float], None] | None = None
        else:
            check_cancelled = self._check_cancelled
            wait_retry = self._wait_retry
        committed = atomic_commit_staged(
            self._pairs,
            durable=durable,
            check_cancelled=check_cancelled,
            wait_retry=wait_retry,
        )
        self._pairs.clear()
        self._temps.clear()
        return committed

    def cleanup(self) -> None:
        """幂等清理所有尚未提交或失败残留的临时文件并清空登记表。"""
        paths = list(self._temps)
        self._temps.clear()
        self._pairs.clear()
        for path in dict.fromkeys(paths):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                _logger.warning("清理批处理临时文件失败（%s）：%s", path, exc)
