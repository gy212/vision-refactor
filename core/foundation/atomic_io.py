# -*- coding: utf-8 -*-
"""原子写文件的唯一实现：同目录临时文件写完、flush 并 fsync 后整体替换目标，失败不留半截文件。

Windows 上目标被其它进程短暂占用（杀毒、索引、Excel 预览）时 ``os.replace`` 会抛
``PermissionError``，这里有界重试；仍失败时先把旧文件挪成 ``.bak`` 再复制，复制失败就还原 ``.bak``。
旧文件挪不开时不就地覆盖，原样保留并把异常抛给调用方。
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPLACE_RETRIES = 5
REPLACE_RETRY_DELAY_S = 0.05


def _fsync_file(path: Path) -> None:
    with open(path, "rb+") as fh:
        fh.flush()
        os.fsync(fh.fileno())


def _discard(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _call_check(check_cancelled: Callable[[], None] | None) -> None:
    if check_cancelled is not None:
        check_cancelled()


def _replace_with_retry(
    src: Path,
    dst: Path,
    *,
    retries: int = REPLACE_RETRIES,
    delay_s: float = REPLACE_RETRY_DELAY_S,
    check_cancelled: Callable[[], None] | None = None,
    wait_retry: Callable[[float], None] | None = None,
) -> None:
    """用有界重试执行 ``os.replace(src, dst)``；仅在 ``PermissionError`` 时重试，重试前后可响应取消。"""
    for attempt in range(retries + 1):
        _call_check(check_cancelled)
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            _call_check(check_cancelled)
            if attempt >= retries:
                raise
            if wait_retry is not None:
                wait_retry(delay_s)
            else:
                time.sleep(delay_s)


def replace_file(
    src: Path | str,
    dst: Path | str,
    *,
    durable: bool = True,
    retries: int = REPLACE_RETRIES,
    delay_s: float = REPLACE_RETRY_DELAY_S,
) -> None:
    """把写好的 ``src`` 替换为 ``dst``。

    ``durable`` 时先 fsync ``src``。``PermissionError`` 最多重试 ``retries`` 次；
    其它 ``OSError`` 或重试用尽后改走 ``.bak`` 复制回退（见模块说明）。回退也失败时抛出最初的异常，
    ``dst`` 保持原内容。
    """
    src, dst = Path(src), Path(dst)
    if dst.is_dir():
        raise IsADirectoryError(f"替换目标是目录：{dst}")
    if durable:
        _fsync_file(src)
    try:
        _replace_with_retry(src, dst, retries=retries, delay_s=delay_s)
    except OSError:
        if not _copy_replace(src, dst):
            raise


def _copy_replace(src: Path, dst: Path) -> bool:
    """``.bak`` 复制回退；返回是否已写入。失败时 ``dst`` 为原内容（原先不存在则仍不存在）。"""
    bak: Path | None = None
    if dst.exists():
        bak = dst.with_name(dst.name + ".bak")
        try:
            os.replace(dst, bak)
        except OSError:
            return False  # 旧文件挪不开：不就地覆盖
    try:
        shutil.copy2(src, dst)
    except OSError:
        if bak is None:
            _discard(dst)
        else:
            try:
                os.replace(bak, dst)
            except OSError:
                pass  # 还原失败时 .bak 留给人工恢复
        return False
    # 已写入；清理失败不影响结果
    _discard(src)
    if bak is not None:
        _discard(bak)
    return True


def temporary_sibling(path: Path | str) -> Path:
    """与目标同目录、ASCII 文件名的临时路径。

    后缀固定为 ``.tmp``：进程中途被杀留下的残片不会被按后缀扫描目录的代码（如 ``*.npz`` 模板库）当成正式文件。
    """
    path = Path(path)
    return path.with_name(f"_tmp_{uuid.uuid4().hex}.tmp")


@contextmanager
def atomic_target(path: Path | str, *, durable: bool = True) -> Iterator[Path]:
    """产出临时路径，由调用方写入；正常退出时替换为 ``path``，异常时删除临时文件并原样抛出。

    调用方没有写出临时文件就正常退出时，按 ``FileNotFoundError`` 处理。
    """
    path = Path(path)
    tmp = temporary_sibling(path)
    try:
        yield tmp
        if not tmp.is_file():
            raise FileNotFoundError(f"临时文件未写出：{tmp}")
        replace_file(tmp, path, durable=durable)
    finally:
        _discard(tmp)


def normalize_path_key(path: Path | str) -> Path:
    """规范化绝对路径并折叠大小写，供路径碰撞守卫、防覆盖校验与目录去重共用。"""
    return Path(os.path.normcase(str(Path(path).resolve(strict=False))))


def _parent_covers(parent_is_dir: bool, parent_key: Path, key: Path, *, is_dir: bool) -> bool:
    if parent_is_dir:
        return key == parent_key or key.is_relative_to(parent_key)
    return (not is_dir) and key == parent_key


class ExportTargetGuard:
    """跨练习与考试共享的目标路径碰撞租约守卫（纯叶锁，支持文件/目录/父子目录检测）。"""

    def __init__(self) -> None:
        self._guard_lock = threading.Lock()
        self._next_lease = 1
        self._leases: dict[int, tuple[bool, Path]] = {}
        self._parents: dict[int, int] = {}

    def _ancestor_leases_locked(self, parent_lease: int) -> set[int]:
        exempt: set[int] = set()
        cur: int | None = parent_lease
        while cur is not None and cur not in exempt and cur in self._leases:
            exempt.add(cur)
            cur = self._parents.get(cur)
        return exempt

    def try_acquire(
        self,
        path: Path | str,
        *,
        is_dir: bool = False,
        parent_lease: int | None = None,
    ) -> int | None:
        key = normalize_path_key(path)
        with self._guard_lock:
            parent_entry = self._leases.get(parent_lease) if parent_lease is not None else None
            parent_ok = parent_entry is not None and _parent_covers(
                parent_entry[0], parent_entry[1], key, is_dir=is_dir
            )
            exempt = (
                self._ancestor_leases_locked(parent_lease)
                if parent_ok and parent_lease is not None
                else set()
            )
            for lid, (other_is_dir, other_key) in self._leases.items():
                if lid in exempt:
                    continue
                if is_dir and other_is_dir:
                    collides = (
                        key == other_key
                        or key.is_relative_to(other_key)
                        or other_key.is_relative_to(key)
                    )
                elif not is_dir and not other_is_dir:
                    collides = key == other_key
                else:
                    dir_key, file_key = (key, other_key) if is_dir else (other_key, key)
                    collides = file_key == dir_key or file_key.is_relative_to(dir_key)
                if collides:
                    return None
            lease_id = self._next_lease
            self._next_lease += 1
            self._leases[lease_id] = (is_dir, key)
            if parent_ok and parent_lease is not None:
                self._parents[lease_id] = parent_lease
            return lease_id

    def release(self, lease_id: int) -> None:
        with self._guard_lock:
            self._leases.pop(lease_id, None)
            self._parents.pop(lease_id, None)


DEFAULT_EXPORT_TARGET_GUARD = ExportTargetGuard()


def _check_unique_targets(target_paths: Sequence[Path]) -> None:
    resolved_keys = [normalize_path_key(t) for t in target_paths]
    if len(set(resolved_keys)) != len(resolved_keys):
        raise ValueError(f"多文件原子提交不允许重复目标路径：{target_paths}")


def _rollback_replaced(committed: Sequence[tuple[Path, Path | None]]) -> None:
    for target, bak in reversed(committed):
        if bak is None:
            _discard(target)
        elif bak.exists():
            try:
                _replace_with_retry(bak, target)
            except OSError:
                pass  # 还原失败时保留 .bak 以便排查


def atomic_commit_staged(
    pairs: Sequence[tuple[Path | str, Path | str]],
    *,
    durable: bool = True,
    check_cancelled: Callable[[], None] | None = None,
    wait_retry: Callable[[float], None] | None = None,
    on_commit: Callable[[], None] | None = None,
) -> list[Path]:
    """把多组已写好的 ``(staged_src, target)`` 统一事务性提交；任一失败或取消均保留原文件并回滚已提交目标。

    ``check_cancelled`` 在每个文件同步、备份、替换（含 ``PermissionError`` 重试间隙）与提交临界点前检查取消；
    ``on_commit`` 在全部目标就位、备份尚未删除的最后可回滚边界调用（与外层取消锁线性化提交生效点），
    若抛出异常则完整回滚全部已替换目标，返回后方删除备份文件。
    """
    pair_list = [(Path(src), Path(dst)) for src, dst in pairs]
    if not pair_list:
        if on_commit is not None:
            on_commit()
        else:
            _call_check(check_cancelled)
        return []
    _check_unique_targets([dst for _src, dst in pair_list])

    for src, dst in pair_list:
        _call_check(check_cancelled)
        if dst.is_dir():
            raise IsADirectoryError(f"替换目标是目录：{dst}")
        if not src.is_file():
            raise FileNotFoundError(f"临时文件未写出：{src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
    if durable:
        for src, _dst in pair_list:
            _call_check(check_cancelled)
            _fsync_file(src)
            _call_check(check_cancelled)

    committed: list[tuple[Path, Path | None]] = []
    try:
        for src, dst in pair_list:
            _call_check(check_cancelled)
            if dst.exists():
                bak = dst.with_name(f"_bak_{uuid.uuid4().hex}.bak")
                _replace_with_retry(
                    dst,
                    bak,
                    check_cancelled=check_cancelled,
                    wait_retry=wait_retry,
                )
                committed.append((dst, bak))
                _replace_with_retry(
                    src,
                    dst,
                    check_cancelled=check_cancelled,
                    wait_retry=wait_retry,
                )
            else:
                _replace_with_retry(
                    src,
                    dst,
                    check_cancelled=check_cancelled,
                    wait_retry=wait_retry,
                )
                committed.append((dst, None))
            _call_check(check_cancelled)
        if on_commit is not None:
            on_commit()
        else:
            _call_check(check_cancelled)
    except BaseException:
        _rollback_replaced(committed)
        raise

    for _dst, bak in committed:
        if bak is not None:
            _discard(bak)
    return [dst for _src, dst in pair_list]


@contextmanager
def atomic_replace_many(
    targets: Sequence[Path | str], *, durable: bool = True
) -> Iterator[list[Path]]:
    """多文件事务性原子替换：全部写入临时路径并校验后再统一提交，任一失败保留原文件并回滚已替换目标。"""
    target_paths = [Path(t) for t in targets]
    if not target_paths:
        yield []
        return
    _check_unique_targets(target_paths)

    tmps: list[Path] = []
    for t in target_paths:
        if t.is_dir():
            raise IsADirectoryError(f"替换目标是目录：{t}")
        t.parent.mkdir(parents=True, exist_ok=True)
        tmps.append(temporary_sibling(t))

    try:
        yield tmps
        atomic_commit_staged(list(zip(tmps, target_paths)), durable=durable)
    finally:
        for tmp in tmps:
            _discard(tmp)


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    with atomic_target(path) as tmp:
        tmp.write_bytes(data)


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8") -> None:
    """按文本模式写入（换行随平台转换，与 ``Path.write_text`` 一致）后原子替换。"""
    with atomic_target(path) as tmp:
        tmp.write_text(text, encoding=encoding)


@dataclass(frozen=True)
class JsonUtf8Chunks:
    """已按目标换行符编码的 UTF-8 JSON 分片，供 ``atomic_write_json`` 流式原子落盘。"""

    chunks: tuple[bytes, ...]
    linesep: str = "\n"


def _atomic_write_json_chunks(
    path: Path | str,
    payload: JsonUtf8Chunks,
    *,
    trailing_newline: bool,
) -> None:
    nl = (payload.linesep or os.linesep).encode("ascii")
    with atomic_target(path) as tmp:
        with open(tmp, "wb") as fh:
            for chunk in payload.chunks:
                if chunk:
                    fh.write(chunk)
            if trailing_newline:
                fh.write(nl)


def atomic_write_json(
    path: Path | str,
    data: Any,
    *,
    indent: int | None = 2,
    trailing_newline: bool = False,
) -> None:
    """``json.dumps(ensure_ascii=False)`` 后原子写入，UTF-8；支持 ``JsonUtf8Chunks`` 流式写出。"""
    if isinstance(data, JsonUtf8Chunks):
        _atomic_write_json_chunks(path, data, trailing_newline=trailing_newline)
        return
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    atomic_write_text(path, text + ("\n" if trailing_newline else ""))
