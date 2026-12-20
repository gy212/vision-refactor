# -*- coding: utf-8 -*-
"""考试场次身份标识与台账所有权契约：同源路径/场次号解析、L1 目录键等价比较、无写盘关闭与所有权模型。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

from core.media.segment_layout import DirectoryKey, SegmentLayout
from core.workflows.exam.records import EXAM_SESSION_FILENAME

_logger = logging.getLogger(__name__)

OwnershipStatus = Literal[
    "free",
    "same_session_idle",
    "same_session_in_flight",
    "run_id_conflict",
]


@dataclass(frozen=True)
class ExamSessionIdentity:
    """历史场次的轻量身份标识（只读解析，不创建台账或后台写盘线程）。"""

    run_id: str
    run_dir: Path


@dataclass(frozen=True)
class ScorebookOwnership:
    """台账所有权与挂载预检结果（按 ``run_id`` 与目录身份键集合联合判定）。"""

    status: OwnershipStatus
    run_id: str
    target_dir: Path | None = None
    owner_run_id: str = ""
    owner_dir: Path | None = None
    is_detached: bool = False
    has_processing: bool = False
    write_error: str | None = None

    @property
    def can_mount(self) -> bool:
        """无跨目录同号冲突且不存在同场在途回填时允许挂载。"""
        return self.status in {"free", "same_session_idle"}

    @property
    def is_in_flight(self) -> bool:
        return self.status == "same_session_in_flight"

    @property
    def is_conflict(self) -> bool:
        return self.status == "run_id_conflict"


@dataclass(frozen=True)
class IdleReleaseResult:
    """释放同场空闲台账的结果：区分成功释放、在途/冲突阻塞与落盘失败保留。"""

    released: bool
    released_books: tuple[Any, ...] = ()
    blocked_ownership: ScorebookOwnership | None = None


def format_ownership_error(ownership: ScorebookOwnership) -> str:
    """将不可挂载的所有权结果格式化为可解释的中文冲突/在途说明。"""
    label = ownership.owner_run_id or ownership.run_id or "当前场次"
    if ownership.status == "run_id_conflict":
        return (
            f"场次号 {label} 已被其他目录占用"
            f"（已登记目录：{ownership.owner_dir}，目标目录：{ownership.target_dir}）"
        )
    if ownership.status == "same_session_in_flight":
        if ownership.has_processing:
            return f"场次 {label} 仍有录后分析回填进行中，请稍后再挂载"
        detail = ownership.write_error or "等待落盘完成"
        return f"场次 {label} 的录后结果尚未完成落盘（{detail}），请稍后再挂载"
    return f"场次 {label} 当前不可挂载（{ownership.status}）"


class ScorebookOwnershipError(RuntimeError):
    """尝试覆盖仍在途回填或跨目录同号冲突的台账登记时抛出。"""

    def __init__(self, ownership: ScorebookOwnership, message: str = "") -> None:
        self.ownership = ownership
        super().__init__(message or format_ownership_error(ownership))


def resolve_exam_session_target(run_dir_or_file: Path | str) -> tuple[Path, Path]:
    """单一事实来源：解析场次目录与 ``exam_session.json`` 路径（兼容目录、``.json``/``.xlsx`` 与非法路径）。"""
    target = Path(run_dir_or_file)
    try:
        is_file = target.is_file()
    except OSError:
        is_file = False
    suffix = target.suffix.lower()
    if is_file or suffix in {".json", ".xlsx"}:
        run_dir = target.parent
        session_file = target if suffix == ".json" else run_dir / EXAM_SESSION_FILENAME
        return run_dir, session_file
    return target, target / EXAM_SESSION_FILENAME


def resolve_exam_run_id(raw_run_id: Any, *, run_dir: Path) -> str:
    """单一事实来源：仅接受非空 ``str``（去首尾空白），其余类型或全空白统一回落目录名去 ``exam_`` 前缀。"""
    if isinstance(raw_run_id, str):
        cleaned = raw_run_id.strip()
        if cleaned:
            return cleaned
    return run_dir.name.removeprefix("exam_")


def inspect_exam_session_identity(run_dir_or_file: Path | str) -> ExamSessionIdentity:
    """轻量只读解析场次目录或快照文件的 ``(run_id, run_dir)``，与 ``load_exam_session`` 同源且不创建台账。"""
    run_dir, session_file = resolve_exam_session_target(run_dir_or_file)
    raw_id: Any = None
    try:
        has_file = session_file.is_file()
    except OSError:
        has_file = False
    if has_file:
        try:
            parsed = json.loads(session_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            raw_id = parsed.get("run_id")
    return ExamSessionIdentity(
        run_id=resolve_exam_run_id(raw_id, run_dir=run_dir),
        run_dir=run_dir,
    )


def session_dir_keys(path: Path | str | None) -> frozenset[DirectoryKey]:
    """复用 L1 ``SegmentLayout.directory_keys`` 解析目录身份键集合（支持扩展前缀、大小写与 inode 别名）。"""
    if path is None:
        return frozenset()
    raw = str(path)
    if not raw.strip():
        return frozenset()
    try:
        return frozenset(SegmentLayout.directory_keys(Path(raw)))
    except (OSError, RuntimeError):
        return frozenset((("path", os.path.normcase(os.path.abspath(raw))),))


def same_path_identity(left: Path | str | None, right: Path | str | None) -> bool:
    """按 ``SegmentLayout.directory_keys`` 键集合交集判定两路径是否指向同一目标。"""
    left_keys = session_dir_keys(left)
    right_keys = session_dir_keys(right)
    if not left_keys or not right_keys:
        return not left_keys and not right_keys
    return bool(left_keys & right_keys)


def scorebook_session_dir(scorebook: Any) -> Path | None:
    """解析台账归属目录：优先 ``run_dir``，缺失时回落 ``path.parent``。"""
    run_dir = getattr(scorebook, "run_dir", None)
    if run_dir is not None:
        return Path(run_dir)
    path = getattr(scorebook, "path", None)
    if path is not None:
        return Path(path).parent
    return None


def infer_scorebook_run_dir(
    path: Path | None,
    run_dir: Path | None,
    *,
    has_exam_config: bool,
) -> Path | None:
    """推断台账所属场次目录（显式 run_dir > 含配置/标准文件名/已有快照的 path.parent）。"""
    if run_dir is not None:
        return Path(run_dir)
    if path is None:
        return None
    resolved = Path(path)
    if (
        has_exam_config
        or resolved.name == "成绩汇总.xlsx"
        or (resolved.parent / EXAM_SESSION_FILENAME).is_file()
    ):
        return resolved.parent
    return None


def scorebook_run_id(scorebook: Any, *, fallback: str = "") -> str:
    """解析台账场次号：优先显式 ``fallback`` / ``scorebook.run_id``，再回落目录名。"""
    for raw in (fallback, getattr(scorebook, "run_id", None)):
        if isinstance(raw, str):
            cleaned = raw.strip()
            if cleaned:
                return cleaned
    run_dir = getattr(scorebook, "run_dir", None)
    if run_dir is not None:
        return Path(run_dir).name.removeprefix("exam_")
    return ""


def has_processing_rows(scorebook: Any) -> bool:
    """判断台账是否仍存在处于 ``processing`` 状态的考生行。"""
    return any(row.status == "processing" for row in scorebook.rows)


def matches_session_dir(
    owner: Any,
    target_keys: frozenset[DirectoryKey],
    target_book: Any = None,
) -> bool:
    """判断已登记台账与目标目录身份键集合（及目标台账）是否指向同一场次目录。"""
    if not target_keys:
        return False
    owner_keys = session_dir_keys(scorebook_session_dir(owner))
    if not (owner_keys & target_keys):
        return False
    if (
        target_book is not None
        and getattr(owner, "run_dir", None) is None
        and getattr(target_book, "run_dir", None) is None
    ):
        owner_path = getattr(owner, "path", None)
        target_path = getattr(target_book, "path", None)
        if owner_path is not None and target_path is not None:
            return same_path_identity(owner_path, target_path)
    return True


def _close_accepts_flush(close_fn: Any) -> bool:
    try:
        params = inspect.signature(close_fn).parameters
    except (TypeError, ValueError):
        return False
    flush_param = params.get("flush")
    if flush_param is not None:
        return flush_param.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())


def close_scorebook_no_flush(scorebook: Any) -> None:
    """安全无写盘关闭台账：经签名判断调用 ``close(flush=False)`` 或 ``close()``，绝不因内部 ``TypeError`` 回退刷盘。"""
    if scorebook is None:
        return
    close_fn = getattr(scorebook, "close", None)
    if not callable(close_fn):
        return
    accepts_flush = _close_accepts_flush(close_fn)
    try:
        if accepts_flush:
            close_fn(flush=False)
        else:
            close_fn()
    except Exception:
        _logger.warning("关闭台账失败", exc_info=True)
