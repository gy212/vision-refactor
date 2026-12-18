# -*- coding: utf-8 -*-
"""考试场次身份标识与台账所有权契约：轻量只读身份解析、路径规范化与在途/冲突所有权模型。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Literal

from core.workflows.exam.records import EXAM_SESSION_FILENAME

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
    """台账所有权与挂载预检结果（按 ``run_id`` 与规范化 ``session_dir`` 联合判定）。"""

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


def inspect_exam_session_identity(run_dir_or_file: Path | str) -> ExamSessionIdentity:
    """轻量只读解析场次目录或快照文件的 ``(run_id, run_dir)``，不创建 ``ExamScorebook``。"""
    raw_target = Path(run_dir_or_file)
    is_session_file = raw_target.is_file() or raw_target.suffix.lower() in {".json", ".xlsx"}
    run_dir = raw_target.parent if is_session_file else raw_target
    session_file = (
        raw_target
        if is_session_file and raw_target.suffix.lower() == ".json"
        else run_dir / EXAM_SESSION_FILENAME
    )
    run_id = run_dir.name.removeprefix("exam_")
    if session_file.is_file():
        try:
            parsed = json.loads(session_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            raw_id = str(parsed.get("run_id") or "").strip()
            if raw_id:
                run_id = raw_id
    return ExamSessionIdentity(run_id=run_id, run_dir=run_dir)


def normalize_session_dir(path: Path | str | None) -> str | None:
    """规范化场次目录路径用于跨平台/相对路径/软链接等价比较。"""
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return None
    try:
        resolved = Path(raw).resolve(strict=False)
    except (OSError, RuntimeError):
        resolved = Path(os.path.abspath(raw))
    return os.path.normcase(str(resolved))


def scorebook_session_dir(scorebook: Any) -> Path | None:
    """解析台账归属目录：优先 ``run_dir``，缺失时回落 ``path.parent``。"""
    run_dir = getattr(scorebook, "run_dir", None)
    if run_dir is not None:
        return Path(run_dir)
    path = getattr(scorebook, "path", None)
    if path is not None:
        return Path(path).parent
    return None


def scorebook_run_id(scorebook: Any, *, fallback: str = "") -> str:
    """解析台账场次号：优先显式 ``fallback`` / ``scorebook.run_id``，再回落目录名。"""
    rid = str(fallback or getattr(scorebook, "run_id", "") or "").strip()
    if not rid and getattr(scorebook, "run_dir", None) is not None:
        rid = Path(scorebook.run_dir).name.removeprefix("exam_")
    return rid


def has_processing_rows(scorebook: Any) -> bool:
    """判断台账是否仍存在处于 ``processing`` 状态的考生行。"""
    return any(row.status == "processing" for row in scorebook.rows)


def matches_session_dir(
    owner: Any,
    norm_target: str,
    target_book: Any = None,
) -> bool:
    """判断已登记台账与目标目录/目标台账是否指向同一场次目录。"""
    if normalize_session_dir(scorebook_session_dir(owner)) != norm_target:
        return False
    if (
        target_book is not None
        and getattr(owner, "run_dir", None) is None
        and getattr(target_book, "run_dir", None) is None
    ):
        owner_path = getattr(owner, "path", None)
        target_path = getattr(target_book, "path", None)
        if owner_path is not None and target_path is not None:
            return normalize_session_dir(owner_path) == normalize_session_dir(target_path)
    return True
