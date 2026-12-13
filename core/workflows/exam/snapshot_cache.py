# -*- coding: utf-8 -*-
"""考试场次快照行级序列化缓存：按行版本与内容摘要复用未变考生行的 UTF-8 JSON 片段。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
from typing import Any
import weakref

from core.evaluation import ExamScoringConfig
from core.foundation.atomic_io import JsonUtf8Chunks
from core.workflows.exam.records import (
    EXAM_SESSION_SCHEMA_VERSION,
    ExamCandidate,
    ExamResultRow,
    candidate_to_dict,
    derive_roster_from_rows,
    exam_config_to_dict,
    local_timestamp,
    portable_row_paths,
    row_to_dict,
)

_DIGEST_SIZE = 32


def build_session_header(
    run_dir: Path | str,
    rows: Sequence[ExamResultRow],
    *,
    roster: Iterable[ExamCandidate] = (),
    exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
    phase: str = "",
    pending_queue: Iterable[ExamCandidate] = (),
    run_id: str = "",
    created_at: str = "",
    session_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """组装 ``exam_session.json`` 除 ``rows`` 之外的场次头字典（不含逐行明细）。"""
    target_dir = Path(run_dir)
    roster_list = list(roster)
    if not roster_list and rows:
        roster_list = derive_roster_from_rows(rows)
    pending_list = list(pending_queue)
    if not pending_list:
        pending_list = [
            r.candidate for r in rows if r.status in {"pending", "recording", "processing"}
        ]
    now_ts = local_timestamp()
    resolved_run_id = str(run_id or target_dir.name.removeprefix("exam_"))
    resolved_phase = str(phase or "").strip()
    if not resolved_phase:
        if pending_list:
            resolved_phase = "ready"
        elif rows:
            resolved_phase = "completed"
        else:
            resolved_phase = "idle"
    return {
        "schemaVersion": EXAM_SESSION_SCHEMA_VERSION,
        "run_id": resolved_run_id,
        "run_dir": str(target_dir),
        "phase": resolved_phase,
        "created_at": created_at or now_ts,
        "updated_at": now_ts,
        "exam_config": exam_config_to_dict(exam_config),
        "session_config": dict(session_config) if isinstance(session_config, Mapping) else {},
        "roster": [candidate_to_dict(c) for c in roster_list],
        "pending_queue": [candidate_to_dict(c) for c in pending_list],
    }


def build_session_snapshot(
    run_dir: Path | str,
    rows: Iterable[ExamResultRow],
    *,
    roster: Iterable[ExamCandidate] = (),
    exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
    phase: str = "",
    pending_queue: Iterable[ExamCandidate] = (),
    run_id: str = "",
    created_at: str = "",
    session_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """组装 ``exam_session.json``（``schemaVersion=1``）的完整持久化载荷。"""
    target_dir = Path(run_dir)
    row_list = list(rows)
    payload = build_session_header(
        target_dir,
        row_list,
        roster=roster,
        exam_config=exam_config,
        phase=phase,
        pending_queue=pending_queue,
        run_id=run_id,
        created_at=created_at,
        session_config=session_config,
    )
    payload["rows"] = [row_to_dict(r, run_dir=target_dir) for r in row_list]
    return payload


@dataclass(frozen=True)
class CachedRowFragment:
    """单条考生行在特定目录与换行符下的不可变 UTF-8 JSON 片段及其内容摘要。"""

    row_ref: weakref.ReferenceType[ExamResultRow]
    row_version: int
    dir_key: str
    portable_paths: tuple[str | None, str, str]
    linesep: str
    digest: bytes
    encoded: bytes


def _encode_text(text: str, linesep: str) -> bytes:
    if linesep != "\n":
        text = text.replace("\n", linesep)
    return text.encode("utf-8")


def fingerprint_row(row: ExamResultRow) -> bytes | None:
    """计算考生行完整内存状态（含嵌套明细与复核）的 32 字节 BLAKE2b 摘要；不可 pickle 时返回 None。"""
    try:
        raw = pickle.dumps(row, protocol=pickle.HIGHEST_PROTOCOL)
    except (pickle.PicklingError, TypeError, AttributeError):
        return None
    return hashlib.blake2b(raw, digest_size=_DIGEST_SIZE).digest()


def encode_row_fragment(row: ExamResultRow, *, run_dir: Path, linesep: str) -> bytes:
    """将单条考生行编码为 ``exam_session.json`` ``rows`` 数组内 4 空格缩进的 UTF-8 字节片段。"""
    text = json.dumps(row_to_dict(row, run_dir=run_dir), ensure_ascii=False, indent=2)
    indented = "    " + text.replace("\n", linesep + "    ")
    return indented.encode("utf-8")


class ExamSnapshotCache:
    """单场次行级序列化缓存：维护行版本与不可变编码片段，统一服务主动与后台快照写入。"""

    def __init__(self) -> None:
        self._entries: dict[int, CachedRowFragment] = {}
        self._versions: dict[int, int] = {}
        self._hits = 0
        self._misses = 0

    @property
    def cached_count(self) -> int:
        """当前缓存的考生行片段数量。"""
        return len(self._entries)

    @property
    def hits(self) -> int:
        """累计缓存命中行数。"""
        return self._hits

    @property
    def misses(self) -> int:
        """累计重新编码行数。"""
        return self._misses

    def invalidate(self, row: ExamResultRow) -> None:
        """失效单条考生行并递增其行版本，立即释放旧片段内存。"""
        key = id(row)
        self._entries.pop(key, None)
        self._versions[key] = self._versions.get(key, 0) + 1

    def clear(self) -> None:
        """清空全部缓存片段与行版本（切换名单、恢复快照或关闭台账时调用）。"""
        self._entries.clear()
        self._versions.clear()

    def _prune_inactive(self, rows: Sequence[ExamResultRow]) -> None:
        active = {id(r): r for r in rows}
        for key in list(self._entries):
            entry = self._entries[key]
            live_row = active.get(key)
            if live_row is None or entry.row_ref() is not live_row:
                self._entries.pop(key, None)
        for key in list(self._versions):
            if key not in active:
                self._versions.pop(key, None)

    def _row_fragment(
        self,
        row: ExamResultRow,
        *,
        target_dir: Path,
        dir_key: str,
        linesep: str,
        cache_results: bool,
    ) -> bytes:
        key = id(row)
        version = self._versions.get(key, 0)
        portable_paths = portable_row_paths(row, run_dir=target_dir)
        entry = self._entries.get(key)
        fast_match = (
            entry is not None
            and entry.row_ref() is row
            and entry.row_version == version
            and entry.dir_key == dir_key
            and entry.linesep == linesep
            and entry.portable_paths == portable_paths
        )
        digest = fingerprint_row(row)
        if fast_match and entry is not None and digest is not None and digest == entry.digest:
            self._hits += 1
            return entry.encoded

        self._misses += 1
        encoded = encode_row_fragment(row, run_dir=target_dir, linesep=linesep)
        if cache_results and digest is not None:
            try:
                ref = weakref.ref(row)
            except TypeError:
                self._entries.pop(key, None)
            else:
                self._entries[key] = CachedRowFragment(
                    row_ref=ref,
                    row_version=version,
                    dir_key=dir_key,
                    portable_paths=portable_paths,
                    linesep=linesep,
                    digest=digest,
                    encoded=encoded,
                )
        else:
            self._entries.pop(key, None)
        return encoded

    def build_chunks(
        self,
        run_dir: Path | str,
        rows: Sequence[ExamResultRow],
        *,
        roster: Iterable[ExamCandidate] = (),
        exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
        phase: str = "",
        pending_queue: Iterable[ExamCandidate] = (),
        run_id: str = "",
        created_at: str = "",
        session_config: Mapping[str, Any] | None = None,
        cache_results: bool = True,
        linesep: str | None = None,
    ) -> JsonUtf8Chunks:
        """重建场次头并复用未变考生行片段，返回可供 ``write_session_snapshot`` 流式落盘的分片。"""
        target_dir = Path(run_dir)
        sep = os.linesep if linesep is None else linesep
        row_list = list(rows)
        header = build_session_header(
            target_dir,
            row_list,
            roster=roster,
            exam_config=exam_config,
            phase=phase,
            pending_queue=pending_queue,
            run_id=run_id,
            created_at=created_at,
            session_config=session_config,
        )
        header_json = json.dumps(header, ensure_ascii=False, indent=2)
        if not row_list:
            if not cache_results:
                self.clear()
            else:
                self._prune_inactive(row_list)
            body = _encode_text(header_json[:-2] + ',\n  "rows": []\n}', sep)
            return JsonUtf8Chunks(chunks=(body,), linesep=sep)

        dir_key = str(target_dir.resolve(strict=False))
        self._prune_inactive(row_list)
        chunks: list[bytes] = [_encode_text(header_json[:-2] + ',\n  "rows": [\n', sep)]
        row_sep = _encode_text(",\n", sep)
        for idx, row in enumerate(row_list):
            if idx > 0:
                chunks.append(row_sep)
            chunks.append(
                self._row_fragment(
                    row,
                    target_dir=target_dir,
                    dir_key=dir_key,
                    linesep=sep,
                    cache_results=cache_results,
                )
            )
        chunks.append(_encode_text("\n  ]\n}", sep))
        if not cache_results:
            self.clear()
        return JsonUtf8Chunks(chunks=tuple(chunks), linesep=sep)
