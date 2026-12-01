# -*- coding: utf-8 -*-
"""考试成绩台账：考生行模型、计分行策略、实时复核重算、异步落盘与场次快照同步。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import logging
from pathlib import Path
import threading
import time
from typing import Any

from core.evaluation import ExamScoringConfig
from core.foundation.tasks import CancelToken, TaskGroup
from core.workflows.exam.export import (
    DEDUCTION_DETAIL_HEADERS,
    EXPORT_HEADERS,
    RULE_SUMMARY_HEADERS,
    collect_action_names,
    row_to_export_values,
    write_scorebook_xlsx,
)
from core.workflows.exam.records import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    RowStatus,
    apply_row_review_override,
    build_session_snapshot,
    exam_config_to_dict,
    local_timestamp,
    write_session_snapshot,
)

_logger = logging.getLogger(__name__)
# 各台账的后台落盘线程
_WRITERS = TaskGroup("scorebook")

_HARD_TERMINAL = frozenset({"completed", "skipped", "superseded", "cancelled"})


def _infer_run_dir(
    path: Path | None,
    run_dir: Path | None,
    exam_config: ExamScoringConfig | Mapping[str, Any] | None,
) -> Path | None:
    if run_dir is not None:
        return Path(run_dir)
    if path is None:
        return None
    resolved = Path(path)
    if (
        exam_config is not None
        or resolved.name == "成绩汇总.xlsx"
        or (resolved.parent / EXAM_SESSION_FILENAME).is_file()
    ):
        return resolved.parent
    return None


class ExamScorebook:
    """考试成绩台账：行列表 + 实时复核重算 + 可选异步落盘与场次快照同步。"""

    def __init__(
        self,
        *,
        path: Path | None = None,
        write_fn: Callable[[Path, list[ExamResultRow]], None] | None = None,
        throttle_s: float = 2.0,
        exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
        roster: Sequence[ExamCandidate] | None = None,
        run_dir: Path | None = None,
        run_id: str = "",
        session_phase: str = "",
    ) -> None:
        self.path = Path(path) if path else None
        self.run_dir: Path | None = _infer_run_dir(self.path, run_dir, exam_config)
        self.exam_config: dict[str, Any] | None = exam_config_to_dict(exam_config)
        self.roster: list[ExamCandidate] = list(roster) if roster is not None else []
        self.run_id: str = str(run_id or "")
        self.session_phase: str = str(session_phase or "")
        self._created_at: str = local_timestamp()
        self._write_fn = write_fn or write_scorebook_xlsx
        self._throttle_s = float(throttle_s)
        self._lock = threading.RLock()
        # 串行化落盘，配合 generation 防止旧快照覆盖新快照
        self._write_lock = threading.Lock()
        self._rows: list[ExamResultRow] = []
        self._by_segment: dict[str, ExamResultRow] = {}
        self._dirty = False
        self._generation = 0
        self._written_generation = 0
        self._last_write = 0.0
        self._write_error: str | None = None
        self._closed = False
        self._worker = None
        self._wake = threading.Event()
        if self.path is not None:
            self._worker = _WRITERS.spawn(
                "exam-scorebook-writer",
                self._writer_loop,
                owner="exam-scorebook",
                close_budget_s=3.0,
            )

    @property
    def rows(self) -> list[ExamResultRow]:
        with self._lock:
            return list(self._rows)

    @property
    def write_error(self) -> str | None:
        with self._lock:
            return self._write_error

    def load_candidates(self, candidates: list[ExamCandidate]) -> None:
        with self._lock:
            self.roster = list(candidates)
            self._rows = [
                ExamResultRow(candidate=c, attempt_index=1, is_scoring_row=True) for c in candidates
            ]
            self._by_segment.clear()
            self._mark_dirty_unlocked()

    def restore_rows(
        self,
        rows: Sequence[ExamResultRow],
        *,
        roster: Sequence[ExamCandidate] | None = None,
        exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
        run_id: str = "",
        session_phase: str = "",
        created_at: str = "",
    ) -> None:
        """从持久化快照恢复台账内容，不立即触发脏写。"""
        with self._lock:
            self._rows = list(rows)
            self._by_segment = {r.segment_id: r for r in self._rows if r.segment_id}
            if roster is not None:
                self.roster = list(roster)
            elif not self.roster and self._rows:
                seen: set[str] = set()
                restored_roster: list[ExamCandidate] = []
                for r in self._rows:
                    if r.candidate.student_id not in seen:
                        seen.add(r.candidate.student_id)
                        restored_roster.append(r.candidate)
                self.roster = restored_roster
            if exam_config is not None:
                self.exam_config = exam_config_to_dict(exam_config)
            if run_id:
                self.run_id = str(run_id)
            if session_phase:
                self.session_phase = str(session_phase)
            if created_at:
                self._created_at = str(created_at)
            seen_sids: set[str] = set()
            for r in self._rows:
                sid = r.candidate.student_id
                if sid not in seen_sids:
                    seen_sids.add(sid)
                    self._apply_scoring_policy_unlocked(sid)

    def pending_candidates(self) -> list[ExamCandidate]:
        """返回尚未完成计分的考生队列（用于断点续考）。"""
        with self._lock:
            if not self._rows and self.roster:
                return list(self.roster)
            return [
                r.candidate
                for r in self._rows
                if r.status in {"pending", "recording", "processing"}
            ]

    def append_retest(self, candidate: ExamCandidate) -> ExamResultRow:
        """队尾追加同学号重考行；计分行策略见 ``_apply_scoring_policy_unlocked``。"""
        with self._lock:
            attempts = [
                r.attempt_index
                for r in self._rows
                if r.candidate.student_id == candidate.student_id
            ]
            next_attempt = (max(attempts) if attempts else 0) + 1
            has_completed = any(
                r.candidate.student_id == candidate.student_id
                and r.status in {"completed", "superseded"}
                and r.combined_percent is not None
                for r in self._rows
            )
            row = ExamResultRow(
                candidate=candidate,
                attempt_index=next_attempt,
                is_scoring_row=not has_completed,
            )
            self._rows.append(row)
            self._apply_scoring_policy_unlocked(candidate.student_id)
            self._mark_dirty_unlocked()
            return row

    def get_by_segment(self, segment_id: str) -> ExamResultRow | None:
        with self._lock:
            return self._by_segment.get(segment_id)

    def bind_segment(self, row: ExamResultRow, *, segment_id: str, segment_dir: str | None) -> None:
        with self._lock:
            if row.segment_id and row.segment_id in self._by_segment:
                self._by_segment.pop(row.segment_id, None)
            row.segment_id = segment_id
            row.segment_dir = segment_dir
            self._by_segment[segment_id] = row
            self._mark_dirty_unlocked()

    def update_row(self, row: ExamResultRow, **fields: Any) -> None:
        with self._lock:
            new_status = fields.get("status")
            if (
                new_status is not None
                and row.status in _HARD_TERMINAL
                and new_status not in _HARD_TERMINAL
                and new_status != "failed"
                and new_status != row.status
            ):
                fields = {k: v for k, v in fields.items() if k != "status"}
            for key, value in fields.items():
                if not hasattr(row, key):
                    raise AttributeError(key)
                setattr(row, key, value)
            if row.status in {
                "completed",
                "failed",
                "skipped",
                "superseded",
                "processing",
                "pending",
            }:
                self._apply_scoring_policy_unlocked(row.candidate.student_id)
            self._mark_dirty_unlocked(
                force=row.status in {"completed", "failed", "skipped", "superseded", "processing"}
            )

    def apply_review_override(
        self,
        row_index: int,
        action: str,
        check_id: str,
        verdict: str | None,
        note: str = "",
    ) -> ExamResultRow:
        """更新考官复核改判，调用 ``recalculate_exam_scores``（SSOT）重算分数并自动落盘。"""
        with self._lock:
            if not (0 <= row_index < len(self._rows)):
                raise IndexError(f"row_index 越界：{row_index}")
            row = apply_row_review_override(
                self._rows[row_index],
                action,
                check_id,
                verdict,
                note,
                exam_config=self.exam_config,
            )
            self._mark_dirty_unlocked(force=True)
        self.flush()
        return row

    def _apply_scoring_policy_unlocked(self, student_id: str) -> None:
        """同学号计分行策略：最后成功为唯一计分行，无成功时仅最后一次尝试计分。"""
        rows = [r for r in self._rows if r.candidate.student_id == student_id]
        if not rows:
            return
        completed = [
            r
            for r in rows
            if r.combined_percent is not None and r.status in {"completed", "superseded"}
        ]
        if completed:
            completed.sort(key=lambda r: r.attempt_index)
            winner = completed[-1]
            for r in rows:
                if r is winner:
                    r.status = "completed"
                    r.is_scoring_row = True
                else:
                    if r.combined_percent is not None and r.status in {
                        "completed",
                        "superseded",
                    }:
                        r.status = "superseded"
                    r.is_scoring_row = False
            return
        last = max(rows, key=lambda r: r.attempt_index)
        for r in rows:
            r.is_scoring_row = r is last

    def scoring_rows(self) -> list[ExamResultRow]:
        """导出用：每学号优先最后成功，否则最后一次尝试。"""
        with self._lock:
            by_sid: dict[str, list[ExamResultRow]] = {}
            for r in self._rows:
                by_sid.setdefault(r.candidate.student_id, []).append(r)
            out: list[ExamResultRow] = []
            seen: list[str] = []
            for r in self._rows:
                if r.candidate.student_id not in seen:
                    seen.append(r.candidate.student_id)
            for sid in seen:
                group = by_sid[sid]
                completed = [x for x in group if x.status == "completed"]
                if completed:
                    out.append(max(completed, key=lambda x: x.attempt_index))
                else:
                    out.append(max(group, key=lambda x: x.attempt_index))
            return out

    def save_session(
        self,
        *,
        phase: str = "",
        pending_queue: Iterable[ExamCandidate] = (),
        exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
        run_dir: Path | str | None = None,
    ) -> Path | None:
        """原子保存当前场次快照 ``exam_session.json``（供随时续考与重开复核）。"""
        target_dir = Path(run_dir) if run_dir is not None else self.run_dir
        if target_dir is None:
            return None
        with self._lock:
            if exam_config is not None:
                self.exam_config = exam_config_to_dict(exam_config)
            if phase:
                self.session_phase = str(phase)
            payload = build_session_snapshot(
                target_dir,
                list(self._rows),
                roster=list(self.roster),
                exam_config=self.exam_config,
                phase=phase or self.session_phase,
                pending_queue=list(pending_queue),
                run_id=self.run_id,
                created_at=self._created_at,
            )
        return write_session_snapshot(target_dir, payload)

    def flush(self, *, timeout: float = 5.0) -> None:
        """请求立即写盘并等待；同步落盘且不让旧快照覆盖更新代。"""
        with self._lock:
            self._dirty = True
            self._last_write = 0.0
            has_target = self.path is not None or self.run_dir is not None
        self._wake.set()
        if not has_target:
            return
        self._persist_latest(force=True)
        _ = timeout  # API 兼容

    def close(self) -> None:
        """关闭台账：有限次终刷后停止后台 writer（文件被锁时不永久重试）。"""
        with self._lock:
            self._closed = True
            self._dirty = True
        self._wake.set()
        if self.path is not None or self.run_dir is not None:
            for _ in range(2):
                self._persist_latest(force=True)
                with self._lock:
                    if not self._dirty:
                        break
            with self._lock:
                self._dirty = False
        worker = self._worker
        if worker is not None:
            worker.join(timeout=3.0)

    def _mark_dirty_unlocked(self, *, force: bool = False) -> None:
        self._dirty = True
        self._generation += 1
        if force:
            self._last_write = 0.0
        self._wake.set()

    def _write_session_under_lock(self, target_dir: Path | None) -> None:
        if target_dir is None:
            return
        try:
            self.save_session(run_dir=target_dir)
        except Exception:
            _logger.warning("考试场次快照写入失败：%s", target_dir, exc_info=True)

    def _persist_latest(self, *, force: bool = False) -> None:
        """在写锁内取最新快照写盘；仅当 generation 未前进时清 dirty。"""
        with self._write_lock:
            with self._lock:
                if self.path is None and self.run_dir is None:
                    return
                if not self._dirty and self._generation == self._written_generation:
                    return
                if (
                    not force
                    and not self._closed
                    and (time.monotonic() - self._last_write) < self._throttle_s
                    and self._dirty
                ):
                    return
                rows_snapshot = list(self._rows)
                path = self.path
                run_dir = self.run_dir
                gen = self._generation
                closed = self._closed
            self._write_session_under_lock(run_dir)
            if path is None:
                with self._lock:
                    if gen >= self._written_generation:
                        self._written_generation = gen
                    if gen == self._generation:
                        self._dirty = False
                    self._last_write = time.monotonic()
                return
            try:
                self._write_fn(path, rows_snapshot)
                with self._lock:
                    if gen >= self._written_generation:
                        self._written_generation = gen
                    if gen == self._generation:
                        self._dirty = False
                    self._write_error = None
                    self._last_write = time.monotonic()
            except PermissionError as exc:
                with self._lock:
                    self._write_error = (
                        f"scorebook_locked: 成绩文件被占用，请关闭 Excel 后重试（{exc}）"
                    )
                    self._dirty = not closed
            except OSError as exc:
                with self._lock:
                    self._write_error = f"scorebook_write_failed: {exc}"
                    self._dirty = not closed
            except Exception as exc:
                _logger.warning("成绩台账落盘异常：%s", path, exc_info=True)
                with self._lock:
                    self._write_error = f"scorebook_write_failed: {exc}"
                    self._dirty = not closed

    def _writer_loop(self, _token: CancelToken) -> None:
        while True:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            with self._lock:
                if self._closed and not self._dirty:
                    return
                if self.path is None and self.run_dir is None:
                    if self._closed:
                        return
                    continue
                if not self._dirty and self._generation == self._written_generation:
                    if self._closed:
                        return
                    continue
                now = time.monotonic()
                if (now - self._last_write) < self._throttle_s and not self._closed and self._dirty:
                    continue
                closed = self._closed
            self._persist_latest(force=closed)
            with self._lock:
                if self._closed:
                    self._dirty = False
                    return


__all__ = [
    "DEDUCTION_DETAIL_HEADERS",
    "EXAM_SESSION_FILENAME",
    "EXPORT_HEADERS",
    "RULE_SUMMARY_HEADERS",
    "ExamCandidate",
    "ExamResultRow",
    "ExamScorebook",
    "RowStatus",
    "collect_action_names",
    "local_timestamp",
    "row_to_export_values",
    "write_scorebook_xlsx",
]
