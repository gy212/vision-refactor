# -*- coding: utf-8 -*-
"""考试成绩台账：考生行模型、计分行策略、实时复核重算、异步落盘与场次快照同步。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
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
    snapshot_rows_for_xlsx,
    write_scorebook_xlsx,
)
from core.workflows.exam.html_export import ExamHtmlExportSnapshot, build_html_export_snapshot
from core.workflows.exam.ownership import infer_scorebook_run_dir, same_path_identity
from core.workflows.exam.records import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    RowStatus,
    derive_roster_from_rows,
    exam_config_to_dict,
    is_scored_completed_row,
    local_timestamp,
    reconcile_student_scoring_rows,
    select_scoring_rows,
    write_session_snapshot,
)
from core.workflows.exam.review_recalc import apply_row_review_override
from core.workflows.exam.snapshot_cache import ExamSnapshotCache

_logger = logging.getLogger(__name__)
# 各台账的后台落盘线程
_WRITERS = TaskGroup("scorebook")

_HARD_TERMINAL = frozenset({"completed", "skipped", "superseded", "cancelled"})
_POLICY_STATUSES = frozenset(
    {"completed", "failed", "skipped", "superseded", "processing", "pending"}
)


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
        created_at: str = "",
        session_config: Mapping[str, Any] | None = None,
        degraded_snapshot: bool = False,
    ) -> None:
        self.path = Path(path) if path else None
        self.run_dir: Path | None = infer_scorebook_run_dir(
            self.path, run_dir, has_exam_config=exam_config is not None
        )
        self.exam_config: dict[str, Any] | None = exam_config_to_dict(exam_config)
        self.roster: list[ExamCandidate] = list(roster) if roster is not None else []
        self.run_id: str = str(run_id or "")
        self.session_phase: str = str(session_phase or "")
        self.created_at: str = str(created_at or local_timestamp())
        self.session_config: dict[str, Any] = (
            dict(session_config) if isinstance(session_config, Mapping) else {}
        )
        self.degraded_snapshot: bool = bool(degraded_snapshot)
        self._write_fn = write_fn or write_scorebook_xlsx
        self._throttle_s = float(throttle_s)
        self._lock = threading.RLock()
        # 串行化落盘（RLock 支持 _persist_latest 内调用 save_session），配合 generation 防止旧快照覆盖新快照
        self._write_lock = threading.RLock()
        self._rows: list[ExamResultRow] = []
        self._by_segment: dict[str, ExamResultRow] = {}
        self._snapshot_cache = ExamSnapshotCache()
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

    @property
    def is_dirty(self) -> bool:
        """当前是否存在尚未落盘的台账变更。"""
        with self._lock:
            return self._dirty or self._generation != self._written_generation

    def load_candidates(self, candidates: list[ExamCandidate]) -> None:
        with self._lock:
            self.roster = list(candidates)
            self._rows = [
                ExamResultRow(candidate=c, attempt_index=1, is_scoring_row=True) for c in candidates
            ]
            self._by_segment.clear()
            self._snapshot_cache.clear()
            self.degraded_snapshot = False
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
        session_config: Mapping[str, Any] | None = None,
        degraded_snapshot: bool | None = None,
    ) -> None:
        """从持久化快照恢复台账内容，不立即触发脏写。"""
        with self._lock:
            self._rows = list(rows)
            self._by_segment = {r.segment_id: r for r in self._rows if r.segment_id}
            self._snapshot_cache.clear()
            if roster is not None:
                self.roster = list(roster)
            elif not self.roster and self._rows:
                self.roster = derive_roster_from_rows(self._rows)
            if exam_config is not None:
                self.exam_config = exam_config_to_dict(exam_config)
            if run_id:
                self.run_id = str(run_id)
            if session_phase:
                self.session_phase = str(session_phase)
            if created_at:
                self.created_at = str(created_at)
            if isinstance(session_config, Mapping):
                self.session_config = dict(session_config)
            if degraded_snapshot is not None:
                self.degraded_snapshot = bool(degraded_snapshot)
            for sid in dict.fromkeys(r.candidate.student_id for r in self._rows):
                self._apply_scoring_policy_unlocked(sid)
            self._dirty = False
            self._written_generation = self._generation

    def reset_interrupted_row(self, row: ExamResultRow) -> None:
        """跨进程续考时重置中断在 ``recording`` / ``processing`` 的行并清理过期片段绑定。"""
        with self._lock:
            if row.status not in {"recording", "processing"}:
                return
            old_seg_id = row.segment_id
            if old_seg_id and self._by_segment.get(old_seg_id) is row:
                self._by_segment.pop(old_seg_id, None)
            row.status = "pending"
            row.segment_id = None
            row.segment_dir = None
            row.error_code = None
            row.error_message = None
            self._snapshot_cache.invalidate(row)
            self._apply_scoring_policy_unlocked(row.candidate.student_id)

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
            sid = candidate.student_id
            attempts = [r.attempt_index for r in self._rows if r.candidate.student_id == sid]
            next_attempt = (max(attempts) if attempts else 0) + 1
            has_done = any(
                r.candidate.student_id == sid and is_scored_completed_row(r) for r in self._rows
            )
            row = ExamResultRow(
                candidate=candidate, attempt_index=next_attempt, is_scoring_row=not has_done
            )
            self._rows.append(row)
            self._snapshot_cache.invalidate(row)
            self._apply_scoring_policy_unlocked(sid)
            self._mark_dirty_unlocked()
            return row

    def get_by_segment(self, segment_id: str) -> ExamResultRow | None:
        with self._lock:
            return self._by_segment.get(segment_id)

    def bind_segment(self, row: ExamResultRow, *, segment_id: str, segment_dir: str | None) -> None:
        with self._lock:
            if row.segment_id:
                self._by_segment.pop(row.segment_id, None)
            row.segment_id = segment_id
            row.segment_dir = segment_dir
            self._by_segment[segment_id] = row
            self._snapshot_cache.invalidate(row)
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
            self._snapshot_cache.invalidate(row)
            if row.status in _POLICY_STATUSES:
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
        """更新考官复核改判，调用 ``recalculate_exam_scores``（SSOT）重算分数并事务性落盘。"""
        with self._write_lock:
            with self._lock:
                if not (0 <= row_index < len(self._rows)):
                    raise IndexError(f"row_index 越界：{row_index}")
                target = self._rows[row_index]
                backup = deepcopy(target)
                prev_dirty = self._dirty
                prev_gen = self._generation
                row = apply_row_review_override(
                    target,
                    action,
                    check_id,
                    verdict,
                    note,
                    exam_config=self.exam_config,
                )
                self._snapshot_cache.invalidate(target)
                self._mark_dirty_unlocked(force=True)
            try:
                self.flush(raise_on_error=True)
            except Exception:
                with self._lock:
                    for field_name, field_val in backup.__dict__.items():
                        setattr(target, field_name, field_val)
                    self._snapshot_cache.invalidate(target)
                    self._apply_scoring_policy_unlocked(target.candidate.student_id)
                    if self._generation == prev_gen + 1:
                        self._dirty = prev_dirty
                        self._generation = prev_gen
                    err_text = self._write_error or ""
                    restore_path = self.path if "scorebook_" not in err_text else None
                    restore_rows, _, _ = (
                        self._prepare_xlsx_snapshot_unlocked(restore_path)
                        if restore_path is not None
                        else (None, None, "")
                    )
                if restore_path is not None and restore_rows is not None:
                    try:
                        self._write_fn(restore_path, restore_rows)
                    except Exception:
                        _logger.warning("复核回滚恢复 Excel 失败：%s", restore_path, exc_info=True)
                raise
            return row

    def _apply_scoring_policy_unlocked(self, student_id: str) -> None:
        """同学号计分行策略：最后成功为唯一计分行，无成功时仅最后一次尝试计分。"""
        for changed_row in reconcile_student_scoring_rows(self._rows, student_id):
            self._snapshot_cache.invalidate(changed_row)

    def scoring_rows(self) -> list[ExamResultRow]:
        """导出用：每学号优先最后成功，否则最后一次尝试。"""
        with self._lock:
            return select_scoring_rows(self._rows)

    def snapshot_xlsx_rows(self) -> list[ExamResultRow]:
        """持内存锁生成导出用轻量行快照；零磁盘 I/O 且不触碰写锁或脏状态。"""
        with self._lock:
            return snapshot_rows_for_xlsx(self._rows)

    def snapshot_html_export(self, *, row_id: str | None = None) -> ExamHtmlExportSnapshot:
        """持内存锁生成 HTML 导出完整不可变快照；零磁盘 I/O 且不触碰写锁或脏状态。"""
        with self._lock:
            return build_html_export_snapshot(
                self._rows,
                run_id=self.run_id,
                run_dir=self.run_dir,
                exam_config=self.exam_config,
                version=self._generation,
                row_id=row_id,
            )

    def targets_workbook(self, dest: Path | str) -> bool:
        """判断目标路径是否指向当前台账原工作簿（支持规范化路径与链接等价）。"""
        if not str(dest).strip():
            return False
        with self._lock:
            source = self.path
        return source is not None and same_path_identity(dest, source)

    def export_xlsx(self, dest: Path | str) -> Path:
        """将当前内存一致性快照导出到指定路径；覆盖原表时协调写锁且不改写 JSON 或脏状态。"""
        if not str(dest).strip():
            raise ValueError("导出目标路径不能为空")
        target = Path(dest)
        if self.targets_workbook(target):
            with self._write_lock:
                with self._lock:
                    rows = self._snapshot_rows_for_write_unlocked()
                self._write_fn(target, rows)
            return target
        write_scorebook_xlsx(target, self.snapshot_xlsx_rows())
        return target

    def save_session(
        self,
        *,
        phase: str = "",
        pending_queue: Iterable[ExamCandidate] = (),
        exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
        session_config: Mapping[str, Any] | None = None,
        run_id: str = "",
        run_dir: Path | str | None = None,
        overwrite_degraded: bool = False,
    ) -> Path | None:
        """原子保存当前场次快照 ``exam_session.json``（自动保留 ``created_at`` 与 ``session_config``）。"""
        target_dir = Path(run_dir) if run_dir is not None else self.run_dir
        if target_dir is None:
            return None
        try:
            with self._write_lock:
                with self._lock:
                    if self.degraded_snapshot and not overwrite_degraded:
                        _logger.warning("场次快照处于降级保护状态，跳过隐式覆写：%s", target_dir)
                        return None
                    if exam_config is not None:
                        self.exam_config = exam_config_to_dict(exam_config)
                    if isinstance(session_config, Mapping):
                        self.session_config = dict(session_config)
                    if run_id:
                        self.run_id = str(run_id)
                    if phase:
                        self.session_phase = str(phase)
                    payload = self._snapshot_cache.build_chunks(
                        target_dir,
                        self._rows,
                        roster=self.roster,
                        exam_config=self.exam_config,
                        phase=phase or self.session_phase,
                        pending_queue=pending_queue,
                        run_id=self.run_id,
                        created_at=self.created_at,
                        session_config=self.session_config,
                        cache_results=not self._closed,
                    )
                written = write_session_snapshot(target_dir, payload)
                with self._lock:
                    if overwrite_degraded:
                        self.degraded_snapshot = False
                    if self._write_error and self._write_error.startswith("session_write_failed:"):
                        self._write_error = None
                return written
        except Exception as exc:
            with self._lock:
                self._write_error = f"session_write_failed: {exc}"
            raise

    def flush(
        self,
        *,
        timeout: float = 5.0,
        raise_on_error: bool = False,
        only_if_dirty: bool = False,
    ) -> None:
        """请求立即写盘并等待；``only_if_dirty=True`` 时仅在存在未落盘变更时写盘。"""
        with self._lock:
            has_pending = self._dirty or self._generation != self._written_generation
            if (only_if_dirty or self.degraded_snapshot or self._closed) and not has_pending:
                return
            self._dirty = True
            self._last_write = 0.0
            has_target = self.path is not None or self.run_dir is not None
        self._wake.set()
        if not has_target:
            return
        self._persist_latest(force=True, raise_on_error=raise_on_error)
        _ = timeout  # API 兼容

    def strict_flush(self, *, timeout: float = 5.0) -> None:
        """同步写盘；若 Excel 或 ``exam_session.json`` 写入失败则抛出原始异常。"""
        self.flush(timeout=timeout, raise_on_error=True)

    def close(self, *, flush: bool = True) -> None:
        """关闭台账：仅在存在未落盘变更时执行终刷，再停止后台 writer。"""
        with self._lock:
            self._closed = True
            should_flush = (
                flush
                and not self.degraded_snapshot
                and (self._dirty or self._generation != self._written_generation)
            )
            if not should_flush:
                self._dirty = False
        self._wake.set()
        if should_flush and (self.path is not None or self.run_dir is not None):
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
        with self._lock:
            self._snapshot_cache.clear()

    def _snapshot_rows_for_write_unlocked(self) -> list[ExamResultRow]:
        return (
            snapshot_rows_for_xlsx(self._rows)
            if self._write_fn is write_scorebook_xlsx
            else [deepcopy(r) for r in self._rows]
        )

    def _prepare_xlsx_snapshot_unlocked(
        self, path: Path | None
    ) -> tuple[list[ExamResultRow] | None, BaseException | None, str]:
        if path is None:
            return None, None, ""
        try:
            return self._snapshot_rows_for_write_unlocked(), None, ""
        except Exception as exc:
            _logger.warning("准备成绩台账快照异常：%s", path, exc_info=True)
            return None, exc, f"scorebook_write_failed: {exc}"

    def _mark_dirty_unlocked(self, *, force: bool = False) -> None:
        self._dirty = True
        self._generation += 1
        if force:
            self._last_write = 0.0
        self._wake.set()

    def _write_session_under_lock(self, target_dir: Path | None) -> BaseException | None:
        if target_dir is None or self.degraded_snapshot:
            return None
        try:
            self.save_session(run_dir=target_dir)
            return None
        except Exception as exc:
            _logger.warning("考试场次快照写入失败：%s", target_dir, exc_info=True)
            return exc

    def _commit_write_result(
        self,
        gen: int,
        closed: bool,
        write_exc: BaseException | None,
        err_msg: str,
        session_exc: BaseException | None,
    ) -> None:
        with self._lock:
            if write_exc is None and session_exc is None:
                if gen >= self._written_generation:
                    self._written_generation = gen
                if gen == self._generation:
                    self._dirty = False
                self._write_error = None
            else:
                errs = [err_msg] if write_exc is not None else []
                if session_exc is not None:
                    errs.append(f"session_write_failed: {session_exc}")
                self._write_error = "；".join(errs)
                self._dirty = not closed
            self._last_write = time.monotonic()

    def _persist_latest(self, *, force: bool = False, raise_on_error: bool = False) -> None:
        """在写锁内取一致性行快照写盘（Excel 轻量快照 + 复用场次缓存）；失败均记录 ``write_error``。"""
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
                path, run_dir = self.path, self.run_dir
                gen, closed = self._generation, self._closed
                rows_snapshot, write_exc, err_msg = self._prepare_xlsx_snapshot_unlocked(path)
            session_exc: BaseException | None = None
            if not raise_on_error:
                session_exc = self._write_session_under_lock(run_dir)
            if path is not None and write_exc is None and rows_snapshot is not None:
                try:
                    self._write_fn(path, rows_snapshot)
                except PermissionError as exc:
                    write_exc = exc
                    err_msg = f"scorebook_locked: 成绩文件被占用，请关闭 Excel 后重试（{exc}）"
                except OSError as exc:
                    write_exc = exc
                    err_msg = f"scorebook_write_failed: {exc}"
                except Exception as exc:
                    write_exc = exc
                    _logger.warning("成绩台账落盘异常：%s", path, exc_info=True)
                    err_msg = f"scorebook_write_failed: {exc}"
            if raise_on_error and write_exc is None:
                session_exc = self._write_session_under_lock(run_dir)
            self._commit_write_result(gen, closed, write_exc, err_msg, session_exc)
            if raise_on_error:
                if write_exc is not None:
                    raise write_exc
                if session_exc is not None:
                    raise session_exc

    def _writer_loop(self, _token: CancelToken) -> None:
        while True:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            with self._lock:
                has_target = self.path is not None or self.run_dir is not None
                has_pending = self._dirty or self._generation != self._written_generation
                if self._closed and (not self._dirty or not has_target):
                    return
                if not has_target or not has_pending:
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
