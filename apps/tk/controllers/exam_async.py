# -*- coding: utf-8 -*-
"""考试 HTML 单人/批量后台导出调度器（四态取消、共享租约与异常安全复位，零 Tk 依赖）。"""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import threading
from typing import Any

from core.foundation import (
    DEFAULT_EXPORT_TARGET_GUARD,
    Cancelled,
    CancelToken,
    Epoch,
    ExportTargetGuard,
    TaskGroup,
    TaskHandle,
)
from core.workflows import (
    ExamHtmlBatchResult,
    ExamHtmlExportProgress,
    ExamHtmlExportSnapshot,
    export_row_html,
    run_exam_batch_html_export,
)

from apps.tk.controllers.exam_export_state import (
    BatchExportContext as BatchExportContext,
    BatchExportOutcome as BatchExportOutcome,
    BatchRetryState as BatchRetryState,
    ExamHtmlExportState as ExamHtmlExportState,
    SingleExportOutcome as SingleExportOutcome,
    format_batch_outcome_notice as format_batch_outcome_notice,
    format_batch_partial_error_dialog as format_batch_partial_error_dialog,
    format_batch_progress_text as format_batch_progress_text,
    format_single_outcome_notice as format_single_outcome_notice,
    merge_batch_retry_state as merge_batch_retry_state,
    prepare_batch_retry_context as prepare_batch_retry_context,
    resolve_batch_completion as resolve_batch_completion,
)
from apps.tk.controllers.exam_history_async import (
    ExamHistoryLoader as ExamHistoryLoader,
    InspectDirOutcome as InspectDirOutcome,
    UiPost,
    inspect_exam_directory as inspect_exam_directory,
)

_logger = logging.getLogger(__name__)


def _cancelled_outcome(target: Path, snap: ExamHtmlExportSnapshot, is_dir: bool) -> Any:
    if is_dir:
        rem = tuple(item.row_id for item in snap.items)
        res = ExamHtmlBatchResult(target, snap.run_id, snap.version, len(rem), (), (), True, rem)
        return BatchExportOutcome(res, None, target)
    return SingleExportOutcome(None, None, True, target, snap.items[0].label if snap.items else "")


def _error_outcome(target: Path, snap: ExamHtmlExportSnapshot, exc: Exception, is_dir: bool) -> Any:
    if is_dir:
        return BatchExportOutcome(None, exc, target)
    return SingleExportOutcome(None, exc, False, target, snap.items[0].label if snap.items else "")


class ExamHtmlExportCoordinator:
    """考试单人与批量 HTML 导出的统一后台调度器（四态取消、共享租约与异常安全复位）。"""

    def __init__(
        self,
        *,
        post: UiPost,
        tasks: TaskGroup,
        owner: str,
        target_guard: ExportTargetGuard = DEFAULT_EXPORT_TARGET_GUARD,
        on_state_changed: Callable[[], None],
        on_batch_progress: Callable[[ExamHtmlExportProgress], None],
        on_batch_done: Callable[[BatchExportOutcome, Any], Any],
        on_single_done: Callable[[SingleExportOutcome, Any], Any],
    ) -> None:
        self._post, self._tasks, self._owner = post, tasks, owner
        self._target_guard, self._on_state_changed = target_guard, on_state_changed
        self._on_batch_progress, self._on_batch_done = on_batch_progress, on_batch_done
        self._on_single_done = on_single_done
        self._lock, self._epoch = threading.Lock(), Epoch()
        self._active_stamp: int | None = None
        self._active_handle: TaskHandle | None = None
        self._pending_cancel_reason: str | None = None
        self._invalidate_reason, self._cancelling, self._closed = "", False, False

    def _active_locked(self) -> bool:
        return self._active_stamp is not None and self._epoch.is_current(self._active_stamp)

    def _reset_active_locked(self) -> None:
        self._active_stamp = self._active_handle = self._pending_cancel_reason = None
        self._cancelling = False

    def _is_stale(self, stamp: int) -> bool:
        with self._lock:
            return self._closed or not self._epoch.is_current(stamp)

    def _release_stamp(self, stamp: int) -> bool:
        with self._lock:
            if self._active_stamp != stamp:
                return False
            self._reset_active_locked()
            return not self._closed

    @property
    def exporting(self) -> bool:
        with self._lock:
            return self._active_locked()

    @property
    def cancelling(self) -> bool:
        with self._lock:
            return self._active_locked() and self._cancelling

    def capture_epoch(self) -> int:
        return self._epoch.current

    def start_single(
        self,
        snapshot: ExamHtmlExportSnapshot,
        dest: Path,
        *,
        context: Any,
        expected_epoch: int | None = None,
    ) -> tuple[bool, str]:
        item, target = snapshot.items[0], Path(dest)

        def run_one(
            tok: CancelToken, _cb: Callable[[ExamHtmlExportProgress], None], lease: int
        ) -> SingleExportOutcome:
            out = export_row_html(
                item.row,
                target,
                scorebook=snapshot,
                cancel_token=tok,
                target_guard=self._target_guard,
                parent_lease=lease,
            )
            return SingleExportOutcome(out, None, False, target, item.label)

        return self._launch(
            "exam-html-single", target, False, context, expected_epoch, snapshot, run_one
        )

    def start_batch(
        self,
        snapshot: ExamHtmlExportSnapshot,
        out_dir: Path,
        *,
        context: Any,
        expected_epoch: int | None = None,
    ) -> tuple[bool, str]:
        target = Path(out_dir)

        def run_many(
            tok: CancelToken, cb: Callable[[ExamHtmlExportProgress], None], lease: int
        ) -> BatchExportOutcome:
            res = run_exam_batch_html_export(
                snapshot,
                target,
                cancel_token=tok,
                on_progress=cb,
                target_guard=self._target_guard,
                parent_lease=lease,
            )
            return BatchExportOutcome(res, None, target)

        return self._launch(
            "exam-html-batch", target, True, context, expected_epoch, snapshot, run_many
        )

    def _run_worker(
        self,
        stamp: int,
        token: CancelToken,
        target: Path,
        is_dir: bool,
        lease: int,
        context: Any,
        snapshot: ExamHtmlExportSnapshot,
        runner: Callable[[CancelToken, Callable[[ExamHtmlExportProgress], None], int], Any],
    ) -> None:
        cancel_reason: str | None = None
        with self._lock:
            if self._active_stamp == stamp and (
                self._pending_cancel_reason is not None or self._cancelling
            ):
                cancel_reason = self._pending_cancel_reason or "user_cancel"
                self._pending_cancel_reason = None
        if cancel_reason is not None:
            token.cancel(cancel_reason)

        def on_prog(progress: ExamHtmlExportProgress) -> None:
            if self._is_stale(stamp):
                return
            try:
                self._post(lambda p=progress: self._deliver_progress(stamp, p))
            except Exception:
                _logger.warning("投递批量导出进度回调失败", exc_info=True)

        outcome: Any = None
        try:
            if not self._is_stale(stamp):
                outcome = (
                    _cancelled_outcome(target, snapshot, is_dir)
                    if token.cancelled
                    else runner(token, on_prog, lease)
                )
        except Cancelled:
            outcome = _cancelled_outcome(target, snapshot, is_dir)
        except Exception as exc:
            outcome = _error_outcome(target, snapshot, exc, is_dir)
        finally:
            self._target_guard.release(lease)
        if outcome is None or self._is_stale(stamp):
            self._release_stamp(stamp)
            return
        try:
            posted = self._post(lambda out=outcome: self._finish(stamp, context, out, is_dir))
        except Exception:
            _logger.warning("投递考试导出终态回调失败", exc_info=True)
            posted = False
        if posted is False:
            self._release_stamp(stamp)

    def _launch(
        self,
        name: str,
        target: Path,
        is_dir: bool,
        context: Any,
        expected_epoch: int | None,
        snapshot: ExamHtmlExportSnapshot,
        runner: Callable[[CancelToken, Callable[[ExamHtmlExportProgress], None], int], Any],
    ) -> tuple[bool, str]:
        with self._lock:
            if self._closed:
                return False, "工作台已关闭"
            if expected_epoch is not None and not self._epoch.is_current(expected_epoch):
                return False, "导出状态已变更，请重试"
            if self._active_locked():
                return False, "当前已有 HTML 导出任务在运行，请等待完成或先点击取消"
            lease = self._target_guard.try_acquire(target, is_dir=is_dir)
            if lease is None:
                return False, "该目标目录或文件正在导出中，请稍候或选择其他路径"
            stamp = self._epoch.advance()
            self._reset_active_locked()
            self._active_stamp = stamp
        try:
            self._on_state_changed()
        except Exception:
            self._target_guard.release(lease)
            self._release_stamp(stamp)
            raise
        if self._is_stale(stamp):
            self._target_guard.release(lease)
            self._release_stamp(stamp)
            return False, "导出已取消"

        def worker(token: CancelToken) -> None:
            self._run_worker(stamp, token, target, is_dir, lease, context, snapshot, runner)

        try:
            handle = self._tasks.spawn(name, worker, owner=self._owner, close_budget_s=2.0)
        except Exception:
            self._target_guard.release(lease)
            if self._release_stamp(stamp):
                self._on_state_changed()
            raise
        reason: str | None = None
        with self._lock:
            if self._closed or not self._epoch.is_current(stamp):
                reason = self._invalidate_reason or "session_changed"
            elif self._active_stamp == stamp:
                self._active_handle = handle
                reason, self._pending_cancel_reason = self._pending_cancel_reason, None
        if reason is not None:
            handle.token.cancel(reason)
        return True, ""

    def _deliver_progress(self, stamp: int, progress: ExamHtmlExportProgress) -> None:
        if not self._is_stale(stamp):
            self._on_batch_progress(progress)

    def _finish(self, stamp: int, context: Any, outcome: Any, is_batch: bool) -> None:
        with self._lock:
            if self._active_stamp == stamp:
                self._reset_active_locked()
            stale = self._closed or not self._epoch.is_current(stamp)
        if stale:
            return
        followup: Any = None
        try:
            cb = self._on_batch_done if is_batch else self._on_single_done
            followup = cb(outcome, context)
        finally:
            self._on_state_changed()
        if callable(followup):
            followup()

    def cancel_active(self, reason: str = "user_cancel") -> bool:
        """主动取消仅取消活跃令牌，不推进 Epoch，保留续导终态回投。"""
        with self._lock:
            if self._closed or not self._active_locked() or self._cancelling:
                return False
            self._cancelling, handle = True, self._active_handle
            if handle is None:
                self._pending_cancel_reason = reason
        if handle is not None:
            handle.token.cancel(reason)
        self._on_state_changed()
        return True

    def _invalidate(self, reason: str, *, closing: bool) -> None:
        with self._lock:
            was_active = not self._closed and self._active_locked()
            self._closed = self._closed or closing
            self._invalidate_reason, handle = reason, self._active_handle
            self._epoch.advance()
            self._reset_active_locked()
        if handle is not None:
            handle.token.cancel(reason)
        if closing:
            self._tasks.cancel(owner=self._owner, reason=reason)
        elif was_active:
            self._on_state_changed()

    def cancel_and_invalidate(self, reason: str = "session_changed") -> None:
        self._invalidate(reason, closing=False)

    def close(self, reason: str = "workspace_closed") -> None:
        self._invalidate(reason, closing=True)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return self._tasks.wait_idle(timeout, owner=self._owner)
