# -*- coding: utf-8 -*-
"""考试 HTML 单人/批量后台导出调度器、路径冲突守卫与终态文案纯函数（零 Tk 依赖）。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

from core.foundation import Cancelled, CancelToken, Epoch, TaskGroup, TaskHandle
from core.workflows import (
    ExamHtmlBatchResult,
    ExamHtmlExportProgress,
    ExamHtmlExportSnapshot,
    export_row_html,
    run_exam_batch_html_export,
)

from apps.tk.controllers.exam_history_async import (
    ExamHistoryLoader as ExamHistoryLoader,
    InspectDirOutcome as InspectDirOutcome,
    UiPost,
    inspect_exam_directory as inspect_exam_directory,
    normalize_path_key as normalize_path_key,
)


@dataclass(frozen=True)
class ExamHtmlExportState:
    exporting: bool = False
    cancelling: bool = False
    retry_count: int = 0
    retry_is_resume: bool = False


@dataclass(frozen=True)
class BatchRetryState:
    book: Any
    snapshot: ExamHtmlExportSnapshot
    out_dir: Path
    is_resume: bool


@dataclass(frozen=True)
class SingleExportOutcome:
    path: Path | None
    error: Exception | None
    cancelled: bool
    destination: Path
    label: str


@dataclass(frozen=True)
class BatchExportOutcome:
    result: ExamHtmlBatchResult | None
    error: Exception | None
    out_dir: Path


def format_batch_progress_text(progress: ExamHtmlExportProgress) -> str:
    return (
        f"正在批量导出 HTML：{progress.completed}/{progress.total}"
        f"（成功 {progress.succeeded}，失败 {progress.failed}）— {progress.current_label}"
    )


def format_batch_partial_error_dialog(result: ExamHtmlBatchResult) -> str:
    detail = "\n".join(f"• {item.label}：{item.error}" for item in result.failures[:10])
    extra = f"\n（另有 {len(result.failures) - 10} 项未列出）" if len(result.failures) > 10 else ""
    return (
        f"批量导出完成：成功 {len(result.exported)} 份，失败 {len(result.failures)} 份。\n"
        f"目录：{result.out_dir}\n\n{detail}{extra}\n\n"
        "可点击「重试失败项」仅重导失败考生，或选中单名考生重试。"
    )


def format_batch_outcome_notice(res: ExamHtmlBatchResult) -> tuple[str | None, str, str, str]:
    if res.cancelled:
        st = f"批量导出已取消：已生成 {len(res.exported)} 份，失败 {len(res.failures)} 份，未完成 {len(res.remaining_row_ids)} 份"
        return None, "", "", st
    if res.failures:
        st = f"批量导出完成：成功 {len(res.exported)} / 失败 {len(res.failures)}"
        return "error", "批量导出部分失败", format_batch_partial_error_dialog(res), st
    if not res.exported:
        return "info", "批量导出", "当前暂无可导出的已完成考生成绩。", ""
    msg = f"已批量导出 {len(res.exported)} 份考生 HTML 报告至：\n{res.out_dir}"
    return "info", "导出成功", msg, f"已批量导出 {len(res.exported)} 份考生 HTML 报告"


def resolve_batch_completion(
    book: Any,
    snapshot: ExamHtmlExportSnapshot,
    out_dir: Path,
    outcome: BatchExportOutcome,
) -> tuple[BatchRetryState | None, tuple[str | None, str, str, str] | None]:
    """计算批量导出结束后的下一待重试状态及 UI 提示四元组。"""
    if outcome.error is not None:
        err = str(outcome.error)
        return BatchRetryState(book, snapshot, out_dir, False), (
            "error",
            "批量导出失败",
            err,
            f"批量导出失败：{err}",
        )
    result = outcome.result
    if result is None:
        return None, None
    pending_ids = result.pending_retry_row_ids
    next_retry = (
        BatchRetryState(
            book,
            snapshot.subset(pending_ids),
            result.out_dir,
            bool(result.cancelled and result.remaining_row_ids),
        )
        if pending_ids
        else None
    )
    return next_retry, format_batch_outcome_notice(result)


def format_single_outcome_notice(outcome: SingleExportOutcome) -> tuple[str | None, str, str, str]:
    """返回单人导出终态提示四元组 ``(dialog_kind, title, dialog_text, status_text)``。"""
    if outcome.cancelled:
        return None, "", "", f"已取消导出考生 HTML 报告：{outcome.label}"
    if outcome.error is not None:
        return "error", "导出失败", str(outcome.error), f"导出失败：{outcome.error}"
    if outcome.path is not None:
        msg = f"已导出考生 HTML 报告：\n{outcome.path}"
        return "info", "导出成功", msg, f"已导出考生 HTML 报告：{outcome.path}"
    return None, "", "", ""


def _paths_collide(a_dir: bool, a: Path, b_dir: bool, b: Path) -> bool:
    if a_dir and b_dir:
        return a == b or a.is_relative_to(b) or b.is_relative_to(a)
    if not a_dir and not b_dir:
        return a == b
    dir_p, file_p = (a, b) if a_dir else (b, a)
    return file_p == dir_p or file_p.is_relative_to(dir_p)


class ExamExportTargetGuard:
    """防止单文件、批量目录及父子目录并发写入碰撞的租约守卫。"""

    def __init__(self) -> None:
        self._guard_lock, self._next_lease = threading.Lock(), 1
        self._leases: dict[int, tuple[bool, Path]] = {}

    def try_acquire(self, path: Path | str, *, is_dir: bool) -> int | None:
        norm = normalize_path_key(path)
        with self._guard_lock:
            if any(_paths_collide(is_dir, norm, d, p) for d, p in self._leases.values()):
                return None
            lease, self._next_lease = self._next_lease, self._next_lease + 1
            self._leases[lease] = (is_dir, norm)
            return lease

    def release(self, lease_id: int) -> None:
        with self._guard_lock:
            self._leases.pop(lease_id, None)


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
    """考试单人与批量 HTML 导出的统一后台调度器（四态取消与并发防重入）。"""

    def __init__(
        self,
        *,
        post: UiPost,
        tasks: TaskGroup,
        owner: str,
        target_guard: ExamExportTargetGuard,
        on_state_changed: Callable[[], None],
        on_batch_progress: Callable[[ExamHtmlExportProgress], None],
        on_batch_done: Callable[[BatchExportOutcome, Any], None],
        on_single_done: Callable[[SingleExportOutcome, Any], None],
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
            tok: CancelToken, _cb: Callable[[ExamHtmlExportProgress], None]
        ) -> SingleExportOutcome:
            out = export_row_html(item.row, target, scorebook=snapshot, cancel_token=tok)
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
            tok: CancelToken, cb: Callable[[ExamHtmlExportProgress], None]
        ) -> BatchExportOutcome:
            res = run_exam_batch_html_export(snapshot, target, cancel_token=tok, on_progress=cb)
            return BatchExportOutcome(res, None, target)

        return self._launch(
            "exam-html-batch", target, True, context, expected_epoch, snapshot, run_many
        )

    def _launch(
        self,
        name: str,
        target: Path,
        is_dir: bool,
        context: Any,
        expected_epoch: int | None,
        snapshot: ExamHtmlExportSnapshot,
        runner: Callable[[CancelToken, Callable[[ExamHtmlExportProgress], None]], Any],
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
        self._on_state_changed()
        if self._is_stale(stamp):
            self._target_guard.release(lease)
            return False, "导出已取消"

        def worker(token: CancelToken) -> None:
            on_prog = lambda p: (  # noqa: E731
                not self._is_stale(stamp) and self._post(lambda: self._deliver_progress(stamp, p))
            )
            outcome: Any = None
            try:
                if not self._is_stale(stamp):
                    outcome = runner(token, on_prog)
            except Cancelled:
                outcome = _cancelled_outcome(target, snapshot, is_dir)
            except Exception as exc:
                outcome = _error_outcome(target, snapshot, exc, is_dir)
            finally:
                self._target_guard.release(lease)
            if outcome is None or self._is_stale(stamp):
                self._release_stamp(stamp)
                return
            if self._post(lambda out=outcome: self._finish(stamp, context, out, is_dir)) is False:
                self._release_stamp(stamp)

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
            else:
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
        if not stale:
            (self._on_batch_done if is_batch else self._on_single_done)(outcome, context)
            self._on_state_changed()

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
