# -*- coding: utf-8 -*-
"""学生练习导出与历史枚举的零 Tk 后台调度控制器。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.foundation import CancelToken, Cancelled, Epoch, TaskGroup
from core.reporting import build_practice_header, clean_text

Post = Callable[[Callable[[], Any]], Any]


@dataclass(frozen=True)
class ExportResult:
    record_id: str
    revision: int | None
    path: Path


@dataclass(frozen=True)
class ExportFailure:
    record_id: str
    destination: Path
    error: Exception


@dataclass(frozen=True)
class HistoryListRequest:
    student_id: str
    prev_record_id: str | None
    prev_check_id: str | None
    fallback_record_id: str | None


def history_row_values(record: Mapping[str, Any]) -> tuple[str, str, str]:
    header, raw = build_practice_header(record), record.get("result")
    summary = clean_text(raw.get("summary")) if isinstance(raw, Mapping) else ""
    return (header.created_at_local, header.action_label, summary)


def select_history_target(
    records: Sequence[dict[str, Any]],
    *,
    prev_record_id: str | None,
    fallback_record_id: str | None,
) -> tuple[dict[str, Any] | None, bool]:
    target = prev_record_id if prev_record_id is not None else fallback_record_id
    found = None if target is None else next((r for r in records if r.get("id") == target), None)
    return (found, prev_record_id is not None) if found is not None else (None, False)


def wait_owner_idle(tasks: TaskGroup, owner: str, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    for handle in tasks.pending(owner=owner):
        handle.join(max(0.0, deadline - time.monotonic()))
    return not tasks.pending(owner=owner)


class PracticeExportCoordinator:
    """工具栏 / 结果页 / 历史窗三入口唯一的后台 HTML 导出编排器。"""

    def __init__(
        self,
        *,
        post: Post,
        tasks: TaskGroup,
        history_provider: Callable[[], Any],
        current_student_id: Callable[[], str],
        is_analysis_busy: Callable[[], bool],
        on_busy_changed: Callable[[bool], None],
        on_succeeded: Callable[[ExportResult], None],
        on_failed: Callable[[ExportFailure], None],
        owner: str = "practice-export",
    ) -> None:
        self._post, self._tasks, self._owner = post, tasks, owner
        self._history_provider, self._current_student_id = history_provider, current_student_id
        self._is_analysis_busy, self._on_busy_changed = is_analysis_busy, on_busy_changed
        self._on_succeeded, self._on_failed = on_succeeded, on_failed
        self._lock, self._epoch = threading.Lock(), Epoch()
        self._active_stamp: int | None = None
        self._closed = False

    def _active_locked(self) -> bool:
        return self._active_stamp is not None and self._epoch.is_current(self._active_stamp)

    def _can_start_locked(self, expected_epoch: int | None) -> bool:
        ep_ok = expected_epoch is None or self._epoch.is_current(expected_epoch)
        return not self._closed and not self._active_locked() and ep_ok

    @property
    def exporting(self) -> bool:
        with self._lock:
            return self._active_locked()

    def capture_epoch(self) -> int:
        return self._epoch.current

    def start_export(
        self, record: Mapping[str, Any], destination: Path, *, expected_epoch: int | None = None
    ) -> bool:
        if self._is_analysis_busy():
            return False
        with self._lock:
            if not self._can_start_locked(expected_epoch):
                return False
        raw_rev = record.get("revision")
        rev = raw_rev if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else None
        ctx = (str(record["id"]), rev, self._current_student_id().strip(), Path(destination))
        store = self._history_provider()
        with self._lock:
            if not self._can_start_locked(expected_epoch):
                return False
            stamp = self._epoch.advance()
            self._active_stamp = stamp
        self._on_busy_changed(True)

        def run(token: CancelToken) -> None:
            path, error, cancelled = None, None, False
            kw = {"cancel_token": token, **({"expected_revision": rev} if rev is not None else {})}
            try:
                path = store.export(ctx[0], ctx[3], **kw)
            except Cancelled:
                cancelled = True
            except Exception as exc:
                error = exc
            outcome = (path, error, cancelled)
            if self._post(lambda: self._finish(stamp, ctx, outcome)) is False:
                with self._lock:
                    self._active_stamp = None if self._active_stamp == stamp else self._active_stamp

        try:
            self._tasks.spawn("practice-html-export", run, owner=self._owner, close_budget_s=2.0)
        except Exception:
            with self._lock:
                self._active_stamp = None if self._active_stamp == stamp else self._active_stamp
            self._on_busy_changed(False)
            raise
        return True

    def _finish(
        self,
        stamp: int,
        ctx: tuple[str, int | None, str, Path],
        outcome: tuple[Path | None, Exception | None, bool],
    ) -> None:
        record_id, expected_rev, expected_sid, dest = ctx
        result_path, error, cancelled = outcome
        with self._lock:
            is_active = self._active_stamp == stamp
            if is_active:
                self._active_stamp = None
            closed, stale = self._closed, self._closed or not self._epoch.is_current(stamp)
        if closed:
            return
        if is_active:
            self._on_busy_changed(False)
        sid_ok = self._current_student_id().strip() == expected_sid
        if stale or cancelled or self._is_analysis_busy() or not sid_ok:
            return
        if error is not None:
            self._on_failed(ExportFailure(record_id, dest, error))
        elif result_path is not None:
            self._on_succeeded(ExportResult(record_id, expected_rev, result_path))

    def invalidate(self) -> None:
        with self._lock:
            was_active = not self._closed and self._active_locked()
            self._epoch.advance()
            self._active_stamp = None
        if was_active:
            self._on_busy_changed(False)

    def close(self) -> None:
        with self._lock:
            self._closed, self._active_stamp = True, None
            self._epoch.advance()
        self._tasks.cancel(owner=self._owner, reason="app_close")

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return wait_owner_idle(self._tasks, self._owner, timeout)


class PracticeHistoryLoader:
    """历史窗列表枚举与详情读取的按需单工作线程最新覆盖调度器。"""

    def __init__(
        self,
        *,
        post: Post,
        tasks: TaskGroup,
        owner: str,
        history_provider: Callable[[], Any],
        on_list_loaded: Callable[[HistoryListRequest, list[dict[str, Any]]], None],
        on_list_error: Callable[[HistoryListRequest, Exception], None],
        on_record_loaded: Callable[[str, dict[str, Any]], None],
        on_record_error: Callable[[str, Exception], None],
        on_cancelled: Callable[[str, Any], None] | None = None,
    ) -> None:
        self._post, self._tasks, self._owner = post, tasks, owner
        self._history_provider = history_provider
        self._on_list_loaded, self._on_list_error = on_list_loaded, on_list_error
        self._on_record_loaded, self._on_record_error = on_record_loaded, on_record_error
        self._on_cancelled = on_cancelled
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._list_epoch, self._detail_epoch = Epoch(), Epoch()
        self._pending_list: tuple[int, Any, HistoryListRequest] | None = None
        self._pending_detail: tuple[int, int, Any, str] | None = None
        self._worker_running = self._loading_list = self._closed = False
        self._loading_detail_id: str | None = None

    @property
    def loading_list(self) -> bool:
        with self._lock:
            return self._loading_list

    @property
    def loading_detail_id(self) -> str | None:
        with self._lock:
            return self._loading_detail_id

    @property
    def has_pending_list(self) -> bool:
        with self._lock:
            return self._pending_list is not None

    def _stamp_ok_locked(self, kind: str, ls: int, ds: int | None) -> bool:
        return self._list_epoch.is_current(ls) and (
            kind == "list" or (ds is not None and self._detail_epoch.is_current(ds))
        )

    def _clear_loading_locked(self, kind: str, ls: int, ds: int | None) -> None:
        if self._stamp_ok_locked(kind, ls, ds):
            if kind == "list":
                self._loading_list = False
            else:
                self._loading_detail_id = None

    def _clear_idle_locked(self) -> None:
        self._pending_list = self._pending_detail = None
        self._loading_list, self._loading_detail_id = False, None

    def _enqueue(self, kind: str, payload: Any) -> tuple[int, int]:
        with self._lock:
            if self._closed:
                return (0, 0)
        store = self._history_provider()
        if store is None:
            return (0, 0)
        with self._lock:
            if self._closed:
                return (0, 0)
            ls = self._list_epoch.advance() if kind == "list" else self._list_epoch.current
            ds = self._detail_epoch.advance()
            if kind == "list":
                self._pending_list, self._pending_detail = (ls, store, payload), None
                self._loading_list, self._loading_detail_id = True, None
            else:
                self._pending_detail = (ls, ds, store, payload)
                self._loading_detail_id = payload
            self._ensure_worker_locked()
            return (ls, ds)

    def request_list(self, request: HistoryListRequest) -> int:
        return self._enqueue("list", request)[0]

    def request_record(self, record_id: str) -> tuple[int, int]:
        return self._enqueue("detail", record_id)

    def invalidate_detail(self) -> None:
        with self._lock:
            self._detail_epoch.advance()
            self._pending_detail, self._loading_detail_id = None, None

    def _ensure_worker_locked(self) -> None:
        if self._worker_running:
            return self._cond.notify_all()
        self._worker_running = True
        try:
            self._tasks.spawn(
                "practice-history-loader", self._worker_loop, owner=self._owner, close_budget_s=1.0
            )
        except Exception:
            self._worker_running = False
            self._clear_idle_locked()
            self._cond.notify_all()
            raise

    def _worker_loop(self, token: CancelToken) -> None:
        active: tuple[str, int, int | None] | None = None
        normal_exit = False
        try:
            while True:
                with self._lock:
                    if self._closed or token.cancelled:
                        self._clear_idle_locked()
                        item = None
                    elif self._pending_list is not None:
                        ls, store, payload = self._pending_list
                        self._pending_list, item = None, ("list", ls, None)
                    elif self._pending_detail is not None:
                        ls, ds, store, payload = self._pending_detail
                        self._pending_detail, item = None, ("detail", ls, ds)
                    else:
                        item = None
                    if item is None:
                        self._worker_running, normal_exit = False, True
                        self._cond.notify_all()
                        return
                    active = item
                self._run_task(token, active, store, payload)
                active = None
        finally:
            if not normal_exit:
                with self._lock:
                    if active is not None:
                        self._clear_loading_locked(*active)
                    if self._closed or token.cancelled:
                        self._clear_idle_locked()
                    self._worker_running = False
                    self._cond.notify_all()

    def _run_task(
        self, token: CancelToken, item: tuple[str, int, int | None], store: Any, payload: Any
    ) -> None:
        kind, ls, ds = item
        with self._lock:
            if self._closed or token.cancelled or not self._stamp_ok_locked(kind, ls, ds):
                return self._clear_loading_locked(kind, ls, ds)
        value, error, cancelled = None, None, False
        try:
            value = store.list(payload.student_id) if kind == "list" else store.get(payload)
        except Cancelled:
            cancelled = True
        except Exception as exc:
            error = exc
        with self._lock:
            if self._closed or token.cancelled or not self._stamp_ok_locked(kind, ls, ds):
                return self._clear_loading_locked(kind, ls, ds)
        if self._post(lambda: self._deliver(item, payload, value, error, cancelled)) is False:
            with self._lock:
                self._clear_loading_locked(kind, ls, ds)

    def _deliver(
        self,
        item: tuple[str, int, int | None],
        payload: Any,
        value: Any,
        error: Exception | None,
        cancelled: bool = False,
    ) -> None:
        kind, ls, ds = item
        with self._lock:
            if self._closed or not self._stamp_ok_locked(kind, ls, ds):
                return
            self._clear_loading_locked(kind, ls, ds)
        if cancelled:
            if self._on_cancelled is not None:
                self._on_cancelled(kind, payload)
        elif kind == "list":
            if error is not None:
                self._on_list_error(payload, error)
            else:
                self._on_list_loaded(payload, value if value is not None else [])
        elif error is not None:
            self._on_record_error(payload, error)
        elif value is not None:
            self._on_record_loaded(payload, value)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._list_epoch.advance()
            self._detail_epoch.advance()
            self._clear_idle_locked()
            self._cond.notify_all()
        self._tasks.cancel(owner=self._owner, reason="window_closed")

    def wait_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            ready = self._cond.wait_for(
                lambda: not self._worker_running
                and not (self._pending_list or self._pending_detail),
                timeout=max(0.0, deadline - time.monotonic()),
            )
        return ready and wait_owner_idle(
            self._tasks, self._owner, max(0.0, deadline - time.monotonic())
        )
