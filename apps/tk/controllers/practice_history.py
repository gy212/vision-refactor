# -*- coding: utf-8 -*-
"""学生练习导出与历史枚举的零 Tk 后台调度控制器。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any

from core.foundation import Cancelled, CancelToken, Epoch, TaskGroup
from core.reporting import build_practice_header, clean_text

from apps.tk.controllers.async_loader import TwoSlotFoldingLoader

Post = Callable[[Callable[[], Any]], Any]

_logger = logging.getLogger(__name__)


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
            try:
                posted = self._post(lambda: self._finish(stamp, ctx, outcome))
            except Exception:
                _logger.warning("练习导出终态回调投递失败", exc_info=True)
                posted = False
            if posted is False:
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
        return self._tasks.wait_idle(timeout, owner=self._owner)


class PracticeHistoryLoader:
    """历史窗列表枚举与详情读取的薄业务适配层（共享 ``TwoSlotFoldingLoader``）。"""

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
        self._history_provider = history_provider

        def _forward_cancelled(kind: str, pair: Any) -> None:
            if on_cancelled is not None:
                on_cancelled("list" if kind == "primary" else "detail", pair[1])

        self._loader = TwoSlotFoldingLoader(
            post=post,
            tasks=tasks,
            owner=owner,
            task_name="practice-history-loader",
            run_primary=lambda pair, _tok: pair[0].list(pair[1].student_id),
            run_secondary=lambda pair, _tok: pair[0].get(pair[1]),
            on_primary_loaded=lambda pair, value: on_list_loaded(
                pair[1], value if value is not None else []
            ),
            on_primary_error=lambda pair, exc: on_list_error(pair[1], exc),
            on_secondary_loaded=lambda pair, value: on_record_loaded(pair[1], value),
            on_secondary_error=lambda pair, exc: on_record_error(pair[1], exc),
            on_cancelled=_forward_cancelled if on_cancelled is not None else None,
        )

    @property
    def loading_list(self) -> bool:
        return self._loader.loading_primary

    @property
    def loading_detail_id(self) -> str | None:
        payload = self._loader.loading_secondary_payload
        return payload[1] if isinstance(payload, tuple) and len(payload) == 2 else None

    @property
    def has_pending_list(self) -> bool:
        return self._loader.has_pending_primary

    def _acquire_store(self) -> Any:
        return None if self._loader.closed else self._history_provider()

    def request_list(self, request: HistoryListRequest) -> int:
        store = self._acquire_store()
        return 0 if store is None else self._loader.submit_primary((store, request))

    def request_record(self, record_id: str) -> tuple[int, int]:
        store = self._acquire_store()
        return (0, 0) if store is None else self._loader.submit_secondary((store, record_id))

    def invalidate_detail(self) -> None:
        self._loader.invalidate_secondary()

    def close(self) -> None:
        self._loader.close("window_closed")

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return self._loader.wait_idle(timeout)
