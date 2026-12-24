# -*- coding: utf-8 -*-
"""跨练习与考试共用的零 Tk 双槽折叠异步加载调度器（两级 CancelToken + 原子退出 + post 防护）。"""

from __future__ import annotations

from collections.abc import Callable
import logging
import threading
import time
from typing import Any

from core.foundation import Cancelled, CancelToken, Epoch, TaskGroup

UiPost = Callable[[Callable[[], Any]], Any]

_logger = logging.getLogger(__name__)


class TwoSlotFoldingLoader:
    """单工作线程主/副双槽最新覆盖调度器。

    - 主槽（如列表刷新）优先级高于副槽（如详情读取或目录检验）：提交主槽会推进双代次、
      清空副槽队列并取消任意在途子作业令牌。
    - 副槽仅推进副代次，仅取消在途副槽子作业令牌，不中断主槽执行。
    - 所有 ``self._post(...)`` 均受 ``try/except Exception`` 防护，投递失败仅复位当前作业
      加载态并保持工作线程继续消费剩余队列；异常退出路径清空全部队列，避免 ``wait_idle`` 挂起。
    """

    def __init__(
        self,
        *,
        post: UiPost,
        tasks: TaskGroup,
        owner: str,
        task_name: str,
        run_primary: Callable[[Any, CancelToken], Any],
        run_secondary: Callable[[Any, CancelToken], Any],
        on_primary_loaded: Callable[[Any, Any], None],
        on_primary_error: Callable[[Any, Exception], None],
        on_secondary_loaded: Callable[[Any, Any], None],
        on_secondary_error: Callable[[Any, Exception], None],
        on_cancelled: Callable[[str, Any], None] | None = None,
    ) -> None:
        self._post = post
        self._tasks = tasks
        self._owner = owner
        self._task_name = task_name
        self._run_primary = run_primary
        self._run_secondary = run_secondary
        self._on_primary_loaded = on_primary_loaded
        self._on_primary_error = on_primary_error
        self._on_secondary_loaded = on_secondary_loaded
        self._on_secondary_error = on_secondary_error
        self._on_cancelled = on_cancelled

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._primary_epoch = Epoch()
        self._secondary_epoch = Epoch()
        self._pending_primary: tuple[int, Any] | None = None
        self._pending_secondary: tuple[int, int, Any] | None = None
        self._active_kind: str | None = None
        self._active_job_token: CancelToken | None = None
        self._worker_running = False
        self._loading_primary = False
        self._loading_secondary = False
        self._loading_secondary_payload: Any = None
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def loading_primary(self) -> bool:
        with self._lock:
            return self._loading_primary

    @property
    def loading_secondary(self) -> bool:
        with self._lock:
            return self._loading_secondary

    @property
    def loading_secondary_payload(self) -> Any:
        with self._lock:
            return self._loading_secondary_payload

    @property
    def has_pending_primary(self) -> bool:
        with self._lock:
            return self._pending_primary is not None

    def _valid(self, kind: str, ps: int, ss: int | None) -> bool:
        if not self._primary_epoch.is_current(ps):
            return False
        return kind == "primary" or (ss is not None and self._secondary_epoch.is_current(ss))

    def _clear_flag(self, kind: str, ps: int, ss: int | None) -> None:
        if not self._valid(kind, ps, ss):
            return
        if kind == "primary":
            self._loading_primary = False
        else:
            self._loading_secondary = False
            self._loading_secondary_payload = None

    def _clear_queues(self) -> None:
        self._pending_primary = self._pending_secondary = None
        self._loading_primary = self._loading_secondary = False
        self._loading_secondary_payload = None

    def submit_primary(self, payload: Any) -> int:
        return self._submit("primary", payload)[0]

    def submit_secondary(self, payload: Any) -> tuple[int, int]:
        return self._submit("secondary", payload)

    def invalidate_secondary(self) -> None:
        """作废排队中或在途的副槽请求（不影响主槽执行）。"""
        with self._lock:
            self._secondary_epoch.advance()
            self._pending_secondary = None
            self._loading_secondary = False
            self._loading_secondary_payload = None
            to_cancel = self._active_job_token if self._active_kind == "secondary" else None
        if to_cancel is not None:
            to_cancel.cancel("superseded")

    def _submit(self, kind: str, payload: Any) -> tuple[int, int]:
        with self._lock:
            if self._closed:
                return (0, 0)
            is_primary = kind == "primary"
            ps = self._primary_epoch.advance() if is_primary else self._primary_epoch.current
            ss = self._secondary_epoch.advance()
            if is_primary:
                self._pending_primary = (ps, payload)
                self._pending_secondary = None
                self._loading_primary = True
                self._loading_secondary = False
                self._loading_secondary_payload = None
                to_cancel = self._active_job_token
            else:
                self._pending_secondary = (ps, ss, payload)
                self._loading_secondary = True
                self._loading_secondary_payload = payload
                to_cancel = self._active_job_token if self._active_kind == "secondary" else None
            self._start_worker_locked()
        if to_cancel is not None:
            to_cancel.cancel("superseded")
        return (ps, ss)

    def _start_worker_locked(self) -> None:
        if self._worker_running:
            self._cond.notify_all()
            return
        self._worker_running = True
        try:
            self._tasks.spawn(
                self._task_name,
                self._worker_loop,
                owner=self._owner,
                close_budget_s=1.0,
            )
        except Exception:
            self._worker_running = False
            self._clear_queues()
            self._cond.notify_all()
            raise

    def _worker_loop(self, worker_token: CancelToken) -> None:
        normal_exit = False
        meta: tuple[str, int, int | None] | None = None
        try:
            while True:
                with self._lock:
                    if self._closed or worker_token.cancelled:
                        self._clear_queues()
                        meta = None
                    elif self._pending_primary is not None:
                        ps, payload = self._pending_primary
                        self._pending_primary = None
                        meta = ("primary", ps, None)
                    elif self._pending_secondary is not None:
                        ps, ss, payload = self._pending_secondary
                        self._pending_secondary = None
                        meta = ("secondary", ps, ss)
                    else:
                        meta = None
                    if meta is None:
                        self._active_kind = self._active_job_token = None
                        self._worker_running = False
                        normal_exit = True
                        self._cond.notify_all()
                        return
                    job_token = worker_token.child()
                    self._active_kind = meta[0]
                    self._active_job_token = job_token
                self._execute_job(worker_token, job_token, meta, payload)
                with self._lock:
                    if self._active_job_token is job_token:
                        self._active_kind = self._active_job_token = None
                meta = None
        finally:
            if not normal_exit:
                with self._lock:
                    if meta is not None:
                        self._clear_flag(*meta)
                    self._clear_queues()
                    self._active_kind = self._active_job_token = None
                    self._worker_running = False
                    self._cond.notify_all()

    def _execute_job(
        self,
        worker_token: CancelToken,
        job_token: CancelToken,
        meta: tuple[str, int, int | None],
        payload: Any,
    ) -> None:
        kind, ps, ss = meta
        with self._lock:
            if self._closed or worker_token.cancelled or not self._valid(kind, ps, ss):
                self._clear_flag(kind, ps, ss)
                return
        result: Any = None
        error: Exception | None = None
        cancelled = False
        try:
            runner = self._run_primary if kind == "primary" else self._run_secondary
            result = runner(payload, job_token)
        except Cancelled:
            cancelled = True
        except Exception as exc:
            error = exc
        with self._lock:
            if self._closed or worker_token.cancelled or not self._valid(kind, ps, ss):
                self._clear_flag(kind, ps, ss)
                return
        try:
            posted = self._post(lambda: self._deliver(meta, payload, result, error, cancelled))
        except Exception:
            _logger.warning(
                "异步加载器投递主线程回调失败（owner=%s, kind=%s）",
                self._owner,
                kind,
                exc_info=True,
            )
            posted = False
        if posted is False:
            with self._lock:
                self._clear_flag(kind, ps, ss)

    def _deliver(
        self,
        meta: tuple[str, int, int | None],
        payload: Any,
        result: Any,
        error: Exception | None,
        cancelled: bool,
    ) -> None:
        kind, ps, ss = meta
        with self._lock:
            if self._closed or not self._valid(kind, ps, ss):
                return
            self._clear_flag(kind, ps, ss)
        if cancelled:
            if self._on_cancelled is not None:
                self._on_cancelled(kind, payload)
            return
        if kind == "primary":
            if error is not None:
                self._on_primary_error(payload, error)
            else:
                self._on_primary_loaded(payload, result)
            return
        if error is not None:
            self._on_secondary_error(payload, error)
        elif result is not None:
            self._on_secondary_loaded(payload, result)

    def close(self, reason: str = "window_closed") -> None:
        with self._lock:
            self._closed = True
            self._primary_epoch.advance()
            self._secondary_epoch.advance()
            to_cancel = self._active_job_token
            self._clear_queues()
            self._active_kind = self._active_job_token = None
            self._cond.notify_all()
        if to_cancel is not None:
            to_cancel.cancel(reason)
        self._tasks.cancel(owner=self._owner, reason=reason)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            ready = self._cond.wait_for(
                lambda: not self._worker_running
                and not (self._pending_primary or self._pending_secondary),
                timeout=max(0.0, deadline - time.monotonic()),
            )
        return ready and self._tasks.wait_idle(
            max(0.0, deadline - time.monotonic()), owner=self._owner
        )
