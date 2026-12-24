# -*- coding: utf-8 -*-
"""历史考试场次枚举与手动目录校验的零 Tk 后台调度器（两级 CancelToken + 原子退出）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any

from core.foundation import Cancelled, CancelToken, Epoch, TaskGroup
from core.workflows import summarize_exam_session

UiPost = Callable[[Callable[[], Any]], Any]


@dataclass(frozen=True)
class InspectDirOutcome:
    """手动选择历史考试场次目录的后台检验结果。"""

    target_dir: Path
    summary: Any | None
    missing_marker: bool


def normalize_path_key(path: Path | str) -> Path:
    """规范化绝对路径并折叠大小写，供路径碰撞守卫与历史目录去重共用。"""
    return Path(os.path.normcase(str(Path(path).resolve(strict=False))))


def inspect_exam_directory(
    target_dir: Path,
    *,
    summarizer: Callable[..., Any] | None = None,
    cancel_token: CancelToken | None = None,
) -> InspectDirOutcome:
    """校验目录标记文件并在后台解析历史考试场次摘要。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    target = Path(target_dir)
    if not ((target / "exam_session.json").is_file() or (target / "成绩汇总.xlsx").is_file()):
        return InspectDirOutcome(target, None, True)
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    if summarizer is not None:
        summary = summarizer(target)
    else:
        summary = summarize_exam_session(target, cancel_token=cancel_token)
    return InspectDirOutcome(target, summary, False)


class ExamHistoryLoader:
    """历史场次枚举与手动目录检验的单工作线程最新覆盖调度器。"""

    def __init__(
        self,
        *,
        post: UiPost,
        tasks: TaskGroup,
        owner: str,
        list_sessions: Callable[[Path | None, CancelToken], Sequence[Any]],
        inspect_session: Callable[[Path, CancelToken], InspectDirOutcome],
        on_list_loaded: Callable[[Path | None, list[Any]], None],
        on_list_error: Callable[[Path | None, Exception], None],
        on_inspect_loaded: Callable[[InspectDirOutcome], None],
        on_inspect_error: Callable[[Path, Exception], None],
        on_cancelled: Callable[[str, Any], None] | None = None,
    ) -> None:
        self._post = post
        self._tasks = tasks
        self._owner = owner
        self._list_sessions = list_sessions
        self._inspect_session = inspect_session
        self._on_list_loaded = on_list_loaded
        self._on_list_error = on_list_error
        self._on_inspect_loaded = on_inspect_loaded
        self._on_inspect_error = on_inspect_error
        self._on_cancelled = on_cancelled
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._list_epoch = Epoch()
        self._inspect_epoch = Epoch()
        self._pending_list: tuple[int, Path | None] | None = None
        self._pending_inspect: tuple[int, int, Path] | None = None
        self._active_kind: str | None = None
        self._active_job_token: CancelToken | None = None
        self._worker_running = False
        self._loading_list = False
        self._loading_inspect = False
        self._closed = False

    @property
    def loading_list(self) -> bool:
        with self._lock:
            return self._loading_list

    @property
    def loading_inspect(self) -> bool:
        with self._lock:
            return self._loading_inspect

    def _valid(self, kind: str, ls: int, ins: int | None) -> bool:
        if not self._list_epoch.is_current(ls):
            return False
        return kind == "list" or (ins is not None and self._inspect_epoch.is_current(ins))

    def _clear_flag(self, kind: str, ls: int, ins: int | None) -> None:
        if self._valid(kind, ls, ins):
            setattr(self, "_loading_list" if kind == "list" else "_loading_inspect", False)

    def _clear_queues(self) -> None:
        self._pending_list = self._pending_inspect = None
        self._loading_list = self._loading_inspect = False

    def request_list(self, record_dir: Path | None) -> int:
        target = Path(record_dir) if record_dir is not None else None
        return self._submit("list", target)[0]

    def request_inspect(self, target_dir: Path) -> tuple[int, int]:
        return self._submit("inspect", Path(target_dir))

    def _submit(self, kind: str, target: Path | None) -> tuple[int, int]:
        with self._lock:
            if self._closed:
                return (0, 0)
            is_list = kind == "list"
            ls = self._list_epoch.advance() if is_list else self._list_epoch.current
            ins = self._inspect_epoch.advance()
            if is_list:
                self._pending_list = (ls, target)
                self._pending_inspect = None
                self._loading_list = True
                self._loading_inspect = False
                to_cancel = self._active_job_token
            else:
                assert target is not None
                self._pending_inspect = (ls, ins, target)
                self._loading_inspect = True
                to_cancel = self._active_job_token if self._active_kind == "inspect" else None
            self._start_worker_locked()
        if to_cancel is not None:
            to_cancel.cancel("superseded")
        return (ls, ins)

    def _start_worker_locked(self) -> None:
        if self._worker_running:
            self._cond.notify_all()
            return
        self._worker_running = True
        try:
            self._tasks.spawn(
                "exam-history-worker",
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
                    elif self._pending_list is not None:
                        ls, payload = self._pending_list
                        self._pending_list = None
                        meta = ("list", ls, None)
                    elif self._pending_inspect is not None:
                        ls, ins, payload = self._pending_inspect
                        self._pending_inspect = None
                        meta = ("inspect", ls, ins)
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
                    if self._closed or worker_token.cancelled:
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
        kind, ls, ins = meta
        with self._lock:
            if self._closed or worker_token.cancelled or not self._valid(kind, ls, ins):
                self._clear_flag(kind, ls, ins)
                return
        result: Any = None
        error: Exception | None = None
        cancelled = False
        try:
            if kind == "list":
                result = list(self._list_sessions(payload, job_token))
            else:
                result = self._inspect_session(payload, job_token)
        except Cancelled:
            cancelled = True
        except Exception as exc:
            error = exc
        with self._lock:
            if self._closed or worker_token.cancelled or not self._valid(kind, ls, ins):
                self._clear_flag(kind, ls, ins)
                return
        if self._post(lambda: self._deliver(meta, payload, result, error, cancelled)) is False:
            with self._lock:
                self._clear_flag(kind, ls, ins)

    def _deliver(
        self,
        meta: tuple[str, int, int | None],
        payload: Any,
        result: Any,
        error: Exception | None,
        cancelled: bool,
    ) -> None:
        kind, ls, ins = meta
        with self._lock:
            if self._closed or not self._valid(kind, ls, ins):
                return
            self._clear_flag(kind, ls, ins)
        if cancelled:
            if self._on_cancelled is not None:
                self._on_cancelled(kind, payload)
            return
        if kind == "list":
            if error is not None:
                self._on_list_error(payload, error)
            else:
                self._on_list_loaded(payload, result if result is not None else [])
            return
        if error is not None:
            self._on_inspect_error(payload, error)
        elif result is not None:
            self._on_inspect_loaded(result)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._list_epoch.advance()
            self._inspect_epoch.advance()
            to_cancel = self._active_job_token
            self._clear_queues()
            self._active_kind = self._active_job_token = None
            self._cond.notify_all()
        if to_cancel is not None:
            to_cancel.cancel("window_closed")
        self._tasks.cancel(owner=self._owner, reason="window_closed")

    def wait_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            ready = self._cond.wait_for(
                lambda: not self._worker_running
                and not (self._pending_list or self._pending_inspect),
                timeout=max(0.0, deadline - time.monotonic()),
            )
        return ready and self._tasks.wait_idle(
            max(0.0, deadline - time.monotonic()), owner=self._owner
        )
