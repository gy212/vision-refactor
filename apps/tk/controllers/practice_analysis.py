# -*- coding: utf-8 -*-
"""学生练习的后台分析与个人历史：在后台任务里分析并保存记录，按代次丢弃作废的结果；历史的读取、导出与教师复核。

分析任务的代次由本控制器的 ``Epoch`` 持有：改学号、点取消或关窗都推进代次，所有后台分析结果回到
Tk 线程时实时核验代次、停止标志与当前学号；作废或归属不符的结果只恢复控件。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from core.evaluation import (
    DEFAULT_STANCE,
    analyze_practice as analyze_feedback,
    load_feedback_config,
    select_practice_checks,
)
from core.reporting import format_report, practice_report_renderers
from core.foundation import Epoch, TaskGroup, load_practice_disabled_checks
from core.services import HistoryStore

from apps.tk.controllers.ui_copy import (
    PRACTICE_ANALYSIS_ERROR_TEXT,
    PRACTICE_ANALYZING_TEXT,
)

Post = Callable[[Callable[[], Any]], Any]

MODEL_CHOICES = {
    "Full（精细分析）": "full",
    "Lite（快速对比）": "lite",
    "Heavy（较慢）": "heavy",
}
DEFAULT_MODEL = "Full（精细分析）"
ANALYZING_TEXT = PRACTICE_ANALYZING_TEXT
CANCELLED_TEXT = "分析已取消"
SKIPPED_SAVED_TEXT = "原记录已保存，当前学员未更新显示"
SKIPPED_STALE_TEXT = "分析结果已跳过（当前学员已切换）"
NO_RESULT_TEXT = "分析未返回结果"


def analysis_error_text(exc: Exception) -> str:
    """后台分析失败时给用户看的文字。"""
    if isinstance(exc, InterruptedError):
        return "分析已取消"
    if isinstance(exc, (ValueError, FileNotFoundError, PermissionError)):
        return str(exc)
    return PRACTICE_ANALYSIS_ERROR_TEXT


def same_record_id(current: Any, updated: Mapping[str, Any] | None) -> bool:
    """判断当前持有记录与新修订是否指向同一条历史记录。"""
    if not isinstance(current, Mapping) or not isinstance(updated, Mapping):
        return False
    record_id = updated.get("id")
    return isinstance(record_id, str) and bool(record_id) and current.get("id") == record_id


def saved_status(record: Mapping[str, Any]) -> str:
    result = record.get("result")
    needs = bool(result.get("needsRerecord")) if isinstance(result, Mapping) else False
    return "问题说明已保存" + ("；部分证据不足，请重新录制" if needs else "")


class PracticeAnalysis:
    """同一时刻只跑一个分析任务；``closed`` 后一切结果都被丢弃。

    回调都在 Tk 线程调用：``on_busy(bool)``、``on_result(text)``、``on_status(text)``、``on_finished(applied)``
    （任务结束、控件需要按新状态刷新时；``applied`` 表示结果已展示，历史窗口据此刷新）。
    """

    def __init__(
        self,
        post: Post,
        *,
        on_busy: Callable[[bool], None],
        on_result: Callable[[str], None],
        on_status: Callable[[str], None],
        on_finished: Callable[[bool], None],
        current_student_id: Callable[[], str] | None = None,
        on_record_updated: Callable[[dict], None] | None = None,
    ) -> None:
        self._post = post
        self._on_busy = on_busy
        self._on_result = on_result
        self._on_status = on_status
        self._on_finished = on_finished
        self._current_student_id = current_student_id
        self._on_record_updated = on_record_updated
        self.store: HistoryStore | None = None
        self.current: dict | None = None
        self.busy = False
        self.closed = False
        self.epoch = Epoch()
        self.stop_event = threading.Event()
        self._tasks = TaskGroup("practice-analysis")

    def history(self) -> HistoryStore:
        if self.store is None:
            self.store = HistoryStore(renderers=practice_report_renderers())
        return self.store

    def analyzer(
        self,
        model_label: str,
        *,
        action: str | None = None,
        stance: str = DEFAULT_STANCE,
    ) -> Callable[..., Any]:
        """在 Tk 线程按所选模型读一次配置与检查项开关，后台任务与本次选择绑定；配置损坏或动作全关时抛 ``ValueError``/``OSError``。"""
        config = replace(load_feedback_config(), pose_variant=MODEL_CHOICES[model_label])
        disabled = load_practice_disabled_checks()
        if action is not None:
            select_practice_checks(
                action,
                stance,
                pose_variant=config.pose_variant,
                disabled_checks=disabled,
            )
        return lambda *args, **kwargs: analyze_feedback(
            *args, config=config, disabled_checks=disabled, **kwargs
        )

    def start(
        self,
        work: Callable[[], dict],
        *,
        on_saved: Callable[[dict], None] | None = None,
        token: Any = None,
        expected_student_id: str | None = None,
        defer_publish: bool = False,
        sync_updated_only: bool = False,
    ) -> bool:
        """启动后台分析；已有任务时返回 False。"""
        if self.busy:
            return False
        stamp = self.epoch.advance()
        self.busy = True
        self.stop_event.clear()
        self._on_busy(True)
        self._on_status(ANALYZING_TEXT)

        def run(_token) -> None:
            try:
                outcome = (work(), None)
            except Exception as exc:
                outcome = (None, analysis_error_text(exc))
            self._post(
                lambda: self._finish(
                    *outcome,
                    stamp=stamp,
                    on_saved=on_saved,
                    expected_student_id=expected_student_id,
                    defer_publish=defer_publish,
                    sync_updated_only=sync_updated_only,
                )
            )

        self._tasks.spawn("student-action-feedback", run, owner="practice")
        return True

    def analyze(
        self,
        identity: dict,
        front: Path | None,
        side: Path | None,
        *,
        analyzer: Callable[..., Any],
        record_id: str | None = None,
        on_saved: Callable[[dict], None] | None = None,
        token: Any = None,
        expected_student_id: str | None = None,
        defer_publish: bool = False,
    ) -> bool:
        """分析新录像并保存，或对已有记录补充分析（``record_id``）。"""
        stopped = self.stop_event.is_set
        if expected_student_id is None and isinstance(identity.get("studentId"), str):
            expected_student_id = identity["studentId"]
        sync_updated_only = bool(record_id) and not defer_publish

        def work() -> dict:
            if record_id:
                return self.history().reanalyze(record_id, stopped=stopped, analyzer=analyzer)
            return self.history().add(identity, front, side, stopped=stopped, analyzer=analyzer)

        return self.start(
            work,
            on_saved=on_saved,
            token=token,
            expected_student_id=expected_student_id,
            defer_publish=defer_publish,
            sync_updated_only=sync_updated_only,
        )

    def publish(self, record: dict, *, include_status: bool = True) -> None:
        """统一发布当前练习记录到侧栏文字与可选保存状态。"""
        self.current = record
        self._on_result(format_report(record))
        if include_status:
            self._on_status(saved_status(record))

    def review(
        self, record_id: str, check_id: str, decision: str, teacher: str, reason: str
    ) -> dict:
        """统一执行一次教师复核写入，并将返回的新修订按同 ID 广播给消费者。"""
        updated = self.history().review(record_id, check_id, decision, teacher, reason)
        if not self.closed:
            self.apply_updated_record(updated)
        return updated

    def apply_updated_record(self, record: dict) -> None:
        """将已保存的新修订按同 ID 同步到当前记录与外部消费者。"""
        if same_record_id(self.current, record):
            self.current = record
            self._on_result(format_report(record))
        if self._on_record_updated is not None:
            self._on_record_updated(record)

    def _matches_current_student(self, expected_student_id: str | None) -> bool:
        if self._current_student_id is None or expected_student_id is None:
            return True
        return self._current_student_id().strip() == expected_student_id.strip()

    def invalidate(self) -> None:
        """学号变了：作废进行中的分析代次与当前记录。"""
        self.epoch.advance()
        self.current = None

    def cancel(self) -> None:
        self.epoch.advance()
        self.stop_event.set()
        self._on_status("正在取消；当前帧处理结束后释放任务…")

    def close(self) -> None:
        self.closed = True
        self.epoch.advance()
        self.stop_event.set()
        self._tasks.cancel(reason="app_close")

    def _finish(
        self,
        record: dict | None,
        error: str | None,
        *,
        stamp: int,
        on_saved: Callable[[dict], None] | None,
        expected_student_id: str | None = None,
        defer_publish: bool = False,
        sync_updated_only: bool = False,
    ) -> None:
        """Tk 线程：应用分析结果；面板已关、代次过期、已取消或归属不符时只恢复控件。"""
        self.busy = False
        if self.closed:
            return
        applied = False
        try:
            self._on_busy(False)
            if not self.epoch.is_current(stamp) or self.stop_event.is_set():
                self._on_status(CANCELLED_TEXT if self.stop_event.is_set() else SKIPPED_STALE_TEXT)
                return
            if error:
                if self._matches_current_student(expected_student_id):
                    self._on_status(error)
                    self._on_result(error)
                else:
                    self._on_status(SKIPPED_STALE_TEXT)
                return
            if record is None:
                self._on_status(NO_RESULT_TEXT)
                return
            if defer_publish:
                if on_saved is not None:
                    on_saved(record)
                applied = self.current is record
                if not applied:
                    self._on_status(SKIPPED_SAVED_TEXT)
                return
            target_sid = (
                record.get("studentId")
                if isinstance(record.get("studentId"), str)
                else expected_student_id
            )
            if not self._matches_current_student(target_sid):
                self._on_status(SKIPPED_SAVED_TEXT)
                return
            if sync_updated_only:
                self._on_status(saved_status(record))
                self.apply_updated_record(record)
            else:
                self.publish(record, include_status=True)
            if on_saved is not None:
                on_saved(record)
            applied = not sync_updated_only
        finally:
            if not self.closed:
                self._on_finished(applied)
