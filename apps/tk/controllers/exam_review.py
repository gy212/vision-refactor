# -*- coding: utf-8 -*-
"""考试详情复核与成绩导出控制器：详情模型、考官复核改判持久化，以及同步 Excel / 后台 HTML 导出。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from core.evaluation import ExamScoringConfig
from core.foundation import DEFAULT_EXPORT_TARGET_GUARD, ExportTargetGuard, TaskGroup
from core.workflows import (
    ExamHtmlExportProgress,
    ExamResultRow,
    ExamScorebook,
    build_row_report_model,
    default_exam_row_html_filename,
)

from apps.tk.controllers import exam_async as ea
from apps.tk.controllers.exam_export_state import (
    resolve_raw_check_id as resolve_raw_check_id,
    resolve_row_video_paths as resolve_row_video_paths,
    row_has_detail as row_has_detail,
)

default_row_html_filename = default_exam_row_html_filename


class ExamReviewHost(Protocol):
    """复核与导出控制器所需的考场上下文与视图回调协议（无 Tk 依赖）。"""

    def scorebook(self) -> ExamScorebook | None: ...
    def run_dir(self) -> Path | None: ...
    def record_dir(self) -> Path: ...
    def session_phase(self) -> str: ...
    def exam_config(self) -> ExamScoringConfig | Mapping[str, Any] | None: ...
    def is_alive(self) -> bool: ...
    def refresh_rows(self) -> None: ...
    def set_status(self, text: str) -> None: ...
    def info(self, title: str, text: str) -> None: ...
    def error(self, title: str, text: str) -> None: ...
    def show_detail_page(self, model: Any, **kwargs: Any) -> None: ...
    def show_preview_page(self) -> None: ...
    def ask_export_excel(self, default_name: str, initial_dir: Path | None) -> str: ...
    def ask_export_html(self, default_name: str, initial_dir: Path | None) -> str: ...
    def ask_export_batch_dir(self, initial_dir: Path | None) -> str: ...


class ExamReviewController:
    """考官详情页查看、复核改判重算、同步 Excel 导出与后台 HTML 导出控制器。"""

    def __init__(
        self,
        host: ExamReviewHost,
        *,
        post: Callable[[Callable[[], Any]], Any] | None = None,
        tasks: TaskGroup | None = None,
        target_guard: ExportTargetGuard | None = None,
        owner: str = "exam-html-export",
        on_export_state_changed: Callable[[ea.ExamHtmlExportState], None] | None = None,
    ) -> None:
        if post is None:
            raise ValueError("必须显式提供主线程 post 调度器")
        self._host = host
        self._active_row_index: int | None = None
        self._active_row_id: str | None = None
        self._detail_open = False
        self._retry_state: ea.BatchRetryState | None = None
        self._on_export_state_changed = on_export_state_changed
        self._exporter = ea.ExamHtmlExportCoordinator(
            post=post,
            tasks=tasks if tasks is not None else TaskGroup("exam-review-io"),
            owner=owner,
            target_guard=target_guard if target_guard is not None else DEFAULT_EXPORT_TARGET_GUARD,
            on_state_changed=self._emit_export_state,
            on_batch_progress=self._handle_batch_progress,
            on_batch_done=self._handle_batch_done,
            on_single_done=self._handle_single_done,
        )

    @property
    def detail_open(self) -> bool:
        return self._detail_open

    @property
    def exporting(self) -> bool:
        return self._exporter.exporting

    def export_state(self) -> ea.ExamHtmlExportState:
        retry = self._retry_state
        valid = retry is not None and retry.book is self._host.scorebook()
        count = len(retry.snapshot.items) if valid and retry is not None else 0
        is_resume = bool(retry.is_resume) if valid and retry is not None else False
        return ea.ExamHtmlExportState(
            self._exporter.exporting, self._exporter.cancelling, count, is_resume
        )

    def _emit_export_state(self) -> None:
        if self._on_export_state_changed is not None:
            self._on_export_state_changed(self.export_state())

    def _show_dialog(self, kind: str | None, title: str, msg: str) -> None:
        if not self._host.is_alive():
            return
        if kind == "error":
            self._host.error(title, msg)
        elif kind == "info":
            self._host.info(title, msg)

    def _finish_notice(
        self, kind: str | None, title: str, msg: str, status: str
    ) -> Callable[[], None] | None:
        if status:
            self._host.set_status(status)
        if kind in {"error", "info"}:
            return lambda: self._show_dialog(kind, title, msg)
        return None

    def _emit_notice(self, kind: str | None, title: str, msg: str, status: str) -> None:
        self._show_dialog(kind, title, msg)
        if status:
            self._host.set_status(status)

    def _resolve_row(
        self, row_index: int | None
    ) -> tuple[ExamScorebook, int, ExamResultRow] | None:
        book = self._host.scorebook()
        if book is None:
            return None
        if self._active_row_id and row_index == self._active_row_index:
            found = next(
                ((i, r) for i, r in enumerate(book.rows) if r.row_id == self._active_row_id), None
            )
            if found is not None:
                return book, found[0], found[1]
        if row_index is not None and 0 <= row_index < len(book.rows):
            return book, row_index, book.rows[row_index]
        return None

    def open_detail(self, row_index: int) -> bool:
        if not self._host.is_alive():
            return False
        resolved = self._resolve_row(row_index)
        if resolved is None:
            self._host.info("查看详情", "当前暂无可查看的成绩台账行。")
            return False
        book, idx, row = resolved
        if not row_has_detail(row):
            msg = f"考生「{row.candidate.name}」尚未完成评分，暂无法查看详情。"
            self._host.info("查看详情", msg)
            return False
        self._active_row_index, self._active_row_id, self._detail_open = idx, row.row_id, True
        self._render_detail(row, book)
        return True

    def _render_detail(
        self, row: ExamResultRow, book: ExamScorebook, *, select_check_id: str | None = None
    ) -> None:
        self._host.show_detail_page(
            build_row_report_model(row, scorebook=book),
            video_paths=resolve_row_video_paths(row),
            video_dir=Path(row.segment_dir) if row.segment_dir else None,
            on_exam_review=self.apply_review,
            on_export_html=self.export_active_html,
            on_back=self.close_detail,
            select_check_id=select_check_id,
        )

    def close_detail(self) -> None:
        self._detail_open = False
        self._active_row_index = self._active_row_id = None
        self._host.show_preview_page()

    def apply_review(
        self, action: str, check_id: str, verdict_or_none: str | None, note: str = ""
    ) -> ExamResultRow | None:
        if not self._host.is_alive():
            return None
        resolved = self._resolve_row(self._active_row_index)
        if resolved is None:
            self._host.error("复核改判失败", "未找到当前正在查看的考生成绩行。")
            return None
        book, idx, row = resolved
        raw_check_id = resolve_raw_check_id(row, action, check_id)
        target_dir, phase = self._host.run_dir() or book.run_dir, self._host.session_phase()
        if phase:
            book.session_phase = phase
        if target_dir is not None:
            book.run_dir = book.run_dir or target_dir
            book.path = book.path or target_dir / "成绩汇总.xlsx"
        updated, err = None, ""
        try:
            updated = book.apply_review_override(idx, action, raw_check_id, verdict_or_none, note)
            err = str(book.write_error or "")
        except Exception as exc:
            err = str(book.write_error or exc)
        if err or updated is None:
            self._report_review_failure(book, row, check_id, err)
            return None
        self._active_row_index, self._active_row_id = idx, updated.row_id
        self._host.refresh_rows()
        self._render_detail(updated, book, select_check_id=check_id)
        sc = "暂无法评定" if updated.combined_percent is None else f"{updated.combined_percent} 分"
        self._host.set_status(f"已更新考官复核：{updated.candidate.name} 当前综合 {sc}")
        return updated

    def _report_review_failure(
        self, book: ExamScorebook, row: ExamResultRow, check_id: str, err: str
    ) -> None:
        self._render_detail(row, book, select_check_id=check_id)
        self._emit_notice("error", "复核改判失败", err, f"复核改判失败：{err}")

    def export_excel(self) -> Path | None:
        if not self._host.is_alive():
            return None
        book = self._host.scorebook()
        if book is None:
            self._host.info("导出", "尚无本场成绩台账，无法导出。")
            return None
        dest = self._host.ask_export_excel("成绩汇总.xlsx", self._initial_dir(book))
        if not dest or not self._host.is_alive() or self._host.scorebook() is not book:
            return None
        try:
            written = book.export_xlsx(dest)
        except PermissionError as exc:
            reason = "目标成绩文件可能正被 Excel 占用，或目标目录无写入权限"
            msg, st = f"{reason}，请检查后重试。\n{exc}", f"导出失败：{reason}（{Path(dest).name}）"
            self._emit_notice("error", "导出失败", msg, st)
            return None
        except Exception as exc:
            self._emit_notice("error", "导出失败", str(exc), f"导出失败：{exc}")
            return None
        msg = f"已导出 Excel 成绩单：\n{written}"
        self._emit_notice("info", "导出成功", msg, f"已导出 Excel 成绩单：{written}")
        return written

    def _initial_dir(self, book: ExamScorebook) -> Path:
        return self._host.run_dir() or book.run_dir or self._host.record_dir()

    def _guard_start(self, title: str) -> bool:
        if not self._host.is_alive():
            return False
        if self._exporter.exporting:
            self._host.info(title, "当前已有 HTML 导出任务正在进行，请等待完成或先取消。")
            return False
        return True

    def _guard_after_dialog(self, chosen: str, book: ExamScorebook, epoch: int) -> bool:
        return bool(
            chosen
            and self._host.is_alive()
            and self._host.scorebook() is book
            and not self._exporter.exporting
            and self._exporter.capture_epoch() == epoch
        )

    def export_row_html(self, row_index: int | None) -> bool:
        if not self._guard_start("导出 HTML"):
            return False
        resolved = self._resolve_row(row_index)
        if resolved is None:
            self._host.info("导出 HTML", "请先在成绩表中选中一名已评分考生。")
            return False
        book, _idx, row = resolved
        if not row_has_detail(row):
            msg = f"考生「{row.candidate.name}」尚未完成评分，无法导出报告。"
            self._host.info("导出 HTML", msg)
            return False
        row_id, epoch = row.row_id, self._exporter.capture_epoch()
        dest = self._host.ask_export_html(
            default_exam_row_html_filename(row), self._initial_dir(book)
        )
        if not self._guard_after_dialog(dest, book, epoch):
            return False
        try:
            snapshot = book.snapshot_html_export(row_id=row_id)
        except Exception as exc:
            self._host.error("导出失败", str(exc))
            return False
        self._host.set_status(f"正在导出考生 HTML 报告：{snapshot.items[0].label}…")
        started, reason = self._exporter.start_single(
            snapshot, Path(dest), context=book, expected_epoch=epoch
        )
        if not started:
            self._emit_notice("info", "导出 HTML", reason, reason)
        return started

    def export_active_html(self) -> bool:
        return self.export_row_html(self._active_row_index)

    def _dispatch_batch(self, ctx: ea.BatchExportContext, ep: int) -> bool:
        self._host.set_status(f"正在批量导出 HTML（共 {len(ctx.snapshot.items)} 份）…")
        started, reason = self._exporter.start_batch(
            ctx.snapshot, ctx.out_dir, context=ctx, expected_epoch=ep
        )
        if not started:
            self._emit_notice("info", "批量导出", reason, reason)
        return started

    def export_batch_html(self) -> bool:
        if not self._guard_start("批量导出"):
            return False
        book = self._host.scorebook()
        if book is None:
            self._host.info("批量导出", "尚无本场成绩台账，无法批量导出。")
            return False
        epoch = self._exporter.capture_epoch()
        out_dir = self._host.ask_export_batch_dir(self._initial_dir(book))
        if not self._guard_after_dialog(out_dir, book, epoch):
            return False
        try:
            snapshot = book.snapshot_html_export()
        except Exception as exc:
            self._host.error("批量导出失败", str(exc))
            return False
        if not snapshot.items:
            self._host.info("批量导出", "当前暂无可导出的已完成考生成绩。")
            return False
        return self._dispatch_batch(ea.BatchExportContext(book, snapshot, Path(out_dir)), epoch)

    def cancel_html_export(self) -> bool:
        if not self._host.is_alive() or not self._exporter.cancel_active("user_cancel"):
            return False
        self._host.set_status("正在取消 HTML 导出…")
        return True

    def retry_failed_batch_html(self, row_ids: Sequence[str] | None = None) -> bool:
        if not self._guard_start("重试导出"):
            return False
        retry = self._retry_state
        if retry is None or retry.book is not self._host.scorebook():
            self._retry_state = None
            self._emit_export_state()
            self._host.info("重试导出", "当前没有待重试或待续导的批量 HTML 导出任务。")
            return False
        try:
            ctx = ea.prepare_batch_retry_context(retry, row_ids)
        except Exception as exc:
            self._host.error("重试导出失败", str(exc))
            return False
        if ctx is None:
            self._host.info("重试导出", "所选重试集合为空。")
            return False
        return self._dispatch_batch(ctx, self._exporter.capture_epoch())

    def _handle_batch_progress(self, progress: ExamHtmlExportProgress) -> None:
        if self._host.is_alive():
            self._host.set_status(ea.format_batch_progress_text(progress))

    def _handle_batch_done(
        self, outcome: ea.BatchExportOutcome, context: ea.BatchExportContext
    ) -> Callable[[], None] | None:
        if not self._host.is_alive():
            return None
        next_retry, notice = ea.resolve_batch_completion(
            context.book, context.snapshot, context.out_dir, outcome
        )
        merged_retry = ea.merge_batch_retry_state(context, next_retry)
        if context.book is self._host.scorebook():
            self._retry_state = merged_retry
        return self._finish_notice(*notice) if notice is not None else None

    def _handle_single_done(
        self, outcome: ea.SingleExportOutcome, _context: Any
    ) -> Callable[[], None] | None:
        if not self._host.is_alive():
            return None
        return self._finish_notice(*ea.format_single_outcome_notice(outcome))

    def on_session_changed(self) -> None:
        self._retry_state = None
        self._exporter.cancel_and_invalidate("session_changed")
        self._emit_export_state()

    def close(self) -> None:
        self._retry_state = None
        self._exporter.close("workspace_closed")

    def wait_export_idle(self, timeout: float = 5.0) -> bool:
        return self._exporter.wait_idle(timeout)
