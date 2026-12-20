# -*- coding: utf-8 -*-
"""考试详情复核与成绩导出控制器：构建考生详情模型、执行考官复核改判重算并持久化，以及 Excel/HTML 导出。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from core.evaluation import ExamScoringConfig
from core.workflows import (
    ExamResultRow,
    ExamScorebook,
    build_row_report_model,
    export_exam_batch_html,
    export_row_html,
)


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
    def show_detail_page(
        self,
        model: Any,
        *,
        video_paths: dict[str, str],
        video_dir: Path | None,
        on_exam_review: Any,
        on_export_html: Any,
        on_back: Any,
        select_check_id: str | None = None,
    ) -> None: ...
    def show_preview_page(self) -> None: ...
    def ask_export_excel(self, default_name: str, initial_dir: Path | None) -> str: ...
    def ask_export_html(self, default_name: str, initial_dir: Path | None) -> str: ...
    def ask_export_batch_dir(self, initial_dir: Path | None) -> str: ...


def row_has_detail(row: ExamResultRow) -> bool:
    """判断成绩行是否已包含可展示的评分或规则详情。"""
    return (
        row.exam_scoring is not None
        or row.status in {"completed", "superseded"}
        or row.combined_percent is not None
        or row.combined_score is not None
    )


def _action_raw_check_ids(es: Mapping[str, Any], action: str) -> set[str]:
    raw_ids: set[str] = set()
    for act in es.get("actions") or ():
        if isinstance(act, Mapping) and str(act.get("action") or "") == action:
            for chk in act.get("checks") or ():
                if isinstance(chk, Mapping):
                    raw_ids.add(str(chk.get("check_id") or ""))
    return raw_ids


def resolve_raw_check_id(row: ExamResultRow, action: str, check_id: str) -> str:
    """将详情页可能带动作消歧前缀的 ``check_id`` 还原为 ``exam_scoring`` 中的原始检查项 ID。"""
    es = row.exam_scoring
    if not isinstance(es, Mapping):
        return check_id
    raw_ids = _action_raw_check_ids(es, action)
    if not raw_ids or check_id in raw_ids:
        return check_id
    candidate = check_id.split("::", 1)[1] if "::" in check_id else check_id
    if candidate in raw_ids:
        return candidate
    if "#" in candidate:
        stripped = candidate.rsplit("#", 1)[0]
        if stripped in raw_ids:
            return stripped
    return check_id


def default_row_html_filename(row: ExamResultRow) -> str:
    """生成单名考生 HTML 报告的默认文件名。"""
    stem = f"{int(row.candidate.order):03d}_{row.candidate.student_id}_{row.candidate.name}"
    if row.attempt_index > 1:
        stem = f"{stem}_第{row.attempt_index}次"
    return f"{stem}.html"


def resolve_row_video_paths(row: ExamResultRow) -> dict[str, str]:
    """返回传给共享结果详情页与 HTML 导出的正/侧视频路径映射。"""
    return {
        "front": str(row.front_video_path or ""),
        "side": str(row.side_video_path or ""),
    }


class ExamReviewController:
    """考官详情页查看、复核改判重算与 Excel/HTML 导出控制器。"""

    def __init__(self, host: ExamReviewHost) -> None:
        self._host = host
        self._active_row_index: int | None = None
        self._active_row_id: str | None = None
        self._detail_open = False

    @property
    def detail_open(self) -> bool:
        return self._detail_open

    def _resolve_row(
        self, row_index: int | None
    ) -> tuple[ExamScorebook, int, ExamResultRow] | None:
        book = self._host.scorebook()
        if book is None:
            return None
        rows = book.rows
        if self._active_row_id and row_index == self._active_row_index:
            for idx, row in enumerate(rows):
                if row.row_id == self._active_row_id:
                    return book, idx, row
        if row_index is not None and 0 <= row_index < len(rows):
            return book, row_index, rows[row_index]
        return None

    def open_detail(self, row_index: int) -> bool:
        """打开指定行考生的共享结果详情页。"""
        if not self._host.is_alive():
            return False
        resolved = self._resolve_row(row_index)
        if resolved is None:
            self._host.info("查看详情", "当前暂无可查看的成绩台账行。")
            return False
        book, idx, row = resolved
        if not row_has_detail(row):
            self._host.info(
                "查看详情", f"考生「{row.candidate.name}」尚未完成评分，暂无法查看详情。"
            )
            return False
        self._active_row_index = idx
        self._active_row_id = row.row_id
        self._detail_open = True
        self._render_detail(row, book)
        return True

    def _render_detail(
        self,
        row: ExamResultRow,
        book: ExamScorebook,
        *,
        select_check_id: str | None = None,
    ) -> None:
        model = build_row_report_model(row, scorebook=book)
        video_dir = Path(row.segment_dir) if row.segment_dir else None
        self._host.show_detail_page(
            model,
            video_paths=resolve_row_video_paths(row),
            video_dir=video_dir,
            on_exam_review=self.apply_review,
            on_export_html=self.export_active_html,
            on_back=self.close_detail,
            select_check_id=select_check_id,
        )

    def close_detail(self) -> None:
        """关闭详情页并切回右侧实时预览。"""
        self._detail_open = False
        self._active_row_index = None
        self._active_row_id = None
        self._host.show_preview_page()

    def apply_review(
        self,
        action: str,
        check_id: str,
        verdict_or_none: str | None,
        note: str = "",
    ) -> ExamResultRow | None:
        """执行考官复核改判、持久化 ``exam_session.json`` 与 Excel，并立即刷新详情页与成绩表。"""
        if not self._host.is_alive():
            return None
        resolved = self._resolve_row(self._active_row_index)
        if resolved is None:
            self._host.error("复核改判失败", "未找到当前正在查看的考生成绩行。")
            return None
        book, idx, row = resolved
        raw_check_id = resolve_raw_check_id(row, action, check_id)
        target_dir = self._host.run_dir() or book.run_dir
        phase = self._host.session_phase()
        if phase:
            book.session_phase = phase
        if target_dir is not None:
            if book.run_dir is None:
                book.run_dir = target_dir
            if book.path is None:
                book.path = target_dir / "成绩汇总.xlsx"
        try:
            updated = book.apply_review_override(idx, action, raw_check_id, verdict_or_none, note)
        except Exception as exc:
            err_detail = str(getattr(book, "write_error", "") or exc)
            self._report_review_failure(book, row, check_id=check_id, err_detail=err_detail)
            return None

        write_err = getattr(book, "write_error", None)
        if write_err:
            self._report_review_failure(book, row, check_id=check_id, err_detail=str(write_err))
            return None

        self._active_row_index = idx
        self._active_row_id = updated.row_id
        self._host.refresh_rows()
        self._render_detail(updated, book, select_check_id=check_id)
        score_txt = (
            "暂无法评定" if updated.combined_percent is None else f"{updated.combined_percent} 分"
        )
        self._host.set_status(f"已更新考官复核：{updated.candidate.name} 当前综合 {score_txt}")
        return updated

    def _report_review_failure(
        self,
        book: ExamScorebook,
        row: ExamResultRow,
        *,
        check_id: str,
        err_detail: str,
    ) -> None:
        self._render_detail(row, book, select_check_id=check_id)
        self._host.set_status(f"复核改判失败：{err_detail}")
        self._host.error("复核改判失败", err_detail)

    def export_excel(self) -> Path | None:
        """先询问目标路径，再由台账持锁快照导出 Excel 成绩单（不预刷写源文件）。"""
        if not self._host.is_alive():
            return None
        book = self._host.scorebook()
        if book is None:
            self._host.info("导出", "尚无本场成绩台账，无法导出。")
            return None
        initial_dir = self._host.run_dir() or book.run_dir or self._host.record_dir()
        dest = self._host.ask_export_excel("成绩汇总.xlsx", initial_dir)
        if not dest or not self._host.is_alive() or self._host.scorebook() is not book:
            return None
        try:
            written = book.export_xlsx(dest)
        except PermissionError as exc:
            reason = "目标成绩文件可能正被 Excel 占用，或目标目录无写入权限"
            msg = f"{reason}，请检查后重试。\n{exc}"
            self._host.set_status(f"导出失败：{reason}（{Path(dest).name}）")
            self._host.error("导出失败", msg)
            return None
        except Exception as exc:
            self._host.set_status(f"导出失败：{exc}")
            self._host.error("导出失败", str(exc))
            return None
        self._host.set_status(f"已导出 Excel 成绩单：{written}")
        self._host.info("导出成功", f"已导出 Excel 成绩单：\n{written}")
        return written

    def export_row_html(self, row_index: int | None) -> Path | None:
        """导出指定考生行的离线 HTML 图文报告。"""
        if not self._host.is_alive():
            return None
        resolved = self._resolve_row(row_index)
        if resolved is None:
            self._host.info("导出 HTML", "请先在成绩表中选中一名已评分考生。")
            return None
        book, _idx, row = resolved
        if not row_has_detail(row):
            self._host.info(
                "导出 HTML", f"考生「{row.candidate.name}」尚未完成评分，无法导出报告。"
            )
            return None
        initial_dir = self._host.run_dir() or book.run_dir or self._host.record_dir()
        dest = self._host.ask_export_html(default_row_html_filename(row), initial_dir)
        if not dest or not self._host.is_alive():
            return None
        try:
            out = export_row_html(row, dest, scorebook=book)
            self._host.info("导出成功", f"已导出考生 HTML 报告：\n{out}")
            return out
        except Exception as exc:
            self._host.error("导出失败", str(exc))
            return None

    def export_active_html(self) -> Path | None:
        """从详情页顶部按钮导出当前查看考生的 HTML 报告。"""
        return self.export_row_html(self._active_row_index)

    def export_batch_html(self) -> list[Path]:
        """批量导出全场已完成考生的离线 HTML 报告到指定目录。"""
        if not self._host.is_alive():
            return []
        book = self._host.scorebook()
        if book is None:
            self._host.info("批量导出", "尚无本场成绩台账，无法批量导出。")
            return []
        initial_dir = self._host.run_dir() or book.run_dir or self._host.record_dir()
        out_dir = self._host.ask_export_batch_dir(initial_dir)
        if not out_dir or not self._host.is_alive():
            return []
        errors: list[tuple[str, str]] = []
        try:
            paths = export_exam_batch_html(book, out_dir, errors=errors)
        except Exception as exc:
            self._host.error("批量导出失败", str(exc))
            return []
        if errors:
            detail = "\n".join(f"• {who}：{msg}" for who, msg in errors[:10])
            extra = f"\n（另有 {len(errors) - 10} 项未列出）" if len(errors) > 10 else ""
            self._host.error(
                "批量导出部分失败",
                f"批量导出完成：成功 {len(paths)} 份，失败 {len(errors)} 份。\n"
                f"目录：{out_dir}\n\n{detail}{extra}",
            )
            self._host.set_status(f"批量导出完成：成功 {len(paths)} / 失败 {len(errors)}")
        elif not paths:
            self._host.info("批量导出", "当前暂无可导出的已完成考生成绩。")
        else:
            self._host.info("导出成功", f"已批量导出 {len(paths)} 份考生 HTML 报告至：\n{out_dir}")
            self._host.set_status(f"已批量导出 {len(paths)} 份考生 HTML 报告")
        return paths
