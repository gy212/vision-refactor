# -*- coding: utf-8 -*-
"""考试 HTML 后台导出的不可变状态对象、终态文案格式化与重试子集规划纯函数（零 Tk 依赖）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.workflows import (
    ExamHtmlBatchResult,
    ExamHtmlExportItem,
    ExamHtmlExportProgress,
    ExamHtmlExportSnapshot,
    ExamResultRow,
    refresh_html_export_snapshot,
)


def row_has_detail(row: ExamResultRow) -> bool:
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
    """将详情页带消歧前缀的 ``check_id`` 还原为 ``exam_scoring`` 原始检查项 ID。"""
    es = row.exam_scoring
    if not isinstance(es, Mapping):
        return check_id
    raw_ids = _action_raw_check_ids(es, action)
    if not raw_ids or check_id in raw_ids:
        return check_id
    candidate = check_id.split("::", 1)[1] if "::" in check_id else check_id
    if candidate in raw_ids:
        return candidate
    if "#" in candidate and candidate.rsplit("#", 1)[0] in raw_ids:
        return candidate.rsplit("#", 1)[0]
    return check_id


def resolve_row_video_paths(row: ExamResultRow) -> dict[str, str]:
    return {"front": str(row.front_video_path or ""), "side": str(row.side_video_path or "")}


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
class BatchExportContext:
    book: Any
    snapshot: ExamHtmlExportSnapshot
    out_dir: Path
    untouched_items: tuple[ExamHtmlExportItem, ...] = ()
    orig_filenames: tuple[str, ...] = ()
    prev_is_resume: bool = False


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
        st = (
            f"批量导出已取消：已生成 {len(res.exported)} 份，"
            f"失败 {len(res.failures)} 份，未完成 {len(res.remaining_row_ids)} 份"
        )
        return None, "", "", st
    if res.failures:
        st = f"批量导出完成：成功 {len(res.exported)} / 失败 {len(res.failures)}"
        return "error", "批量导出部分失败", format_batch_partial_error_dialog(res), st
    if not res.exported:
        return "info", "批量导出", "当前暂无可导出的已完成考生成绩。", ""
    msg = f"已批量导出 {len(res.exported)} 份考生 HTML 报告至：\n{res.out_dir}"
    return "info", "导出成功", msg, f"已批量导出 {len(res.exported)} 份考生 HTML 报告"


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


def merge_batch_retry_state(
    ctx: BatchExportContext, next_retry: BatchRetryState | None
) -> BatchRetryState | None:
    """将部分子集重试的剩余失败项与未参与本次重试的项按原文件名顺序合并保留。"""
    if not ctx.untouched_items:
        return next_retry
    order_map = {fn: idx for idx, fn in enumerate(ctx.orig_filenames)}
    combined = list(next_retry.snapshot.items) if next_retry is not None else []
    seen = {item.filename for item in combined}
    combined.extend(item for item in ctx.untouched_items if item.filename not in seen)
    combined.sort(key=lambda item: order_map.get(item.filename, len(order_map)))
    base = next_retry.snapshot if next_retry is not None else ctx.snapshot
    merged_snap = ExamHtmlExportSnapshot(
        base.run_id, base.run_dir, base.exam_config, base.version, tuple(combined)
    )
    is_resume = bool(
        (next_retry.is_resume if next_retry is not None else False) or ctx.prev_is_resume
    )
    out_dir = next_retry.out_dir if next_retry is not None else ctx.out_dir
    return BatchRetryState(ctx.book, merged_snap, out_dir, is_resume)


def prepare_batch_retry_context(
    retry: BatchRetryState, row_ids: Sequence[str] | None
) -> BatchExportContext | None:
    """解析重试子集、保留未重试项并调用 L5 刷新最新台账快照（保持原确定性文件名）。"""
    if row_ids is None:
        target_ids = tuple(item.row_id for item in retry.snapshot.items)
        untouched: tuple[ExamHtmlExportItem, ...] = ()
    else:
        wanted = {str(rid) for rid in row_ids}
        target_ids = tuple(item.row_id for item in retry.snapshot.items if item.row_id in wanted)
        untouched = tuple(item for item in retry.snapshot.items if item.row_id not in wanted)
    if not target_ids:
        return None
    refreshed = refresh_html_export_snapshot(retry.book, retry.snapshot, target_ids)
    orig_filenames = tuple(item.filename for item in retry.snapshot.items)
    return BatchExportContext(
        retry.book, refreshed, retry.out_dir, untouched, orig_filenames, retry.is_resume
    )
