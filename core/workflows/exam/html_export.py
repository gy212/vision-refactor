# -*- coding: utf-8 -*-
"""考试考生单人/批量离线 HTML 图文报告导出与完整不可变快照契约。"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from core.foundation.tasks import Cancelled, CancelToken
from core.reporting import NormalizedReportModel, build_exam_report_model, export_exam_html
from core.workflows.exam.boundary import relocate_exam_video_path
from core.workflows.exam.records import (
    ExamResultRow,
    resolve_row_scoring_summary,
    select_scoring_rows,
)

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from core.workflows.exam.scorebook import ExamScorebook


@dataclass(frozen=True)
class ExamHtmlExportItem:
    """单条待导出的 HTML 报告快照项（含预计算确定性文件名与完整深拷贝行）。"""

    row_id: str
    order: int
    student_id: str
    student_name: str
    attempt_index: int
    label: str
    filename: str
    row: ExamResultRow


@dataclass(frozen=True)
class ExamHtmlExportSnapshot:
    """HTML 导出专用完整不可变快照（与 Excel 轻量快照严格隔离）。"""

    run_id: str
    run_dir: Path | None
    exam_config: Mapping[str, Any] | None
    version: int
    items: tuple[ExamHtmlExportItem, ...]

    def subset(self, row_ids: Iterable[str]) -> ExamHtmlExportSnapshot:
        """按原确定性顺序筛选子集并复用预计算文件名，避免重试时重号后缀漂移。"""
        wanted = {str(rid) for rid in row_ids}
        return ExamHtmlExportSnapshot(
            run_id=self.run_id,
            run_dir=self.run_dir,
            exam_config=self.exam_config,
            version=self.version,
            items=tuple(item for item in self.items if item.row_id in wanted),
        )


@dataclass(frozen=True)
class ExamHtmlExportFailure:
    """批量 HTML 导出中的单人失败记录。"""

    row_id: str
    label: str
    filename: str
    target_path: Path
    error: str


@dataclass(frozen=True)
class ExamHtmlExportProgress:
    """批量 HTML 导出逐人进度事件。"""

    completed: int
    total: int
    succeeded: int
    failed: int
    current_label: str
    current_row_id: str
    last_path: Path | None = None
    last_error: str | None = None


@dataclass(frozen=True)
class ExamHtmlBatchResult:
    """批量 HTML 导出结果：含已成功路径、单人失败详情、取消状态与待续导行 ID。"""

    out_dir: Path
    run_id: str
    version: int
    total: int
    exported: tuple[Path, ...]
    failures: tuple[ExamHtmlExportFailure, ...]
    cancelled: bool = False
    remaining_row_ids: tuple[str, ...] = ()

    @property
    def failed_row_ids(self) -> tuple[str, ...]:
        """本次导出失败的考生行 ID。"""
        return tuple(item.row_id for item in self.failures)

    @property
    def pending_retry_row_ids(self) -> tuple[str, ...]:
        """所有需要重试或续导的行 ID（先失败项，后取消未完成项）。"""
        return (*self.failed_row_ids, *self.remaining_row_ids)


def _row_is_exportable_fallback(row: ExamResultRow) -> bool:
    return (
        row.status in {"completed", "superseded"}
        or row.combined_percent is not None
        or row.combined_score is not None
    )


def _row_has_html_result(row: ExamResultRow) -> bool:
    return row.exam_scoring is not None or (
        row.status == "completed"
        and (row.combined_percent is not None or row.combined_score is not None)
    )


def _row_label(row: ExamResultRow) -> str:
    return f"{row.candidate.student_id} {row.candidate.name}".strip() or row.row_id


def clone_row_for_html(row: ExamResultRow) -> ExamResultRow:
    """完整深拷贝单条考生台账行（含 ``exam_scoring`` 与 ``reviews``），与 Excel 轻量快照隔离。"""
    return replace(
        row,
        warnings=list(row.warnings),
        action_scores=dict(row.action_scores),
        exam_scoring=deepcopy(row.exam_scoring) if row.exam_scoring is not None else None,
        reviews=deepcopy(row.reviews),
    )


def _safe_filename_part(text: str, fallback: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', "_", str(text or ""))
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip(" ._")
    return cleaned or fallback


def _allocate_html_filename(row: ExamResultRow, used_names: set[str]) -> str:
    sid = _safe_filename_part(row.candidate.student_id, "student")
    name = _safe_filename_part(row.candidate.name, "candidate")
    stem = f"{int(row.candidate.order):03d}_{sid}_{name}"
    if row.attempt_index > 1:
        stem = f"{stem}_第{row.attempt_index}次"
    candidate_name = f"{stem}.html"
    suffix = 2
    while candidate_name.lower() in used_names:
        candidate_name = f"{stem}_{suffix}.html"
        suffix += 1
    used_names.add(candidate_name.lower())
    return candidate_name


def _make_export_item(row: ExamResultRow, used_names: set[str]) -> ExamHtmlExportItem:
    cloned = clone_row_for_html(row)
    return ExamHtmlExportItem(
        row_id=cloned.row_id,
        order=int(cloned.candidate.order),
        student_id=cloned.candidate.student_id,
        student_name=cloned.candidate.name,
        attempt_index=cloned.attempt_index,
        label=_row_label(cloned),
        filename=_allocate_html_filename(cloned, used_names),
        row=cloned,
    )


def build_html_export_snapshot(
    rows: Sequence[ExamResultRow],
    *,
    run_id: str = "",
    run_dir: Path | None = None,
    exam_config: Mapping[str, Any] | None = None,
    version: int = 0,
    row_id: str | None = None,
) -> ExamHtmlExportSnapshot:
    """从台账行序列构建 HTML 完整不可变快照；批量走计分行，单人按 ``row_id`` 兼容 ``superseded``。"""
    cfg_copy = deepcopy(dict(exam_config)) if isinstance(exam_config, Mapping) else None
    dir_copy = Path(run_dir) if run_dir is not None else None
    used_names: set[str] = set()
    if row_id is not None:
        target = next((row for row in rows if row.row_id == row_id), None)
        if target is None:
            raise ValueError(f"未找到指定考生记录：{row_id}")
        if target.exam_scoring is None and not _row_is_exportable_fallback(target):
            raise ValueError(f"考生「{target.candidate.name}」尚未完成评定，无法生成报告")
        items = (_make_export_item(target, used_names),)
    else:
        items = tuple(
            _make_export_item(row, used_names)
            for row in select_scoring_rows(rows)
            if _row_has_html_result(row)
        )
    return ExamHtmlExportSnapshot(
        run_id=str(run_id or ""),
        run_dir=dir_copy,
        exam_config=cfg_copy,
        version=int(version),
        items=items,
    )


def snapshot_exam_html(
    scorebook: ExamScorebook | ExamHtmlExportSnapshot | Iterable[ExamResultRow],
    *,
    row_id: str | None = None,
) -> ExamHtmlExportSnapshot:
    """从台账、既有快照或行迭代器获取 HTML 导出完整不可变快照。"""
    if isinstance(scorebook, ExamHtmlExportSnapshot):
        return scorebook if row_id is None else scorebook.subset([row_id])
    if hasattr(scorebook, "snapshot_html_export"):
        return scorebook.snapshot_html_export(row_id=row_id)  # type: ignore[union-attr]
    if row_id is not None:
        rows = (
            list(scorebook.rows)  # type: ignore[union-attr]
            if hasattr(scorebook, "rows")
            else list(scorebook)
        )
    elif hasattr(scorebook, "scoring_rows"):
        rows = list(scorebook.scoring_rows())  # type: ignore[union-attr]
    elif hasattr(scorebook, "rows"):
        rows = list(scorebook.rows)  # type: ignore[union-attr]
    else:
        rows = list(scorebook)
    return build_html_export_snapshot(
        rows,
        run_id=str(getattr(scorebook, "run_id", "") or ""),
        run_dir=getattr(scorebook, "run_dir", None),
        exam_config=getattr(scorebook, "exam_config", None),
        row_id=row_id,
    )


def _fallback_exam_scoring(row: ExamResultRow) -> dict[str, Any]:
    if not _row_is_exportable_fallback(row):
        raise ValueError(f"考生「{row.candidate.name}」尚未完成评定，无法生成报告")
    summary = resolve_row_scoring_summary(row)
    mode = summary.scoring_mode or "template_only"
    actions_payload = [
        {
            "action": name,
            "action_label": name,
            "similarity_score": score if mode != "rules_only" else None,
            "rule_score": score if mode == "rules_only" else None,
            "final_score": score,
            "total_deduction_points": 0.0,
            "violation_count": 0,
            "pass_count": 0,
            "unable_count": 0,
            "needs_review_count": 0,
            "checks": [],
        }
        for name, score in row.action_scores.items()
    ]
    out: dict[str, Any] = {
        **summary.to_row_fields(),
        "scoring_mode": mode,
        "stance": "left",
        "similarity_weight": 1.0 if mode == "template_only" else 0.0,
        "rule_weight": 1.0 if mode == "rules_only" else 0.0,
        "similarity_score": (
            summary.similarity_score
            if summary.similarity_score is not None
            else summary.combined_score
        ),
        "actions": actions_payload,
    }
    if summary.combined_score is None and mode != "rules_only":
        out["similarity_unavailable"] = True
        out["similarity_unavailable_reason"] = (
            "；".join(row.warnings)
            if row.warnings
            else "双摄未对齐或有效姿态不足，无法计算模板相似度"
        )
    return out


def _resolve_exam_run_id(scorebook: ExamScorebook | ExamHtmlExportSnapshot | None) -> str:
    if scorebook is None:
        return ""
    run_id = str(scorebook.run_id or "")
    if not run_id and scorebook.run_dir is not None:
        run_id = Path(scorebook.run_dir).name.removeprefix("exam_")
    return run_id


def build_row_report_model(
    row: ExamResultRow, *, scorebook: ExamScorebook | ExamHtmlExportSnapshot | None = None
) -> NormalizedReportModel:
    """将台账行及其 ``exam_scoring`` 结果转为共享只读考试报告模型。"""
    exam_scoring = (
        row.exam_scoring if isinstance(row.exam_scoring, Mapping) else _fallback_exam_scoring(row)
    )
    return build_exam_report_model(
        exam_scoring,
        student_id=row.candidate.student_id,
        student_name=row.candidate.name,
        student_class=row.candidate.class_name,
        exam_run_id=_resolve_exam_run_id(scorebook),
        attempt_index=row.attempt_index,
        created_at_utc=row.record_ended_at or row.record_started_at or row.called_at or "",
        exam_config=getattr(scorebook, "exam_config", None) if scorebook is not None else None,
    )


def export_row_html(
    row: ExamResultRow,
    out_path: Path | str,
    *,
    scorebook: ExamScorebook | ExamHtmlExportSnapshot | None = None,
    max_image_edge: int = 480,
    max_images: int | None = None,
    cancel_token: CancelToken | None = None,
) -> Path:
    """导出单名考生的离线 HTML 图文报告（显式传入正侧视频路径用于取帧并支持取消）。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    model = build_row_report_model(row, scorebook=scorebook)
    run_dir = getattr(scorebook, "run_dir", None) if scorebook is not None else None
    front_vp = relocate_exam_video_path(
        row.front_video_path,
        run_dir=run_dir,
        segment_dir=row.segment_dir,
        segment_id=row.segment_id,
    )
    side_vp = relocate_exam_video_path(
        row.side_video_path,
        run_dir=run_dir,
        segment_dir=row.segment_dir,
        segment_id=row.segment_id,
    )
    export_kwargs: dict[str, Any] = {
        "video_paths": {"front": front_vp, "side": side_vp},
        "max_image_edge": max_image_edge,
        "max_images": max_images,
    }
    if cancel_token is not None:
        export_kwargs["cancel_token"] = cancel_token
    return export_exam_html(model, Path(out_path), **export_kwargs)


def _emit_batch_progress(
    callback: Callable[[ExamHtmlExportProgress], None] | None,
    *,
    completed: int,
    total: int,
    succeeded: int,
    failed: int,
    item: ExamHtmlExportItem,
    last_path: Path | None = None,
    last_error: str | None = None,
) -> None:
    if callback is not None:
        callback(
            ExamHtmlExportProgress(
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                current_label=item.label,
                current_row_id=item.row_id,
                last_path=last_path,
                last_error=last_error,
            )
        )


def run_exam_batch_html_export(
    source: ExamScorebook | ExamHtmlExportSnapshot | Iterable[ExamResultRow],
    out_dir: Path | str,
    *,
    max_image_edge: int = 480,
    max_images: int | None = None,
    cancel_token: CancelToken | None = None,
    on_progress: Callable[[ExamHtmlExportProgress], None] | None = None,
    only_row_ids: Collection[str] | None = None,
) -> ExamHtmlBatchResult:
    """按冻结快照批量导出离线 HTML，支持取消无空目录、单人失败隔离、进度回调与子集重试。"""
    target_dir = Path(out_dir)
    snapshot = snapshot_exam_html(source)
    if only_row_ids is not None:
        snapshot = snapshot.subset(only_row_ids)
    items = snapshot.items
    if cancel_token is not None and cancel_token.cancelled:
        return ExamHtmlBatchResult(
            out_dir=target_dir,
            run_id=snapshot.run_id,
            version=snapshot.version,
            total=len(items),
            exported=(),
            failures=(),
            cancelled=True,
            remaining_row_ids=tuple(item.row_id for item in items),
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    failures: list[ExamHtmlExportFailure] = []
    total = len(items)
    for idx, item in enumerate(items):
        target_path = target_dir / item.filename
        try:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            written = export_row_html(
                item.row,
                target_path,
                scorebook=snapshot,
                max_image_edge=max_image_edge,
                max_images=max_images,
                cancel_token=cancel_token,
            )
        except Cancelled:
            return ExamHtmlBatchResult(
                out_dir=target_dir,
                run_id=snapshot.run_id,
                version=snapshot.version,
                total=total,
                exported=tuple(exported),
                failures=tuple(failures),
                cancelled=True,
                remaining_row_ids=tuple(rem.row_id for rem in items[idx:]),
            )
        except Exception as exc:
            _logger.warning("批量导出考生 %s HTML 失败：%s", item.label, exc, exc_info=True)
            failures.append(
                ExamHtmlExportFailure(
                    row_id=item.row_id,
                    label=item.label,
                    filename=item.filename,
                    target_path=target_path,
                    error=str(exc),
                )
            )
            _emit_batch_progress(
                on_progress,
                completed=idx + 1,
                total=total,
                succeeded=len(exported),
                failed=len(failures),
                item=item,
                last_error=str(exc),
            )
        else:
            exported.append(written)
            _emit_batch_progress(
                on_progress,
                completed=idx + 1,
                total=total,
                succeeded=len(exported),
                failed=len(failures),
                item=item,
                last_path=written,
            )
    return ExamHtmlBatchResult(
        out_dir=target_dir,
        run_id=snapshot.run_id,
        version=snapshot.version,
        total=total,
        exported=tuple(exported),
        failures=tuple(failures),
    )


def export_exam_batch_html(
    scorebook: ExamScorebook | ExamHtmlExportSnapshot | Iterable[ExamResultRow],
    out_dir: Path | str,
    *,
    max_image_edge: int = 480,
    max_images: int | None = None,
    errors: list[tuple[str, str]] | None = None,
    cancel_token: CancelToken | None = None,
    on_progress: Callable[[ExamHtmlExportProgress], None] | None = None,
    only_row_ids: Collection[str] | None = None,
) -> list[Path]:
    """为所有已计分/含规则结果的考生批量导出离线 HTML 报告，单人失败隔离继续导出其余考生。"""
    result = run_exam_batch_html_export(
        scorebook,
        out_dir,
        max_image_edge=max_image_edge,
        max_images=max_images,
        cancel_token=cancel_token,
        on_progress=on_progress,
        only_row_ids=only_row_ids,
    )
    if errors is not None:
        errors.extend((failure.label, failure.error) for failure in result.failures)
    if result.cancelled and cancel_token is not None:
        cancel_token.raise_if_cancelled()
    return list(result.exported)
