# -*- coding: utf-8 -*-
"""考试考生单人/批量离线 HTML 图文报告导出：供 ``export.py`` 统一对外编排复用。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from core.evaluation import unit_score_to_percent
from core.reporting import NormalizedReportModel, build_exam_report_model, export_exam_html
from core.workflows.exam.boundary import relocate_exam_video_path
from core.workflows.exam.records import ExamResultRow

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from core.workflows.exam.scorebook import ExamScorebook


def _fallback_exam_scoring(row: ExamResultRow) -> dict[str, Any]:
    if (
        row.status not in {"completed", "superseded"}
        and row.combined_percent is None
        and row.combined_score is None
    ):
        raise ValueError(f"考生「{row.candidate.name}」尚未完成评定，无法生成报告")
    if row.combined_score is not None:
        combined: float | None = float(row.combined_score)
    elif row.combined_percent is not None:
        combined = float(row.combined_percent) / 100.0
    else:
        combined = None
    if row.combined_percent is not None:
        combined_pct: int | None = int(row.combined_percent)
    elif combined is not None:
        combined_pct = unit_score_to_percent(combined)
    else:
        combined_pct = None
    mode = row.scoring_mode or "template_only"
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
        "scoring_mode": mode,
        "stance": "left",
        "similarity_weight": 1.0 if mode == "template_only" else 0.0,
        "rule_weight": 1.0 if mode == "rules_only" else 0.0,
        "similarity_score": row.similarity_score if row.similarity_score is not None else combined,
        "rule_score": row.rule_score,
        "combined_score": combined,
        "combined_percent": combined_pct,
        "violation_count": int(row.violation_count),
        "pass_count": int(row.pass_count),
        "unable_count": int(row.unable_count),
        "needs_review_count": int(row.needs_review_count),
        "total_deduction_points": float(row.total_deduction_points),
        "actions": actions_payload,
    }
    if combined is None and mode != "rules_only":
        out["similarity_unavailable"] = True
        out["similarity_unavailable_reason"] = (
            "；".join(row.warnings)
            if row.warnings
            else "双摄未对齐或有效姿态不足，无法计算模板相似度"
        )
    return out


def _resolve_exam_run_id(scorebook: ExamScorebook | None) -> str:
    if scorebook is None:
        return ""
    run_id = str(scorebook.run_id or "")
    if not run_id and scorebook.run_dir is not None:
        run_id = Path(scorebook.run_dir).name.removeprefix("exam_")
    return run_id


def build_row_report_model(
    row: ExamResultRow, *, scorebook: ExamScorebook | None = None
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
    scorebook: ExamScorebook | None = None,
    max_image_edge: int = 480,
    max_images: int | None = None,
) -> Path:
    """导出单名考生的离线 HTML 图文报告（显式传入正侧视频路径用于取帧）。"""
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
    return export_exam_html(
        model,
        Path(out_path),
        video_paths={"front": front_vp, "side": side_vp},
        max_image_edge=max_image_edge,
        max_images=max_images,
    )


def _safe_filename_part(text: str, fallback: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', "_", str(text or ""))
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip(" ._")
    return cleaned or fallback


def export_exam_batch_html(
    scorebook: ExamScorebook | Iterable[ExamResultRow],
    out_dir: Path | str,
    *,
    max_image_edge: int = 480,
    max_images: int | None = None,
    errors: list[tuple[str, str]] | None = None,
) -> list[Path]:
    """为所有已计分/含规则结果的考生批量导出离线 HTML 报告，单人失败隔离继续导出其余考生。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(scorebook, "scoring_rows"):
        candidates = scorebook.scoring_rows()  # type: ignore[union-attr]
        book_arg: ExamScorebook | None = scorebook  # type: ignore[assignment]
    elif hasattr(scorebook, "rows"):
        candidates = list(scorebook.rows)  # type: ignore[union-attr]
        book_arg = scorebook  # type: ignore[assignment]
    else:
        candidates = list(scorebook)
        book_arg = None

    exported: list[Path] = []
    used_names: set[str] = set()
    for row in candidates:
        has_result = row.exam_scoring is not None or (
            row.status == "completed"
            and (row.combined_percent is not None or row.combined_score is not None)
        )
        if not has_result:
            continue
        try:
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
            exported.append(
                export_row_html(
                    row,
                    target_dir / candidate_name,
                    scorebook=book_arg,
                    max_image_edge=max_image_edge,
                    max_images=max_images,
                )
            )
        except (ValueError, TypeError, OSError) as exc:
            label = f"{row.candidate.student_id} {row.candidate.name}".strip() or row.row_id
            _logger.warning("批量导出考生 %s HTML 失败：%s", label, exc, exc_info=True)
            if errors is not None:
                errors.append((label, str(exc)))
    return exported
