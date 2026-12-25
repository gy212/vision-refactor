# -*- coding: utf-8 -*-
"""考试离线 HTML 图文报告公开入口：``render_exam_html`` 渲染与 ``export_exam_html`` 原子导出。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.evaluation import ExamScoringConfig
from core.foundation.atomic_io import (
    DEFAULT_EXPORT_TARGET_GUARD,
    ExportTargetGuard,
    atomic_write_text,
    normalize_path_key,
)
from core.foundation.tasks import CancelToken
from core.reporting.exam_model import build_exam_report_model
from core.reporting.html.renderer import DEFAULT_MAX_IMAGE_EDGE, render_model_html
from core.reporting.practice_types import NormalizedReportModel


def render_exam_html(
    source: NormalizedReportModel | Mapping[str, Any],
    *,
    video_paths: Mapping[str, Path | str] | None = None,
    history_root: Path | None = None,
    student_id: str = "",
    student_name: str = "",
    student_class: str = "",
    exam_run_id: str = "",
    attempt_index: int = 1,
    created_at_utc: str = "",
    rule_version: str = "",
    backend_description: str = "",
    exam_config: Mapping[str, Any] | ExamScoringConfig | None = None,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    max_images: int | None = None,
    generated_at: datetime | str | None = None,
    cancel_token: CancelToken | None = None,
) -> str:
    """将考试报告模型或 ``exam_scoring`` 结果渲染为离线自包含单文件 HTML。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    if isinstance(source, NormalizedReportModel):
        model = source
        use_attached_views = False
    elif isinstance(source, Mapping):
        model = build_exam_report_model(
            source,
            student_id=student_id,
            student_name=student_name,
            student_class=student_class,
            exam_run_id=exam_run_id,
            attempt_index=attempt_index,
            created_at_utc=created_at_utc,
            rule_version=rule_version,
            backend_description=backend_description,
            exam_config=exam_config,
        )
        use_attached_views = True
    else:
        raise TypeError("source 必须是 NormalizedReportModel 或 exam_scoring Mapping")
    return render_model_html(
        model,
        history_root=history_root,
        video_paths=video_paths,
        max_image_edge=max_image_edge,
        max_images=max_images,
        generated_at=generated_at,
        use_attached_views=use_attached_views,
        cancel_token=cancel_token,
    )


def export_exam_html(
    source: NormalizedReportModel | Mapping[str, Any],
    destination: Path | str,
    *,
    video_paths: Mapping[str, Path | str] | None = None,
    history_root: Path | None = None,
    student_id: str = "",
    student_name: str = "",
    student_class: str = "",
    exam_run_id: str = "",
    attempt_index: int = 1,
    created_at_utc: str = "",
    rule_version: str = "",
    backend_description: str = "",
    exam_config: Mapping[str, Any] | ExamScoringConfig | None = None,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    max_images: int | None = None,
    generated_at: datetime | str | None = None,
    cancel_token: CancelToken | None = None,
    target_guard: ExportTargetGuard | None = None,
    parent_lease: int | None = None,
) -> Path:
    """将考试 HTML 图文报告原子导出到本地 ``.html`` / ``.htm`` 文件。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    dest = Path(destination)
    if dest.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("请选择 .html 图文报告文件")
    dest_key = normalize_path_key(dest)
    for raw_vid in (video_paths or {}).values():
        if raw_vid and isinstance(raw_vid, (str, Path)) and normalize_path_key(raw_vid) == dest_key:
            raise ValueError("导出路径不能覆盖原视频文件")
    guard = target_guard if target_guard is not None else DEFAULT_EXPORT_TARGET_GUARD
    lease_id = guard.try_acquire(dest, is_dir=False, parent_lease=parent_lease)
    if lease_id is None:
        raise ValueError("该目标文件正在导出中，请稍候或选择其他路径")
    try:
        effective_generated_at = (
            datetime.now(timezone.utc) if generated_at is None else generated_at
        )
        html_text = render_exam_html(
            source,
            video_paths=video_paths,
            history_root=history_root,
            student_id=student_id,
            student_name=student_name,
            student_class=student_class,
            exam_run_id=exam_run_id,
            attempt_index=attempt_index,
            created_at_utc=created_at_utc,
            rule_version=rule_version,
            backend_description=backend_description,
            exam_config=exam_config,
            max_image_edge=max_image_edge,
            max_images=max_images,
            generated_at=effective_generated_at,
            cancel_token=cancel_token,
        )
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(dest, html_text, encoding="utf-8")
        return dest
    finally:
        guard.release(lease_id)
