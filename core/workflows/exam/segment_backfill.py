# -*- coding: utf-8 -*-
"""录后片段结果回填映射：将 ``SegmentUpdate`` 评分与状态载荷写入 ``ExamScorebook`` 对应考生行。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from core.workflows.exam.boundary import (
    extract_action_scores,
    parse_finite_int,
    parse_unit_score,
)
from core.workflows.exam.records import ExamResultRow, build_exam_scoring_row_fields
from core.workflows.exam.scorebook import ExamScorebook

_PROCESSING_STATUSES = frozenset({"queued", "transcoding", "validating", "comparing"})


def apply_segment_update(scorebook: ExamScorebook, update: Any) -> ExamResultRow | None:
    """把一条片段更新写进台账；台账里没有该片段时返回 None。"""
    row = scorebook.get_by_segment(str(update.segment_id))
    if row is None:
        return None
    front_vp = str(
        getattr(update, "front_video_path", "") or getattr(update, "front_video", "") or ""
    )
    side_vp = str(getattr(update, "side_video_path", "") or getattr(update, "side_video", "") or "")
    if update.status == "completed":
        front_score = parse_unit_score(getattr(update, "front_score", None))
        side_score = parse_unit_score(getattr(update, "side_score", None))
        explicit_actions = extract_action_scores(
            getattr(update, "action_scores", None), score_key="score"
        )
        raw_scoring = getattr(update, "exam_scoring", None)
        if isinstance(raw_scoring, Mapping):
            scoring_dict = deepcopy(dict(raw_scoring))
            summary_fields = build_exam_scoring_row_fields(
                scoring_dict,
                existing_warnings=row.warnings,
                action_scores=explicit_actions or None,
            )
            scorebook.update_row(
                row,
                status="completed",
                front_score=front_score,
                side_score=side_score,
                front_video_path=front_vp,
                side_video_path=side_vp,
                error_code=None,
                error_message=None,
                **summary_fields,
            )
        else:
            raw_pct = getattr(update, "combined_percent", None)
            combined_pct = parse_finite_int(raw_pct, min_val=0, max_val=100)
            scorebook.update_row(
                row,
                status="completed",
                front_score=front_score,
                side_score=side_score,
                combined_percent=combined_pct,
                combined_score=None if combined_pct is None else float(combined_pct) / 100.0,
                action_scores=explicit_actions,
                front_video_path=front_vp,
                side_video_path=side_vp,
                error_code=None,
                error_message=None,
            )
    elif update.status in {"failed", "skipped", "cancelled"}:
        extra: dict[str, Any] = {}
        if front_vp:
            extra["front_video_path"] = front_vp
        if side_vp:
            extra["side_video_path"] = side_vp
        scorebook.update_row(
            row,
            status="failed" if update.status == "failed" else update.status,
            error_code=update.error_code,
            error_message=update.message,
            **extra,
        )
    elif update.status in _PROCESSING_STATUSES:
        scorebook.update_row(row, status="processing")
    return row
