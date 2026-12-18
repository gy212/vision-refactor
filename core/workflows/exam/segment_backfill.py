# -*- coding: utf-8 -*-
"""录后片段结果回填映射：将 ``SegmentUpdate`` 评分与状态载荷写入 ``ExamScorebook`` 对应考生行。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from core.evaluation import unit_score_to_percent
from core.workflows.exam.boundary import collect_similarity_warnings
from core.workflows.exam.records import ExamResultRow
from core.workflows.exam.scorebook import ExamScorebook

_PROCESSING_STATUSES = frozenset({"queued", "transcoding", "validating", "comparing"})


def _action_scores_from_update(
    update: Any, scoring_dict: Mapping[str, Any] | None
) -> dict[str, float]:
    action_scores = {
        str(d.get("name")): float(d["score"])
        for d in getattr(update, "action_scores", ()) or ()
        if d.get("name") and d.get("score") is not None
    }
    if not action_scores and scoring_dict is not None:
        for act in scoring_dict.get("actions") or ():
            if not isinstance(act, Mapping):
                continue
            key = str(act.get("action_label") or act.get("action") or "")
            if key and act.get("final_score") is not None:
                action_scores[key] = float(act["final_score"])
    return action_scores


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
        front_score = (
            float(update.front_score) if getattr(update, "front_score", None) is not None else None
        )
        side_score = (
            float(update.side_score) if getattr(update, "side_score", None) is not None else None
        )
        raw_scoring = getattr(update, "exam_scoring", None)
        if isinstance(raw_scoring, Mapping):
            scoring_dict = deepcopy(dict(raw_scoring))
            raw_c_score = scoring_dict.get("combined_score")
            combined_score = None if raw_c_score is None else float(raw_c_score)
            raw_pct = scoring_dict.get("combined_percent")
            if raw_pct is not None:
                combined_percent: int | None = int(raw_pct)
            elif combined_score is not None:
                combined_percent = unit_score_to_percent(combined_score)
            else:
                combined_percent = None
            extra_warnings = collect_similarity_warnings(scoring_dict, row.warnings)
            scorebook.update_row(
                row,
                status="completed",
                front_score=front_score,
                side_score=side_score,
                combined_score=combined_score,
                combined_percent=combined_percent,
                action_scores=_action_scores_from_update(update, scoring_dict),
                scoring_mode=str(scoring_dict.get("scoring_mode") or ""),
                similarity_score=(
                    float(scoring_dict["similarity_score"])
                    if scoring_dict.get("similarity_score") is not None
                    else None
                ),
                rule_score=(
                    float(scoring_dict["rule_score"])
                    if scoring_dict.get("rule_score") is not None
                    else None
                ),
                violation_count=int(scoring_dict.get("violation_count") or 0),
                pass_count=int(scoring_dict.get("pass_count") or 0),
                unable_count=int(scoring_dict.get("unable_count") or 0),
                needs_review_count=int(scoring_dict.get("needs_review_count") or 0),
                total_deduction_points=float(scoring_dict.get("total_deduction_points") or 0.0),
                exam_scoring=scoring_dict,
                warnings=extra_warnings,
                front_video_path=front_vp,
                side_video_path=side_vp,
                error_code=None,
                error_message=None,
            )
        else:
            raw_pct = getattr(update, "combined_percent", None)
            combined_pct = None if raw_pct is None else int(raw_pct)
            scorebook.update_row(
                row,
                status="completed",
                front_score=front_score,
                side_score=side_score,
                combined_percent=combined_pct,
                combined_score=None if combined_pct is None else float(combined_pct) / 100.0,
                action_scores=_action_scores_from_update(update, None),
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
