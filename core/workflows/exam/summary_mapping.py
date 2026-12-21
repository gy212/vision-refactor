# -*- coding: utf-8 -*-
"""考试结果摘要公共字段映射（SSOT）：统一标量字段表、边界解析、动作子分提取与行写回。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from core.evaluation import ACTIONS, unit_score_to_percent
from core.workflows.exam.boundary import (
    collect_similarity_warnings,
    extract_action_scores,
    parse_exam_score_pair,
    parse_finite_float,
    parse_finite_int,
    parse_unit_score,
    safe_seq,
)

if TYPE_CHECKING:
    from core.workflows.exam.records import ExamResultRow

COMBINED_SCORE_FIELDS: tuple[str, ...] = ("combined_score", "combined_percent")
RULE_SUMMARY_SCALAR_FIELDS: tuple[str, ...] = (
    "scoring_mode",
    "similarity_score",
    "rule_score",
    "violation_count",
    "pass_count",
    "unable_count",
    "needs_review_count",
    "total_deduction_points",
)
EXAM_SUMMARY_SCALAR_FIELDS: tuple[str, ...] = (*COMBINED_SCORE_FIELDS, *RULE_SUMMARY_SCALAR_FIELDS)
_SUMMARY_COUNT_FIELDS = ("violation_count", "pass_count", "unable_count", "needs_review_count")


@dataclass(frozen=True)
class ExamScoringSummary:
    """考试结果摘要的 10 个公共标量字段值对象。"""

    combined_score: float | None = None
    combined_percent: int | None = None
    scoring_mode: str = ""
    similarity_score: float | None = None
    rule_score: float | None = None
    violation_count: int = 0
    pass_count: int = 0
    unable_count: int = 0
    needs_review_count: int = 0
    total_deduction_points: float = 0.0

    def to_rule_summary_fields(self) -> dict[str, Any]:
        """按 ``RULE_SUMMARY_SCALAR_FIELDS`` 顺序返回 8 个规则摘要键字典。"""
        return {
            "scoring_mode": self.scoring_mode,
            "similarity_score": self.similarity_score,
            "rule_score": self.rule_score,
            "violation_count": int(self.violation_count),
            "pass_count": int(self.pass_count),
            "unable_count": int(self.unable_count),
            "needs_review_count": int(self.needs_review_count),
            "total_deduction_points": float(self.total_deduction_points),
        }

    def to_row_fields(self) -> dict[str, Any]:
        """返回含综合分与规则摘要的全部 10 个公共字段字典，可直接解包写入行对象。"""
        base = {"combined_score": self.combined_score, "combined_percent": self.combined_percent}
        return {**base, **self.to_rule_summary_fields()}


def _parse_scoring_mode(value: Any) -> str:
    return "" if value is None or isinstance(value, bool) else str(value).strip()


def _raw_row_summary_fields(row: ExamResultRow) -> dict[str, Any]:
    return {
        "combined_score": row.combined_score,
        "combined_percent": row.combined_percent,
        "scoring_mode": row.scoring_mode,
        "similarity_score": row.similarity_score,
        "rule_score": row.rule_score,
        "violation_count": row.violation_count,
        "pass_count": row.pass_count,
        "unable_count": row.unable_count,
        "needs_review_count": row.needs_review_count,
        "total_deduction_points": row.total_deduction_points,
    }


def resolve_row_combined_percent(row: ExamResultRow) -> int | None:
    """返回考生行百分制综合分；缺有效 ``combined_percent`` 但有有效 ``combined_score`` 时补齐。"""
    pct = parse_finite_int(row.combined_percent, min_val=0, max_val=100)
    if pct is not None:
        return pct
    comb = parse_unit_score(row.combined_score)
    return unit_score_to_percent(comb) if comb is not None else None


def extract_exam_summary_scalars(
    primary: Mapping[str, Any],
    *,
    fallback: Mapping[str, Any] | None = None,
    score_label: str = "",
    warnings: list[str] | None = None,
    derive_combined_pair: bool = True,
) -> ExamScoringSummary:
    """按统一域边界从主/备映射中提取 10 个考试摘要标量字段。"""
    fb = fallback if isinstance(fallback, Mapping) else None
    mode = _parse_scoring_mode(primary.get("scoring_mode")) or (
        _parse_scoring_mode(fb.get("scoring_mode")) if fb else ""
    )
    raw_comb = primary.get("combined_score")
    raw_comb = fb.get("combined_score") if raw_comb is None and fb else raw_comb
    raw_pct = primary.get("combined_percent")
    raw_pct = fb.get("combined_percent") if raw_pct is None and fb else raw_pct
    if score_label:
        comb, pct = parse_exam_score_pair(raw_comb, raw_pct, label=score_label, warnings=warnings)
    else:
        comb = parse_unit_score(raw_comb)
        pct = parse_finite_int(raw_pct, min_val=0, max_val=100)
    if derive_combined_pair:
        if pct is None and comb is not None:
            pct = unit_score_to_percent(comb)
        elif comb is None and raw_comb is None and pct is not None:
            comb = float(pct) / 100.0

    def _pick(key: str) -> Any:
        if key in primary:
            return primary[key]
        return fb.get(key) if fb else None

    counts = {k: parse_finite_int(_pick(k), min_val=0) or 0 for k in _SUMMARY_COUNT_FIELDS}
    ded = parse_finite_float(_pick("total_deduction_points"), min_val=0.0)
    return ExamScoringSummary(
        combined_score=comb,
        combined_percent=pct,
        scoring_mode=mode,
        similarity_score=parse_unit_score(_pick("similarity_score")),
        rule_score=parse_unit_score(_pick("rule_score")),
        **counts,
        total_deduction_points=0.0 if ded is None else ded,
    )


def extract_exam_scoring_action_scores(
    scoring_dict: Mapping[str, Any],
    *,
    use_action_id_keys: bool = False,
) -> dict[str, float]:
    """从 ``exam_scoring.actions`` 提取动作子分映射，默认按动作中文标签键输出。"""
    raw_actions = scoring_dict.get("actions")
    if not use_action_id_keys:
        return extract_action_scores(raw_actions, action_labels=ACTIONS, score_key="final_score")
    out: dict[str, float] = {}
    for act in safe_seq(raw_actions):
        if isinstance(act, Mapping):
            act_id = str(act.get("action") or "").strip()
            score_val = parse_unit_score(act.get("final_score"))
            if act_id and score_val is not None:
                out[act_id] = score_val
    return out


def build_exam_scoring_row_fields(
    scoring_dict: Mapping[str, Any],
    *,
    existing_warnings: Iterable[str] = (),
    action_scores: Mapping[str, float] | None = None,
    use_action_id_keys: bool = False,
) -> dict[str, Any]:
    """构造可直接解包写入 ``ExamResultRow`` 或台账更新的公共摘要字段字典（不修改入参）。"""
    resolved_actions = (
        dict(action_scores)
        if action_scores is not None
        else extract_exam_scoring_action_scores(scoring_dict, use_action_id_keys=use_action_id_keys)
    )
    return {
        **extract_exam_summary_scalars(scoring_dict).to_row_fields(),
        "action_scores": resolved_actions,
        "exam_scoring": scoring_dict,
        "warnings": collect_similarity_warnings(scoring_dict, existing_warnings),
    }


def apply_exam_scoring_summary(
    row: ExamResultRow,
    scoring_dict: dict[str, Any],
    *,
    action_scores: Mapping[str, float] | None = None,
    use_action_id_keys: bool = False,
) -> dict[str, Any]:
    """将 ``exam_scoring`` 的公共摘要字段写回 ``row`` 并返回写入的字段字典。"""
    fields = build_exam_scoring_row_fields(
        scoring_dict,
        existing_warnings=row.warnings,
        action_scores=action_scores,
        use_action_id_keys=use_action_id_keys,
    )
    for key, value in fields.items():
        setattr(row, key, value)
    return fields


def row_scoring_summary(row: ExamResultRow) -> ExamScoringSummary:
    """纯内存读取 ``row`` 的 10 个公共摘要标量属性（零拷贝、零 I/O）。"""
    return ExamScoringSummary(
        combined_score=row.combined_score,
        combined_percent=row.combined_percent,
        scoring_mode=row.scoring_mode,
        similarity_score=row.similarity_score,
        rule_score=row.rule_score,
        violation_count=int(row.violation_count),
        pass_count=int(row.pass_count),
        unable_count=int(row.unable_count),
        needs_review_count=int(row.needs_review_count),
        total_deduction_points=float(row.total_deduction_points),
    )


def resolve_row_scoring_summary(row: ExamResultRow) -> ExamScoringSummary:
    """结合行级字段与 ``exam_scoring`` 解析导出用摘要，统一走边界解析且不改写行对象。"""
    row_fields = _raw_row_summary_fields(row)
    es = row.exam_scoring
    if not isinstance(es, Mapping):
        return extract_exam_summary_scalars(row_fields, derive_combined_pair=True)
    raw_counts = (*_SUMMARY_COUNT_FIELDS, "total_deduction_points")
    primary: dict[str, Any] = {
        "combined_score": row_fields["combined_score"],
        "combined_percent": row_fields["combined_percent"],
        "scoring_mode": _parse_scoring_mode(row_fields["scoring_mode"]) or es.get("scoring_mode"),
        "similarity_score": (
            row_fields["similarity_score"]
            if row_fields["similarity_score"] is not None
            else es.get("similarity_score")
        ),
        "rule_score": (
            row_fields["rule_score"]
            if row_fields["rule_score"] is not None
            else es.get("rule_score")
        ),
        **{k: es[k] if k in es else row_fields[k] for k in raw_counts},
    }
    return extract_exam_summary_scalars(primary, derive_combined_pair=True)
