# -*- coding: utf-8 -*-
"""考试复核改判重算：手动复核与历史回填共用的受损保分重算与复核目标校验。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, TypeVar

from core.evaluation import ACTIONS, recalculate_exam_scores, summarize_exam_action_scores
from core.workflows.exam.boundary import (
    parse_finite_float,
    parse_finite_int,
    parse_unit_score,
    safe_seq,
)
from core.workflows.exam.scoring_integrity import inspect_exam_scoring_integrity

_RowT = TypeVar("_RowT", bound=Any)
_PRESERVED_EXTRA_KEYS = (
    "capture",
    "diagnostics",
    "alignment",
    "evidence_catalog",
    "evidence",
    "rule_version",
    "needs_rerecord",
    "rule_config",
    "corrupted_detail_fields",
)


def _add_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _effective_sim_weight(scoring_mode: str, sim_weight: float, rule_weight: float) -> float:
    if scoring_mode == "rules_only":
        return 0.0
    if scoring_mode == "template_only":
        return 1.0
    total = sim_weight + rule_weight
    return (sim_weight / total) if total > 0.0 else 0.0


def _validated_preserved_action(
    act: Mapping[str, Any], *, scoring_mode: str, eff_sim_weight: float
) -> dict[str, Any] | None:
    sim_unavail = act.get("similarity_unavailable") is True
    raw_final = act.get("final_score")
    final_score = parse_unit_score(raw_final) if raw_final is not None else None
    if raw_final is not None and final_score is None:
        return None
    if final_score is None and not (scoring_mode == "template_only" and sim_unavail):
        return None
    raw_sim = act.get("similarity_score")
    sim_score = parse_unit_score(raw_sim) if raw_sim is not None else None
    if raw_sim is not None and sim_score is None:
        return None
    if (
        (scoring_mode == "template_only" or (scoring_mode == "hybrid" and eff_sim_weight > 0.0))
        and sim_score is None
        and not sim_unavail
    ):
        return None
    raw_rule = act.get("rule_score")
    rule_score = parse_unit_score(raw_rule) if raw_rule is not None else None
    if scoring_mode != "template_only" and rule_score is None:
        return None
    ded_pts = parse_finite_float(act.get("total_deduction_points"), min_val=0.0)
    viol_cnt = parse_finite_int(act.get("violation_count"), min_val=0)
    pass_cnt = parse_finite_int(act.get("pass_count"), min_val=0)
    unable_cnt = parse_finite_int(act.get("unable_count"), min_val=0)
    review_cnt = parse_finite_int(act.get("needs_review_count"), min_val=0)
    if None in (ded_pts, viol_cnt, pass_cnt, unable_cnt, review_cnt):
        return None
    preserved = deepcopy(dict(act))
    preserved["similarity_score"] = sim_score
    preserved["rule_score"] = rule_score
    preserved["final_score"] = None if final_score is None else float(final_score)
    preserved["total_deduction_points"] = float(ded_pts)
    preserved["violation_count"] = int(viol_cnt)
    preserved["pass_count"] = int(pass_cnt)
    preserved["unable_count"] = int(unable_cnt)
    preserved["needs_review_count"] = int(review_cnt)
    return preserved


def recalculate_exam_scoring_checked(
    old_scoring: Mapping[str, Any],
    *,
    reviews: Mapping[Any, Any] | None,
    target_actions: set[str],
    scoring_mode: str,
    similarity_weight: float,
    rule_weight: float,
    default_deduction: float,
    rule_deductions: Mapping[str, float] | None,
    stance: str,
) -> dict[str, Any]:
    """带明细完整性保护的重算入口：保留未复核受损动作的原始有效分，缺可靠依据时拒改。"""
    top_corrupted, action_corrupted = inspect_exam_scoring_integrity(
        old_scoring,
        scoring_mode=scoring_mode,
        similarity_weight=similarity_weight,
        rule_weight=rule_weight,
    )
    if top_corrupted:
        fields = "、".join(top_corrupted)
        raise ValueError(f"评分明细字段损坏（{fields}），缺少可靠重算依据，已拒绝覆盖成绩")
    actions = list(old_scoring.get("actions") or ())
    if not action_corrupted:
        return recalculate_exam_scores(
            actions,
            scoring_mode=scoring_mode,  # type: ignore[arg-type]
            similarity_weight=similarity_weight,
            rule_weight=rule_weight,
            default_deduction=default_deduction,
            rule_deductions=rule_deductions,
            reviews=reviews,
            stance=stance,
        )

    eff_sim_w = _effective_sim_weight(scoring_mode, similarity_weight, rule_weight)
    preserved_by_idx: dict[int, dict[str, Any]] = {}
    all_corrupted_fields: list[str] = []
    for idx, fields in sorted(action_corrupted.items()):
        act = actions[idx]
        act_id = str(act.get("action") or "")
        field_text = "、".join(fields)
        for fp in fields:
            _add_unique(all_corrupted_fields, fp)
        if act_id in target_actions:
            raise ValueError(
                f"动作 {act_id!r} 的评分明细字段损坏（{field_text}），缺少可靠重算依据，已拒绝覆盖成绩"
            )
        preserved = _validated_preserved_action(
            act, scoring_mode=scoring_mode, eff_sim_weight=eff_sim_w
        )
        if preserved is None:
            raise ValueError(
                f"动作 {act_id!r} 的评分明细字段损坏（{field_text}）且缺少原始有效分值，已拒绝覆盖成绩"
            )
        preserved["checks_corrupted"] = True
        preserved["corrupted_fields"] = list(fields)
        preserved_by_idx[idx] = preserved

    intact_indices = [i for i in range(len(actions)) if i not in preserved_by_idx]
    if not intact_indices:
        field_text = "、".join(all_corrupted_fields)
        raise ValueError(f"评分明细字段损坏（{field_text}），缺少可重算动作，已拒绝覆盖成绩")

    recalc_intact = recalculate_exam_scores(
        [actions[i] for i in intact_indices],
        scoring_mode=scoring_mode,  # type: ignore[arg-type]
        similarity_weight=similarity_weight,
        rule_weight=rule_weight,
        default_deduction=default_deduction,
        rule_deductions=rule_deductions,
        reviews=reviews,
        stance=stance,
    )
    recalc_by_idx = dict(zip(intact_indices, recalc_intact["actions"]))
    final_actions = [
        preserved_by_idx[i] if i in preserved_by_idx else recalc_by_idx[i]
        for i in range(len(actions))
    ]
    out = dict(recalc_intact)
    out.update(summarize_exam_action_scores(final_actions))
    out["corrupted_detail_fields"] = all_corrupted_fields
    return out


def _validate_review_override_target(
    old_scoring: Any,
    action: str,
    check_id: str,
    *,
    scoring_mode: str | None = None,
    similarity_weight: float | None = None,
    rule_weight: float | None = None,
) -> Mapping[str, Any]:
    if not isinstance(old_scoring, Mapping):
        raise ValueError("该考生行尚无考试规则评分明细，无法复核改判")
    top_corrupted, action_corrupted = inspect_exam_scoring_integrity(
        old_scoring,
        scoring_mode=scoring_mode,
        similarity_weight=similarity_weight,
        rule_weight=rule_weight,
    )
    if top_corrupted:
        fields = "、".join(top_corrupted)
        raise ValueError(f"评分明细字段损坏（{fields}），缺少可靠重算依据，已拒绝覆盖成绩")
    if not old_scoring.get("actions"):
        raise ValueError("该考生行尚无考试规则评分明细，无法复核改判")
    actions = list(old_scoring["actions"])
    for idx, fields in sorted(action_corrupted.items()):
        if str(actions[idx].get("action") or "") == action:
            field_text = "、".join(fields)
            raise ValueError(
                f"动作 {action!r} 的评分明细字段损坏（{field_text}），缺少可靠重算依据，已拒绝覆盖成绩"
            )
    matching_actions = [act for act in actions if str(act.get("action") or "") == action]
    if not matching_actions:
        raise ValueError(f"未找到动作：{action!r}")
    if not any(
        str(chk.get("check_id") or "") == check_id
        for act in matching_actions
        for chk in (act.get("checks") or ())
    ):
        raise ValueError(f"动作 {action!r} 中未找到检查项：{check_id!r}")
    return old_scoring


def _write_back_reviewed_row(
    row: _RowT,
    reviews_copy: dict[str, dict[str, dict[str, Any]]],
    updated_scoring: dict[str, Any],
) -> _RowT:
    use_id_keys = any(
        str(act.get("action") or "") in row.action_scores
        and str(act.get("action_label") or "") not in row.action_scores
        for act in updated_scoring["actions"]
    )
    action_scores: dict[str, float] = {}
    for act in updated_scoring["actions"]:
        act_id = str(act.get("action") or "")
        key = act_id if use_id_keys else str(act.get("action_label") or ACTIONS.get(act_id, act_id))
        if act.get("final_score") is not None:
            action_scores[key] = float(act["final_score"])

    raw_c = updated_scoring["combined_score"]
    raw_p = updated_scoring["combined_percent"]
    row.reviews = reviews_copy
    row.exam_scoring = updated_scoring
    row.scoring_mode = str(updated_scoring["scoring_mode"])
    row.similarity_score = updated_scoring["similarity_score"]
    row.rule_score = updated_scoring["rule_score"]
    row.combined_score = None if raw_c is None else float(raw_c)
    row.combined_percent = None if raw_p is None else int(raw_p)
    row.violation_count = int(updated_scoring["violation_count"])
    row.pass_count = int(updated_scoring["pass_count"])
    row.unable_count = int(updated_scoring["unable_count"])
    row.needs_review_count = int(updated_scoring["needs_review_count"])
    row.total_deduction_points = float(updated_scoring["total_deduction_points"])
    row.action_scores = action_scores
    return row


def apply_row_review_override(
    row: _RowT,
    action: str,
    check_id: str,
    verdict: str | None,
    note: str = "",
    *,
    exam_config: Mapping[str, Any] | None = None,
) -> _RowT:
    """应用或撤销考官复核改判，经完整性校验后调用 ``recalculate_exam_scores``（SSOT）回写行字段。"""
    cfg = exam_config or {}
    raw_scoring = row.exam_scoring if isinstance(row.exam_scoring, Mapping) else {}

    def _cfg_num(key: str, default: float) -> float:
        val = parse_finite_float(raw_scoring.get(key))
        if val is None:
            val = parse_finite_float(cfg.get(key))
        return default if val is None else val

    scoring_mode = str(raw_scoring.get("scoring_mode") or cfg.get("scoring_mode") or "hybrid")
    sim_w = _cfg_num("similarity_weight", 0.4)
    rule_w = _cfg_num("rule_weight", 0.6)
    old_scoring = _validate_review_override_target(
        row.exam_scoring,
        action,
        check_id,
        scoring_mode=scoring_mode,
        similarity_weight=sim_w,
        rule_weight=rule_w,
    )

    reviews_copy = deepcopy(row.reviews)
    recalc_reviews = deepcopy(row.reviews)
    if verdict is None:
        if action in reviews_copy:
            reviews_copy[action].pop(check_id, None)
            if not reviews_copy[action]:
                reviews_copy.pop(action, None)
        recalc_reviews.setdefault(action, {})[check_id] = None  # type: ignore[assignment]
    else:
        entry = {"verdict": str(verdict), "note": str(note or "")}
        reviews_copy.setdefault(action, {})[check_id] = entry
        recalc_reviews.setdefault(action, {})[check_id] = dict(entry)

    rule_deductions = (
        old_scoring["rule_deductions"]
        if "rule_deductions" in old_scoring and old_scoring["rule_deductions"] is not None
        else cfg.get("rule_deductions")
    )
    updated_scoring = recalculate_exam_scoring_checked(
        old_scoring,
        reviews=recalc_reviews,
        target_actions={action},
        scoring_mode=scoring_mode,
        similarity_weight=sim_w,
        rule_weight=rule_w,
        default_deduction=_cfg_num("default_deduction", 5.0),
        rule_deductions=rule_deductions,
        stance=str(old_scoring.get("stance") or cfg.get("stance") or "left"),
    )
    for extra_key in _PRESERVED_EXTRA_KEYS:
        if extra_key in old_scoring and extra_key not in updated_scoring:
            updated_scoring[extra_key] = deepcopy(old_scoring[extra_key])
    return _write_back_reviewed_row(row, reviews_copy, updated_scoring)


def _missing_review_targets(
    actions: Sequence[Any], reviews: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    missing: list[str] = []
    for act_id, check_map in reviews.items():
        if not isinstance(check_map, Mapping):
            continue
        matched = [
            act
            for act in actions
            if isinstance(act, Mapping) and str(act.get("action") or "") == str(act_id)
        ]
        for cid in check_map:
            if not any(
                isinstance(chk, Mapping) and str(chk.get("check_id") or "") == str(cid)
                for act in matched
                for chk in safe_seq(act.get("checks"))
            ):
                _add_unique(missing, f"{act_id}.{cid}")
    return missing


def reapply_saved_row_reviews(
    row: Any,
    scoring_dict: dict[str, Any],
    *,
    label: str = "",
    warnings: list[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """历史回填时应用已保存复核；返回 ``(scoring_dict, applied_ok)``，失败时记录精确告警。"""
    if not row.reviews:
        return scoring_dict, True
    sim_w = parse_finite_float(scoring_dict.get("similarity_weight"), min_val=0.0)
    rule_w = parse_finite_float(scoring_dict.get("rule_weight"), min_val=0.0)
    def_ded = parse_finite_float(scoring_dict.get("default_deduction"), min_val=0.0, max_val=100.0)
    scoring_mode = str(scoring_dict.get("scoring_mode") or "hybrid")
    resolved_sim_w = 0.4 if sim_w is None else sim_w
    resolved_rule_w = 0.6 if rule_w is None else rule_w
    try:
        top_corrupted, _ = inspect_exam_scoring_integrity(
            scoring_dict,
            scoring_mode=scoring_mode,
            similarity_weight=resolved_sim_w,
            rule_weight=resolved_rule_w,
        )
        if not top_corrupted and not safe_seq(scoring_dict.get("actions")):
            raise ValueError(
                "评分明细字段缺失（exam_scoring.actions），无法应用已保存复核，已拒绝覆盖成绩"
            )
        updated = recalculate_exam_scoring_checked(
            scoring_dict,
            reviews=row.reviews,
            target_actions={str(k) for k in row.reviews},
            scoring_mode=scoring_mode,
            similarity_weight=resolved_sim_w,
            rule_weight=resolved_rule_w,
            default_deduction=5.0 if def_ded is None else def_ded,
            rule_deductions=scoring_dict.get("rule_deductions"),
            stance=str(scoring_dict.get("stance") or "left"),
        )
        missing_targets = _missing_review_targets(updated.get("actions") or (), row.reviews)
        if missing_targets:
            target_text = "、".join(missing_targets)
            raise ValueError(
                f"评分明细缺少已复核检查项（{target_text}），缺少可靠重算依据，已拒绝覆盖成绩"
            )
    except (ValueError, TypeError) as exc:
        msg = f"{label} {exc}".strip()
        if warnings is not None:
            _add_unique(warnings, msg)
        _add_unique(row.warnings, msg)
        return scoring_dict, False
    for key, val in scoring_dict.items():
        if key not in updated:
            updated[key] = deepcopy(val)
    return updated, True
