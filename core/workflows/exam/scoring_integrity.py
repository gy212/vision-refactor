# -*- coding: utf-8 -*-
"""考试评分明细完整性校验与清洗：容器边界校验、空明细扣分冲突识别与损坏标记保留。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from core.workflows.exam.boundary import (
    parse_finite_float,
    parse_finite_int,
    parse_unit_score,
    safe_seq,
    safe_seq_checked,
)

_ACTION_CHECKS_FIELD_RE = re.compile(r"^exam_scoring\.actions\[(\d+)\]\.checks(?:\[\d+\])?$")


def _is_valid_seq(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, Mapping))


def _append_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _existing_corrupted_fields(raw: Any) -> list[str]:
    out: list[str] = []
    for item in safe_seq(raw):
        text = str(item or "").strip()
        if text:
            _append_unique(out, text)
    return out


def _scoring_mode_weights(
    scoring: Mapping[str, Any],
    *,
    scoring_mode: str | None = None,
    similarity_weight: float | None = None,
    rule_weight: float | None = None,
) -> tuple[str, float | None, float | None]:
    mode = str(scoring_mode if scoring_mode is not None else (scoring.get("scoring_mode") or ""))
    sim_w = (
        similarity_weight
        if similarity_weight is not None
        else parse_finite_float(
            scoring.get("effective_similarity_weight", scoring.get("similarity_weight")),
            min_val=0.0,
        )
    )
    rule_w = (
        rule_weight
        if rule_weight is not None
        else parse_finite_float(
            scoring.get("effective_rule_weight", scoring.get("rule_weight")),
            min_val=0.0,
        )
    )
    return mode, sim_w, rule_w


def has_empty_checks_score_conflict(
    act: Mapping[str, Any],
    *,
    scoring_mode: str = "",
    similarity_weight: float | None = None,
    rule_weight: float | None = None,
) -> bool:
    """判断空 ``checks`` 是否与动作已记录的违规、扣分或低于满分的规则/综合分存在冲突。"""
    if any(
        (parse_finite_int(act.get(k), min_val=0) or 0) > 0
        for k in ("violation_count", "unable_count", "needs_review_count")
    ):
        return True
    if (parse_finite_float(act.get("total_deduction_points"), min_val=0.0) or 0.0) > 1e-9:
        return True
    rule_score = parse_unit_score(act.get("rule_score"))
    if rule_score is not None and rule_score < 1.0 - 1e-9:
        return True
    final_score = parse_unit_score(act.get("final_score"))
    if scoring_mode == "rules_only" and final_score is not None and final_score < 1.0 - 1e-9:
        return True
    if scoring_mode == "hybrid" and rule_score is None and final_score is not None:
        sim_score = parse_unit_score(act.get("similarity_score"))
        if sim_score is not None and similarity_weight is not None and rule_weight is not None:
            total_w = similarity_weight + rule_weight
            if total_w > 0.0:
                return (
                    final_score < ((similarity_weight * sim_score + rule_weight) / total_w) - 1e-6
                )
        elif (
            sim_score is None
            and act.get("similarity_unavailable") is True
            and final_score < 1.0 - 1e-9
        ):
            return True
    return False


def _sanitize_action_entry(
    act: Mapping[str, Any],
    *,
    idx: int,
    label: str,
    scoring_mode: str,
    sim_w: float | None,
    rule_w: float | None,
    warnings: list[str] | None,
    fresh_corrupted: set[str],
) -> tuple[dict[str, Any], list[str]]:
    act_dict = act if isinstance(act, dict) else dict(act)
    act_corrupted = _existing_corrupted_fields(act_dict.get("corrupted_fields"))
    checks_path = f"exam_scoring.actions[{idx}].checks"
    if act_dict.get("checks_corrupted") and not act_corrupted:
        act_corrupted.append(checks_path)
    checks_empty = True
    if "checks" in act_dict and act_dict["checks"] is not None:
        raw_checks, checks_ok = safe_seq_checked(
            act_dict["checks"], field_name=f"{label} {checks_path}", warnings=warnings
        )
        if not checks_ok:
            act_dict["checks"] = []
            _append_unique(act_corrupted, checks_path)
            fresh_corrupted.add(checks_path)
        else:
            cleaned_checks: list[Any] = []
            for c_idx, chk in enumerate(raw_checks):
                if not isinstance(chk, Mapping):
                    chk_path = f"{checks_path}[{c_idx}]"
                    if warnings is not None:
                        warnings.append(f"{label} {chk_path} 格式无效，已忽略")
                    _append_unique(act_corrupted, chk_path)
                    fresh_corrupted.add(chk_path)
                    continue
                cleaned_checks.append(chk)
            act_dict["checks"] = cleaned_checks
            checks_empty = not cleaned_checks
    if checks_empty and not act_corrupted:
        if has_empty_checks_score_conflict(
            act_dict, scoring_mode=scoring_mode, similarity_weight=sim_w, rule_weight=rule_w
        ):
            _append_unique(act_corrupted, checks_path)
            fresh_corrupted.add(checks_path)
            if warnings is not None:
                warnings.append(
                    f"{label} {checks_path} 明细为空但存在已记录扣分或违规，已保留原始有效分值"
                )
    if act_corrupted:
        act_dict["checks_corrupted"] = True
        act_dict["corrupted_fields"] = act_corrupted
    return act_dict, act_corrupted


def sanitize_exam_scoring_containers(
    exam_scoring: dict[str, Any],
    *,
    label: str,
    warnings: list[str] | None = None,
    clear_invalid_scores: bool = False,
) -> None:
    """校验历史 ``exam_scoring`` 的 ``actions`` / ``checks`` 容器，记录精确告警并保留损坏标记。"""
    if clear_invalid_scores:
        if (
            "combined_score" in exam_scoring
            and parse_unit_score(exam_scoring["combined_score"]) is None
        ):
            exam_scoring["combined_score"] = None
        if (
            "combined_percent" in exam_scoring
            and parse_finite_int(exam_scoring["combined_percent"], min_val=0, max_val=100) is None
        ):
            exam_scoring["combined_percent"] = None

    corrupted_fields = _existing_corrupted_fields(exam_scoring.get("corrupted_detail_fields"))
    fresh_corrupted: set[str] = set()
    scoring_mode, sim_w, rule_w = _scoring_mode_weights(exam_scoring)
    if "actions" in exam_scoring and exam_scoring["actions"] is not None:
        raw_actions, actions_ok = safe_seq_checked(
            exam_scoring["actions"],
            field_name=f"{label} exam_scoring.actions",
            warnings=warnings,
        )
        if not actions_ok:
            exam_scoring["actions"] = []
            _append_unique(corrupted_fields, "exam_scoring.actions")
            fresh_corrupted.add("exam_scoring.actions")
        else:
            cleaned_actions: list[Any] = []
            for idx, act in enumerate(raw_actions):
                if not isinstance(act, Mapping):
                    field_path = f"exam_scoring.actions[{idx}]"
                    if warnings is not None:
                        warnings.append(f"{label} {field_path} 格式无效，已忽略")
                    _append_unique(corrupted_fields, field_path)
                    fresh_corrupted.add(field_path)
                    continue
                act_dict, act_corrupted = _sanitize_action_entry(
                    act,
                    idx=idx,
                    label=label,
                    scoring_mode=scoring_mode,
                    sim_w=sim_w,
                    rule_w=rule_w,
                    warnings=warnings,
                    fresh_corrupted=fresh_corrupted,
                )
                for fp in act_corrupted:
                    _append_unique(corrupted_fields, fp)
                cleaned_actions.append(act_dict)
            exam_scoring["actions"] = cleaned_actions

    if corrupted_fields:
        exam_scoring["corrupted_detail_fields"] = corrupted_fields
        if warnings is not None:
            for fp in corrupted_fields:
                if fp not in fresh_corrupted:
                    warnings.append(f"{label} {fp} 明细已损坏，已保留原始有效分值")


def inspect_exam_scoring_integrity(
    scoring: Mapping[str, Any],
    *,
    scoring_mode: str | None = None,
    similarity_weight: float | None = None,
    rule_weight: float | None = None,
) -> tuple[list[str], dict[int, list[str]]]:
    """检查 ``exam_scoring`` 持久化损坏标记、容器结构与空明细冲突，区分顶层与单动作损坏字段。"""
    top_corrupted: list[str] = []
    action_corrupted: dict[int, list[str]] = {}
    mode, sim_w, rule_w = _scoring_mode_weights(
        scoring,
        scoring_mode=scoring_mode,
        similarity_weight=similarity_weight,
        rule_weight=rule_weight,
    )

    raw_actions = scoring.get("actions")
    actions_list: list[Any] | None = None
    if raw_actions is not None:
        if not _is_valid_seq(raw_actions):
            _append_unique(top_corrupted, "exam_scoring.actions")
        else:
            actions_list = list(raw_actions)

    for raw_field in safe_seq(scoring.get("corrupted_detail_fields")):
        field_path = str(raw_field or "").strip()
        if not field_path:
            continue
        match = _ACTION_CHECKS_FIELD_RE.match(field_path)
        if match is not None and actions_list is not None:
            idx = int(match.group(1))
            if 0 <= idx < len(actions_list):
                _append_unique(action_corrupted.setdefault(idx, []), field_path)
                continue
        _append_unique(top_corrupted, field_path)

    if actions_list is None:
        return top_corrupted, action_corrupted

    for idx, act in enumerate(actions_list):
        if not isinstance(act, Mapping):
            _append_unique(top_corrupted, f"exam_scoring.actions[{idx}]")
            continue
        checks_path = f"exam_scoring.actions[{idx}].checks"
        persisted = [str(f or "").strip() for f in safe_seq(act.get("corrupted_fields")) if f]
        if act.get("checks_corrupted") and not persisted:
            persisted = [checks_path]
        for fp in persisted:
            _append_unique(action_corrupted.setdefault(idx, []), fp)
        raw_checks = act.get("checks")
        checks_empty = raw_checks is None
        if raw_checks is not None:
            if not _is_valid_seq(raw_checks):
                _append_unique(action_corrupted.setdefault(idx, []), checks_path)
            else:
                checks_empty = len(raw_checks) == 0
                for c_idx, chk in enumerate(raw_checks):
                    if not isinstance(chk, Mapping) or not str(chk.get("check_id") or "").strip():
                        _append_unique(
                            action_corrupted.setdefault(idx, []),
                            f"{checks_path}[{c_idx}]",
                        )
        if checks_empty and idx not in action_corrupted:
            if has_empty_checks_score_conflict(
                act, scoring_mode=mode, similarity_weight=sim_w, rule_weight=rule_w
            ):
                _append_unique(action_corrupted.setdefault(idx, []), checks_path)
    return top_corrupted, action_corrupted
