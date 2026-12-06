"""合并同一动作里反复出现的同类护手及过程姿态提醒与按原因聚合，同时保留原始检查项。"""

from __future__ import annotations

from dataclasses import replace

from core.media.segment_layout import VIEW_LABELS
from core.reporting.measurement_display import (
    build_check_measurement_view,
    format_check_detail_text,
)
from core.reporting.practice_types import REVIEW_LABELS, GroupedReason, NormalizedCheck

_ATTACK_SEGMENTS = frozenset(
    {
        "front_straight",
        "rear_straight",
        "front_hook",
        "rear_hook",
        "front_low_kick",
        "rear_low_kick",
    }
)
_KICK_SEGMENTS = frozenset({"front_low_kick", "rear_low_kick"})
_GROUPED_ATTACK_CODES = frozenset(
    {
        "guard_back",
        "guard_shoulder",
        "guard_elbow",
        "guard_jaw",
        "head_down",
        "hip_turn",
        "trunk_lean_sagittal",
        "stance_knee",
    }
)
_GROUPED_KICK_CODES = frozenset({"body_lean"})


def group_checks_by_reason(checks: list[NormalizedCheck]) -> list[GroupedReason]:
    """Group checks sharing identical reason within the same phase/view into collapsible clusters."""
    groups_dict: dict[tuple[str, str], list[NormalizedCheck]] = {}
    for c in checks:
        key_reason = (c.reason or "未知原因").strip()
        key_phase = c.phase_label or c.phase
        groups_dict.setdefault((key_reason, key_phase), []).append(c)

    grouped_list: list[GroupedReason] = []
    for (reason_text, phase_text), item_list in groups_dict.items():
        views = set()
        for item in item_list:
            for ref in item.evidence_refs:
                if ":" in ref:
                    views.add(ref.split(":", 1)[0])
        if len(views) > 1:
            view_label = "正面/侧面"
        elif views:
            view_label = VIEW_LABELS.get(next(iter(views)), "双视角")
        else:
            view_label = "全部"
        grouped_list.append(
            GroupedReason(
                reason=reason_text,
                phase=phase_text,
                view=view_label,
                count=len(item_list),
                checks=item_list,
            )
        )

    grouped_list.sort(key=lambda g: -g.count)
    return grouped_list


def _merged_review(group: list[NormalizedCheck]) -> tuple[str, str]:
    reviews = {c.review for c in group}
    if len(reviews) == 1:
        sole = next(iter(reviews))
        if sole in {"confirmed", "adjudicated_violation"}:
            return sole, REVIEW_LABELS[sole]
    return "pending", ""


def group_action_issues(checks: list[NormalizedCheck], action: str) -> list[NormalizedCheck]:
    """按动作段合并过程与发力端的公共护手、公共姿态或低鞭腿同类提醒，不改变逐项判断和计数。"""
    del action
    groups: dict[tuple[str, ...], list[NormalizedCheck]] = {}
    for check in checks:
        key: tuple[str, ...] = (check.id,)
        is_issue = (
            check.status in {"candidate", "violation"}
            and check.review != "revoked"
            and check.phase in {"motion", "finish"}
        )
        if is_issue and (
            (check.segment in _ATTACK_SEGMENTS and check.code in _GROUPED_ATTACK_CODES)
            or (check.segment in _KICK_SEGMENTS and check.code in _GROUPED_KICK_CODES)
        ):
            key = (check.action, check.segment, check.body_part, check.code)
        groups.setdefault(key, []).append(check)
    result = []
    for group in groups.values():
        if len(group) == 1:
            result.append(group[0])
            continue
        review_code, review_label = _merged_review(group)
        merged = replace(
            group[0],
            phase_label="、".join(c.phase_label for c in group),
            reason="\n".join(f"{c.phase_label}：{c.reason}" for c in group),
            evidence_refs=list(dict.fromkeys(ref for c in group for ref in c.evidence_refs)),
            audit_logs=[entry for c in group for entry in c.audit_logs],
            evidence_details=[entry for c in group for entry in c.evidence_details],
            members=tuple(group),
            review=review_code,
            review_display=review_label,
            deduction_points=sum(c.deduction_points for c in group),
            applied_deduction=sum(c.applied_deduction for c in group),
        )
        mview = build_check_measurement_view(merged)
        result.append(
            replace(
                merged,
                essential_lines=mview.essential_lines,
                detail_lines=mview.detail_lines,
                audit_lines=mview.audit_lines,
                measurements_summary=format_check_detail_text(merged),
            )
        )
    return result
