# -*- coding: utf-8 -*-
"""统一结果详情页的考试视图协议数据类与纯逻辑适配辅助（零 Tk 依赖，供视图与单测共用）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.reporting import NormalizedCheck, NormalizedReportModel, PhaseTimelineItem

SCORING_MODE_LABELS: Mapping[str, str] = {
    "rules_only": "纯规则扣分",
    "hybrid": "综合评分（相似度 + 规则）",
    "template_only": "纯模板相似度",
}

EXAM_REVIEW_LABELS: Mapping[str, str] = {
    "confirmed": "已确认违规",
    "revoked": "已撤销",
    "adjudicated_violation": "考官判违规",
    "adjudicated_pass": "考官判通过",
}

_MANUALLY_REVIEWED_STATES = frozenset(EXAM_REVIEW_LABELS)


@dataclass(frozen=True)
class ExamScoreBanner:
    """考试结果页顶部成绩概览数据契约。"""

    scoring_mode: str = "hybrid"
    scoring_mode_label: str = "综合评分（相似度 + 规则）"
    combined_percent: int | float | None = 0
    similarity_percent: float | None = None
    rule_percent: float | None = None
    total_deduction_points: float = 0.0
    violation_count: int = 0
    pass_count: int = 0
    unable_count: int = 0
    needs_review_count: int = 0
    revoked_count: int = 0
    similarity_weight: float = 0.4
    rule_weight: float = 0.6
    student_class: str = ""
    exam_run_id: str = ""
    attempt_index: int = 1
    similarity_unavailable: bool = False
    similarity_unavailable_reason: str = ""
    similarity_note: str = ""


@dataclass(frozen=True)
class ExamActionTab:
    """考试结果页多动作切换标签页数据契约。"""

    action: str
    action_label: str
    final_percent: float | None = None
    similarity_percent: float | None = None
    rule_percent: float | None = None
    total_deduction_points: float = 0.0
    violation_count: int = 0
    pass_count: int = 0
    unable_count: int = 0
    needs_review_count: int = 0
    check_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExamReviewAction:
    """考官复核改判动作的值对象。"""

    action: str
    check_id: str
    verdict: str | None
    note: str = ""
    action_kind: str = ""


@dataclass(frozen=True)
class ExamCheckViewInfo:
    """单条考试检查项在视图层的只读展示信息。"""

    action: str
    action_label: str
    machine_status: str
    effective_status: str
    deduction_points: float
    applied_deduction: float
    needs_review: bool
    review: str
    is_manually_reviewed: bool


def format_points(value: float) -> str:
    """将分值/扣分值格式化为紧凑展示数字（5.0 -> 5，2.5 -> 2.5）。"""
    numeric = float(value)
    if numeric == 0.0:
        return "0"
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:.2f}".rstrip("0").rstrip(".")


def read_check_exam_info(
    check: NormalizedCheck,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> ExamCheckViewInfo:
    """读取单条检查项的考试元数据（兼容已扩展模型字段与外部传入元数据）。"""
    extra = (check_meta or {}).get(check.id, {})
    action = str(extra.get("action", getattr(check, "action", "")) or "")
    action_label = str(extra.get("action_label", getattr(check, "action_label", "")) or "")
    machine_status = str(
        extra.get("machine_status", getattr(check, "machine_status", "")) or check.status
    )
    effective_status = str(extra.get("effective_status", check.status) or "unable")
    deduction_points = float(
        extra.get("deduction_points", getattr(check, "deduction_points", 0.0)) or 0.0
    )
    applied_deduction = float(
        extra.get("applied_deduction", getattr(check, "applied_deduction", 0.0)) or 0.0
    )
    needs_review = bool(
        extra.get("needs_review", getattr(check, "needs_review", effective_status == "unable"))
    )
    review = str(check.review or "pending")
    return ExamCheckViewInfo(
        action=action,
        action_label=action_label,
        machine_status=machine_status,
        effective_status=effective_status,
        deduction_points=deduction_points,
        applied_deduction=applied_deduction,
        needs_review=needs_review,
        review=review,
        is_manually_reviewed=review in _MANUALLY_REVIEWED_STATES,
    )


def resolve_exam_banner(
    model: NormalizedReportModel, score_banner: ExamScoreBanner | None = None
) -> ExamScoreBanner:
    """优先使用显式传入的 ``score_banner``；否则从报告模型适配考试概览。"""
    if score_banner is not None:
        return score_banner
    header = model.header
    student_class = str(getattr(header, "student_class", "") or "")
    exam_run_id = str(getattr(header, "exam_run_id", "") or "")
    raw_attempt = int(getattr(header, "attempt_index", 1) or 1)
    attempt_index = raw_attempt if raw_attempt >= 1 else 1
    summary = getattr(model, "exam_score_summary", None)
    if summary is not None:
        mode = str(getattr(summary, "scoring_mode", "hybrid") or "hybrid")
        mode_label = str(
            getattr(summary, "scoring_mode_label", "") or SCORING_MODE_LABELS.get(mode, mode)
        )
        return ExamScoreBanner(
            scoring_mode=mode,
            scoring_mode_label=mode_label,
            combined_percent=getattr(summary, "combined_percent", 0),
            similarity_percent=getattr(summary, "similarity_percent", None),
            rule_percent=getattr(summary, "rule_percent", None),
            total_deduction_points=float(getattr(summary, "total_deduction_points", 0.0) or 0.0),
            violation_count=int(getattr(summary, "violation_count", 0) or 0),
            pass_count=int(getattr(summary, "pass_count", 0) or 0),
            unable_count=int(getattr(summary, "unable_count", 0) or 0),
            needs_review_count=int(getattr(summary, "needs_review_count", 0) or 0),
            revoked_count=int(getattr(model.counts, "revoked_count", 0) or 0),
            similarity_weight=float(getattr(summary, "similarity_weight", 0.4) or 0.0),
            rule_weight=float(getattr(summary, "rule_weight", 0.6) or 0.0),
            student_class=student_class,
            exam_run_id=exam_run_id,
            attempt_index=attempt_index,
            similarity_unavailable=bool(getattr(summary, "similarity_unavailable", False)),
            similarity_unavailable_reason=str(
                getattr(summary, "similarity_unavailable_reason", "") or ""
            ),
            similarity_note=str(getattr(summary, "similarity_note", "") or ""),
        )
    violation_count = sum(1 for c in model.all_checks if c.status == "violation")
    pass_count = sum(1 for c in model.all_checks if c.status == "pass")
    unable_count = sum(1 for c in model.all_checks if c.status == "unable")
    return ExamScoreBanner(
        violation_count=violation_count,
        pass_count=pass_count,
        unable_count=unable_count,
        needs_review_count=unable_count,
        revoked_count=model.counts.revoked_count,
        student_class=student_class,
        exam_run_id=exam_run_id,
        attempt_index=attempt_index,
    )


def resolve_exam_action_tabs(
    model: NormalizedReportModel,
    action_tabs: Sequence[ExamActionTab] = (),
    *,
    score_banner: ExamScoreBanner | None = None,
) -> tuple[ExamActionTab, ...]:
    """解析动作标签页列表；多于 1 个动作且未含 ``all`` 时自动补全「全部动作」总览页。"""
    tabs = list(action_tabs)
    if not tabs:
        sections = getattr(model, "action_sections", ()) or ()
        for sec in sections:
            sec_checks = getattr(sec, "checks", ()) or ()
            tabs.append(
                ExamActionTab(
                    action=str(getattr(sec, "action", "")),
                    action_label=str(getattr(sec, "action_label", "")),
                    final_percent=getattr(sec, "final_percent", None),
                    similarity_percent=getattr(sec, "similarity_percent", None),
                    rule_percent=getattr(sec, "rule_percent", None),
                    total_deduction_points=float(
                        getattr(sec, "total_deduction_points", 0.0) or 0.0
                    ),
                    violation_count=int(getattr(sec, "violation_count", 0) or 0),
                    pass_count=int(getattr(sec, "pass_count", 0) or 0),
                    unable_count=int(getattr(sec, "unable_count", 0) or 0),
                    needs_review_count=int(getattr(sec, "needs_review_count", 0) or 0),
                    check_ids=tuple(c.id for c in sec_checks if hasattr(c, "id")),
                )
            )
    if len(tabs) > 1 and not any(tab.action == "all" for tab in tabs):
        banner = resolve_exam_banner(model, score_banner)
        all_tab = ExamActionTab(
            action="all",
            action_label="全部动作",
            final_percent=(
                None if banner.combined_percent is None else float(banner.combined_percent)
            ),
            similarity_percent=banner.similarity_percent,
            rule_percent=banner.rule_percent,
            total_deduction_points=banner.total_deduction_points,
            violation_count=banner.violation_count,
            pass_count=banner.pass_count,
            unable_count=banner.unable_count,
            needs_review_count=banner.needs_review_count,
        )
        tabs.insert(0, all_tab)
    return tuple(tabs)


def filter_exam_checks_by_action(
    checks: Sequence[NormalizedCheck],
    tab: ExamActionTab | None,
    *,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[NormalizedCheck]:
    """按当前选中的动作标签页过滤检查项列表。"""
    if tab is None or tab.action == "all":
        return list(checks)
    if tab.check_ids:
        wanted = set(tab.check_ids)
        return [c for c in checks if c.id in wanted]
    return [c for c in checks if read_check_exam_info(c, check_meta).action == tab.action]


def filter_exam_checks(
    checks: Sequence[NormalizedCheck],
    phase: str | None,
    status: str | None,
    *,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[NormalizedCheck]:
    """考试模式按阶段与三态/改判状态筛选检查项。"""
    filtered = [c for c in checks if not phase or c.phase == phase]
    selected = status or "all"
    if selected == "all":
        return filtered
    out: list[NormalizedCheck] = []
    for check in filtered:
        info = read_check_exam_info(check, check_meta)
        if selected == "violation" and info.effective_status == "violation":
            out.append(check)
        elif selected == "unable" and info.effective_status == "unable":
            out.append(check)
        elif selected == "pass" and info.effective_status == "pass":
            out.append(check)
        elif selected == "reviewed" and info.is_manually_reviewed:
            out.append(check)
    return out


def initial_exam_check_id(
    checks: Sequence[NormalizedCheck],
    shown_ids: tuple[str, ...],
    *,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """考试默认选中项：优先未复核违规，其次违规，再次待复核 unable，否则首项。"""
    if not shown_ids:
        return None
    by_id = {c.id: c for c in checks}
    for predicate in (
        lambda info: info.effective_status == "violation" and not info.is_manually_reviewed,
        lambda info: info.effective_status == "violation",
        lambda info: info.effective_status == "unable",
    ):
        for iid in shown_ids:
            check = by_id.get(iid)
            if check is not None and predicate(read_check_exam_info(check, check_meta)):
                return iid
    return shown_ids[0]


def exam_check_row_values(
    check: NormalizedCheck,
    *,
    include_action: bool = False,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """生成考试检查列表行 ``(项目名, 扣分/状态徽章, 复核徽章)``。"""
    info = read_check_exam_info(check, check_meta)
    prefix = f"{info.action_label} · " if include_action and info.action_label else ""
    name_col = f"[{prefix}{check.phase_label}] {check.name}"
    if info.effective_status == "violation":
        status_col = (
            f"-{format_points(info.applied_deduction)}分"
            if info.applied_deduction > 0
            else "违规 0分"
        )
    elif info.effective_status == "unable":
        status_col = "待复核"
    elif info.review == "revoked":
        status_col = "已撤销"
    else:
        status_col = "通过"
    review_col = EXAM_REVIEW_LABELS.get(info.review, "")
    return (name_col, status_col, review_col)


def exam_check_tag(
    check: NormalizedCheck,
    *,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """计算考试列表行的配色标签。"""
    info = read_check_exam_info(check, check_meta)
    if info.review in _MANUALLY_REVIEWED_STATES:
        return info.review
    return info.effective_status


def exam_review_buttons_for_info(
    info: ExamCheckViewInfo,
) -> tuple[tuple[str, str | None, str], ...]:
    """根据已解析的 ``ExamCheckViewInfo`` 生成动态复核操作按钮。"""
    buttons: list[tuple[str, str | None, str]] = []
    if info.effective_status == "violation":
        buttons.append(("撤销扣分（改判通过）", "pass", "revoke"))
        buttons.append(("确认违规", "violation", "confirm"))
    elif info.effective_status == "unable":
        buttons.append(("判为违规（补扣分）", "violation", "adjudicate_violation"))
        buttons.append(("判为通过（不扣分）", "pass", "adjudicate_pass"))
    else:
        buttons.append(("补判违规（扣分）", "violation", "adjudicate_violation"))
    if info.is_manually_reviewed:
        buttons.append(("恢复机判", None, "restore"))
    return tuple(buttons)


def exam_review_buttons_for_check(
    check: NormalizedCheck,
    *,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[tuple[str, str | None, str], ...]:
    """按当前检查项有效状态与人工改判记录生成动态操作按钮 ``(文案, verdict_or_none, kind)``。"""
    return exam_review_buttons_for_info(read_check_exam_info(check, check_meta))


def _phase_matches_active(
    item: PhaseTimelineItem,
    active_ids: set[str],
    active_actions: set[str],
    active_action_labels: set[str],
) -> bool:
    if item.checks:
        return any(c.id in active_ids for c in item.checks)
    if len(active_action_labels) == 1 and " · " in item.title:
        return item.title.startswith(f"{next(iter(active_action_labels))} · ")
    return not active_actions or item.segment in active_actions or item.segment == "stance"


def _strip_action_prefix(title: str, action_labels: set[str], fallback: str) -> str:
    for lbl in action_labels:
        prefix = f"{lbl} · "
        if title.startswith(prefix):
            return title[len(prefix) :]
    return fallback


def build_exam_phases(
    active_checks: Sequence[NormalizedCheck],
    model_phases: Sequence[PhaseTimelineItem],
    *,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[PhaseTimelineItem]:
    """按当前筛选动作的检查项保序去重重建阶段条计数，保留已知时间段。"""
    grouped: dict[str, list[NormalizedCheck]] = {}
    labels: dict[str, str] = {}
    infos: dict[str, ExamCheckViewInfo] = {}
    active_ids: set[str] = set()
    active_actions: set[str] = set()
    active_action_labels: set[str] = set()
    for check in active_checks:
        info = read_check_exam_info(check, check_meta)
        infos[check.id] = info
        active_ids.add(check.id)
        if info.action:
            active_actions.add(info.action)
        if info.action_label:
            active_action_labels.add(info.action_label)
        grouped.setdefault(check.phase, []).append(check)
        labels.setdefault(check.phase, check.phase_label or check.phase)

    matching = [
        item
        for item in model_phases
        if _phase_matches_active(item, active_ids, active_actions, active_action_labels)
    ]
    by_phase: dict[str, PhaseTimelineItem] = {}
    ordered: list[str] = []
    seen: set[str] = set()
    for item in matching:
        if item.phase in grouped:
            by_phase.setdefault(item.phase, item)
            if item.phase not in seen:
                seen.add(item.phase)
                ordered.append(item.phase)
        elif item.phase == "segment":
            seg_phases = (
                [c.phase for c in item.checks if c.phase in grouped]
                if item.checks
                else [p for p in grouped if p not in {"start", "end"}]
            )
            for p in seg_phases:
                if p not in seen:
                    seen.add(p)
                    ordered.append(p)
    for phase in grouped:
        if phase not in seen:
            seen.add(phase)
            ordered.append(phase)

    items: list[PhaseTimelineItem] = []
    for phase in ordered:
        checks = grouped[phase]
        tpl = by_phase.get(phase)
        phase_actions = {infos[c.id].action for c in checks if infos[c.id].action}
        multi_action_phase = len(phase_actions) > 1 or len(active_actions) > 1
        title = labels[phase]
        if tpl is not None:
            title = (
                _strip_action_prefix(tpl.title, active_action_labels, labels[phase])
                if multi_action_phase
                else tpl.title
            )
        violation_count = sum(1 for c in checks if infos[c.id].effective_status == "violation")
        unable_count = sum(1 for c in checks if infos[c.id].effective_status == "unable")
        pass_count = sum(1 for c in checks if infos[c.id].effective_status == "pass")
        default_segment = checks[0].segment if checks else "stance"
        items.append(
            PhaseTimelineItem(
                segment=tpl.segment if tpl else default_segment,
                phase=phase,
                title=title,
                time_range_text=tpl.time_range_text if tpl else "时间段未记录",
                start_seconds=tpl.start_seconds if tpl else 0.0,
                end_seconds=tpl.end_seconds if tpl else 0.0,
                candidate_count=violation_count,
                unable_count=unable_count,
                not_observed_count=pass_count,
                checks=list(checks),
            )
        )
    return items
