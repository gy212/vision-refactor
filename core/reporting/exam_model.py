# -*- coding: utf-8 -*-
"""考试报告的数据模型：把考试计分与规则融合结果归一成结果页、文本与 HTML 报告共用的只读模型。

纯函数、无 Tk 依赖：多动作分区与汇总、考官复核与扣分映射、守恒计数、考试结论标题与时间线。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from core.evaluation import ExamScoringConfig, FeedbackConfig
from core.evaluation.action_catalog import ACTIONS, STANCES
from core.evaluation.rules.sanda_v5 import RULE_VERSION
from core.reporting.saved_results import custom_threshold_summary
from core.reporting.exam_checks import (
    collect_evidence_catalog,
    extract_action_similarity_meta,
    merge_note_texts,
    normalize_exam_check,
    raw_check_id_counts,
    scoped_check_id,
)
from core.reporting.issue_groups import group_checks_by_reason
from core.reporting.practice_types import (
    SCORING_MODE_LABELS,
    ActionReportSection,
    ExamScoreSummary,
    HeadlineSummary,
    NormalizedCheck,
    NormalizedReportModel,
    PhaseTimelineItem,
    ReportHeader,
    StatusCounts,
    finite_float,
    format_local_datetime,
    parse_nonneg_int,
)
from core.reporting.timing_diagnostics import (
    build_phase_timeline,
    phase_windows_from_shared_record,
    resolve_exam_timing_lines,
    timing_payload_from_shared_record,
)


def _percent_from_unit(value: Any) -> float | None:
    numeric = None if value is None else finite_float(value, allow_str=True)
    return None if numeric is None else round(numeric * 100.0, 1)


def _float_or(value: Any, default: float = 0.0) -> float:
    numeric = finite_float(value, allow_str=True)
    return default if numeric is None else float(numeric)


def _int_or(value: Any, default: int = 0) -> int:
    parsed = parse_nonneg_int(value)
    return default if parsed is None else parsed


def _points_text(points: float) -> str:
    return f"{points:.1f}".rstrip("0").rstrip(".")


def _mk_headline(title: str, subtitle: str, tone: str, level: str, reason: str) -> HeadlineSummary:
    return HeadlineSummary(title, subtitle, False, tone, level, reason)


def _template_only_headline(
    summary: ExamScoreSummary,
    score_txt: str,
    missing_actions: tuple[str, ...],
) -> HeadlineSummary:
    if summary.similarity_unavailable or missing_actions:
        if summary.combined_percent is None:
            return _mk_headline(
                "暂无法计算模板相似度，无法评定（请考官复核）",
                summary.similarity_unavailable_reason
                or "双摄无法对齐至同一次动作或有效姿态覆盖不足，未产出模板相似度分。",
                "unable",
                "warning",
                "模板相似度无法判定",
            )
        unavail_reason = summary.similarity_unavailable_reason or "双摄未对齐或有效姿态覆盖不足"
        if missing_actions and not all(m in unavail_reason for m in missing_actions):
            detail = f"缺分动作：{'、'.join(missing_actions)}；{unavail_reason}"
        else:
            detail = unavail_reason
        return _mk_headline(
            f"部分动作模板相似度无法判定，请考官复核（暂定得分 {score_txt}）",
            f"部分动作模板相似度不可用（{detail}），当前综合分为已评定动作的暂定分，请考官复核。",
            "notice",
            "warning",
            "部分动作模板相似度无法判定",
        )
    note_tail = f" {summary.similarity_note}" if summary.similarity_note else ""
    return _mk_headline(
        f"纯模板相似度评定完成（综合得分 {score_txt}）",
        f"本次采用纯模板相似度计分模式，未启用规则扣分检查。{note_tail}",
        "notice" if summary.similarity_note else "info",
        "warning" if summary.similarity_note else "info",
        "纯模板计分模式无规则检查项",
    )


def _hybrid_unavail_note(
    summary: ExamScoreSummary,
    missing_actions: tuple[str, ...],
    scored_sim_actions: tuple[str, ...],
) -> tuple[str, bool]:
    """区分混合模式部分动作缺分与全缺，返回 ``(副标题补充说明, 是否部分缺分)``。"""
    if summary.scoring_mode != "hybrid" or not (summary.similarity_unavailable or missing_actions):
        return "", False
    reason = summary.similarity_unavailable_reason or "双摄未对齐或有效姿态覆盖不足"
    is_partial = bool(scored_sim_actions) or (
        not missing_actions and summary.similarity_percent is not None
    )
    if is_partial:
        miss_txt = "、".join(missing_actions) if missing_actions else "部分动作"
        scored_txt = "、".join(scored_sim_actions) if scored_sim_actions else "其余动作"
        return (
            f" 部分动作模板相似度不可用（{reason}），仅{miss_txt}暂按规则计分，"
            f"当前综合分仍包含{scored_txt}的模板成绩，请考官复核。",
            True,
        )
    return f" 模板相似度不可用（{reason}），当前综合分为规则暂定分，请考官复核。", False


def _exam_headline(
    summary: ExamScoreSummary,
    total_checks: int,
    missing_actions: tuple[str, ...] = (),
    scored_sim_actions: tuple[str, ...] = (),
) -> HeadlineSummary:
    score = summary.combined_percent
    score_txt = "暂无法评定" if score is None else f"{score} 分"
    mode_lbl = summary.scoring_mode_label
    ded_text = _points_text(summary.total_deduction_points)
    unavail_suffix, hybrid_partial = _hybrid_unavail_note(
        summary, missing_actions, scored_sim_actions
    )
    has_unavail = summary.similarity_unavailable or bool(missing_actions)
    if summary.scoring_mode == "template_only" and (total_checks == 0 or has_unavail):
        return _template_only_headline(summary, score_txt, missing_actions)
    if total_checks == 0:
        if has_unavail:
            return _mk_headline(
                f"{'部分动作' if hybrid_partial else ''}模板相似度不可用，请考官复核（暂定得分 {score_txt}）",
                f"本次未记录可展示的规则检查项。{unavail_suffix.strip()}",
                "notice",
                "warning",
                "部分动作模板相似度不可用" if hybrid_partial else "模板相似度不可用",
            )
        return _mk_headline(
            f"考试评定完成（综合得分 {score_txt}）",
            f"本次未记录可展示的规则检查项，请结合模板相似度或原始录像核对。{unavail_suffix}",
            "info",
            "info",
            "考试结果中无规则检查项",
        )
    if summary.violation_count == 0 and summary.pass_count == 0 and summary.unable_count > 0:
        return _mk_headline(
            f"全部规则项暂无法自动判定，请考官复核（综合得分 {score_txt}）",
            f"共 {summary.unable_count} 项检查因关键点或阶段不足暂无法判定（当前规则扣 0 分），请依据下方现场证据帧人工复核。{unavail_suffix}",
            "unable",
            "warning",
            "所有规则检查项均为暂无法判断",
        )
    if summary.violation_count > 0 and summary.needs_review_count > 0:
        return _mk_headline(
            f"发现 {summary.violation_count} 项违规扣分，另有 {summary.needs_review_count} 项待考官复核",
            f"综合得分 {score_txt}（{mode_lbl}），规则共扣 {ded_text} 分，通过 {summary.pass_count} 项。{unavail_suffix}",
            "warning",
            "warning",
            f"违规 {summary.violation_count} 项、待复核 {summary.needs_review_count} 项",
        )
    if summary.violation_count > 0:
        return _mk_headline(
            f"发现 {summary.violation_count} 项违规扣分（共扣 {ded_text} 分）",
            f"综合得分 {score_txt}（{mode_lbl}），通过 {summary.pass_count} 项；请结合正侧证据帧核对扣分依据。{unavail_suffix}",
            "warning",
            "warning",
            f"违规 {summary.violation_count} 项",
        )
    if summary.needs_review_count > 0:
        return _mk_headline(
            f"已判项目全部通过，另有 {summary.needs_review_count} 项待考官复核",
            f"综合得分 {score_txt}（{mode_lbl}），通过 {summary.pass_count} 项，规则扣分 0 分。{unavail_suffix}",
            "notice",
            "warning",
            f"无违规但有 {summary.needs_review_count} 项待复核",
        )
    if has_unavail:
        t_head = (
            f"规则检查全部通过，部分动作模板相似度不可用（暂定得分 {score_txt}）"
            if hybrid_partial
            else f"规则检查全部通过，但模板相似度不可用（暂定得分 {score_txt}）"
        )
        t_reason = (
            "部分动作模板相似度不可用，仅缺分动作暂按规则计分"
            if hybrid_partial
            else "模板相似度不可用，暂按规则分评定"
        )
        return _mk_headline(
            t_head,
            f"通过 {summary.pass_count} 项，规则扣分 0 分。{unavail_suffix.strip()}",
            "notice",
            "warning",
            t_reason,
        )
    return _mk_headline(
        f"规则检查全部通过（综合得分 {score_txt}）",
        f"按{mode_lbl}评定，通过 {summary.pass_count} 项，规则扣分 0 分。",
        "success",
        "success",
        "全部规则检查项通过",
    )


def _compute_status_counts(
    all_checks: list[NormalizedCheck],
) -> tuple[
    StatusCounts,
    list[NormalizedCheck],
    list[NormalizedCheck],
    list[NormalizedCheck],
    list[NormalizedCheck],
]:
    violations = [c for c in all_checks if c.status == "violation"]
    revoked = [c for c in all_checks if c.status == "pass" and c.review == "revoked"]
    passed = [c for c in all_checks if c.status == "pass" and c.review != "revoked"]
    unable = [c for c in all_checks if c.status == "unable"]
    confirmed = sum(1 for c in violations if c.review in {"confirmed", "adjudicated_violation"})
    counts = StatusCounts(
        total_checks=len(all_checks),
        candidate_count=len(violations),
        confirmed_count=confirmed,
        unconfirmed_count=len(violations) - confirmed,
        revoked_count=len(revoked),
        not_observed_count=len(passed),
        unable_count=len(unable),
    )
    assert counts.verify_conservation(), f"Exam conservation invariant violated: {counts}"
    return counts, violations, revoked, passed, unable


def _check_agg_fields(src: Mapping[str, Any], checks: Sequence[NormalizedCheck]) -> dict[str, Any]:
    return {
        "total_deduction_points": _float_or(
            src.get("total_deduction_points"), sum(c.applied_deduction for c in checks)
        ),
        "violation_count": _int_or(
            src.get("violation_count"), sum(1 for c in checks if c.status == "violation")
        ),
        "pass_count": _int_or(src.get("pass_count"), sum(1 for c in checks if c.status == "pass")),
        "unable_count": _int_or(
            src.get("unable_count"), sum(1 for c in checks if c.status == "unable")
        ),
        "needs_review_count": _int_or(
            src.get("needs_review_count"), sum(1 for c in checks if c.needs_review)
        ),
    }


def _build_action_section(
    action_idx: int,
    item: Mapping[str, Any],
    *,
    id_counts: Counter[str],
    action_counts: Counter[str],
    evidence_catalog: dict[str, dict],
) -> tuple[ActionReportSection, list[PhaseTimelineItem]]:
    action = str(item.get("action") or "")
    action_label = str(item.get("action_label") or ACTIONS.get(action, action or "未指定动作"))
    collect_evidence_catalog(item.get("evidence_catalog") or item.get("evidence"), evidence_catalog)

    raw_sar = item.get("shared_action_record")
    shared_record = dict(raw_sar) if isinstance(raw_sar, Mapping) else None
    raw_shared_phases = shared_record.get("phaseInstances") if shared_record else None
    shared_phases = raw_shared_phases if isinstance(raw_shared_phases, (list, tuple)) else None

    checks: list[NormalizedCheck] = []
    seen_scoped: set[str] = set()
    for chk_idx, raw_chk in enumerate(item.get("checks") or ()):
        if not isinstance(raw_chk, Mapping):
            continue
        chk_action = str(raw_chk.get("action") or action)
        chk_label = str(raw_chk.get("action_label") or ACTIONS.get(chk_action, action_label))
        scoped_id = scoped_check_id(
            raw_chk,
            action=action,
            action_idx=action_idx,
            chk_idx=chk_idx,
            id_counts=id_counts,
            action_counts=action_counts,
            seen=seen_scoped,
        )
        checks.append(
            normalize_exam_check(
                raw_chk,
                scoped_id=scoped_id,
                action=chk_action,
                action_label=chk_label,
                evidence_catalog=evidence_catalog,
                shared_phase_instances=shared_phases,
            )
        )

    sim_pct = _percent_from_unit(item.get("similarity_score"))
    rule_pct = _percent_from_unit(item.get("rule_score"))
    final_pct = _percent_from_unit(item.get("final_score"))
    sim_unavail, raw_unavail_reason, raw_sim_note = extract_action_similarity_meta(item, sim_pct)
    if final_pct is None and not sim_unavail:
        final_pct = rule_pct if rule_pct is not None else (sim_pct or 0.0)

    section = ActionReportSection(
        action=action,
        action_label=action_label,
        similarity_percent=sim_pct,
        rule_percent=rule_pct,
        final_percent=final_pct,
        **_check_agg_fields(item, checks),
        checks=tuple(checks),
        timing_diagnostics=resolve_exam_timing_lines(item, shared_record),
        shared_action_record=shared_record,
        similarity_unavailable=sim_unavail,
        similarity_unavailable_reason=raw_unavail_reason,
        similarity_note=raw_sim_note,
    )
    timeline = build_phase_timeline(
        action or "stance",
        checks,
        phase_windows_from_shared_record(shared_record),
        issue_statuses=("violation",),
        pass_statuses=("pass",),
    )
    return section, timeline


def _resolve_exam_weights(
    exam_scoring: Mapping[str, Any], scoring_mode: str
) -> tuple[float, float]:
    eff_sim = finite_float(exam_scoring.get("effective_similarity_weight"), allow_str=True)
    eff_rule = finite_float(exam_scoring.get("effective_rule_weight"), allow_str=True)
    if eff_sim is not None and eff_rule is not None and eff_sim >= 0.0 and eff_rule >= 0.0:
        total = eff_sim + eff_rule
        if total > 0.0:
            return eff_sim / total, eff_rule / total
        return 0.0, 0.0
    if scoring_mode == "rules_only":
        return 0.0, 1.0
    if scoring_mode == "template_only":
        return 1.0, 0.0
    raw_sim = max(0.0, _float_or(exam_scoring.get("similarity_weight"), 0.0))
    raw_rule = max(0.0, _float_or(exam_scoring.get("rule_weight"), 0.0))
    total = raw_sim + raw_rule
    if total > 0.0:
        return raw_sim / total, raw_rule / total
    return 0.0, 0.0


def _build_exam_summary(
    exam_scoring: Mapping[str, Any],
    all_checks: Sequence[NormalizedCheck],
    sections: Sequence[ActionReportSection],
) -> ExamScoreSummary:
    scoring_mode = str(exam_scoring.get("scoring_mode") or "hybrid")
    scoring_mode_label = SCORING_MODE_LABELS.get(scoring_mode, scoring_mode)

    sim_unavail = (exam_scoring.get("similarity_unavailable") is True) or any(
        s.similarity_unavailable for s in sections
    )
    combined_raw = finite_float(exam_scoring.get("combined_percent"), allow_str=True)
    if combined_raw is not None:
        combined_percent: int | None = int(round(combined_raw))
    else:
        combined_score = finite_float(exam_scoring.get("combined_score"), allow_str=True)
        if combined_score is not None:
            combined_percent = int(round(combined_score * 100.0))
        else:
            combined_percent = None if sim_unavail else 0
    sim_weight, rule_weight = _resolve_exam_weights(exam_scoring, scoring_mode)
    unavail_reason = merge_note_texts(
        str(exam_scoring.get("similarity_unavailable_reason") or ""),
        *(s.similarity_unavailable_reason for s in sections if s.similarity_unavailable_reason),
    )
    sim_note = merge_note_texts(
        str(exam_scoring.get("similarity_note") or ""),
        "" if sim_unavail else str(exam_scoring.get("alignment_note") or ""),
        *(s.similarity_note for s in sections if s.similarity_note),
    )
    if sim_note == unavail_reason:
        sim_note = ""

    return ExamScoreSummary(
        scoring_mode=scoring_mode,
        scoring_mode_label=scoring_mode_label,
        combined_percent=combined_percent,
        similarity_percent=_percent_from_unit(exam_scoring.get("similarity_score")),
        rule_percent=_percent_from_unit(exam_scoring.get("rule_score")),
        **_check_agg_fields(exam_scoring, all_checks),
        similarity_weight=sim_weight,
        rule_weight=rule_weight,
        similarity_unavailable=sim_unavail,
        similarity_unavailable_reason=unavail_reason,
        similarity_note=sim_note,
    )


def _rule_cfg_from_exam_config(cfg_obj: Any) -> Mapping[str, Any] | FeedbackConfig | None:
    if isinstance(cfg_obj, ExamScoringConfig):
        return cfg_obj.rule_config
    if isinstance(cfg_obj, Mapping):
        raw = cfg_obj.get("rule_config")
        return raw if isinstance(raw, (Mapping, FeedbackConfig)) else None
    return None


def _extract_exam_rule_config(
    exam_scoring: Mapping[str, Any],
    scoring_mode: str,
    exam_config: Mapping[str, Any] | ExamScoringConfig | None,
) -> Mapping[str, Any] | FeedbackConfig | None:
    if scoring_mode == "template_only":
        return None
    raw = exam_scoring.get("rule_config")
    if isinstance(raw, (Mapping, FeedbackConfig)):
        return raw
    for candidate in (exam_config, exam_scoring.get("exam_config")):
        found = _rule_cfg_from_exam_config(candidate)
        if found is not None:
            return found
    return None


def _build_exam_header(
    exam_scoring: Mapping[str, Any],
    sections: Sequence[ActionReportSection],
    *,
    scoring_mode: str,
    exam_config: Mapping[str, Any] | ExamScoringConfig | None,
    student_id: str,
    student_name: str,
    student_class: str,
    exam_run_id: str,
    attempt_index: int,
    created_at_utc: str,
    rule_version: str,
    backend_description: str,
) -> ReportHeader:
    stance = str(exam_scoring.get("stance") or "left")
    parsed_attempt = parse_nonneg_int(attempt_index)
    safe_attempt = parsed_attempt if parsed_attempt is not None and parsed_attempt >= 1 else 1
    if len(sections) == 1:
        header_action, header_label = sections[0].action, sections[0].action_label
    elif len(sections) > 1:
        header_action = ",".join(s.action for s in sections)
        header_label = "、".join(s.action_label for s in sections)
    else:
        header_action, header_label = "", "未配置动作"
    threshold_note, threshold_items = custom_threshold_summary(
        _extract_exam_rule_config(exam_scoring, scoring_mode, exam_config)
    )
    return ReportHeader(
        student_id=str(student_id) if student_id else "未登记学号",
        student_name=str(student_name or ""),
        action=header_action,
        action_label=header_label,
        stance=stance,
        stance_label=STANCES.get(stance, stance),
        created_at_utc=str(created_at_utc or ""),
        created_at_local=format_local_datetime(str(created_at_utc or "")),
        record_id=str(exam_run_id or "exam"),
        revision=safe_attempt,
        rule_version=str(rule_version or exam_scoring.get("rule_version") or RULE_VERSION),
        backend_description=str(
            backend_description or "MediaPipe 关键点规则检查与模板动作比对（正式考试评分）。"
        ),
        student_class=str(student_class or ""),
        exam_run_id=str(exam_run_id or ""),
        attempt_index=safe_attempt,
        custom_threshold_note=threshold_note,
        custom_threshold_items=threshold_items,
    )


def _prefix_phase(prefix: str, item: PhaseTimelineItem) -> PhaseTimelineItem:
    return replace(item, title=f"{prefix} · {item.title}")


def _mapping_field(data: Mapping[str, Any], key: str) -> dict[str, Any]:
    val = data.get(key)
    return dict(val) if isinstance(val, Mapping) else {}


def build_exam_report_model(
    exam_scoring: Mapping[str, Any],
    *,
    student_id: str = "",
    student_name: str = "",
    student_class: str = "",
    exam_run_id: str = "",
    attempt_index: int = 1,
    created_at_utc: str = "",
    rule_version: str = "",
    backend_description: str = "",
    exam_config: Mapping[str, Any] | ExamScoringConfig | None = None,
) -> NormalizedReportModel:
    """将考试评分与规则融合结果（``exam_scoring``）归一为共享报告模型。"""
    if not isinstance(exam_scoring, Mapping):
        raise TypeError("exam_scoring 必须是 Mapping 类型")

    evidence_catalog: dict[str, dict] = {}
    collect_evidence_catalog(
        exam_scoring.get("evidence_catalog") or exam_scoring.get("evidence"), evidence_catalog
    )
    action_list = [
        item for item in (exam_scoring.get("actions") or ()) if isinstance(item, Mapping)
    ]
    id_counts, action_counts = raw_check_id_counts(action_list)

    sections: list[ActionReportSection] = []
    all_checks: list[NormalizedCheck] = []
    phases: list[PhaseTimelineItem] = []
    is_multi = len(action_list) > 1
    for idx, item in enumerate(action_list):
        section, act_phases = _build_action_section(
            idx,
            item,
            id_counts=id_counts,
            action_counts=action_counts,
            evidence_catalog=evidence_catalog,
        )
        sections.append(section)
        all_checks.extend(section.checks)
        phases.extend(
            [_prefix_phase(section.action_label, p) for p in act_phases] if is_multi else act_phases
        )

    counts, violations, revoked, passed, unable = _compute_status_counts(all_checks)
    summary = _build_exam_summary(exam_scoring, all_checks, sections)
    header = _build_exam_header(
        exam_scoring,
        sections,
        scoring_mode=summary.scoring_mode,
        exam_config=exam_config,
        student_id=student_id,
        student_name=student_name,
        student_class=student_class,
        exam_run_id=exam_run_id,
        attempt_index=attempt_index,
        created_at_utc=created_at_utc,
        rule_version=rule_version,
        backend_description=backend_description,
    )
    diagnostics = _mapping_field(exam_scoring, "diagnostics")
    alignment = _mapping_field(exam_scoring, "alignment")
    if (
        not diagnostics
        and not alignment
        and len(sections) == 1
        and sections[0].shared_action_record is not None
    ):
        diagnostics, alignment = timing_payload_from_shared_record(sections[0].shared_action_record)

    missing_actions = tuple(s.action_label for s in sections if s.similarity_unavailable)
    scored_sim_actions = tuple(
        s.action_label
        for s in sections
        if s.similarity_percent is not None and not s.similarity_unavailable
    )
    return NormalizedReportModel(
        header=header,
        headline=_exam_headline(summary, len(all_checks), missing_actions, scored_sim_actions),
        counts=counts,
        phases=phases,
        candidate_groups=group_checks_by_reason(violations),
        candidate_checks=violations,
        revoked_checks=revoked,
        not_observed_checks=passed,
        unable_checks=unable,
        all_checks=all_checks,
        evidence_catalog=evidence_catalog,
        diagnostics=diagnostics,
        capture=_mapping_field(exam_scoring, "capture"),
        alignment=alignment,
        needs_rerecord=bool(exam_scoring.get("needs_rerecord", False)),
        report_mode="exam",
        exam_score_summary=summary,
        action_sections=tuple(sections),
    )
