# -*- coding: utf-8 -*-
"""考试报告的数据模型：把考试计分与规则融合结果归一成结果页、文本与 HTML 报告共用的只读模型。

纯函数、无 Tk 依赖：多动作分区与汇总、考官复核与扣分映射、守恒计数、考试结论标题与时间线。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from core.evaluation import ExamScoringConfig, FeedbackConfig
from core.evaluation.action_catalog import ACTIONS, STANCES
from core.evaluation.rules.sanda_v5 import RULE_VERSION
from core.reporting.saved_results import custom_threshold_summary
from core.reporting.exam_checks import collect_evidence_catalog, normalize_exam_check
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
    format_timing_diagnostics,
    phase_windows_from_shared_record,
    timing_payload_from_shared_record,
)


def _percent_from_unit(value: Any) -> float | None:
    if value is None:
        return None
    numeric = finite_float(value, allow_str=True)
    return None if numeric is None else round(numeric * 100.0, 1)


def _float_or(value: Any, default: float = 0.0) -> float:
    numeric = finite_float(value, allow_str=True)
    return default if numeric is None else float(numeric)


def _int_or(value: Any, default: int = 0) -> int:
    parsed = parse_nonneg_int(value)
    return default if parsed is None else parsed


def _points_text(points: float) -> str:
    return f"{points:.1f}".rstrip("0").rstrip(".")


def _resolve_timing_lines(
    action_item: Mapping[str, Any], shared_record: dict[str, Any] | None
) -> tuple[str, ...]:
    raw_td = action_item.get("timing_diagnostics")
    if isinstance(raw_td, Sequence) and not isinstance(raw_td, (str, bytes)):
        lines = tuple(str(line) for line in raw_td if line is not None and str(line).strip())
        if lines:
            return lines
    if shared_record:
        diag_p, align_p = timing_payload_from_shared_record(shared_record)
        return tuple(format_timing_diagnostics(diag_p, align_p))
    if isinstance(raw_td, Mapping):
        if "diagnostics" in raw_td or "alignment" in raw_td:
            diag = raw_td.get("diagnostics")
            align = raw_td.get("alignment")
            return tuple(
                format_timing_diagnostics(
                    dict(diag) if isinstance(diag, Mapping) else {},
                    dict(align) if isinstance(align, Mapping) else {},
                )
            )
        if "views" in raw_td or (
            "timingSource" in raw_td and "front" not in raw_td and "side" not in raw_td
        ):
            diag_p, align_p = timing_payload_from_shared_record(raw_td)
            return tuple(format_timing_diagnostics(diag_p, align_p))
        return tuple(format_timing_diagnostics(dict(raw_td), {}))
    return ()


def _mk_headline(title: str, subtitle: str, tone: str, level: str, reason: str) -> HeadlineSummary:
    return HeadlineSummary(
        title=title,
        subtitle=subtitle,
        needs_rerecord=False,
        status_tone=tone,
        level=level,
        reason=reason,
    )


def _exam_headline(summary: ExamScoreSummary, total_checks: int) -> HeadlineSummary:
    score = summary.combined_percent
    score_txt = "暂无法评定" if score is None else f"{score} 分"
    mode_lbl = summary.scoring_mode_label
    ded_text = _points_text(summary.total_deduction_points)
    unavail_suffix = (
        f" 模板相似度不可用（{summary.similarity_unavailable_reason or '有效姿态覆盖不足'}），"
        "当前综合分为规则暂定分，请考官复核。"
        if summary.similarity_unavailable and summary.scoring_mode == "hybrid"
        else ""
    )
    if summary.similarity_unavailable and summary.scoring_mode == "template_only" and score is None:
        return _mk_headline(
            "有效姿态不足，暂无法计算模板相似度（请复核或重录）",
            summary.similarity_unavailable_reason
            or "双视角均缺少足够的有效姿态观测，未产出模板相似度分。",
            "unable",
            "warning",
            "模板相似度有效姿态覆盖不足",
        )
    if total_checks == 0:
        if summary.scoring_mode == "template_only":
            return _mk_headline(
                f"纯模板相似度评定完成（综合得分 {score_txt}）",
                "本次采用纯模板相似度计分模式，未启用规则扣分检查。",
                "info",
                "info",
                "纯模板计分模式无规则检查项",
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
    if summary.similarity_unavailable:
        return _mk_headline(
            f"规则检查全部通过，但模板相似度不可用（暂定得分 {score_txt}）",
            f"通过 {summary.pass_count} 项，规则扣分 0 分。{unavail_suffix.strip()}",
            "notice",
            "warning",
            "模板相似度不可用，暂按规则分评定",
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


def _raw_check_id_counts(raw_actions: Sequence[Any]) -> tuple[Counter[str], Counter[str]]:
    id_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    for item in raw_actions:
        if not isinstance(item, Mapping):
            continue
        act = str(item.get("action") or "")
        action_counts[act] += 1
        for chk in item.get("checks") or ():
            if isinstance(chk, Mapping):
                raw_id = str(chk.get("check_id") or chk.get("id") or "")
                if raw_id:
                    id_counts[raw_id] += 1
    return id_counts, action_counts


def _scoped_check_id(
    raw_chk: Mapping[str, Any],
    *,
    action: str,
    action_idx: int,
    chk_idx: int,
    id_counts: Counter[str],
    action_counts: Counter[str],
    seen: set[str],
) -> str:
    chk_action = str(raw_chk.get("action") or action)
    raw_id = str(raw_chk.get("check_id") or raw_chk.get("id") or "")
    if not raw_id:
        scoped_id = f"{chk_action or 'exam'}:{action_idx}:check_{chk_idx}"
    elif id_counts[raw_id] > 1:
        prefix = f"{action}#{action_idx}" if action_counts[action] > 1 else action
        scoped_id = f"{prefix}::{raw_id}"
    else:
        scoped_id = raw_id
    while scoped_id in seen:
        scoped_id = f"{scoped_id}#{chk_idx}"
    seen.add(scoped_id)
    return scoped_id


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

    checks: list[NormalizedCheck] = []
    seen_scoped: set[str] = set()
    for chk_idx, raw_chk in enumerate(item.get("checks") or ()):
        if not isinstance(raw_chk, Mapping):
            continue
        chk_action = str(raw_chk.get("action") or action)
        chk_label = str(raw_chk.get("action_label") or ACTIONS.get(chk_action, action_label))
        scoped_id = _scoped_check_id(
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
            )
        )

    raw_sar = item.get("shared_action_record")
    shared_record = dict(raw_sar) if isinstance(raw_sar, Mapping) else None
    sim_pct = _percent_from_unit(item.get("similarity_score"))
    rule_pct = _percent_from_unit(item.get("rule_score"))
    final_pct = _percent_from_unit(item.get("final_score"))
    sim_unavail = bool(item.get("similarity_unavailable"))
    if final_pct is None and not sim_unavail:
        final_pct = rule_pct if rule_pct is not None else (sim_pct or 0.0)

    section = ActionReportSection(
        action=action,
        action_label=action_label,
        similarity_percent=sim_pct,
        rule_percent=rule_pct,
        final_percent=final_pct,
        total_deduction_points=_float_or(
            item.get("total_deduction_points"), sum(c.applied_deduction for c in checks)
        ),
        violation_count=_int_or(
            item.get("violation_count"), sum(1 for c in checks if c.status == "violation")
        ),
        pass_count=_int_or(item.get("pass_count"), sum(1 for c in checks if c.status == "pass")),
        unable_count=_int_or(
            item.get("unable_count"), sum(1 for c in checks if c.status == "unable")
        ),
        needs_review_count=_int_or(
            item.get("needs_review_count"), sum(1 for c in checks if c.needs_review)
        ),
        checks=tuple(checks),
        timing_diagnostics=_resolve_timing_lines(item, shared_record),
        shared_action_record=shared_record,
        similarity_unavailable=sim_unavail,
        similarity_unavailable_reason=str(item.get("similarity_unavailable_reason") or "").strip(),
        similarity_note=str(item.get("similarity_note") or "").strip(),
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
) -> ExamScoreSummary:
    scoring_mode = str(exam_scoring.get("scoring_mode") or "hybrid")
    scoring_mode_label = SCORING_MODE_LABELS.get(scoring_mode, scoring_mode)

    sim_unavail = bool(exam_scoring.get("similarity_unavailable"))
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

    return ExamScoreSummary(
        scoring_mode=scoring_mode,
        scoring_mode_label=scoring_mode_label,
        combined_percent=combined_percent,
        similarity_percent=_percent_from_unit(exam_scoring.get("similarity_score")),
        rule_percent=_percent_from_unit(exam_scoring.get("rule_score")),
        total_deduction_points=_float_or(
            exam_scoring.get("total_deduction_points"),
            sum(c.applied_deduction for c in all_checks),
        ),
        violation_count=_int_or(
            exam_scoring.get("violation_count"),
            sum(1 for c in all_checks if c.status == "violation"),
        ),
        pass_count=_int_or(
            exam_scoring.get("pass_count"), sum(1 for c in all_checks if c.status == "pass")
        ),
        unable_count=_int_or(
            exam_scoring.get("unable_count"), sum(1 for c in all_checks if c.status == "unable")
        ),
        needs_review_count=_int_or(
            exam_scoring.get("needs_review_count"), sum(1 for c in all_checks if c.needs_review)
        ),
        similarity_weight=sim_weight,
        rule_weight=rule_weight,
        similarity_unavailable=sim_unavail,
        similarity_unavailable_reason=str(
            exam_scoring.get("similarity_unavailable_reason") or ""
        ).strip(),
        similarity_note=str(exam_scoring.get("similarity_note") or "").strip(),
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
    return PhaseTimelineItem(
        segment=item.segment,
        phase=item.phase,
        title=f"{prefix} · {item.title}",
        time_range_text=item.time_range_text,
        start_seconds=item.start_seconds,
        end_seconds=item.end_seconds,
        candidate_count=item.candidate_count,
        unable_count=item.unable_count,
        not_observed_count=item.not_observed_count,
        checks=item.checks,
    )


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
    id_counts, action_counts = _raw_check_id_counts(action_list)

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
    summary = _build_exam_summary(exam_scoring, all_checks)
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

    return NormalizedReportModel(
        header=header,
        headline=_exam_headline(summary, len(all_checks)),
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
