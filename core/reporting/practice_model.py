# -*- coding: utf-8 -*-
"""学生练习报告的数据模型：把历史记录归一成结果页与图文报告共用的只读模型（原 ``feedback_report.build_report_model``）。

纯函数、无 Tk 依赖：检查项去重与守恒计数、分级标题摘要、同原因分组、相位时间线数据。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.evaluation.rules.instance_coverage import reconcile_measurement_instances
from core.evaluation.rules.sanda_v5 import (
    ACTIONS,
    PHASES,
    STANCES,
)
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.reporting.issue_groups import group_checks_by_reason
from core.reporting.practice_types import (
    REVIEW_LABELS,
    STATUS_LABELS,
    HeadlineSummary,
    NormalizedCheck,
    NormalizedReportModel,
    ReportHeader,
    StatusCounts,
    format_local_datetime,
    parse_nonneg_int,
)
from core.reporting.saved_results import (
    MISSING_CHECKS_NOTE,
    custom_threshold_summary,
    saved_checks,
    skipped_checks_note,
)
from core.reporting.measurement_display import (
    build_check_measurement_view,
    format_check_detail_text,
)
from core.reporting.timing_diagnostics import build_phase_timeline

_RERECORD_HINT = " 请重新录制：全身及拳脚入画、光线充足、减少遮挡，保留开始和结束实战式。"
_PRACTICE_STATUSES = frozenset({"candidate", "not_observed", "unable"})


def _headline(
    title: str,
    subtitle: str,
    needs_rerecord: bool,
    tone: str,
    level: str,
    reason: str,
    *,
    rerecord_hint: bool = True,
) -> HeadlineSummary:
    """组装标题摘要；需要重录时在副标题后追加统一的重录提示。"""
    if rerecord_hint and needs_rerecord:
        subtitle += _RERECORD_HINT
    return HeadlineSummary(
        title=title,
        subtitle=subtitle,
        needs_rerecord=needs_rerecord,
        status_tone=tone,
        level=level,
        reason=reason,
    )


def _is_unjudgeable(counts: StatusCounts) -> bool:
    """所有可测项（不含已撤销）都无法判断。"""
    measurable = counts.candidate_count + counts.not_observed_count + counts.unable_count
    return (
        (counts.candidate_count == 0 and counts.not_observed_count == 0 and counts.unable_count > 0)
        or (measurable > 0 and counts.unable_count == measurable)
        or (counts.total_checks > 0 and counts.unable_count == counts.total_checks)
    )


def _candidate_headline(counts: StatusCounts, needs_rerecord: bool) -> HeadlineSummary:
    """存在未撤销候选问题时的标题（第 5、6 级）。"""
    confirmed_note = (
        f"（含教师已确认 {counts.confirmed_count} 项）" if counts.confirmed_count > 0 else ""
    )
    if counts.unable_count > 0:
        return _headline(
            "分析完成，部分项目暂无法判断",
            f"优先展示发现的 {counts.candidate_count} 项疑似问题{confirmed_note}；另有 {counts.unable_count} 项因视角或标定不足未判定。",
            needs_rerecord,
            "caution",
            "warning",
            f"发现 {counts.candidate_count} 项疑似问题，且有 {counts.unable_count} 项无法判断",
        )
    return _headline(
        "发现疑似动作问题，请核对依据",
        f"总结共发现 {counts.candidate_count} 项疑似动作问题{confirmed_note}，请结合正侧代表帧与测量依据查看。",
        needs_rerecord,
        "caution",
        "warning",
        f"发现 {counts.candidate_count} 项疑似问题",
    )


def get_headline_summary(
    counts: StatusCounts, checks: list, needs_rerecord: bool
) -> HeadlineSummary:
    """Priority headline hierarchy (no grades, no penalty points)."""
    c = counts
    if c.total_checks == 0:
        return _headline(
            "暂无检查记录",
            MISSING_CHECKS_NOTE,
            needs_rerecord,
            "info",
            "info",
            "记录中无检查项",
            rerecord_hint=False,
        )
    if _is_unjudgeable(c):
        subtitle = (
            "画面有效关键点不足或遮挡严重，无法判定动作对错。建议调整机位与光线后重新录制。"
            if needs_rerecord
            else "所有检查项目均为暂无法判断（未取得有效自动判定结论，详见下方各项说明）。"
        )
        return HeadlineSummary(
            title="本次未能完成有效判断",
            subtitle=subtitle,
            needs_rerecord=needs_rerecord,
            status_tone="unable",
            level="error",
            reason="所有检查项目均为证据不足或无法判定",
        )
    if c.candidate_count == 0 and c.unable_count > 0 and c.not_observed_count > 0:
        return _headline(
            "分析完成，部分项目暂无法判断",
            f"已检查项目未见异常，另有 {c.unable_count} 项因缺少真实长度标定或有效帧不足无法判断。",
            needs_rerecord,
            "notice",
            "warning",
            "已检查项目未发现异常，部分项目因证据不足无法判定",
        )
    if c.candidate_count > 0:
        return _candidate_headline(c, needs_rerecord)
    if c.unable_count == 0 and c.not_observed_count > 0:
        return _headline(
            "已检查项目未发现问题",
            "已按现有规则检查完毕，未发现明显动作问题（二维规则仅供参考，不代表全部实战标准合格）。",
            needs_rerecord,
            "success",
            "success",
            "所有检查项目均未发现异常",
        )
    if c.revoked_count > 0:
        return _headline(
            "候选问题已全部撤销",
            "教师已撤销所有候选问题，暂无其他判定项。",
            needs_rerecord,
            "info",
            "info",
            "所有候选问题均已被教师撤销",
            rerecord_hint=False,
        )
    return _headline(
        "暂无有效判定结果",
        "检查项目未能匹配已知判定规则。",
        needs_rerecord,
        "info",
        "info",
        "未匹配到具体判定分类",
        rerecord_hint=False,
    )


def _text_or(value: Any, default: str) -> str:
    return default if value is None else str(value)


def _build_header(record: dict, result: dict) -> ReportHeader:
    """记录头：学员、动作、时间、版本与分析后端说明。"""
    action = str(record.get("action") or "stance")
    stance = str(record.get("stance") or "left")
    created_at_utc = str(record.get("createdAt") or "")
    parsed_revision = parse_nonneg_int(record.get("revision", 1))
    revision = parsed_revision if parsed_revision is not None and parsed_revision >= 1 else 1
    backend = result.get("backend", "mediapipe")
    backend_desc = (
        "MediaPipe关键点规则检查；二维投影与工程阈值待标定，不作为正式成绩。"
        if backend == "mediapipe"
        else "旧版规则检查记录；可重新分析生成MediaPipe规则结果。"
    )
    threshold_note, threshold_items = custom_threshold_summary(result.get("config"))
    return ReportHeader(
        student_id=_text_or(record.get("studentId"), "未登记学号"),
        student_name=_text_or(record.get("studentName"), ""),
        action=action,
        action_label=ACTIONS.get(action, action),
        stance=stance,
        stance_label=STANCES.get(stance, stance),
        created_at_utc=created_at_utc,
        created_at_local=format_local_datetime(created_at_utc),
        record_id=_text_or(record.get("id"), "0" * 32),
        revision=revision,
        rule_version=_text_or(result.get("ruleVersion"), "sanda-feedback-mediapipe-legacy"),
        backend_description=backend_desc,
        custom_threshold_note=threshold_note,
        custom_threshold_items=threshold_items,
    )


def _review_map(result: dict) -> dict[str, list[dict]]:
    review_map: dict[str, list[dict]] = {}
    review_history = result.get("reviewHistory", [])
    if isinstance(review_history, list):
        for entry in review_history:
            if isinstance(entry, dict) and "checkId" in entry:
                review_map.setdefault(entry["checkId"], []).append(entry)
    return review_map


def _normalize_check(
    cid: str,
    c: dict,
    audit_logs: list[dict],
    *,
    shared_phase_instances: Sequence[Mapping[str, Any]] | None = None,
) -> NormalizedCheck:
    """单个检查项归一：状态与复核取值兜底、原因回退、测量摘要。"""
    status = c.get("status")
    if status not in _PRACTICE_STATUSES:
        status = "unable"
    review = c.get("review", "pending")
    if review not in {"pending", "confirmed", "revoked"}:
        review = "pending"
    blocked_reason = c.get("blockedReason", "")
    reason = c.get("reason", "") or blocked_reason or "旧版记录未提供此信息"
    measurements = c.get("measurements", [])
    if not isinstance(measurements, list):
        measurements = []
    fusion = c.get("fusion")
    if not isinstance(fusion, dict):
        fusion = None
    segment = str(c.get("segment") or "stance")
    phase = str(c.get("phase") or "motion")
    if status != "unable" and measurements and shared_phase_instances:
        measurements, reconciled = reconcile_measurement_instances(
            measurements, shared_phase_instances, segment=segment, phase=phase
        )
        if reconciled:
            reason = summarize_check_verdict(
                status=status, measurements=measurements, fusion=fusion
            )
    check = NormalizedCheck(
        id=cid,
        code=str(c.get("code") or ""),
        name=_text_or(c.get("name"), "未命名检查项").removesuffix("（试用）"),
        body_part=_text_or(c.get("bodyPart"), "未指定部位"),
        segment=segment,
        segment_label=str(
            c.get("segmentLabel") or ACTIONS.get(c.get("segment", ""), c.get("segment", ""))
        ),
        phase=phase,
        phase_label=str(c.get("phaseLabel") or PHASES.get(c.get("phase", ""), c.get("phase", ""))),
        standard=str(c.get("standard") or ""),
        source=str(c.get("source") or ""),
        status=status,
        status_display=STATUS_LABELS[status],
        review=review,
        review_display=REVIEW_LABELS.get(review, ""),
        reason=reason,
        evidence_refs=c.get("evidence", []) if isinstance(c.get("evidence"), list) else [],
        evidence_details=(
            c.get("evidenceDetails", []) if isinstance(c.get("evidenceDetails"), list) else []
        ),
        measurements=measurements,
        fusion=fusion,
        audit_logs=audit_logs,
        view=str(c.get("view") or ""),
    )
    mview = build_check_measurement_view(check)
    return replace(
        check,
        essential_lines=mview.essential_lines,
        detail_lines=mview.detail_lines,
        audit_lines=mview.audit_lines,
        measurements_summary=format_check_detail_text(check),
    )


@dataclass
class _Buckets:
    """按守恒律分桶的检查项。"""

    candidate: list[NormalizedCheck] = field(default_factory=list)
    revoked: list[NormalizedCheck] = field(default_factory=list)
    not_observed: list[NormalizedCheck] = field(default_factory=list)
    unable: list[NormalizedCheck] = field(default_factory=list)

    def add(self, check: NormalizedCheck) -> None:
        if check.status == "candidate":
            (self.revoked if check.review == "revoked" else self.candidate).append(check)
        else:
            getattr(self, check.status).append(check)

    def counts(self, total: int) -> StatusCounts:
        confirmed = sum(1 for c in self.candidate if c.review == "confirmed")
        return StatusCounts(
            total_checks=total,
            candidate_count=len(self.candidate),
            confirmed_count=confirmed,
            unconfirmed_count=len(self.candidate) - confirmed,
            revoked_count=len(self.revoked),
            not_observed_count=len(self.not_observed),
            unable_count=len(self.unable),
        )


def _dict_field(result: dict, key: str) -> dict:
    value = result.get(key)
    return value if isinstance(value, dict) else {}


def build_report_model(record: dict) -> NormalizedReportModel:
    """Pure reduction pipeline: normalizes record into immutable presentation model."""
    result = record.get("result")
    if not isinstance(result, dict):
        result = {}
    header = _build_header(record, result)
    needs_rerecord = bool(result.get("needsRerecord", False))

    dedup: dict[str, dict] = {}
    for c in saved_checks(result):  # 按 id 去重，后出现者覆盖
        cid = c.get("id")
        if cid:
            dedup[cid] = c
    review_map = _review_map(result)
    shared_record = _dict_field(result, "sharedActionRecord")
    raw_shared_phases = shared_record.get("phaseInstances")
    shared_phases = raw_shared_phases if isinstance(raw_shared_phases, list) else None
    all_checks = [
        _normalize_check(cid, c, review_map.get(cid, []), shared_phase_instances=shared_phases)
        for cid, c in dedup.items()
    ]
    buckets = _Buckets()
    for check in all_checks:
        buckets.add(check)
    counts = buckets.counts(len(all_checks))
    assert counts.verify_conservation(), f"Conservation invariant violated: {counts}"

    headline = get_headline_summary(counts, all_checks, needs_rerecord)
    if not all_checks and result.get("summary"):
        headline.subtitle = f"保存的摘要：{result['summary']} {headline.subtitle}"
    repetitions = _dict_field(result, "repetitions")
    if repetitions and repetitions["detected"] != repetitions["expected"]:
        # Tk 与 HTML 共用此横幅；只写原始 summary 不会进入结果页。
        headline.subtitle += (
            f" 检测到 {repetitions['detected']} 次动作，应做 {repetitions['expected']} 次。"
        )
    if repetitions.get("incompleteRecovery"):
        headline.subtitle += " 存在打出后保持的动作，尚未观察到收回。"
    skipped_note = skipped_checks_note(result, len(all_checks))
    if skipped_note:
        headline.subtitle += f" {skipped_note}"

    evidence_catalog: dict[str, dict] = {}
    for ev in result.get("evidence", []):
        if isinstance(ev, dict) and "id" in ev:
            evidence_catalog[ev["id"]] = ev

    return NormalizedReportModel(
        header=header,
        headline=headline,
        counts=counts,
        phases=build_phase_timeline(header.action, all_checks, _dict_field(result, "phaseWindows")),
        candidate_groups=group_checks_by_reason(buckets.candidate),
        candidate_checks=buckets.candidate,
        revoked_checks=buckets.revoked,
        not_observed_checks=buckets.not_observed,
        unable_checks=buckets.unable,
        all_checks=all_checks,
        evidence_catalog=evidence_catalog,
        diagnostics=_dict_field(result, "diagnostics"),
        capture=_dict_field(result, "capture"),
        alignment=_dict_field(result, "alignment"),
        needs_rerecord=needs_rerecord,
    )
