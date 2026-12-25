# -*- coding: utf-8 -*-
"""学生练习报告的只读数据模型定义与时间格式化（结果页、文本报告、离线 HTML 报告共用）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from numbers import Integral, Real
import re
from types import MappingProxyType
from typing import Any

WIN_UNC_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\)(?:[^\\/\r\n\"\'<>,;，。]+[\\/])*(?:[^\\/\r\n\"\'<>,;，。]*\.[a-zA-Z0-9_]+|[^ \t\\/\r\n\"\'<>,;，。]+)"
)
UNIX_PATH_RE = re.compile(
    r"/(?:home|Users)/(?:[^\\/\r\n\"\'<>,;，。]+[\\/])*(?:[^\\/\r\n\"\'<>,;，。]*\.[a-zA-Z0-9_]+|[^ \t\\/\r\n\"\'<>,;，。]+)"
)
EXAM_REVIEW_STATUSES = frozenset(
    {"pending", "confirmed", "revoked", "adjudicated_violation", "adjudicated_pass"}
)

STATUS_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "candidate": "发现疑似问题",
        "not_observed": "已检查未发现问题",
        "unable": "暂无法判断",
        "violation": "违规扣分",
        "pass": "通过",
    }
)

REVIEW_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "confirmed": "教师已确认",
        "revoked": "教师已撤销",
        "adjudicated_violation": "考官判违规",
        "adjudicated_pass": "考官判通过",
    }
)

AUDIT_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "pending": "待复核",
        "confirmed": "已确认",
        "revoked": "已撤销",
        "adjudicated_violation": "考官判违规",
        "adjudicated_pass": "考官判通过",
    }
)

PRACTICE_REVIEW_PENDING_LABEL = "待教师复核"
EXAM_MACHINE_VIOLATION_LABEL = "机判违规"

REPORT_SECTION_TITLES: Mapping[str, str] = MappingProxyType(
    {
        "practice_candidate": "需要关注的问题项",
        "practice_unable": "暂无法判断的项目",
        "practice_revoked": "教师已撤销的项目",
        "practice_not_observed": "已检查未发现问题的项目",
        "practice_no_candidates": "当前没有未撤销的疑似问题；不代表全部动作标准合格。",
        "practice_revoked_note": (
            "说明：以下项目原为系统标记的疑似问题，经教师复核确认为误报并撤销，已从待关注列表中移出。"
        ),
        "exam_revoked_pill": "已撤销违规",
    }
)

PRACTICE_STATUS_FILTER_LABELS: tuple[tuple[str, str], ...] = (
    ("all", "全部"),
    ("candidate", STATUS_LABELS["candidate"]),
    ("not_observed", STATUS_LABELS["not_observed"]),
    ("unable", STATUS_LABELS["unable"]),
    ("revoked", AUDIT_LABELS["revoked"]),
)

EXAM_STATUS_FILTER_LABELS: tuple[tuple[str, str], ...] = (
    ("all", "全部"),
    ("violation", STATUS_LABELS["violation"]),
    ("unable", STATUS_LABELS["unable"]),
    ("pass", STATUS_LABELS["pass"]),
    ("reviewed", "已改判"),
)


def format_revision_label(revision: int) -> str:
    """将记录修订号格式化为面向教师的中文版本文案。"""
    return f"第 {int(revision)} 版"


SCORING_MODE_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "rules_only": "纯规则扣分",
        "hybrid": "模板相似度 + 规则扣分",
        "template_only": "纯模板相似度",
    }
)

# Style A 状态视觉令牌唯一事实来源（HTML 报告图标/时间线、图标脚本与桌面结果页共用）。
STATUS_STYLE: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "candidate": MappingProxyType(
            {
                "fg": "#92400E",
                "bg": "#FFF7ED",
                "border": "#FED7AA",
                "text": STATUS_LABELS["candidate"],
            }
        ),
        "not_observed": MappingProxyType(
            {
                "fg": "#166534",
                "bg": "#F0FDF4",
                "border": "#BBF7D0",
                "text": STATUS_LABELS["not_observed"],
            }
        ),
        "unable": MappingProxyType(
            {
                "fg": "#475569",
                "bg": "#F1F5F9",
                "border": "#E2E8F0",
                "text": STATUS_LABELS["unable"],
            }
        ),
        "revoked": MappingProxyType(
            {
                "fg": "#6B7280",
                "bg": "#F9FAFB",
                "border": "#E5E7EB",
                "text": REVIEW_LABELS["revoked"],
            }
        ),
        "violation": MappingProxyType(
            {
                "fg": "#991B1B",
                "bg": "#FEF2F2",
                "border": "#FECACA",
                "text": STATUS_LABELS["violation"],
            }
        ),
        "pass": MappingProxyType(
            {
                "fg": "#166534",
                "bg": "#F0FDF4",
                "border": "#BBF7D0",
                "text": STATUS_LABELS["pass"],
            }
        ),
        "adjudicated_violation": MappingProxyType(
            {
                "fg": "#991B1B",
                "bg": "#FEF2F2",
                "border": "#FECACA",
                "text": REVIEW_LABELS["adjudicated_violation"],
            }
        ),
        "adjudicated_pass": MappingProxyType(
            {
                "fg": "#166534",
                "bg": "#F0FDF4",
                "border": "#BBF7D0",
                "text": REVIEW_LABELS["adjudicated_pass"],
            }
        ),
    }
)


@dataclass(frozen=True)
class StatusCounts:
    """Strictly conserved check item counters."""

    total_checks: int  # 原始去重检查项总数
    candidate_count: int  # 当前未撤销候选数 (unconfirmed + confirmed)
    confirmed_count: int  # 教师已确认数
    unconfirmed_count: int  # 待教师确认数
    revoked_count: int  # 教师已撤销数
    not_observed_count: int  # 已检查未发现问题数
    unable_count: int  # 暂无法判断数

    def verify_conservation(self) -> bool:
        """Verify strict item conservation."""
        cat_sum = (
            self.candidate_count + self.not_observed_count + self.unable_count + self.revoked_count
        )
        sub_sum = self.unconfirmed_count + self.confirmed_count
        return cat_sum == self.total_checks and sub_sum == self.candidate_count


@dataclass
class ReportHeader:
    """Header metadata desensitized for presentation."""

    student_id: str
    student_name: str
    action: str
    action_label: str
    stance: str
    stance_label: str
    created_at_utc: str
    created_at_local: str
    record_id: str
    revision: int
    rule_version: str
    backend_description: str
    expires_at_utc: str = ""
    expires_at_local: str = "时间未记录"
    student_class: str = ""
    exam_run_id: str = ""
    attempt_index: int = 1
    custom_threshold_note: str = ""
    custom_threshold_items: tuple[str, ...] = ()


@dataclass
class HeadlineSummary:
    """Headline and priority status tone."""

    title: str  # 主标题文案
    subtitle: str  # 辅标题/引导说明
    needs_rerecord: bool  # 是否需要重新录制
    status_tone: str  # "warning" | "caution" | "notice" | "info" | "success"
    level: str  # "error" | "warning" | "info" | "success"
    reason: str  # 决策原因


@dataclass
class NormalizedCheck:
    """Clean, normalized check entry with diagnostics and review state."""

    id: str
    code: str
    name: str
    body_part: str
    segment: str
    segment_label: str
    phase: str
    phase_label: str
    standard: str
    source: str
    status: str  # "candidate" | "not_observed" | "unable" | "violation" | "pass"
    status_display: str  # 判定状态中文标签
    review: (
        str  # "pending" | "confirmed" | "revoked" | "adjudicated_violation" | "adjudicated_pass"
    )
    review_display: str  # "" | 复核中文标签
    reason: str
    evidence_refs: list[str] = field(default_factory=list)
    measurements_summary: str = ""
    measurements: list[dict] = field(default_factory=list)
    fusion: dict | None = None
    audit_logs: list[dict] = field(default_factory=list)
    evidence_details: list[dict] = field(default_factory=list)
    members: tuple[NormalizedCheck, ...] = ()
    machine_status: str = ""
    deduction_points: float = 0.0
    applied_deduction: float = 0.0
    needs_review: bool = False
    action: str = ""
    action_label: str = ""
    skip_reason: str = ""
    view: str = ""
    essential_lines: tuple[str, ...] = ()
    detail_lines: tuple[str, ...] = ()
    audit_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExamScoreSummary:
    """考试成绩摘要只读值对象。"""

    scoring_mode: str
    scoring_mode_label: str
    combined_percent: int | None
    similarity_percent: float | None
    rule_percent: float | None
    total_deduction_points: float
    violation_count: int
    pass_count: int
    unable_count: int
    needs_review_count: int
    similarity_weight: float
    rule_weight: float
    similarity_unavailable: bool = False
    similarity_unavailable_reason: str = ""
    similarity_note: str = ""


@dataclass(frozen=True)
class ActionReportSection:
    """单动作考试评定分区只读值对象。"""

    action: str
    action_label: str
    similarity_percent: float | None
    rule_percent: float | None
    final_percent: float | None
    total_deduction_points: float
    violation_count: int
    pass_count: int
    unable_count: int
    needs_review_count: int
    checks: tuple[NormalizedCheck, ...] = ()
    timing_diagnostics: tuple[str, ...] = ()
    shared_action_record: dict[str, Any] | None = None
    similarity_unavailable: bool = False
    similarity_unavailable_reason: str = ""
    similarity_note: str = ""


@dataclass
class PhaseTimelineItem:
    """Timeline stage representation."""

    segment: str
    phase: str
    title: str
    time_range_text: str
    start_seconds: float
    end_seconds: float
    candidate_count: int
    unable_count: int
    not_observed_count: int
    checks: list[NormalizedCheck] = field(default_factory=list)


@dataclass
class GroupedReason:
    """Cluster of checks sharing the identical reason."""

    reason: str
    phase: str
    view: str
    count: int
    checks: list[NormalizedCheck] = field(default_factory=list)


@dataclass
class NormalizedReportModel:
    """Root model for UI result panel and offline HTML export."""

    header: ReportHeader
    headline: HeadlineSummary
    counts: StatusCounts
    phases: list[PhaseTimelineItem]
    candidate_groups: list[GroupedReason]
    candidate_checks: list[NormalizedCheck]  # Active (unconfirmed + confirmed)
    revoked_checks: list[NormalizedCheck]  # Excluded from candidate list
    not_observed_checks: list[NormalizedCheck]
    unable_checks: list[NormalizedCheck]
    all_checks: list[NormalizedCheck]  # Deduplicated by id
    evidence_catalog: dict[str, dict]  # Keyed by evidence ID
    diagnostics: dict[str, Any]
    capture: dict[str, Any]
    alignment: dict[str, Any]
    needs_rerecord: bool
    report_mode: str = "practice"
    exam_score_summary: ExamScoreSummary | None = None
    action_sections: tuple[ActionReportSection, ...] = ()
    saved_summary: str = ""
    skipped_checks_note: str = ""
    fusion_method: str = ""
    pose_variant: str = ""
    phase_windows: dict[str, Any] = field(default_factory=dict)

    @property
    def checks(self) -> list[NormalizedCheck]:
        return self.all_checks

    @property
    def candidate_items(self) -> list[NormalizedCheck]:
        return self.candidate_checks

    @property
    def revoked_items(self) -> list[NormalizedCheck]:
        return self.revoked_checks

    @property
    def not_observed_items(self) -> list[NormalizedCheck]:
        return self.not_observed_checks

    @property
    def unable_items(self) -> list[NormalizedCheck]:
        return self.unable_checks


def finite_float(value: object, *, allow_str: bool = False) -> float | None:
    """将外部数值安全转为有限浮点数；拒绝布尔值与字节串，非有限、非法类型或溢出返回 None。"""
    allowed = (Real, str) if allow_str else Real
    if isinstance(value, bool) or not isinstance(value, allowed):
        return None
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def parse_nonneg_int(value: object) -> int | None:
    """将外部数值安全转为非负整数；拒绝布尔、字节串、非有限值、负数及非整数小数。"""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, Integral):
            parsed = int(value)
            return parsed if parsed >= 0 else None
        if isinstance(value, Real):
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
                return None
            return int(numeric)
        if isinstance(value, str):
            text = value.strip()
            return int(text) if text.isascii() and text.isdigit() else None
    except (OverflowError, TypeError, ValueError):
        return None
    return None


def clean_text(value: Any, default: str = "", *, allow_empty: bool = False) -> str:
    """仅接受非空白字符串并去首尾空白；拒绝 ``None``、布尔及非 ``str`` 脏值。"""
    if not isinstance(value, str):
        return "" if allow_empty else default
    cleaned = value.strip()
    if cleaned:
        return cleaned
    return "" if allow_empty else default


def desensitize_paths(text: str) -> str:
    """Strip or replace Windows and Unix absolute filesystem paths to avoid machine leaks."""
    if not isinstance(text, str):
        return text
    cleaned = WIN_UNC_PATH_RE.sub("[已脱敏路径]", text)
    return UNIX_PATH_RE.sub("[已脱敏路径]", cleaned)


def normalize_exam_review_mapping(
    raw_review: Mapping[str, Any], machine_status: str
) -> tuple[str, dict[str, Any] | None]:
    """统一归一考试复核映射并返回 ``(复核状态码, 审计日志或 None)``。"""
    code = str(
        raw_review.get("status") or raw_review.get("after") or raw_review.get("decision") or ""
    )
    if code not in EXAM_REVIEW_STATUSES:
        verdict = str(raw_review.get("verdict") or "")
        verdict_map = {
            "violation": "confirmed" if machine_status == "violation" else "adjudicated_violation",
            "pass": "revoked" if machine_status == "violation" else "adjudicated_pass",
        }
        code = verdict_map.get(verdict, "pending")
    note = str(raw_review.get("note") or raw_review.get("reason") or "")
    teacher = str(raw_review.get("reviewer") or raw_review.get("teacher") or "考官")
    at = str(raw_review.get("at") or raw_review.get("updated_at") or "")
    entry = (
        {"after": code, "teacher": teacher, "reason": note, "at": at}
        if (code != "pending" or note or at)
        else None
    )
    return code, entry


def _format_local_dt(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        local_dt = dt.astimezone()
        offset = local_dt.utcoffset()
        hours = int(offset.total_seconds() // 3600) if offset else 0
        tz_str = f"UTC{hours:+d}" if hours != 0 else "UTC"
        return local_dt.strftime("%Y-%m-%d %H:%M:%S") + f" ({tz_str})"
    except (OverflowError, OSError, ValueError):
        return dt.isoformat()


def format_local_datetime(iso_str: Any) -> str:
    """Convert UTC ISO 8601 string to local time formatted string."""
    cleaned = clean_text(iso_str)
    if not cleaned:
        return "时间未记录"
    try:
        dt = datetime.fromisoformat(cleaned)
    except (TypeError, ValueError):
        return cleaned
    return _format_local_dt(dt)


def format_export_datetime(value: datetime | str | None) -> str:
    """格式化导出生成时间；缺省、布尔、非 ``(datetime, str)`` 或纯空白返回空串。"""
    if value is None or isinstance(value, bool) or not isinstance(value, (datetime, str)):
        return ""
    if isinstance(value, datetime):
        return _format_local_dt(value)
    cleaned = clean_text(value)
    return format_local_datetime(cleaned) if cleaned else ""


def audit_log_parts(audit: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """提取单条复核记录的 ``(时间, 复核人, 裁定标签, 备注原因)``。"""
    decision = AUDIT_LABELS.get(clean_text(audit.get("after")), "已记录")
    when = format_local_datetime(audit.get("at"))
    teacher = clean_text(audit.get("teacher"))
    reason = clean_text(audit.get("reason"))
    return when, teacher, decision, reason
