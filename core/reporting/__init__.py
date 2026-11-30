"""报告层（L4）的公共 API：练习报告模型、证据帧、文本报告与历史导出渲染器、图文报告。"""

from core.reporting.evidence import (
    extract_evidence_frame,
    frame_to_data_uri,
    resolve_record_video_path,
)
from core.reporting.evidence_selection import EvidenceSelection, evidence_caption, select_evidence
from core.reporting.html import desensitize_paths, render_html_report
from core.reporting.issue_groups import group_action_issues
from core.reporting.practice_model import (
    build_report_model,
    get_headline_summary,
    group_checks_by_reason,
)
from core.reporting.practice_types import (
    REVIEW_LABELS,
    STATUS_LABELS,
    STATUS_STYLE,
    GroupedReason,
    HeadlineSummary,
    NormalizedCheck,
    NormalizedReportModel,
    PhaseTimelineItem,
    ReportHeader,
    StatusCounts,
    format_local_datetime,
)
from core.reporting.renderers import ReportRenderer, practice_report_renderers
from core.reporting.text import format_fusion, format_report
from core.reporting.timing_diagnostics import format_timing_diagnostics

__all__ = [
    "GroupedReason",
    "HeadlineSummary",
    "NormalizedCheck",
    "NormalizedReportModel",
    "PhaseTimelineItem",
    "EvidenceSelection",
    "REVIEW_LABELS",
    "ReportHeader",
    "ReportRenderer",
    "STATUS_LABELS",
    "STATUS_STYLE",
    "StatusCounts",
    "build_report_model",
    "desensitize_paths",
    "extract_evidence_frame",
    "evidence_caption",
    "format_fusion",
    "format_local_datetime",
    "format_report",
    "format_timing_diagnostics",
    "frame_to_data_uri",
    "get_headline_summary",
    "group_action_issues",
    "group_checks_by_reason",
    "practice_report_renderers",
    "render_html_report",
    "resolve_record_video_path",
    "select_evidence",
]
