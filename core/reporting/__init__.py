"""报告层（L4）的公共 API：练习与考试报告模型、证据帧、文本报告与历史导出渲染器、图文报告。"""

from core.reporting.evidence import (
    annotate_evidence_frame,
    extract_evidence_frame,
    frame_to_data_uri,
    iter_evidence_raw_frames,
    resolve_explicit_video_path,
    resolve_record_video_path,
)
from core.reporting.evidence_frames import (
    DEFAULT_ESTIMATED_FRAME_BYTES,
    DEFAULT_RAW_FRAME_BUDGET_BYTES,
    RawFrameCache,
    RawFrameKey,
    VideoFrameReadTask,
    VideoIdentity,
    iter_planned_evidence_frames,
    plan_chunked_video_reads,
    plan_video_frame_reads,
    resolve_record_identity,
    resolve_video_identity,
    resolve_view_video_path,
)
from core.reporting.evidence_prefetch import CheckViewSelector, EvidenceFramePrefetcher
from core.reporting.evidence_selection import EvidenceSelection, evidence_caption, select_evidence
from core.reporting.exam_checks import summarize_template_review_status
from core.reporting.exam_model import build_exam_report_model
from core.reporting.html import (
    desensitize_paths,
    export_exam_html,
    render_exam_html,
    render_html_report,
    render_model_html,
)
from core.reporting.issue_groups import group_action_issues
from core.reporting.measurement_display import (
    CheckMeasurementView,
    build_check_measurement_view,
    format_check_detail_text,
)
from core.reporting.practice_model import (
    build_report_model,
    get_headline_summary,
    group_checks_by_reason,
)
from core.reporting.practice_types import (
    REVIEW_LABELS,
    SCORING_MODE_LABELS,
    STATUS_LABELS,
    STATUS_STYLE,
    ActionReportSection,
    ExamScoreSummary,
    GroupedReason,
    HeadlineSummary,
    NormalizedCheck,
    NormalizedReportModel,
    PhaseTimelineItem,
    ReportHeader,
    StatusCounts,
    format_local_datetime,
    parse_nonneg_int,
)
from core.reporting.renderers import ReportRenderer, practice_report_renderers
from core.reporting.saved_results import custom_threshold_summary
from core.reporting.text import format_fusion, format_report, render_report_text
from core.reporting.timing_diagnostics import format_timing_diagnostics

__all__ = [
    "ActionReportSection",
    "CheckMeasurementView",
    "CheckViewSelector",
    "DEFAULT_ESTIMATED_FRAME_BYTES",
    "DEFAULT_RAW_FRAME_BUDGET_BYTES",
    "EvidenceFramePrefetcher",
    "ExamScoreSummary",
    "GroupedReason",
    "HeadlineSummary",
    "NormalizedCheck",
    "NormalizedReportModel",
    "PhaseTimelineItem",
    "EvidenceSelection",
    "REVIEW_LABELS",
    "RawFrameCache",
    "RawFrameKey",
    "ReportHeader",
    "ReportRenderer",
    "SCORING_MODE_LABELS",
    "STATUS_LABELS",
    "STATUS_STYLE",
    "StatusCounts",
    "VideoFrameReadTask",
    "VideoIdentity",
    "annotate_evidence_frame",
    "build_check_measurement_view",
    "build_exam_report_model",
    "build_report_model",
    "custom_threshold_summary",
    "desensitize_paths",
    "export_exam_html",
    "extract_evidence_frame",
    "evidence_caption",
    "format_check_detail_text",
    "format_fusion",
    "format_local_datetime",
    "format_report",
    "format_timing_diagnostics",
    "frame_to_data_uri",
    "get_headline_summary",
    "group_action_issues",
    "group_checks_by_reason",
    "iter_evidence_raw_frames",
    "iter_planned_evidence_frames",
    "parse_nonneg_int",
    "plan_chunked_video_reads",
    "plan_video_frame_reads",
    "practice_report_renderers",
    "render_exam_html",
    "render_html_report",
    "render_model_html",
    "render_report_text",
    "resolve_explicit_video_path",
    "resolve_record_identity",
    "resolve_record_video_path",
    "resolve_video_identity",
    "resolve_view_video_path",
    "select_evidence",
    "summarize_template_review_status",
]
