# -*- coding: utf-8 -*-
"""考试流程的公共 API：叫号状态机、名单导入、成绩台账、持久化续考、Excel/HTML 导出与片段裁剪。"""

from core.workflows.exam.clip import (
    EXAM_CLOSE_BUDGET_S,
    ClipResult,
    ExamClipStep,
    align_frame_counts,
    prepare_exam_pair,
)
from core.workflows.exam.export import (
    DEDUCTION_DETAIL_HEADERS,
    EXPORT_HEADERS,
    RULE_SUMMARY_HEADERS,
    build_row_report_model,
    collect_action_names,
    export_exam_batch_html,
    export_row_html,
    row_to_export_values,
    write_scorebook_xlsx,
)
from core.workflows.exam.persistence import (
    EXAM_SESSION_FILENAME,
    ExamSessionSummary,
    LoadedExamSession,
    list_exam_sessions,
    load_exam_session,
    save_exam_session,
    summarize_exam_session,
)
from core.workflows.exam.records import exam_config_from_dict, exam_config_to_dict
from core.workflows.exam.registry import (
    ExamSessionIdentity,
    OwnershipStatus,
    ScorebookOwnership,
    ScorebookOwnershipError,
    ScorebookRegistry,
    apply_segment_update,
    inspect_exam_session_identity,
)
from core.workflows.exam.roster import (
    IMPORT_HEADERS,
    RosterError,
    import_roster_xlsx,
    write_import_template,
)
from core.workflows.exam.scorebook import (
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    RowStatus,
    local_timestamp,
)
from core.workflows.exam.session import (
    BEGIN_FAILED_MESSAGE,
    IDLE_PHASES,
    ExamCommand,
    ExamPhase,
    ExamSession,
    ExamSessionConfig,
)

__all__ = [
    "BEGIN_FAILED_MESSAGE",
    "ClipResult",
    "DEDUCTION_DETAIL_HEADERS",
    "EXAM_CLOSE_BUDGET_S",
    "EXAM_SESSION_FILENAME",
    "EXPORT_HEADERS",
    "ExamCandidate",
    "ExamClipStep",
    "ExamCommand",
    "ExamPhase",
    "ExamResultRow",
    "ExamScorebook",
    "ExamSession",
    "ExamSessionConfig",
    "ExamSessionIdentity",
    "ExamSessionSummary",
    "IDLE_PHASES",
    "IMPORT_HEADERS",
    "LoadedExamSession",
    "OwnershipStatus",
    "RULE_SUMMARY_HEADERS",
    "RosterError",
    "RowStatus",
    "ScorebookOwnership",
    "ScorebookOwnershipError",
    "ScorebookRegistry",
    "align_frame_counts",
    "apply_segment_update",
    "build_row_report_model",
    "collect_action_names",
    "exam_config_from_dict",
    "exam_config_to_dict",
    "export_exam_batch_html",
    "export_row_html",
    "import_roster_xlsx",
    "inspect_exam_session_identity",
    "list_exam_sessions",
    "load_exam_session",
    "local_timestamp",
    "prepare_exam_pair",
    "row_to_export_values",
    "save_exam_session",
    "summarize_exam_session",
    "write_import_template",
    "write_scorebook_xlsx",
]
