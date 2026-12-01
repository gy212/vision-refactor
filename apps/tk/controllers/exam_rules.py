# -*- coding: utf-8 -*-
"""考试开考、重考、ROI、阶段/状态中文映射、按钮状态机与成绩表行格式化纯规则（无 ``tkinter`` 依赖）。"""

from __future__ import annotations

from collections.abc import Sequence

from core.evaluation import ExamScoringConfig, validate_exam_scoring_config
from core.foundation import (
    EXAM_EMPTY_HOLD_S,
    EXAM_ENTER_STABLE_S,
    EXAM_INTER_STUDENT_GAP_S,
    EXAM_MIN_RECORD_S,
    EXAM_POST_CALL_GUARD_S,
)
from core.workflows import IDLE_PHASES, ExamResultRow, ExamSession, ExamSessionConfig

from apps.tk.controllers.exam_display import (
    EXAM_PHASE_LABELS,
    EXAM_ROW_STATUS_LABELS,
    format_score_table_row,
    phase_label,
    row_status_label,
    row_values,
    scoring_mode_label,
)

RETESTABLE = frozenset({"completed", "failed", "skipped", "superseded", "cancelled"})

NO_SCOREBOOK_TEXT = (
    "尚无本场成绩台账，无法重考。\n\n"
    "正确顺序：\n"
    "1. 双摄主界面点「开始」\n"
    "2. 本面板点「开始考试」产生场次与成绩表\n"
    "3. 考生考完（或失败/跳过）后，选中该考生点「重考」\n"
    "4. 若整场已结束/中止，再点一次「开始考试」才会叫到重考行\n\n"
    "说明：仅恢复名单不会恢复旧成绩；关闭面板后重考记录不自动续接。"
)
NO_SELECTION_TEXT = (
    "请先在列表中点选一名考生（已完成 / 失败 / 跳过），再点重考。\n"
    "考试进行中未选中时，默认对当前叫号考生操作。"
)


def session_config(prefs: dict) -> ExamSessionConfig:
    return ExamSessionConfig(
        post_call_guard_s=EXAM_POST_CALL_GUARD_S.read(prefs),
        inter_student_gap_s=EXAM_INTER_STUDENT_GAP_S.read(prefs),
        enter_stable_s=EXAM_ENTER_STABLE_S.read(prefs),
        empty_hold_s=EXAM_EMPTY_HOLD_S.read(prefs),
        min_record_s=EXAM_MIN_RECORD_S.read(prefs),
    )


def roi_problem(roi: Sequence[float]) -> str | None:
    """ROI 须满足 0≤x0<x1≤1 且 0≤y0<y1≤1；不满足时返回提示。"""
    if not (0.0 <= roi[0] < roi[2] <= 1.0 and 0.0 <= roi[1] < roi[3] <= 1.0):
        return "须满足 0≤x0<x1≤1 且 0≤y0<y1≤1"
    return None


def start_refusal(session: ExamSession) -> str | None:
    """开考前的阶段与名单检查；可以开考时返回 None。"""
    if not session.rows:
        return "请先导入名单"
    if session.phase != "ready":
        if session.phase == "completed":
            return "名单已全部完成，请先选择考生并点击重考"
        if session.phase == "aborted":
            return "考试已中止，请先选择考生并点击重考"
        return f"当前阶段「{phase_label(session.phase)}」，无法重复开始"
    if not any(row.status == "pending" for row in session.rows):
        return "名单中没有待考考生，请先选择考生并点击重考"
    return None


def exam_start_guard(
    session: ExamSession,
    scoring_config: ExamScoringConfig,
    *,
    can_resume: bool = False,
) -> list[str]:
    """v2 开考联合守卫：依次校验名单、阶段/续考条件与考试评分配置（含模板约束）。"""
    errors: list[str] = []
    if not session.rows:
        errors.append("请先导入考生名单")
    elif session.phase != "ready" and not (can_resume and session.phase in {"aborted", "idle"}):
        if session.phase == "completed":
            errors.append("名单已全部完成，请先选择考生并点击队尾重考")
        elif session.phase == "aborted":
            errors.append("考试已中止，请先选择考生重考或加载可续考场次")
        else:
            errors.append(f"当前处于「{phase_label(session.phase)}」阶段，无法重复开考")
    elif not any(row.status == "pending" for row in session.rows):
        errors.append("名单中没有待考考生，请先选择考生并点击队尾重考")
    errors.extend(validate_exam_scoring_config(scoring_config))
    return errors


def retest_refusal(row: ExamResultRow, same_student: Sequence[ExamResultRow]) -> str | None:
    """设计 §7.6：failed / skipped / completed（不满意）才补考；纯 pending 无需重考。可以重考时返回 None。"""
    name = row.candidate.name
    if row.status == "processing":
        return f"{name} 正在后台比对评分（processing），请待出分后再重考。"
    if row.status == "recording":
        return (
            f"{name} 正在录制。请先「强制结束」或「跳过当前」，"
            "待本段结束后再重考；或等其正常离场完成后再补考。"
        )
    if not any(r.status in RETESTABLE for r in same_student):
        return (
            f"{name} 尚未完成首次作答（仍为等待中），无需重考。\n"
            "请等待叫号上场，或用「跳过当前」后再安排补考。"
        )
    if any(r.status == "pending" and r.attempt_index > 1 for r in same_student):
        return f"{name} 已有待考的重考行在队尾，请先考完该次再追加。"
    return None


def retest_resume_prompt(summary: str, phase_before: str) -> str:
    """终态补考入队后的提示文案：提醒考务员需再次点击开始考试才会叫号。"""
    return (
        f"{summary}\n\n"
        f"场次已从「{phase_label(phase_before)}」恢复为就绪。\n"
        "重考不会自动叫号，必须再点一次「开始考试」。\n"
        "（中止后会先续考名单中仍待考的考生，重考行在队尾。）\n\n"
        "是否现在开始考试？"
    )


def exam_button_states(
    phase: str,
    *,
    has_roster: bool,
    has_selected_row: bool,
    has_scorebook: bool,
    can_resume: bool,
    starting: bool = False,
) -> dict[str, bool]:
    """按当前考场阶段与上下文返回全部操作按钮与配置锁的启禁用状态。"""
    norm_phase = (phase or "idle").strip()
    if norm_phase not in EXAM_PHASE_LABELS:
        raise ValueError(f"未知考试阶段：{phase!r}")
    if starting:
        return {
            "start": False,
            "pause": False,
            "resume": False,
            "skip": False,
            "force_finish": False,
            "retest": False,
            "abort": True,
            "edit_config": False,
            "import_roster": False,
            "open_history": False,
            "edit_roi": False,
            "export_excel": bool(has_scorebook),
            "export_html": bool(has_scorebook and has_selected_row),
            "export_batch_html": bool(has_scorebook),
            "open_detail": bool(has_scorebook and has_selected_row),
        }
    idle_phase = norm_phase in IDLE_PHASES
    active_phase = not idle_phase
    can_start = (norm_phase == "ready" and (has_roster or can_resume)) or (
        norm_phase in {"idle", "aborted"} and can_resume
    )
    can_retest = bool(
        has_scorebook
        and (has_selected_row or norm_phase in {"calling", "wait_enter", "recording", "paused"})
    )
    return {
        "start": bool(can_start),
        "pause": norm_phase in {"calling", "wait_enter", "recording"},
        "resume": norm_phase == "paused",
        "skip": norm_phase in {"calling", "wait_enter", "recording"},
        "force_finish": norm_phase == "recording",
        "retest": can_retest,
        "abort": active_phase,
        "edit_config": idle_phase,
        "import_roster": idle_phase,
        "open_history": idle_phase,
        "edit_roi": idle_phase,
        "export_excel": bool(has_scorebook),
        "export_html": bool(has_scorebook and has_selected_row),
        "export_batch_html": bool(has_scorebook),
        "open_detail": bool(has_scorebook and has_selected_row),
    }


__all__ = [
    "EXAM_PHASE_LABELS",
    "EXAM_ROW_STATUS_LABELS",
    "NO_SCOREBOOK_TEXT",
    "NO_SELECTION_TEXT",
    "RETESTABLE",
    "exam_button_states",
    "exam_start_guard",
    "format_score_table_row",
    "phase_label",
    "retest_refusal",
    "retest_resume_prompt",
    "roi_problem",
    "row_status_label",
    "row_values",
    "scoring_mode_label",
    "session_config",
    "start_refusal",
]
