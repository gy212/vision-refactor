# -*- coding: utf-8 -*-
"""考试开考、重考、ROI、阶段/状态中文映射、按钮状态机与成绩表行格式化纯规则（无 ``tkinter`` 依赖）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from core.evaluation import ExamScoringConfig, validate_exam_scoring_config
from core.foundation import (
    EXAM_EMPTY_HOLD_S,
    EXAM_ENTER_STABLE_S,
    EXAM_INTER_STUDENT_GAP_S,
    EXAM_MIN_RECORD_S,
    EXAM_POST_CALL_GUARD_S,
)
from core.reporting import SCORING_MODE_LABELS
from core.workflows import IDLE_PHASES, ExamResultRow, ExamSession, ExamSessionConfig

RETESTABLE = frozenset({"completed", "failed", "skipped", "superseded", "cancelled"})

EXAM_PHASE_LABELS: dict[str, str] = {
    "idle": "未开始",
    "ready": "就绪",
    "calling": "叫号中",
    "wait_enter": "等待进框",
    "recording": "录制中",
    "finishing": "收尾评分",
    "paused": "已暂停",
    "completed": "已完成",
    "aborted": "已中止",
}

EXAM_ROW_STATUS_LABELS: dict[str, str] = {
    "pending": "等待中",
    "recording": "录制中",
    "processing": "评分中",
    "completed": "已完成",
    "skipped": "已跳过",
    "failed": "失败",
    "superseded": "已覆盖",
    "cancelled": "已取消",
}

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


def phase_label(phase: str) -> str:
    """将考试内部阶段名译为中文展示文案。"""
    key = str(phase or "").strip()
    return EXAM_PHASE_LABELS.get(key, key or "未知阶段")


def row_status_label(status: str) -> str:
    """将成绩行内部状态译为中文展示文案。"""
    key = str(status or "").strip()
    return EXAM_ROW_STATUS_LABELS.get(key, key or "未知")


def scoring_mode_label(mode: str) -> str:
    """将计分模式标识译为中文展示文案。"""
    key = str(mode or "").strip()
    return SCORING_MODE_LABELS.get(key, key or "—")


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
) -> dict[str, bool]:
    """按当前考场阶段与上下文返回全部操作按钮与配置锁的启禁用状态。"""
    norm_phase = (phase or "idle").strip()
    if norm_phase not in EXAM_PHASE_LABELS:
        raise ValueError(f"未知考试阶段：{phase!r}")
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


def _read_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _format_compact_points(value: float) -> str:
    numeric = float(value)
    if numeric == 0.0:
        return "0"
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:.1f}".rstrip("0").rstrip(".")


def _format_issues_column(
    *,
    status: str,
    scoring_mode: str,
    exam_scoring: Any,
    rule_score: Any,
    violation_count: Any,
    needs_review_count: Any,
    total_deduction: Any,
    pass_count: Any = None,
    unable_count: Any = None,
) -> str:
    if scoring_mode == "template_only" and status in {"completed", "superseded"}:
        return "免规则"
    has_rule_payload = (
        rule_score is not None
        or isinstance(exam_scoring, Mapping)
        or scoring_mode in {"rules_only", "hybrid"}
        or int(violation_count or 0) > 0
        or int(needs_review_count or 0) > 0
        or int(pass_count or 0) > 0
        or int(unable_count or 0) > 0
    )
    if not has_rule_payload or (
        status not in {"completed", "superseded"} and exam_scoring is None and rule_score is None
    ):
        return "—"
    v_cnt = int(violation_count or 0)
    r_cnt = int(needs_review_count or 0)
    ded = float(total_deduction or 0.0)
    parts: list[str] = []
    if v_cnt > 0:
        parts.append(f"{v_cnt}违(-{_format_compact_points(ded)}分)")
    if r_cnt > 0:
        parts.append(f"{r_cnt}待复核")
    return " · ".join(parts) if parts else "全通过"


def _candidate_meta(row_like: Any) -> tuple[str, str, str, str]:
    candidate = _read_field(row_like, "candidate", None)
    src = candidate if candidate is not None else row_like
    return (
        str(_read_field(src, "order", _read_field(row_like, "order", ""))),
        str(_read_field(src, "student_id", _read_field(row_like, "student_id", ""))),
        str(_read_field(src, "name", _read_field(row_like, "name", ""))),
        str(_read_field(src, "note", _read_field(row_like, "note", "")) or ""),
    )


def _pick_metric(row_like: Any, exam_scoring: Any, key: str) -> Any:
    val = _read_field(row_like, key, None)
    if val is None and isinstance(exam_scoring, Mapping):
        return exam_scoring.get(key)
    return val


def _format_subscore_text(
    value: Any,
    *,
    unit_suffix: str,
    exempt_mode: str,
    exempt_label: str,
    scoring_mode: str,
    status: str,
) -> str:
    if value is not None:
        return f"{float(value) * 100.0:.1f}{unit_suffix}"
    if scoring_mode == exempt_mode and status in {"completed", "superseded"}:
        return exempt_label
    return "—"


def _format_row_note(row_like: Any, *, status: str, cand_note: str) -> str:
    attempt = int(_read_field(row_like, "attempt_index", 1) or 1)
    is_scoring = bool(_read_field(row_like, "is_scoring_row", True))
    err_msg = str(_read_field(row_like, "error_message", "") or "").strip()
    warnings = _read_field(row_like, "warnings", ()) or ()
    parts: list[str] = []
    if attempt > 1:
        parts.append(f"第{attempt}次")
    if not is_scoring:
        parts.append("已覆盖" if status == "superseded" else "非计分行")
    if err_msg:
        parts.append(err_msg)
    elif cand_note.strip():
        parts.append(cand_note.strip())
    elif warnings:
        parts.append("；".join(str(w) for w in warnings if w))
    return " · ".join(parts)


def format_score_table_row(row_like: Any) -> tuple[str, ...]:
    """将成绩行格式化为 9 列中文表行，兼顾旧 ``ExamResultRow``、v2 扩展行与字典/替身。"""
    order, student_id, name, cand_note = _candidate_meta(row_like)
    status = str(_read_field(row_like, "status", "pending") or "pending")
    exam_scoring = _read_field(row_like, "exam_scoring", None)
    scoring_mode = str(_pick_metric(row_like, exam_scoring, "scoring_mode") or "")
    sim_score = _pick_metric(row_like, exam_scoring, "similarity_score")
    rule_score = _pick_metric(row_like, exam_scoring, "rule_score")
    violation_count = _pick_metric(row_like, exam_scoring, "violation_count")
    pass_count = _pick_metric(row_like, exam_scoring, "pass_count")
    unable_count = _pick_metric(row_like, exam_scoring, "unable_count")
    needs_review_count = _pick_metric(row_like, exam_scoring, "needs_review_count")
    if needs_review_count is None:
        needs_review_count = unable_count
    total_deduction = _pick_metric(row_like, exam_scoring, "total_deduction_points")
    combined_percent = _pick_metric(row_like, exam_scoring, "combined_percent")

    sim_text = _format_subscore_text(
        sim_score,
        unit_suffix="%",
        exempt_mode="rules_only",
        exempt_label="免模板",
        scoring_mode=scoring_mode,
        status=status,
    )
    rule_text = _format_subscore_text(
        rule_score,
        unit_suffix="分",
        exempt_mode="template_only",
        exempt_label="免规则",
        scoring_mode=scoring_mode,
        status=status,
    )
    issues_text = _format_issues_column(
        status=status,
        scoring_mode=scoring_mode,
        exam_scoring=exam_scoring,
        rule_score=rule_score,
        violation_count=violation_count,
        needs_review_count=needs_review_count,
        total_deduction=total_deduction,
        pass_count=pass_count,
        unable_count=unable_count,
    )
    combined_text = f"{int(combined_percent)}分" if combined_percent is not None else "—"
    note_text = _format_row_note(row_like, status=status, cand_note=cand_note)
    return (
        order,
        student_id,
        name,
        row_status_label(status),
        sim_text,
        rule_text,
        issues_text,
        combined_text,
        note_text,
    )


def row_values(row: ExamResultRow) -> tuple:
    """将考试成绩行格式化为表格显示列元组（供工作台成绩表兼容调用）。"""
    score = "" if row.combined_percent is None else str(row.combined_percent)
    return (row.candidate.order, row.candidate.student_id, row.candidate.name, row.status, score)
