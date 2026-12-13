# -*- coding: utf-8 -*-
"""考试工作台与成绩表纯展示文案格式化（无 ``tkinter`` 依赖，无状态副作用）。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.reporting import SCORING_MODE_LABELS, summarize_template_review_status
from core.workflows import IDLE_PHASES, ExamResultRow, ExamSession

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


def _format_row_note(row_like: Any, *, status: str, cand_note: str, review_note: str = "") -> str:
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
    if cand_note.strip():
        parts.append(cand_note.strip())
    if review_note:
        parts.append(review_note)
    elif warnings and not err_msg and not cand_note.strip():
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

    tpl_needs_review, missing_actions, review_note = summarize_template_review_status(exam_scoring)
    if sim_score is None and tpl_needs_review:
        sim_text = "无法判定"
    elif sim_score is not None and tpl_needs_review:
        suffix = "(部分暂计)" if missing_actions else "(暂定)"
        sim_text = f"{float(sim_score) * 100.0:.1f}%{suffix}"
    else:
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
    if combined_percent is not None:
        combined_text = (
            f"{int(combined_percent)}分(暂定)" if tpl_needs_review else f"{int(combined_percent)}分"
        )
    elif tpl_needs_review and status in {"completed", "superseded"}:
        combined_text = "暂无法评定"
    else:
        combined_text = "—"
    note_text = _format_row_note(
        row_like, status=status, cand_note=cand_note, review_note=review_note
    )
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


def candidate_texts(session: ExamSession) -> tuple[str, str]:
    """格式化工作台顶部「当前考生 / 下一位」提示文案。"""
    if session.phase not in IDLE_PHASES and session.current is not None:
        cand = session.current.candidate
        suffix = (
            f"（第{session.current.attempt_index}次）" if session.current.attempt_index > 1 else ""
        )
        current_text = f"当前考生：{cand.order}号 {cand.name}（{cand.student_id}）{suffix}"
        nxt = next((r for r in session.rows[session.pointer + 1 :] if r.status == "pending"), None)
        next_text = (
            f"下一位：{nxt.candidate.order}号 {nxt.candidate.name}"
            if nxt is not None
            else "下一位：—（最后一位）"
        )
        return current_text, next_text
    nxt = next((r for r in session.rows if r.status == "pending"), None)
    next_text = f"下一位：{nxt.candidate.order}号 {nxt.candidate.name}" if nxt else "下一位：—"
    return "当前考生：—", next_text


def session_banner_text(
    session: ExamSession,
    *,
    has_scorebook: bool,
    run_dir: Path | None,
    exam_config: Any,
) -> str:
    """格式化工作台顶部当前场次摘要横幅。"""
    if has_scorebook:
        run_label = session.run_id or (run_dir.name if run_dir else "当前场次")
        mode = (
            exam_config.get("scoring_mode", "")
            if isinstance(exam_config, Mapping)
            else getattr(exam_config, "scoring_mode", "")
        )
        return f"场次：{run_label} · {scoring_mode_label(str(mode or ''))} · {phase_label(session.phase)}"
    if session.rows:
        return f"场次：未开始（已导入 {len(session.rows)} 名考生）"
    return "场次：未开始（可先配置考题并导入名单）"
