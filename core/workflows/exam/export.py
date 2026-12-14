# -*- coding: utf-8 -*-
"""考试成绩导出编排：Excel 成绩汇总与扣分明细表写出、以及考生单人/批量离线 HTML 图文报告导出。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from core.evaluation import ACTIONS, PHASES, unit_score_to_percent
from core.foundation.atomic_io import atomic_target
from core.reporting import (
    REVIEW_LABELS,
    SCORING_MODE_LABELS,
    STATUS_LABELS,
    NormalizedReportModel,
    build_exam_report_model,
    export_exam_html,
)
from core.workflows.exam.boundary import relocate_exam_video_path
from core.workflows.exam.records import ExamResultRow, resolve_row_combined_percent

_logger = logging.getLogger(__name__)
_FORMULA_PREFIXES = ("=", "+", "-", "@")

if TYPE_CHECKING:
    from core.workflows.exam.scorebook import ExamScorebook

EXPORT_HEADERS = (
    "序号",
    "学号",
    "姓名",
    "班级",
    "综合分",
    "正面分",
    "侧面分",
    "状态",
    "错误信息",
    "片段ID",
    "录制目录",
    "叫号时间",
    "开录时间",
    "结束时间",
    "备注",
    "尝试次数",
    "是否计分行",
)

RULE_SUMMARY_HEADERS = (
    "计分模式",
    "相似度分",
    "规则分",
    "总扣分",
    "违规项数",
    "通过项数",
    "无法判定数",
    "待复核项数",
)

DEDUCTION_DETAIL_HEADERS = (
    "序号",
    "学号",
    "姓名",
    "尝试次",
    "计分行",
    "动作",
    "阶段",
    "检查项",
    "机判状态",
    "最终状态",
    "扣分",
    "复核状态",
    "复核备注",
    "无法判定原因",
)

_SKIP_REASON_LABELS = {
    "missing_landmarks": "后端缺少所需关键点，暂无法判断",
    "insufficient_valid_frames": "有效帧不足，暂无法判断",
    "phase_not_found": "未检测到对应动作阶段，暂无法判断",
}


def _format_front_side_export(score: float | None) -> str | float:
    if score is None:
        return ""
    return round(float(score) * 100.0, 1)


def collect_action_names(rows: Iterable[ExamResultRow]) -> list[str]:
    """按各行首次出现顺序收集所有动作名（去重保序）→ 宽表动作列顺序。"""
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row.action_scores:
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def _rule_summary_values(row: ExamResultRow) -> list[Any]:
    es = row.exam_scoring if isinstance(row.exam_scoring, Mapping) else None
    mode = str(row.scoring_mode or (es.get("scoring_mode") if es else "") or "")
    if not mode and es is None:
        return [""] * len(RULE_SUMMARY_HEADERS)
    sim_score = row.similarity_score
    if sim_score is None and es is not None:
        sim_score = es.get("similarity_score")
    rule_score = row.rule_score
    if rule_score is None and es is not None:
        rule_score = es.get("rule_score")
    ded_points = (
        row.total_deduction_points
        if es is None
        else float(es.get("total_deduction_points", row.total_deduction_points) or 0.0)
    )
    viol_n = (
        row.violation_count
        if es is None
        else int(es.get("violation_count", row.violation_count) or 0)
    )
    pass_n = row.pass_count if es is None else int(es.get("pass_count", row.pass_count) or 0)
    unable_n = (
        row.unable_count if es is None else int(es.get("unable_count", row.unable_count) or 0)
    )
    review_n = (
        row.needs_review_count
        if es is None
        else int(es.get("needs_review_count", row.needs_review_count) or 0)
    )
    return [
        SCORING_MODE_LABELS.get(mode, mode),
        _format_front_side_export(sim_score),
        _format_front_side_export(rule_score),
        round(float(ded_points), 1),
        int(viol_n),
        int(pass_n),
        int(unable_n),
        int(review_n),
    ]


def row_to_export_values(
    row: ExamResultRow,
    action_names: list[str] | None = None,
    *,
    include_rule_summary: bool = False,
) -> list[Any]:
    """将单条考生台账行转为 Excel 导出行（严格保持前 17 列及 ``<动作>分`` 列序向下兼容）。"""
    err = (
        f"{row.error_code}: {row.error_message}"
        if row.error_code and row.error_message
        else str(row.error_code or row.error_message or "")
    )
    export_pct = resolve_row_combined_percent(row)
    values: list[Any] = [
        row.candidate.order,
        row.candidate.student_id,
        row.candidate.name,
        row.candidate.class_name,
        export_pct if export_pct is not None else "",
        _format_front_side_export(row.front_score),
        _format_front_side_export(row.side_score),
        row.status,
        err,
        row.segment_id or "",
        row.segment_dir or "",
        row.called_at or "",
        row.record_started_at or "",
        row.record_ended_at or "",
        row.candidate.note,
        row.attempt_index,
        "是" if row.is_scoring_row else "否",
    ]
    # 动作分列追加表尾：×100 一位小数，缺失动作留空
    for name in action_names or []:
        values.append(_format_front_side_export(row.action_scores.get(name)))
    if include_rule_summary:
        values.extend(_rule_summary_values(row))
    return values


def _is_formula_like_text(value: str) -> bool:
    stripped = value.lstrip()
    return bool(stripped) and stripped.startswith(_FORMULA_PREFIXES)


def _write_xlsx_row(ws: Any, row_idx: int, values: Iterable[Any], illegal_re: Any) -> None:
    for col_idx, raw in enumerate(values, start=1):
        val = illegal_re.sub("", raw) if isinstance(raw, str) else raw
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.value = val
        if isinstance(val, str) and _is_formula_like_text(val):
            cell.data_type = "s"
            cell.number_format = "@"
            cell.quotePrefix = True


def _collect_deduction_detail_rows(rows: Iterable[ExamResultRow]) -> list[list[Any]]:
    detail_rows: list[list[Any]] = []
    for row in rows:
        es = row.exam_scoring
        if not isinstance(es, Mapping):
            continue
        scoring_mark = "是" if row.is_scoring_row else "否"
        for act in es.get("actions") or ():
            if not isinstance(act, Mapping):
                continue
            action_id = str(act.get("action") or "")
            action_label = str(act.get("action_label") or ACTIONS.get(action_id, action_id))
            for chk in act.get("checks") or ():
                if not isinstance(chk, Mapping):
                    continue
                machine = str(chk.get("machine_status") or chk.get("effective_status") or "unable")
                effective = str(chk.get("effective_status") or machine)
                review = chk.get("review") if isinstance(chk.get("review"), Mapping) else None
                if (
                    machine not in {"violation", "unable"}
                    and effective not in {"violation", "unable"}
                    and review is None
                ):
                    continue
                phase_id = str(chk.get("phase") or "")
                phase_label = str(
                    chk.get("phase_label")
                    or chk.get("phaseLabel")
                    or PHASES.get(phase_id, phase_id)
                )
                check_name = str(chk.get("name") or chk.get("check_id") or "")
                deduction = round(float(chk.get("applied_deduction") or 0.0), 1)
                if review is not None:
                    rev_status = str(review.get("status") or "")
                    rev_label = REVIEW_LABELS.get(rev_status, rev_status)
                    rev_note = str(review.get("note") or "")
                else:
                    rev_label = (
                        "待复核" if (chk.get("needs_review") or effective == "unable") else ""
                    )
                    rev_note = ""
                skip_code = str(chk.get("skip_reason") or "")
                raw_reason = str(chk.get("reason") or chk.get("detail") or "").strip()
                raw_desc = str(chk.get("description") or "").strip()
                raw_standard = str(chk.get("standard") or "").strip()
                desc_reason = raw_desc if (raw_desc and raw_desc != raw_standard) else ""
                unable_reason = (
                    (raw_reason or desc_reason or _SKIP_REASON_LABELS.get(skip_code, skip_code))
                    if ("unable" in {machine, effective} or skip_code)
                    else ""
                )
                detail_rows.append(
                    [
                        row.candidate.order,
                        row.candidate.student_id,
                        row.candidate.name,
                        row.attempt_index,
                        scoring_mark,
                        action_label,
                        phase_label,
                        check_name,
                        STATUS_LABELS.get(machine, machine),
                        STATUS_LABELS.get(effective, effective),
                        deduction,
                        rev_label,
                        rev_note,
                        unable_reason,
                    ]
                )
    return detail_rows


_XLSX_SCORING_KEYS = (
    "scoring_mode",
    "similarity_score",
    "rule_score",
    "total_deduction_points",
    "violation_count",
    "pass_count",
    "unable_count",
    "needs_review_count",
)
_XLSX_CHECK_KEYS = (
    "machine_status",
    "effective_status",
    "phase",
    "phase_label",
    "phaseLabel",
    "name",
    "check_id",
    "applied_deduction",
    "needs_review",
    "skip_reason",
    "reason",
    "detail",
    "description",
    "standard",
)


def _snapshot_exam_scoring_for_xlsx(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {k: raw[k] for k in _XLSX_SCORING_KEYS if k in raw}
    raw_actions = raw.get("actions")
    if raw_actions is not None:
        actions: list[dict[str, Any]] = []
        for act in raw_actions or ():
            if not isinstance(act, Mapping):
                continue
            checks: list[dict[str, Any]] = []
            for chk in act.get("checks") or ():
                if not isinstance(chk, Mapping):
                    continue
                copied = {k: chk[k] for k in _XLSX_CHECK_KEYS if k in chk}
                rev = chk.get("review")
                copied["review"] = dict(rev) if isinstance(rev, Mapping) else rev
                checks.append(copied)
            actions.append(
                {
                    "action": act.get("action"),
                    "action_label": act.get("action_label"),
                    "checks": checks,
                }
            )
        out["actions"] = actions
    return out


def snapshot_rows_for_xlsx(rows: Iterable[ExamResultRow]) -> list[ExamResultRow]:
    """复制写出 Excel 所需的轻量行快照，避免锁内深拷贝多兆规则明细。"""
    return [
        ExamResultRow(
            candidate=r.candidate,
            status=r.status,
            segment_id=r.segment_id,
            segment_dir=r.segment_dir,
            front_score=r.front_score,
            side_score=r.side_score,
            combined_score=r.combined_score,
            combined_percent=r.combined_percent,
            error_code=r.error_code,
            error_message=r.error_message,
            warnings=list(r.warnings),
            action_scores=dict(r.action_scores),
            called_at=r.called_at,
            record_started_at=r.record_started_at,
            record_ended_at=r.record_ended_at,
            attempt_index=r.attempt_index,
            is_scoring_row=r.is_scoring_row,
            row_id=r.row_id,
            scoring_mode=r.scoring_mode,
            similarity_score=r.similarity_score,
            rule_score=r.rule_score,
            violation_count=r.violation_count,
            pass_count=r.pass_count,
            unable_count=r.unable_count,
            needs_review_count=r.needs_review_count,
            total_deduction_points=r.total_deduction_points,
            exam_scoring=_snapshot_exam_scoring_for_xlsx(r.exam_scoring),
            front_video_path=r.front_video_path,
            side_video_path=r.side_video_path,
        )
        for r in rows
    ]


def write_scorebook_xlsx(path: Path | str, rows: Iterable[ExamResultRow]) -> None:
    """同步写出考试成绩 Excel（Sheet 1 ``成绩汇总`` 向下兼容原 17 列 + 规则汇总列；Sheet 2 ``扣分明细``）。"""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    action_names = collect_action_names(row_list)

    wb = Workbook()
    closed = False
    try:
        ws_summary = wb.active
        ws_summary.title = "成绩汇总"
        summary_headers = (
            list(EXPORT_HEADERS) + [f"{n}分" for n in action_names] + list(RULE_SUMMARY_HEADERS)
        )
        _write_xlsx_row(ws_summary, 1, summary_headers, ILLEGAL_CHARACTERS_RE)
        for row_idx, row in enumerate(row_list, start=2):
            _write_xlsx_row(
                ws_summary,
                row_idx,
                row_to_export_values(row, action_names, include_rule_summary=True),
                ILLEGAL_CHARACTERS_RE,
            )

        ws_detail = wb.create_sheet(title="扣分明细")
        _write_xlsx_row(ws_detail, 1, DEDUCTION_DETAIL_HEADERS, ILLEGAL_CHARACTERS_RE)
        for detail_idx, detail in enumerate(_collect_deduction_detail_rows(row_list), start=2):
            _write_xlsx_row(ws_detail, detail_idx, detail, ILLEGAL_CHARACTERS_RE)

        # 临时文件用 ASCII 名，避免部分环境下中文文件名 + 前导点的怪异行为
        with atomic_target(path) as tmp:
            try:
                wb.save(tmp)
            finally:
                wb.close()
                closed = True
    finally:
        if not closed:
            wb.close()


def _fallback_exam_scoring(row: ExamResultRow) -> dict[str, Any]:
    if (
        row.status not in {"completed", "superseded"}
        and row.combined_percent is None
        and row.combined_score is None
    ):
        raise ValueError(f"考生「{row.candidate.name}」尚未完成评定，无法生成报告")
    if row.combined_score is not None:
        combined: float | None = float(row.combined_score)
    elif row.combined_percent is not None:
        combined = float(row.combined_percent) / 100.0
    else:
        combined = None
    if row.combined_percent is not None:
        combined_pct: int | None = int(row.combined_percent)
    elif combined is not None:
        combined_pct = unit_score_to_percent(combined)
    else:
        combined_pct = None
    mode = row.scoring_mode or "template_only"
    actions_payload = [
        {
            "action": name,
            "action_label": name,
            "similarity_score": score if mode != "rules_only" else None,
            "rule_score": score if mode == "rules_only" else None,
            "final_score": score,
            "total_deduction_points": 0.0,
            "violation_count": 0,
            "pass_count": 0,
            "unable_count": 0,
            "needs_review_count": 0,
            "checks": [],
        }
        for name, score in row.action_scores.items()
    ]
    out: dict[str, Any] = {
        "scoring_mode": mode,
        "stance": "left",
        "similarity_weight": 1.0 if mode == "template_only" else 0.0,
        "rule_weight": 1.0 if mode == "rules_only" else 0.0,
        "similarity_score": row.similarity_score if row.similarity_score is not None else combined,
        "rule_score": row.rule_score,
        "combined_score": combined,
        "combined_percent": combined_pct,
        "violation_count": int(row.violation_count),
        "pass_count": int(row.pass_count),
        "unable_count": int(row.unable_count),
        "needs_review_count": int(row.needs_review_count),
        "total_deduction_points": float(row.total_deduction_points),
        "actions": actions_payload,
    }
    if combined is None and mode != "rules_only":
        out["similarity_unavailable"] = True
        out["similarity_unavailable_reason"] = "有效姿态覆盖不足，无法计算模板相似度"
    return out


def _resolve_exam_run_id(scorebook: ExamScorebook | None) -> str:
    if scorebook is None:
        return ""
    run_id = str(scorebook.run_id or "")
    if not run_id and scorebook.run_dir is not None:
        run_id = Path(scorebook.run_dir).name.removeprefix("exam_")
    return run_id


def build_row_report_model(
    row: ExamResultRow, *, scorebook: ExamScorebook | None = None
) -> NormalizedReportModel:
    """将台账行及其 ``exam_scoring`` 结果转为共享只读考试报告模型。"""
    exam_scoring = (
        row.exam_scoring if isinstance(row.exam_scoring, Mapping) else _fallback_exam_scoring(row)
    )
    return build_exam_report_model(
        exam_scoring,
        student_id=row.candidate.student_id,
        student_name=row.candidate.name,
        student_class=row.candidate.class_name,
        exam_run_id=_resolve_exam_run_id(scorebook),
        attempt_index=row.attempt_index,
        created_at_utc=row.record_ended_at or row.record_started_at or row.called_at or "",
        exam_config=getattr(scorebook, "exam_config", None) if scorebook is not None else None,
    )


def export_row_html(
    row: ExamResultRow,
    out_path: Path | str,
    *,
    scorebook: ExamScorebook | None = None,
    max_image_edge: int = 480,
    max_images: int | None = None,
) -> Path:
    """导出单名考生的离线 HTML 图文报告（显式传入正侧视频路径用于取帧）。"""
    model = build_row_report_model(row, scorebook=scorebook)
    run_dir = getattr(scorebook, "run_dir", None) if scorebook is not None else None
    front_vp = relocate_exam_video_path(
        row.front_video_path,
        run_dir=run_dir,
        segment_dir=row.segment_dir,
        segment_id=row.segment_id,
    )
    side_vp = relocate_exam_video_path(
        row.side_video_path,
        run_dir=run_dir,
        segment_dir=row.segment_dir,
        segment_id=row.segment_id,
    )
    return export_exam_html(
        model,
        Path(out_path),
        video_paths={"front": front_vp, "side": side_vp},
        max_image_edge=max_image_edge,
        max_images=max_images,
    )


def _safe_filename_part(text: str, fallback: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', "_", str(text or ""))
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip(" ._")
    return cleaned or fallback


def export_exam_batch_html(
    scorebook: ExamScorebook | Iterable[ExamResultRow],
    out_dir: Path | str,
    *,
    max_image_edge: int = 480,
    max_images: int | None = None,
    errors: list[tuple[str, str]] | None = None,
) -> list[Path]:
    """为所有已计分/含规则结果的考生批量导出离线 HTML 报告，单人失败隔离继续导出其余考生。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(scorebook, "scoring_rows"):
        candidates = scorebook.scoring_rows()  # type: ignore[union-attr]
        book_arg: ExamScorebook | None = scorebook  # type: ignore[assignment]
    elif hasattr(scorebook, "rows"):
        candidates = list(scorebook.rows)  # type: ignore[union-attr]
        book_arg = scorebook  # type: ignore[assignment]
    else:
        candidates = list(scorebook)
        book_arg = None

    exported: list[Path] = []
    used_names: set[str] = set()
    for row in candidates:
        has_result = row.exam_scoring is not None or (
            row.status == "completed"
            and (row.combined_percent is not None or row.combined_score is not None)
        )
        if not has_result:
            continue
        try:
            sid = _safe_filename_part(row.candidate.student_id, "student")
            name = _safe_filename_part(row.candidate.name, "candidate")
            stem = f"{int(row.candidate.order):03d}_{sid}_{name}"
            if row.attempt_index > 1:
                stem = f"{stem}_第{row.attempt_index}次"
            candidate_name = f"{stem}.html"
            suffix = 2
            while candidate_name.lower() in used_names:
                candidate_name = f"{stem}_{suffix}.html"
                suffix += 1
            used_names.add(candidate_name.lower())
            exported.append(
                export_row_html(
                    row,
                    target_dir / candidate_name,
                    scorebook=book_arg,
                    max_image_edge=max_image_edge,
                    max_images=max_images,
                )
            )
        except (ValueError, TypeError, OSError) as exc:
            label = f"{row.candidate.student_id} {row.candidate.name}".strip() or row.row_id
            _logger.warning("批量导出考生 %s HTML 失败：%s", label, exc, exc_info=True)
            if errors is not None:
                errors.append((label, str(exc)))
    return exported
