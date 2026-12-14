# -*- coding: utf-8 -*-
"""考试成绩导出编排：Excel 成绩汇总与扣分明细表写出、以及考生单人/批量离线 HTML 图文报告导出。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from core.evaluation import ACTIONS, PHASES
from core.foundation.atomic_io import atomic_target
from core.reporting import (
    REVIEW_LABELS,
    SCORING_MODE_LABELS,
    STATUS_LABELS,
    summarize_template_review_status,
)
from core.workflows.exam.html_export import (
    build_row_report_model as build_row_report_model,
    export_exam_batch_html as export_exam_batch_html,
    export_row_html as export_row_html,
)
from core.workflows.exam.records import ExamResultRow, resolve_row_combined_percent

_FORMULA_PREFIXES = ("=", "+", "-", "@")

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
    """按各行首次出现顺序收集所有动作名（含模板不可用缺分动作，去重保序）→ 宽表动作列顺序。"""
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        es = row.exam_scoring
        if isinstance(es, Mapping):
            for act in es.get("actions") or ():
                if not isinstance(act, Mapping):
                    continue
                act_id = str(act.get("action") or "")
                label = str(act.get("action_label") or ACTIONS.get(act_id, act_id)).strip()
                if label and label not in seen:
                    seen.add(label)
                    names.append(label)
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
    needs_review, _, _ = summarize_template_review_status(es)
    sim_cell = (
        "无法判定" if sim_score is None and needs_review else _format_front_side_export(sim_score)
    )
    return [
        SCORING_MODE_LABELS.get(mode, mode),
        sim_cell,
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
    _, missing_actions, review_note = summarize_template_review_status(row.exam_scoring)
    missing_set = set(missing_actions)
    raw_note = row.candidate.note
    if not review_note:
        export_note = raw_note
    elif str(raw_note or "").strip():
        export_note = f"{raw_note} · {review_note}"
    else:
        export_note = review_note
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
        export_note,
        row.attempt_index,
        "是" if row.is_scoring_row else "否",
    ]
    # 动作分列追加表尾：×100 一位小数，模板无法判定动作标“无法判定”，未测动作留空
    for name in action_names or []:
        if name in row.action_scores:
            values.append(_format_front_side_export(row.action_scores.get(name)))
        elif name in missing_set:
            values.append("无法判定")
        else:
            values.append("")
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


def _template_unavailable_detail_row(
    row: ExamResultRow,
    es: Mapping[str, Any],
    act: Mapping[str, Any],
    *,
    action_label: str,
    scoring_mark: str,
) -> list[Any] | None:
    dual_align = act.get("dual_alignment")
    align_unres = isinstance(dual_align, Mapping) and dual_align.get("same_instance") is False
    if act.get("similarity_unavailable") is not True and not (
        act.get("similarity_score") is None and align_unres
    ):
        return None
    tpl_reason = (
        str(
            act.get("similarity_unavailable_reason")
            or act.get("alignment_note")
            or es.get("similarity_unavailable_reason")
            or ""
        ).strip()
        or "双摄无法对齐至同一次动作，无法计算模板相似度"
    )
    return [
        row.candidate.order,
        row.candidate.student_id,
        row.candidate.name,
        row.attempt_index,
        scoring_mark,
        action_label,
        "整段模板",
        "模板相似度",
        STATUS_LABELS["unable"],
        STATUS_LABELS["unable"],
        0.0,
        "待复核",
        "",
        tpl_reason,
    ]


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
            tpl_row = _template_unavailable_detail_row(
                row, es, act, action_label=action_label, scoring_mark=scoring_mark
            )
            if tpl_row is not None:
                detail_rows.append(tpl_row)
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
    "combined_score",
    "combined_percent",
    "similarity_score",
    "rule_score",
    "total_deduction_points",
    "violation_count",
    "pass_count",
    "unable_count",
    "needs_review_count",
    "similarity_unavailable",
    "similarity_unavailable_reason",
    "template_needs_review",
    "alignment_note",
    "similarity_note",
)
_XLSX_ACTION_KEYS = (
    "action",
    "action_label",
    "similarity_score",
    "final_score",
    "similarity_unavailable",
    "similarity_unavailable_reason",
    "template_needs_review",
    "alignment_note",
    "similarity_note",
)
_XLSX_DUAL_ALIGN_KEYS = ("same_instance", "status", "conflict", "conflict_reason")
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


def _snapshot_dual_alignment_for_xlsx(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    snap: dict[str, Any] = {k: raw[k] for k in _XLSX_DUAL_ALIGN_KEYS if k in raw}
    for view_key in ("front", "side"):
        vm = raw.get(view_key)
        if not isinstance(vm, Mapping):
            continue
        view_snap: dict[str, Any] = {}
        for sec_key in ("independent_seconds", "seconds"):
            sec = vm.get(sec_key)
            if isinstance(sec, (list, tuple)) and len(sec) >= 2:
                view_snap[sec_key] = [sec[0], sec[1]]
        if view_snap:
            snap[view_key] = view_snap
    return snap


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
            act_snap: dict[str, Any] = {k: act[k] for k in _XLSX_ACTION_KEYS if k in act}
            act_snap.setdefault("action", act.get("action"))
            act_snap.setdefault("action_label", act.get("action_label"))
            if "dual_alignment" in act:
                act_snap["dual_alignment"] = _snapshot_dual_alignment_for_xlsx(
                    act.get("dual_alignment")
                )
            act_snap["checks"] = checks
            actions.append(act_snap)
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
