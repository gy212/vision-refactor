# -*- coding: utf-8 -*-
"""考试规则检查项与测量/复核字段归一：供 ``exam_model`` 构造标准化 ``NormalizedCheck`` 与合并证据目录。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from core.evaluation.action_catalog import ACTIONS, PHASES, SEGMENT_LABELS
from core.evaluation.rules.instance_coverage import reconcile_measurement_instances
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.media.segment_layout import VIEW_LABELS
from core.reporting.measurement_display import (
    build_check_measurement_view,
    format_check_detail_text,
)
from core.reporting.practice_types import (
    REVIEW_LABELS,
    STATUS_LABELS,
    NormalizedCheck,
    finite_float,
)

_EXAM_STATUSES = frozenset({"violation", "pass", "unable"})
_EXAM_REVIEWS = frozenset(
    {"pending", "confirmed", "revoked", "adjudicated_violation", "adjudicated_pass"}
)
_SKIP_REASON_TEXT = {
    "missing_landmarks": "后端缺少所需关键点，暂无法判断",
    "insufficient_valid_frames": "有效帧不足，暂无法判断",
    "phase_not_found": "未检测到对应动作阶段，暂无法判断",
}


def collect_evidence_catalog(raw: Any, target: dict[str, dict]) -> list[str]:
    """把字典或列表形式的证据目录归并到全局目录，并返回保序的证据 ID 列表。"""
    refs: list[str] = []
    if isinstance(raw, Mapping):
        for key, item in raw.items():
            if not isinstance(item, Mapping):
                continue
            ev_id = str(item.get("id") or key)
            entry = dict(item)
            entry.setdefault("id", ev_id)
            target[ev_id] = entry
            refs.append(ev_id)
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            ev_id = str(item.get("id") or "")
            if not ev_id:
                continue
            target[ev_id] = dict(item)
            refs.append(ev_id)
    return refs


def _infer_review_code(raw: Mapping[str, Any], machine_status: str) -> str:
    candidate = str(raw.get("status") or raw.get("after") or raw.get("decision") or "")
    if candidate in _EXAM_REVIEWS:
        return candidate
    verdict = str(raw.get("verdict") or "")
    if verdict == "violation":
        return "confirmed" if machine_status == "violation" else "adjudicated_violation"
    if verdict == "pass":
        return "revoked" if machine_status == "violation" else "adjudicated_pass"
    return "pending"


def _normalize_review(
    raw_review: Any, machine_status: str
) -> tuple[str, str, list[dict[str, Any]]]:
    if raw_review is None or raw_review == "":
        return "pending", "", []
    if isinstance(raw_review, str):
        code = raw_review if raw_review in _EXAM_REVIEWS else "pending"
        return code, REVIEW_LABELS.get(code, ""), []
    if isinstance(raw_review, Mapping):
        code = _infer_review_code(raw_review, machine_status)
        audit_logs: list[dict[str, Any]] = []
        note = str(raw_review.get("note") or raw_review.get("reason") or "")
        teacher = str(raw_review.get("reviewer") or raw_review.get("teacher") or "考官")
        at = str(raw_review.get("at") or raw_review.get("updated_at") or "")
        if code != "pending" or note or at:
            audit_logs.append({"after": code, "teacher": teacher, "reason": note, "at": at})
        return code, REVIEW_LABELS.get(code, ""), audit_logs
    return "pending", "", []


def _extract_evidence_refs(
    check: Mapping[str, Any], evidence_details: list[dict], catalog_refs: list[str]
) -> list[str]:
    raw_refs = check.get("evidence_refs") or check.get("evidence")
    if isinstance(raw_refs, (list, tuple)) and raw_refs:
        return list(dict.fromkeys(str(r) for r in raw_refs if r))
    if evidence_details:
        return list(
            dict.fromkeys(
                str(d["ref"]) for d in evidence_details if isinstance(d, Mapping) and d.get("ref")
            )
        )
    return list(dict.fromkeys(catalog_refs))


def _default_exam_reason(eff: str, skip_reason: str) -> str:
    if eff == "unable":
        return _SKIP_REASON_TEXT.get(skip_reason, skip_reason or "暂无法判断")
    if eff == "pass":
        return "规则判定通过"
    return "未达到规则规范要求"


def _resolve_exam_measurements_and_reason(
    check: Mapping[str, Any],
    *,
    eff: str,
    machine: str,
    segment: str,
    phase: str,
    skip_reason: str,
    shared_phase_instances: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str, str]:
    raw_reason = str(check.get("reason") or check.get("detail") or "")
    raw_desc = str(check.get("description") or "")
    raw_standard = str(check.get("standard") or "")
    desc_reason = raw_desc if raw_desc and raw_desc.strip() != raw_standard.strip() else ""
    measurements = [dict(m) for m in (check.get("measurements") or ()) if isinstance(m, Mapping)]
    raw_fusion = check.get("fusion")
    fusion = dict(raw_fusion) if isinstance(raw_fusion, Mapping) else None
    if machine != "unable" and measurements and shared_phase_instances:
        measurements, reconciled = reconcile_measurement_instances(
            measurements, shared_phase_instances, segment=segment, phase=phase
        )
        if reconciled:
            raw_reason = summarize_check_verdict(
                status=machine, measurements=measurements, fusion=fusion
            )
    reason = raw_reason or desc_reason or _default_exam_reason(eff, skip_reason)
    standard = raw_standard or (raw_desc if raw_reason else "")
    return measurements, fusion, reason, standard


def normalize_exam_check(
    check: Mapping[str, Any],
    *,
    scoped_id: str,
    action: str,
    action_label: str,
    evidence_catalog: dict[str, dict],
    shared_phase_instances: Sequence[Mapping[str, Any]] | None = None,
) -> NormalizedCheck:
    """将单条 ``exam_scoring`` 检查项字典归一为共享只读结构 ``NormalizedCheck``。"""
    raw_id = str(check.get("check_id") or check.get("id") or scoped_id)
    parts = raw_id.split(":")
    segment = str(check.get("segment") or (parts[0] if parts and parts[0] else action) or "stance")
    phase = str(check.get("phase") or (parts[1] if len(parts) >= 2 and parts[1] else "motion"))
    code = str(check.get("code") or (parts[-1] if len(parts) >= 4 else raw_id))

    eff = str(check.get("effective_status") or check.get("status") or "unable")
    eff = eff if eff in _EXAM_STATUSES else "unable"
    machine = str(check.get("machine_status") or eff)
    machine = machine if machine in _EXAM_STATUSES else eff

    review_code, review_display, audit_logs = _normalize_review(check.get("review"), machine)
    ded_raw = finite_float(check.get("deduction_points"), allow_str=True)
    deduction_points = 0.0 if ded_raw is None else float(ded_raw)
    applied_raw = finite_float(check.get("applied_deduction"), allow_str=True)
    if applied_raw is not None:
        applied_deduction = float(applied_raw)
    elif eff == "violation":
        applied_deduction = deduction_points
    else:
        applied_deduction = 0.0
    needs_review = bool(check["needs_review"]) if "needs_review" in check else (eff == "unable")
    skip_reason = str(check.get("skip_reason") or "")
    measurements, fusion, reason, standard = _resolve_exam_measurements_and_reason(
        check,
        eff=eff,
        machine=machine,
        segment=segment,
        phase=phase,
        skip_reason=skip_reason,
        shared_phase_instances=shared_phase_instances,
    )

    evidence_details = [
        {**d, "checkId": scoped_id}
        for d in (check.get("evidence_details") or check.get("evidenceDetails") or ())
        if isinstance(d, Mapping)
    ]
    catalog_refs = collect_evidence_catalog(check.get("evidence_catalog"), evidence_catalog)
    view = str(check.get("view") or "")

    normalized = NormalizedCheck(
        id=scoped_id,
        code=code,
        name=str(check.get("name") or "未命名检查项").removesuffix("（试用）"),
        body_part=str(check.get("body_part") or check.get("bodyPart") or "") or "未指定部位",
        segment=segment,
        segment_label=str(
            check.get("segment_label")
            or check.get("segmentLabel")
            or SEGMENT_LABELS.get(segment)
            or ACTIONS.get(segment, segment)
        ),
        phase=phase,
        phase_label=str(
            check.get("phase_label") or check.get("phaseLabel") or PHASES.get(phase, phase)
        ),
        standard=standard,
        source=str(check.get("source") or (VIEW_LABELS.get(view, view) if view else "")),
        status=eff,
        status_display=STATUS_LABELS[eff],
        review=review_code,
        review_display=review_display,
        reason=reason,
        evidence_refs=_extract_evidence_refs(check, evidence_details, catalog_refs),
        measurements=measurements,
        fusion=fusion,
        audit_logs=audit_logs,
        evidence_details=evidence_details,
        machine_status=machine,
        deduction_points=deduction_points,
        applied_deduction=applied_deduction,
        needs_review=needs_review,
        action=action,
        action_label=action_label,
        skip_reason=skip_reason,
        view=view,
    )
    mview = build_check_measurement_view(normalized)
    return replace(
        normalized,
        essential_lines=mview.essential_lines,
        detail_lines=mview.detail_lines,
        audit_lines=mview.audit_lines,
        measurements_summary=format_check_detail_text(normalized),
    )


def merge_note_texts(*items: str) -> str:
    """按出现顺序去重拼接非空说明文本（若后续项包含已收录的前缀说明，以信息更完整者替代）。"""
    seen: list[str] = []
    for raw in items:
        text = str(raw or "").strip()
        if not text:
            continue
        if any(text == prev or text in prev for prev in seen):
            continue
        replaced = False
        for i, prev in enumerate(seen):
            if prev in text:
                seen[i] = text
                replaced = True
                break
        if not replaced:
            seen.append(text)
    return "；".join(seen)


def format_dual_alignment_spans(dual_align: Any) -> str:
    """将 ``dual_alignment`` 中正侧实际物理时段格式化为可读文本。"""
    if not isinstance(dual_align, Mapping):
        return ""
    parts: list[str] = []
    for key in ("front", "side"):
        label = VIEW_LABELS[key]
        view_m = dual_align.get(key)
        if not isinstance(view_m, Mapping):
            continue
        sec = view_m.get("independent_seconds") or view_m.get("seconds")
        if isinstance(sec, Sequence) and not isinstance(sec, (str, bytes)) and len(sec) >= 2:
            lo = finite_float(sec[0], allow_str=True)
            hi = finite_float(sec[1], allow_str=True)
            if lo is not None and hi is not None:
                parts.append(f"{label} {lo:.2f}–{hi:.2f} 秒")
    return "，".join(parts)


def extract_action_similarity_meta(
    item: Mapping[str, Any], sim_pct: float | None
) -> tuple[bool, str, str]:
    """提取单动作的模板相似度不可用标记、不可用原因与对齐备注（含双侧时段）。"""
    dual_align = item.get("dual_alignment")
    align_unres = isinstance(dual_align, Mapping) and dual_align.get("same_instance") is False
    sim_unavail = (item.get("similarity_unavailable") is True) or (sim_pct is None and align_unres)
    span_txt = format_dual_alignment_spans(dual_align)
    unavail_reason = str(
        item.get("similarity_unavailable_reason")
        or (item.get("alignment_note") if sim_unavail else "")
        or ""
    ).strip()
    if sim_unavail and span_txt and span_txt not in unavail_reason:
        unavail_reason = (
            f"{unavail_reason}（{span_txt}）" if unavail_reason else f"双摄无法对齐（{span_txt}）"
        )
    sim_note = merge_note_texts(
        str(item.get("similarity_note") or ""),
        "" if sim_unavail else str(item.get("alignment_note") or ""),
    )
    if sim_note and span_txt and span_txt not in sim_note:
        sim_note = f"{sim_note}（{span_txt}）"
    return sim_unavail, unavail_reason, sim_note


def summarize_template_review_status(
    exam_scoring: Any,
) -> tuple[bool, tuple[str, ...], str]:
    """统一提取考试模板待复核状态、缺分动作展示名与暂定复核提示，供工作台与 Excel 导出共用。"""
    if not isinstance(exam_scoring, Mapping):
        return False, (), ""
    missing: list[str] = []
    action_reasons: list[str] = []
    raw_actions = exam_scoring.get("actions")
    if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes)):
        for act in raw_actions:
            if not isinstance(act, Mapping):
                continue
            sim_pct = None if act.get("similarity_score") is None else 0.0
            act_unavail, act_reason, _ = extract_action_similarity_meta(act, sim_pct)
            if not act_unavail:
                continue
            act_id = str(act.get("action") or "")
            label = str(act.get("action_label") or ACTIONS.get(act_id, act_id)).strip()
            if label and label not in missing:
                missing.append(label)
            if act_reason:
                action_reasons.append(act_reason)
    needs_review = (
        exam_scoring.get("template_needs_review") is True
        or exam_scoring.get("similarity_unavailable") is True
        or bool(missing)
    )
    if not needs_review:
        return False, (), ""
    has_score = (
        exam_scoring.get("combined_percent") is not None
        or exam_scoring.get("combined_score") is not None
    )
    reason = merge_note_texts(
        str(exam_scoring.get("similarity_unavailable_reason") or ""),
        *action_reasons,
    )
    if missing:
        miss_txt = "、".join(missing)
        prefix = (
            f"暂定分（待考官复核：{miss_txt}模板相似度无法判定）"
            if has_score
            else f"待考官复核（{miss_txt}模板相似度无法判定）"
        )
    else:
        prefix = (
            "暂定分（待考官复核：模板相似度无法判定）"
            if has_score
            else "待考官复核（模板相似度无法判定）"
        )
    note = f"{prefix}：{reason}" if reason else prefix
    return True, tuple(missing), note


def raw_check_id_counts(raw_actions: Sequence[Any]) -> tuple[Counter[str], Counter[str]]:
    """统计多动作考试中各 ``check_id`` 与动作 ID 的出现次数，供构造作用域唯一 ID。"""
    id_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    for item in raw_actions:
        if not isinstance(item, Mapping):
            continue
        act = str(item.get("action") or "")
        action_counts[act] += 1
        for chk in item.get("checks") or ():
            if isinstance(chk, Mapping):
                raw_id = str(chk.get("check_id") or chk.get("id") or "")
                if raw_id:
                    id_counts[raw_id] += 1
    return id_counts, action_counts


def scoped_check_id(
    raw_chk: Mapping[str, Any],
    *,
    action: str,
    action_idx: int,
    chk_idx: int,
    id_counts: Counter[str],
    action_counts: Counter[str],
    seen: set[str],
) -> str:
    """为多动作考试中的规则检查生成不冲突的作用域 ID。"""
    chk_action = str(raw_chk.get("action") or action)
    raw_id = str(raw_chk.get("check_id") or raw_chk.get("id") or "")
    if not raw_id:
        scoped_id = f"{chk_action or 'exam'}:{action_idx}:check_{chk_idx}"
    elif id_counts[raw_id] > 1:
        prefix = f"{action}#{action_idx}" if action_counts[action] > 1 else action
        scoped_id = f"{prefix}::{raw_id}"
    else:
        scoped_id = raw_id
    while scoped_id in seen:
        scoped_id = f"{scoped_id}#{chk_idx}"
    seen.add(scoped_id)
    return scoped_id
