# -*- coding: utf-8 -*-
"""练习与考试共用测量数据及复核记录分层展示唯一事实来源（SSOT）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from core.evaluation.rules.instance_coverage import (
    format_unmeasured_essential_line,
    is_unmeasured_instance,
)
from core.media import VIEW_LABELS
from core.reporting.practice_types import (
    NormalizedCheck,
    audit_log_parts,
    finite_float,
    parse_nonneg_int,
)

_ANGLE_UNITS = frozenset({"度", "°"})
_COMPACT_UNITS = frozenset({"度", "°", "%"})
_SHARED_DETAIL_PREFIXES = ("观察机位：", "视角权重：", "实际权重：", "问题支持度：", "判定口径：")
_TRIVIAL_VERDICT_LABELS = frozenset({"", "实测中位", "超标轮次"})
_EXAM_REVIEW_STATUSES = frozenset(
    {"pending", "confirmed", "revoked", "adjudicated_violation", "adjudicated_pass"}
)
_WIN_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\)(?:[^\\/\r\n\"\'<>,;，。]+[\\/])*(?:[^\\/\r\n\"\'<>,;，。]*\.[a-zA-Z0-9_]+|[^ \t\\/\r\n\"\'<>,;，。]+)"
)
_UNIX_PATH_RE = re.compile(
    r"/(?:home|Users)/(?:[^\\/\r\n\"\'<>,;，。]+[\\/])*(?:[^\\/\r\n\"\'<>,;，。]*\.[a-zA-Z0-9_]+|[^ \t\\/\r\n\"\'<>,;，。]+)"
)


@dataclass(frozen=True)
class CheckMeasurementView:
    """单条或合并检查项的分层测量数据与复核记录只读视图。"""

    essential_lines: tuple[str, ...] = ()
    detail_lines: tuple[str, ...] = ()
    audit_lines: tuple[str, ...] = ()


def _desensitize_text(text: str) -> str:
    return _UNIX_PATH_RE.sub("[已脱敏路径]", _WIN_PATH_RE.sub("[已脱敏路径]", text))


def _unit_suffix(unit: str) -> str:
    if unit in _ANGLE_UNITS:
        return "°"
    return "%" if unit == "%" else ""


def _fmt_num(value: float, unit: str) -> str:
    return f"{value:.1f}" if unit in _COMPACT_UNITS else f"{value:.2f}"


def _fmt_val_unit(value: float, unit: str) -> str:
    num = _fmt_num(value, unit)
    suffix = _unit_suffix(unit)
    if suffix:
        return f"{num}{suffix}"
    return f"{num} {unit}" if unit else num


def _fmt_range_summary(
    name: str, median: float, lo: float, hi: float, unit: str, *, style: str
) -> str:
    m_num, lo_num, hi_num = _fmt_num(median, unit), _fmt_num(lo, unit), _fmt_num(hi, unit)
    suffix = _unit_suffix(unit)
    if suffix:
        if style == "legacy":
            return f"{name}：中位 {m_num}{suffix}（范围 {lo_num}{suffix}～{hi_num}{suffix}）"
        return f"{name}：中位 {m_num}{suffix}，范围 {lo_num}{suffix}～{hi_num}{suffix}"
    if style == "legacy":
        return f"{name}：中位 {m_num}（范围 {lo_num}～{hi_num}）{unit}"
    unit_tail = f" {unit}" if unit else ""
    return f"{name}：中位 {m_num}，范围 {lo_num}～{hi_num}{unit_tail}"


def _mapping_seq(raw: Any) -> list[Mapping[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _rep_number(inst: Mapping[str, Any], fallback_idx: int) -> int:
    rep_no = parse_nonneg_int(inst.get("repetition"))
    return rep_no if rep_no is not None and rep_no > 0 else fallback_idx


def _exam_review_entry(raw_review: Mapping[str, Any], machine: str) -> dict[str, Any] | None:
    code = str(
        raw_review.get("status") or raw_review.get("after") or raw_review.get("decision") or ""
    )
    if code not in _EXAM_REVIEW_STATUSES:
        verdict = str(raw_review.get("verdict") or "")
        verdict_map = {
            "violation": "confirmed" if machine == "violation" else "adjudicated_violation",
            "pass": "revoked" if machine == "violation" else "adjudicated_pass",
        }
        code = verdict_map.get(verdict, "pending")
    note = str(raw_review.get("note") or raw_review.get("reason") or "")
    teacher = str(raw_review.get("reviewer") or raw_review.get("teacher") or "考官")
    at = str(raw_review.get("at") or raw_review.get("updated_at") or "")
    if code != "pending" or note or at:
        return {"after": code, "teacher": teacher, "reason": note, "at": at}
    return None


def _extract_audit_logs(check: Mapping[str, Any] | NormalizedCheck) -> list[Mapping[str, Any]]:
    if isinstance(check, NormalizedCheck):
        return _mapping_seq(check.audit_logs)
    for key in ("audit_logs", "auditLogs", "reviewHistory"):
        entries = _mapping_seq(check.get(key))
        if entries:
            return entries
    raw_review = check.get("review")
    if isinstance(raw_review, Mapping):
        machine = str(
            check.get("machine_status")
            or check.get("effective_status")
            or check.get("status")
            or "unable"
        )
        entry = _exam_review_entry(raw_review, machine)
        return [entry] if entry is not None else []
    return []


def _is_dual_view_fusion(fusion: Mapping[str, Any] | None) -> bool:
    if not isinstance(fusion, Mapping) or fusion.get("method") != "weighted_support":
        return False
    base = fusion.get("baseWeights")
    if not isinstance(base, Mapping):
        return False
    return (
        sum(
            1
            for w in base.values()
            if (val := finite_float(w, allow_str=True)) is not None and val > 0.0
        )
        >= 2
    )


def _has_structured_value(val: Mapping[str, Any]) -> bool:
    return any(
        val.get(key) is not None
        for key in ("targetText", "representativeValue", "verdictValue", "verdictLabel", "exceeded")
    )


def _failing_reps_for_metric(
    instances: Sequence[Any], metric_name: str, val_exceeded: bool | None
) -> list[tuple[int, float, str]]:
    if val_exceeded is False:
        return []
    found: list[tuple[int, float, str]] = []
    for idx, inst in enumerate(instances, 1):
        if not isinstance(inst, Mapping) or inst.get("passed") is not False:
            continue
        rep_num = _rep_number(inst, idx)
        inst_vals = _mapping_seq(inst.get("values"))
        for item in inst_vals:
            if str(item.get("name") or "") != metric_name:
                continue
            if len(inst_vals) > 1 and item.get("exceeded") is False:
                continue
            num = finite_float(item.get("value"), allow_str=True)
            if num is not None:
                found.append((rep_num, num, str(item.get("unit") or "")))
    return found


def _format_structured_essential(
    val: Mapping[str, Any],
    instances: Sequence[Any],
    *,
    total_metrics: int,
    any_exceeded: bool,
    view_suffix: str,
) -> str | None:
    name = str(val.get("name") or "").strip()
    if not name:
        return None
    unit = str(val.get("unit") or "")
    target_text = str(val.get("targetText") or "").strip()
    rep_val = finite_float(val.get("representativeValue"), allow_str=True)
    verdict_val = finite_float(val.get("verdictValue"), allow_str=True)
    median = finite_float(val.get("median"), allow_str=True)
    verdict_label = str(val.get("verdictLabel") or "").strip()
    val_exceeded = val.get("exceeded") if isinstance(val.get("exceeded"), bool) else None

    failing = _failing_reps_for_metric(instances, name, val_exceeded)
    if failing:
        core_text = "、".join(
            f"第 {rep_no} 次 {_fmt_val_unit(rep_num, rep_unit or unit)}"
            for rep_no, rep_num, rep_unit in failing
        )
        rep_matches_single = (
            len(failing) == 1
            and rep_val is not None
            and _fmt_val_unit(rep_val, unit) == _fmt_val_unit(failing[0][1], failing[0][2] or unit)
        )
        show_rep = rep_val is not None and not rep_matches_single
    else:
        core_num = verdict_val if verdict_val is not None else median
        if core_num is None:
            return None
        formatted = _fmt_val_unit(core_num, unit)
        core_text = (
            f"{verdict_label} {formatted}"
            if verdict_label and verdict_label not in _TRIVIAL_VERDICT_LABELS
            else formatted
        )
        show_rep = rep_val is not None

    notes: list[str] = []
    if show_rep and rep_val is not None:
        notes.append(f"截图帧 {_fmt_val_unit(rep_val, unit)}")
    if target_text:
        notes.append(f"要求 {target_text}")
    if total_metrics > 1 and any_exceeded and val_exceeded is True and not failing:
        notes.append("未达标")
    suffix = f"（{'；'.join(notes)}）" if notes else ""
    return f"{name}{view_suffix}：{core_text}{suffix}"


def _format_fallback_failing_reps(instances: Sequence[Any], view_suffix: str) -> list[str]:
    grouped: dict[str, tuple[list[str], str]] = {}
    for idx, inst in enumerate(instances, 1):
        if not isinstance(inst, Mapping) or inst.get("passed") is not False:
            continue
        rep_num = _rep_number(inst, idx)
        for item in _mapping_seq(inst.get("values")):
            name = str(item.get("name") or "").strip()
            num = finite_float(item.get("value"), allow_str=True)
            if not name or num is None:
                continue
            unit = str(item.get("unit") or "")
            target = str(item.get("targetText") or "").strip()
            parts, prev_target = grouped.setdefault(name, ([], target))
            parts.append(f"第 {rep_num} 次 {_fmt_val_unit(num, unit)}")
            if not prev_target and target:
                grouped[name] = (parts, target)
    return [
        f"{name}{view_suffix}：{'、'.join(parts)}" + (f"（要求 {target}）" if target else "")
        for name, (parts, target) in grouped.items()
    ]


def _extract_value_dicts(measurement: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if "view" in measurement or "validFrames" in measurement or "values" in measurement:
        return _mapping_seq(measurement.get("values"))
    return [measurement]


def _build_essential_lines(
    measurements: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, ...], bool]:
    populated_views = sum(
        1 for m in measurements if _extract_value_dicts(m) or _mapping_seq(m.get("instances"))
    )
    multi_view = populated_views > 1
    structured_any = any(
        _mapping_seq(m.get("instances"))
        or any(_has_structured_value(v) for v in _extract_value_dicts(m))
        for m in measurements
    )
    lines: list[str] = []

    for m in measurements:
        view_key = str(m.get("view") or "")
        view_label = VIEW_LABELS.get(view_key, view_key)
        view_suffix = f"（{view_label}）" if multi_view and view_label else ""
        values = _extract_value_dicts(m)
        instances = _mapping_seq(m.get("instances"))
        unmeasured_line = format_unmeasured_essential_line(instances, view_suffix=view_suffix)
        if not values and instances:
            lines.extend(_format_fallback_failing_reps(instances, view_suffix))
            if unmeasured_line:
                lines.append(unmeasured_line)
            continue
        any_exceeded = any(v.get("exceeded") is True for v in values)
        for val in values:
            if structured_any or _has_structured_value(val) or instances:
                line = _format_structured_essential(
                    val,
                    instances,
                    total_metrics=len(values),
                    any_exceeded=any_exceeded,
                    view_suffix=view_suffix,
                )
            else:
                name = str(val.get("name") or "").strip()
                median = finite_float(val.get("median"), allow_str=True)
                lo = finite_float(val.get("min"), allow_str=True)
                hi = finite_float(val.get("max"), allow_str=True)
                line = (
                    _fmt_range_summary(
                        f"{name}{view_suffix}",
                        median,
                        lo,
                        hi,
                        str(val.get("unit") or ""),
                        style="legacy",
                    )
                    if name and median is not None and lo is not None and hi is not None
                    else None
                )
            if line:
                lines.append(line)
        if unmeasured_line:
            lines.append(unmeasured_line)
    return tuple(lines), structured_any


def _infer_observation_views(
    check: Mapping[str, Any] | NormalizedCheck,
    measurements: Sequence[Mapping[str, Any]],
    fusion: Mapping[str, Any] | None,
) -> list[str]:
    views = list(
        dict.fromkeys(
            str(m.get("view") or "")
            for m in measurements
            if str(m.get("view") or "") in VIEW_LABELS
        )
    )
    if views:
        return views
    hint = str(check.view if isinstance(check, NormalizedCheck) else check.get("view") or "")
    if hint in VIEW_LABELS:
        return [hint]
    base = fusion.get("baseWeights") if isinstance(fusion, Mapping) else None
    if isinstance(base, Mapping):
        return [
            view
            for view in VIEW_LABELS
            if (w := finite_float(base.get(view), allow_str=True)) is not None and w > 0.0
        ]
    return []


def _format_weight_pair(weights: Mapping[str, Any]) -> str:
    return " / ".join(
        f"{label} {val:.0%}"
        for view, label in VIEW_LABELS.items()
        if view in weights and (val := finite_float(weights.get(view), allow_str=True)) is not None
    )


def _format_fusion_detail_lines(
    fusion: Mapping[str, Any] | None, views: Sequence[str]
) -> list[str]:
    lines: list[str] = []
    dual = _is_dual_view_fusion(fusion)
    view_names = "、".join(VIEW_LABELS.get(v, v) for v in views)
    if dual:
        lines.append(f"观察机位：双视角融合（{view_names or '正面、侧面'}）")
    elif view_names:
        lines.append(f"观察机位：{view_names}")

    if dual and isinstance(fusion, Mapping):
        base_raw = fusion.get("baseWeights")
        base_str = _format_weight_pair(base_raw) if isinstance(base_raw, Mapping) else ""
        if base_str:
            lines.append(f"视角权重：基础 {base_str}")
        eff_raw = fusion.get("effectiveWeights")
        eff_str = _format_weight_pair(eff_raw) if isinstance(eff_raw, Mapping) else ""
        sup = finite_float(fusion.get("support"), allow_str=True)
        sup_str = f"问题支持度 {sup:.0%}" if sup is not None else ""
        if eff_str:
            lines.append(f"实际权重：{eff_str}" + (f"；{sup_str}" if sup_str else ""))
        elif sup_str:
            lines.append(f"问题支持度：{sup:.0%}")
    return lines


def _verdict_mode_line(
    mode: str, trigger_ratio: float | None, settled_frames: int | None
) -> str | None:
    if mode == "frame_ratio":
        if trigger_ratio is not None:
            return f"判定口径：按有效帧超标占比判定（超标帧占比 ≥ {trigger_ratio:.0%} 判未达标）"
        return "判定口径：按有效帧超标占比判定"
    if mode == "settled_tail":
        extras = [
            *([f"稳定段 {settled_frames} 帧"] if settled_frames is not None else []),
            *([f"超标占比 ≥ {trigger_ratio:.0%} 判未达标"] if trigger_ratio is not None else []),
        ]
        suffix = f"（{'，'.join(extras)}）" if extras else ""
        return f"判定口径：仅统计动作/站姿收敛后的尾部稳定帧{suffix}"
    return {
        "absence": "判定口径：单次动作内至少须出现 1 帧达标，全程未出现即判未达标",
        "peak_reach": "判定口径：单次动作内至少有一帧达到红线即通过（看各次峰值是否达标）",
        "per_instance": "判定口径：按每次动作单独统计（任一次未达标即判未达标，不跨次平均稀释）",
    }.get(mode)


def _format_instance_line(inst: Mapping[str, Any], index: int, *, view_prefix: str = "") -> str:
    rep_num = _rep_number(inst, index)
    start_t = finite_float(inst.get("startTime"), allow_str=True)
    end_t = finite_float(inst.get("endTime"), allow_str=True)
    span = f"（{start_t:.2f}s–{end_t:.2f}s）" if start_t is not None and end_t is not None else ""
    passed = inst.get("passed")
    if passed is True:
        status_tag = "（达标）"
    elif passed is False:
        status_tag = "（未达标）"
    elif is_unmeasured_instance(inst):
        status_tag = "（未测到）"
    else:
        status_tag = "（暂无法判断）"

    val_items = _mapping_seq(inst.get("values"))
    rendered_vals: list[str] = []
    for item in val_items:
        num = finite_float(item.get("value"), allow_str=True)
        if num is None:
            continue
        text = _fmt_val_unit(num, str(item.get("unit") or ""))
        name = str(item.get("name") or "").strip()
        rendered_vals.append(f"{name} {text}" if len(val_items) > 1 and name else text)
    inst_reason = str(inst.get("reason") or "").strip()
    if rendered_vals:
        val_text = "、".join(rendered_vals)
        body = f"{val_text}；{inst_reason}" if passed is None and inst_reason else val_text
    else:
        body = inst_reason or "有效帧不足"
    return f"{view_prefix}第 {rep_num} 次{span}：{body}{status_tag}"


def _build_detail_lines(
    check: Mapping[str, Any] | NormalizedCheck,
    measurements: Sequence[Mapping[str, Any]],
    fusion: Mapping[str, Any] | None,
    *,
    has_structured: bool,
) -> tuple[str, ...]:
    views = _infer_observation_views(check, measurements, fusion)
    lines = _format_fusion_detail_lines(fusion, views)
    multi_view = sum(1 for m in measurements if "view" in m or "validFrames" in m) > 1
    seen_modes: set[str] = set()

    for m in measurements:
        view_key = str(m.get("view") or "")
        view_label = VIEW_LABELS.get(view_key, view_key)
        view_prefix = f"{view_label}：" if multi_view and view_label else ""
        metric_prefix = f"{view_label} " if multi_view and view_label else ""

        trig = finite_float(m.get("triggerRatio"), allow_str=True)
        settled = parse_nonneg_int(m.get("settledFrames"))
        mode_line = _verdict_mode_line(str(m.get("verdictMode") or "").strip(), trig, settled)
        if mode_line and mode_line not in seen_modes:
            lines.append(mode_line)
            seen_modes.add(mode_line)

        valid, total = (
            parse_nonneg_int(m.get("validFrames")),
            parse_nonneg_int(m.get("totalFrames")),
        )
        if valid is not None and total is not None:
            ratio = finite_float(m.get("violationRatio"), allow_str=True)
            ratio_str = "不可用" if ratio is None else f"{ratio:.0%}"
            tail_note = f"（其中稳定尾段 {settled} 帧）" if settled is not None else ""
            lines.append(f"{view_prefix}有效帧 {valid}/{total}{tail_note}，超标帧占比 {ratio_str}")

        if has_structured:
            for val in _extract_value_dicts(m):
                name = str(val.get("name") or "").strip()
                median = finite_float(val.get("median"), allow_str=True)
                lo, hi = (
                    finite_float(val.get("min"), allow_str=True),
                    finite_float(val.get("max"), allow_str=True),
                )
                if name and median is not None and lo is not None and hi is not None:
                    lines.append(
                        _fmt_range_summary(
                            f"{metric_prefix}{name}",
                            median,
                            lo,
                            hi,
                            str(val.get("unit") or ""),
                            style="detail",
                        )
                    )

        for idx, inst in enumerate(_mapping_seq(m.get("instances")), 1):
            lines.append(_format_instance_line(inst, idx, view_prefix=metric_prefix))
    return tuple(lines)


def _build_audit_lines(audit_logs: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    lines: list[str] = []
    for audit in audit_logs:
        when, teacher, decision, reason = audit_log_parts(audit)
        clean_teacher = _desensitize_text(teacher).strip()
        clean_reason = _desensitize_text(reason).strip() or "未填写"
        actor = f" 由 {clean_teacher}" if clean_teacher else ""
        lines.append(f"{_desensitize_text(when)}{actor} 复核为「{decision}」；原因：{clean_reason}")
    return tuple(lines)


def _member_view(member: NormalizedCheck) -> CheckMeasurementView:
    if not (member.measurements or member.fusion or member.audit_logs) and (
        member.essential_lines or member.detail_lines or member.audit_lines
    ):
        return CheckMeasurementView(
            essential_lines=member.essential_lines,
            detail_lines=member.detail_lines,
            audit_lines=member.audit_lines,
        )
    return _build_single_view(member)


def _merge_member_views(members: Sequence[NormalizedCheck]) -> CheckMeasurementView:
    member_views = [(m.phase_label or m.phase, _member_view(m)) for m in members]
    essential: list[str] = []
    for phase_label, view in member_views:
        if view.essential_lines:
            essential.append(phase_label)
            essential.extend(f"  {line}" for line in view.essential_lines)

    shared_headers: list[str] = []
    for prefix in _SHARED_DETAIL_PREFIXES:
        candidates = [
            line
            for _, view in member_views
            for line in view.detail_lines
            if line.startswith(prefix)
        ]
        if candidates and len(candidates) == len(member_views) and len(set(candidates)) == 1:
            shared_headers.append(candidates[0])

    shared_set = set(shared_headers)
    detail: list[str] = list(shared_headers)
    for phase_label, view in member_views:
        specific = [line for line in view.detail_lines if line not in shared_set]
        if specific:
            detail.append(phase_label)
            detail.extend(f"  {line}" for line in specific)

    audit: list[str] = []
    for phase_label, view in member_views:
        for line in view.audit_lines:
            tagged = f"{phase_label}：{line}"
            if tagged not in audit:
                audit.append(tagged)

    return CheckMeasurementView(
        essential_lines=tuple(essential), detail_lines=tuple(detail), audit_lines=tuple(audit)
    )


def _build_single_view(check: Mapping[str, Any] | NormalizedCheck) -> CheckMeasurementView:
    measurements = _mapping_seq(
        check.measurements if isinstance(check, NormalizedCheck) else check.get("measurements")
    )
    raw_fusion = check.fusion if isinstance(check, NormalizedCheck) else check.get("fusion")
    fusion = raw_fusion if isinstance(raw_fusion, Mapping) else None
    essential_lines, has_structured = _build_essential_lines(measurements)
    detail_lines = _build_detail_lines(check, measurements, fusion, has_structured=has_structured)
    audit_lines = _build_audit_lines(_extract_audit_logs(check))
    return CheckMeasurementView(
        essential_lines=essential_lines, detail_lines=detail_lines, audit_lines=audit_lines
    )


def build_check_measurement_view(
    check: Mapping[str, Any] | NormalizedCheck,
) -> CheckMeasurementView:
    """将单条或合并检查项构建为必要测量数据、详细数据与复核记录三层视图。"""
    if isinstance(check, NormalizedCheck):
        return _merge_member_views(check.members) if check.members else _member_view(check)
    return _build_single_view(check)


def format_check_detail_text(
    check: Mapping[str, Any] | NormalizedCheck,
    *,
    include_detail: bool = True,
) -> str:
    """将检查项分层测量视图格式化为纯文本块；``include_detail=False`` 时只输出必要测量数据。"""
    view = build_check_measurement_view(check)
    blocks: list[str] = []
    if view.essential_lines:
        blocks.append("必要测量数据：\n" + "\n".join(f"  {line}" for line in view.essential_lines))
    if include_detail and view.detail_lines:
        blocks.append("详细数据：\n" + "\n".join(f"  {line}" for line in view.detail_lines))
    if include_detail and view.audit_lines:
        blocks.append("复核记录：\n" + "\n".join(f"  {line}" for line in view.audit_lines))
    return "\n".join(blocks)
