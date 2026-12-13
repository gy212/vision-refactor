# -*- coding: utf-8 -*-
"""单次动作轮次的测量覆盖核对、缺测归因与历史轮次对账（L3/L4 共用单一事实来源）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from typing import Any

import numpy as np

from core.evaluation.rules import rule_targets as rt
from core.evaluation.rules.feedback_config import FeedbackConfig
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleSpec
from core.pose.validity import landmark_label

__all__ = [
    "build_unmeasured_instance",
    "compute_instance_entries",
    "format_unmeasured_clauses",
    "format_unmeasured_essential_line",
    "format_unmeasured_pass_reason",
    "group_is_measured",
    "has_unmeasured_instances",
    "is_unmeasured_instance",
    "reconcile_measurement_instances",
]


def group_is_measured(
    inside: np.ndarray,
    valid: np.ndarray,
    agg: PhaseVerdict | None,
) -> bool:
    """判定单次动作切片在对应聚合策略下是否具备有效测量覆盖（证据与摘要共用同一判据）。"""
    inst_total = int(inside.sum())
    if inst_total == 0:
        return False
    inst_count = int((inside & valid).sum())
    if agg is not None and (agg.settled_tail is not None or agg.per_instance):
        return inst_count >= agg.min_valid and (inst_count / inst_total) >= agg.valid_ratio
    if agg is not None and agg.absence:
        return inst_count >= agg.min_valid
    return inst_count > 0


def is_unmeasured_instance(inst: Mapping[str, Any]) -> bool:
    """判定单条轮次记录是否表示缺测/未测到（兼容新字段 ``measured`` 与仅保存 ``passed=None``）。"""
    if inst.get("measured") is False:
        return True
    return inst.get("passed") is None and not inst.get("values")


def has_unmeasured_instances(measurements: Sequence[Mapping[str, Any]]) -> bool:
    """判定检查项测量记录中是否存在任一缺测轮次。"""
    for m in measurements:
        if not isinstance(m, Mapping):
            continue
        raw_instances = m.get("instances")
        if not isinstance(raw_instances, Sequence) or isinstance(raw_instances, (str, bytes)):
            continue
        if any(
            isinstance(inst, Mapping) and is_unmeasured_instance(inst) for inst in raw_instances
        ):
            return True
    return False


def _coverage_span(ctx: RuleContext, scope: str, rep_id: int) -> tuple[float | None, float | None]:
    views = ctx.phase_coverage.get(scope, {}).get("views", {})
    view_cov = views.get(ctx.view, {}) if isinstance(views, Mapping) else {}
    for item in view_cov.get("instances", ()):
        if isinstance(item, Mapping) and item.get("repetition") == rep_id:
            start, end = item.get("start"), item.get("end")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                return float(start), float(end)
    return None, None


def _missing_landmark_details(
    spec: RuleSpec,
    phase_mask: np.ndarray | None,
    inside: np.ndarray,
    inst_total: int,
) -> list[tuple[str, int, int]]:
    if phase_mask is None or inst_total <= 0 or not spec.required:
        return []
    rep_mask = phase_mask[inside]
    found: list[tuple[str, int, int]] = []
    for idx in dict.fromkeys(spec.required):
        if idx >= rep_mask.shape[1]:
            continue
        vis = int(rep_mask[:, idx].sum())
        if vis < inst_total:
            found.append((landmark_label(idx), vis, inst_total))
    return found


def _unmeasured_reason(
    inst_count: int,
    inst_total: int,
    absent: Sequence[tuple[str, int, int]],
    *,
    has_phase_mask: bool,
) -> str:
    if inst_total <= 0:
        return "该次无有效观测帧（0/0 帧）"
    pts_text = "、".join(f"{lbl} {vis}/{tot} 帧" for lbl, vis, tot in absent)
    if inst_count <= 0:
        if absent:
            if any(vis == 0 for _, vis, _ in absent):
                return f"{pts_text}可见"
            return f"有效帧 0/{inst_total}（{pts_text}可见）"
        if has_phase_mask:
            return f"有效帧 0/{inst_total}（身体尺度或测量参照不可用）"
        return f"有效帧 0/{inst_total}"
    if absent:
        return f"有效帧不足（{inst_count}/{inst_total} 帧，{pts_text}可见）"
    if has_phase_mask:
        return f"有效帧不足（{inst_count}/{inst_total} 帧，身体尺度或测量参照不可用）"
    return f"有效帧不足（{inst_count}/{inst_total} 帧）"


def build_unmeasured_instance(
    spec: RuleSpec,
    ctx: RuleContext,
    win_times: np.ndarray,
    rep_id: int,
    inside: np.ndarray,
    valid: np.ndarray,
    phase_mask: np.ndarray | None,
) -> dict[str, Any]:
    """构造单次缺测动作的结构化实例记录，保留时段、有效帧计数与具体缺失关键点原因。"""
    pos = np.flatnonzero(inside)
    inst_total = int(pos.size)
    inst_count = int((inside & valid).sum()) if inst_total else 0
    if pos.size:
        start_t: float | None = float(win_times[int(pos[0])])
        end_t: float | None = float(win_times[int(pos[-1])])
    else:
        start_t, end_t = _coverage_span(ctx, spec.scope, rep_id)
    absent = _missing_landmark_details(spec, phase_mask, inside, inst_total)
    reason = _unmeasured_reason(
        inst_count, inst_total, absent, has_phase_mask=phase_mask is not None
    )
    entry: dict[str, Any] = {
        "repetition": int(rep_id),
        "passed": None,
        "measured": False,
        "validFrames": inst_count,
        "totalFrames": inst_total,
        "values": [],
        "reason": reason,
    }
    if start_t is not None and end_t is not None:
        entry["startTime"] = start_t
        entry["endTime"] = end_t
    if absent:
        entry["missingLandmarks"] = [lbl for lbl, _, _ in absent]
    return entry


def _rep_metric_entry(
    params: FeedbackConfig,
    agg: PhaseVerdict,
    is_peak_reach: bool,
    bad: np.ndarray,
    details: Mapping[str, tuple[np.ndarray, str]],
    name: str,
    arr: np.ndarray,
    unit: str,
    fin: np.ndarray,
    rep_passed: bool,
    rep_off: tuple[float | None, str],
) -> dict[str, Any]:
    kind = rt.metric_bound_kind(name)
    is_offset = kind == "hook_offset"
    if is_peak_reach:
        pick = (fin & ~bad) if (rep_passed and (fin & ~bad).any()) else fin
        val = float((np.min if kind == "max" else np.max)(arr[pick]))
        if rep_passed or is_offset:
            exc = False
        else:
            m_bad = rt.metric_bad_mask(name, arr, params, details)
            exc = True if m_bad is None else (len(details) == 1 or bool(m_bad[fin].all()))
    elif is_offset:
        val, _ = rt.hook_offset_summary(arr, fin, bad, details, params, not rep_passed)
        exc = False
    else:
        m_bad = rt.metric_bad_mask(name, arr, params, details)
        if rep_passed:
            exc = False
        elif m_bad is None:
            exc = True
        else:
            exc = (
                bool(m_bad[fin].any())
                if agg.per_instance
                else float(m_bad[fin].mean()) >= agg.trigger_ratio
            )
        if exc and m_bad is not None and not agg.per_instance:
            val, _ = rt.frame_ratio_summary(name, kind, arr, fin, m_bad, params, hook_off=rep_off)
        else:
            val = float(np.median(arr[fin]))
    target = rt.metric_target_text(
        name, params, wrist_offset=rep_off[0] if kind == "hook_bend" else None
    )
    return {"name": name, "unit": unit, "value": val, "targetText": target, "exceeded": exc}


def _rep_metric_values(
    params: FeedbackConfig,
    agg: PhaseVerdict,
    is_peak_reach: bool,
    bad: np.ndarray,
    details: Mapping[str, tuple[np.ndarray, str]],
    rep_mask: np.ndarray,
    rep_passed: bool,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    active_idx: list[int] = []
    rep_off = rt.resolved_hook_offset(details, bad, rep_mask, params, not rep_passed)
    for name, (raw_vals, unit) in details.items():
        arr = np.asarray(raw_vals, dtype=float)
        fin = rep_mask & np.isfinite(arr)
        if not fin.any():
            continue
        if rt.metric_bound_kind(name) != "hook_offset":
            active_idx.append(len(items))
        items.append(
            _rep_metric_entry(
                params, agg, is_peak_reach, bad, details, name, arr, unit, fin, rep_passed, rep_off
            )
        )
    is_split_peak = is_peak_reach and len(details) > 1
    if (
        not rep_passed
        and not is_split_peak
        and active_idx
        and not any(items[i]["exceeded"] for i in active_idx)
    ):
        for i in active_idx:
            name = items[i]["name"]
            arr = np.asarray(details[name][0], dtype=float)
            fin = rep_mask & np.isfinite(arr)
            m_bad = rt.metric_bad_mask(name, arr, params, details)
            is_bad = bool(m_bad[fin].any()) if m_bad is not None else True
            items[i]["exceeded"] = is_bad
            if is_bad and m_bad is not None and not agg.per_instance:
                items[i]["value"], _ = rt.violating_subset_summary(name, arr, fin, m_bad, params)
    return items


def _rep_unable_metric_values(
    params: FeedbackConfig,
    is_peak_reach: bool,
    details: Mapping[str, tuple[np.ndarray, str]],
    rep_mask: np.ndarray,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    off_entry = details.get("腕相对肘前向偏移")
    wrist_off: float | None = None
    if off_entry is not None:
        off_arr = np.asarray(off_entry[0], dtype=float)
        off_fin = rep_mask & np.isfinite(off_arr)
        if off_fin.any():
            wrist_off = float(np.median(off_arr[off_fin]))
    for name, (raw_vals, unit) in details.items():
        arr = np.asarray(raw_vals, dtype=float)
        fin = rep_mask & np.isfinite(arr)
        if not fin.any():
            continue
        kind = rt.metric_bound_kind(name)
        if is_peak_reach and kind != "hook_offset":
            val = float((np.min if kind == "max" else np.max)(arr[fin]))
        else:
            val = float(np.median(arr[fin]))
        target = rt.metric_target_text(
            name, params, wrist_offset=wrist_off if kind == "hook_bend" else None
        )
        items.append(
            {
                "name": name,
                "unit": unit,
                "value": val,
                "targetText": target,
                "exceeded": None,
            }
        )
    return items


def _measured_instance_record(
    seq_idx: int,
    rep_id: int | None,
    inside: np.ndarray,
    valid: np.ndarray,
    win_times: np.ndarray,
    rep_values: list[dict[str, Any]],
    *,
    passed: bool | None,
) -> dict[str, Any]:
    pos = np.flatnonzero(inside)
    return {
        "repetition": seq_idx + 1 if rep_id is None else int(rep_id),
        "passed": passed,
        "measured": True,
        "validFrames": int((inside & valid).sum()),
        "totalFrames": int(pos.size),
        "startTime": float(win_times[int(pos[0])]),
        "endTime": float(win_times[int(pos[-1])]),
        "values": rep_values,
    }


def compute_instance_entries(
    spec: RuleSpec,
    ctx: RuleContext,
    params: FeedbackConfig,
    agg: PhaseVerdict,
    *,
    is_peak_reach: bool,
    valid: np.ndarray,
    bad: np.ndarray,
    eval_mask: np.ndarray,
    details: Mapping[str, tuple[np.ndarray, str]],
    win_times: np.ndarray,
    groups: Sequence[tuple[int | None, np.ndarray]],
    phase_mask: np.ndarray | None,
    has_explicit_reps: bool,
    unable: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[bool, float, bool]]]]:
    """逐次生成实测与缺测轮次记录，并同步返回各指标的实测轮次元组供聚合摘要使用。"""
    entries: list[dict[str, Any]] = []
    by_metric: dict[str, list[tuple[bool, float, bool]]] = {name: [] for name in details}
    for seq_idx, (rep_id, inside) in enumerate(groups):
        if group_is_measured(inside, valid, agg):
            rep_mask: np.ndarray | None = (
                inside & eval_mask if agg.settled_tail is not None else inside & valid
            )
        else:
            rep_mask = None
        if rep_mask is None or not rep_mask.any():
            if has_explicit_reps and rep_id is not None:
                entries.append(
                    build_unmeasured_instance(
                        spec, ctx, win_times, int(rep_id), inside, valid, phase_mask
                    )
                )
            continue
        if unable:
            rep_values = _rep_unable_metric_values(params, is_peak_reach, details, rep_mask)
            if not rep_values:
                if details and has_explicit_reps and rep_id is not None:
                    entries.append(
                        build_unmeasured_instance(
                            spec, ctx, win_times, int(rep_id), inside, valid, phase_mask
                        )
                    )
                continue
            entries.append(
                _measured_instance_record(
                    seq_idx, rep_id, inside, valid, win_times, rep_values, passed=None
                )
            )
            continue
        rep_passed = (
            not bool(bad[rep_mask].all())
            if is_peak_reach
            else float(bad[rep_mask].mean()) < agg.trigger_ratio
        )
        rep_values = _rep_metric_values(
            params, agg, is_peak_reach, bad, details, rep_mask, rep_passed
        )
        if not rep_values:
            if details and has_explicit_reps and rep_id is not None:
                entries.append(
                    build_unmeasured_instance(
                        spec, ctx, win_times, int(rep_id), inside, valid, phase_mask
                    )
                )
            continue
        for item in rep_values:
            by_metric[item["name"]].append(
                (rep_passed, float(item["value"]), bool(item["exceeded"]))
            )
        entries.append(
            _measured_instance_record(
                seq_idx, rep_id, inside, valid, win_times, rep_values, passed=bool(rep_passed)
            )
        )
    return entries, by_metric


def _finite_time(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def format_unmeasured_essential_line(
    instances: Sequence[Mapping[str, Any]], *, view_suffix: str = ""
) -> str | None:
    """将缺测轮次的时段与缺失原因整理为必要测量数据行；无缺测时返回 None。"""
    parts: list[str] = []
    for idx, inst in enumerate(instances, 1):
        if not is_unmeasured_instance(inst):
            continue
        rep_no = _positive_rep(inst.get("repetition")) or idx
        start_t = _finite_time(inst.get("startTime"))
        end_t = _finite_time(inst.get("endTime"))
        span = (
            f"（{start_t:.2f}s–{end_t:.2f}s）" if start_t is not None and end_t is not None else ""
        )
        reason = str(inst.get("reason") or "有效帧不足").strip()
        parts.append(f"第 {rep_no} 次{span}{reason}")
    return f"未测到轮次{view_suffix}：{'；'.join(parts)}" if parts else None


def format_unmeasured_clauses(unmeasured: Sequence[Mapping[str, Any]]) -> str:
    """将缺测轮次按相同原因合并，生成直白中文短语（如「第 1 次左肘 0/5 帧可见（未测到）」）。"""
    grouped: dict[str, list[str]] = {}
    for inst in unmeasured:
        rep = inst.get("repetition")
        rep_str = str(int(rep)) if isinstance(rep, int) and not isinstance(rep, bool) else ""
        reason = str(inst.get("reason") or "").strip()
        grouped.setdefault(reason, []).append(rep_str)
    parts: list[str] = []
    for reason, raw_reps in grouped.items():
        reps = "、".join(r for r in raw_reps if r)
        prefix = f"第 {reps} 次" if reps else "部分轮次"
        if not reason:
            parts.append(f"{prefix}未测到")
        elif "（" in reason:
            parts.append(f"{prefix}未测到：{reason}")
        else:
            parts.append(f"{prefix}{reason}（未测到）")
    return "，".join(parts)


def format_unmeasured_pass_reason(
    items: Sequence[str],
    targets: Sequence[str],
    instances: Sequence[Mapping[str, Any]],
    unmeasured: Sequence[Mapping[str, Any]],
    local_failed: Sequence[Mapping[str, Any]],
    verdict_mode: str,
    active: Sequence[Mapping[str, Any]],
    *,
    extra_req: str = "",
) -> str:
    """为含缺测轮次的通过/未见异常项生成直白中文依据，区分未测到与局部未达标。"""
    total = len(instances)
    unmeas_text = format_unmeasured_clauses(unmeasured)
    if local_failed:
        is_peak = verdict_mode == "peak_reach" or any(
            v.get("verdictLabel") == "峰值" for v in active
        )
        fail_reps = "、".join(
            str(inst["repetition"]) for inst in local_failed if inst.get("repetition") is not None
        )
        tag = "未达标" if is_peak else "偏离"
        fail_note = (
            f"第 {fail_reps} 次局部{tag}但整体占比未达违规门槛"
            if fail_reps
            else f"部分轮次局部{tag}但整体占比未达违规门槛"
        )
        req_inner = f"，要求 {'；'.join(targets)}" if targets else ""
        return f"共 {total} 次，总体未超标（{'、'.join(items)}；{unmeas_text}；{fail_note}{req_inner}）"
    passed = [inst for inst in instances if inst.get("passed") is True]
    if not passed:
        return f"共 {total} 次，{unmeas_text}"
    pass_reps = "、".join(
        str(inst["repetition"]) for inst in passed if inst.get("repetition") is not None
    )
    if pass_reps:
        pass_suffix = "均达标" if len(passed) > 1 else "达标"
        measured_text = f"第 {pass_reps} 次实测{pass_suffix}"
    else:
        measured_text = "其余轮次实测达标"
    req = extra_req or (f"（要求 {'；'.join(targets)}）" if targets else "")
    return f"共 {total} 次，{unmeas_text}，{measured_text}（{'、'.join(items)}）{req}"


def _positive_rep(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _expected_slots_for_scope(
    phase_instances: Sequence[Mapping[str, Any]] | None,
    segment: str,
    phase: str,
) -> dict[int, Mapping[str, Any]]:
    if not phase_instances:
        return {}
    slots: dict[int, Mapping[str, Any]] = {}
    for slot in phase_instances:
        if not isinstance(slot, Mapping):
            continue
        if slot.get("segment") != segment or slot.get("phase") != phase:
            continue
        rep = _positive_rep(slot.get("repetition"))
        if rep is not None and rep not in slots:
            slots[rep] = slot
    return slots


def _reconcile_single_measurement(
    measurement: Mapping[str, Any],
    expected_slots: Mapping[int, Mapping[str, Any]],
) -> tuple[dict[str, Any], bool]:
    raw_instances = measurement.get("instances")
    if not isinstance(raw_instances, list) or not raw_instances:
        return dict(measurement), False
    seen_reps = {
        rep
        for inst in raw_instances
        if isinstance(inst, Mapping) and (rep := _positive_rep(inst.get("repetition"))) is not None
    }
    if not seen_reps:
        return dict(measurement), False
    missing_reps = sorted(set(expected_slots) - seen_reps)
    if not missing_reps:
        return dict(measurement), False

    updated = deepcopy(dict(measurement))
    inst_list: list[dict[str, Any]] = list(updated.get("instances") or [])
    for rep in missing_reps:
        slot = expected_slots[rep]
        item: dict[str, Any] = {
            "repetition": rep,
            "passed": None,
            "measured": False,
            "values": [],
            "reason": "未保存该次有效观测",
        }
        start_t = _finite_time(slot.get("start"))
        end_t = _finite_time(slot.get("end"))
        if start_t is not None and end_t is not None:
            item["startTime"] = start_t
            item["endTime"] = end_t
        inst_list.append(item)
    inst_list.sort(
        key=lambda it: (
            _positive_rep(it.get("repetition")) is None,
            _positive_rep(it.get("repetition")) or 0,
        )
    )
    updated["instances"] = inst_list
    measured_count = sum(1 for it in inst_list if not is_unmeasured_instance(it))
    if measured_count > 0:
        replacement_lbl = "实测最高达" if measured_count == 1 else "实测最高至少"
        for val in updated.get("values") or ():
            if isinstance(val, dict) and val.get("verdictLabel") in {"各次最高至少", "最高达"}:
                val["verdictLabel"] = replacement_lbl
    return updated, True


def reconcile_measurement_instances(
    measurements: Sequence[Mapping[str, Any]],
    phase_instances: Sequence[Mapping[str, Any]] | None,
    *,
    segment: str,
    phase: str,
) -> tuple[list[dict[str, Any]], bool]:
    """用共享 ``phaseInstances`` 对账已保存测量实例，补齐缺测轮次；旧记录无逐次信息时不臆造。"""
    expected_slots = _expected_slots_for_scope(phase_instances, segment, phase)
    if not expected_slots or not measurements:
        return [dict(m) for m in measurements if isinstance(m, Mapping)], False
    out: list[dict[str, Any]] = []
    changed = False
    for m in measurements:
        if not isinstance(m, Mapping):
            continue
        reconciled, item_changed = _reconcile_single_measurement(m, expected_slots)
        out.append(reconciled)
        changed = changed or item_changed
    return out, changed
