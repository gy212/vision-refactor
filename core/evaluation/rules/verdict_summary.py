# -*- coding: utf-8 -*-
"""规则轮次元数据与直白结论生成（练习与考试共用单一事实来源）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from core.evaluation.rules import rule_targets as rt
from core.evaluation.rules.feedback_config import FeedbackConfig
from core.evaluation.rules.rule_targets import (
    effective_rule_params,
    format_metric_value,
    verdict_mode_name,
)
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleEvidence, RuleSpec
from core.evaluation.rules.window_context import resolve_window_times
from core.media.segment_layout import VIEW_LABELS

__all__ = [
    "build_verdict_metadata",
    "effective_rule_params",
    "format_metric_value",
    "summarize_check_verdict",
    "verdict_mode_name",
]


@dataclass(frozen=True)
class _EvalEnv:
    spec: RuleSpec
    params: FeedbackConfig
    agg: PhaseVerdict
    is_peak_reach: bool
    valid: np.ndarray
    bad: np.ndarray
    eval_mask: np.ndarray
    details: Mapping[str, tuple[np.ndarray, str]]


def _representative_local_pos(indices: np.ndarray, evidence: Sequence[RuleEvidence]) -> int | None:
    rep = next((e for e in evidence if e.representative and e.purpose == "violation"), None)
    rep = rep or next((e for e in evidence if e.representative), evidence[0] if evidence else None)
    matches = np.flatnonzero(indices == rep.frame) if rep is not None else np.empty(0, int)
    return int(matches[0]) if matches.size else None


def _group_eval_mask(inside: np.ndarray, env: _EvalEnv) -> np.ndarray | None:
    inst_total = int(inside.sum())
    if inst_total == 0:
        return None
    inst_valid = inside & env.valid
    inst_count = int(inst_valid.sum())
    agg = env.agg
    if agg.settled_tail is not None or agg.per_instance:
        if inst_count < agg.min_valid or (inst_count / inst_total) < agg.valid_ratio:
            return None
        return inside & env.eval_mask if agg.settled_tail is not None else inst_valid
    if agg.absence:
        return inst_valid if inst_count >= agg.min_valid else None
    return inst_valid if inst_count > 0 else None


def _rep_metric_entry(
    env: _EvalEnv,
    name: str,
    arr: np.ndarray,
    unit: str,
    fin: np.ndarray,
    rep_passed: bool,
    rep_off: tuple[float | None, str],
) -> dict[str, Any]:
    kind = rt.metric_bound_kind(name)
    is_offset = kind == "hook_offset"
    if env.is_peak_reach:
        pick = (fin & ~env.bad) if (rep_passed and (fin & ~env.bad).any()) else fin
        val = float((np.min if kind == "max" else np.max)(arr[pick]))
        if rep_passed or is_offset:
            exc = False
        else:
            m_bad = rt.metric_bad_mask(name, arr, env.params, env.details)
            exc = True if m_bad is None else (len(env.details) == 1 or bool(m_bad[fin].all()))
    elif is_offset:
        val, _ = rt.hook_offset_summary(arr, fin, env.bad, env.details, env.params, not rep_passed)
        exc = False
    else:
        m_bad = rt.metric_bad_mask(name, arr, env.params, env.details)
        if rep_passed:
            exc = False
        elif m_bad is None:
            exc = True
        else:
            exc = (
                bool(m_bad[fin].any())
                if env.agg.per_instance
                else float(m_bad[fin].mean()) >= env.agg.trigger_ratio
            )
        if exc and m_bad is not None and not env.agg.per_instance:
            val, _ = rt.frame_ratio_summary(
                name, kind, arr, fin, m_bad, env.params, hook_off=rep_off
            )
        else:
            val = float(np.median(arr[fin]))
    target = rt.metric_target_text(
        name, env.params, wrist_offset=rep_off[0] if kind == "hook_bend" else None
    )
    return {"name": name, "unit": unit, "value": val, "targetText": target, "exceeded": exc}


def _rep_metric_values(
    env: _EvalEnv, rep_mask: np.ndarray, rep_passed: bool
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    active_idx: list[int] = []
    rep_off = rt.resolved_hook_offset(env.details, env.bad, rep_mask, env.params, not rep_passed)
    for name, (raw_vals, unit) in env.details.items():
        arr = np.asarray(raw_vals, dtype=float)
        fin = rep_mask & np.isfinite(arr)
        if not fin.any():
            continue
        if rt.metric_bound_kind(name) != "hook_offset":
            active_idx.append(len(items))
        items.append(_rep_metric_entry(env, name, arr, unit, fin, rep_passed, rep_off))
    is_split_peak = env.is_peak_reach and len(env.details) > 1
    if (
        not rep_passed
        and not is_split_peak
        and active_idx
        and not any(items[i]["exceeded"] for i in active_idx)
    ):
        for i in active_idx:
            name = items[i]["name"]
            arr = np.asarray(env.details[name][0], dtype=float)
            fin = rep_mask & np.isfinite(arr)
            m_bad = rt.metric_bad_mask(name, arr, env.params, env.details)
            is_bad = bool(m_bad[fin].any()) if m_bad is not None else True
            items[i]["exceeded"] = is_bad
            if is_bad and m_bad is not None and not env.agg.per_instance:
                items[i]["value"], _ = rt.violating_subset_summary(
                    name, arr, fin, m_bad, env.params
                )
    return items


def _compute_instance_entries(
    env: _EvalEnv, win_times: np.ndarray, groups: Sequence[tuple[int | None, np.ndarray]]
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[bool, float, bool]]]]:
    entries: list[dict[str, Any]] = []
    by_metric: dict[str, list[tuple[bool, float, bool]]] = {name: [] for name in env.details}
    for seq_idx, (rep_id, inside) in enumerate(groups):
        rep_mask = _group_eval_mask(inside, env)
        if rep_mask is None or not rep_mask.any():
            continue
        rep_passed = (
            not bool(env.bad[rep_mask].all())
            if env.is_peak_reach
            else float(env.bad[rep_mask].mean()) < env.agg.trigger_ratio
        )
        rep_values = _rep_metric_values(env, rep_mask, rep_passed)
        if not rep_values:
            continue
        for item in rep_values:
            by_metric[item["name"]].append(
                (rep_passed, float(item["value"]), bool(item["exceeded"]))
            )
        pos = np.flatnonzero(inside)
        entries.append(
            {
                "repetition": seq_idx + 1 if rep_id is None else int(rep_id),
                "passed": bool(rep_passed),
                "startTime": float(win_times[int(pos[0])]),
                "endTime": float(win_times[int(pos[-1])]),
                "values": rep_values,
            }
        )
    return entries, by_metric


def _apply_exceeded_fallback(
    env: _EvalEnv,
    summaries: list[dict[str, Any]],
    active_idx: Sequence[int],
    raw_masks: Sequence[np.ndarray],
) -> None:
    for i in active_idx:
        name = summaries[i]["name"]
        arr = np.asarray(env.details[name][0], dtype=float)
        obs_mask = raw_masks[i]
        m_bad = rt.metric_bad_mask(name, arr, env.params, env.details)
        if env.is_peak_reach:
            val, lbl, exc = rt.peak_violating_fallback(
                rt.metric_bound_kind(name), arr, obs_mask, env.bad, m_bad
            )
            summaries[i]["verdictValue"], summaries[i]["verdictLabel"] = val, lbl
            summaries[i]["exceeded"] = exc
            continue
        is_bad = bool(m_bad[obs_mask].any()) if m_bad is not None else True
        summaries[i]["exceeded"] = is_bad
        if is_bad and m_bad is not None and not env.agg.per_instance:
            val, lbl = rt.violating_subset_summary(name, arr, obs_mask, m_bad, env.params)
            summaries[i]["verdictValue"], summaries[i]["verdictLabel"] = val, lbl


def build_verdict_metadata(
    spec: RuleSpec,
    ctx: RuleContext,
    indices: np.ndarray,
    valid: np.ndarray,
    bad: np.ndarray,
    eval_mask: np.ndarray,
    details: Mapping[str, tuple[np.ndarray, str]],
    groups: Sequence[tuple[int | None, np.ndarray]],
    evidence: Sequence[RuleEvidence],
    *,
    issue: bool,
    unable: bool,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """构造增强的测量值摘要元组（含目标、代表帧值、判定核心值与超标标记）与逐次记录。"""
    agg = spec.aggregation
    is_peak_reach = agg.absence or spec.strategy == "elbow_extension_at_peak"
    env = _EvalEnv(
        spec, effective_rule_params(spec, ctx), agg, is_peak_reach, valid, bad, eval_mask, details
    )
    rep_pos = _representative_local_pos(indices, evidence)
    has_explicit_reps = any(rep_id is not None for rep_id, _ in groups)
    ungrouped_contiguous_peak = spec.strategy == "elbow_extension_at_peak" and not has_explicit_reps
    rep_entries: list[dict[str, Any]] = []
    rep_by_metric: dict[str, list[tuple[bool, float, bool]]] = {name: [] for name in details}
    if not unable and not ungrouped_contiguous_peak:
        rep_entries, rep_by_metric = _compute_instance_entries(
            env, resolve_window_times(indices, ctx), groups
        )

    summaries: list[dict[str, Any]] = []
    active_idx: list[int] = []
    raw_masks: list[np.ndarray] = []
    for name, (raw_vals, unit) in details.items():
        arr = np.asarray(raw_vals, dtype=float)
        obs_mask = eval_mask & np.isfinite(arr)
        if not obs_mask.any():
            continue
        obs = arr[obs_mask]
        rep_ok = rep_pos is not None and bool(valid[rep_pos]) and np.isfinite(arr[rep_pos])
        rep_val = float(arr[rep_pos]) if rep_ok else None
        if unable:
            v_val, v_lbl, exc = None, "", None
        else:
            v_val, v_lbl, exc = rt.compute_metric_verdict(
                name,
                arr,
                obs_mask,
                bad,
                details,
                env.params,
                agg,
                is_peak_reach=is_peak_reach,
                issue=issue,
                rep_records=rep_by_metric.get(name, []),
                indices=indices,
                ungrouped_contiguous_peak=ungrouped_contiguous_peak,
            )
            if rt.metric_bound_kind(name) != "hook_offset":
                active_idx.append(len(summaries))
        raw_masks.append(obs_mask)
        summaries.append(
            {
                "name": name,
                "unit": unit,
                "median": float(np.median(obs)),
                "min": float(obs.min()),
                "max": float(obs.max()),
                "targetText": rt.metric_target_text(name, env.params),
                "representativeValue": rep_val,
                "verdictValue": v_val,
                "verdictLabel": v_lbl,
                "exceeded": exc,
            }
        )

    need_exc_fb = not unable and issue and active_idx and not (is_peak_reach and len(details) > 1)
    if need_exc_fb and not any(summaries[i]["exceeded"] for i in active_idx):
        _apply_exceeded_fallback(env, summaries, active_idx, raw_masks)

    emit_instances = (
        not unable
        and has_explicit_reps
        and (agg.per_instance or env.is_peak_reach or len(groups) > 1)
    )
    return tuple(summaries), tuple(rep_entries) if emit_instances else ()


def _entry_val(entry: Mapping[str, Any]) -> Any:
    val = entry.get("verdictValue")
    return val if val is not None else entry.get("median")


def _notes_paren(*parts: str, sep: str = "，") -> str:
    kept = [p for p in parts if p]
    return f"（{sep.join(kept)}）" if kept else ""


def _viol_pct_note(label: str, violation_ratio: float | None, *, short: bool = False) -> str:
    if (
        label == "超标帧中位"
        and violation_ratio is not None
        and math.isfinite(float(violation_ratio))
    ):
        return f"{float(violation_ratio):.0%} {'超标' if short else '有效帧超标'}"
    return ""


def _fallback_reason(status: str, is_issue: bool, fusion: Mapping[str, Any] | None = None) -> str:
    if fusion and fusion.get("method") == "weighted_support":
        return "正侧加权融合判定违规" if is_issue else "正侧加权融合判定通过"
    if status in {"violation", "pass"}:
        return "已检出违规" if is_issue else "已检查未发现违规"
    return "发现疑似动作问题" if is_issue else "已检查未发现异常"


def _format_view_parts(
    measured: Sequence[Mapping[str, Any]], name: str, unit: str, *, is_issue: bool
) -> str:
    raw_items: list[tuple[str, float, str]] = []
    for m in measured:
        view_label = VIEW_LABELS.get(str(m.get("view") or ""), str(m.get("view") or ""))
        entry = next((v for v in m.get("values", ()) if v.get("name") == name), None)
        if entry is not None and (raw_v := _entry_val(entry)) is not None:
            pct = _viol_pct_note(
                str(entry.get("verdictLabel") or ""), m.get("violationRatio"), short=True
            )
            raw_items.append((view_label, float(raw_v), f"（{pct}）" if is_issue and pct else ""))
    if not raw_items:
        return ""
    if (
        unit
        and unit not in rt.NO_SPACE_UNITS
        and len(raw_items) > 1
        and not any(n for _, _, n in raw_items)
    ):
        return "、".join(f"{lbl} {rt.clean_zero(v):.2f}" for lbl, v, _ in raw_items) + f" {unit}"
    return "、".join(f"{lbl} {format_metric_value(v, unit)}{note}" for lbl, v, note in raw_items)


def _hook_bend_reason(
    primary: Mapping[str, Any],
    offset: Mapping[str, Any],
    *,
    is_issue: bool,
    violation_ratio: float | None = None,
) -> str:
    val_txt = format_metric_value(_entry_val(primary), str(primary.get("unit") or ""))
    label = str(primary.get("verdictLabel") or "实测中位")
    raw_off, target = _entry_val(offset), str(primary.get("targetText") or "")
    side_txt, limit_txt = rt.hook_bend_side_limit(
        float(raw_off) if raw_off is not None else None, target, FeedbackConfig()
    )
    pct = _viol_pct_note(label, violation_ratio) if is_issue else ""
    suffix = _notes_paren(pct, side_txt, f"要求 {limit_txt}" if limit_txt else "")
    return f"{primary['name']}{label} {val_txt}{'' if is_issue else '，符合要求'}{suffix}"


def _format_hook_failed_instances(
    values: Sequence[Mapping[str, Any]],
    instances: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, Any]],
    verdict_mode: str,
) -> str:
    defaults, parsed = FeedbackConfig(), []
    for inst in failed:
        subs = inst.get("values", ())
        r_sub = next((s for s in subs if s.get("name") == "侧面小臂与大臂投影比"), None)
        if r_sub is None or r_sub.get("value") is None:
            continue
        o_sub = next((s for s in subs if s.get("name") == "腕相对肘前向偏移"), None)
        off_v = float(o_sub["value"]) if o_sub and o_sub.get("value") is not None else None
        side_txt, lim = rt.hook_bend_side_limit(off_v, str(r_sub.get("targetText") or ""), defaults)
        unit = str(r_sub.get("unit") or "倍大臂")
        parsed.append((int(inst["repetition"]), float(r_sub["value"]), unit, side_txt, lim))
    if not parsed:
        return _format_failed_instances(values, instances, failed, verdict_mode)
    if len(parsed) == 1 or len({(p[3], p[4]) for p in parsed}) > 1:
        return "；".join(
            f"第 {r} 次侧面小臂与大臂投影比 {format_metric_value(v, u)}{_notes_paren(s, f'要求 {lim}' if lim else '')}"
            for r, v, u, s, lim in parsed
        )
    w_rep, w_val = rt.pick_worst_rep(
        [(p[0], p[1]) for p in parsed], "侧面小臂与大臂投影比", defaults
    )
    _, _, unit, side_txt, lim = parsed[0]
    reps = "、".join(str(p[0]) for p in parsed)
    tail = "，".join(x for x in (side_txt, f"要求 {lim}" if lim else "") if x)
    return (
        f"第 {reps} 次未达标（最差第 {w_rep} 次侧面小臂与大臂投影比 "
        f"{format_metric_value(w_val, unit)}" + (f"，{tail}" if tail else "") + "）"
    )


def _single_metric_line(
    v: Mapping[str, Any], *, with_target: bool = True, violation_ratio: float | None = None
) -> str:
    val_txt = format_metric_value(_entry_val(v), str(v.get("unit") or ""))
    label = str(v.get("verdictLabel") or "实测中位")
    base = f"{v['name']}{label} {val_txt}"
    if not with_target:
        return base
    target = str(v.get("targetText") or "")
    return f"{base}{_notes_paren(_viol_pct_note(label, violation_ratio), f'要求 {target}' if target else '')}"


def _format_non_simultaneous_reason(
    values: Sequence[Mapping[str, Any]],
    *,
    instances: Sequence[Mapping[str, Any]] = (),
    failed: Sequence[Mapping[str, Any]] = (),
) -> str:
    items = [_single_metric_line(v, with_target=False) for v in values if _entry_val(v) is not None]
    targets = [f"{v['name']} {v['targetText']}" for v in values if v.get("targetText")]
    reps = (
        "、".join(str(inst["repetition"]) for inst in failed if inst.get("repetition") is not None)
        if len(instances) > 1 and failed
        else ""
    )
    prefix = f"第 {reps} 次未在同一帧同时达标" if reps else "未在同一帧同时达标"
    return f"{prefix}{_notes_paren('、'.join(items), '要求 ' + ' 且 '.join(targets) if targets else '', sep='；')}"


def _format_failed_instances(
    values: Sequence[Mapping[str, Any]],
    instances: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, Any]],
    verdict_mode: str,
    *,
    violation_ratio: float | None = None,
) -> str:
    val_meta = {v.get("name"): v for v in values if v.get("name")}
    exceeded_names = [v["name"] for v in values if v.get("exceeded") is True] or list(
        dict.fromkeys(
            v["name"]
            for inst in failed
            for v in inst.get("values", ())
            if v.get("exceeded") is True and v.get("name")
        )
    )
    if not exceeded_names:
        return _format_non_simultaneous_reason(values, instances=instances, failed=failed)
    parts, defaults = [], FeedbackConfig()
    for name in exceeded_names:
        meta = val_meta.get(name, {})
        unit, target = str(meta.get("unit") or ""), str(meta.get("targetText") or "")
        label = str(meta.get("verdictLabel") or "实测")
        if len(instances) > 1 and (verdict_mode == "per_instance" or label in {"超标轮次", "实测"}):
            label = ""
        rep_pairs = [
            (int(inst["repetition"]), float(sub["value"]))
            for inst in failed
            if (sub := next((s for s in inst.get("values", ()) if s.get("name") == name), None))
            and sub.get("exceeded")
        ]
        if not rep_pairs:
            continue
        worst_rep, worst_val = rt.pick_worst_rep(rep_pairs, name, defaults)
        val_txt = format_metric_value(worst_val, unit)
        if len(instances) == 1:
            parts.append(
                f"{name}{label} {val_txt}{_notes_paren(_viol_pct_note(label, violation_ratio), f'要求 {target}' if target else '')}"
            )
        elif len(rep_pairs) == 1:
            parts.append(
                f"第 {worst_rep} 次{name}{label} {val_txt}{_notes_paren(f'要求 {target}' if target else '')}"
            )
        else:
            reps = "、".join(str(r) for r, _ in rep_pairs)
            parts.append(
                f"第 {reps} 次未达标（最差第 {worst_rep} 次{name}{label} {val_txt}"
                + (f"，要求 {target}" if target else "")
                + "）"
            )
    non_simul_reps = [
        inst["repetition"]
        for inst in failed
        if inst.get("repetition") is not None
        and not any(sub.get("exceeded") is True for sub in inst.get("values") or ())
    ]
    if non_simul_reps and parts:
        parts.append("第 " + "、".join(str(r) for r in non_simul_reps) + " 次未在同一帧同时达标")
    if not parts and non_simul_reps:
        return _format_non_simultaneous_reason(values, instances=instances, failed=failed)
    return "；".join(parts)


def _format_mixed_pass_reason(
    items: Sequence[str],
    targets: Sequence[str],
    local_failed: Sequence[Mapping[str, Any]],
    verdict_mode: str,
    active: Sequence[Mapping[str, Any]],
) -> str:
    is_peak = verdict_mode == "peak_reach" or any(v.get("verdictLabel") == "峰值" for v in active)
    if local_failed:
        reps = "、".join(
            str(inst["repetition"]) for inst in local_failed if inst.get("repetition") is not None
        )
        tag = "未达标" if is_peak else "偏离"
        local_note = (
            f"第 {reps} 次局部{tag}但整体占比未达违规门槛"
            if reps
            else f"部分轮次局部{tag}但整体占比未达违规门槛"
        )
    else:
        local_note = "部分轮次待核验"
    req = f"，要求 {'；'.join(targets)}" if targets else ""
    return f"总体未超标（{'、'.join(items)}；{local_note}{req}）"


def _format_single_view(
    values: Sequence[Mapping[str, Any]],
    instances: Sequence[Mapping[str, Any]],
    verdict_mode: str,
    *,
    is_issue: bool,
    violation_ratio: float | None = None,
) -> str:
    by_name = {v.get("name"): v for v in values}
    hook_p, hook_o = by_name.get("侧面小臂与大臂投影比"), by_name.get("腕相对肘前向偏移")
    is_hook = len(values) == 2 and hook_p is not None and hook_o is not None
    if is_issue:
        failed = [inst for inst in instances if not inst.get("passed", True)]
        if is_hook:
            if len(instances) > 1 and failed:
                return _format_hook_failed_instances(values, instances, failed, verdict_mode)
            return _hook_bend_reason(hook_p, hook_o, is_issue=True, violation_ratio=violation_ratio)
        if failed:
            return _format_failed_instances(
                values, instances, failed, verdict_mode, violation_ratio=violation_ratio
            )
        if (
            verdict_mode in {"absence", "peak_reach"}
            and len(values) > 1
            and not any(v.get("exceeded") is True for v in values)
        ):
            return _format_non_simultaneous_reason(values)
        exceeded = [v for v in values if v.get("exceeded") is True] or [
            v for v in values if v.get("verdictValue") is not None
        ]
        return "；".join(
            _single_metric_line(v, with_target=True, violation_ratio=violation_ratio)
            for v in exceeded
        )

    if is_hook and not (
        len(instances) > 1 and any(inst.get("passed") is False for inst in instances)
    ):
        return _hook_bend_reason(hook_p, hook_o, is_issue=False, violation_ratio=violation_ratio)
    active = [v for v in values if v.get("name") != "腕相对肘前向偏移"] or list(values)
    items = [_single_metric_line(v, with_target=False) for v in active]
    targets = list(dict.fromkeys(str(v["targetText"]) for v in active if v.get("targetText")))
    req = _notes_paren(f"要求 {'；'.join(targets)}" if targets else "")
    if len(instances) > 1:
        if all(inst.get("passed") is True for inst in instances):
            return f"各次均达标（{'、'.join(items)}）{req}"
        local_failed = [inst for inst in instances if inst.get("passed") is False]
        return _format_mixed_pass_reason(items, targets, local_failed, verdict_mode, active)
    return f"{'、'.join(items)}，符合要求{req}"


def summarize_check_verdict(
    *,
    status: str,
    measurements: Sequence[Mapping[str, Any]],
    fusion: Mapping[str, Any] | None = None,
) -> str:
    """根据正侧实测数据与目标红线，生成练习与考试共用的直白事实结论。"""
    is_issue = status in {"candidate", "violation"}
    measured = [m for m in measurements if isinstance(m, Mapping) and m.get("values")]
    if not measured:
        return _fallback_reason(status, is_issue, fusion)
    if len(measured) > 1:
        primary = measured[0]["values"][0]
        name, unit = str(primary.get("name") or ""), str(primary.get("unit") or "")
        target = str(primary.get("targetText") or "")
        view_parts = _format_view_parts(measured, name, unit, is_issue=is_issue)
        if is_issue and target.startswith("≤ "):
            return f"{name}超出 {target[2:]}（{view_parts}）"
        req = f"；要求 {target}" if target else ""
        return f"{name}{'未达标' if is_issue else '符合要求'}（{view_parts}{req}）"
    only = measured[0]
    return _format_single_view(
        only["values"],
        only.get("instances") or (),
        str(only.get("verdictMode") or "frame_ratio"),
        is_issue=is_issue,
        violation_ratio=only.get("violationRatio"),
    ) or _fallback_reason(status, is_issue)
