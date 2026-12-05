# -*- coding: utf-8 -*-
"""规则实测目标红线、轮次元数据与直白结论生成（练习与考试共用单一事实来源）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from core.evaluation.paired_torso import FRONTAL_PROJECTION_RATIO
from core.evaluation.rules.feedback_config import FeedbackConfig
from core.evaluation.rules.segment_blueprints import SEGMENT_CHECK_BLUEPRINTS
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleEvidence, RuleSpec
from core.evaluation.rules.window_context import resolve_window_times
from core.media.segment_layout import VIEW_LABELS

_NO_SPACE = {"度": "°", "%": "%"}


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


def _clean_zero(value: float) -> float:
    return 0.0 if abs(value) < 1e-9 else float(value)


def _fmt_num(value: float, *, g_fmt: bool = False) -> str:
    val = _clean_zero(value)
    if g_fmt:
        return f"{val:g}"
    return f"{val:.2f}" if abs(val - round(val, 2)) < 1e-6 else f"{val:.3f}".rstrip("0").rstrip(".")


def format_metric_value(value: float | None, unit: str) -> str:
    """按指标单位格式化数值：角度与百分比保留 1 位小数，比例与时长保留 2 位小数。"""
    if value is None or not math.isfinite(float(value)):
        return "不可用"
    val = _clean_zero(float(value))
    if unit in _NO_SPACE:
        return f"{val:.1f}{_NO_SPACE[unit]}"
    return f"{val:.2f} {unit}" if unit else f"{val:.2f}"


_METRIC_SPECS: dict[str, tuple[Any, ...]] = {
    "前手肘角": ("range", "stance_elbow_min", 135.0, "度"),
    "前手腕低于肩距离": ("max", 0.0, "倍上身长"),
    "后手肘离上身中段距离": ("max", 0.5, "倍上身长"),
    "左膝角": ("max", "stance_knee_max", "度"),
    "右膝角": ("max", "stance_knee_max", "度"),
    "两脚站距与肩宽比": ("range", "stance_width_min", "stance_width_max", "倍肩宽"),
    "后脚尖领先后脚跟距离": ("min", 0.0, "倍上身长"),
    "正面与侧面肩宽比": ("max", FRONTAL_PROJECTION_RATIO, "倍"),
    "护手腕离嘴边距离": ("max", "punch_recovery", "倍上身长"),
    "护手腕掉到肩下距离": ("max", "guard_shoulder_drop", "倍上身长"),
    "护手肘退到身后距离": ("max", "guard_back", "倍上身长"),
    "肘在肩下距离": ("min", "-elbow_raise", "倍上身长"),
    "护手大臂与躯干夹角": ("max", "kick_guard_elbow_flare", "度"),
    "起动前拳头下沉距离": ("max", "punch_drop", "倍上身长"),
    "起动前向后拉手距离": ("max", "punch_pull", "倍上身长"),
    "收回后手腕离嘴边距离": ("max", "punch_recovery", "倍上身长"),
    "出拳手臂与身体夹角": ("sym_range", 90.0, "punch_level_deviation", "度"),
    "拳肩高度差": ("max", "shoulder_height", "倍上身长"),
    "出拳峰值后滞留时长": ("max", "punch_unrecovered_hold_seconds", "秒"),
    "前后手衔接停顿": ("max", "combo_punch_pause_max", "秒"),
    "鼻尖相对站姿下沉量": ("max", "head_down_drop", "倍上身长"),
    "正面双肩倾斜角": ("max", "body_lean_angle", "度"),
    "侧面躯干前后倾角": ("max", "trunk_sagittal_lean_angle", "度"),
    "正面两胯收窄后宽度占比": ("max", lambda p: p.hip_turn_width_ratio * 100.0, "%"),
    "侧面两胯收窄后宽度占比": ("max", lambda p: p.hip_turn_width_ratio * 100.0, "%"),
    "支撑脚跟转到脚尖前方距离": ("gt", 0.0, "倍上身长"),
    "发力脚提跟高度增量": ("min", "punch_heel_lift_min", "倍上身长"),
    "侧身帧两脚跟前后距": ("min", "step_feet_together_ratio", "倍侧肩宽"),
    "脚步落稳滞后出拳峰值": ("max", "step_late_landing_max", "秒"),
    "后脚跟步前推距离": ("min", "step_follow_min_disp", "倍上身长"),
    "垫步后脚前推距离": ("min", "pad_step_min_disp", "倍上身长"),
    "跟步落稳后脚越前距离": ("max", "step_overtake_max", "倍上身长"),
    "垫步末端后脚越前距离": ("max", "pad_step_overtake_max", "倍上身长"),
    "出拳手肘夹角": ("min", "punch_elbow", "度"),
    "起动前肘在肩下距离": ("min", "-punch_elbow_raise", "倍上身长"),
    "侧面小臂与大臂投影比": ("hook_bend",),
    "腕相对肘前向偏移": ("hook_offset",),
    "正面小臂水平倾角": ("max", "hook_forearm_level_angle", "度"),
    "手腕越过两肩中点距离": ("max", "hook_over_center_ratio", "倍肩宽"),
    "垫步落稳后停顿": ("max", "pad_step_pause_max", "秒"),
    "脚尖高出支撑胯": ("max", "kick_height_hip_margin", "倍上身长"),
    "脚尖低于支撑膝": ("max", "kick_height_knee_margin", "倍上身长"),
    "落地前最小踝髋前伸距离": ("max", "kick_retract_max_x", "倍上身长"),
    "脚背伸直角": ("min", "foot_flexed_min_angle", "度"),
    "踢腿侧腕下伸距离": ("min", "arm_swing_drop", "倍上身长"),
    "踢腿侧肘伸展角": ("min", "arm_swing_min_angle", "度"),
}
_BLUEPRINT_OVERRIDES: dict[str, Mapping[str, float]] = {
    f"{seg}:{bp.phase}:{bp.role}:{bp.code}": bp.param_overrides
    for seg, bps in SEGMENT_CHECK_BLUEPRINTS.items()
    for bp in bps
    if bp.param_overrides
}


def _resolve_val(src: Any, params: FeedbackConfig) -> float:
    if isinstance(src, str):
        return (
            -float(getattr(params, src[1:])) if src.startswith("-") else float(getattr(params, src))
        )
    return float(src(params)) if callable(src) else float(src)


def _bound_limits(spec_def: tuple[Any, ...], params: FeedbackConfig) -> tuple[float, float | None]:
    kind = spec_def[0]
    if kind in {"max", "min", "gt"}:
        return _resolve_val(spec_def[1], params), None
    if kind == "range":
        return _resolve_val(spec_def[1], params), _resolve_val(spec_def[2], params)
    if kind == "sym_range":
        center, delta = spec_def[1], _resolve_val(spec_def[2], params)
        return center - delta, center + delta
    if kind == "hook_bend":
        return float(params.hook_bend_tight_ratio), float(params.hook_bend_straight_ratio)
    return 0.0, None


def _target_text(spec_def: tuple[Any, ...] | None, params: FeedbackConfig) -> str:
    if spec_def is None:
        return ""
    kind = spec_def[0]
    lo, hi = _bound_limits(spec_def, params)
    if kind == "hook_bend":
        return f"手腕在肘后 ≤ {_fmt_num(lo)}、在肘前 ≤ {_fmt_num(hi or 0.0)} 倍大臂"
    if kind == "hook_offset":
        return "< 0 在肘后，≥ 0 在肘前（决定适用上限）"
    unit = spec_def[-1]
    suf = _NO_SPACE.get(unit, f" {unit}" if unit else "")
    if kind in {"max", "min", "gt"}:
        op = {"max": "≤", "min": "≥", "gt": ">"}[kind]
        return f"{op} {_fmt_num(lo, g_fmt=unit in _NO_SPACE or spec_def[1] == 0.0)}{suf}"
    lo_s = _fmt_num(lo, g_fmt=unit in _NO_SPACE)
    hi_s = _fmt_num(hi or 0.0, g_fmt=unit in _NO_SPACE)
    return f"{lo_s}～{hi_s}{suf}"


def effective_rule_params(spec: RuleSpec, ctx: RuleContext) -> FeedbackConfig:
    """解析规则实际生效的运行时阈值（运行时 FeedbackConfig 叠加蓝图 param_overrides）。"""
    base = ctx.params if isinstance(ctx.params, FeedbackConfig) else FeedbackConfig()
    overrides = _BLUEPRINT_OVERRIDES.get(spec.code)
    return replace(base, **overrides) if overrides else base


def verdict_mode_name(agg: PhaseVerdict) -> str:
    """将 PhaseVerdict 聚合方式映射为 L4 消费的固定 verdictMode 字符串。"""
    for flag, label in (
        (agg.settled_tail is not None, "settled_tail"),
        (agg.per_instance, "per_instance"),
        (agg.absence, "absence"),
    ):
        if flag:
            return label
    return "frame_ratio"


def _metric_bad_mask(
    arr: np.ndarray, bound: tuple[Any, ...] | None, env: _EvalEnv
) -> np.ndarray | None:
    if bound is None:
        return None
    kind = bound[0]
    lo, hi = _bound_limits(bound, env.params)
    if kind == "max":
        return arr > lo
    if kind == "min":
        return arr < lo
    if kind == "gt":
        return arr <= lo
    if kind in {"range", "sym_range"}:
        assert hi is not None
        return (arr < lo) | (arr > hi)
    if kind == "hook_bend":
        assert hi is not None
        off = env.details.get("腕相对肘前向偏移")
        return (
            arr > hi
            if off is None
            else np.where(np.asarray(off[0], float) < 0.0, arr > lo, arr > hi)
        )
    return np.zeros(len(arr), dtype=bool)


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


def _rep_metric_values(
    env: _EvalEnv, rep_mask: np.ndarray, rep_passed: bool
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    active_idx: list[int] = []
    for name, (raw_vals, unit) in env.details.items():
        arr = np.asarray(raw_vals, dtype=float)
        fin = rep_mask & np.isfinite(arr)
        if not fin.any():
            continue
        bound = _METRIC_SPECS.get(name)
        is_offset = bound is not None and bound[0] == "hook_offset"
        if env.is_peak_reach:
            pick = (fin & ~env.bad) if (rep_passed and (fin & ~env.bad).any()) else fin
            fn = np.min if (bound and bound[0] == "max") else np.max
            val = float(fn(arr[pick]))
        else:
            val = float(np.median(arr[fin]))
        if rep_passed or is_offset:
            exc = False
        elif (m_bad := _metric_bad_mask(arr, bound, env)) is None:
            exc = True
        elif env.is_peak_reach:
            exc = True if len(env.details) == 1 else bool(m_bad[fin].all())
        elif env.agg.per_instance:
            exc = bool(m_bad[fin].any())
        else:
            exc = float(m_bad[fin].mean()) >= env.agg.trigger_ratio
        if not is_offset:
            active_idx.append(len(items))
        item = {"name": name, "unit": unit, "value": val}
        items.append({**item, "targetText": _target_text(bound, env.params), "exceeded": exc})
    if not rep_passed and active_idx and not any(items[i]["exceeded"] for i in active_idx):
        for i in active_idx:
            items[i]["exceeded"] = True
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
        rep_num = seq_idx + 1 if rep_id is None else int(rep_id)
        t0, t1 = float(win_times[int(pos[0])]), float(win_times[int(pos[-1])])
        entries.append(
            {
                "repetition": rep_num,
                "passed": bool(rep_passed),
                "startTime": t0,
                "endTime": t1,
                "values": rep_values,
            }
        )
    return entries, by_metric


def _verdict_for_metric(
    env: _EvalEnv,
    arr: np.ndarray,
    obs_mask: np.ndarray,
    bound: tuple[Any, ...] | None,
    issue: bool,
    rep_records: list[tuple[bool, float, bool]],
) -> tuple[float, str, bool]:
    kind = bound[0] if bound is not None else ""
    if kind == "hook_offset":
        return float(np.median(arr[obs_mask])), "实测中位", False
    if env.is_peak_reach and rep_records:
        is_max = kind == "max"
        failing = [r for r in rep_records if not r[0]] if issue else []
        failed_m = [r for r in failing if r[2]]
        pool = failed_m or failing or rep_records
        val = max(r[1] for r in pool) if is_max else min(r[1] for r in pool)
        if is_max:
            lbl = "最低收窄至"
        elif issue:
            lbl = "最高仅"
        else:
            lbl = "最高达" if len(rep_records) == 1 else "各次最高至少"
        return val, lbl, bool(issue and failed_m)
    if env.agg.per_instance and rep_records:
        pool = ([r for r in rep_records if not r[0]] if issue else rep_records) or rep_records
        val = min(r[1] for r in pool) if kind in {"min", "gt"} else max(r[1] for r in pool)
        lbl = "实测"
        if len(rep_records) > 1:
            lbl = "超标轮次" if issue else "最差轮次"
        return val, lbl, bool(issue)
    val = float(np.median(arr[obs_mask]))
    if not issue:
        return val, "实测中位", False
    m_bad = _metric_bad_mask(arr, bound, env)
    return (
        val,
        "实测中位",
        (float(m_bad[obs_mask].mean()) >= env.agg.trigger_ratio if m_bad is not None else True),
    )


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
    rep_entries: list[dict[str, Any]] = []
    rep_by_metric: dict[str, list[tuple[bool, float, bool]]] = {name: [] for name in details}
    if not unable:
        rep_entries, rep_by_metric = _compute_instance_entries(
            env, resolve_window_times(indices, ctx), groups
        )

    summaries: list[dict[str, Any]] = []
    active_idx: list[int] = []
    raw_masks: list[tuple[np.ndarray, tuple[Any, ...] | None]] = []
    for name, (raw_vals, unit) in details.items():
        arr = np.asarray(raw_vals, dtype=float)
        obs_mask = eval_mask & np.isfinite(arr)
        if not obs_mask.any():
            continue
        obs, bound = arr[obs_mask], _METRIC_SPECS.get(name)
        rep_ok = rep_pos is not None and bool(valid[rep_pos]) and np.isfinite(arr[rep_pos])
        rep_val = float(arr[rep_pos]) if rep_ok else None
        if unable:
            v_val, v_lbl, exc = None, "", None
        else:
            v_val, v_lbl, exc = _verdict_for_metric(
                env, arr, obs_mask, bound, issue, rep_by_metric.get(name, [])
            )
            if bound is None or bound[0] != "hook_offset":
                active_idx.append(len(summaries))
        raw_masks.append((obs_mask, bound))
        stats = {
            "name": name,
            "unit": unit,
            "median": float(np.median(obs)),
            "min": float(obs.min()),
            "max": float(obs.max()),
        }
        verdict_fields = {
            "targetText": _target_text(bound, env.params),
            "representativeValue": rep_val,
            "verdictValue": v_val,
            "verdictLabel": v_lbl,
            "exceeded": exc,
        }
        summaries.append({**stats, **verdict_fields})

    need_exc_fb = not unable and issue and active_idx
    if need_exc_fb and not any(summaries[i]["exceeded"] for i in active_idx):
        for i in active_idx:
            arr = np.asarray(details[summaries[i]["name"]][0], dtype=float)
            obs_mask, bound = raw_masks[i]
            m_bad = _metric_bad_mask(arr, bound, env)
            summaries[i]["exceeded"] = bool(m_bad[obs_mask].any()) if m_bad is not None else True

    emit_instances = not unable and (agg.per_instance or env.is_peak_reach or len(groups) > 1)
    return tuple(summaries), tuple(rep_entries) if emit_instances else ()


def _entry_val(entry: Mapping[str, Any]) -> Any:
    val = entry.get("verdictValue")
    return val if val is not None else entry.get("median")


def _fallback_reason(status: str, is_issue: bool, fusion: Mapping[str, Any] | None = None) -> str:
    if fusion and fusion.get("method") == "weighted_support":
        return "正侧加权融合判定违规" if is_issue else "正侧加权融合判定通过"
    if status in {"violation", "pass"}:
        return "已检出违规" if is_issue else "已检查未发现违规"
    return "发现疑似动作问题" if is_issue else "已检查未发现异常"


def _format_view_parts(measured: Sequence[Mapping[str, Any]], name: str, unit: str) -> str:
    raw_items: list[tuple[str, float]] = []
    for m in measured:
        view_label = VIEW_LABELS.get(str(m.get("view") or ""), str(m.get("view") or ""))
        entry = next((v for v in m.get("values", ()) if v.get("name") == name), None)
        if entry is not None and (raw_v := _entry_val(entry)) is not None:
            raw_items.append((view_label, float(raw_v)))
    if not raw_items:
        return ""
    if unit and unit not in _NO_SPACE and len(raw_items) > 1:
        return "、".join(f"{lbl} {_clean_zero(v):.2f}" for lbl, v in raw_items) + f" {unit}"
    return "、".join(f"{lbl} {format_metric_value(v, unit)}" for lbl, v in raw_items)


def _hook_bend_reason(
    primary: Mapping[str, Any], offset: Mapping[str, Any], *, is_issue: bool
) -> str:
    val_txt = format_metric_value(_entry_val(primary), str(primary.get("unit") or ""))
    label = str(primary.get("verdictLabel") or "实测中位")
    off, target = _entry_val(offset), str(primary.get("targetText") or "")
    pos_note = ""
    if off is not None and "、" in target:
        p0, p1 = target.split("、", 1)
        pos_note = (
            f"手腕在肘后，要求 {p0.removeprefix('手腕在肘后').strip()} 倍大臂"
            if float(off) < 0.0
            else f"手腕在肘前，要求 {p1.removeprefix('在肘前').strip()}"
        )
    elif target:
        pos_note = f"要求 {target}"
    suffix = f"（{pos_note}）" if pos_note else ""
    return f"{primary['name']}{label} {val_txt}{'' if is_issue else '，符合要求'}{suffix}"


def _pick_worst_rep(
    rep_pairs: Sequence[tuple[int, float]], bound: tuple[Any, ...] | None, params: FeedbackConfig
) -> tuple[int, float]:
    kind = bound[0] if bound is not None else ""
    if kind in {"min", "gt"}:
        return min(rep_pairs, key=lambda item: item[1])
    if kind in {"range", "sym_range"}:
        lo, hi = _bound_limits(bound, params)
        mid = 0.5 * (lo + (hi if hi is not None else lo))
        return max(rep_pairs, key=lambda item: abs(item[1] - mid))
    return max(rep_pairs, key=lambda item: item[1])


def _format_failed_instances(
    values: Sequence[Mapping[str, Any]],
    instances: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, Any]],
    verdict_mode: str,
) -> str:
    val_meta = {v.get("name"): v for v in values if v.get("name")}
    exceeded_names = [v["name"] for v in values if v.get("exceeded") is True] or [
        v["name"]
        for v in failed[0].get("values", ())
        if v.get("exceeded") is True and v.get("name")
    ]
    if not exceeded_names:
        return "；".join(
            f"{v['name']}未在同一帧同时达标（要求 {v['targetText']}）"
            for v in values
            if v.get("targetText")
        )
    parts: list[str] = []
    defaults = FeedbackConfig()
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
        worst_rep, worst_val = _pick_worst_rep(rep_pairs, _METRIC_SPECS.get(name), defaults)
        val_txt = format_metric_value(worst_val, unit)
        req = f"（要求 {target}）" if target else ""
        if len(instances) == 1:
            parts.append(f"{name}{label} {val_txt}{req}")
        elif len(rep_pairs) == 1:
            parts.append(f"第 {worst_rep} 次{name}{label} {val_txt}{req}")
        else:
            reps = "、".join(str(r) for r, _ in rep_pairs)
            tail = f"，要求 {target}" if target else ""
            parts.append(
                f"第 {reps} 次未达标（最差第 {worst_rep} 次{name}{label} {val_txt}{tail}）"
            )
    return "；".join(parts)


def _single_metric_line(v: Mapping[str, Any], *, with_target: bool = True) -> str:
    val_txt = format_metric_value(_entry_val(v), str(v.get("unit") or ""))
    base = f"{v['name']}{str(v.get('verdictLabel') or '实测中位')} {val_txt}"
    target = str(v.get("targetText") or "")
    return f"{base}（要求 {target}）" if with_target and target else base


def _format_single_view(
    values: Sequence[Mapping[str, Any]],
    instances: Sequence[Mapping[str, Any]],
    verdict_mode: str,
    *,
    is_issue: bool,
) -> str:
    by_name = {v.get("name"): v for v in values}
    if len(values) == 2 and {"侧面小臂与大臂投影比", "腕相对肘前向偏移"} <= set(by_name):
        return _hook_bend_reason(
            by_name["侧面小臂与大臂投影比"], by_name["腕相对肘前向偏移"], is_issue=is_issue
        )
    if is_issue:
        failed = [inst for inst in instances if not inst.get("passed", True)]
        if failed:
            return _format_failed_instances(values, instances, failed, verdict_mode)
        exceeded = [v for v in values if v.get("exceeded") is True] or [
            v for v in values if v.get("verdictValue") is not None
        ]
        return "；".join(_single_metric_line(v, with_target=True) for v in exceeded)
    active = [v for v in values if v.get("name") != "腕相对肘前向偏移"] or list(values)
    items = [_single_metric_line(v, with_target=False) for v in active]
    targets = list(dict.fromkeys(str(v["targetText"]) for v in active if v.get("targetText")))
    joined = (
        f"各次均达标（{'、'.join(items)}）"
        if len(instances) > 1
        else f"{'、'.join(items)}，符合要求"
    )
    return f"{joined}（要求 {'；'.join(targets)}）" if targets else joined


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
        view_parts = _format_view_parts(measured, name, unit)
        if is_issue and target.startswith("≤ "):
            return f"{name}超出 {target[2:]}（{view_parts}）"
        req = f"；要求 {target}" if target else ""
        return f"{name}{'未达标' if is_issue else '符合要求'}（{view_parts}{req}）"

    only = measured[0]
    text = _format_single_view(
        only["values"],
        only.get("instances") or (),
        str(only.get("verdictMode") or "frame_ratio"),
        is_issue=is_issue,
    )
    return text or _fallback_reason(status, is_issue)
