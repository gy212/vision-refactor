# -*- coding: utf-8 -*-
"""规则指标目标红线规格、有效参数解析与超标判定原语。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
from typing import Any

import numpy as np

from core.evaluation.rules.feedback_config import FeedbackConfig
from core.evaluation.rules.segment_blueprints import SEGMENT_CHECK_BLUEPRINTS
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleSpec

NO_SPACE_UNITS: dict[str, str] = {"度": "°", "%": "%"}
_ELBOW_BELOW_METRICS = frozenset({"肘在肩下距离", "起动前肘在肩下距离"})
_TWO_DECIMAL_METRICS = frozenset({"正面与侧面肩宽比"})

METRIC_SPECS: dict[str, tuple[Any, ...]] = {
    "前手肘角": ("range", "stance_elbow_min", "stance_elbow_max", "度"),
    "前手腕低于肩距离": ("max", 0.0, "倍上身长"),
    "后手肘离上身中段距离": ("max", "stance_rear_guard_max", "倍上身长"),
    "左膝角": ("max", "stance_knee_max", "度"),
    "右膝角": ("max", "stance_knee_max", "度"),
    "两脚站距与肩宽比": ("range", "stance_width_min", "stance_width_max", "倍肩宽"),
    "后脚尖领先后脚跟距离": ("min", 0.0, "倍上身长"),
    "正面与侧面肩宽比": ("max", "stance_torso_frontal_ratio", "倍"),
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

BLUEPRINT_PARAM_BINDINGS: dict[str, Mapping[str, str]] = {
    f"{seg}:{bp.phase}:{bp.role}:{bp.code}": {
        target: source for target, source in bp.param_bindings.items() if target != source
    }
    for seg, bps in SEGMENT_CHECK_BLUEPRINTS.items()
    for bp in bps
    if any(target != source for target, source in bp.param_bindings.items())
}


def clean_zero(value: float) -> float:
    """消除浮点负零及极小数值误差。"""
    return 0.0 if abs(value) < 1e-9 else float(value)


def format_num(value: float, *, g_fmt: bool = False, decimals: int | None = None) -> str:
    """格式化阈值数字文本。"""
    val = clean_zero(value)
    if g_fmt:
        return f"{val:g}"
    if decimals is not None:
        return f"{val:.{decimals}f}"
    return f"{val:.2f}" if abs(val - round(val, 2)) < 1e-6 else f"{val:.3f}".rstrip("0").rstrip(".")


def format_metric_value(value: float | None, unit: str) -> str:
    """按指标单位格式化数值：角度与百分比保留 1 位小数，比例与时长保留 2 位小数。"""
    if value is None or not math.isfinite(float(value)):
        return "不可用"
    val = clean_zero(float(value))
    if unit in NO_SPACE_UNITS:
        return f"{val:.1f}{NO_SPACE_UNITS[unit]}"
    return f"{val:.2f} {unit}" if unit else f"{val:.2f}"


def _resolve_val(src: Any, params: FeedbackConfig) -> float:
    if isinstance(src, str):
        return (
            -float(getattr(params, src[1:])) if src.startswith("-") else float(getattr(params, src))
        )
    return float(src(params)) if callable(src) else float(src)


def bound_limits(spec_def: tuple[Any, ...], params: FeedbackConfig) -> tuple[float, float | None]:
    """解析一条指标规格对应的生效数值上下限。"""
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


def metric_bound_kind(name: str) -> str:
    """返回指标边界类型（如 ``max`` / ``min`` / ``range`` / ``hook_bend``）。"""
    spec_def = METRIC_SPECS.get(name)
    return str(spec_def[0]) if spec_def is not None else ""


def _elbow_below_target_text(min_below: float) -> str:
    val = clean_zero(min_below)
    if val > 1e-9:
        return f"≥ {format_num(val)} 倍上身长"
    if abs(val) <= 1e-9:
        return "≥ 0 倍上身长，不高于肩"
    return f"肘至多高于肩 {format_num(-val)} 倍上身长"


def metric_target_text(
    name: str, params: FeedbackConfig, *, wrist_offset: float | None = None
) -> str:
    """生成指标目标红线文本；提供 ``wrist_offset`` 时返回摆拳该次适用侧的单一红线。"""
    spec_def = METRIC_SPECS.get(name)
    if spec_def is None:
        return ""
    kind = spec_def[0]
    lo, hi = bound_limits(spec_def, params)
    if name in _ELBOW_BELOW_METRICS:
        return _elbow_below_target_text(lo)
    if kind == "hook_bend":
        if wrist_offset is not None:
            if wrist_offset < 0.0:
                return f"手腕在肘后 ≤ {format_num(lo)} 倍大臂"
            return f"手腕在肘前 ≤ {format_num(hi or 0.0)} 倍大臂"
        return f"手腕在肘后 ≤ {format_num(lo)}、在肘前 ≤ {format_num(hi or 0.0)} 倍大臂"
    if kind == "hook_offset":
        return "< 0 在肘后，≥ 0 在肘前（决定适用上限）"
    unit = spec_def[-1]
    suf = NO_SPACE_UNITS.get(unit, f" {unit}" if unit else "")
    fixed_dec = 2 if name in _TWO_DECIMAL_METRICS else None
    if kind in {"max", "min", "gt"}:
        op = {"max": "≤", "min": "≥", "gt": ">"}[kind]
        num_s = format_num(
            lo,
            g_fmt=unit in NO_SPACE_UNITS or spec_def[1] == 0.0,
            decimals=fixed_dec,
        )
        return f"{op} {num_s}{suf}"
    lo_s = format_num(lo, g_fmt=unit in NO_SPACE_UNITS, decimals=fixed_dec)
    hi_s = format_num(hi or 0.0, g_fmt=unit in NO_SPACE_UNITS, decimals=fixed_dec)
    return f"{lo_s}～{hi_s}{suf}"


def hook_bend_side_limit(
    off_val: float | None, target: str, params: FeedbackConfig
) -> tuple[str, str]:
    """根据腕肘相对偏移解析摆拳弯臂的侧别说明与对应上限。"""
    if off_val is None:
        return "", target
    side_txt = "手腕在肘后" if off_val < 0.0 else "手腕在肘前"
    if "、" in target:
        p0, p1 = target.split("、", 1)
        if off_val < 0.0:
            limit = p0.removeprefix("手腕在肘后").strip()
            return side_txt, limit if limit.endswith("倍大臂") else f"{limit} 倍大臂"
        return side_txt, p1.removeprefix("在肘前").strip()
    if target.startswith(side_txt):
        return side_txt, target.removeprefix(side_txt).strip()
    single = metric_target_text("侧面小臂与大臂投影比", params, wrist_offset=off_val)
    return side_txt, single.removeprefix(side_txt).strip()


def effective_rule_params(spec: RuleSpec, ctx: RuleContext) -> FeedbackConfig:
    """解析规则实际生效的运行时阈值（运行时 FeedbackConfig 叠加蓝图动态 param_bindings）。"""
    base = ctx.params if isinstance(ctx.params, FeedbackConfig) else FeedbackConfig()
    bindings = BLUEPRINT_PARAM_BINDINGS.get(spec.code)
    if not bindings:
        return base
    remapped = {target: getattr(base, source) for target, source in bindings.items()}
    return replace(base, **remapped)


def verdict_mode_name(agg: PhaseVerdict, strategy: str = "") -> str:
    """将 PhaseVerdict 与策略名映射为 L4 消费的固定 verdictMode 字符串。"""
    if strategy == "elbow_extension_at_peak":
        return "peak_reach"
    for flag, label in (
        (agg.settled_tail is not None, "settled_tail"),
        (agg.per_instance, "per_instance"),
        (agg.absence, "absence"),
    ):
        if flag:
            return label
    return "frame_ratio"


def metric_bad_mask(
    name: str,
    arr: np.ndarray,
    params: FeedbackConfig,
    details: Mapping[str, tuple[np.ndarray, str]] | None = None,
) -> np.ndarray | None:
    """计算单个指标序列的逐帧超标掩码；未知指标返回 None。"""
    bound = METRIC_SPECS.get(name)
    if bound is None:
        return None
    kind = bound[0]
    lo, hi = bound_limits(bound, params)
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
        off = details.get("腕相对肘前向偏移") if details else None
        return (
            arr > hi
            if off is None
            else np.where(np.asarray(off[0], float) < 0.0, arr > lo, arr > hi)
        )
    return np.zeros(len(arr), dtype=bool)


def value_exceeds_bound(
    name: str, value: float, params: FeedbackConfig, *, wrist_offset: float | None = None
) -> bool:
    """判断标量实测值是否超出对应指标红线；无界限或辅助偏移指标返回 False。"""
    spec_def = METRIC_SPECS.get(name)
    if spec_def is None or spec_def[0] == "hook_offset":
        return False
    kind = spec_def[0]
    lo, hi = bound_limits(spec_def, params)
    if kind == "max":
        return value > lo
    if kind == "min":
        return value < lo
    if kind == "gt":
        return value <= lo
    if kind in {"range", "sym_range"}:
        return value < lo or (hi is not None and value > hi)
    if kind == "hook_bend":
        limit = lo if (wrist_offset is not None and wrist_offset < 0.0) else (hi or lo)
        return value > limit
    return False


def violating_subset_summary(
    name: str,
    arr: np.ndarray,
    mask: np.ndarray,
    bad_mask: np.ndarray,
    params: FeedbackConfig,
    *,
    wrist_offset: float | None = None,
) -> tuple[float, str]:
    """当违规帧不足半数或全窗中位仍落入达标区时，返回超标帧中位数与 ``超标帧中位``。"""
    whole_val = float(np.median(arr[mask]))
    viol_mask = mask & bad_mask
    if not viol_mask.any():
        return whole_val, "实测中位"
    if int(viol_mask.sum()) * 2 < int(mask.sum()) or not value_exceeds_bound(
        name, whole_val, params, wrist_offset=wrist_offset
    ):
        return float(np.median(arr[viol_mask])), "超标帧中位"
    return whole_val, "实测中位"


def hook_offset_summary(
    arr: np.ndarray,
    mask: np.ndarray,
    bad: np.ndarray,
    details: Mapping[str, tuple[np.ndarray, str]],
    params: FeedbackConfig,
    issue: bool,
) -> tuple[float, str]:
    """计算摆拳腕肘前向偏移中位：违规时优先与超标帧或小臂比超标子集对齐腕侧。"""
    whole_off = float(np.median(arr[mask]))
    if not issue:
        return whole_off, "实测中位"
    viol_mask = mask & bad
    if not viol_mask.any():
        return whole_off, "实测中位"
    viol_off = float(np.median(arr[viol_mask]))
    switched = (int(viol_mask.sum()) * 2 < int(mask.sum())) or (
        (whole_off < 0.0) != (viol_off < 0.0)
    )
    if not switched and (primary := details.get("侧面小臂与大臂投影比")) is not None:
        p_arr = np.asarray(primary[0], dtype=float)
        p_mask = mask & np.isfinite(p_arr)
        p_bad = metric_bad_mask("侧面小臂与大臂投影比", p_arr, params, details)
        if p_mask.any() and p_bad is not None:
            _, p_lbl = violating_subset_summary(
                "侧面小臂与大臂投影比", p_arr, p_mask, p_bad, params, wrist_offset=whole_off
            )
            switched = p_lbl == "超标帧中位"
    return (viol_off, "超标帧中位") if switched else (whole_off, "实测中位")


def resolved_hook_offset(
    details: Mapping[str, tuple[np.ndarray, str]],
    bad: np.ndarray,
    mask: np.ndarray,
    params: FeedbackConfig,
    issue: bool,
) -> tuple[float | None, str]:
    """从明细字典提取指定掩码内的腕肘前向偏移及标签。"""
    off_entry = details.get("腕相对肘前向偏移")
    if off_entry is None:
        return None, "实测中位"
    off_arr = np.asarray(off_entry[0], dtype=float)
    off_mask = mask & np.isfinite(off_arr)
    if not off_mask.any():
        return None, "实测中位"
    return hook_offset_summary(off_arr, off_mask, bad, details, params, issue)


def frame_ratio_summary(
    name: str,
    kind: str,
    arr: np.ndarray,
    mask: np.ndarray,
    m_bad: np.ndarray,
    params: FeedbackConfig,
    *,
    hook_off: tuple[float | None, str],
) -> tuple[float, str]:
    """计算帧比例/尾窗指标的判定值与标签（同步摆拳腕侧切换）。"""
    if kind == "hook_bend" and hook_off[1] == "超标帧中位" and (mask & m_bad).any():
        return float(np.median(arr[mask & m_bad])), "超标帧中位"
    w_off = hook_off[0] if kind == "hook_bend" else None
    return violating_subset_summary(name, arr, mask, m_bad, params, wrist_offset=w_off)


def verdict_for_peak_reach(
    kind: str,
    issue: bool,
    rep_records: list[tuple[bool, float, bool]],
    *,
    has_unmeasured: bool = False,
) -> tuple[float, str, bool]:
    """计算缺省/峰值可达类规则在各轮次汇总后的核心判定值、标签与超标标记。"""
    is_max = kind == "max"
    if issue:
        failing = [r for r in rep_records if not r[0]]
        failed_m = [r for r in failing if r[2]]
        pool = failed_m or failing or rep_records
        val = max(r[1] for r in pool) if is_max else min(r[1] for r in pool)
        if not failed_m:
            lbl = "峰值"
        else:
            lbl = "最低收窄至" if is_max else "最高仅"
        return val, lbl, bool(failed_m)
    passing = [r for r in rep_records if r[0]]
    if passing and len(passing) < len(rep_records):
        val = min(r[1] for r in passing) if is_max else max(r[1] for r in passing)
        return val, "峰值", False
    val = max(r[1] for r in rep_records) if is_max else min(r[1] for r in rep_records)
    if is_max:
        lbl = "最低收窄至"
    elif has_unmeasured:
        lbl = "实测最高达" if len(rep_records) == 1 else "实测最高至少"
    else:
        lbl = "最高达" if len(rep_records) == 1 else "各次最高至少"
    return val, lbl, False


def peak_violating_fallback(
    kind: str,
    arr: np.ndarray,
    obs_mask: np.ndarray,
    bad: np.ndarray,
    m_bad: np.ndarray | None = None,
) -> tuple[float, str, bool]:
    """从违规子集计算峰值可达类规则的保底极值、标签与超标标记，防止违规却输出达标峰值。"""
    is_max = kind == "max"
    viol_mask = obs_mask & bad
    if not viol_mask.any() and m_bad is not None:
        viol_mask = obs_mask & m_bad
    if viol_mask.any():
        val = float(np.min(arr[viol_mask]) if is_max else np.max(arr[viol_mask]))
        return val, "最低收窄至" if is_max else "最高仅", True
    val = float(np.min(arr[obs_mask]) if is_max else np.max(arr[obs_mask]))
    return val, "峰值", False


def ungrouped_peak_verdict(
    kind: str,
    arr: np.ndarray,
    obs_mask: np.ndarray,
    bad: np.ndarray,
    indices: np.ndarray | None,
    *,
    issue: bool,
    split_contiguous: bool,
) -> tuple[float, str, bool]:
    """计算无显式动作次分组时峰值可达类规则的判定值、标签与超标标记。"""
    is_max = kind == "max"
    if not issue:
        val = float(np.min(arr[obs_mask]) if is_max else np.max(arr[obs_mask]))
        return val, "峰值", False
    if split_contiguous and indices is not None and len(indices) == len(arr):
        boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
        failing_peaks: list[float] = []
        for run in np.split(np.arange(len(indices)), boundaries):
            run_mask = np.zeros(len(indices), dtype=bool)
            run_mask[run] = True
            run_obs = obs_mask & run_mask
            if run_obs.any() and bool(bad[run_obs].all()):
                failing_peaks.append(
                    float(np.min(arr[run_obs]) if is_max else np.max(arr[run_obs]))
                )
        if failing_peaks:
            val = max(failing_peaks) if is_max else min(failing_peaks)
            return val, "最低收窄至" if is_max else "最高仅", True
    return peak_violating_fallback(kind, arr, obs_mask, bad)


def compute_metric_verdict(
    name: str,
    arr: np.ndarray,
    obs_mask: np.ndarray,
    bad: np.ndarray,
    details: Mapping[str, tuple[np.ndarray, str]],
    params: FeedbackConfig,
    agg: PhaseVerdict,
    *,
    is_peak_reach: bool,
    issue: bool,
    rep_records: list[tuple[bool, float, bool]],
    indices: np.ndarray | None = None,
    ungrouped_contiguous_peak: bool = False,
    has_unmeasured: bool = False,
) -> tuple[float, str, bool]:
    """按指标规格与规则聚合口径计算单指标的核心判定值、标签及超标状态。"""
    kind = metric_bound_kind(name)
    if kind == "hook_offset":
        val, lbl = hook_offset_summary(arr, obs_mask, bad, details, params, issue)
        return val, lbl, False
    if is_peak_reach and ungrouped_contiguous_peak:
        return ungrouped_peak_verdict(
            kind, arr, obs_mask, bad, indices, issue=issue, split_contiguous=True
        )
    if is_peak_reach and rep_records:
        return verdict_for_peak_reach(kind, issue, rep_records, has_unmeasured=has_unmeasured)
    if is_peak_reach:
        return ungrouped_peak_verdict(
            kind, arr, obs_mask, bad, indices, issue=issue, split_contiguous=False
        )
    if agg.per_instance and rep_records:
        pool = ([r for r in rep_records if not r[0]] if issue else rep_records) or rep_records
        val = min(r[1] for r in pool) if kind in {"min", "gt"} else max(r[1] for r in pool)
        if len(rep_records) == 1:
            lbl = "实测"
        else:
            lbl = "超标轮次" if issue else "最差轮次"
        return val, lbl, bool(issue)
    if not issue:
        return float(np.median(arr[obs_mask])), "实测中位", False
    m_bad = metric_bad_mask(name, arr, params, details)
    exc = float(m_bad[obs_mask].mean()) >= agg.trigger_ratio if m_bad is not None else True
    if exc and m_bad is not None:
        hook_off = (
            resolved_hook_offset(details, bad, obs_mask, params, True)
            if kind == "hook_bend"
            else (None, "")
        )
        val, lbl = frame_ratio_summary(name, kind, arr, obs_mask, m_bad, params, hook_off=hook_off)
        return val, lbl, True
    return float(np.median(arr[obs_mask])), "实测中位", exc


def pick_worst_rep(
    rep_pairs: Sequence[tuple[int, float]], name: str, params: FeedbackConfig
) -> tuple[int, float]:
    """按指标方向从超标轮次选出最差一次 ``(repetition, value)``。"""
    bound = METRIC_SPECS.get(name)
    kind = bound[0] if bound is not None else ""
    if kind in {"min", "gt"}:
        return min(rep_pairs, key=lambda item: item[1])
    if kind in {"range", "sym_range"} and bound is not None:
        lo, hi = bound_limits(bound, params)
        mid = 0.5 * (lo + (hi if hi is not None else lo))
        return max(rep_pairs, key=lambda item: abs(item[1] - mid))
    return max(rep_pairs, key=lambda item: item[1])
