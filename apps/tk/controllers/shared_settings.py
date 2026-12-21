# -*- coding: utf-8 -*-
"""练考共享设置的单一事实来源（无 ``tkinter`` 依赖）：字段规格、解析校验、无损格式化与严格单次提交原语。"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import Any

from core import foundation as fd
from core.evaluation import DEFAULT_EXAM_DEDUCTION
from core.workflows import ExamSessionConfig

RoiNorm = tuple[float, float, float, float]
ROI_AXIS_LABELS: tuple[str, ...] = ("x0", "y0", "x1", "y1")
DEFAULT_RULE_DEDUCTION: float = float(DEFAULT_EXAM_DEDUCTION)
_ROI_RANGE_PROBLEM = "须满足 0≤x0<x1≤1 且 0≤y0<y1≤1"


@dataclass(frozen=True)
class TimingFieldSpec:
    """单个高级节拍参数的元信息（偏好键、中文名称与合理边界）。"""

    attr: str
    pref_key: fd.PrefKey[float]
    label: str
    default: float
    min_value: float
    max_value: float


TIMING_FIELD_SPECS: tuple[TimingFieldSpec, ...] = (
    TimingFieldSpec(
        "post_call_guard_s", fd.EXAM_POST_CALL_GUARD_S, "叫号保护时长（秒）", 1.5, 0.0, 60.0
    ),
    TimingFieldSpec(
        "inter_student_gap_s", fd.EXAM_INTER_STUDENT_GAP_S, "考生间隔时长（秒）", 2.0, 0.0, 60.0
    ),
    TimingFieldSpec("enter_stable_s", fd.EXAM_ENTER_STABLE_S, "进框稳定时长（秒）", 0.8, 0.0, 30.0),
    TimingFieldSpec("empty_hold_s", fd.EXAM_EMPTY_HOLD_S, "离场空框判定（秒）", 2.0, 0.0, 30.0),
    TimingFieldSpec("min_record_s", fd.EXAM_MIN_RECORD_S, "最短录制时长（秒）", 3.0, 0.0, 300.0),
)


@dataclass(frozen=True)
class AdvancedSettingsDraft:
    """经全量校验待单次原子落盘的高级参数载荷（节拍 + 站位 ROI + 可选旋转角）。"""

    timing: ExamSessionConfig
    roi: RoiNorm
    rotate: int | None = None


@dataclass(frozen=True)
class SharedRulesDraft:
    """经校验待单次原子落盘的共享规则开关与考试扣分配置。"""

    disabled_checks: tuple[str, ...]
    default_deduction: float
    rule_deductions: dict[str, float]


def _is_bool_like(raw: object) -> bool:
    return isinstance(raw, bool) or type(raw).__name__ == "bool_"


def _parse_finite(raw: object, *, field_name: str, allow_blank: bool) -> float | None:
    if isinstance(raw, str):
        raw = raw.strip()
    if raw is None or (isinstance(raw, str) and not raw):
        if allow_blank:
            return None
        raise ValueError(f"{field_name}不能为空，请输入大于或等于 0 的数字")
    if _is_bool_like(raw):
        raise ValueError(f"{field_name}必须是大于或等于 0 的数字")
    if isinstance(raw, (bytes, bytearray)) or (isinstance(raw, str) and "_" in raw):
        raise ValueError(f"{field_name}格式无效，请输入大于或等于 0 的数字")
    try:
        numeric = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name}格式无效，请输入大于或等于 0 的数字") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name}必须大于或等于 0")
    return 0.0 if numeric == 0.0 else numeric


def parse_finite_float(raw: object) -> float | None:
    """解析有限浮点数；拒绝布尔值、空白、含下划线文本、非有限值，并将 ``-0.0`` 归零。"""
    try:
        return _parse_finite(raw, field_name="数值", allow_blank=False)
    except ValueError:
        return None


def parse_nonneg_finite_float(
    raw: object,
    *,
    allow_blank: bool = False,
    field_name: str = "数值",
    max_val: float | None = None,
) -> float | None:
    """将用户输入或配置值解析为非负有限浮点数；支持可选上界 ``max_val`` 与留空放行。"""
    value = _parse_finite(raw, field_name=field_name, allow_blank=allow_blank)
    if value is None:
        return None
    if value < 0.0:
        raise ValueError(f"{field_name}必须大于或等于 0")
    if max_val is not None and value > max_val:
        raise ValueError(f"{field_name}必须在 0～{max_val:g} 之间")
    return value


def parse_bounded_float(
    raw: object, *, field_name: str, min_val: float = 0.0, max_val: float = 100.0
) -> float:
    """将用户输入解析为闭区间 ``[min_val, max_val]`` 内的有限浮点数。"""
    parsed = parse_nonneg_finite_float(raw, field_name=field_name, max_val=max_val)
    assert parsed is not None
    if parsed < min_val:
        raise ValueError(f"{field_name}必须在 {min_val:g}～{max_val:g} 之间")
    return parsed


def roi_problem(roi: Sequence[float]) -> str | None:
    """校验 4 个有限浮点满足 ``0≤x0<x1≤1`` 且 ``0≤y0<y1≤1``；非法返回提示文案。"""
    if isinstance(roi, (str, bytes)) or len(roi) != 4:
        return _ROI_RANGE_PROBLEM
    parsed = [parse_finite_float(v) for v in roi]
    if any(v is None for v in parsed):
        return _ROI_RANGE_PROBLEM
    x0, y0, x1, y1 = (float(v) for v in parsed if v is not None)
    return None if (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0) else _ROI_RANGE_PROBLEM


def validate_roi_tuple(raw: Sequence[object]) -> RoiNorm:
    """校验归一化 ROI 四元组 ``(x0, y0, x1, y1)`` 并给出清晰中文错误。"""
    if isinstance(raw, (str, bytes)) or len(raw) != 4:
        raise ValueError("站位 ROI 必须包含 x0、y0、x1、y1 四个坐标")
    coords = tuple(
        parse_bounded_float(v, field_name=f"ROI {lab}", min_val=0.0, max_val=1.0)
        for v, lab in zip(raw, ROI_AXIS_LABELS)
    )
    if problem := roi_problem(coords):
        raise ValueError(f"站位 ROI 无效：{problem}")
    return (coords[0], coords[1], coords[2], coords[3])


def validate_roi_rotate(rotate: object) -> int | None:
    """校验可选 ROI 旋转角度：``None`` 透传，拒绝布尔值与非整数。"""
    if rotate is None:
        return None
    if _is_bool_like(rotate) or not isinstance(rotate, numbers.Integral):
        raise ValueError("站位 ROI 旋转角度必须为整数")
    return int(rotate)


def parse_timing_config(raw_values: Mapping[str, object] | ExamSessionConfig) -> ExamSessionConfig:
    """按 ``TIMING_FIELD_SPECS`` 一次性校验 5 个高级节拍参数。"""
    is_cfg = isinstance(raw_values, ExamSessionConfig)
    return ExamSessionConfig(
        **{
            s.attr: parse_bounded_float(
                getattr(raw_values, s.attr) if is_cfg else raw_values.get(s.attr, s.default),
                field_name=s.label,
                min_val=s.min_value,
                max_val=s.max_value,
            )
            for s in TIMING_FIELD_SPECS
        }
    )


def read_timing_config(raw: Mapping[str, Any]) -> ExamSessionConfig:
    """从原始偏好字典读取 5 个节拍参数，拒绝布尔值/非有限值/越界值并安全回退默认。"""
    return ExamSessionConfig(
        **{
            s.attr: parsed
            if (parsed := parse_finite_float(raw.get(s.pref_key.name))) is not None
            and s.min_value <= parsed <= s.max_value
            else s.default
            for s in TIMING_FIELD_SPECS
        }
    )


def resolve_config_weights(
    sim_text: str, baseline_text: str, current_sim: float, current_rule: float
) -> tuple[float, float]:
    """解析权重输入框：未编辑匹配基线时零精度损失返回原权重，编辑后按高精度归一化。"""
    unchanged = bool(baseline_text) and sim_text.strip() == baseline_text.strip()
    if unchanged or (parsed := parse_finite_float(sim_text)) is None:
        return float(current_sim), float(current_rule)
    sim_w = round(max(0.0, min(100.0, parsed)) / 100.0, 12)
    return sim_w, round(1.0 - sim_w, 12)


def validate_advanced_draft(
    raw_timing: Mapping[str, object] | ExamSessionConfig,
    raw_roi: Sequence[object],
    *,
    rotate: object = None,
) -> AdvancedSettingsDraft:
    """在任何写盘前一次性校验节拍参数、站位 ROI 与可选旋转角。"""
    return AdvancedSettingsDraft(
        parse_timing_config(raw_timing), validate_roi_tuple(raw_roi), validate_roi_rotate(rotate)
    )


def normalize_disabled_checks(disabled_ids: Iterable[str]) -> tuple[str, ...]:
    """去除空白与非字符串项并按首次出现顺序去重。"""
    return tuple(dict.fromkeys(s.strip() for s in disabled_ids if isinstance(s, str) and s.strip()))


def validate_enabled_checks(
    all_ids: Sequence[str], enabled_ids: Collection[str]
) -> tuple[str, ...]:
    """校验至少保留 1 个开启项，返回待禁用的检查项 ID 元组（不写盘）。"""
    enabled_set = set(normalize_disabled_checks(enabled_ids))
    if not any(cid in enabled_set for cid in all_ids):
        raise ValueError("至少需要保留 1 个开启的检查项")
    return tuple(cid for cid in all_ids if cid not in enabled_set)


def validate_deduction_bounds(
    default_deduction: object,
    rule_deductions: Mapping[str, object] | None = None,
    *,
    valid_ids: Collection[str] | None = None,
    labels_by_id: Mapping[str, str] | None = None,
) -> tuple[float, dict[str, float]]:
    """校验默认扣分（必填 ``[0, 100]``）与单项扣分（留空跳过，``valid_ids=None`` 时拒绝空键）。"""
    default_val = parse_nonneg_finite_float(
        default_deduction, field_name="默认每条扣分", max_val=100.0
    )
    assert default_val is not None
    valid_set = set(valid_ids) if valid_ids is not None else None
    overrides: dict[str, float] = {}
    for cid, raw in (rule_deductions or {}).items():
        if not isinstance(cid, str) or not cid.strip():
            if valid_set is None:
                raise ValueError("单项扣分配置包含空的检查项 ID")
            continue
        key = cid.strip()
        if valid_set is not None and key not in valid_set:
            continue
        label = (labels_by_id or {}).get(key, key)
        parsed = parse_nonneg_finite_float(
            raw, allow_blank=True, field_name=f"「{label}」扣分值", max_val=100.0
        )
        if parsed is not None:
            overrides[key] = parsed
    return default_val, overrides


def _finite_zero_norm(value: float) -> float | None:
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return 0.0 if numeric == 0.0 else numeric


def format_roi_summary(roi: Sequence[float]) -> str:
    """将 ROI 格式化为两位小数展示摘要（仅用于展示，绝不回读作输入）。"""
    x0, y0, x1, y1 = (float(v) for v in roi)
    return f"({x0:.2f}, {y0:.2f})-({x1:.2f}, {y1:.2f})"


def format_roi_input(value: float) -> str:
    """将 ROI 单轴格式化为可编辑输入框文本，保持两位整值习惯且对高精度值逐比特无损。"""
    numeric = _finite_zero_norm(value)
    if numeric is None:
        return str(value)
    two_dec = f"{numeric:.2f}"
    return two_dec if float(two_dec) == numeric else repr(numeric)


def format_timing_input(value: float) -> str:
    """将节拍秒数格式化为可编辑输入框文本，整数去尾零且对超紧凑精度逐比特无损。"""
    numeric = _finite_zero_norm(value)
    if numeric is None:
        return str(value)
    if numeric.is_integer():
        return str(int(numeric))
    compact = f"{numeric:g}"
    return compact if float(compact) == numeric else repr(numeric)


def format_percent_input(value: float) -> str:
    """将百分比格式化为输入框文本，按 ``1e-9`` 容差收敛浮点噪声并保留真实高精度值。"""
    numeric = _finite_zero_norm(value)
    if numeric is None:
        return str(value)
    if abs(numeric - round(numeric)) < 1e-9:
        return str(int(round(numeric)))
    for digits in (1, 6):
        rounded = round(numeric, digits)
        if abs(numeric - rounded) < 1e-9:
            return f"{rounded:.{digits}f}".rstrip("0").rstrip(".")
    return repr(numeric)


def format_deduction_input(value: float | None) -> str:
    """将可选扣分值格式化为输入框文本；``None``/非有限/负数返回空串，超 4 位精度无损回退。"""
    numeric = None if value is None else _finite_zero_norm(value)
    if numeric is None or numeric < 0.0:
        return ""
    if numeric.is_integer():
        return str(int(numeric))
    rounded = round(numeric, 4)
    if rounded > 0.0 and abs(numeric - rounded) < 1e-9:
        return f"{rounded:.4f}".rstrip("0").rstrip(".")
    return repr(numeric)


def commit_shared_prefs(
    payload: Mapping[fd.PrefKey[Any], Any], *, store: fd.PreferenceStore | None = None
) -> None:
    """练考共享设置的唯一写盘出口：严格单次原子替换并向上传播 ``OSError``。"""
    (fd.PreferenceStore() if store is None else store).update(payload, strict=True)


def commit_shared_roi(
    raw_roi: Sequence[object], *, rotate: object = None, store: fd.PreferenceStore | None = None
) -> RoiNorm:
    """校验并严格单次写入共享站位 ROI（及可选旋转角）。"""
    roi, resolved = validate_roi_tuple(raw_roi), validate_roi_rotate(rotate)
    payload: dict[fd.PrefKey[Any], Any] = {fd.EXAM_ROI: roi}
    if resolved is not None:
        payload[fd.EXAM_ROI_ROTATE] = resolved
    commit_shared_prefs(payload, store=store)
    return roi


def commit_timing_settings(
    raw_values: Mapping[str, object] | ExamSessionConfig, *, store: fd.PreferenceStore | None = None
) -> ExamSessionConfig:
    """校验并严格单次写入 5 个高级节拍参数。"""
    cfg = parse_timing_config(raw_values)
    commit_shared_prefs(
        {spec.pref_key: float(getattr(cfg, spec.attr)) for spec in TIMING_FIELD_SPECS}, store=store
    )
    return cfg


def commit_advanced_settings(
    raw_timing: Mapping[str, object] | ExamSessionConfig,
    raw_roi: Sequence[object],
    *,
    rotate: object = None,
    store: fd.PreferenceStore | None = None,
) -> AdvancedSettingsDraft:
    """全量校验节拍、站位 ROI 与可选旋转角后，经单次 ``strict=True`` 原子提交。"""
    draft = validate_advanced_draft(raw_timing, raw_roi, rotate=rotate)
    payload: dict[fd.PrefKey[Any], Any] = {
        spec.pref_key: float(getattr(draft.timing, spec.attr)) for spec in TIMING_FIELD_SPECS
    }
    payload[fd.EXAM_ROI] = draft.roi
    if draft.rotate is not None:
        payload[fd.EXAM_ROI_ROTATE] = draft.rotate
    commit_shared_prefs(payload, store=store)
    return draft


def commit_shared_disabled_checks(
    all_ids: Sequence[str],
    enabled_ids: Collection[str],
    *,
    store: fd.PreferenceStore | None = None,
) -> tuple[str, ...]:
    """校验至少保留 1 个开启项后，严格单次写入共享禁用检查项列表。"""
    disabled = validate_enabled_checks(all_ids, enabled_ids)
    commit_shared_prefs({fd.PRACTICE_DISABLED_CHECKS: disabled}, store=store)
    return disabled


def commit_shared_rules_and_deductions(
    disabled_ids: Iterable[str],
    *,
    default_deduction: object = DEFAULT_RULE_DEDUCTION,
    rule_deductions: Mapping[str, object] | None = None,
    store: fd.PreferenceStore | None = None,
) -> SharedRulesDraft:
    """校验扣分边界并规范化禁用项后，严格单次原子写入共享规则开关与扣分三键。"""
    default_val, ded_map = validate_deduction_bounds(default_deduction, rule_deductions)
    cleaned_disabled = normalize_disabled_checks(disabled_ids)
    commit_shared_prefs(
        {
            fd.EXAM_DEFAULT_DEDUCTION: default_val,
            fd.EXAM_RULE_DEDUCTIONS: ded_map,
            fd.PRACTICE_DISABLED_CHECKS: cleaned_disabled,
        },
        store=store,
    )
    return SharedRulesDraft(cleaned_disabled, default_val, ded_map)
