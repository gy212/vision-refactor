# -*- coding: utf-8 -*-
"""检查项全局开关与可选扣分配置的分组整理、校验、状态文案与保存逻辑（练习与考试共用）。"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.evaluation import (
    ACTIONS,
    DEFAULT_STANCE,
    FeedbackConfig,
    catalog_checks,
    load_feedback_config,
    select_practice_checks,
)
from core.foundation import load_practice_disabled_checks, save_practice_disabled_checks

DEFAULT_RULE_DEDUCTION = 5.0
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckGroup:
    """按基础动作段统一归组的检查项集合。"""

    key: str
    title: str
    items: tuple[dict[str, Any], ...]


def _group_meta(check: Mapping[str, Any]) -> tuple[str, str]:
    segment = str(check["segment"])
    if segment == "stance":
        phase = str(check["phase"])
        if phase == "start":
            return "stance:start", "开始实战式"
        if phase == "end":
            return "stance:end", "结束实战式"
        return f"stance:{phase}", str(check.get("phaseLabel") or phase)
    return segment, str(check.get("segmentLabel") or segment)


def _resolve_feedback_config(cfg: FeedbackConfig | None = None) -> FeedbackConfig:
    if cfg is not None:
        return cfg
    try:
        return load_feedback_config()
    except (ValueError, OSError) as exc:
        _logger.warning("读取规则阈值配置失败，检查项展示回退默认值：%s", exc, exc_info=True)
        return FeedbackConfig()


def build_check_groups(
    stance: str = DEFAULT_STANCE, cfg: FeedbackConfig | None = None
) -> list[CheckGroup]:
    """调用目录接口将全系统全部检查项按基础动作段统一归组，并透传生效规则配置。"""
    effective_cfg = _resolve_feedback_config(cfg)
    grouped: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    for item in catalog_checks(stance, cfg=effective_cfg):
        key, title = _group_meta(item)
        if key not in grouped:
            grouped[key] = (title, [])
        grouped[key][1].append(item)
    return [
        CheckGroup(key=key, title=title, items=tuple(items))
        for key, (title, items) in grouped.items()
    ]


def check_item_label(check: Mapping[str, Any]) -> str:
    """格式化单个检查项的复选框展示文案。"""
    return f"[{check['phaseLabel']}] {check['bodyPart']}：{check['name']}"


def count_enabled_checks(
    all_ids: Sequence[str], disabled_ids: Collection[str] | None = None
) -> tuple[int, int]:
    """统计给定全量检查项中当前已开启的数量与总数量。"""
    current_disabled = load_practice_disabled_checks() if disabled_ids is None else disabled_ids
    disabled_set = {cid.strip() for cid in current_disabled if isinstance(cid, str) and cid.strip()}
    enabled = sum(1 for cid in all_ids if cid not in disabled_set)
    return enabled, len(all_ids)


def count_catalog_enabled_checks(
    disabled_ids: Collection[str] | None = None,
    *,
    cfg: FeedbackConfig | None = None,
) -> tuple[int, int]:
    """统计全系统目录检查项中当前已开启的数量与总数量，并透传生效规则配置。"""
    effective_cfg = _resolve_feedback_config(cfg)
    all_ids = [item["id"] for item in catalog_checks(cfg=effective_cfg)]
    return count_enabled_checks(all_ids, disabled_ids)


def checks_button_text(
    disabled_ids: Collection[str] | None = None,
    *,
    cfg: FeedbackConfig | None = None,
) -> str:
    """生成控制面板上的检查项设置按钮文案。"""
    enabled, total = count_catalog_enabled_checks(disabled_ids, cfg=cfg)
    return f"检查项设置（已开 {enabled}/{total} 项）"


def checks_summary_text(enabled: int, total: int, *, show_deductions: bool = False) -> str:
    """生成设置弹窗顶部的全局生效摘要文案。"""
    if show_deductions:
        return (
            f"已启用 {enabled} / {total} 项"
            "（与练习共用启用开关；下方可为每条规则单独设置扣分，留空用默认扣分）"
        )
    return f"已启用 {enabled} / {total} 项（全局统一生效，自动作用于所有包含对应阶段的练习动作）"


def validate_enabled_checks(
    all_ids: Sequence[str], enabled_ids: Collection[str]
) -> tuple[str, ...]:
    """校验至少保留 1 个开启项，返回待禁用的检查项 ID 元组（不写盘）。"""
    enabled_set = {cid.strip() for cid in enabled_ids if isinstance(cid, str) and cid.strip()}
    if not any(cid in enabled_set for cid in all_ids):
        raise ValueError("至少需要保留 1 个开启的检查项")
    return tuple(cid for cid in all_ids if cid not in enabled_set)


def validate_and_save_checks(
    all_ids: Sequence[str], enabled_ids: Collection[str]
) -> tuple[str, ...]:
    """校验至少保留 1 个开启项后，将关闭项列表持久化到共享用户偏好。"""
    disabled = validate_enabled_checks(all_ids, enabled_ids)
    return save_practice_disabled_checks(disabled)


def parse_nonneg_finite_float(
    raw: object,
    *,
    allow_blank: bool = False,
    field_name: str = "数值",
    max_val: float | None = None,
) -> float | None:
    """将用户输入或配置中的值解析为非负有限浮点数；支持可选上界 ``max_val``。"""
    if raw is None:
        if allow_blank:
            return None
        raise ValueError(f"{field_name}不能为空，请输入大于或等于 0 的数字")
    if isinstance(raw, bool) or type(raw).__name__ == "bool_":
        raise ValueError(f"{field_name}必须是大于或等于 0 的数字")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            if allow_blank:
                return None
            raise ValueError(f"{field_name}不能为空，请输入大于或等于 0 的数字")
        raw_val: object = text
    else:
        raw_val = raw
    try:
        numeric = float(raw_val)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name}格式无效，请输入大于或等于 0 的数字") from exc
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{field_name}必须大于或等于 0")
    if max_val is not None and numeric > max_val:
        raise ValueError(f"{field_name}必须在 0～{max_val:g} 之间")
    return 0.0 if numeric == 0.0 else numeric


def parse_deduction_value(
    raw: object, *, allow_blank: bool = False, field_name: str = "扣分值"
) -> float | None:
    """将用户输入或配置中的扣分值解析为 ``[0, 100]`` 有限浮点数；``allow_blank=True`` 时空白返回 ``None``。"""
    return parse_nonneg_finite_float(
        raw, allow_blank=allow_blank, field_name=field_name, max_val=100.0
    )


def format_deduction_input(value: float | None) -> str:
    """将可选扣分值格式化为输入框展示文本；``None`` 转为空串。"""
    if value is None:
        return ""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        return ""
    if numeric == 0.0:
        return "0"
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:.4f}".rstrip("0").rstrip(".")


def normalize_rule_deductions(
    rule_deductions: Mapping[str, float] | None,
    *,
    valid_ids: Collection[str] | None = None,
) -> dict[str, float]:
    """规范化已保存的单项扣分映射，过滤非法或未知项。"""
    if not rule_deductions:
        return {}
    valid_set = set(valid_ids) if valid_ids is not None else None
    cleaned: dict[str, float] = {}
    for cid, raw in rule_deductions.items():
        if not isinstance(cid, str) or not cid.strip():
            continue
        key = cid.strip()
        if valid_set is not None and key not in valid_set:
            continue
        try:
            parsed = parse_deduction_value(raw, allow_blank=False)
        except ValueError:
            continue
        if parsed is not None:
            cleaned[key] = parsed
    return cleaned


def validate_deduction_config(
    default_raw: object,
    rule_raws: Mapping[str, object] | None = None,
    valid_ids: Collection[str] | None = None,
    *,
    labels_by_id: Mapping[str, str] | None = None,
) -> tuple[float, dict[str, float]]:
    """校验默认扣分与每条检查项的可选覆盖扣分，返回 ``(default_deduction, rule_deductions)``。"""
    default_val = parse_deduction_value(default_raw, allow_blank=False, field_name="默认每条扣分")
    assert default_val is not None
    valid_set = set(valid_ids) if valid_ids is not None else None
    overrides: dict[str, float] = {}
    for cid, raw in (rule_raws or {}).items():
        if not isinstance(cid, str) or not cid.strip():
            continue
        key = cid.strip()
        if valid_set is not None and key not in valid_set:
            continue
        label = (labels_by_id or {}).get(key, key)
        parsed = parse_deduction_value(raw, allow_blank=True, field_name=f"「{label}」扣分值")
        if parsed is not None:
            overrides[key] = parsed
    return default_val, overrides


def effective_rule_deduction(
    check_id: str,
    default_deduction: float = DEFAULT_RULE_DEDUCTION,
    rule_deductions: Mapping[str, float] | None = None,
) -> float:
    """读取单条规则生效扣分值：有单项配置取单项，否则回退默认扣分。"""
    if rule_deductions and check_id in rule_deductions:
        return float(rule_deductions[check_id])
    return float(default_deduction)


def build_checks_save_payload(
    all_ids: Sequence[str],
    enabled_ids: Collection[str],
    *,
    default_deduction: object = DEFAULT_RULE_DEDUCTION,
    rule_deductions: Mapping[str, object] | None = None,
    labels_by_id: Mapping[str, str] | None = None,
) -> tuple[tuple[str, ...], float, dict[str, float]]:
    """一次性校验启用列表与扣分配置，返回保存载荷 ``(disabled_ids, default_deduction, rule_deductions)``。"""
    disabled = validate_enabled_checks(all_ids, enabled_ids)
    default_val, overrides = validate_deduction_config(
        default_deduction,
        rule_deductions,
        valid_ids=all_ids,
        labels_by_id=labels_by_id,
    )
    return disabled, default_val, overrides


def zero_enabled_actions(disabled_ids: Collection[str]) -> tuple[str, ...]:
    """返回在给定关闭列表下已无任何开启检查项的动作中文名元组。"""
    zero_actions: list[str] = []
    for action, label in ACTIONS.items():
        try:
            select_practice_checks(action, DEFAULT_STANCE, disabled_checks=disabled_ids)
        except ValueError:
            zero_actions.append(label)
    return tuple(zero_actions)


def validate_action_checks(
    action: str,
    stance: str = DEFAULT_STANCE,
    disabled_ids: Collection[str] | None = None,
    *,
    pose_variant: str = "full",
) -> None:
    """复用核心筛选逻辑校验指定动作在当前全局开关下至少有 1 个开启项。"""
    current_disabled = load_practice_disabled_checks() if disabled_ids is None else disabled_ids
    select_practice_checks(
        action,
        stance,
        pose_variant=pose_variant,
        disabled_checks=current_disabled,
    )
