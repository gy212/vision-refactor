"""历史与考试报告只读取保存时的检查清单与规则阈值快照，缺失信息不由当前配置回填。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import logging
import math
from typing import Any

from core.evaluation import (
    FeedbackConfig,
    customized_rule_thresholds,
    format_threshold_display,
    threshold_spec,
)
from core.evaluation.rules.instance_coverage import reconcile_measurement_instances
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.reporting.practice_types import finite_float

_logger = logging.getLogger(__name__)
_PRACTICE_STATUSES = frozenset({"candidate", "not_observed", "unable"})

MISSING_CHECKS_NOTE = "该记录未保存详细检查清单，无法还原当时各项目的标准、启用状态和判断结果。"

# Issue #81 之前落盘的完整 FeedbackConfig() 在旧记录中存有曾被 PARAMS 覆写的 5 项旧类默认值；
# 当 4 个新阈值字段全部缺失且该 5 项仍等于旧默认值时，不误判为用户自定义调整。
_LEGACY_NEW_THRESHOLD_KEYS = frozenset(
    {
        "hook_shoulder_height",
        "stance_elbow_max",
        "stance_rear_guard_max",
        "stance_torso_frontal_ratio",
    }
)
_LEGACY_UNUSED_DEFAULTS: dict[str, float] = {
    "stance_elbow_min": 90.0,
    "stance_knee_max": 170.0,
    "elbow_raise": 0.10,
    "punch_level_deviation": 5.0,
    "shoulder_height": 0.20,
}


def _shared_phase_instances(result: Mapping[str, Any] | None) -> list[Mapping[str, Any]] | None:
    if not isinstance(result, Mapping):
        return None
    shared = result.get("sharedActionRecord")
    raw_phases = shared.get("phaseInstances") if isinstance(shared, Mapping) else None
    return raw_phases if isinstance(raw_phases, list) else None


def reconcile_saved_practice_check(
    check: Mapping[str, Any], result: Mapping[str, Any] | None
) -> dict[str, Any]:
    """对单条已保存练习检查项做无副作用逐次覆盖对账；不改原入参，旧记录缺逐次信息时不臆造。"""
    status = check.get("status")
    if status not in _PRACTICE_STATUSES:
        status = "unable"
    measurements = check.get("measurements")
    shared_phases = _shared_phase_instances(result)
    if status == "unable" or not isinstance(measurements, list) or not shared_phases:
        return dict(check)
    parts = str(check.get("id") or "").split(":")
    segment = str(check.get("segment") or (parts[0] if parts else "") or "stance")
    phase = str(check.get("phase") or (parts[1] if len(parts) > 1 else "") or "motion")
    reconciled_m, changed = reconcile_measurement_instances(
        measurements, shared_phases, segment=segment, phase=phase
    )
    if not changed:
        return dict(check)
    fusion = check.get("fusion") if isinstance(check.get("fusion"), Mapping) else None
    return {
        **check,
        "measurements": reconciled_m,
        "reason": summarize_check_verdict(status=status, measurements=reconciled_m, fusion=fusion),
    }


def saved_checks(result: Mapping[str, Any]) -> list[dict]:
    """无清单和空清单都保留为空；只接受保存的检查对象并统一做无副作用缺测对账。"""
    checks = result.get("checks")
    if not isinstance(checks, list):
        return []
    return [
        reconcile_saved_practice_check(check, result) for check in checks if isinstance(check, dict)
    ]


def skipped_checks_note(result: dict, enabled_count: int) -> str:
    """只读保存记录中的跳过项清单，生成检查范围说明；未跳过时返回空串。"""
    disabled_ids = result.get("disabledCheckIds")
    if not isinstance(disabled_ids, list) or not disabled_ids:
        return ""
    skipped_n = len(disabled_ids)
    raw_total = result.get("totalCatalogChecks")
    total_n = (
        raw_total
        if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total > 0
        else enabled_count + skipped_n
    )
    return f"本次已按设置跳过 {skipped_n} 个检查项（启用 {enabled_count}/{total_n} 项）。"


def _sanitize_threshold_mapping(cfg_mapping: Mapping[str, Any]) -> dict[str, float]:
    is_legacy_full = (
        "pose_variant" in cfg_mapping
        and "front_weights" in cfg_mapping
        and not any(key in cfg_mapping for key in _LEGACY_NEW_THRESHOLD_KEYS)
    )
    cleaned: dict[str, float] = {}
    for key, raw in cfg_mapping.items():
        if not isinstance(key, str):
            continue
        numeric = finite_float(raw)
        if numeric is None:
            continue
        value = float(numeric)
        if (
            is_legacy_full
            and key in _LEGACY_UNUSED_DEFAULTS
            and math.isclose(value, _LEGACY_UNUSED_DEFAULTS[key], rel_tol=1e-9, abs_tol=1e-9)
        ):
            continue
        cleaned[key] = value
    return cleaned


def custom_threshold_summary(
    cfg_mapping: Mapping[str, Any] | FeedbackConfig | None,
) -> tuple[str, tuple[str, ...]]:
    """对比配置快照与当前默认规则阈值，返回 ``(摘要句, 明细元组)``；未修改或无效时返回空。"""
    raw_map = asdict(cfg_mapping) if isinstance(cfg_mapping, FeedbackConfig) else cfg_mapping
    if not isinstance(raw_map, Mapping) or not raw_map:
        return "", ()
    sanitized = _sanitize_threshold_mapping(raw_map)
    if not sanitized:
        return "", ()
    diffs = customized_rule_thresholds(sanitized)
    if not diffs:
        return "", ()
    items: list[str] = []
    for key, (current, default) in diffs.items():
        spec = threshold_spec(key)
        try:
            current_text = format_threshold_display(spec, current)
            default_text = format_threshold_display(spec, default)
        except ValueError as exc:
            _logger.debug("跳过无法格式化的自定义阈值 %s=%r：%s", key, current, exc)
            continue
        items.append(f"{spec.label}：{current_text}（默认 {default_text}）")
    if not items:
        return "", ()
    return f"本次使用自定义规则参数（已调整 {len(items)} 项）", tuple(items)
