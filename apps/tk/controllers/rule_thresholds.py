# -*- coding: utf-8 -*-
"""动作规则 48 项纯判定阈值设置面板的纯逻辑控制器（无 ``tkinter`` 依赖）。

负责从生效 ``FeedbackConfig`` 加载、人机可读单位换算与输入格式化、草稿脏状态判定、
批量解析校验、差量持久化保存及恢复出厂默认。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

from core.evaluation import (
    RULE_THRESHOLD_SPECS,
    FeedbackConfig,
    ThresholdSpec,
    customized_rule_thresholds,
    format_threshold_display,
    load_feedback_config,
    reset_rule_threshold_overrides,
    save_rule_threshold_overrides,
    threshold_groups,
    threshold_spec,
    validate_rule_threshold_values,
)

_SPEC_BY_KEY: dict[str, ThresholdSpec] = {spec.key: spec for spec in RULE_THRESHOLD_SPECS}
_CLOSE_TOL = 1e-9
_DISPLAY_FORMAT_TOL = 1e-6
_CROSS_CONSTRAINT_PAIRS: tuple[tuple[str, str], ...] = (
    ("stance_elbow_min", "stance_elbow_max"),
    ("stance_width_min", "stance_width_max"),
)
_logger = logging.getLogger(__name__)


def _describe_load_error(exc: ValueError | OSError) -> str:
    detail = str(exc).strip()
    if isinstance(exc, OSError):
        return f"读取规则配置文件失败：{detail}" if detail else "读取规则配置文件失败"
    return detail or "规则配置文件格式或参数无效"


def _format_number(value: float, digits: int) -> str:
    rounded = round(value, digits)
    if abs(rounded) < _CLOSE_TOL:
        rounded = 0.0
    if abs(value - rounded) < _DISPLAY_FORMAT_TOL:
        return str(int(rounded)) if digits == 0 else f"{rounded:.{digits}f}"
    return f"{value:.12g}"


def format_threshold_input(spec: ThresholdSpec, internal_value: float) -> str:
    """将内部阈值换算并格式化为输入框纯数字文本（不含单位），保留手工高精度值。"""
    return _format_number(spec.to_display(internal_value), spec.digits)


def format_default_and_range(spec: ThresholdSpec) -> str:
    """格式化单项的默认值与允许显示范围提示，如 ``默认 80°，范围 45°～125°``。"""
    default_text = format_threshold_display(spec, spec.default_internal)
    min_text = _format_number(spec.min_display, spec.digits)
    max_text = _format_number(spec.max_display, spec.digits)
    if spec.display_unit in {"°", "%"}:
        range_text = f"{min_text}{spec.display_unit}～{max_text}{spec.display_unit}"
    else:
        range_text = f"{min_text}～{max_text} {spec.display_unit}"
    return f"默认 {default_text}，范围 {range_text}"


def parse_display_number(raw: object) -> float | None:
    """尝试将用户输入解析为有限浮点数；空串、含下划线或非数字文本返回 ``None``。"""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or "_" in text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return 0.0 if val == 0.0 else val


class RuleThresholdsController:
    """管理设置弹窗「规则参数」页签的草稿输入、脏状态、校验与差量落盘。"""

    def __init__(self, initial_config: FeedbackConfig | None = None) -> None:
        self._load_error: str = ""
        self._baseline_config: FeedbackConfig = (
            self._load_config_safe() if initial_config is None else initial_config
        )
        self._baseline_values: dict[str, float] = {}
        self._baseline_display: dict[str, float] = {}
        self._baseline_texts: dict[str, str] = {}
        self.draft_texts: dict[str, str] = {}
        self._apply_baseline(self._baseline_config)

    @property
    def load_error(self) -> str:
        """最近一次从磁盘加载配置失败的可读中文错误；正常加载时为空串。"""
        return self._load_error

    @property
    def specs(self) -> tuple[ThresholdSpec, ...]:
        """全部 48 项可配置判定阈值的只读规格元组。"""
        return RULE_THRESHOLD_SPECS

    @property
    def saved_config(self) -> FeedbackConfig:
        """当前已保存基线对应的 ``FeedbackConfig``。"""
        return self._baseline_config

    def groups(self) -> tuple[tuple[str, str, tuple[ThresholdSpec, ...]], ...]:
        """按产品分组返回 ``(group_id, group_label, specs)``。"""
        return threshold_groups()

    def filter_groups(
        self, *, group_id: str = "all", query: str = ""
    ) -> tuple[tuple[str, str, tuple[ThresholdSpec, ...]], ...]:
        """按分组与关键字筛选规则参数，保留原分组顺序并跳过空分组。"""
        needle = query.strip().lower()
        filtered: list[tuple[str, str, tuple[ThresholdSpec, ...]]] = []
        for gid, glabel, items in self.groups():
            if group_id not in ("", "all") and gid != group_id:
                continue
            matched = tuple(
                spec
                for spec in items
                if not needle
                or needle in spec.label.lower()
                or needle in spec.description.lower()
                or needle in spec.scope_note.lower()
                or needle in spec.group_label.lower()
                or needle in spec.key.lower()
            )
            if matched:
                filtered.append((gid, glabel, matched))
        return tuple(filtered)

    def _apply_baseline(self, cfg: FeedbackConfig) -> None:
        self._baseline_config = cfg
        self._baseline_values = {
            spec.key: float(getattr(cfg, spec.key)) for spec in RULE_THRESHOLD_SPECS
        }
        self._baseline_display = {
            spec.key: spec.to_display(self._baseline_values[spec.key])
            for spec in RULE_THRESHOLD_SPECS
        }
        self._baseline_texts = {
            spec.key: format_threshold_input(spec, self._baseline_values[spec.key])
            for spec in RULE_THRESHOLD_SPECS
        }
        self.draft_texts = dict(self._baseline_texts)

    def _load_config_safe(self) -> FeedbackConfig:
        try:
            cfg = load_feedback_config()
        except (ValueError, OSError) as exc:
            _logger.warning("加载规则配置文件失败，已按出厂默认值显示：%s", exc, exc_info=True)
            self._load_error = _describe_load_error(exc)
            return FeedbackConfig()
        self._load_error = ""
        return cfg

    def reload(self) -> FeedbackConfig:
        """从磁盘重新加载最新生效配置并重置基线与草稿；文件损坏时记录错误并回退默认。"""
        cfg = self._load_config_safe()
        self._apply_baseline(cfg)
        return cfg

    def baseline_text(self, key: str) -> str:
        """返回指定参数在已保存基线下的显示数字文本。"""
        threshold_spec(key)
        return self._baseline_texts[key]

    def default_display_text(self, key: str) -> str:
        """返回指定参数的出厂默认显示数字文本（不含单位）。"""
        spec = threshold_spec(key)
        return format_threshold_input(spec, spec.default_internal)

    def set_draft(self, key: str, text: str) -> None:
        """更新指定参数的表单草稿文本。"""
        threshold_spec(key)
        self.draft_texts[key] = str(text)

    def replace_drafts(self, texts: Mapping[str, str]) -> None:
        """批量同步表单草稿文本（供视图层提交前同步全部输入框）。"""
        for key, value in texts.items():
            if key in _SPEC_BY_KEY:
                self.draft_texts[key] = str(value)

    def _draft_internal(self, spec: ThresholdSpec) -> float | None:
        display_val = parse_display_number(self.draft_texts.get(spec.key, ""))
        if display_val is None:
            return None
        try:
            return spec.from_display(display_val)
        except ValueError:
            return None

    def is_item_invalid(self, key: str) -> bool:
        """判断当前草稿文本是否无法解析为合法可换算数值或超出允许显示范围。"""
        spec = threshold_spec(key)
        internal = self._draft_internal(spec)
        if internal is None:
            return True
        try:
            validate_rule_threshold_values({spec.key: internal})
        except ValueError:
            return True
        return False

    def is_item_dirty(self, key: str) -> bool:
        """判断单项草稿相对已保存基线是否发生变化（空白格式不变不算脏，非法输入算脏）。"""
        threshold_spec(key)
        raw = self.draft_texts.get(key, "")
        if raw.strip() == self._baseline_texts[key].strip():
            return False
        display_val = parse_display_number(raw)
        if display_val is None:
            return True
        return not math.isclose(
            display_val,
            self._baseline_display[key],
            rel_tol=_CLOSE_TOL,
            abs_tol=_CLOSE_TOL,
        )

    def is_dirty(self) -> bool:
        """判断任意参数相对已保存基线是否存在未保存修改。"""
        return any(self.is_item_dirty(spec.key) for spec in RULE_THRESHOLD_SPECS)

    def customized_keys(self) -> set[str]:
        """返回当前草稿中相对出厂默认已调整的参数键集合（基于 ``customized_rule_thresholds``）。"""
        current_valid: dict[str, float] = {}
        for spec in RULE_THRESHOLD_SPECS:
            internal = self._draft_internal(spec)
            if internal is not None:
                current_valid[spec.key] = internal
        return set(customized_rule_thresholds(current_valid))

    def is_modified_from_default(self, key: str) -> bool:
        """实时判断指定参数当前草稿值是否偏离出厂默认值。"""
        spec = threshold_spec(key)
        internal = self._draft_internal(spec)
        if internal is None:
            return False
        return key in customized_rule_thresholds({key: internal})

    def customized_count(self) -> int:
        """实时统计当前草稿中相对出厂默认已调整的参数项数。"""
        return len(self.customized_keys())

    def dirty_count(self) -> int:
        """统计当前相对已保存基线存在未保存修改的参数项数。"""
        return sum(1 for spec in RULE_THRESHOLD_SPECS if self.is_item_dirty(spec.key))

    def status_text(self) -> str:
        """生成顶部实时状态摘要文案。"""
        total = len(RULE_THRESHOLD_SPECS)
        customized = self.customized_count()
        dirty = self.dirty_count()
        if dirty > 0:
            return f"* 当前共 {total} 项判定参数，已自定义 {customized} 项，有 {dirty} 项未保存更改"
        return f"当前共 {total} 项判定参数，已自定义 {customized} 项（未保存更改会标星）"

    def parse_and_validate(self) -> tuple[dict[str, float], list[str]]:
        """解析全部 48 项显示输入并做范围与交叉约束校验，返回 ``(内部值字典, 中文错误列表)``。"""
        parsed: dict[str, float] = {}
        errors: list[str] = []
        for spec in RULE_THRESHOLD_SPECS:
            raw = self.draft_texts.get(spec.key, "")
            range_hint = format_default_and_range(spec)
            display_val = parse_display_number(raw)
            if display_val is None:
                text = raw.strip() if isinstance(raw, str) else ""
                reason = "不能为空" if not text else f"输入「{text}」不是有效数字"
                errors.append(f"「{spec.label}」{reason}（{range_hint}）")
                continue
            try:
                internal = spec.from_display(display_val)
                validate_rule_threshold_values({spec.key: internal})
            except ValueError as exc:
                msg = str(exc)
                if "超出允许范围" in msg or "必须小于" in msg:
                    errors.append(msg if spec.label in msg else f"「{spec.label}」{msg}")
                else:
                    errors.append(f"{spec.label} 超出允许范围（{range_hint}）")
                continue
            parsed[spec.key] = internal

        for min_key, max_key in _CROSS_CONSTRAINT_PAIRS:
            if min_key in parsed and max_key in parsed:
                try:
                    validate_rule_threshold_values(
                        {min_key: parsed[min_key], max_key: parsed[max_key]}
                    )
                except ValueError as exc:
                    min_raw = self.draft_texts.get(min_key, "").strip()
                    max_raw = self.draft_texts.get(max_key, "").strip()
                    errors.append(f"{exc}（当前输入 {min_raw} >= {max_raw}）")

        if not errors:
            try:
                parsed = validate_rule_threshold_values(parsed)
            except ValueError as exc:
                errors.append(str(exc))
        return parsed, errors

    def save(self, *, overwrite_invalid: bool | None = None) -> FeedbackConfig:
        """校验全部 48 项后差量原子写盘，刷新基线、清除脏状态与加载错误。"""
        parsed, errors = self.parse_and_validate()
        if errors:
            raise ValueError("\n".join(errors))
        allow_overwrite = bool(self._load_error) if overwrite_invalid is None else overwrite_invalid
        saved = save_rule_threshold_overrides(parsed, overwrite_invalid=allow_overwrite)
        self._load_error = ""
        self._apply_baseline(saved)
        return saved

    def reset_to_defaults(self, *, force: bool = False) -> FeedbackConfig:
        """清除全部 48 项阈值覆盖、刷新表单回出厂默认并清除脏状态与加载错误。"""
        cfg = reset_rule_threshold_overrides(force=force)
        self._load_error = ""
        self._apply_baseline(cfg)
        return cfg

    def discard_changes(self) -> None:
        """放弃全部未保存修改，将草稿恢复为已保存基线。"""
        self.draft_texts = dict(self._baseline_texts)
