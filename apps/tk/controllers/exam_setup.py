# -*- coding: utf-8 -*-
"""考试考前配置与共享规则控制器（无 tkinter 依赖）：读写 ``EXAM_*`` 与共享 ``PRACTICE_DISABLED_CHECKS`` 偏好、
校验模板绑定、计分模式与权重、共享检查项开关与扣分值、高级节拍参数及 ROI 坐标。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any

from core import evaluation as ev
from core import foundation as fd
from core.workflows import ExamSessionConfig

from apps.tk.controllers.exam_rules import roi_problem
from apps.tk.controllers.practice_checks import (
    parse_nonneg_finite_float,
    validate_deduction_config,
)

EXAM_SCORING_MODE_LABELS: dict[str, str] = {
    "rules_only": "纯规则扣分",
    "hybrid": "模板 + 规则加权",
    "template_only": "仅模板打分",
}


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


def _bounded_number(
    raw: object, *, field_name: str, min_val: float = 0.0, max_val: float = 100.0
) -> float:
    parsed = parse_nonneg_finite_float(
        raw, allow_blank=False, field_name=field_name, max_val=max_val
    )
    assert parsed is not None
    if parsed < min_val:
        raise ValueError(f"{field_name}必须在 {min_val:g}～{max_val:g} 之间")
    return parsed


def normalize_actions_order(actions: Iterable[str]) -> tuple[str, ...]:
    """按系统动作目录校验并保序去重，拒绝未登记的动作 ID。"""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in actions:
        act = str(raw).strip()
        if not act:
            continue
        if act not in ev.ACTIONS:
            raise ValueError(f"不支持的考试动作：{act}")
        if act not in seen:
            seen.add(act)
            cleaned.append(act)
    return tuple(cleaned)


def template_requirement_summary(actions: Sequence[str], scoring_mode: str) -> tuple[bool, str]:
    """计算当前配置是否必须绑定模板及清晰中文提示（单动作 + 纯规则扣分可免模板）。"""
    if not actions:
        return False, "请先勾选至少 1 个考试动作。"
    if len(actions) == 1 and scoring_mode == "rules_only":
        return False, "当前为单动作 + 纯规则扣分模式：免绑定模板，可直接开考。"
    if len(actions) >= 2 and scoring_mode == "rules_only":
        return (
            True,
            "当前为多动作连打（纯规则扣分）：须为每个已选动作绑定至少 1 侧模板以切分动作窗口。",
        )
    if scoring_mode == "template_only":
        return True, "当前为仅模板打分模式：每个已选动作须至少绑定正面或侧面 1 个可用模板。"
    return True, "当前为模板 + 规则加权模式：每个已选动作须至少绑定正面或侧面 1 个可用模板。"


def action_sequence_summary(actions: Sequence[str]) -> str:
    """将已选考试动作格式化为「单动作」或「多动作连打」提示文案。"""
    if not actions:
        return "尚未选择考试动作（请至少勾选 1 项）"
    labels = [ev.ACTIONS.get(act, act) for act in actions]
    if len(labels) == 1:
        return f"当前模式：单动作（{labels[0]}）"
    return f"当前模式：多动作连打（共 {len(labels)} 项：{' → '.join(labels)}）"


def parse_weight_percent(raw: object, *, field_name: str = "权重比例") -> float:
    """解析 0～100 百分比权重输入。"""
    return _bounded_number(raw, field_name=field_name, min_val=0.0, max_val=100.0)


def weight_pair_from_similarity_percent(sim_percent: object) -> tuple[float, float]:
    """由相似度百分比（0～100）计算和为 1.0 的 ``(similarity_weight, rule_weight)``。"""
    pct = parse_weight_percent(sim_percent, field_name="相似度权重占比")
    sim_w = round(pct / 100.0, 4)
    return sim_w, round(1.0 - sim_w, 4)


def normalize_hybrid_weights(similarity_weight: object, rule_weight: object) -> tuple[float, float]:
    """校验并归一化混合评分权重，保证非负、有限且不全为 0。"""
    sim_w = parse_nonneg_finite_float(similarity_weight, allow_blank=False, field_name="相似度权重")
    rule_w = parse_nonneg_finite_float(rule_weight, allow_blank=False, field_name="规则权重")
    assert sim_w is not None and rule_w is not None
    total = sim_w + rule_w
    if total <= 0.0:
        raise ValueError("混合评分模式下相似度权重与规则权重不能同时为 0")
    return sim_w / total, rule_w / total


def validate_template_file(path: Path | str) -> Path:
    """按 ``EXAM_POOL`` 契约校验 ``.npz`` 模板文件，失败抛出带中文原因的 ``ValueError``。"""
    if isinstance(path, bool) or not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("请选择有效的 .npz 模板文件")
    try:
        return ev.scoring.check_template(Path(str(path).strip()))
    except ev.TemplateError as exc:
        raise ValueError(exc.message) from exc


def parse_timing_config(raw_values: Mapping[str, object] | ExamSessionConfig) -> ExamSessionConfig:
    """校验 5 个高级节拍参数并返回 ``ExamSessionConfig``。"""
    src = (
        {s.attr: getattr(raw_values, s.attr) for s in TIMING_FIELD_SPECS}
        if isinstance(raw_values, ExamSessionConfig)
        else raw_values
    )
    return ExamSessionConfig(
        **{
            s.attr: _bounded_number(
                src.get(s.attr, s.default),
                field_name=s.label,
                min_val=s.min_value,
                max_val=s.max_value,
            )
            for s in TIMING_FIELD_SPECS
        }
    )


def validate_roi_tuple(raw: Sequence[object]) -> tuple[float, float, float, float]:
    """校验归一化 ROI 四元组 ``(x0, y0, x1, y1)`` 并给出清晰中文错误。"""
    if len(raw) != 4:
        raise ValueError("站位 ROI 必须包含 x0、y0、x1、y1 四个坐标")
    coords = tuple(
        _bounded_number(v, field_name=f"ROI {lab}", min_val=0.0, max_val=1.0)
        for v, lab in zip(raw, ("x0", "y0", "x1", "y1"))
    )
    problem = roi_problem(coords)
    if problem:
        raise ValueError(f"站位 ROI 无效：{problem}")
    return coords  # type: ignore[return-value]


def _serialize_templates(
    templates: Mapping[str, ev.ActionTemplateBinding],
) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for action, binding in templates.items():
        entry = {
            view: str(path)
            for view, path in (("front", binding.front_template), ("side", binding.side_template))
            if path is not None
        }
        if entry:
            out[action] = entry
    return out


def _validate_deduction_map(
    default_deduction: object, rule_deductions: Mapping[str, object] | None
) -> tuple[float, dict[str, float]]:
    if any(not isinstance(cid, str) or not cid.strip() for cid in (rule_deductions or {})):
        raise ValueError("单项扣分配置包含空的检查项 ID")
    default_val, cleaned = validate_deduction_config(default_deduction, rule_deductions)
    if default_val > 100.0 or any(pts > 100.0 for pts in cleaned.values()):
        raise ValueError("扣分值必须在 0～100 之间")
    return default_val, cleaned


class ExamSetupController:
    """考试配置与共享规则的读写、模板校验、高级节拍与 ROI 持久化控制器。"""

    def __init__(self, store: fd.PreferenceStore | None = None) -> None:
        self.store = fd.PreferenceStore() if store is None else store

    def load_config(self) -> ev.ExamScoringConfig:
        """读取持久化偏好并组装为 ``ExamScoringConfig``。"""
        return ev.exam_scoring_config_from_prefs(self.store)

    def save_config(
        self, cfg: ev.ExamScoringConfig, *, strict: bool = True
    ) -> ev.ExamScoringConfig:
        """将考试评分配置（不含共享禁用检查项）原子写入偏好文件。"""
        mode: ev.ExamScoringMode = (
            cfg.scoring_mode if cfg.scoring_mode in ev.VALID_EXAM_SCORING_MODES else "hybrid"
        )
        if mode == "hybrid":
            sim_w, rule_w = normalize_hybrid_weights(cfg.similarity_weight, cfg.rule_weight)
        else:
            sim_parsed = parse_nonneg_finite_float(
                cfg.similarity_weight, allow_blank=False, field_name="相似度权重"
            )
            rule_parsed = parse_nonneg_finite_float(
                cfg.rule_weight, allow_blank=False, field_name="规则权重"
            )
            assert sim_parsed is not None and rule_parsed is not None
            sim_w, rule_w = sim_parsed, rule_parsed
        default_ded, ded_map = _validate_deduction_map(cfg.default_deduction, cfg.rule_deductions)
        templates_dict = {
            a: b
            for a, b in cfg.templates.items()
            if a in ev.ACTIONS and (b.front_template or b.side_template)
        }
        updated = ev.ExamScoringConfig(
            actions=normalize_actions_order(cfg.actions),
            stance=cfg.stance if cfg.stance in ev.STANCES else ev.DEFAULT_STANCE,
            scoring_mode=mode,
            similarity_weight=sim_w,
            rule_weight=rule_w,
            default_deduction=default_ded,
            rule_deductions=ded_map,
            disabled_checks=tuple(self.store.get(fd.PRACTICE_DISABLED_CHECKS)),
            templates=templates_dict,
        )
        self.store.update(
            {
                fd.EXAM_ACTIONS: updated.actions,
                fd.EXAM_STANCE: updated.stance,
                fd.EXAM_SCORING_MODE: updated.scoring_mode,
                fd.EXAM_SIMILARITY_WEIGHT: updated.similarity_weight,
                fd.EXAM_RULE_WEIGHT: updated.rule_weight,
                fd.EXAM_DEFAULT_DEDUCTION: updated.default_deduction,
                fd.EXAM_RULE_DEDUCTIONS: dict(updated.rule_deductions),
                fd.EXAM_ACTION_TEMPLATES: _serialize_templates(updated.templates),
            },
            strict=strict,
        )
        return updated

    def validate_config(self, cfg: ev.ExamScoringConfig | None = None) -> list[str]:
        """校验当前考试配置是否满足开考条件，返回中文错误列表。"""
        return ev.validate_exam_scoring_config(self.load_config() if cfg is None else cfg)

    def _update(
        self, base: ev.ExamScoringConfig | None = None, *, persist: bool = True, **changes: Any
    ) -> ev.ExamScoringConfig:
        updated = replace(self.load_config() if base is None else base, **changes)
        return self.save_config(updated) if persist else updated

    def set_actions(self, actions: Iterable[str], *, persist: bool = True) -> ev.ExamScoringConfig:
        return self._update(persist=persist, actions=normalize_actions_order(actions))

    def set_stance(self, stance: str, *, persist: bool = True) -> ev.ExamScoringConfig:
        if stance not in ev.STANCES:
            raise ValueError(f"左右式仅支持 left 或 right，当前为 {stance!r}")
        return self._update(persist=persist, stance=stance)

    def set_scoring_mode(self, mode: str, *, persist: bool = True) -> ev.ExamScoringConfig:
        if mode not in ev.VALID_EXAM_SCORING_MODES:
            raise ValueError(f"不支持的计分模式：{mode!r}")
        return self._update(persist=persist, scoring_mode=mode)

    def set_hybrid_weights(
        self, sim_percent: object, *, persist: bool = True
    ) -> ev.ExamScoringConfig:
        sim_w, rule_w = weight_pair_from_similarity_percent(sim_percent)
        return self._update(persist=persist, similarity_weight=sim_w, rule_weight=rule_w)

    def _set_action_template(
        self, action: str, view: str, path: Path | str | None, *, persist: bool = True
    ) -> ev.ExamScoringConfig:
        if action not in ev.ACTIONS:
            raise ValueError(f"不支持的考试动作：{action}")
        if view not in ("front", "side"):
            raise ValueError(f"模板视角仅支持 front 或 side，当前为 {view!r}")
        valid_path: Path | None = None
        if path is not None:
            view_label = "正面" if view == "front" else "侧面"
            try:
                valid_path = validate_template_file(path)
            except ValueError as exc:
                raise ValueError(f"「{ev.ACTIONS[action]}」{view_label}模板无效：{exc}") from exc
        base_cfg = self.load_config()
        templates = dict(base_cfg.templates)
        prev = templates.get(action, ev.ActionTemplateBinding(action))
        nf = valid_path if view == "front" else prev.front_template
        ns = valid_path if view == "side" else prev.side_template
        if nf is None and ns is None:
            templates.pop(action, None)
        else:
            templates[action] = ev.ActionTemplateBinding(
                action, front_template=nf, side_template=ns
            )
        return self._update(base_cfg, persist=persist, templates=templates)

    def bind_template(
        self, action: str, view: str, path: Path | str, *, persist: bool = True
    ) -> ev.ExamScoringConfig:
        """校验并绑定指定动作的正/侧 ``.npz`` 模板。"""
        if path is None:
            raise ValueError("模板路径不能为空")
        return self._set_action_template(action, view, path, persist=persist)

    def clear_template(
        self, action: str, view: str, *, persist: bool = True
    ) -> ev.ExamScoringConfig:
        """清除指定动作的正/侧模板绑定。"""
        return self._set_action_template(action, view, None, persist=persist)

    def save_shared_rules_and_deductions(
        self,
        disabled_ids: Iterable[str],
        default_deduction: float = ev.DEFAULT_EXAM_DEDUCTION,
        rule_deductions: Mapping[str, float] | None = None,
    ) -> ev.ExamScoringConfig:
        """同步保存共享规则开关 ``PRACTICE_DISABLED_CHECKS`` 与考试扣分配置，保证练考同标。"""
        default_val, ded_map = _validate_deduction_map(default_deduction, rule_deductions)
        cleaned_disabled = tuple(
            dict.fromkeys(s.strip() for s in disabled_ids if isinstance(s, str) and s.strip())
        )
        self.store.update(
            {
                fd.EXAM_DEFAULT_DEDUCTION: default_val,
                fd.EXAM_RULE_DEDUCTIONS: ded_map,
                fd.PRACTICE_DISABLED_CHECKS: cleaned_disabled,
            },
            strict=True,
        )
        return self.load_config()

    def load_timing(self) -> ExamSessionConfig:
        """读取 5 个高级节拍参数（非法持久化值安全回退默认）。"""
        raw = self.store.raw()
        values = {
            s.attr: (
                float(val)
                if math.isfinite(val := s.pref_key.read(raw)) and s.min_value <= val <= s.max_value
                else s.default
            )
            for s in TIMING_FIELD_SPECS
        }
        return ExamSessionConfig(**values)

    def save_timing(
        self, raw_values: Mapping[str, object] | ExamSessionConfig
    ) -> ExamSessionConfig:
        """校验并持久化 5 个高级节拍参数。"""
        cfg = parse_timing_config(raw_values)
        self.store.update(
            {spec.pref_key: float(getattr(cfg, spec.attr)) for spec in TIMING_FIELD_SPECS},
            strict=True,
        )
        return cfg

    def reset_timing(self) -> ExamSessionConfig:
        return self.save_timing(ExamSessionConfig())

    def load_roi(self) -> tuple[float, float, float, float]:
        return self.store.get(fd.EXAM_ROI)

    def save_roi(
        self, raw_roi: Sequence[object], *, rotate: int | None = None
    ) -> tuple[float, float, float, float]:
        roi = validate_roi_tuple(raw_roi)
        payload: dict[fd.PrefKey[Any], Any] = {fd.EXAM_ROI: roi}
        if rotate is not None:
            payload[fd.EXAM_ROI_ROTATE] = int(rotate)
        self.store.update(payload, strict=True)
        return roi
