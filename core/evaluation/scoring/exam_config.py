# -*- coding: utf-8 -*-
"""考试评分配置与动作模板绑定模型及约束校验（不依赖视频推理，供配置持久化、考前校验与评分解耦共用）。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import inspect
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from core.evaluation.action_catalog import ACTIONS, STANCES, action_definition
from core.evaluation.rule_checks import ACTION_BY_NAME
from core.evaluation.rules.sanda_v5 import (
    FeedbackConfig,
    load_feedback_config,
    select_practice_checks,
)
from core.evaluation.templates import (
    EXAM_POOL,
    TemplateError,
    TemplateStore,
    base_action_name,
    load_template,
)
from core.foundation.jsonable import to_jsonable
from core.foundation.prefs import (
    EXAM_ACTIONS,
    EXAM_ACTION_TEMPLATES,
    EXAM_DEFAULT_DEDUCTION,
    EXAM_RULE_DEDUCTIONS,
    EXAM_RULE_WEIGHT,
    EXAM_SCORING_MODE,
    EXAM_SIMILARITY_WEIGHT,
    EXAM_STANCE,
    PRACTICE_DISABLED_CHECKS,
    PreferenceStore,
)

ExamScoringMode = Literal["rules_only", "hybrid", "template_only"]
VALID_EXAM_SCORING_MODES: tuple[str, ...] = ("rules_only", "hybrid", "template_only")
TEMPLATE_LAYOUT = "pose33_v3"
DEFAULT_EXAM_DEDUCTION: float = 5.0


def is_finite_nonneg_number(value: Any) -> bool:
    """判断入参是否为非布尔的有限非负实数（兼容 numpy 标量）。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and numeric >= 0.0


def validate_finite_number(
    value: Any,
    label: str,
    *,
    min_value: float = 0.0,
    max_value: float | None = None,
) -> float:
    """校验非布尔有限数值及可选闭区间 ``[min_value, max_value]``，非法抛 ``ValueError``。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{label} 必须为数字")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} 必须为有限数字")
    if max_value is not None and (numeric < min_value or numeric > max_value):
        raise ValueError(f"{label} 必须在 {min_value:g}～{max_value:g} 之间")
    if numeric < min_value:
        raise ValueError(f"{label} 不能小于 {min_value:g}")
    return numeric


def validate_deduction_value(value: Any, label: str = "扣分值") -> float:
    """校验单条扣分值为 ``0～100`` 的有限非负数字。"""
    return validate_finite_number(value, label, min_value=0.0, max_value=100.0)


def validate_deduction_map(rule_deductions: Mapping[str, float] | None) -> dict[str, float]:
    """校验并规范化检查项扣分覆盖映射。"""
    if not rule_deductions:
        return {}
    out: dict[str, float] = {}
    for check_id, points in rule_deductions.items():
        if not isinstance(check_id, str) or not check_id.strip():
            raise ValueError("rule_deductions 包含空的检查项 ID")
        out[check_id.strip()] = validate_deduction_value(points, f"检查项 {check_id} 扣分值")
    return out


def check_template(path: Path | str) -> Path:
    """按 ``EXAM_POOL`` 契约校验单个模板，返回 Path；违规抛 ``TemplateError``。"""
    load_template(Path(path), EXAM_POOL)
    return Path(path)


def usable_template(path: Path | str | None) -> Path | None:
    """模板路径可用则返回规范化 Path，否则 None（缺文件、无效都视为未填入）。"""
    usable = TemplateStore(EXAM_POOL).usable([path])
    return usable[0] if usable else None


def check_pair(front_path: Path, side_path: Path) -> None:
    """正式路径：正/侧模板必须都可用且布局一致。"""
    front = load_template(Path(front_path), EXAM_POOL)
    side = load_template(Path(side_path), EXAM_POOL)
    front_layout = str(front.raw_meta.get("feature_layout") or "") or TEMPLATE_LAYOUT
    side_layout = str(side.raw_meta.get("feature_layout") or "") or TEMPLATE_LAYOUT
    if front_layout != side_layout or front_layout != TEMPLATE_LAYOUT:
        raise TemplateError(
            "template_incompatible",
            f"正侧模板布局不兼容：front={front_layout or '?'} side={side_layout or '?'}",
        )


def usable_pools(front: Iterable | None, side: Iterable | None) -> tuple[list[Path], list[Path]]:
    """多模板池：各自过滤出可用模板（保序去重，单个坏模板跳过不整体失败）；两池都空抛 ``template_missing``。"""
    store = TemplateStore(EXAM_POOL)
    front_ok, side_ok = store.usable(front or []), store.usable(side or [])
    if not front_ok and not side_ok:
        raise TemplateError(
            "template_missing",
            "正/侧模板池均为空或不可用（需 heavy + pose33_v3）。请在主界面「录制」区至少为一侧添加模板。",
        )
    return front_ok, side_ok


def _opt_path(value: Path | str | None) -> Path | None:
    if value is None:
        return None
    if isinstance(value, (Path, str)) and not isinstance(value, bool):
        text = str(value).strip()
        return Path(text) if text else None
    raise TypeError(f"模板路径必须为 Path/str/None，实际 {type(value).__name__}")


@dataclass(frozen=True)
class ActionTemplateBinding:
    """单个考试动作的正/侧标准模板绑定。"""

    action: str
    front_template: Path | None = None
    side_template: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", str(self.action).strip())
        object.__setattr__(self, "front_template", _opt_path(self.front_template))
        object.__setattr__(self, "side_template", _opt_path(self.side_template))


def _coerce_binding(action: str, raw: Any) -> ActionTemplateBinding:
    if isinstance(raw, ActionTemplateBinding):
        if raw.action == action:
            return raw
        return ActionTemplateBinding(action, raw.front_template, raw.side_template)
    if isinstance(raw, Mapping):
        return ActionTemplateBinding(action, raw.get("front"), raw.get("side"))
    raise TypeError(f"动作 {action!r} 的模板绑定必须是 ActionTemplateBinding 或映射")


def _coerce_templates(raw: Any) -> dict[str, ActionTemplateBinding]:
    if not raw:
        return {}
    if isinstance(raw, Mapping):
        return {
            str(act).strip(): _coerce_binding(str(act).strip(), binding)
            for act, binding in raw.items()
            if str(act).strip()
        }
    if isinstance(raw, Iterable) and not isinstance(raw, (str, bytes)):
        out: dict[str, ActionTemplateBinding] = {}
        for item in raw:
            if not isinstance(item, ActionTemplateBinding):
                raise TypeError("templates 序列元素必须为 ActionTemplateBinding")
            if item.action:
                out[item.action] = item
        return out
    raise TypeError("templates 必须为字典或 ActionTemplateBinding 序列")


def _coerce_actions(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)):
        raise TypeError("actions 必须为动作 ID 序列，不能传入单个字符串")
    return tuple(str(item).strip() for item in raw if str(item).strip())


def _coerce_disabled(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)):
        raise TypeError("disabled_checks 必须为检查项 ID 序列")
    cleaned = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return tuple(dict.fromkeys(cleaned))


def _plain_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json_value(v) for v in value]
    return to_jsonable(value)


def _coerce_rule_config(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError(f"rule_config 必须为 Mapping 或 None，实际 {type(raw).__name__}")
    return _plain_json_value(raw)


def _has_bool_value(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, Mapping):
        return any(_has_bool_value(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_bool_value(v) for v in value)
    return False


def exam_rule_config_from_snapshot(snapshot: Mapping[str, Any]) -> FeedbackConfig:
    """将可序列化规则阈值字典恢复为 ``FeedbackConfig``；字段或约束非法时抛出 ``ValueError``。"""
    if not isinstance(snapshot, Mapping):
        raise ValueError("规则配置快照必须为映射对象")
    plain = _plain_json_value(snapshot)
    if _has_bool_value(plain):
        raise ValueError("规则配置快照包含无效布尔值")
    try:
        return FeedbackConfig(**plain)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"规则配置快照无效：{exc}") from exc


def normalize_rule_config_snapshot(raw: Any) -> dict[str, Any] | None:
    """校验规则配置快照映射并转换为纯 JSON 字典（保留显式覆盖键）。"""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("exam_config.rule_config 必须是 Mapping")
    exam_rule_config_from_snapshot(raw)
    return _plain_json_value(raw)


def freeze_exam_rule_config(
    cfg: ExamScoringConfig, rule_cfg: FeedbackConfig | None = None
) -> ExamScoringConfig:
    """在非纯模板模式下冻结生效规则阈值快照到 ``ExamScoringConfig.rule_config``；已有快照时原样返回。"""
    if cfg.scoring_mode == "template_only" or cfg.rule_config is not None:
        return cfg
    if rule_cfg is not None and not isinstance(rule_cfg, FeedbackConfig):
        raise TypeError(f"rule_cfg 必须为 FeedbackConfig 或 None，实际 {type(rule_cfg).__name__}")
    resolved = load_feedback_config() if rule_cfg is None else rule_cfg
    return replace(cfg, rule_config=_plain_json_value(asdict(resolved)))


def resolve_exam_rule_config(
    exam_config: ExamScoringConfig,
    *,
    pose_variant: str,
    loader: Callable[[], FeedbackConfig] = load_feedback_config,
) -> FeedbackConfig | None:
    """按考试配置解析生效规则阈值：纯模板返回 None，有快照则恢复快照，否则实时加载。"""
    if exam_config.scoring_mode == "template_only":
        return None
    if exam_config.rule_config is not None:
        rule_cfg = exam_rule_config_from_snapshot(exam_config.rule_config)
    else:
        try:
            rule_cfg = loader()
        except ValueError as exc:
            raise ValueError(str(exc)) from None
    return replace(rule_cfg, pose_variant=pose_variant)


def exam_rule_snapshot_payload(
    exam_config: ExamScoringConfig, rule_cfg: FeedbackConfig | None
) -> dict[str, Any] | None:
    """生成写入 ``exam_scoring['rule_config']`` 的可序列化规则阈值快照字典。"""
    if exam_config.scoring_mode == "template_only" or rule_cfg is None:
        return None
    snapshot = (
        dict(exam_config.rule_config) if exam_config.rule_config is not None else asdict(rule_cfg)
    )
    return to_jsonable(snapshot)


@dataclass(frozen=True)
class ExamScoringConfig:
    """考试评分配置：动作序列、左右式、计分模式、权重、扣分值、共享禁用检查项、模板绑定与规则快照。"""

    actions: tuple[str, ...] = ()
    stance: str = "left"
    scoring_mode: ExamScoringMode = "hybrid"
    similarity_weight: float = 0.4
    rule_weight: float = 0.6
    default_deduction: float = DEFAULT_EXAM_DEDUCTION
    rule_deductions: Mapping[str, float] = field(default_factory=dict)
    disabled_checks: tuple[str, ...] = ()
    templates: Mapping[str, ActionTemplateBinding] = field(default_factory=dict)
    rule_config: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "actions", _coerce_actions(self.actions))
        stance_val = self.stance.strip() if isinstance(self.stance, str) else self.stance
        object.__setattr__(self, "stance", stance_val)
        mode_val = (
            self.scoring_mode.strip() if isinstance(self.scoring_mode, str) else self.scoring_mode
        )
        object.__setattr__(self, "scoring_mode", mode_val)
        object.__setattr__(self, "rule_deductions", dict(self.rule_deductions or {}))
        object.__setattr__(self, "disabled_checks", _coerce_disabled(self.disabled_checks))
        object.__setattr__(self, "templates", _coerce_templates(self.templates))
        object.__setattr__(self, "rule_config", _coerce_rule_config(self.rule_config))


def _is_valid_deduction(value: Any) -> bool:
    return is_finite_nonneg_number(value) and float(value) <= 100.0


def _validate_actions_and_stance(cfg: ExamScoringConfig, errors: list[str]) -> None:
    if not cfg.actions:
        errors.append("请至少选择 1 个考试动作")
    else:
        invalid = [act for act in cfg.actions if act not in ACTIONS]
        if invalid:
            errors.append("存在不支持的考试动作：" + "、".join(invalid))
        if len(set(cfg.actions)) != len(cfg.actions):
            errors.append("考试动作列表中存在重复动作")
    if cfg.stance not in STANCES:
        errors.append(f"左右式仅支持 left 或 right，当前为 {cfg.stance!r}")


def _validate_mode_weights_and_deductions(cfg: ExamScoringConfig, errors: list[str]) -> None:
    if cfg.scoring_mode not in VALID_EXAM_SCORING_MODES:
        errors.append(
            f"计分模式仅支持 {'/'.join(VALID_EXAM_SCORING_MODES)}，当前为 {cfg.scoring_mode!r}"
        )
    sim_ok = is_finite_nonneg_number(cfg.similarity_weight)
    rule_ok = is_finite_nonneg_number(cfg.rule_weight)
    if not sim_ok:
        errors.append("相似度权重必须为非负有限数字")
    if not rule_ok:
        errors.append("规则权重必须为非负有限数字")
    if (
        cfg.scoring_mode == "hybrid"
        and sim_ok
        and rule_ok
        and (float(cfg.similarity_weight) + float(cfg.rule_weight)) <= 0.0
    ):
        errors.append("混合评分模式下相似度权重与规则权重不能同时为 0")
    if not _is_valid_deduction(cfg.default_deduction):
        errors.append("默认扣分值必须在 0～100 分之间")
    for check_id, pts in cfg.rule_deductions.items():
        if not isinstance(check_id, str) or not check_id.strip():
            errors.append("单项扣分覆盖配置包含空的检查项 ID")
        elif not _is_valid_deduction(pts):
            errors.append(f"检查项 {check_id} 的扣分值必须在 0～100 分之间")


def validate_exam_scoring_config(cfg: ExamScoringConfig) -> list[str]:
    """校验考试评分配置；返回错误描述列表，空列表表示合法。"""
    errors: list[str] = []
    _validate_actions_and_stance(cfg, errors)
    _validate_mode_weights_and_deductions(cfg, errors)
    valid_actions = list(dict.fromkeys(act for act in cfg.actions if act in ACTIONS))
    needs_templates = len(cfg.actions) >= 2 or cfg.scoring_mode in ("hybrid", "template_only")
    if needs_templates:
        for act in valid_actions:
            binding = cfg.templates.get(act)
            front_ok = usable_template(binding.front_template) if binding is not None else None
            side_ok = usable_template(binding.side_template) if binding is not None else None
            if front_ok is None and side_ok is None:
                errors.append(
                    f"动作「{ACTIONS[act]}」至少需要绑定正面或侧面其中一个可用模板（heavy + pose33_v3）"
                )
    if cfg.scoring_mode != "template_only" and cfg.stance in STANCES:
        for act in valid_actions:
            try:
                select_practice_checks(act, cfg.stance, disabled_checks=cfg.disabled_checks)
            except ValueError:
                errors.append(f"动作「{ACTIONS[act]}」至少需要保留 1 个开启的检查项")
    if cfg.scoring_mode != "template_only" and cfg.rule_config is not None:
        try:
            exam_rule_config_from_snapshot(cfg.rule_config)
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def rule_action_for(name: str) -> str | None:
    """模板名（可带 ``_正面``/``_侧面`` 后缀）对应的规则目录动作；目录外的动作为 None。"""
    return ACTION_BY_NAME.get(base_action_name(name))


def resolve_pool_actions(
    templates: list[Path], action_overrides: Sequence[str | None] | None
) -> tuple[list[str], list[str | None]]:
    """把模板池映射为展示名列表与规则目录动作 ID 列表。"""
    if action_overrides is None:
        names = [Path(t).stem for t in templates]
        return names, [rule_action_for(n) for n in names]
    actions = list(action_overrides)
    names = [
        ACTIONS[act] if act is not None and act in ACTIONS else Path(t).stem
        for t, act in zip(templates, actions)
    ]
    return names, actions


def load_rule_cfg_for_exam(
    *, strict: bool, loader: Callable[[], FeedbackConfig] = load_feedback_config
) -> tuple[FeedbackConfig | None, str]:
    """读取规则配置；``strict=True`` 时配置异常直接抛错，否则降级返回错误信息。"""
    try:
        return loader(), ""
    except ValueError as exc:
        if strict:
            raise ValueError(str(exc)) from None
        return None, str(exc)


def collect_exam_template_items(
    exam_config: ExamScoringConfig,
) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """按 ``exam_config.actions`` 与 ``exam_config.templates`` 提取正/侧可用模板列表。"""
    front_items: list[tuple[str, Any]] = []
    side_items: list[tuple[str, Any]] = []
    for act in exam_config.actions:
        binding = exam_config.templates.get(act)
        if binding is None:
            continue
        front_tpl = usable_template(binding.front_template)
        side_tpl = usable_template(binding.side_template)
        if front_tpl is not None:
            front_items.append((act, front_tpl))
        if side_tpl is not None:
            side_items.append((act, side_tpl))
    return front_items, side_items


def exam_scoring_config_from_prefs(store: PreferenceStore | None = None) -> ExamScoringConfig:
    """从持久化偏好构造 ``ExamScoringConfig``（供工作流和 UI 共用）。"""
    target = PreferenceStore() if store is None else store
    raw = target.raw()
    raw_templates = EXAM_ACTION_TEMPLATES.read(raw)
    bindings = {
        act: ActionTemplateBinding(act, entry.get("front"), entry.get("side"))
        for act, entry in raw_templates.items()
    }
    mode = EXAM_SCORING_MODE.read(raw)
    scoring_mode: ExamScoringMode = mode if mode in VALID_EXAM_SCORING_MODES else "hybrid"  # type: ignore[assignment]
    return ExamScoringConfig(
        actions=EXAM_ACTIONS.read(raw),
        stance=EXAM_STANCE.read(raw),
        scoring_mode=scoring_mode,
        similarity_weight=EXAM_SIMILARITY_WEIGHT.read(raw),
        rule_weight=EXAM_RULE_WEIGHT.read(raw),
        default_deduction=EXAM_DEFAULT_DEDUCTION.read(raw),
        rule_deductions=EXAM_RULE_DEDUCTIONS.read(raw),
        disabled_checks=PRACTICE_DISABLED_CHECKS.read(raw),
        templates=bindings,
    )


def unit_score_to_percent(score: float) -> int:
    """将 ``[0.0, 1.0]`` 单位制综合分按统一取整规则换算为 ``[0, 100]`` 百分制整数分。"""
    return max(0, min(100, int(round(float(score) * 100.0))))


def normalized_exam_weights(
    scoring_mode: ExamScoringMode, similarity_weight: float, rule_weight: float
) -> tuple[float, float]:
    """按计分模式校验并归一化 ``(similarity_weight, rule_weight)``。"""
    if scoring_mode not in VALID_EXAM_SCORING_MODES:
        raise ValueError(f"不支持的计分模式：{scoring_mode!r}")
    sim_w = validate_finite_number(similarity_weight, "similarity_weight", min_value=0.0)
    rul_w = validate_finite_number(rule_weight, "rule_weight", min_value=0.0)
    if scoring_mode == "rules_only":
        return 0.0, 1.0
    if scoring_mode == "template_only":
        return 1.0, 0.0
    total = sim_w + rul_w
    if total <= 0.0:
        raise ValueError("hybrid 模式下 similarity_weight 与 rule_weight 不能同时为 0")
    return sim_w / total, rul_w / total


def per_rep_actions(actions: Sequence[str | None]) -> list[str]:
    """筛选并保序去重属于 ``per_repetition`` 逐次评分策略的动作列表。"""
    return list(
        dict.fromkeys(
            act
            for act in actions
            if act is not None and action_definition(act).scoring == "per_repetition"
        )
    )


def rep_windows(
    reps: list[tuple[float, float]], fps: float, *, margin_s: float = 0.5
) -> list[tuple[int, int]]:
    """各次时间 → 帧范围：前后最多放宽 ``margin_s``，在相邻两次之间的中点截断，避免重复匹配同一次动作。"""
    windows = [
        (max(0, int(round((start - margin_s) * fps))), int(round((end + margin_s) * fps)))
        for start, end in reps
    ]
    for i in range(1, len(windows)):
        boundary = int(round((reps[i - 1][1] + reps[i][0]) * fps / 2))
        prev_start, prev_end = windows[i - 1]
        start, end = windows[i]
        windows[i - 1] = (prev_start, min(prev_end, boundary - 1))
        windows[i] = (max(start, boundary), end)
    return windows


@dataclass(frozen=True)
class ExamPoolResult:
    """考试池与规则扣分/融合结果；保持既有兼容字段并携带结构化 ``exam_scoring``。"""

    front_score: float | None
    side_score: float | None
    combined_score: float | None
    combined_percent: int | None
    front_matches: tuple = ()
    side_matches: tuple = ()
    front_segment: tuple[int, int] | None = None
    side_segment: tuple[int, int] | None = None
    action_scores: tuple[dict, ...] = ()
    rule_checks: tuple[dict, ...] = ()
    rule_error: str = ""
    exam_scoring: dict[str, Any] | None = None


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg for p in sig.parameters.values()
    )


def call_compare(
    fn: Callable[..., Any],
    *args: Any,
    target_stance: str | None = None,
    view: str | None = None,
    builtin_fns: tuple[Callable[..., Any], ...] = (),
    **kwargs: Any,
) -> Any:
    """仅当 ``target_stance`` 非空（考试 v2 路径）时透传 ``target_stance`` 与 ``view``。"""
    if target_stance is not None:
        if fn in builtin_fns or _accepts_kwarg(fn, "target_stance"):
            kwargs["target_stance"] = target_stance
        if view is not None and (fn in builtin_fns or _accepts_kwarg(fn, "view")):
            kwargs["view"] = view
    return fn(*args, **kwargs)
