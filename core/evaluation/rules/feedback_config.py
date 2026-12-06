"""练习评估参数的读取、48项判定阈值差量持久化与外部配置校验。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from core.evaluation.rules.rule_descriptions import RULES
from core.evaluation.rules.threshold_catalog import (
    RULE_THRESHOLD_SPECS,
    customized_rule_thresholds,
    default_threshold,
    validate_rule_threshold_values,
)
from core.evaluation.view_weights import check_front_weights
from core.foundation.atomic_io import atomic_write_json
from core.foundation.paths import repo_root

_NON_POSITIVE_ALLOWED = frozenset(
    {
        "front_weights",
        "pose_variant",
        "sample_fps",
        "elbow_raise",
        "punch_elbow_raise",
    }
)
_THRESHOLD_KEYS = frozenset(spec.key for spec in RULE_THRESHOLD_SPECS)
_CLOSE_TOL = 1e-9


def default_front_weights() -> dict:
    """各动作族、检查项的正面权重初值（工程初值，非准确率/概率；后续按教师标注的双摄样本标定）。"""
    return {
        "stance": {
            "default": 0.5,
            "stance_elbow": 0.2,
            "stance_knee": 0.2,
            "stance_rear_guard": 0.6,
        },
        "straight": {
            "default": 0.4,
            "guard_low": 0.7,
            "guard_elbow": 0.7,
            "shoulder_level": 0.7,
        },
        "hook": {
            "default": 0.6,
            "guard_low": 0.75,
            "guard_elbow": 0.7,
            "shoulder_level": 0.6,
        },
        "kick": {
            "default": 0.4,
            "guard_low": 0.65,
            "guard_elbow": 0.65,
            "foot_flexed": 0.15,
            "hip_turn": 0.7,
            "arm_swing": 0.6,
        },
    }


@dataclass(frozen=True)
class FeedbackConfig:
    """工程与动作规则配置，支持 48 项纯判定阈值通过 ``feedback_config.json`` 差量覆盖。"""

    sample_fps: float = 0.0  # 0=原帧率逐帧，不主动抽帧
    max_edge: int = 1920
    pose_variant: str = "full"
    min_valid: int = 3
    valid_ratio: float = 0.6
    trigger_ratio: float = 0.3
    motion_distance: float = 0.25  # 相对躯干长度
    guard_drop: float = 0.25
    guard_back: float = default_threshold("guard_back")
    shoulder_height: float = default_threshold(
        "shoulder_height"
    )  # 后手直拳齐肩高度差上限（与摆拳分列）
    elbow_raise: float = default_threshold(
        "elbow_raise"
    )  # 肘高于肩超过该值（躯干长度）即算抬肘；负值表示肘低于肩不足该距离即算抬肘
    torso_front_ratio: float = 0.75
    foot_angle: float = 145.0
    hip_rotation: float = 20.0
    fusion_support: float = 0.7
    phase_tolerance_seconds: float = 0.4  # 仅兼容旧配置；共享阶段覆盖改按真实采样时间逐次检查
    stance_window_seconds: float = 0.2
    min_motion_seconds: float = 0.06
    return_distance: float = 0.15
    max_gap_seconds: float = 0.10
    finish_window_seconds: float = 0.05
    fist_height: float = 0.08  # 仅兼容旧配置；拳肩齐平已改用 shoulder_height / hook_shoulder_height
    stance_width_min: float = default_threshold("stance_width_min")  # 较窄脚间距/较完整肩宽下限
    stance_width_max: float = default_threshold("stance_width_max")  # 较窄脚间距/较完整肩宽上限
    punch_elbow: float = default_threshold("punch_elbow")  # 每次直拳最伸展时的肘角下限（度）
    guard_wrist_height: float = 0.5  # 实战式护位：手腕不低于肩下 0.5 倍躯干长，排除直立垂手的帧
    guard_shoulder_drop: float = default_threshold(
        "guard_shoulder_drop"
    )  # 护手手腕低于同侧肩超过该值（躯干长度）算掉到肩膀以下（第二批样本标定）
    punch_drop: float = default_threshold(
        "punch_drop"
    )  # 出拳前手腕相对起始护位向下偏移（待独立错误样本验证）
    punch_pull: float = default_threshold("punch_pull")  # 出拳前手腕相对同侧肩向后偏移（躯干长度）
    punch_elbow_raise: float = default_threshold(
        "punch_elbow_raise"
    )  # 出拳前肘高于肩下0.1倍躯干长（侧面）
    punch_recovery: float = default_threshold(
        "punch_recovery"
    )  # 收回后手腕距口部上限（正面，躯干长度）
    pad_step_min_disp: float = default_threshold(
        "pad_step_min_disp"
    )  # 垫步后脚前推距离下限（侧面，躯干长度）
    pad_step_overtake_max: float = default_threshold(
        "pad_step_overtake_max"
    )  # 垫步末端后脚越前上限（允许并齐，躯干长度）
    pad_step_pause_max: float = default_threshold(
        "pad_step_pause_max"
    )  # 垫步落稳至起脚停顿上限（秒）
    kick_height_hip_margin: float = default_threshold(
        "kick_height_hip_margin"
    )  # 低鞭腿脚尖高过支撑腿髋容差（侧面，躯干长度）
    kick_height_knee_margin: float = default_threshold(
        "kick_height_knee_margin"
    )  # 低鞭腿脚尖低于支撑膝容差（侧面，躯干长度）
    kick_retract_max_x: float = default_threshold(
        "kick_retract_max_x"
    )  # 收腿落地前踝髋最小前伸上限（侧面，躯干长度）
    foot_flexed_min_angle: float = default_threshold(
        "foot_flexed_min_angle"
    )  # 踢腿脚背绷直锁定角下限（度）
    hip_turn_width_ratio: float = default_threshold(
        "hip_turn_width_ratio"
    )  # 正面翻胯两髋水平宽相对基线上限
    head_down_drop: float = default_threshold(
        "head_down_drop"
    )  # 低头鼻相对肩中点下压增量上限（侧面，躯干长度）
    body_lean_angle: float = default_threshold(
        "body_lean_angle"
    )  # 踢腿上体侧倾锁定角上限（正面，度）
    arm_swing_drop: float = default_threshold(
        "arm_swing_drop"
    )  # 同侧向下甩臂腕相对肩下伸下限（正面，躯干长度）
    arm_swing_min_angle: float = default_threshold(
        "arm_swing_min_angle"
    )  # 同侧向下甩臂伸展角下限（正面，度）
    kick_guard_drop_side: float = default_threshold(
        "kick_guard_drop_side"
    )  # 上步前低鞭腿护手掉落阈值（侧面，躯干长度）
    kick_guard_drop_front: float = default_threshold(
        "kick_guard_drop_front"
    )  # 原地后低鞭腿护手掉落阈值（正面，躯干长度）
    kick_guard_back_side: float = default_threshold(
        "kick_guard_back_side"
    )  # 上步前低鞭腿护肘后拉阈值（侧面，躯干长度）
    kick_guard_back_front: float = default_threshold(
        "kick_guard_back_front"
    )  # 原地后低鞭腿护肘后拉阈值（正面，躯干长度）
    kick_guard_elbow_flare: float = default_threshold(
        "kick_guard_elbow_flare"
    )  # 踢腿护手开肘大臂与躯干夹角锁定上限（正面，度）
    kick_guard_jaw_dist: float = default_threshold(
        "kick_guard_jaw_dist"
    )  # 原地后低鞭腿前手护颚腕口距上限（正面，躯干长度）
    hook_shoulder_height: float = default_threshold(
        "hook_shoulder_height"
    )  # 摆拳齐肩高度差上限（上身长）
    hook_bend_tight_ratio: float = default_threshold(
        "hook_bend_tight_ratio"
    )  # 摆拳打到瞬间腕在肘后小臂投影/大臂长上限（防弯太紧）
    hook_bend_straight_ratio: float = default_threshold(
        "hook_bend_straight_ratio"
    )  # 摆拳打到瞬间腕在肘前小臂投影/大臂长上限（防直臂甩大臂）
    hook_forearm_level_angle: float = default_threshold(
        "hook_forearm_level_angle"
    )  # 摆拳打到瞬间正面小臂与水平线夹角上限（度）
    hook_over_center_ratio: float = default_threshold(
        "hook_over_center_ratio"
    )  # 摆拳打到瞬间正面手腕越过两肩中点比例上限（倍肩宽）
    punch_unrecovered_hold_seconds: float = default_threshold(
        "punch_unrecovered_hold_seconds"
    )  # 出拳峰值后停在外面未收回时长上限（秒）
    combo_punch_pause_max: float = default_threshold(
        "combo_punch_pause_max"
    )  # 组合拳前后手衔接纯停顿空档上限（秒）
    trunk_sagittal_lean_angle: float = default_threshold(
        "trunk_sagittal_lean_angle"
    )  # 出拳侧面躯干相对竖直线前倾或后仰上限（度）
    punch_heel_lift_min: float = default_threshold(
        "punch_heel_lift_min"
    )  # 出拳打到瞬间发力脚相对基线提踵增量下限（躯干长度）
    step_feet_together_ratio: float = default_threshold(
        "step_feet_together_ratio"
    )  # 上步侧身帧两脚跟水平距相对侧肩宽下限（倍侧肩宽）
    step_late_landing_max: float = default_threshold(
        "step_late_landing_max"
    )  # 上步脚步落稳晚于出拳峰值时长上限（秒）
    step_follow_min_disp: float = default_threshold(
        "step_follow_min_disp"
    )  # 上步组合后脚向前跟步位移下限（躯干长度）
    step_overtake_max: float = default_threshold(
        "step_overtake_max"
    )  # 上步组合跟步后脚越过前脚上限（躯干长度）
    front_weights: dict = field(default_factory=default_front_weights)
    stance_elbow_min: float = default_threshold("stance_elbow_min")
    stance_elbow_max: float = default_threshold("stance_elbow_max")
    stance_rear_guard_max: float = default_threshold("stance_rear_guard_max")
    stance_knee_max: float = default_threshold("stance_knee_max")
    stance_torso_frontal_ratio: float = default_threshold("stance_torso_frontal_ratio")
    punch_level_deviation: float = default_threshold("punch_level_deviation")

    def __post_init__(self) -> None:
        for k, v in asdict(self).items():
            if k in _NON_POSITIVE_ALLOWED:
                continue
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v <= 0
            ):
                raise ValueError("规则参数必须是有限正数")
        if (
            isinstance(self.elbow_raise, bool)
            or not isinstance(self.elbow_raise, (int, float))
            or not math.isfinite(self.elbow_raise)
            or not -1 < self.elbow_raise < 1
        ):
            raise ValueError(
                "抬肘阈值必须在-1～1倍躯干长之间（负值表示肘低于肩不足该距离即算抬肘）"
            )
        if (
            isinstance(self.punch_elbow_raise, bool)
            or not isinstance(self.punch_elbow_raise, (int, float))
            or not math.isfinite(self.punch_elbow_raise)
            or not -1 < self.punch_elbow_raise < 1
        ):
            raise ValueError("出拳前抬肘阈值必须在-1～1倍躯干长之间")
        if (
            isinstance(self.sample_fps, bool)
            or not isinstance(self.sample_fps, (int, float))
            or not math.isfinite(self.sample_fps)
            or not 0 <= self.sample_fps <= 60
            or self.max_edge < 64
            or self.min_valid < 2
            or isinstance(self.min_valid, bool)
            or not isinstance(self.min_valid, int)
        ):
            raise ValueError("采样频率为0（逐帧）或不超过60，分辨率至少64，有效帧数至少2")
        if self.pose_variant not in {"lite", "full", "heavy"}:
            raise ValueError("模型只能选择lite/full/heavy")
        if self.return_distance >= self.motion_distance:
            raise ValueError("回收阈值必须小于动作起动阈值")
        if self.stance_width_min >= self.stance_width_max:
            raise ValueError("站距下限必须小于上限")
        if not 0 < self.stance_elbow_min < self.stance_elbow_max <= 180:
            raise ValueError("站姿肘角须满足 0° < 下限 < 上限 <= 180°")
        if self.stance_knee_max >= 180 or self.punch_level_deviation >= 90:
            raise ValueError("膝角上限须小于180°，齐肩余量须小于90°")
        if any(
            v > 180
            for v in (
                self.punch_elbow,
                self.foot_flexed_min_angle,
                self.arm_swing_min_angle,
                self.kick_guard_elbow_flare,
            )
        ):
            raise ValueError("关节夹角阈值不能超过180°")
        if any(
            v >= 90
            for v in (
                self.body_lean_angle,
                self.trunk_sagittal_lean_angle,
                self.hook_forearm_level_angle,
            )
        ):
            raise ValueError("倾角阈值须小于90°")
        if self.stance_torso_frontal_ratio <= 0:
            raise ValueError("实战式肩宽投影比必须大于0")
        if self.valid_ratio > 1 or self.trigger_ratio > 1:
            raise ValueError("比例参数不能大于1")
        if not 0.5 < self.fusion_support <= 1:
            raise ValueError("融合支持阈值必须大于0.5且不超过1")
        check_front_weights(
            self.front_weights,
            {*RULES, "guard_low", "guard_recover", "stance_head", "vertical_fist"},
        )


def feedback_config_path() -> Path:
    """练习与规则阈值配置文件 ``feedback_config.json`` 的唯一路径入口。"""
    return repo_root() / "feedback_config.json"


def _read_raw_feedback_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise ValueError("配置应为JSON对象")
        return dict(values)
    except ValueError as exc:
        raise ValueError(f"学生练习配置无效：{path}；{exc}") from exc


def load_feedback_config() -> FeedbackConfig:
    """练习 profile 的阈值：``feedback_config_path()`` 存在时按其字段覆盖默认值。"""
    path = feedback_config_path()
    values = _read_raw_feedback_config(path)
    if not values:
        return FeedbackConfig()
    try:
        return FeedbackConfig(**values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"学生练习配置无效：{path}；{exc}") from exc


def diff_rule_thresholds(
    cfg: FeedbackConfig | Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """返回相对默认值发生变化的阈值键及当前内部值。"""
    effective = load_feedback_config() if cfg is None else cfg
    return {
        key: current for key, (current, _default) in customized_rule_thresholds(effective).items()
    }


def _commit_feedback_payload(path: Path, payload: dict[str, Any]) -> FeedbackConfig:
    try:
        result = FeedbackConfig(**payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"学生练习配置无效：{path}；{exc}") from exc
    if not payload:
        path.unlink(missing_ok=True)
        return result
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload, trailing_newline=True)
    return result


def _load_preserved_manual_keys(path: Path, *, ignore_invalid: bool) -> dict[str, Any]:
    try:
        existing = _read_raw_feedback_config(path)
    except ValueError:
        if not ignore_invalid:
            raise
        return {}
    return {k: v for k, v in existing.items() if k not in _THRESHOLD_KEYS}


def save_rule_threshold_overrides(
    overrides: Mapping[str, float],
    *,
    overwrite_invalid: bool = False,
) -> FeedbackConfig:
    """校验阈值并差量写入 ``feedback_config.json``；默认遇损坏文件报错，确认后可覆盖修复。"""
    validated = validate_rule_threshold_values(overrides)
    path = feedback_config_path()
    preserved = _load_preserved_manual_keys(path, ignore_invalid=overwrite_invalid)
    diff_overrides = {
        spec.key: float(validated[spec.key])
        for spec in RULE_THRESHOLD_SPECS
        if spec.key in validated
        and not math.isclose(
            validated[spec.key],
            spec.default_internal,
            rel_tol=_CLOSE_TOL,
            abs_tol=_CLOSE_TOL,
        )
    }
    try:
        return _commit_feedback_payload(path, {**preserved, **diff_overrides})
    except ValueError:
        if not overwrite_invalid or not preserved:
            raise
        return _commit_feedback_payload(path, diff_overrides)


def reset_rule_threshold_overrides(*, force: bool = False) -> FeedbackConfig:
    """清除全部 48 项可调阈值覆盖；``force=True`` 时在损坏或含非法非阈值键时直接删除文件。"""
    path = feedback_config_path()
    preserved = _load_preserved_manual_keys(path, ignore_invalid=force)
    try:
        return _commit_feedback_payload(path, preserved)
    except ValueError:
        if not force:
            raise
        path.unlink(missing_ok=True)
        return FeedbackConfig()
