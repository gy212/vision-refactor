"""动作规则 48 项纯判定阈值的声明式目录、可读单位换算与合法性校验。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from core.evaluation.rules.feedback_config import FeedbackConfig

__all__ = [
    "ThresholdSpec",
    "RULE_THRESHOLD_SPECS",
    "RULE_THRESHOLD_DEFAULTS",
    "default_threshold",
    "threshold_spec",
    "threshold_groups",
    "validate_rule_threshold_values",
    "customized_rule_thresholds",
    "format_threshold_display",
]

TransformKind = Literal["identity", "percent", "neg_percent", "frontal_angle"]
_TOL = 1e-9
_DISPLAY_BOUND_TOL = 1e-7
_TIGHT_UNITS = frozenset({"°", "%"})
_SIGNED_ELBOW_KEYS = frozenset({"elbow_raise", "punch_elbow_raise"})
_TRANSFORMS: dict[str, TransformKind] = {
    "stance_torso_frontal_ratio": "frontal_angle",
    "elbow_raise": "neg_percent",
    "punch_elbow_raise": "neg_percent",
    "hip_turn_width_ratio": "percent",
    "hook_bend_tight_ratio": "percent",
    "hook_bend_straight_ratio": "percent",
}


def _check_finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} 必须是数字")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} 必须是有限数字")
    return num


@dataclass(frozen=True)
class ThresholdSpec:
    """单项可配置判定阈值的单一事实声明：分组、说明、安全范围与人机可读换算。"""

    key: str
    group: str
    group_label: str
    label: str
    description: str
    display_unit: str
    min_display: float
    max_display: float
    step: float
    digits: int
    default_internal: float
    scope_note: str
    transform: TransformKind = "identity"

    def to_display(self, internal: float) -> float:
        """将内部存储值换算为面向教师与用户的直观显示值。"""
        val = _check_finite_number(internal, self.label)
        if self.transform == "identity":
            return val
        if self.transform == "percent":
            return val * 100.0
        if self.transform == "neg_percent":
            return -val * 100.0
        if val <= 0.0:
            raise ValueError(f"{self.label} 的内部比值必须大于 0")
        return math.degrees(math.atan(1.0 / val))

    def from_display(self, display: float) -> float:
        """将界面输入的可读数值换算回内部判定阈值。"""
        val = _check_finite_number(display, self.label)
        if self.transform == "identity":
            return val
        if self.transform == "percent":
            return val / 100.0
        if self.transform == "neg_percent":
            return -val / 100.0
        if not 0.0 < val < 90.0:
            raise ValueError(f"{self.label} 必须在 0° 到 90° 之间")
        return 1.0 / math.tan(math.radians(val))


# (group_id, group_label, ((key, (label, unit, min_d, max_d, step, digits, default_int), scope, desc), ...))
_GROUPED_ROWS: tuple[tuple[str, str, tuple[tuple[Any, ...], ...]], ...] = (
    (
        "stance",
        "实战式（全12动作共用）",
        (
            (
                "stance_elbow_min",
                ("前手肘角下限", "°", 45.0, 125.0, 1.0, 0, 80.0),
                "全12动作实战式共用",
                "实战式前手大小臂最小夹角；调小允许前手折得更紧，调大要求架拳更舒展",
            ),
            (
                "stance_elbow_max",
                ("前手肘角上限", "°", 100.0, 175.0, 1.0, 0, 135.0),
                "全12动作实战式共用",
                "实战式前手大小臂最大夹角；调大允许前手伸得更直，调小要求保持微屈架势",
            ),
            (
                "stance_rear_guard_max",
                ("后手肘贴身距离上限", "倍上身长", 0.20, 1.00, 0.02, 2, 0.50),
                "全12动作实战式共用",
                "后手肘离同侧肩胯中点最大距离；调大放宽后肘张开幅度，调小要求更贴紧肋部",
            ),
            (
                "stance_knee_max",
                ("双膝伸直夹角上限", "°", 130.0, 179.5, 0.5, 1, 179.0),
                "实战式与全8个拳法动作共用",
                "保持微屈弹性的最大膝角；调大允许腿站得更直，调小要求屈膝更明显",
            ),
            (
                "stance_width_min",
                ("两脚站距下限", "倍肩宽", 0.30, 1.20, 0.05, 2, 0.70),
                "全12动作实战式共用",
                "双脚前后或左右最小有效间距；调小放宽窄站距，调大要求站得更开",
            ),
            (
                "stance_width_max",
                ("两脚站距上限", "倍肩宽", 0.90, 2.20, 0.05, 2, 1.35),
                "全12动作实战式共用",
                "双脚最大有效间距；调大放宽宽站步幅，调小防止两脚开得过大",
            ),
            (
                "stance_torso_frontal_ratio",
                ("最小侧身角", "°", 10.0, 60.0, 1.0, 0, math.sqrt(3.0)),
                "全12动作实战式共用（不影响上步并脚）",
                "胸口相对正前方的最小侧转角度；调大要求侧身更充分，调小允许站姿更偏正面",
            ),
        ),
    ),
    (
        "guard_punch",
        "拳法护手（直拳与摆拳共用）",
        (
            (
                "guard_shoulder_drop",
                ("护手掉肩上限", "倍上身长", 0.02, 0.40, 0.01, 2, 0.08),
                "全8个拳法动作共用",
                "护手腕低于同侧肩的最大允许下掉距离；调大放宽护手略低，调小要求举手护脸更稳",
            ),
            (
                "guard_back",
                ("护手肘后拉上限", "倍上身长", 0.05, 0.50, 0.01, 2, 0.18),
                "全8个拳法动作共用",
                "护手肘退到身体后方的最大允许距离；调大放宽收肘后撤，调小严控向后拉肘",
            ),
            (
                "elbow_raise",
                ("护手肘低于肩距离", "%", -50.0, 60.0, 1.0, 0, -0.18),
                "全8个拳法动作共用",
                "肘低于肩至少该比例上身长（负值表示高过肩部）；调大要求沉肘更低，调小放宽抬肘",
            ),
            (
                "punch_recovery",
                ("护手与回防护颚距上限", "倍上身长", 0.10, 0.70, 0.02, 2, 0.34),
                "实战式、后手直拳与后手摆拳共用",
                "护脸或打完收回时手腕离嘴边的最大距离；调大放宽护颚距离，调小要求更贴近下巴",
            ),
        ),
    ),
    (
        "guard_kick",
        "踢腿护手（低鞭腿变体）",
        (
            (
                "kick_guard_drop_side",
                ("前低鞭腿护手掉肩上限", "倍上身长", 0.05, 0.70, 0.01, 2, 0.35),
                "仅前低鞭腿（含上步前低鞭腿）",
                "前低鞭腿时后侧护手腕低于肩的最大允许距离；调大放宽掉手幅度，调小要求护手更高",
            ),
            (
                "kick_guard_drop_front",
                ("后低鞭腿护手掉肩上限", "倍上身长", 0.05, 0.70, 0.01, 2, 0.25),
                "仅后低鞭腿",
                "后低鞭腿时前侧护手腕低于肩的最大允许距离；调大放宽掉手幅度，调小要求护手更高",
            ),
            (
                "kick_guard_back_side",
                ("前低鞭腿护肘后拉上限", "倍上身长", 0.05, 0.60, 0.01, 2, 0.32),
                "仅前低鞭腿（含上步前低鞭腿）",
                "前低鞭腿时护手肘退到身体后方的最大距离；调大放宽后拉幅度，调小严控拉肘",
            ),
            (
                "kick_guard_back_front",
                ("后低鞭腿护肘后拉上限", "倍上身长", 0.05, 0.60, 0.01, 2, 0.18),
                "仅后低鞭腿",
                "后低鞭腿时护手肘退到身体后方的最大距离；调大放宽后拉幅度，调小严控拉肘",
            ),
            (
                "kick_guard_elbow_flare",
                ("踢腿护手开肘夹角上限", "°", 15.0, 85.0, 1.0, 0, 45.0),
                "全部3个低鞭腿动作共用",
                "踢腿时护手大臂与上身的最大张开夹角；调大放宽开肘角度，调小要求大臂更贴紧肋部",
            ),
            (
                "kick_guard_jaw_dist",
                ("后低鞭腿前手护颚距上限", "倍上身长", 0.10, 0.70, 0.02, 2, 0.34),
                "仅后低鞭腿",
                "后低鞭腿时前手腕离嘴边的最大距离；调大放宽护颚距离，调小要求前手更贴下巴",
            ),
        ),
    ),
    (
        "punch",
        "拳法发力与直/摆拳专项",
        (
            (
                "punch_drop",
                ("后手出拳前下沉上限", "倍上身长", 0.05, 0.45, 0.01, 2, 0.15),
                "后手直拳与后手摆拳共用",
                "后手起动前拳头相对护位向下预摆的最大距离；调大放宽沉手预摆，调小严控先掉手",
            ),
            (
                "punch_pull",
                ("后手出拳前后拉上限", "倍上身长", 0.05, 0.50, 0.01, 2, 0.22),
                "后手直拳与后手摆拳共用",
                "后手起动前手腕相对肩向后蓄力的最大距离；调大放宽后拉蓄力，调小严控拉手预摆",
            ),
            (
                "punch_unrecovered_hold_seconds",
                ("出拳峰值后未收时长上限", "秒", 0.15, 1.50, 0.05, 2, 0.45),
                "全8个拳法动作共用",
                "打到最远点后停在外面未收回的最长允许时间；调大允许停顿更久，调小要求打完更快收手",
            ),
            (
                "combo_punch_pause_max",
                ("前后手衔接停顿上限", "秒", 0.05, 1.00, 0.05, 2, 0.25),
                "全4个拳法组合动作共用",
                "组合拳前手收完到后手起动的最大空档时长；调大允许衔接稍慢，调小要求连贯更紧",
            ),
            (
                "punch_elbow",
                ("直拳打到时肘角下限", "°", 135.0, 179.0, 1.0, 0, 168.0),
                "前后手直拳及直拳组合共用",
                "直拳击打瞬间手臂伸直的最小肘角；调大要求手臂打得更直，调小放宽轻微留屈",
            ),
            (
                "punch_level_deviation",
                ("前手直拳齐肩夹角余量", "°", 3.0, 35.0, 1.0, 0, 15.0),
                "仅前手直拳（含直拳组合与上步直拳）",
                "前手直拳手臂与身体夹角偏离90°的允许幅度；调大放宽打高或打低，调小要求出拳更平直",
            ),
            (
                "shoulder_height",
                ("后手直拳齐肩高度差上限", "倍上身长", 0.05, 0.45, 0.01, 2, 0.17),
                "仅后手直拳（与摆拳齐肩分列）",
                "后手直拳击打瞬间手腕高于或低于肩的最大差值；调大放宽高度偏差，调小要求拳肩更齐平",
            ),
            (
                "punch_elbow_raise",
                ("后手直拳起动前肘低于肩", "%", -50.0, 60.0, 1.0, 0, -0.10),
                "仅后手直拳（含直拳组合与上步直拳）",
                "后手直拳发力前肘需低于肩至少该比例上身长（负值表示高过肩部）；调大严控先抬肘，调小放宽肘位",
            ),
            (
                "hook_shoulder_height",
                ("摆拳齐肩高度差上限", "倍上身长", 0.05, 0.45, 0.01, 2, 0.20),
                "仅前后手摆拳（与直拳齐肩分列）",
                "摆拳击打瞬间手腕高于或低于肩的最大差值；调大放宽拳头高低偏差，调小要求更与肩齐平",
            ),
            (
                "hook_bend_tight_ratio",
                ("摆拳小臂折紧投影上限", "%", 15.0, 95.0, 1.0, 0, 0.50),
                "前后手摆拳及摆拳组合共用",
                "手腕在肘后时小臂投影占大臂长的最大比例；调大放宽屈臂过紧，调小要求更接近直角",
            ),
            (
                "hook_bend_straight_ratio",
                ("摆拳小臂甩直投影上限", "%", 20.0, 120.0, 1.0, 0, 0.70),
                "前后手摆拳及摆拳组合共用",
                "手腕在肘前时小臂投影占大臂长的最大比例；调大允许摆臂更长，调小严防直臂大抡摆",
            ),
            (
                "hook_forearm_level_angle",
                ("摆拳小臂水平倾角上限", "°", 3.0, 35.0, 1.0, 0, 10.0),
                "前后手摆拳及摆拳组合共用",
                "正面看摆拳打到瞬间小臂相对水平线的最大倾角；调大放宽斜上或斜下摆击，调小要求端得更平",
            ),
            (
                "hook_over_center_ratio",
                ("摆拳越过中线比例上限", "倍肩宽", 0.05, 0.80, 0.05, 2, 0.30),
                "前后手摆拳及摆拳组合共用",
                "正面看拳头冲过两肩中点向对侧越界的最大距离；调大允许摆幅更大，调小要求及时刹在中线附近",
            ),
        ),
    ),
    (
        "posture",
        "姿态、转体与发力蹬转（跨动作共用）",
        (
            (
                "head_down_drop",
                ("动作时低头下压上限", "倍上身长", 0.010, 0.150, 0.005, 3, 0.030),
                "全8个拳法与3个低鞭腿动作共用",
                "鼻尖相对双肩中点比实战式下压的最大增量；调大放宽轻微低头，调小严控抬头目视前方",
            ),
            (
                "body_lean_angle",
                ("踢腿上体侧倾上限", "°", 10.0, 65.0, 1.0, 0, 35.0),
                "全部3个低鞭腿动作共用",
                "踢腿时正面双肩连线相对水平线的最大倾角；调大允许上身歪斜更多，调小要求上体更挺直",
            ),
            (
                "trunk_sagittal_lean_angle",
                ("出拳上体前倾后仰上限", "°", 3.0, 35.0, 1.0, 0, 10.0),
                "全8个拳法动作共用",
                "出拳时侧面躯干中线相对竖直线的最大倾角；调大允许前趴或后仰更多，调小要求上身更直立",
            ),
            (
                "hip_turn_width_ratio",
                ("翻胯两髋收窄上限", "%", 40.0, 98.0, 1.0, 0, 0.80),
                "全8个拳法与3个低鞭腿动作共用",
                "发力转腰时两髋水平宽度须收窄到实战式的该百分比以内；调大放宽转胯幅度，调小要求转得更充分",
            ),
            (
                "punch_heel_lift_min",
                ("出拳发力脚提踵下限", "倍上身长", 0.01, 0.25, 0.01, 2, 0.05),
                "全8个拳法动作共用",
                "打到瞬间发力脚脚跟相对实战式的最小抬高量；调大要求蹬转提跟更明显，调小放宽小幅度提跟",
            ),
        ),
    ),
    (
        "step",
        "上步步法（上步直拳与上步摆拳共用）",
        (
            (
                "step_feet_together_ratio",
                ("上步侧身并脚距下限", "倍侧肩宽", 0.30, 2.00, 0.05, 2, 1.00),
                "上步直拳与上步摆拳共用",
                "侧身帧下两脚跟前后水平距离的最小要求；调大要求前后步距更开，调小放宽脚步偏近",
            ),
            (
                "step_late_landing_max",
                ("脚步落稳滞后出拳上限", "秒", 0.05, 0.80, 0.05, 2, 0.20),
                "上步直拳与上步摆拳共用",
                "脚落稳晚于出拳峰值的最长允许时间；调大允许步慢手快略多，调小要求先落脚或拳脚齐到",
            ),
            (
                "step_follow_min_disp",
                ("跟步后脚前推下限", "倍上身长", 0.05, 0.80, 0.02, 2, 0.25),
                "上步直拳与上步摆拳共用",
                "前脚上步后后脚向前滑步跟进的最小位移；调大要求跟步幅度更大，调小放宽短距跟步",
            ),
            (
                "step_overtake_max",
                ("跟步后脚越前上限", "倍上身长", 0.01, 0.30, 0.01, 2, 0.02),
                "上步直拳与上步摆拳共用",
                "跟步落稳时后脚踝允许超过前脚踝的最大距离；调大放宽略微越前，调小严禁后脚抢到前脚前",
            ),
        ),
    ),
    (
        "kick",
        "低鞭腿与垫步专项",
        (
            (
                "pad_step_min_disp",
                ("垫步后脚前推下限", "倍上身长", 0.15, 0.90, 0.02, 2, 0.45),
                "仅上步前低鞭腿",
                "踢腿前垫步时后脚向前垫进的最小位移；调大要求垫步步幅更大，调小放宽小垫步",
            ),
            (
                "pad_step_overtake_max",
                ("垫步后脚越前上限", "倍上身长", 0.05, 0.50, 0.02, 2, 0.20),
                "仅上步前低鞭腿",
                "垫步末端后脚相对前脚的最大越前距离；调大允许踩得更靠前，调小要求最多与前脚并齐",
            ),
            (
                "pad_step_pause_max",
                ("垫步落稳后停顿上限", "秒", 0.15, 1.50, 0.05, 2, 0.60),
                "仅上步前低鞭腿",
                "后脚垫稳到起脚踢出之间的最长允许停顿；调大允许略作蓄力停顿，调小要求垫稳即踢",
            ),
            (
                "kick_height_hip_margin",
                ("踢高超支撑胯容差", "倍上身长", 0.01, 0.25, 0.01, 2, 0.06),
                "全部3个低鞭腿动作共用",
                "低鞭腿脚尖高过支撑腿胯部的最大允许余量；调大放宽踢得略高，调小严控压低在胯部以下",
            ),
            (
                "kick_height_knee_margin",
                ("踢高低支撑膝容差", "倍上身长", 0.01, 0.25, 0.01, 2, 0.08),
                "全部3个低鞭腿动作共用",
                "低鞭腿脚尖低于支撑腿膝盖的最大允许余量；调大放宽踢得偏低，调小要求起腿高度到位",
            ),
            (
                "kick_retract_max_x",
                ("收腿落地前最小前伸上限", "倍上身长", 0.10, 0.80, 0.02, 2, 0.40),
                "仅前低鞭腿（含上步前低鞭腿）",
                "踢后落地前脚踝还伸在胯前的最大距离；调大放宽不完全收腿，调小要求收腿回勾更充分",
            ),
            (
                "foot_flexed_min_angle",
                ("踢腿脚背绷直夹角下限", "°", 120.0, 178.0, 1.0, 0, 165.0),
                "全部3个低鞭腿动作共用",
                "踢腿时膝—踝—脚尖连线的最小夹角；调大要求脚背绷得更直，调小放宽轻度勾脚",
            ),
            (
                "arm_swing_drop",
                ("踢腿甩臂腕下伸下限", "倍上身长", 0.15, 0.80, 0.02, 2, 0.45),
                "全部3个低鞭腿动作共用",
                "踢腿同侧手腕相对肩向下甩开的最小距离；调大要求甩臂幅度和下垂更充分，调小放宽甩手幅度",
            ),
            (
                "arm_swing_min_angle",
                ("踢腿甩臂伸展角下限", "°", 80.0, 170.0, 1.0, 0, 115.0),
                "全部3个低鞭腿动作共用",
                "踢腿同侧向下甩臂时的最小肘角；调大要求甩臂伸展更直，调小放宽手臂略微弯曲",
            ),
        ),
    ),
)


def _build_specs() -> tuple[ThresholdSpec, ...]:
    items: list[ThresholdSpec] = []
    for group_id, group_label, rows in _GROUPED_ROWS:
        for key, meta, scope, desc in rows:
            label, unit, min_d, max_d, step, digits, default_int = meta
            items.append(
                ThresholdSpec(
                    key=key,
                    group=group_id,
                    group_label=group_label,
                    label=label,
                    description=desc,
                    display_unit=unit,
                    min_display=min_d,
                    max_display=max_d,
                    step=step,
                    digits=digits,
                    default_internal=default_int,
                    scope_note=scope,
                    transform=_TRANSFORMS.get(key, "identity"),
                )
            )
    return tuple(items)


RULE_THRESHOLD_SPECS: tuple[ThresholdSpec, ...] = _build_specs()
_SPEC_BY_KEY: dict[str, ThresholdSpec] = {spec.key: spec for spec in RULE_THRESHOLD_SPECS}
RULE_THRESHOLD_DEFAULTS: Mapping[str, float] = MappingProxyType(
    {spec.key: spec.default_internal for spec in RULE_THRESHOLD_SPECS}
)


def default_threshold(key: str) -> float:
    """按键名返回规则阈值的默认内部值；未知键名立即抛出 KeyError。"""
    return threshold_spec(key).default_internal


def threshold_spec(key: str) -> ThresholdSpec:
    """按键名返回对应的阈值声明规格；未知键名立即抛出 KeyError。"""
    if key not in _SPEC_BY_KEY:
        raise KeyError(f"未知的规则阈值项：{key!r}")
    return _SPEC_BY_KEY[key]


def threshold_groups() -> tuple[tuple[str, str, tuple[ThresholdSpec, ...]], ...]:
    """按产品分组顺序返回 ``(group_id, group_label, specs)`` 只读元组。"""
    grouped: dict[str, tuple[str, list[ThresholdSpec]]] = {}
    for spec in RULE_THRESHOLD_SPECS:
        if spec.group not in grouped:
            grouped[spec.group] = (spec.group_label, [])
        grouped[spec.group][1].append(spec)
    return tuple((gid, label, tuple(items)) for gid, (label, items) in grouped.items())


def validate_rule_threshold_values(values: Mapping[str, float]) -> dict[str, float]:
    """校验待保存/待生效的内部阈值映射（类型、有限数、安全范围与交叉约束）。"""
    if not isinstance(values, Mapping):
        raise ValueError("规则阈值配置必须是字典映射")
    validated: dict[str, float] = {}
    for key, raw_value in values.items():
        if key not in _SPEC_BY_KEY:
            raise ValueError(f"未知的规则阈值项：{key!r}")
        spec = _SPEC_BY_KEY[key]
        internal = _check_finite_number(raw_value, spec.label)
        display = spec.to_display(internal)
        if (
            display < spec.min_display - _DISPLAY_BOUND_TOL
            or display > spec.max_display + _DISPLAY_BOUND_TOL
        ):
            raise ValueError(
                f"{spec.label} 超出允许范围（{spec.min_display:g}～{spec.max_display:g} {spec.display_unit}）"
            )
        validated[key] = internal
    merged = {
        spec.key: validated.get(spec.key, spec.default_internal) for spec in RULE_THRESHOLD_SPECS
    }
    if merged["stance_elbow_min"] >= merged["stance_elbow_max"]:
        raise ValueError("实战式前手肘角下限必须小于上限")
    if merged["stance_width_min"] >= merged["stance_width_max"]:
        raise ValueError("实战式两脚站距下限必须小于上限")
    if merged["stance_knee_max"] >= 180.0:
        raise ValueError("双膝伸直夹角上限必须小于 180°")
    return validated


def customized_rule_thresholds(
    cfg: FeedbackConfig | Mapping[str, Any] | None,
) -> dict[str, tuple[float, float]]:
    """对比配置与默认值，返回 ``{key: (current_internal, default_internal)}`` 差异字典。"""
    if cfg is None:
        return {}
    is_mapping = isinstance(cfg, Mapping)
    diffs: dict[str, tuple[float, float]] = {}
    for spec in RULE_THRESHOLD_SPECS:
        if is_mapping:
            if spec.key not in cfg or cfg[spec.key] is None:
                continue
            raw = cfg[spec.key]
        else:
            raw = getattr(cfg, spec.key)
        current = _check_finite_number(raw, spec.label)
        if not math.isclose(current, spec.default_internal, rel_tol=_TOL, abs_tol=_TOL):
            diffs[spec.key] = (current, spec.default_internal)
    return diffs


def format_threshold_display(spec: ThresholdSpec, internal_value: float) -> str:
    """将内部阈值格式化为带中文单位的可读文本，如 ``80°``、``18%``、``0.34 倍上身长``。"""
    display = spec.to_display(internal_value)
    rounded = round(display, spec.digits)
    if abs(rounded) < 1e-9:
        rounded = 0.0
    if abs(display - rounded) < 1e-6:
        num_str = str(int(rounded)) if spec.digits == 0 else f"{rounded:.{spec.digits}f}"
    else:
        num_str = f"{display:g}"
    sep = "" if spec.display_unit in _TIGHT_UNITS else " "
    text = f"{num_str}{sep}{spec.display_unit}"
    if spec.key in _SIGNED_ELBOW_KEYS and display < -1e-6:
        return f"{text}（高过肩部）"
    return text
