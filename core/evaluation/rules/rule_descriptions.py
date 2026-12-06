"""检查标准的名称、身体部位、文字依据、已批准参数与两段式标准渲染。"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

DOC = "武术散打得分点.docx 表1"
SUMMARY = "扣分点说明功能需求汇总.md"
TEACHER_SOURCE = "教师确认 #33 issuecomment-6235417498；卷三第7题更正：后手必须收回下颚"
KICK_SOURCE = "低鞭腿动作规则标准 2026-11-14"
HOOK_STEP_SOURCE = "用户2026-11-22确认摆拳与公共步法/姿态/衔接规则标准"
USER_20261105_SOURCE = "用户2026-11-05逐项意见及核对回复"
USER_20261106_SOURCE = "用户2026-11-06确认报告动作正确并要求增加容错；docs/直拳容错调整_20261106.md"
USER_20261108_SOURCE = (
    "用户2026-11-08授权按样本调整站距、优先减少误报；docs/实战式站距调整_20261108.md"
)

PARAMS = {
    "elbow_raise": -0.18,
    "shoulder_height": 0.17,
    "punch_elbow": 168.0,
    "stance_elbow_min": 80.0,
    "stance_knee_max": 179.0,
    "stance_width_min": 0.7,
    "stance_width_max": 1.35,
    "punch_level_deviation": 15.0,
}

HOOK_GUARD_PARAMS = {
    "elbow_raise": PARAMS["elbow_raise"],
    "guard_shoulder_drop": 0.08,
    "guard_back": 0.18,
    "punch_drop": 0.15,
    "punch_pull": 0.22,
    "punch_recovery": 0.34,
}

HOOK_SHOULDER_PARAMS = {
    "shoulder_height": 0.20,
}

KICK_PARAMS = {
    "pad_step_min_disp": 0.45,
    "pad_step_overtake_max": 0.20,
    "pad_step_pause_max": 0.60,
    "kick_height_hip_margin": 0.06,
    "kick_height_knee_margin": 0.08,
    "kick_retract_max_x": 0.40,
    "foot_flexed_min_angle": 165.0,
    "hip_turn_width_ratio": 0.80,
    "head_down_drop": 0.030,
    "body_lean_angle": 35.0,
    "arm_swing_drop": 0.45,
    "arm_swing_min_angle": 115.0,
    "kick_guard_drop_side": 0.35,
    "kick_guard_drop_front": 0.25,
    "kick_guard_back_side": 0.32,
    "kick_guard_back_front": 0.18,
    "kick_guard_elbow_flare": 45.0,
    "kick_guard_jaw_dist": 0.34,
}

_DEFAULT_THRESHOLDS: dict[str, float] = {
    **PARAMS,
    **HOOK_GUARD_PARAMS,
    **KICK_PARAMS,
    "punch_elbow_raise": -0.10,
    "hook_bend_tight_ratio": 0.50,
    "hook_bend_straight_ratio": 0.70,
    "hook_forearm_level_angle": 10.0,
    "hook_over_center_ratio": 0.30,
    "punch_unrecovered_hold_seconds": 0.45,
    "combo_punch_pause_max": 0.25,
    "trunk_sagittal_lean_angle": 10.0,
    "punch_heel_lift_min": 0.05,
    "step_feet_together_ratio": 1.0,
    "step_late_landing_max": 0.20,
    "step_follow_min_disp": 0.25,
    "step_overtake_max": 0.02,
}

_SCALAR_FIELDS = frozenset(
    {
        "stance_elbow_min",
        "stance_knee_max",
        "kick_guard_elbow_flare",
        "body_lean_angle",
        "trunk_sagittal_lean_angle",
        "punch_elbow",
        "hook_forearm_level_angle",
        "foot_flexed_min_angle",
        "arm_swing_min_angle",
    }
)

_CONTEXT_CODES = frozenset(
    {
        "guard_jaw",
        "guard_shoulder",
        "guard_back",
        "guard_elbow",
        "shoulder_level",
        "hip_turn",
        "pivot_heel",
    }
)

# 全 48 条独立两段式标准模板：<大白话动作要领>；判定：<同名同正向同单位红线>
STANDARD_TEMPLATES: dict[str, str] = {
    "stance_elbow": "前手自然架起微屈；判定：前手肘角保持在 {stance_elbow_min}°～135°",
    "stance_height": "前手抬高护脸，手腕不掉到肩下；判定：前手腕低于肩距离 ≤ 0 倍上身长",
    "stance_rear_guard": (
        "后手肘往肋部收紧，不向外张开（护下巴另查）；判定：后手肘离上身中段距离 ≤ 0.50 倍上身长"
    ),
    "stance_knee": "双腿保持微屈弹性，不蹬直锁膝；判定：左膝角与右膝角均 ≤ {stance_knee_max}°",
    "stance_width": (
        "两脚站距大致与肩同宽（取脚跟或脚尖较小间距）；"
        "判定：两脚站距与肩宽比保持在 {stance_width_min}～{stance_width_max} 倍肩宽"
    ),
    "stance_toes": (
        "实战式后脚保持斜向前方，不外撇落后（不查前脚）；"
        "判定：侧面看后脚尖领先后脚跟距离 ≥ 0 倍上身长"
    ),
    "stance_torso": (
        "实战式侧身站位，胸口不正朝前方；判定：正面与侧面肩宽比 ≤ 1.73 倍（约侧身 ≥ 30°）"
    ),
    "guard_jaw": "后手贴近下巴防守（夹臂贴肋另查）；判定：护手腕离嘴边距离 ≤ {punch_recovery} 倍上身长",
    "guard_jaw_front": "发力时前手及时收回护住下巴；判定：护手腕离嘴边距离 ≤ {front_jaw_dist} 倍上身长",
    "guard_shoulder": (
        "出拳时另一只护脸手举在肩上；判定：护手腕掉到肩下距离 ≤ {guard_shoulder_drop} 倍上身长"
    ),
    "guard_shoulder_front_kick": (
        "前低鞭腿踢击时护脸手不明显下掉；判定：护手腕掉到肩下距离 ≤ {kick_guard_drop_side} 倍上身长"
    ),
    "guard_shoulder_rear_kick": (
        "后低鞭腿踢击时护脸手不明显下掉；判定：护手腕掉到肩下距离 ≤ {kick_guard_drop_front} 倍上身长"
    ),
    "guard_back": "护手回收到身旁即可，肘不往背后拉扯；判定：护手肘退到身后距离 ≤ {guard_back} 倍上身长",
    "guard_back_front_kick": (
        "前低鞭腿踢击时护手肘不明显往背后拉；判定：护手肘退到身后距离 ≤ {kick_guard_back_side} 倍上身长"
    ),
    "guard_back_rear_kick": (
        "后低鞭腿踢击时护手肘不明显往背后拉；判定：护手肘退到身后距离 ≤ {kick_guard_back_front} 倍上身长"
    ),
    "guard_elbow": "护手侧手肘自然下垂护肋，不架起抬高；判定：肘在肩下距离 ≥ {elbow_below_shoulder} 倍上身长",
    "guard_elbow_kick": (
        "踢腿时护手大臂贴近上身护肋；判定：正面看护手大臂与躯干夹角 ≤ {kick_guard_elbow_flare}°"
    ),
    "punch_predrop": (
        "从护位直接出拳，起动前拳头不先下沉（收拳绕回不算）；"
        "判定：起动前拳头下沉距离 ≤ {punch_drop} 倍上身长"
    ),
    "punch_prepull": (
        "直接出拳不先向后拉手蓄力；判定：起动前手腕相对站姿基线的向后拉手距离 ≤ {punch_pull} 倍上身长"
    ),
    "punch_recover": "后手打完必须收回下巴旁，不停在胸口；判定：收回后手腕离嘴边距离 ≤ {punch_recovery} 倍上身长",
    "shoulder_level_front_straight": (
        "前手直拳平直往前打，手臂与身体大致成直角；"
        "判定：侧面看出拳手臂与身体夹角保持在 {straight_level_min}°～{straight_level_max}°"
    ),
    "shoulder_level": "后直拳打到最远瞬间拳头与肩大致齐平；判定：拳肩高度差 ≤ {shoulder_height} 倍上身长",
    "shoulder_level_hook": "摆拳打到瞬间拳头与肩大致齐平；判定：拳肩高度差 ≤ {hook_shoulder_height} 倍上身长",
    "punch_unrecovered": (
        "打完拳立刻收手回护位；"
        "判定：出拳峰值后滞留时长 ≤ {punch_unrecovered_hold_seconds} 秒"
        "（若录像在 {punch_unrecovered_hold_seconds} 秒内结束则记为无法判断）"
    ),
    "combo_punch_pause": "前后手组合连贯出击，不中途停顿；判定：前后手衔接停顿 ≤ {combo_punch_pause_max} 秒",
    "head_down": "动作时目视前方，不低头看地；判定：侧面看鼻尖相对站姿下沉量 ≤ {head_down_drop} 倍上身长",
    "body_lean": "踢腿时上身尽量稳住，不过度侧倾；判定：正面双肩倾斜角 ≤ {body_lean_angle}°",
    "trunk_lean_sagittal": (
        "出拳时上身保持直立中正，不前趴或后仰；判定：侧面躯干前后倾角 ≤ {trunk_sagittal_lean_angle}°"
    ),
    "hip_turn": "发力时充分转腰翻胯；判定：正面两胯收窄后宽度占比至少有瞬间 ≤ {hip_turn_percent}%（相对站姿）",
    "hip_turn_rear_punch": (
        "打后手拳充分拧腰送胯；判定：侧面两胯收窄后宽度占比至少有瞬间 ≤ {hip_turn_percent}%（相对站姿）"
    ),
    "pivot_heel": (
        "踢腿发力时支撑脚内旋碾地，脚跟转到脚尖前面；"
        "判定：支撑脚跟转到脚尖前方距离至少有瞬间 > 0 倍上身长"
    ),
    "pivot_heel_punch": (
        "出拳发力时同侧脚蹬地提跟拧转；"
        "判定：侧面看发力脚提跟高度增量至少有瞬间 ≥ {punch_heel_lift_min} 倍上身长（相对站姿）"
    ),
    "step_feet_together": (
        "上步移动保持前后步距，不并脚成一线；判定：侧身状态下两脚跟前后距 ≥ {step_feet_together_ratio} 倍侧肩宽"
    ),
    "step_late_landing": "上步与出拳协调同步（先落脚或拳脚齐到）；判定：脚步落稳滞后出拳峰值 ≤ {step_late_landing_max} 秒",
    "step_follow_missing": (
        "前脚上步后，后脚紧跟向前滑步补位；判定：后脚跟步前推距离 ≥ {step_follow_min_disp} 倍上身长"
    ),
    "step_overtake": (
        "跟步时后脚留在前脚之后，不抢到前脚前方；判定：跟步落稳后脚越前距离 ≤ {step_overtake_max} 倍上身长"
    ),
    "punch_extension": "直拳打到最远时手臂充分伸直；判定：侧面看出拳手肘夹角至少有瞬间 ≥ {punch_elbow}°",
    "punch_preelbow": (
        "后手直拳起动前沉肘走直线，不先架肘；判定：起动前肘在肩下距离 ≥ {punch_preelbow_below} 倍上身长"
    ),
    "hook_arm_bend": (
        "摆拳打到瞬间大小臂约弯成直角，不缩紧也不大抡臂；"
        "判定：侧面小臂与大臂投影比在手腕位于肘后时 ≤ {hook_bend_tight_ratio} 倍大臂、"
        "位于肘前时 ≤ {hook_bend_straight_ratio} 倍大臂"
    ),
    "hook_forearm_level": "摆拳打到瞬间小臂端平，肘与拳基本同高；判定：正面小臂水平倾角 ≤ {hook_forearm_level_angle}°",
    "hook_over_center": (
        "摆拳打到身体中线位置及时刹住，不摆过头；判定：正面手腕越过两肩中点距离 ≤ {hook_over_center_ratio} 倍肩宽"
    ),
    "pad_step_missing": "起前腿踢前，后脚先往前垫步上移；判定：垫步后脚前推距离 ≥ {pad_step_min_disp} 倍上身长",
    "pad_step_overtake": "后脚垫步到位后不大幅超过前脚；判定：垫步末端后脚越前距离 ≤ {pad_step_overtake_max} 倍上身长",
    "pad_step_pause": "后脚垫稳后立刻顺势起腿，不先站定再踢；判定：垫步落稳后停顿 ≤ {pad_step_pause_max} 秒",
    "kick_height": (
        "低鞭腿踢击对方大腿高度；"
        "判定：脚尖高出支撑胯 ≤ {kick_height_hip_margin} 倍上身长，"
        "且脚尖低于支撑膝 ≤ {kick_height_knee_margin} 倍上身长"
    ),
    "kick_retract": "踢完先将小腿勾收再落地，不直腿下放；判定：落地前最小踝髋前伸距离 ≤ {kick_retract_max_x} 倍上身长",
    "foot_flexed": "踢腿时绷直脚背、不勾脚尖；判定：膝—踝—脚尖构成的脚背伸直角 ≥ {foot_flexed_min_angle}°",
    "arm_swing": (
        "踢腿发力瞬间同侧手臂顺势向下甩开；"
        "判定：正面至少有一帧同时满足踢腿侧腕下伸距离 ≥ {arm_swing_drop} 倍上身长、"
        "踢腿侧肘伸展角 ≥ {arm_swing_min_angle}°"
    ),
}


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in {"bool", "bool_"}
    ):
        raise ValueError(f"规则阈值 {name} 不能是布尔值: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"规则阈值 {name} 必须是有限数值: {value!r}")
    return num


def _fmt_scalar(value: float) -> str:
    rounded = round(float(value), 4)
    if abs(rounded) < 1e-9:
        return "0"
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def _fmt_decimal(value: float, min_decimals: int = 2) -> str:
    rounded = round(float(value), 4)
    if abs(rounded) < 1e-9:
        rounded = 0.0
    text = f"{rounded:.4f}".rstrip("0").rstrip(".")
    if "." not in text:
        return f"{rounded:.{min_decimals}f}"
    if len(text.split(".", 1)[1]) < min_decimals:
        return f"{rounded:.{min_decimals}f}"
    return text


def _resolve_standard_key(
    key_or_code: str,
    *,
    segment: str = "",
    role: str = "",
    strategy: str = "",
    view: str = "",
) -> str:
    if key_or_code in STANDARD_TEMPLATES and key_or_code not in _CONTEXT_CODES:
        return key_or_code
    punch_segs = {"front_straight", "rear_straight", "front_hook", "rear_hook"}
    kick_segs = {"front_low_kick", "rear_low_kick"}
    if key_or_code == "guard_jaw":
        return (
            "guard_jaw_front"
            if (role == "front" or (segment and segment != "stance"))
            else "guard_jaw"
        )
    if key_or_code == "guard_shoulder":
        if segment in kick_segs:
            return (
                "guard_shoulder_front_kick"
                if segment == "front_low_kick"
                else "guard_shoulder_rear_kick"
            )
        return "guard_shoulder"
    if key_or_code == "guard_back":
        if segment in kick_segs:
            return (
                "guard_back_front_kick" if segment == "front_low_kick" else "guard_back_rear_kick"
            )
        return "guard_back"
    if key_or_code == "guard_elbow":
        return (
            "guard_elbow_kick"
            if (strategy == "upper_arm_torso_flare" or segment in kick_segs)
            else "guard_elbow"
        )
    if key_or_code == "shoulder_level":
        if strategy == "arm_torso_angle" or segment == "front_straight":
            return "shoulder_level_front_straight"
        return "shoulder_level_hook" if segment in {"front_hook", "rear_hook"} else "shoulder_level"
    if key_or_code == "hip_turn":
        return (
            "hip_turn_rear_punch"
            if (view == "side" or (role == "rear" and segment in punch_segs))
            else "hip_turn"
        )
    if key_or_code == "pivot_heel":
        return (
            "pivot_heel_punch"
            if (strategy == "punch_heel_lift_pivot" or segment in punch_segs)
            else "pivot_heel"
        )
    if key_or_code not in STANDARD_TEMPLATES:
        raise KeyError(f"未知的检查标准键: {key_or_code!r}")
    return key_or_code


def _resolve_thresholds(
    params: Any,
    overrides: Mapping[str, float] | None,
) -> tuple[dict[str, float], set[str], set[str], bool]:
    merged = dict(_DEFAULT_THRESHOLDS)
    mapping_keys: set[str] = set()
    override_keys: set[str] = set()
    is_object_params = False
    if params is not None:
        if isinstance(params, Mapping):
            for key, value in params.items():
                if key in merged and value is not None:
                    merged[key] = _finite_float(value, key)
                    mapping_keys.add(key)
        else:
            is_object_params = True
            for key in merged:
                if hasattr(params, key):
                    merged[key] = _finite_float(getattr(params, key), key)
    if overrides:
        for key, value in overrides.items():
            if key in merged and value is not None:
                merged[key] = _finite_float(value, key)
                override_keys.add(key)
    return merged, mapping_keys, override_keys, is_object_params


def _pick_alias(
    merged: Mapping[str, float],
    mapping_keys: set[str],
    override_keys: set[str],
    alias_key: str,
    primary_key: str,
) -> float:
    from_override = alias_key in override_keys and primary_key not in override_keys
    from_mapping = alias_key in mapping_keys and primary_key not in mapping_keys
    return merged[alias_key] if (from_override or from_mapping) else merged[primary_key]


def _template_fields(
    merged: Mapping[str, float],
    mapping_keys: set[str],
    override_keys: set[str],
    is_object_params: bool,
    segment: str,
) -> dict[str, str]:
    fields = {
        key: _fmt_scalar(val) if key in _SCALAR_FIELDS else _fmt_decimal(val)
        for key, val in merged.items()
    }
    kick_drop_side = _pick_alias(
        merged, mapping_keys, override_keys, "guard_shoulder_drop", "kick_guard_drop_side"
    )
    kick_drop_front = _pick_alias(
        merged, mapping_keys, override_keys, "guard_shoulder_drop", "kick_guard_drop_front"
    )
    kick_back_side = _pick_alias(
        merged, mapping_keys, override_keys, "guard_back", "kick_guard_back_side"
    )
    kick_back_front = _pick_alias(
        merged, mapping_keys, override_keys, "guard_back", "kick_guard_back_front"
    )
    use_merged_hook = (
        "shoulder_height" in override_keys or "shoulder_height" in mapping_keys or is_object_params
    )
    hook_shoulder_height = (
        merged["shoulder_height"] if use_merged_hook else HOOK_SHOULDER_PARAMS["shoulder_height"]
    )
    use_kick_jaw = (
        segment == "rear_low_kick"
        and "punch_recovery" not in override_keys
        and "punch_recovery" not in mapping_keys
    )
    front_jaw_dist = merged["kick_guard_jaw_dist"] if use_kick_jaw else merged["punch_recovery"]
    fields.update(
        {
            "front_jaw_dist": _fmt_decimal(front_jaw_dist),
            "kick_guard_drop_side": _fmt_decimal(kick_drop_side),
            "kick_guard_drop_front": _fmt_decimal(kick_drop_front),
            "kick_guard_back_side": _fmt_decimal(kick_back_side),
            "kick_guard_back_front": _fmt_decimal(kick_back_front),
            "elbow_below_shoulder": _fmt_decimal(-merged["elbow_raise"]),
            "straight_level_min": _fmt_scalar(90.0 - merged["punch_level_deviation"]),
            "straight_level_max": _fmt_scalar(90.0 + merged["punch_level_deviation"]),
            "hook_shoulder_height": _fmt_decimal(hook_shoulder_height),
            "hip_turn_percent": _fmt_scalar(merged["hip_turn_width_ratio"] * 100.0),
            "punch_preelbow_below": _fmt_decimal(-merged["punch_elbow_raise"]),
        }
    )
    return fields


def format_rule_standard(
    key_or_code: str,
    params: Any = None,
    *,
    overrides: Mapping[str, float] | None = None,
    segment: str = "",
    role: str = "",
    strategy: str = "",
    view: str = "",
) -> str:
    """按有效阈值参数渲染两段式标准文案（缺省使用已批准默认口径）。"""
    key = _resolve_standard_key(
        key_or_code,
        segment=segment,
        role=role,
        strategy=strategy,
        view=view,
    )
    merged, mapping_keys, override_keys, is_object_params = _resolve_thresholds(params, overrides)
    fields = _template_fields(merged, mapping_keys, override_keys, is_object_params, segment)
    return STANDARD_TEMPLATES[key].format(**fields)


def _build_meta(entries: Mapping[str, tuple[str, str]]) -> dict[str, tuple[str, str, str]]:
    return {
        code: (name, part, format_rule_standard(code)) for code, (name, part) in entries.items()
    }


# 公共域元数据：(默认名称, 身体部位键, 默认标准描述)
STANCE_CHECK_META = _build_meta(
    {
        "stance_elbow": (f"前手肘角不在{PARAMS['stance_elbow_min']:g}°～135°", "arm"),
        "stance_height": ("前手手腕低于肩", "hand"),
        "stance_rear_guard": ("后手肘离身体过远", "arm"),
        "stance_knee": ("单腿或双腿伸得过直", "knees"),
        "stance_width": ("两脚站距过宽或过窄", "feet"),
        "stance_toes": ("后脚外撇过度（脚尖落后于脚跟）", "step_foot"),
        "stance_torso": ("躯干正向前方", "torso"),
    }
)

GUARD_CHECK_META = _build_meta(
    {
        "guard_shoulder": ("护手掉到肩膀以下", "hand"),
        "guard_back": ("护手肘明显退到身体后方", "hand"),
        "guard_elbow": ("向上抬肘", "arm"),
        "guard_jaw": ("后手未护住下颚", "hand"),
    }
)

PUNCH_CHECK_META = _build_meta(
    {
        "punch_predrop": ("出拳前先下沉", "hand"),
        "punch_prepull": ("出拳前先向后拉手", "hand"),
        "punch_recover": ("后手收回后未护住下颚", "hand"),
        "shoulder_level": ("出拳未与肩部齐平", "arm"),
        "punch_unrecovered": ("出拳后未及时收回", "hand"),
        "combo_punch_pause": ("前后手衔接停顿过长", "hand"),
    }
)

BODY_POSTURE_CHECK_META = _build_meta(
    {
        "head_down": ("踢腿时低头", "head"),
        "body_lean": ("踢腿时上体明显侧倾", "torso"),
        "trunk_lean_sagittal": ("出拳时上体前倾或后仰", "torso"),
        "hip_turn": ("未充分翻胯", "hip"),
        "pivot_heel": ("支撑脚未碾脚内旋", "step_foot"),
    }
)

STEP_CHECK_META = _build_meta(
    {
        "step_feet_together": ("上步时两脚并拢过窄", "feet"),
        "step_late_landing": ("脚步落稳晚于出拳", "step_foot"),
        "step_follow_missing": ("后手出拳时后脚未跟步", "step_foot"),
        "step_overtake": ("跟步时后脚超过前脚", "step_foot"),
    }
)

# 动作独有私有域元数据
STRAIGHT_PRIVATE_META = _build_meta(
    {
        "punch_extension": ("直拳出拳时肘未伸直", "arm"),
        "punch_preelbow": ("出拳前先抬肘", "arm"),
    }
)

HOOK_PRIVATE_META = _build_meta(
    {
        "hook_arm_bend": ("摆拳大小臂弯屈角度不当", "arm"),
        "hook_forearm_level": ("摆拳小臂未保持水平", "arm"),
        "hook_over_center": ("摆拳摆过身体中线过多", "hand"),
    }
)

KICK_PRIVATE_META = _build_meta(
    {
        "pad_step_missing": ("未做后脚垫步", "step_foot"),
        "pad_step_overtake": ("垫步后脚超越前脚", "step_foot"),
        "pad_step_pause": ("垫步落稳后停顿过长", "step_foot"),
        "kick_height": ("踢击高度过低或过高", "leg"),
        "kick_retract": ("踢后未及时收腿直接落地", "leg"),
        "foot_flexed": ("脚背未绷直（勾脚尖）", "foot"),
        "arm_swing": ("未顺势向下甩手", "arm"),
    }
)

RULES: dict[str, tuple[str, str, str]] = {
    **STANCE_CHECK_META,
    **GUARD_CHECK_META,
    **PUNCH_CHECK_META,
    **BODY_POSTURE_CHECK_META,
    **STEP_CHECK_META,
    **STRAIGHT_PRIVATE_META,
    **HOOK_PRIVATE_META,
    **KICK_PRIVATE_META,
}

PARTS = {
    "arm": "臂肘",
    "hand": "手",
    "foot": "脚背",
    "step_foot": "脚",
    "leg": "腿",
    "hip": "髋",
    "knees": "双膝",
    "feet": "双脚",
    "torso": "躯干",
    "head": "头部",
}

PRIMARY_VIEW = {
    "guard_back": "side",
    "stance_toes": "side",
    "stance_torso": "front",
    "stance_width": "front",
}
