"""检查标准的名称、身体部位、文字依据与两段式动态渲染模板（按公共域与动作私有域分区）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

from core.evaluation.rules.threshold_catalog import RULE_THRESHOLD_DEFAULTS

if TYPE_CHECKING:
    from core.evaluation.rules.feedback_config import FeedbackConfig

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

NameText = str | Callable[[Any], str]
StandardText = str | Callable[[Any], str]
RuleTextTemplate = tuple[NameText, str, StandardText]

_DEFAULT_CFG = SimpleNamespace(**RULE_THRESHOLD_DEFAULTS)
_PUNCH_SEGMENTS = frozenset({"front_straight", "rear_straight", "front_hook", "rear_hook"})
_KICK_SEGMENTS = frozenset({"front_low_kick", "rear_low_kick"})


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in {"bool", "bool_"}
    ):
        raise ValueError(f"规则阈值 {name} 不能是布尔值: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"规则阈值 {name} 必须是有限数值: {value!r}")
    return num


def _deg(value: float) -> str:
    rounded = round(float(value), 1)
    return f"{0.0 if abs(rounded) < 1e-9 else rounded:g}°"


def _dec(value: float, min_decimals: int = 2) -> str:
    rounded = round(float(value), 4)
    if abs(rounded) < 1e-9:
        rounded = 0.0
    text = f"{rounded:.4f}".rstrip("0").rstrip(".")
    if "." not in text or len(text.split(".", 1)[1]) < min_decimals:
        return f"{rounded:.{min_decimals}f}"
    return text


def _pct(ratio: float) -> str:
    rounded = round(float(ratio) * 100.0, 2)
    return f"{0.0 if abs(rounded) < 1e-9 else rounded:g}%"


def _elbow_raise_standard(internal_val: float, *, pre_punch: bool = False) -> str:
    val = float(internal_val)
    lead = "后手直拳起动前沉肘走直线，" if pre_punch else "护手侧手肘自然下垂护肋，"
    subj = "起动前肘" if pre_punch else "肘"
    if val < -1e-9:
        cue = "不先架肘" if pre_punch else "不架起抬高"
        return f"{lead}{cue}；判定：{subj}在肩下距离 ≥ {_dec(-val)} 倍上身长"
    if abs(val) <= 1e-9:
        return f"{lead}不高过肩膀；判定：{subj}在肩下距离 ≥ 0 倍上身长（不高于肩）"
    cue = "不过度架肘" if pre_punch else "不过度架高"
    return f"{lead}{cue}；判定：{subj}至多高于肩 {_dec(val)} 倍上身长"


def _stance_torso_standard(cfg: Any) -> str:
    ratio = float(cfg.stance_torso_frontal_ratio)
    if ratio <= 0.0:
        raise ValueError("实战式肩宽投影比必须大于 0")
    side_deg = math.degrees(math.atan(1.0 / ratio))
    return f"实战式侧身站位，胸口不正朝前方；判定：正面与侧面肩宽比 ≤ {ratio:.2f} 倍（约侧身 ≥ {_deg(side_deg)}）"


def _punch_unrecovered_standard(cfg: Any) -> str:
    hold = _dec(cfg.punch_unrecovered_hold_seconds)
    return f"打完拳立刻收手回护位；判定：出拳峰值后滞留时长 ≤ {hold} 秒（若录像在 {hold} 秒内结束则记为无法判断）"


def front_guard_jaw_standard(jaw_field: str) -> Callable[[Any], str]:
    """构造前手护颚两段式动态标准（直/摆拳与后低鞭腿各自绑定独立阈值）。"""
    return lambda c: (
        f"发力时前手及时收回护住下巴；判定：护手腕离嘴边距离 ≤ {_dec(getattr(c, jaw_field))} 倍上身长"
    )


def kick_guard_drop_standard(kick_role: Literal["front", "rear"]) -> Callable[[Any], str]:
    """构造低鞭腿护手掉肩两段式动态标准（前/后低鞭腿独立拆分，互不串写）。"""
    label, field = (
        ("前低鞭腿", "kick_guard_drop_side")
        if kick_role == "front"
        else ("后低鞭腿", "kick_guard_drop_front")
    )
    return lambda c: (
        f"{label}踢击时护脸手不明显下掉；判定：护手腕掉到肩下距离 ≤ {_dec(getattr(c, field))} 倍上身长"
    )


def kick_guard_back_standard(kick_role: Literal["front", "rear"]) -> Callable[[Any], str]:
    """构造低鞭腿护肘后拉两段式动态标准（前/后低鞭腿独立拆分，互不串写）。"""
    label, field = (
        ("前低鞭腿", "kick_guard_back_side")
        if kick_role == "front"
        else ("后低鞭腿", "kick_guard_back_front")
    )
    return lambda c: (
        f"{label}踢击时护手肘不明显往背后拉；判定：护手肘退到身后距离 ≤ {_dec(getattr(c, field))} 倍上身长"
    )


def rear_punch_hip_turn_standard(cfg: Any) -> str:
    """后手直/摆拳转胯两段式动态标准。"""
    return f"打后手拳充分拧腰送胯；判定：侧面两胯收窄后宽度占比至少有瞬间 ≤ {_pct(cfg.hip_turn_width_ratio)}（相对站姿）"


def punch_pivot_heel_standard(cfg: Any) -> str:
    """拳法发力脚蹬转提踵两段式动态标准。"""
    return (
        "出拳发力时同侧脚蹬地提跟拧转；"
        f"判定：侧面看发力脚提跟高度增量至少有瞬间 ≥ {_dec(cfg.punch_heel_lift_min)} 倍上身长（相对站姿）"
    )


def kick_guard_elbow_standard(cfg: Any) -> str:
    """踢腿护手开肘亮肋两段式动态标准。"""
    return f"踢腿时护手大臂贴近上身护肋；判定：正面看护手大臂与躯干夹角 ≤ {_deg(cfg.kick_guard_elbow_flare)}"


def front_straight_level_standard(cfg: Any) -> str:
    """前手直拳臂躯夹角齐肩两段式动态标准。"""
    lo = _deg(90.0 - float(cfg.punch_level_deviation))
    hi = _deg(90.0 + float(cfg.punch_level_deviation))
    return (
        f"前手直拳平直往前打，手臂与身体大致成直角；判定：侧面看出拳手臂与身体夹角保持在 {lo}～{hi}"
    )


def hook_level_standard(cfg: Any) -> str:
    """摆拳齐肩两段式动态标准（独立绑定 hook_shoulder_height）。"""
    return f"摆拳打到瞬间拳头与肩大致齐平；判定：拳肩高度差 ≤ {_dec(cfg.hook_shoulder_height)} 倍上身长"


_STANCE_TEMPLATES: dict[str, RuleTextTemplate] = {
    "stance_elbow": (
        lambda c: f"前手肘角不在{_deg(c.stance_elbow_min)}～{_deg(c.stance_elbow_max)}",
        "arm",
        lambda c: f"前手自然架起微屈；判定：前手肘角保持在 {_deg(c.stance_elbow_min)}～{_deg(c.stance_elbow_max)}",
    ),
    "stance_height": (
        "前手手腕低于肩",
        "hand",
        "前手抬高护脸，手腕不掉到肩下；判定：前手腕低于肩距离 ≤ 0 倍上身长",
    ),
    "stance_rear_guard": (
        "后手肘离身体过远",
        "arm",
        lambda c: f"后手肘往肋部收紧，不向外张开（护下巴另查）；判定：后手肘离上身中段距离 ≤ {_dec(c.stance_rear_guard_max)} 倍上身长",
    ),
    "stance_knee": (
        "单腿或双腿伸得过直",
        "knees",
        lambda c: f"双腿保持微屈弹性，不蹬直锁膝；判定：左膝角与右膝角均 ≤ {_deg(c.stance_knee_max)}",
    ),
    "stance_width": (
        "两脚站距过宽或过窄",
        "feet",
        lambda c: (
            "两脚站距大致与肩同宽（取脚跟或脚尖较小间距）；"
            f"判定：两脚站距与肩宽比保持在 {_dec(c.stance_width_min)}～{_dec(c.stance_width_max)} 倍肩宽"
        ),
    ),
    "stance_toes": (
        "后脚外撇过度（脚尖落后于脚跟）",
        "step_foot",
        "实战式后脚保持斜向前方，不外撇落后（不查前脚）；判定：侧面看后脚尖领先后脚跟距离 ≥ 0 倍上身长",
    ),
    "stance_torso": ("躯干正向前方", "torso", _stance_torso_standard),
}

_GUARD_TEMPLATES: dict[str, RuleTextTemplate] = {
    "guard_shoulder": (
        "护手掉到肩膀以下",
        "hand",
        lambda c: f"出拳时另一只护脸手举在肩上；判定：护手腕掉到肩下距离 ≤ {_dec(c.guard_shoulder_drop)} 倍上身长",
    ),
    "guard_back": (
        "护手肘明显退到身体后方",
        "hand",
        lambda c: f"护手回收到身旁即可，肘不往背后拉扯；判定：护手肘退到身后距离 ≤ {_dec(c.guard_back)} 倍上身长",
    ),
    "guard_elbow": (
        "向上抬肘",
        "arm",
        lambda c: _elbow_raise_standard(c.elbow_raise, pre_punch=False),
    ),
    "guard_jaw": (
        "后手未护住下颚",
        "hand",
        lambda c: f"后手贴近下巴防守（夹臂贴肋另查）；判定：护手腕离嘴边距离 ≤ {_dec(c.punch_recovery)} 倍上身长",
    ),
}

_PUNCH_TEMPLATES: dict[str, RuleTextTemplate] = {
    "punch_predrop": (
        "出拳前先下沉",
        "hand",
        lambda c: f"从护位直接出拳，起动前拳头不先下沉（收拳绕回不算）；判定：起动前拳头下沉距离 ≤ {_dec(c.punch_drop)} 倍上身长",
    ),
    "punch_prepull": (
        "出拳前先向后拉手",
        "hand",
        lambda c: f"直接出拳不先向后拉手蓄力；判定：起动前手腕相对站姿基线的向后拉手距离 ≤ {_dec(c.punch_pull)} 倍上身长",
    ),
    "punch_recover": (
        "后手收回后未护住下颚",
        "hand",
        lambda c: f"后手打完必须收回下巴旁，不停在胸口；判定：收回后手腕离嘴边距离 ≤ {_dec(c.punch_recovery)} 倍上身长",
    ),
    "shoulder_level": (
        "出拳未与肩部齐平",
        "arm",
        lambda c: f"后直拳打到最远瞬间拳头与肩大致齐平；判定：拳肩高度差 ≤ {_dec(c.shoulder_height)} 倍上身长",
    ),
    "punch_unrecovered": ("出拳后未及时收回", "hand", _punch_unrecovered_standard),
    "combo_punch_pause": (
        "前后手衔接停顿过长",
        "hand",
        lambda c: f"前后手组合连贯出击，不中途停顿；判定：前后手衔接停顿 ≤ {_dec(c.combo_punch_pause_max)} 秒",
    ),
}

_BODY_POSTURE_TEMPLATES: dict[str, RuleTextTemplate] = {
    "head_down": (
        "踢腿时低头",
        "head",
        lambda c: f"动作时目视前方，不低头看地；判定：侧面看鼻尖相对站姿下沉量 ≤ {_dec(c.head_down_drop)} 倍上身长",
    ),
    "body_lean": (
        "踢腿时上体明显侧倾",
        "torso",
        lambda c: f"踢腿时上身尽量稳住，不过度侧倾；判定：正面双肩倾斜角 ≤ {_deg(c.body_lean_angle)}",
    ),
    "trunk_lean_sagittal": (
        "出拳时上体前倾或后仰",
        "torso",
        lambda c: f"出拳时上身保持直立中正，不前趴或后仰；判定：侧面躯干前后倾角 ≤ {_deg(c.trunk_sagittal_lean_angle)}",
    ),
    "hip_turn": (
        "未充分翻胯",
        "hip",
        lambda c: f"发力时充分转腰翻胯；判定：正面两胯收窄后宽度占比至少有瞬间 ≤ {_pct(c.hip_turn_width_ratio)}（相对站姿）",
    ),
    "pivot_heel": (
        "支撑脚未碾脚内旋",
        "step_foot",
        "踢腿发力时支撑脚内旋碾地，脚跟转到脚尖前面；判定：支撑脚跟转到脚尖前方距离至少有瞬间 > 0 倍上身长",
    ),
}

_STEP_TEMPLATES: dict[str, RuleTextTemplate] = {
    "step_feet_together": (
        "上步时两脚并拢过窄",
        "feet",
        lambda c: f"上步移动保持前后步距，不并脚成一线；判定：侧身状态下两脚跟前后距 ≥ {_dec(c.step_feet_together_ratio)} 倍侧肩宽",
    ),
    "step_late_landing": (
        "脚步落稳晚于出拳",
        "step_foot",
        lambda c: f"上步与出拳协调同步（先落脚或拳脚齐到）；判定：脚步落稳滞后出拳峰值 ≤ {_dec(c.step_late_landing_max)} 秒",
    ),
    "step_follow_missing": (
        "后手出拳时后脚未跟步",
        "step_foot",
        lambda c: f"前脚上步后，后脚紧跟向前滑步补位；判定：后脚跟步前推距离 ≥ {_dec(c.step_follow_min_disp)} 倍上身长",
    ),
    "step_overtake": (
        "跟步时后脚超过前脚",
        "step_foot",
        lambda c: f"跟步时后脚留在前脚之后，不抢到前脚前方；判定：跟步落稳后脚越前距离 ≤ {_dec(c.step_overtake_max)} 倍上身长",
    ),
}

_STRAIGHT_TEMPLATES: dict[str, RuleTextTemplate] = {
    "punch_extension": (
        "直拳出拳时肘未伸直",
        "arm",
        lambda c: f"直拳打到最远时手臂充分伸直；判定：侧面看出拳手肘夹角至少有瞬间 ≥ {_deg(c.punch_elbow)}",
    ),
    "punch_preelbow": (
        "出拳前先抬肘",
        "arm",
        lambda c: _elbow_raise_standard(c.punch_elbow_raise, pre_punch=True),
    ),
}

_HOOK_TEMPLATES: dict[str, RuleTextTemplate] = {
    "hook_arm_bend": (
        "摆拳大小臂弯屈角度不当",
        "arm",
        lambda c: (
            "摆拳打到瞬间大小臂约弯成直角，不缩紧也不大抡臂；"
            f"判定：侧面小臂与大臂投影比在手腕位于肘后时 ≤ {_dec(c.hook_bend_tight_ratio)} 倍大臂、"
            f"位于肘前时 ≤ {_dec(c.hook_bend_straight_ratio)} 倍大臂"
        ),
    ),
    "hook_forearm_level": (
        "摆拳小臂未保持水平",
        "arm",
        lambda c: f"摆拳打到瞬间小臂端平，肘与拳基本同高；判定：正面小臂水平倾角 ≤ {_deg(c.hook_forearm_level_angle)}",
    ),
    "hook_over_center": (
        "摆拳摆过身体中线过多",
        "hand",
        lambda c: f"摆拳打到身体中线位置及时刹住，不摆过头；判定：正面手腕越过两肩中点距离 ≤ {_dec(c.hook_over_center_ratio)} 倍肩宽",
    ),
}

_KICK_TEMPLATES: dict[str, RuleTextTemplate] = {
    "pad_step_missing": (
        "未做后脚垫步",
        "step_foot",
        lambda c: f"起前腿踢前，后脚先往前垫步上移；判定：垫步后脚前推距离 ≥ {_dec(c.pad_step_min_disp)} 倍上身长",
    ),
    "pad_step_overtake": (
        "垫步后脚超越前脚",
        "step_foot",
        lambda c: f"后脚垫步到位后不大幅超过前脚；判定：垫步末端后脚越前距离 ≤ {_dec(c.pad_step_overtake_max)} 倍上身长",
    ),
    "pad_step_pause": (
        "垫步落稳后停顿过长",
        "step_foot",
        lambda c: f"后脚垫稳后立刻顺势起腿，不先站定再踢；判定：垫步落稳后停顿 ≤ {_dec(c.pad_step_pause_max)} 秒",
    ),
    "kick_height": (
        "踢击高度过低或过高",
        "leg",
        lambda c: (
            "低鞭腿踢击对方大腿高度；"
            f"判定：脚尖高出支撑胯 ≤ {_dec(c.kick_height_hip_margin)} 倍上身长，"
            f"且脚尖低于支撑膝 ≤ {_dec(c.kick_height_knee_margin)} 倍上身长"
        ),
    ),
    "kick_retract": (
        "踢后未及时收腿直接落地",
        "leg",
        lambda c: f"踢完先将小腿勾收再落地，不直腿下放；判定：落地前最小踝髋前伸距离 ≤ {_dec(c.kick_retract_max_x)} 倍上身长",
    ),
    "foot_flexed": (
        "脚背未绷直（勾脚尖）",
        "foot",
        lambda c: f"踢腿时绷直脚背、不勾脚尖；判定：膝—踝—脚尖构成的脚背伸直角 ≥ {_deg(c.foot_flexed_min_angle)}",
    ),
    "arm_swing": (
        "未顺势向下甩手",
        "arm",
        lambda c: (
            "踢腿发力瞬间同侧手臂顺势向下甩开；"
            f"判定：正面至少有一帧同时满足踢腿侧腕下伸距离 ≥ {_dec(c.arm_swing_drop)} 倍上身长、"
            f"踢腿侧肘伸展角 ≥ {_deg(c.arm_swing_min_angle)}"
        ),
    ),
}

_RULE_TEMPLATES: dict[str, RuleTextTemplate] = {
    **_STANCE_TEMPLATES,
    **_GUARD_TEMPLATES,
    **_PUNCH_TEMPLATES,
    **_BODY_POSTURE_TEMPLATES,
    **_STEP_TEMPLATES,
    **_STRAIGHT_TEMPLATES,
    **_HOOK_TEMPLATES,
    **_KICK_TEMPLATES,
}

_VARIANT_RENDERERS: dict[str, Callable[[Any], str]] = {
    "guard_jaw_front": front_guard_jaw_standard("punch_recovery"),
    "guard_jaw_rear_kick": front_guard_jaw_standard("kick_guard_jaw_dist"),
    "guard_shoulder_front_kick": kick_guard_drop_standard("front"),
    "guard_shoulder_rear_kick": kick_guard_drop_standard("rear"),
    "guard_back_front_kick": kick_guard_back_standard("front"),
    "guard_back_rear_kick": kick_guard_back_standard("rear"),
    "guard_elbow_kick": kick_guard_elbow_standard,
    "shoulder_level_front_straight": front_straight_level_standard,
    "shoulder_level_hook": hook_level_standard,
    "hip_turn_rear_punch": rear_punch_hip_turn_standard,
    "pivot_heel_punch": punch_pivot_heel_standard,
}


def _resolve_field(value: str | Callable[[Any], str], cfg: Any) -> str:
    return value(cfg) if callable(value) else value


def _coerce_cfg(cfg: FeedbackConfig | Mapping[str, float] | Any | None) -> Any:
    if cfg is None:
        return _DEFAULT_CFG
    merged = dict(RULE_THRESHOLD_DEFAULTS)
    if isinstance(cfg, Mapping):
        for key, value in cfg.items():
            if key in merged and value is not None:
                merged[key] = _finite_float(value, key)
    else:
        for key in merged:
            if hasattr(cfg, key):
                val = getattr(cfg, key)
                if val is not None:
                    merged[key] = _finite_float(val, key)
    return SimpleNamespace(**merged)


def _resolve_standard_renderer(
    key_or_code: str,
    *,
    segment: str = "",
    role: str = "",
    strategy: str = "",
    view: str = "",
) -> Callable[[Any], str]:
    if key_or_code == "guard_jaw_front":
        key = "guard_jaw_rear_kick" if segment == "rear_low_kick" else "guard_jaw_front"
        return _VARIANT_RENDERERS[key]
    if key_or_code == "guard_jaw":
        if segment == "rear_low_kick":
            return _VARIANT_RENDERERS["guard_jaw_rear_kick"]
        if role == "front" or (segment and segment != "stance"):
            return _VARIANT_RENDERERS["guard_jaw_front"]
    elif key_or_code == "guard_shoulder" and segment in _KICK_SEGMENTS:
        key = (
            "guard_shoulder_front_kick"
            if segment == "front_low_kick"
            else "guard_shoulder_rear_kick"
        )
        return _VARIANT_RENDERERS[key]
    elif key_or_code == "guard_back" and segment in _KICK_SEGMENTS:
        key = "guard_back_front_kick" if segment == "front_low_kick" else "guard_back_rear_kick"
        return _VARIANT_RENDERERS[key]
    elif key_or_code == "guard_elbow" and (
        strategy == "upper_arm_torso_flare" or segment in _KICK_SEGMENTS
    ):
        return _VARIANT_RENDERERS["guard_elbow_kick"]
    elif key_or_code == "shoulder_level":
        if strategy == "arm_torso_angle" or segment == "front_straight":
            return _VARIANT_RENDERERS["shoulder_level_front_straight"]
        if segment in {"front_hook", "rear_hook"}:
            return _VARIANT_RENDERERS["shoulder_level_hook"]
    elif key_or_code == "hip_turn" and (
        view == "side" or (role == "rear" and segment in _PUNCH_SEGMENTS)
    ):
        return _VARIANT_RENDERERS["hip_turn_rear_punch"]
    elif key_or_code == "pivot_heel" and (
        strategy == "punch_heel_lift_pivot" or segment in _PUNCH_SEGMENTS
    ):
        return _VARIANT_RENDERERS["pivot_heel_punch"]
    if key_or_code in _VARIANT_RENDERERS:
        return _VARIANT_RENDERERS[key_or_code]
    if key_or_code in _RULE_TEMPLATES:
        template = _RULE_TEMPLATES[key_or_code][2]
        return lambda c: _resolve_field(template, c)
    raise KeyError(f"未知的检查标准键: {key_or_code!r}")


def format_rule_standard(
    key_or_code: str,
    cfg: FeedbackConfig | Mapping[str, float] | Any | None = None,
    *,
    segment: str = "",
    role: str = "",
    strategy: str = "",
    view: str = "",
) -> str:
    """按当前生效配置渲染两段式规则标准文案（缺省使用 threshold_catalog 默认口径）。"""
    renderer = _resolve_standard_renderer(
        key_or_code, segment=segment, role=role, strategy=strategy, view=view
    )
    return renderer(_coerce_cfg(cfg))


def _build_meta_dict(
    templates: Mapping[str, RuleTextTemplate], cfg: Any
) -> dict[str, tuple[str, str, str]]:
    return {
        code: (_resolve_field(name, cfg), part, _resolve_field(std, cfg))
        for code, (name, part, std) in templates.items()
    }


def render_rule_meta(code: str, cfg: FeedbackConfig | None = None) -> tuple[str, str, str]:
    """按当前生效配置渲染单条规则的 ``(默认名称, 身体部位键, 默认标准描述)``。"""
    effective = _DEFAULT_CFG if cfg is None else cfg
    name, part, std = _RULE_TEMPLATES[code]
    return _resolve_field(name, effective), part, _resolve_field(std, effective)


# 公共域与私有域默认元数据（由同一套动态模板在默认配置下生成，保持向下兼容）
STANCE_CHECK_META = _build_meta_dict(_STANCE_TEMPLATES, _DEFAULT_CFG)
GUARD_CHECK_META = _build_meta_dict(_GUARD_TEMPLATES, _DEFAULT_CFG)
PUNCH_CHECK_META = _build_meta_dict(_PUNCH_TEMPLATES, _DEFAULT_CFG)
BODY_POSTURE_CHECK_META = _build_meta_dict(_BODY_POSTURE_TEMPLATES, _DEFAULT_CFG)
STEP_CHECK_META = _build_meta_dict(_STEP_TEMPLATES, _DEFAULT_CFG)
STRAIGHT_PRIVATE_META = _build_meta_dict(_STRAIGHT_TEMPLATES, _DEFAULT_CFG)
HOOK_PRIVATE_META = _build_meta_dict(_HOOK_TEMPLATES, _DEFAULT_CFG)
KICK_PRIVATE_META = _build_meta_dict(_KICK_TEMPLATES, _DEFAULT_CFG)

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
