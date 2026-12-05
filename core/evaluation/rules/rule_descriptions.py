"""检查标准的名称、身体部位、文字依据与动态渲染模板（纯数据与纯渲染，按公共域与动作私有域分区）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from core.evaluation.rules.threshold_catalog import RULE_THRESHOLD_SPECS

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

NameText = str | Callable[[Any], str]
StandardText = str | Callable[[Any], str]
RuleTextTemplate = tuple[NameText, str, StandardText]

_DEFAULT_CFG = SimpleNamespace(**{spec.key: spec.default_internal for spec in RULE_THRESHOLD_SPECS})


def _fmt_deg(value: float) -> str:
    rounded = round(float(value), 1)
    return f"{0.0 if abs(rounded) < 1e-9 else rounded:g}°"


def _fmt_ratio_fixed(value: float) -> str:
    num = float(value)
    return f"{round(num, 2):.2f}" if abs(num - round(num, 2)) < 1e-6 else f"{round(num, 4):g}"


def _fmt_compact(value: float) -> str:
    rounded = round(float(value), 4)
    return f"{0.0 if abs(rounded) < 1e-9 else rounded:g}"


def _fmt_pct(ratio: float) -> str:
    rounded = round(float(ratio) * 100.0, 2)
    return f"{0.0 if abs(rounded) < 1e-9 else rounded:g}%"


def _elbow_height_clause(internal_val: float, *, pre_punch: bool = False) -> str:
    pct = -float(internal_val) * 100.0
    tag = "先抬肘" if pre_punch else "抬肘"
    when = "起动前" if pre_punch else ""
    if pct > 1e-6:
        p = _fmt_pct(-float(internal_val))
        return f"{when}肘需低于肩膀至少 {p} 上身长（{when}抬高到距肩下不足 {p} 上身长即算{tag}）"
    if abs(pct) <= 1e-6:
        return f"{when}手肘不能抬高超过肩膀高度（{when}高过肩膀即算{tag}）"
    p = _fmt_pct(float(internal_val))
    return f"{when}手肘高过肩膀超过 {p} 上身长即算{tag}"


def _stance_torso_standard(cfg: Any) -> str:
    ratio = float(cfg.stance_torso_frontal_ratio)
    side_deg = math.degrees(math.atan(1.0 / ratio))
    return (
        "实战式要侧身站，胸口不能正朝前方；"
        f"同一时刻正面看到的肩宽超过侧面的 {ratio:.2f} 倍（侧身不足 {_fmt_deg(side_deg)}）就算错"
    )


def front_guard_jaw_standard(jaw_field: str) -> Callable[[Any], str]:
    """构造前手护颚动态标准渲染函数（直/摆拳与后低鞭腿各自绑定独立阈值）。"""

    def render(cfg: Any) -> str:
        dist = _fmt_ratio_fixed(getattr(cfg, jaw_field))
        return f"发力时前手要及时收回来护住下巴；手腕离嘴边超过 {dist} 倍上身长算没护住"

    return render


def kick_guard_drop_standard(cfg: Any) -> str:
    """踢腿护手掉肩动态标准（前/后低鞭腿共用展示文本，各自绑定独立阈值）。"""
    side = _fmt_ratio_fixed(cfg.kick_guard_drop_side)
    front = _fmt_ratio_fixed(cfg.kick_guard_drop_front)
    return (
        "踢腿时护脸的手不能明显往下掉；"
        f"前低鞭腿手腕掉到肩下超过 {side} 倍上身长、后低鞭腿超过 {front} 倍上身长算掉手"
    )


def kick_guard_back_standard(cfg: Any) -> str:
    """踢腿护肘后拉动态标准（前/后低鞭腿共用展示文本，各自绑定独立阈值）。"""
    side = _fmt_ratio_fixed(cfg.kick_guard_back_side)
    front = _fmt_ratio_fixed(cfg.kick_guard_back_front)
    return (
        "踢腿时护手肘不能明显往背后拉；"
        f"前低鞭腿退到背后超过 {side} 倍上身长、后低鞭腿超过 {front} 倍上身长算后拉"
    )


def rear_punch_hip_turn_standard(cfg: Any) -> str:
    """后手直/摆拳转胯动态标准。"""
    return (
        "打后手拳要充分拧腰送胯；"
        f"侧面看两胯宽度没比站好时收窄到 {_fmt_pct(cfg.hip_turn_width_ratio)} 以内，算没充分转腰"
    )


def punch_pivot_heel_standard(cfg: Any) -> str:
    """拳法发力脚蹬转提踵动态标准。"""
    lift = _fmt_ratio_fixed(cfg.punch_heel_lift_min)
    return (
        "出拳发力时同侧脚要蹬地提跟拧转；"
        f"侧面看发力脚脚跟没比站好时明显抬起（提跟不足 {lift} 倍上身长）算没蹬转"
    )


def kick_guard_elbow_standard(cfg: Any) -> str:
    """踢腿护手开肘亮肋动态标准。"""
    flare = _fmt_deg(cfg.kick_guard_elbow_flare)
    return f"踢腿时护手大臂贴近上身护住肋部；正面看大臂和身体夹角张开超过 {flare} 算开肘亮肋"


def front_straight_level_standard(cfg: Any) -> str:
    """前手直拳臂躯夹角齐肩动态标准。"""
    lo = _fmt_deg(90.0 - float(cfg.punch_level_deviation))
    hi = _fmt_deg(90.0 + float(cfg.punch_level_deviation))
    return (
        "前手直拳平直往前打，手臂大约与身体成直角；"
        f"侧面看手臂和身体夹角低于 {lo}（打太低）或高于 {hi}（打太高）算偏离肩平"
    )


def hook_level_standard(cfg: Any) -> str:
    """摆拳齐肩动态标准（独立绑定 hook_shoulder_height）。"""
    height = _fmt_ratio_fixed(cfg.hook_shoulder_height)
    return f"摆拳打到瞬间拳头要和肩膀大致齐平；手腕高于或低于肩膀超过 {height} 倍上身长算偏高或偏低"


_STANCE_TEMPLATES: dict[str, RuleTextTemplate] = {
    "stance_elbow": (
        lambda c: f"前手肘角不在{_fmt_deg(c.stance_elbow_min)}～{_fmt_deg(c.stance_elbow_max)}",
        "arm",
        lambda c: (
            f"前手自然架起微屈，大小臂夹角保持在 {_fmt_deg(c.stance_elbow_min)}～"
            f"{_fmt_deg(c.stance_elbow_max)}；折得太死（小于 {_fmt_deg(c.stance_elbow_min)}）"
            f"或伸得太直（大于 {_fmt_deg(c.stance_elbow_max)}）都算错"
        ),
    ),
    "stance_height": (
        "前手手腕低于肩",
        "hand",
        "前手抬高护脸，手腕不能掉到同侧肩膀下面",
    ),
    "stance_rear_guard": (
        "后手肘离身体过远",
        "arm",
        lambda c: (
            "后手手肘往肋部收紧，不能向外张开离上身中段超过 "
            f"{_fmt_ratio_fixed(c.stance_rear_guard_max)} 倍上身长（护下巴单独另查）"
        ),
    ),
    "stance_knee": (
        "单腿或双腿伸得过直",
        "knees",
        lambda c: (
            f"双腿保持微屈弹性；只要有一条腿几乎蹬直（膝盖夹角超过 {_fmt_deg(c.stance_knee_max)}）就算错"
        ),
    ),
    "stance_width": (
        "两脚站距过宽或过窄",
        "feet",
        lambda c: (
            f"两脚站距大约与肩同宽；窄于 {_fmt_compact(c.stance_width_min)} 倍肩宽"
            f"或宽于 {_fmt_compact(c.stance_width_max)} 倍肩宽都算错"
        ),
    ),
    "stance_toes": (
        "后脚外撇过度（脚尖落后于脚跟）",
        "step_foot",
        "实战式后脚保持斜向前方，不能过度向外撇；侧面看后脚尖落后到后脚跟后面就算错（不查前脚）",
    ),
    "stance_torso": (
        "躯干正向前方",
        "torso",
        _stance_torso_standard,
    ),
}

_GUARD_TEMPLATES: dict[str, RuleTextTemplate] = {
    "guard_shoulder": (
        "护手掉到肩膀以下",
        "hand",
        lambda c: (
            "出拳时另一只护脸的手要举在肩膀以上；手腕掉到肩下超过 "
            f"{_fmt_ratio_fixed(c.guard_shoulder_drop)} 倍上身长算掉手"
        ),
    ),
    "guard_back": (
        "护手肘明显退到身体后方",
        "hand",
        lambda c: (
            "护手从身前收回到身旁不算错，但手肘不能往身体背后拉扯超过 "
            f"{_fmt_ratio_fixed(c.guard_back)} 倍上身长"
        ),
    ),
    "guard_elbow": (
        "向上抬肘",
        "arm",
        lambda c: f"护手侧手肘自然下垂护肋，{_elbow_height_clause(c.elbow_raise)}",
    ),
    "guard_jaw": (
        "后手未护住下颚",
        "hand",
        lambda c: (
            "后手紧贴下巴旁做好防守；手腕离嘴边超过 "
            f"{_fmt_ratio_fixed(c.punch_recovery)} 倍上身长算没护住（夹臂贴肋单独另查）"
        ),
    ),
}

_PUNCH_TEMPLATES: dict[str, RuleTextTemplate] = {
    "punch_predrop": (
        "出拳前先下沉",
        "hand",
        lambda c: (
            "从护位直接出拳，起动前拳头不能先往下沉"
            f"（比站好时掉下超过 {_fmt_ratio_fixed(c.punch_drop)} 倍上身长算错；收拳绕回不算）"
        ),
    ),
    "punch_prepull": (
        "出拳前先向后拉手",
        "hand",
        lambda c: (
            "直接出拳不能先往后拉手蓄力；起动前手腕退到肩膀后面超过 "
            f"{_fmt_ratio_fixed(c.punch_pull)} 倍上身长算预摆拉手"
        ),
    ),
    "punch_recover": (
        "后手收回后未护住下颚",
        "hand",
        lambda c: (
            "后手打完必须收回下巴旁，不能停在胸口；收回后手腕离嘴边超过 "
            f"{_fmt_ratio_fixed(c.punch_recovery)} 倍上身长算没回位"
        ),
    ),
    "shoulder_level": (
        "出拳未与肩部齐平",
        "arm",
        lambda c: (
            "打到最远瞬间拳头要和肩膀大致齐平；手腕高于或低于肩膀超过 "
            f"{_fmt_ratio_fixed(c.shoulder_height)} 倍上身长算偏高或偏低"
        ),
    ),
    "punch_unrecovered": (
        "出拳后未及时收回",
        "hand",
        lambda c: (
            "打完拳要立刻收手回护位；打到最远后停在外面超过 "
            f"{_fmt_ratio_fixed(c.punch_unrecovered_hold_seconds)} 秒不收，或一直伸着不收回都算错"
        ),
    ),
    "combo_punch_pause": (
        "前后手衔接停顿过长",
        "hand",
        lambda c: (
            "前后手组合要连贯出击（边收前手边出后手最好）；前手收完后停顿超过 "
            f"{_fmt_ratio_fixed(c.combo_punch_pause_max)} 秒才出后手算脱节"
        ),
    ),
}

_BODY_POSTURE_TEMPLATES: dict[str, RuleTextTemplate] = {
    "head_down": (
        "踢腿时低头",
        "head",
        lambda c: (
            "动作时目视前方、不要低头看地；侧面看鼻尖相对肩膀的位置比站好时明显下沉"
            f"（超过 {_fmt_ratio_fixed(c.head_down_drop)} 倍上身长）算低头"
        ),
    ),
    "body_lean": (
        "踢腿时上体明显侧倾",
        "torso",
        lambda c: (
            "踢腿时上身尽量稳住、别歪得太狠；正面看两肩连线倾斜超过 "
            f"{_fmt_deg(c.body_lean_angle)} 算明显侧倾"
        ),
    ),
    "trunk_lean_sagittal": (
        "出拳时上体前倾或后仰",
        "torso",
        lambda c: (
            "出拳时上身保持直立中正；侧面看肩到胯的躯干中线向前趴或向后仰超过 "
            f"{_fmt_deg(c.trunk_sagittal_lean_angle)} 算错"
        ),
    ),
    "hip_turn": (
        "未充分翻胯",
        "hip",
        lambda c: (
            "发力时要明显转腰翻胯；正面看两胯宽度没比站好时收窄到 "
            f"{_fmt_pct(c.hip_turn_width_ratio)} 以内，算没充分转动"
        ),
    ),
    "pivot_heel": (
        "支撑脚未碾脚内旋",
        "step_foot",
        "踢腿发力时，支撑脚以前脚掌为轴充分内旋碾地，脚跟要转到脚尖前面；脚跟没转到脚尖前方算未碾脚内旋",
    ),
}

_STEP_TEMPLATES: dict[str, RuleTextTemplate] = {
    "step_feet_together": (
        "上步时两脚并拢过窄",
        "feet",
        lambda c: (
            "上步移动时保持前后步距，不能并脚站成一条线；侧身状态下，侧面看两脚跟前后距离小于 "
            f"{_fmt_compact(c.step_feet_together_ratio)} 倍侧面肩宽算并脚"
        ),
    ),
    "step_late_landing": (
        "脚步落稳晚于出拳",
        "step_foot",
        lambda c: (
            "上步和出拳要协调同步（先落脚或拳脚齐到）；脚落稳比出拳打到顶点晚超过 "
            f"{_fmt_ratio_fixed(c.step_late_landing_max)} 秒算步慢手快"
        ),
    ),
    "step_follow_missing": (
        "后手出拳时后脚未跟步",
        "step_foot",
        lambda c: (
            "前脚上步后，后脚要紧跟着向前滑步补位；后脚往前挪动不到 "
            f"{_fmt_ratio_fixed(c.step_follow_min_disp)} 倍上身长算没跟步"
        ),
    ),
    "step_overtake": (
        "跟步时后脚超过前脚",
        "step_foot",
        lambda c: (
            "跟步时后脚留在前脚后面，不能抢到前脚前面去；后脚踝跑到前脚踝前方（超过 "
            f"{_fmt_ratio_fixed(c.step_overtake_max)} 倍上身长）算越位"
        ),
    ),
}

_STRAIGHT_TEMPLATES: dict[str, RuleTextTemplate] = {
    "punch_extension": (
        "直拳出拳时肘未伸直",
        "arm",
        lambda c: (
            f"直拳打到最远时手臂要充分伸直；侧面看肘角小于 {_fmt_deg(c.punch_elbow)}"
            f"（距完全伸直 180° 留了 {_fmt_deg(180.0 - float(c.punch_elbow))} 余量）算没伸直"
        ),
    ),
    "punch_preelbow": (
        "出拳前先抬肘",
        "arm",
        lambda c: (
            f"后手直拳发力前肘部先沉着走直线，{_elbow_height_clause(c.punch_elbow_raise, pre_punch=True)}"
        ),
    ),
}

_HOOK_TEMPLATES: dict[str, RuleTextTemplate] = {
    "hook_arm_bend": (
        "摆拳大小臂弯屈角度不当",
        "arm",
        lambda c: (
            "摆拳打到瞬间大小臂尽量适中弯曲；"
            f"侧面看手腕收在肘后时小臂投影超过大臂长的 {_fmt_pct(c.hook_bend_tight_ratio)}（折得太紧），"
            f"或手腕伸到肘前时小臂投影超过大臂长的 {_fmt_pct(c.hook_bend_straight_ratio)}（甩成大抡臂）都算错"
        ),
    ),
    "hook_forearm_level": (
        "摆拳小臂未保持水平",
        "arm",
        lambda c: (
            "摆拳打到瞬间小臂要端平（肘和拳差不多一样高）；正面看小臂上下倾斜超过 "
            f"{_fmt_deg(c.hook_forearm_level_angle)} 算错"
        ),
    ),
    "hook_over_center": (
        "摆拳摆过身体中线过多",
        "hand",
        lambda c: (
            "摆拳打到身体正前方中线位置就要刹住；正面看拳头冲过两肩中点超过 "
            f"{_fmt_compact(c.hook_over_center_ratio)} 倍肩宽算摆过头"
        ),
    ),
}

_KICK_TEMPLATES: dict[str, RuleTextTemplate] = {
    "pad_step_missing": (
        "未做后脚垫步",
        "step_foot",
        lambda c: (
            "起前腿踢之前，后脚必须先往前垫一大步；后脚向前移动不到 "
            f"{_fmt_ratio_fixed(c.pad_step_min_disp)} 倍上身长算没垫步"
        ),
    ),
    "pad_step_overtake": (
        "垫步后脚超越前脚",
        "step_foot",
        lambda c: (
            "后脚垫上来最多和前脚并齐，不能踩到前脚前面去；起腿前后脚超过前脚 "
            f"{_fmt_ratio_fixed(c.pad_step_overtake_max)} 倍上身长算越前"
        ),
    ),
    "pad_step_pause": (
        "垫步落稳后停顿过长",
        "step_foot",
        lambda c: (
            "后脚垫稳后要立刻顺势起腿，不能先站定再踢；垫稳到起腿中间停顿超过 "
            f"{_fmt_ratio_fixed(c.pad_step_pause_max)} 秒算停顿过长"
        ),
    ),
    "kick_height": (
        "踢击高度过低或过高",
        "leg",
        lambda c: (
            "低鞭腿踢在对方大腿位置；腿蹬出最长时，踢脚脚尖高过支撑腿胯部超过 "
            f"{_fmt_ratio_fixed(c.kick_height_hip_margin)} 倍上身长（踢太高），"
            f"或低于支撑腿膝盖超过 {_fmt_ratio_fixed(c.kick_height_knee_margin)} 倍上身长（踢太低）都算错"
        ),
    ),
    "kick_retract": (
        "踢后未及时收腿直接落地",
        "leg",
        lambda c: (
            "踢完要先把小腿往回勾收再落地，不能直挺挺直接放脚；落地前脚踝还伸在胯前超过 "
            f"{_fmt_ratio_fixed(c.kick_retract_max_x)} 倍上身长算没收腿"
        ),
    ),
    "foot_flexed": (
        "脚背未绷直（勾脚尖）",
        "foot",
        lambda c: (
            "踢腿时脚尖往前绷直、不要勾着脚踢；膝盖—脚踝—脚尖连线夹角小于 "
            f"{_fmt_deg(c.foot_flexed_min_angle)} 算没绷直脚背"
        ),
    ),
    "arm_swing": (
        "未顺势向下甩手",
        "arm",
        lambda c: (
            "腿蹬出最长那一瞬间，同侧手臂要顺势往下甩开帮着发力；正面看手腕下垂不到 "
            f"{_fmt_ratio_fixed(c.arm_swing_drop)} 倍上身长"
            f"或手臂蜷着没甩开（肘角小于 {_fmt_deg(c.arm_swing_min_angle)}）算没甩手"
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


def _resolve_field(value: str | Callable[[Any], str], cfg: Any) -> str:
    return value(cfg) if callable(value) else value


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
