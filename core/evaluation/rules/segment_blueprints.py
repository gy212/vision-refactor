"""各动作段声明式检查蓝图：按公共项与动作独有项组合，并显式声明动态参数绑定与文案。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from core.evaluation.rules.kick_rules import support_foot_anti_swap
from core.evaluation.rules.rule_descriptions import (
    DOC,
    HOOK_SHOULDER_PARAMS,
    HOOK_STEP_SOURCE,
    KICK_PARAMS,
    KICK_SOURCE,
    PARAMS,
    SUMMARY,
    TEACHER_SOURCE,
    USER_20261105_SOURCE,
    USER_20261106_SOURCE,
    USER_20261108_SOURCE,
)


@dataclass(frozen=True)
class CheckBlueprint:
    """动作段内一条检查项的声明式蓝图：引用策略并显式声明动态参数字段绑定与标准文案。"""

    code: str
    phase: str
    role: str
    strategy: str
    source: str
    param_bindings: Mapping[str, str] = field(default_factory=dict)
    name: str | None = None
    standard: str | None = None
    view: str | None = None
    valid_ratio_override: float | None = None
    trigger_ratio_override: float | None = None
    mask_filter: Callable[..., np.ndarray] | None = None
    settled_tail: float | None = None


def _bind(*same_names: str, **mapped: str) -> dict[str, str]:
    bindings = {name: name for name in same_names}
    bindings.update(mapped)
    return bindings


def _stance_phase_blueprints(phase: str, doc_rows: str) -> tuple[CheckBlueprint, ...]:
    doc_source = f"{DOC} {doc_rows}"
    rows = (
        (
            "stance_elbow",
            "front",
            "elbow_angle_range",
            USER_20261106_SOURCE,
            _bind("stance_elbow_min", "stance_elbow_max"),
        ),
        ("stance_height", "front", "wrist_shoulder_floor", USER_20261105_SOURCE, {}),
        (
            "stance_rear_guard",
            "rear",
            "elbow_body_distance",
            USER_20261105_SOURCE,
            _bind("stance_rear_guard_max"),
        ),
        ("guard_jaw", "rear", "guard_wrist_jaw_distance", TEACHER_SOURCE, _bind("punch_recovery")),
        ("stance_knee", "", "knee_angle_limit", USER_20261106_SOURCE, _bind("stance_knee_max")),
        (
            "stance_width",
            "",
            "feet_paired_shoulder_ratio",
            USER_20261108_SOURCE,
            _bind("stance_width_min", "stance_width_max"),
        ),
        ("stance_toes", "", "rear_foot_toe_projection", doc_source, {}),
        (
            "stance_torso",
            "",
            "paired_shoulder_projection_ratio",
            doc_source,
            _bind("stance_torso_frontal_ratio"),
        ),
    )
    return tuple(
        CheckBlueprint(c, phase, r, s, src, b, settled_tail=0.5) for c, r, s, src, b in rows
    )


_FRONT_GUARD_JAW_STD = (
    "发力时前手要及时收回来护住下巴；手腕离嘴边超过约三分之一上身长"
    f"（{KICK_PARAMS['kick_guard_jaw_dist']:.2f} 倍）算没护住"
)
_KICK_GUARD_DROP_STD = (
    "踢腿时护脸的手不能明显往下掉；前低鞭腿手腕掉到肩下超过约三分之一上身长"
    f"（{KICK_PARAMS['kick_guard_drop_side']:.2f} 倍）、"
    f"后低鞭腿超过四分之一上身长（{KICK_PARAMS['kick_guard_drop_front']:.2f} 倍）算掉手"
)
_KICK_GUARD_BACK_STD = (
    "踢腿时护手肘不能明显往背后拉；前低鞭腿退到背后超过约三分之一上身长"
    f"（{KICK_PARAMS['kick_guard_back_side']:.2f} 倍）、"
    f"后低鞭腿超过五分之一上身长（{KICK_PARAMS['kick_guard_back_front']:.2f} 倍）算后拉"
)


def _punch_guard_blueprints(
    guard_role: str, *, source: str, include_jaw: bool = False
) -> tuple[CheckBlueprint, ...]:
    rows = (
        ("guard_shoulder", "wrist_shoulder_drop", source, _bind("guard_shoulder_drop")),
        ("guard_back", "elbow_behind_body", USER_20261105_SOURCE, _bind("guard_back")),
        ("guard_elbow", "elbow_shoulder_height", source, _bind("elbow_raise")),
    )
    items: list[CheckBlueprint] = []
    for phase in ("motion", "finish"):
        items.extend(CheckBlueprint(c, phase, guard_role, s, src, b) for c, s, src, b in rows)
        if include_jaw and phase == "finish":
            items.append(
                CheckBlueprint(
                    "guard_jaw",
                    phase,
                    guard_role,
                    "guard_wrist_jaw_distance",
                    source,
                    _bind("punch_recovery"),
                    name="前手未护住下颚",
                    standard=_FRONT_GUARD_JAW_STD,
                )
            )
    return tuple(items)


def _rear_punch_common_blueprints() -> tuple[CheckBlueprint, ...]:
    rows = (
        ("punch_predrop", "prepare", "prepunch_wrist_drop", _bind("punch_drop")),
        ("punch_prepull", "prepare", "prepunch_wrist_pull", _bind("punch_pull")),
        ("punch_recover", "recovered", "returned_wrist_jaw_distance", _bind("punch_recovery")),
    )
    return tuple(CheckBlueprint(c, p, "rear", s, TEACHER_SOURCE, b) for c, p, s, b in rows)


def _punch_posture_blueprints(att_role: str) -> tuple[CheckBlueprint, ...]:
    """全部 4 个拳法段共用的 10 项公共姿态与发力规则包。"""
    hip_view = "front" if att_role == "front" else "side"
    hip_std = (
        None
        if att_role == "front"
        else (
            "打后手拳要充分拧腰送胯；侧面看两胯宽度没比站好时收窄到 "
            f"{KICK_PARAMS['hip_turn_width_ratio'] * 100:g}% 以内，算没充分转腰"
        )
    )
    items: list[CheckBlueprint] = [
        CheckBlueprint(
            "punch_unrecovered",
            "motion",
            att_role,
            "punch_post_peak_recovery",
            HOOK_STEP_SOURCE,
            _bind("punch_unrecovered_hold_seconds"),
        )
    ]
    rows = (
        (
            "trunk_lean_sagittal",
            "",
            "trunk_sagittal_tilt_angle",
            _bind("trunk_sagittal_lean_angle"),
            None,
            None,
            None,
        ),
        ("head_down", "", "nose_shoulder_drop", _bind("head_down_drop"), "出拳时低头", None, None),
        (
            "stance_knee",
            "",
            "knee_angle_limit",
            _bind("stance_knee_max"),
            "出拳时单腿或双腿伸得过直",
            None,
            None,
        ),
        (
            "hip_turn",
            att_role,
            "frontal_hip_width_ratio",
            _bind("hip_turn_width_ratio"),
            "出拳未充分转胯",
            hip_std,
            hip_view,
        ),
    )
    for phase in ("motion", "finish"):
        for code, role, strategy, bindings, name, std, view in rows:
            items.append(
                CheckBlueprint(
                    code,
                    phase,
                    role,
                    strategy,
                    HOOK_STEP_SOURCE,
                    bindings,
                    name=name,
                    standard=std,
                    view=view,
                )
            )
    items.append(
        CheckBlueprint(
            "pivot_heel",
            "finish",
            att_role,
            "punch_heel_lift_pivot",
            HOOK_STEP_SOURCE,
            _bind("punch_heel_lift_min"),
            name="出拳发力脚未蹬转提踵",
            standard="出拳发力时同侧脚要蹬地提跟拧转；侧面看发力脚脚跟没比站好时明显抬起（提跟不足 0.05 倍上身长）算没蹬转",
        )
    )
    return tuple(items)


def _hook_private_blueprints(att_role: str) -> tuple[CheckBlueprint, ...]:
    """摆拳打到瞬间（finish）独有 3 项私有检查。"""
    return (
        CheckBlueprint(
            "hook_arm_bend",
            "finish",
            att_role,
            "hook_forearm_upper_ratio",
            HOOK_STEP_SOURCE,
            _bind("hook_bend_tight_ratio", "hook_bend_straight_ratio"),
        ),
        CheckBlueprint(
            "hook_forearm_level",
            "finish",
            att_role,
            "hook_forearm_horizontal_angle",
            HOOK_STEP_SOURCE,
            _bind("hook_forearm_level_angle"),
        ),
        CheckBlueprint(
            "hook_over_center",
            "finish",
            att_role,
            "hook_wrist_over_center",
            HOOK_STEP_SOURCE,
            _bind("hook_over_center_ratio"),
        ),
    )


def _kick_guard_blueprints(
    phase: str, guard_role: str, *, guard_drop_key: str, guard_back_key: str, include_jaw: bool
) -> list[CheckBlueprint]:
    items = [
        CheckBlueprint(
            "guard_shoulder",
            phase,
            guard_role,
            "wrist_shoulder_drop",
            KICK_SOURCE,
            _bind(guard_shoulder_drop=guard_drop_key),
            standard=_KICK_GUARD_DROP_STD,
        ),
        CheckBlueprint(
            "guard_back",
            phase,
            guard_role,
            "elbow_behind_body",
            KICK_SOURCE,
            _bind(guard_back=guard_back_key),
            standard=_KICK_GUARD_BACK_STD,
        ),
        CheckBlueprint(
            "guard_elbow",
            phase,
            guard_role,
            "upper_arm_torso_flare",
            KICK_SOURCE,
            _bind("kick_guard_elbow_flare"),
            name="护手开肘亮肋",
            standard=(
                "踢腿时护手大臂贴近上身护住肋部；正面看大臂和身体夹角张开超过 "
                f"{KICK_PARAMS['kick_guard_elbow_flare']:g}° 算开肘亮肋"
            ),
        ),
    ]
    if include_jaw:
        items.append(
            CheckBlueprint(
                "guard_jaw",
                phase,
                "front",
                "guard_wrist_jaw_distance",
                KICK_SOURCE,
                _bind(punch_recovery="kick_guard_jaw_dist"),
                name="前手未护住下颚",
                standard=_FRONT_GUARD_JAW_STD,
            )
        )
    return items


def _low_kick_blueprints(
    role: str, *, guard_drop_key: str, guard_back_key: str, include_jaw: bool, include_retract: bool
) -> tuple[CheckBlueprint, ...]:
    guard_role = "rear" if role == "front" else "front"
    items: list[CheckBlueprint] = []
    posture_rows = (
        ("hip_turn", role, "frontal_hip_width_ratio", _bind("hip_turn_width_ratio")),
        ("head_down", "", "nose_shoulder_drop", _bind("head_down_drop")),
        ("body_lean", "", "shoulder_line_tilt_angle", _bind("body_lean_angle")),
    )
    for phase in ("motion", "finish"):
        items.extend(
            _kick_guard_blueprints(
                phase,
                guard_role,
                guard_drop_key=guard_drop_key,
                guard_back_key=guard_back_key,
                include_jaw=include_jaw,
            )
        )
        items.extend(CheckBlueprint(c, phase, r, s, KICK_SOURCE, b) for c, r, s, b in posture_rows)
    finish_rows = (
        (
            "foot_flexed",
            "finish",
            role,
            "kick_ankle_extension_angle",
            _bind("foot_flexed_min_angle"),
            None,
        ),
        (
            "arm_swing",
            "finish",
            role,
            "arm_downward_extension",
            _bind("arm_swing_drop", "arm_swing_min_angle"),
            None,
        ),
        (
            "pivot_heel",
            "finish",
            guard_role,
            "support_foot_turn_projection",
            {},
            support_foot_anti_swap,
        ),
        (
            "kick_height",
            "finish",
            role,
            "kick_peak_height_band",
            _bind("kick_height_hip_margin", "kick_height_knee_margin"),
            None,
        ),
    )
    items.extend(
        CheckBlueprint(c, p, r, s, KICK_SOURCE, b, mask_filter=mf)
        for c, p, r, s, b, mf in finish_rows
    )
    if include_retract:
        items.append(
            CheckBlueprint(
                "kick_retract",
                "retract",
                role,
                "retract_ankle_reach",
                KICK_SOURCE,
                _bind("kick_retract_max_x"),
            )
        )
    return tuple(items)


_FRONT_STRAIGHT_LEVEL_STD = (
    "前手直拳平直往前打，手臂大约与身体成直角；侧面看手臂和身体夹角低于 "
    f"{90 - PARAMS['punch_level_deviation']:g}°（打太低）或高于 "
    f"{90 + PARAMS['punch_level_deviation']:g}°（打太高）算偏离肩平"
)
_HOOK_LEVEL_STD = (
    "摆拳打到瞬间拳头要和肩膀大致齐平；手腕高于或低于肩膀超过约五分之一上身长"
    f"（{HOOK_SHOULDER_PARAMS['shoulder_height']:.2f} 倍）算偏高或偏低"
)

STANCE_START_BLUEPRINTS: tuple[CheckBlueprint, ...] = _stance_phase_blueprints("start", "第3～9行")
STANCE_END_BLUEPRINTS: tuple[CheckBlueprint, ...] = _stance_phase_blueprints("end", "第12～18行")

SEGMENT_CHECK_BLUEPRINTS: dict[str, tuple[CheckBlueprint, ...]] = {
    "stance": (*STANCE_START_BLUEPRINTS, *STANCE_END_BLUEPRINTS),
    "front_straight": (
        *_punch_guard_blueprints("rear", source=f"{DOC} 第10行"),
        CheckBlueprint(
            "shoulder_level",
            "finish",
            "front",
            "arm_torso_angle",
            USER_20261106_SOURCE,
            _bind("punch_level_deviation"),
            standard=_FRONT_STRAIGHT_LEVEL_STD,
        ),
        CheckBlueprint(
            "punch_extension",
            "finish",
            "front",
            "elbow_extension_at_peak",
            USER_20261105_SOURCE,
            _bind("punch_elbow"),
        ),
        *_punch_posture_blueprints("front"),
    ),
    "rear_straight": (
        *_rear_punch_common_blueprints(),
        CheckBlueprint(
            "punch_preelbow",
            "prepare",
            "rear",
            "prepunch_elbow_height",
            TEACHER_SOURCE,
            _bind("punch_elbow_raise"),
        ),
        *_punch_guard_blueprints("front", source=f"{DOC} 第11行", include_jaw=True),
        CheckBlueprint(
            "punch_extension",
            "finish",
            "rear",
            "elbow_extension_at_peak",
            USER_20261105_SOURCE,
            _bind("punch_elbow"),
        ),
        CheckBlueprint(
            "shoulder_level",
            "finish",
            "rear",
            "wrist_shoulder_height_gap",
            SUMMARY,
            _bind("shoulder_height"),
            view="side",
        ),
        *_punch_posture_blueprints("rear"),
    ),
    "front_hook": (
        *_punch_guard_blueprints("rear", source=SUMMARY),
        CheckBlueprint(
            "shoulder_level",
            "finish",
            "front",
            "wrist_shoulder_height_gap",
            HOOK_STEP_SOURCE,
            _bind(shoulder_height="hook_shoulder_height"),
            standard=_HOOK_LEVEL_STD,
            view="any",
        ),
        *_hook_private_blueprints("front"),
        *_punch_posture_blueprints("front"),
    ),
    "rear_hook": (
        *_rear_punch_common_blueprints(),
        *_punch_guard_blueprints("front", source=SUMMARY, include_jaw=True),
        CheckBlueprint(
            "shoulder_level",
            "finish",
            "rear",
            "wrist_shoulder_height_gap",
            HOOK_STEP_SOURCE,
            _bind(shoulder_height="hook_shoulder_height"),
            standard=_HOOK_LEVEL_STD,
            view="any",
        ),
        *_hook_private_blueprints("rear"),
        *_punch_posture_blueprints("rear"),
    ),
    "combo_transition": (
        CheckBlueprint(
            "combo_punch_pause",
            "motion",
            "",
            "combo_punch_pause_gap",
            HOOK_STEP_SOURCE,
            _bind("combo_punch_pause_max"),
        ),
    ),
    "step_footwork": (
        CheckBlueprint(
            "step_feet_together",
            "motion",
            "",
            "step_feet_together_paired",
            HOOK_STEP_SOURCE,
            _bind("step_feet_together_ratio"),
        ),
        CheckBlueprint(
            "step_late_landing",
            "motion",
            "",
            "step_landing_sync",
            HOOK_STEP_SOURCE,
            _bind("step_late_landing_max"),
        ),
        CheckBlueprint(
            "step_follow_missing",
            "motion",
            "rear",
            "foot_forward_displacement",
            HOOK_STEP_SOURCE,
            _bind("step_follow_min_disp"),
        ),
        CheckBlueprint(
            "step_overtake",
            "motion",
            "rear",
            "rear_foot_overtake",
            HOOK_STEP_SOURCE,
            _bind("step_overtake_max"),
        ),
    ),
    "pad_step": (
        CheckBlueprint(
            "pad_step_missing",
            "prepare",
            "rear",
            "foot_forward_displacement",
            KICK_SOURCE,
            _bind("pad_step_min_disp"),
        ),
        CheckBlueprint(
            "pad_step_overtake",
            "prepare",
            "rear",
            "rear_foot_overtake",
            KICK_SOURCE,
            _bind("pad_step_overtake_max"),
        ),
        CheckBlueprint(
            "pad_step_pause",
            "prepare",
            "rear",
            "pad_step_settle_pause",
            KICK_SOURCE,
            _bind("pad_step_pause_max"),
        ),
    ),
    "front_low_kick": _low_kick_blueprints(
        "front",
        guard_drop_key="kick_guard_drop_side",
        guard_back_key="kick_guard_back_side",
        include_jaw=False,
        include_retract=True,
    ),
    "rear_low_kick": _low_kick_blueprints(
        "rear",
        guard_drop_key="kick_guard_drop_front",
        guard_back_key="kick_guard_back_front",
        include_jaw=True,
        include_retract=False,
    ),
}
