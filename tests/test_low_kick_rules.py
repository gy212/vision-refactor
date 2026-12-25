# -*- coding: utf-8 -*-
"""低鞭腿（上步前低鞭腿、前低鞭腿、原地后低鞭腿）编排、逐次切分、规则测量与标定门禁回归测试。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.evaluation import (  # noqa: E402
    FeedbackConfig,
    evaluate_series,
    judge_views,
    series_from_raw,
)
from core.evaluation.action_catalog import (  # noqa: E402
    ACTION_SEGMENTS,
    ACTIONS,
    PHASES,
    SEGMENT_LABELS,
    action_definition,
)
from core.evaluation.action_timing import NEEDS_KICK_SIDE, NEEDS_SIDE, shared_timeline  # noqa: E402
from core.evaluation.body_sides import sides_for_stance  # noqa: E402
from core.evaluation.kick_events import segment_kick_events  # noqa: E402
from core.evaluation.measures.feet import (  # noqa: E402
    measure_foot_forward_displacement,
    measure_rear_foot_overtake_frames,
)
from core.evaluation.measures.guard import measure_guard_elbow_flare  # noqa: E402
from core.evaluation.measures.kicks import (  # noqa: E402
    kicking_leg_side_safe,
    measure_foot_flexed,
    measure_kick_height,
    measure_kick_retract_segment,
    measure_pad_step_pause,
)
from core.evaluation.measures.posture import measure_body_lean  # noqa: E402
from core.evaluation.rule_checks import ACTION_BY_NAME  # noqa: E402
from core.evaluation.rules.kick_rules import kick_landmarks  # noqa: E402
from core.evaluation.rules.sanda_v5 import build_checks  # noqa: E402
from core.evaluation.scoring import exam_pool  # noqa: E402
from core.pose.landmarks import (  # noqa: E402
    L_HIP,
    L_SHOULDER,
    MOUTH_L,
    MOUTH_R,
    NOSE,
    R_HIP,
    R_SHOULDER,
)
from core.pose.raw_series import Pose33RawSeries  # noqa: E402
from core.reporting.issue_groups import group_action_issues  # noqa: E402
from core.reporting.practice_model import build_report_model  # noqa: E402


def _make_kick_sequence(
    *,
    stance: str = "left",
    view: str = "side",
    n_kicks: int = 2,
    fps: float = 30.0,
    stance_frames: int = 25,
    pad_frames: int = 14,
    pad_disp: float = 0.22,
    pad_overtake: float | None = -0.02,
    pad_pause_s: float = 0.0,
    retract_offset: float = 0.04,
    drop_guard_shoulder: bool = False,
    omit_arm_swing: bool = False,
    in_place_landing: bool = False,
    missing_head_frames: int = 0,
    mask_ankle_on_first_peak: bool = False,
) -> tuple[np.ndarray, dict]:
    """构造可运行完整练习/考试链路的合成正侧双视角 Pose33 序列（含可注入动作缺陷）。"""
    dir_x = 1.0 if stance == "left" else -1.0
    scale = fps / 30.0
    kick_peak_off = max(3, int(round(10 * scale)))
    kick_len = max(6, int(round(22 * scale)))
    tail_len = max(10, int(round(25 * scale)))
    pause_frames = int(round(pad_pause_s * fps))
    default_total = 35 + n_kicks * 60 + 25 + n_kicks * max(0, pause_frames)
    min_total = stance_frames + n_kicks * (pad_frames + max(0, pause_frames) + kick_len + tail_len)
    total = max(default_total, min_total + 10)

    lm = np.zeros((total, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.95
    f_sh, f_el, f_wr, f_hp, f_kn, f_ak, f_hl, f_to = sides_for_stance("front", stance)
    r_sh, r_el, r_wr, r_hp, r_kn, r_ak, r_hl, r_to = sides_for_stance("rear", stance)

    if view == "side":
        lm[:, NOSE, :2] = (0.50 + 0.04 * dir_x, 0.12)
        lm[:, MOUTH_L, :2] = (0.50 + 0.03 * dir_x, 0.14)
        lm[:, MOUTH_R, :2] = (0.50 + 0.03 * dir_x, 0.14)
        lm[:, f_sh, :2] = (0.50, 0.25)
        lm[:, r_sh, :2] = (0.50, 0.25)
        lm[:, f_hp, :2] = (0.50, 0.55)
        lm[:, r_hp, :2] = (0.50, 0.55)
        # 默认高架护手与预备姿势
        lm[:, f_el, :2] = (0.50 + 0.04 * dir_x, 0.30)
        lm[:, f_wr, :2] = (0.50 + 0.08 * dir_x, 0.18)
        lm[:, r_el, :2] = (0.50 + 0.03 * dir_x, 0.30)
        lm[:, r_wr, :2] = (0.50 + 0.06 * dir_x, 0.18)
        lm[:, f_kn, :2] = (0.50 + 0.10 * dir_x, 0.73)
        lm[:, f_ak, :2] = (0.50 + 0.14 * dir_x, 0.90)
        lm[:, f_hl, :2] = (0.50 + 0.13 * dir_x, 0.92)
        lm[:, f_to, :2] = (0.50 + 0.17 * dir_x, 0.92)
        lm[:, r_kn, :2] = (0.50 - 0.08 * dir_x, 0.73)
        lm[:, r_ak, :2] = (0.50 - 0.10 * dir_x, 0.90)
        lm[:, r_hl, :2] = (0.50 - 0.11 * dir_x, 0.92)
        lm[:, r_to, :2] = (0.50 - 0.07 * dir_x, 0.92)
    else:
        lm[:, NOSE, :2] = (0.50, 0.12)
        lm[:, MOUTH_L, :2] = (0.49, 0.14)
        lm[:, MOUTH_R, :2] = (0.51, 0.14)
        lm[:, L_SHOULDER, :2] = (0.40, 0.25)
        lm[:, R_SHOULDER, :2] = (0.60, 0.25)
        lm[:, L_HIP, :2] = (0.44, 0.55)
        lm[:, R_HIP, :2] = (0.56, 0.55)
        lm[:, f_el, :2] = (0.41, 0.30)
        lm[:, f_wr, :2] = (0.44, 0.18)
        lm[:, r_el, :2] = (0.59, 0.30)
        lm[:, r_wr, :2] = (0.56, 0.18)
        lm[:, [f_kn, r_kn], 1] = 0.73
        lm[:, [f_ak, r_ak], 1] = 0.90
        lm[:, [f_hl, r_hl], 1] = 0.92
        lm[:, [f_to, r_to], 1] = 0.92
        lm[:, f_kn, 0] = 0.43 if stance == "left" else 0.57
        lm[:, f_ak, 0] = 0.43 if stance == "left" else 0.57
        lm[:, f_hl, 0] = 0.42 if stance == "left" else 0.58
        lm[:, f_to, 0] = 0.44 if stance == "left" else 0.56
        lm[:, r_kn, 0] = 0.57 if stance == "left" else 0.43
        lm[:, r_ak, 0] = 0.57 if stance == "left" else 0.43
        lm[:, r_hl, 0] = 0.58 if stance == "left" else 0.42
        lm[:, r_to, 0] = 0.56 if stance == "left" else 0.44

    cursor = stance_frames
    for rep in range(n_kicks):
        pad_start = cursor
        pad_end = pad_start + pad_frames
        kick_start = pad_end + pause_frames
        kick_peak = kick_start + kick_peak_off
        kick_end = kick_start + kick_len

        if view == "side":
            rear_start_x = 0.50 - 0.10 * dir_x
            if pad_overtake is None or pad_disp < 0.05:
                rear_target_x = rear_start_x + pad_disp * dir_x
            else:
                rear_target_x = (
                    max(
                        rear_start_x * dir_x + pad_disp,
                        (0.50 + 0.14 * dir_x) * dir_x + pad_overtake,
                    )
                    * dir_x
                )
            for i in range(pad_start, pad_end + 1):
                u = (i - pad_start) / max(1, pad_end - pad_start)
                lm[i, r_ak, 0] = rear_start_x + u * (rear_target_x - rear_start_x)
                lm[i, r_kn, 0] = lm[i, r_ak, 0] + 0.02 * dir_x
                lm[i, r_hl, 0] = lm[i, r_ak, 0] - 0.01 * dir_x
                lm[i, r_to, 0] = lm[i, r_ak, 0] + 0.03 * dir_x
            if pause_frames > 0:
                lm[pad_end + 1 : kick_start, r_ak, 0] = rear_target_x
                lm[pad_end + 1 : kick_start, r_kn, 0] = rear_target_x + 0.02 * dir_x
                lm[pad_end + 1 : kick_start, r_hl, 0] = rear_target_x - 0.01 * dir_x
                lm[pad_end + 1 : kick_start, r_to, 0] = rear_target_x + 0.03 * dir_x

            # 垫步落稳后支撑脚站在落点并碾脚内旋（heel 领先于 toe），踢腿抬膝绷脚背
            lm[kick_start : kick_end + 1, r_ak, 0] = rear_target_x
            lm[kick_start : kick_end + 1, r_kn, 0] = rear_target_x + 0.02 * dir_x
            lm[kick_start : kick_end + 1, r_hl, 0] = rear_target_x - 0.01 * dir_x
            lm[kick_start : kick_end + 1, r_to, 0] = rear_target_x - 0.02 * dir_x
            land_x = 0.50 + (0.24 if in_place_landing else 0.14) * dir_x
            for i in range(kick_start, kick_end + 1):
                if i <= kick_peak:
                    u = (i - kick_start) / max(1, kick_peak - kick_start)
                    ank_y = 0.90 - 0.25 * u
                    ank_x = 0.50 + (0.14 + 0.22 * u) * dir_x
                else:
                    u = (i - kick_peak) / max(1, kick_end - kick_peak)
                    ank_y = 0.65 + 0.25 * u
                    end_x = 0.50 + retract_offset * dir_x
                    if u < 0.7:
                        ank_x = 0.50 + (0.36 - (u / 0.7) * (0.36 - retract_offset)) * dir_x
                    else:
                        ank_x = end_x if not in_place_landing else land_x
                kn_x = ank_x - 0.08 * dir_x
                kn_y = 0.55 + (ank_y - 0.55) * 0.55
                shin_dx, shin_dy = ank_x - kn_x, ank_y - kn_y
                shin_len = math.hypot(shin_dx, shin_dy)
                lm[i, f_ak, :2] = (ank_x, ank_y)
                lm[i, f_kn, :2] = (kn_x, kn_y)
                lm[i, f_to, :2] = (
                    ank_x + 0.04 * shin_dx / shin_len,
                    ank_y + 0.04 * shin_dy / shin_len,
                )
                lm[i, f_hl, :2] = (ank_x - 0.02 * dir_x, ank_y + 0.02)

            if in_place_landing:
                lm[kick_end + 1 :, f_ak, :2] = (land_x, 0.90)
                lm[kick_end + 1 :, f_kn, :2] = (land_x - 0.02 * dir_x, 0.73)
                lm[kick_end + 1 :, f_to, :2] = (land_x + 0.03 * dir_x, 0.92)
                lm[kick_end + 1 :, f_hl, :2] = (land_x - 0.01 * dir_x, 0.92)

            if mask_ankle_on_first_peak and rep == 0:
                lm[kick_peak - 3 : kick_peak + 4, f_ak, 3] = 0.0

            if drop_guard_shoulder:
                lm[kick_start : kick_end + 1, r_wr, 1] = 0.44
                lm[kick_start : kick_end + 1, r_el, 1] = 0.36
        else:
            # 正面踢腿期间翻胯收窄两髋水平间距
            lm[kick_start : kick_end + 1, L_HIP, 0] = 0.46
            lm[kick_start : kick_end + 1, R_HIP, 0] = 0.54

        if not omit_arm_swing:
            swing_sh_x = lm[kick_start : kick_end + 1, f_sh, 0]
            lm[kick_start : kick_end + 1, f_el, 0] = swing_sh_x
            lm[kick_start : kick_end + 1, f_el, 1] = 0.37
            lm[kick_start : kick_end + 1, f_wr, 0] = swing_sh_x
            lm[kick_start : kick_end + 1, f_wr, 1] = 0.49

        cursor = kick_end + tail_len

    if missing_head_frames > 0:
        lm[:missing_head_frames, :, 3] = 0.0

    meta = {"width": 100, "height": 100, "fps": float(fps), "start_frame": 0}
    return lm, meta


make_kick_sequence = _make_kick_sequence


def test_kick_catalog_and_aliases():
    assert action_definition("step_front_low_kick").segments == (
        "pad_step",
        "front_low_kick",
    )
    assert ACTION_SEGMENTS["step_front_low_kick"] == ("pad_step", "front_low_kick")
    assert action_definition("front_low_kick").segments == ("front_low_kick",)
    assert action_definition("rear_low_kick").segments == ("rear_low_kick",)
    for name in ("step_front_low_kick", "front_low_kick", "rear_low_kick"):
        assert action_definition(name).timing == "side_kick"
        assert not hasattr(action_definition(name), "stances")
    assert action_definition("step_front_low_kick").scoring == "per_repetition"
    assert action_definition("front_low_kick").scoring == "whole_clip"
    assert action_definition("rear_low_kick").scoring == "per_repetition"
    assert ACTION_BY_NAME["原地后低鞭腿"] == "rear_low_kick"
    assert ACTIONS["rear_low_kick"] == "后低鞭腿"
    assert SEGMENT_LABELS["pad_step"] == "后脚垫步"
    assert PHASES["retract"] == "收腿过程"
    assert kick_landmarks("arm_downward_extension", "front", "left", "front") == (
        11,
        13,
        15,
    )


def test_kick_segment_reuse_and_strategy_isolation():
    step_checks = [
        c
        for c in build_checks("step_front_low_kick", "left", pose_variant="heavy")
        if c["segment"] == "front_low_kick"
    ]
    single_checks = [
        c
        for c in build_checks("front_low_kick", "left", pose_variant="heavy")
        if c["segment"] == "front_low_kick"
    ]

    def _sig(items):
        return [
            (
                c["code"],
                c["phase"],
                c["bodyPart"],
                c["strategy"],
                c.get("primaryView"),
            )
            for c in items
        ]

    assert step_checks
    assert _sig(step_checks) == _sig(single_checks)

    straight_elbow = [
        c
        for c in build_checks("front_straight", "left")
        if c["segment"] == "front_straight" and c["code"] == "guard_elbow"
    ]
    kick_elbow = [
        c
        for c in build_checks("front_low_kick", "left")
        if c["segment"] == "front_low_kick" and c["code"] == "guard_elbow"
    ]
    assert straight_elbow and all(c["strategy"] == "elbow_shoulder_height" for c in straight_elbow)
    assert kick_elbow and all(c["strategy"] == "upper_arm_torso_flare" for c in kick_elbow)


def test_kick_checks_enabled_across_all_models():
    for action, expected_total in (
        ("step_front_low_kick", 36),
        ("front_low_kick", 33),
        ("rear_low_kick", 34),
    ):
        full_checks = build_checks(action, "left", pose_variant="full")
        assert len(full_checks) == expected_total
        assert build_checks(action, "left", pose_variant="lite") == full_checks
        assert build_checks(action, "left", pose_variant="heavy") == full_checks
        assert all("availability" not in c and "blockedReason" not in c for c in full_checks)


def test_kick_side_repetition_splitting_and_exam_pool_compat():
    for stance in ("left", "right"):
        lm_side, meta = _make_kick_sequence(stance=stance, view="side", n_kicks=2)
        reps = segment_kick_events(series_from_raw(lm_side, meta), "step_front_low_kick", stance)
        assert len(reps) == 2

    lm_single, meta = _make_kick_sequence(stance="left", view="side", n_kicks=1)
    assert (
        len(segment_kick_events(series_from_raw(lm_single, meta), "step_front_low_kick", "left"))
        == 1
    )

    lm_head, meta = _make_kick_sequence(
        stance="left", view="side", n_kicks=2, missing_head_frames=12
    )
    assert (
        len(segment_kick_events(series_from_raw(lm_head, meta), "step_front_low_kick", "left")) == 2
    )

    lm_masked, meta = _make_kick_sequence(
        stance="left", view="side", n_kicks=2, mask_ankle_on_first_peak=True
    )
    assert (
        len(segment_kick_events(series_from_raw(lm_masked, meta), "step_front_low_kick", "left"))
        == 2
    )

    lm_inplace, meta = _make_kick_sequence(
        stance="left", view="side", n_kicks=2, in_place_landing=True
    )
    events = segment_kick_events(series_from_raw(lm_inplace, meta), "step_front_low_kick", "left")
    assert len(events) == 2
    assert all(ev["closed"] for ev in events)

    lm_exam, meta_exam = _make_kick_sequence(stance="left", view="side", n_kicks=2)
    raw_series = Pose33RawSeries(lm_exam, meta_exam)
    cfg = FeedbackConfig(pose_variant="heavy")
    # 兼容原有双参数 side_repetitions 与统一入口 action_side_repetitions
    assert exam_pool.side_repetitions(raw_series, cfg) == []
    assert len(exam_pool.action_side_repetitions(raw_series, "step_front_low_kick", cfg)) == 2
    assert exam_pool.action_side_repetitions(raw_series, "front_low_kick", cfg) == []


def test_kick_geometry_thresholds_and_anti_swap_masking():
    n = 15
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.95
    lm[:, NOSE, :2] = (0.54, 0.12)
    lm[:, L_SHOULDER, :2] = (0.50, 0.25)
    lm[:, R_SHOULDER, :2] = (0.50, 0.25)
    lm[:, L_HIP, :2] = (0.50, 0.55)
    lm[:, R_HIP, :2] = (0.50, 0.55)  # torso = 0.30
    lm[:, 25, :2] = (0.55, 0.75)  # front knee
    lm[:, 26, :2] = (0.45, 0.75)  # rear knee
    lm[:, 27, :2] = (0.60, 0.90)  # front ankle
    lm[:, 28, :2] = (0.40, 0.90)  # rear ankle
    mask = np.ones((n, 33), dtype=bool)
    times = np.arange(n, dtype=float) / 30.0

    # pad_step_missing：0.05/0.30=0.17 < 0.45 违规；0.18/0.30=0.60 通过
    lm_small = lm.copy()
    lm_small[:, 28, 0] = np.linspace(0.40, 0.45, n)
    bad, valid, _ = measure_foot_forward_displacement(
        lm_small, mask, times, 28, min_disp=0.45, facing=1.0, label="垫步后脚前推距离"
    )
    assert isinstance(valid, np.ndarray) and valid.shape == (n,) and valid.all() and bad
    lm_good = lm.copy()
    lm_good[:, 28, 0] = np.linspace(0.40, 0.58, n)
    bad, valid, _ = measure_foot_forward_displacement(
        lm_good, mask, times, 28, min_disp=0.45, facing=1.0, label="垫步后脚前推距离"
    )
    assert isinstance(valid, np.ndarray) and valid.shape == (n,) and valid.all() and not bad

    # pad_step_overtake：允许两脚并齐(=0.0)，>0.20 判超越
    lm_flush = lm.copy()
    lm_flush[:, 28, 0] = 0.60
    bad, valid, _ = measure_rear_foot_overtake_frames(
        lm_flush, mask, 28, 27, overtake_max=0.20, facing=1.0, mode="tail_median"
    )
    assert (
        isinstance(valid, np.ndarray)
        and valid.shape == (n,)
        and valid.all()
        and not bool(bad.any())
    )
    lm_over = lm.copy()
    lm_over[:, 28, 0] = 0.70  # (0.70 - 0.60) / 0.30 = 0.33 > 0.20
    bad, valid, _ = measure_rear_foot_overtake_frames(
        lm_over, mask, 28, 27, overtake_max=0.20, facing=1.0, mode="tail_median"
    )
    assert isinstance(valid, np.ndarray) and valid.shape == (n,) and valid.all() and bool(bad.any())

    # pad_step_pause：落稳停顿 > 0.60s 违规
    t_long = np.linspace(0.0, 1.2, 36)
    lm_pause = np.repeat(lm[:1], 36, axis=0)
    lm_pause[:8, 28, 0] = np.linspace(0.40, 0.58, 8)
    lm_pause[8:, 28, 0] = 0.58
    bad, valid, _ = measure_pad_step_pause(
        lm_pause, np.ones((36, 33), dtype=bool), t_long, "left", facing=1.0
    )
    assert isinstance(valid, np.ndarray) and valid.shape == (36,) and valid.all() and bad

    # kick_height：高过支撑腿髋 (< -0.06) 或明显低于支撑膝 (> +0.08) 均违规
    torso = np.full(n, 0.30)
    lm_h = lm.copy()
    lm_h[:, 31, 1] = 0.66  # 处于支撑腿髋 0.55 与支撑膝 0.75 之间
    bad_arr, val_arr, det_h = measure_kick_height(lm_h, mask, torso, 31, 24, 26)
    assert val_arr.all() and not bad_arr.any() and "脚尖高出支撑胯" in det_h
    lm_h[:, 31, 1] = 0.50  # (0.50 - 0.55)/0.30 = -0.167 < -0.06
    assert measure_kick_height(lm_h, mask, torso, 31, 24, 26)[0].all()
    lm_h[:, 31, 1] = 0.80  # (0.80 - 0.75)/0.30 = +0.167 > +0.08
    assert measure_kick_height(lm_h, mask, torso, 31, 24, 26)[0].all()

    # kick_retract：落地前未收脚 > 0.40 违规
    lm_ret = lm.copy()
    lm_ret[:, 27, 0] = 0.70  # (0.70 - 0.50)/0.30 = 0.67 > 0.40
    bad_r, val_r, _ = measure_kick_retract_segment(lm_ret, mask, torso, 27, 23, 1.0)
    assert isinstance(val_r, np.ndarray) and val_r.shape == (n,) and val_r.all() and bad_r

    # 锁定角度：foot_flexed < 165°、body_lean > 35°、guard_elbow > 45°
    lm_ang = lm.copy()
    lm_ang[:, 25, :2] = (0.0, 0.0)
    lm_ang[:, 27, :2] = (0.3, 0.0)
    lm_ang[:, 31, :2] = (0.59, 0.05)  # 约 170°
    assert not measure_foot_flexed(lm_ang, mask, torso, 25, 27, 31)[0].any()
    lm_ang[:, 31, :2] = (0.50, 0.20)  # 135° < 165°
    assert measure_foot_flexed(lm_ang, mask, torso, 25, 27, 31)[0].all()

    lm_lean = lm.copy()
    lm_lean[:, L_SHOULDER, :2] = (0.40, 0.25)
    lm_lean[:, R_SHOULDER, :2] = (0.60, 0.43)  # atan2(0.18, 0.20) ~ 42° > 35°
    assert measure_body_lean(lm_lean, mask)[0].all()
    lm_lean[:, R_SHOULDER, :2] = (0.60, 0.30)  # ~ 14° <= 35°
    assert not measure_body_lean(lm_lean, mask)[0].any()

    lm_el = lm.copy()
    lm_el[:, 12, :2] = (0.60, 0.25)  # R_SHOULDER
    lm_el[:, 24, :2] = (0.60, 0.55)  # R_HIP
    lm_el[:, 14, :2] = (0.85, 0.44)  # R_ELBOW (~52.8° > 45°)
    assert measure_guard_elbow_flare(lm_el, mask, torso, 14, 12, 24)[0].all()
    lm_el[:, 14, :2] = (0.78, 0.45)  # ~42° <= 45°
    assert not measure_guard_elbow_flare(lm_el, mask, torso, 14, 12, 24)[0].any()

    # 抗侧视互换掩码：支撑脚踝显著高于踢腿脚踝 (>0.15*torso) 时清除 23..32 关键点
    lm_sw = lm.copy()
    lm_sw[:, 28, 1] = 0.60
    lm_sw[:, 27, 1] = 0.85
    safe = kicking_leg_side_safe(lm_sw, mask, 27, 28, torso)
    assert not safe[:, 23:33].any()

    # 半数帧缺有效点时，按双侧均有效帧统计互换比例（4/4=100% > 0.5）
    lm_sw2 = np.zeros((8, 33, 4), dtype=np.float32)
    lm_sw2[:, 28, 1] = 0.60
    lm_sw2[:, 27, 1] = 0.85
    mask_sw2 = np.ones((8, 33), dtype=bool)
    mask_sw2[4:, 28] = False
    safe2 = kicking_leg_side_safe(
        lm_sw2, mask_sw2, 27, 28, np.full(8, 0.30), majority_threshold=0.5
    )
    assert not safe2[:, 23:33].any()


def test_end_to_end_kick_evaluation_defects_unable_and_issue_grouping():
    cfg = FeedbackConfig(pose_variant="heavy")
    lm_f_ok, mf = _make_kick_sequence(stance="left", view="front", n_kicks=2)
    lm_s_ok, ms = _make_kick_sequence(stance="left", view="side", n_kicks=2)
    ok_res = evaluate_series(
        "step_front_low_kick",
        "left",
        {"front": series_from_raw(lm_f_ok, mf), "side": series_from_raw(lm_s_ok, ms)},
        cfg,
    )
    assert ok_res["repetitions"]["detected"] == 2
    assert not ok_res.get("incompleteRecovery")
    assert not [
        c
        for c in ok_res["checks"]
        if c["segment"] in {"pad_step", "front_low_kick"} and c["status"] == "candidate"
    ]
    active_checks = [
        c
        for c in ok_res["checks"]
        if c["code"] in {"pivot_heel", "foot_flexed", "hip_turn", "guard_elbow"}
        and c["segment"] == "front_low_kick"
    ]
    assert active_checks and all(c["status"] == "not_observed" for c in active_checks)

    # 注入四类实测缺陷：无垫步、收腿不足、摆臂缺位、掉后护手
    lm_f_bad, mf_b = _make_kick_sequence(
        stance="left", view="front", n_kicks=2, omit_arm_swing=True
    )
    lm_s_bad, ms_b = _make_kick_sequence(
        stance="left",
        view="side",
        n_kicks=2,
        pad_disp=0.02,
        retract_offset=0.22,
        drop_guard_shoulder=True,
        omit_arm_swing=True,
    )
    views_bad = {
        "front": series_from_raw(lm_f_bad, mf_b),
        "side": series_from_raw(lm_s_bad, ms_b),
    }
    bad_res = evaluate_series("step_front_low_kick", "left", views_bad, cfg)
    cands = {c["code"] for c in bad_res["checks"] if c["status"] == "candidate"}
    assert {"pad_step_missing", "kick_retract", "arm_swing", "guard_shoulder"} <= cands

    # 考试/批量链路同样检出且不可用帧输出 unable（非 not_observed）
    jv = judge_views(views_bad, "step_front_low_kick", "left", cfg)
    side_states = {c.code: c.state for c in jv["side"][0]}
    assert side_states["pad_step_missing"] == "violation"
    assert side_states["kick_retract"] == "violation"

    # 分组逻辑应将 front_low_kick 的 motion/finish guard_shoulder 合并为 1 条
    rec = {
        "schemaVersion": 1,
        "id": "b" * 32,
        "studentId": "001",
        "studentName": "测试",
        "action": "step_front_low_kick",
        "actionLabel": ACTIONS["step_front_low_kick"],
        "stance": "left",
        "stanceLabel": "左式",
        "createdAtUtc": "2026-11-14T00:00:00Z",
        "createdAtLocal": "2026-11-14 08:00:00",
        "revision": 1,
        "result": bad_res,
    }
    model = build_report_model(rec)
    grouped = group_action_issues(model.candidate_checks, "step_front_low_kick")
    gs_groups = [c for c in grouped if c.code == "guard_shoulder"]
    assert len(gs_groups) == 1 and len(gs_groups[0].members) == 2

    # 遮挡护手关键点时应返回 unable 而非静默通过
    lm_f_occ, _ = _make_kick_sequence(stance="left", view="front", n_kicks=2)
    lm_s_occ, _ = _make_kick_sequence(stance="left", view="side", n_kicks=2)
    lm_s_occ[:, 16, 3] = 0.0  # 遮挡后手腕 (R_WRIST)
    occ_res = evaluate_series(
        "step_front_low_kick",
        "left",
        {
            "front": series_from_raw(lm_f_occ, mf),
            "side": series_from_raw(lm_s_occ, ms),
        },
        cfg,
    )
    gs_occ = [
        c
        for c in occ_res["checks"]
        if c["segment"] == "front_low_kick" and c["code"] == "guard_shoulder"
    ]
    assert gs_occ and all(c["status"] == "unable" for c in gs_occ)


def test_kick_remediation_regression_cases():
    """复核整改回归：3点摆臂遮挡、完整稳定实战式基线、手放下零误触发、统一前低鞭腿与缺侧视提示。"""
    cfg = FeedbackConfig(pose_variant="heavy")

    # 1. arm_swing 需肩-肘-腕 3 点齐全：遮挡肘点（即使手腕下垂）必须判为 unable 而非静默通过
    lm_f_arm, mf = _make_kick_sequence(stance="left", view="front", n_kicks=2, omit_arm_swing=True)
    lm_s_arm, ms = _make_kick_sequence(stance="left", view="side", n_kicks=2, omit_arm_swing=True)
    lm_f_arm[:, 15, 1] = 0.40
    lm_f_arm[:, 13, 3] = 0.0
    lm_s_arm[:, 13, 3] = 0.0
    arm_res = evaluate_series(
        "step_front_low_kick",
        "left",
        {
            "front": series_from_raw(lm_f_arm, mf),
            "side": series_from_raw(lm_s_arm, ms),
        },
        cfg,
    )
    arm_occ = [
        c
        for c in arm_res["checks"]
        if c["segment"] == "front_low_kick" and c["code"] == "arm_swing"
    ]
    assert arm_occ and all(c["status"] == "unable" for c in arm_occ)

    # 2. 实战式起止窗取完整 settled_stance_windows 边界（不截断碎窗），且首尾手放下时不兜底误判为 candidate
    lm_f_ok, mf = _make_kick_sequence(stance="left", view="front", n_kicks=2)
    lm_s_ok, ms = _make_kick_sequence(stance="left", view="side", n_kicks=2)
    views_ok = {
        "front": series_from_raw(lm_f_ok, mf),
        "side": series_from_raw(lm_s_ok, ms),
    }
    wins, _, _, _ = shared_timeline(views_ok, "step_front_low_kick", "left", cfg)
    edge = math.ceil(cfg.stance_window_seconds * 30)
    assert len(wins["side"][("stance", "start")]) >= edge
    assert len(wins["front"][("stance", "start")]) >= edge

    lm_f_hd = lm_f_ok.copy()
    lm_s_hd = lm_s_ok.copy()
    for arr in (lm_f_hd, lm_s_hd):
        arr[:41, [15, 16], 1] = 0.58
        arr[122:, [15, 16], 1] = 0.58
    hd_res = evaluate_series(
        "step_front_low_kick",
        "left",
        {
            "front": series_from_raw(lm_f_hd, mf),
            "side": series_from_raw(lm_s_hd, ms),
        },
        cfg,
    )
    assert not [
        c for c in hd_res["checks"] if c["segment"] == "stance" and c["status"] == "candidate"
    ]

    # 3. 单独 front_low_kick 统一走 side_kick 标定阶段（无 repetitions 分段且结论与 step_front_low_kick 一致）
    lm_f1, mf1 = _make_kick_sequence(
        stance="left", view="front", n_kicks=1, pad_disp=0.0, in_place_landing=True
    )
    lm_s1, ms1 = _make_kick_sequence(
        stance="left", view="side", n_kicks=1, pad_disp=0.0, in_place_landing=True
    )
    views_1 = {
        "front": series_from_raw(lm_f1, mf1),
        "side": series_from_raw(lm_s1, ms1),
    }
    single_res = evaluate_series("front_low_kick", "left", views_1, cfg)
    step_res = evaluate_series("step_front_low_kick", "left", views_1, cfg)
    assert "repetitions" not in single_res
    assert "repetitions" in step_res
    single_map = {
        c["id"]: c["status"] for c in single_res["checks"] if c["segment"] == "front_low_kick"
    }
    step_map = {
        c["id"]: c["status"] for c in step_res["checks"] if c["segment"] == "front_low_kick"
    }
    assert single_map and single_map == step_map

    # 缺侧面视频提示按是否含上步区分 NEEDS_KICK_SIDE 与 NEEDS_SIDE
    front_only = {"front": series_from_raw(lm_f_ok, mf)}
    assert (
        evaluate_series("rear_low_kick", "left", front_only, cfg)["diagnostics"]["front"]["reason"]
        == NEEDS_KICK_SIDE
    )
    assert (
        evaluate_series("front_low_kick", "left", front_only, cfg)["diagnostics"]["front"]["reason"]
        == NEEDS_KICK_SIDE
    )
    assert (
        evaluate_series("step_front_low_kick", "left", front_only, cfg)["diagnostics"]["front"][
            "reason"
        ]
        == NEEDS_SIDE
    )


def test_coderabbit_pr66_review_regressions():
    """覆盖 PR #66 CodeRabbit 审查指出的 6 项边界与契约问题。"""
    cfg = FeedbackConfig(pose_variant="heavy")
    meta_30 = {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}

    # CR-1：长缺帧（>=6 帧）结束后信号仍处于高位未回落时，不把同一次持续抬腿拆计为两次
    lm_drop = np.zeros((85, 33, 4), dtype=np.float32)
    lm_drop[:, :, 3] = 0.95
    lm_drop[:, L_SHOULDER, :2] = (0.50, 0.25)
    lm_drop[:, R_SHOULDER, :2] = (0.50, 0.25)
    lm_drop[:, L_HIP, :2] = (0.50, 0.55)
    lm_drop[:, R_HIP, :2] = (0.50, 0.55)
    lm_drop[:, 25, :2] = (0.58, 0.73)
    lm_drop[:, 27, :2] = (0.64, 0.90)
    lm_drop[:, 31, :2] = (0.67, 0.92)
    lm_drop[:, 26, :2] = (0.42, 0.73)
    lm_drop[:, 28, :2] = (0.40, 0.90)
    lm_drop[15:31, 27, 1] = 0.72
    lm_drop[15:31, 25, 1] = 0.58
    lm_drop[15:31, 31, 1] = 0.72
    lm_drop[31:43, [25, 27, 29, 31, 26, 28, 30, 32], 3] = 0.0
    lm_drop[43:59, 27, 1] = 0.72
    lm_drop[43:59, 25, 1] = 0.58
    lm_drop[43:59, 31, 1] = 0.72
    ev_drop = segment_kick_events(series_from_raw(lm_drop, meta_30), "step_front_low_kick", "left")
    assert len(ev_drop) == 1 and not ev_drop[0]["closed"]

    # CR-2：间隔 7/30s (< 0.35s) 的两次各自闭合完整抬腿，不得合并为一次
    lm_two = np.zeros((60, 33, 4), dtype=np.float32)
    lm_two[:, :, 3] = 0.95
    lm_two[:, [L_SHOULDER, R_SHOULDER], :2] = (0.50, 0.25)
    lm_two[:, [L_HIP, R_HIP], :2] = (0.50, 0.55)
    lm_two[:, 25, :2] = (0.58, 0.73)
    lm_two[:, 27, :2] = (0.64, 0.90)
    lm_two[:, 31, :2] = (0.67, 0.92)
    lm_two[:, 26, :2] = (0.42, 0.73)
    lm_two[:, 28, :2] = (0.40, 0.90)
    for sl in (slice(10, 25), slice(31, 46)):
        lm_two[sl, 27, 1] = 0.72
        lm_two[sl, 25, 1] = 0.58
        lm_two[sl, 31, 1] = 0.72
    ev_two = segment_kick_events(series_from_raw(lm_two, meta_30), "step_front_low_kick", "left")
    assert len(ev_two) == 2 and all(ev["closed"] for ev in ev_two)

    # CR-3：后踝坐标静止而躯干投影缩短时，仍必须检出垫步缺失
    n_pad = 20
    lm_stat = np.zeros((n_pad, 33, 4), dtype=np.float32)
    lm_stat[:, :, 3] = 0.95
    lm_stat[:, NOSE, :2] = (0.54, 0.12)
    lm_stat[:, [L_SHOULDER, R_SHOULDER], :2] = (0.50, 0.25)
    lm_stat[:5, [L_HIP, R_HIP], :2] = (0.50, 0.65)  # torso = 0.40
    lm_stat[5:, [L_HIP, R_HIP], :2] = (0.50, 0.55)  # torso = 0.30
    lm_stat[:, 28, :2] = (0.60, 0.90)  # 后踝静止不动
    lm_stat[:, 27, :2] = (0.65, 0.90)
    bad_pad, val_pad, det_pad = measure_foot_forward_displacement(
        lm_stat,
        np.ones((n_pad, 33), dtype=bool),
        np.arange(n_pad, dtype=float) / 30.0,
        28,
        min_disp=0.45,
        facing=1.0,
        label="垫步后脚前推距离",
    )
    assert val_pad.all() and bad_pad
    assert det_pad["垫步后脚前推距离"][0] == pytest.approx(0.0, abs=1e-6)

    # CR-4：arm_swing 缺省按次独立判定——第 1 次摆臂、第 2 次未摆臂仍报违规且证据指明第 2 次
    lm_f_one, mf1 = _make_kick_sequence(stance="left", view="front", n_kicks=2, omit_arm_swing=True)
    lm_f_one[39:62, 13, :2] = (0.40, 0.37)
    lm_f_one[39:62, 15, :2] = (0.40, 0.49)
    lm_s_one, ms1 = _make_kick_sequence(stance="left", view="side", n_kicks=2)
    views_one = {
        "front": series_from_raw(lm_f_one, mf1),
        "side": series_from_raw(lm_s_one, ms1),
    }
    res_one = evaluate_series("step_front_low_kick", "left", views_one, cfg)
    arm_checks = [
        c
        for c in res_one["checks"]
        if c["segment"] == "front_low_kick" and c["code"] == "arm_swing"
    ]
    assert arm_checks and all(c["status"] == "candidate" for c in arm_checks)
    jv_one = judge_views(views_one, "step_front_low_kick", "left", cfg)
    arm_out = next(
        c for c in jv_one["front"][0] if c.check_id == "front_low_kick:finish:front:arm_swing"
    )
    assert arm_out.state == "violation"
    assert {
        item["repetition"] for item in arm_out.evidence_details if item["purpose"] == "violation"
    } == {2}

    # CR-5：垫步/收腿仅少量散点有效时不得广播整段 valid[sub]，必须输出 unable
    lm_f_sp, mf_s = _make_kick_sequence(
        stance="left", view="front", n_kicks=1, pad_pause_s=0.60, retract_offset=0.22
    )
    lm_s_sp, ms_s = _make_kick_sequence(
        stance="left",
        view="side",
        n_kicks=1,
        pad_disp=0.02,
        pad_pause_s=0.60,
        retract_offset=0.22,
    )
    base_views_sp = {
        "front": series_from_raw(lm_f_sp, mf_s),
        "side": series_from_raw(lm_s_sp, ms_s),
    }
    wins_sp, _, _, _ = shared_timeline(base_views_sp, "step_front_low_kick", "left", cfg)
    pad_idx = wins_sp["side"][("pad_step", "prepare")]
    ret_idx = wins_sp["side"][("front_low_kick", "retract")]
    lm_s_sp[pad_idx[5:-1], 28, 3] = 0.0  # 后踝有效占比远低于 valid_ratio=0.6
    lm_s_sp[ret_idx[3:], 23, 3] = 0.0  # 收腿髋点仅保留 3 帧 (< 0.6)
    res_sp = evaluate_series(
        "step_front_low_kick",
        "left",
        {
            "front": series_from_raw(lm_f_sp, mf_s),
            "side": series_from_raw(lm_s_sp, ms_s),
        },
        cfg,
    )
    sparse_ids = {
        "pad_step:prepare:rear:pad_step_missing",
        "pad_step:prepare:rear:pad_step_overtake",
        "pad_step:prepare:rear:pad_step_pause",
        "front_low_kick:retract:front:kick_retract",
    }
    sparse_checks = [c for c in res_sp["checks"] if c["id"] in sparse_ids]
    assert len(sparse_checks) == 4 and all(c["status"] == "unable" for c in sparse_checks)

    # 默认配置下前低鞭腿护肘后拉保持原判；放宽 kick_guard_back_side=1.0 实时生效且不影响拳法 guard_back
    lm_f_k, mf_k = _make_kick_sequence(stance="left", view="front", n_kicks=2)
    lm_s_k, ms_k = _make_kick_sequence(stance="left", view="side", n_kicks=2)
    # 设后护手肘后退 0.50*torso：大于默认 0.32，小于放宽后的 1.0
    for f0 in (39, 99):
        lm_s_k[f0 : f0 + 23, 14, 0] = 0.35
    kick_views = {
        "front": series_from_raw(lm_f_k, mf_k),
        "side": series_from_raw(lm_s_k, ms_k),
    }
    res_default_k = evaluate_series(
        "step_front_low_kick",
        "left",
        kick_views,
        FeedbackConfig(pose_variant="heavy"),
    )
    gb_default = next(
        c for c in res_default_k["checks"] if c["id"] == "front_low_kick:finish:rear:guard_back"
    )
    assert gb_default["status"] == "candidate"

    custom_cfg = FeedbackConfig(pose_variant="heavy", kick_guard_back_side=1.0)
    res_custom = evaluate_series("step_front_low_kick", "left", kick_views, custom_cfg)
    gb_chk = next(
        c for c in res_custom["checks"] if c["id"] == "front_low_kick:finish:rear:guard_back"
    )
    assert gb_chk["status"] == "not_observed"

    lm_f_h, mf_h = _make_hook_sequence(action="hook_combo", view="front")
    lm_s_h, ms_h = _make_hook_sequence(action="hook_combo", view="side")
    lm_s_h[35:56, 14, 0] = 0.38  # 前摆拳期间后侧护肘退到肩后 ~0.29*torso（>拳法 guard_back=0.18）
    res_hook_custom = evaluate_series(
        "hook_combo",
        "left",
        {
            "front": series_from_raw(lm_f_h, mf_h),
            "side": series_from_raw(lm_s_h, ms_h),
        },
        custom_cfg,
    )
    hook_gb = next(
        c for c in res_hook_custom["checks"] if c["id"] == "front_hook:finish:rear:guard_back"
    )
    assert hook_gb["status"] == "candidate"


def _make_hook_sequence(
    *,
    action: str = "hook_combo",
    view: str = "side",
    pullback_rear: bool = False,
    drop_front_elbow: bool = False,
    mask_front_elbow: bool = False,
) -> tuple[np.ndarray, dict]:
    """构造单摆拳 / 组合摆拳合成 Pose33 序列（用于验证 [P1-1] 预摆后拉 与 [P1-2] 拳肘同平）。"""
    total = 135
    lm = np.zeros((total, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.95
    lm[:, 0, :2] = (0.54, 0.12)
    lm[:, [11, 12], :2] = [(0.52, 0.28), (0.48, 0.28)]
    lm[:, [23, 24], :2] = [(0.51, 0.62), (0.49, 0.62)]
    lm[:, [25, 26], :2] = [(0.53, 0.76), (0.47, 0.76)]
    lm[:, [27, 28], :2] = [(0.54, 0.90), (0.46, 0.90)]
    lm[:, [29, 30], :2] = [(0.53, 0.92), (0.45, 0.92)]
    lm[:, [31, 32], :2] = [(0.56, 0.92), (0.48, 0.92)]
    lm[:, [13, 14], :2] = [(0.55, 0.36), (0.48, 0.36)]
    lm[:, [15, 16], :2] = [(0.62, 0.20), (0.54, 0.20)]

    events = (
        [("front_hook", 35, 55), ("rear_hook", 80, 100)]
        if action == "hook_combo"
        else [("rear_hook", 55, 75)]
    )
    for name, start, end in events:
        front = name.startswith("front_")
        el, wr = (13, 15) if front else (14, 16)
        if not front and pullback_rear:
            # 出拳前 prepare 窗口向后拉手 ~0.22*torso（超过 guard_back=0.18），随后回过基准点向前挥拳
            lm[start - 10 : start - 2, wr, 0] = 0.465
            lm[start - 10 : start - 2, el, 0] = 0.42
        for t in range(start, end + 1):
            p = math.sin(math.pi * (t - start) / (end - start))
            if view == "side":
                lm[t, wr, :2] = (0.62 + 0.36 * p, 0.20 + 0.08 * p)
                el_y = (0.36 + 0.24 * p) if (front and drop_front_elbow) else (0.36 - 0.08 * p)
                lm[t, el, :2] = (0.55 + 0.26 * p, el_y)
            else:
                dx = -0.32 * p if front else 0.32 * p
                lm[t, wr, :2] = ((0.62 if front else 0.42) + dx, 0.20 + 0.08 * p)
                el_y = (0.36 + 0.24 * p) if (front and drop_front_elbow) else (0.36 - 0.08 * p)
                lm[t, el, :2] = ((0.55 if front else 0.45) + 0.6 * dx, el_y)
        if front and mask_front_elbow:
            lm[start : end + 1, el, 3] = 0.0

    meta = {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}
    return lm, meta


def test_pr67_hook_prepare_pullback_and_shoulder_level_require_elbow():
    """验证 [P1-1] 后手摆拳准备预摆检出 与 [P1-2] 摆拳肘手同高缺失肘点判定 unable。"""
    cfg = FeedbackConfig(pose_variant="heavy")
    for action in ("rear_hook", "hook_combo"):
        lm_f_ok, mf = _make_hook_sequence(action=action, view="front", pullback_rear=False)
        lm_s_ok, ms = _make_hook_sequence(action=action, view="side", pullback_rear=False)
        res_ok = evaluate_series(
            action,
            "left",
            {
                "front": series_from_raw(lm_f_ok, mf),
                "side": series_from_raw(lm_s_ok, ms),
            },
            cfg,
        )
        gb_ok = next(
            c for c in res_ok["checks"] if c["id"] == "rear_hook:prepare:rear:punch_prepull"
        )
        assert gb_ok["status"] == "not_observed"

        lm_f_bad, mf = _make_hook_sequence(action=action, view="front", pullback_rear=True)
        lm_s_bad, ms = _make_hook_sequence(action=action, view="side", pullback_rear=True)
        res_bad = evaluate_series(
            action,
            "left",
            {
                "front": series_from_raw(lm_f_bad, mf),
                "side": series_from_raw(lm_s_bad, ms),
            },
            cfg,
        )
        gb_bad = next(
            c for c in res_bad["checks"] if c["id"] == "rear_hook:prepare:rear:punch_prepull"
        )
        assert gb_bad["status"] == "candidate"

    # [P1-2]: 摆拳打到瞬间正面小臂下坠偏离水平时应检出，缺失肘关键点时应为 unable
    lm_f_drop, mf = _make_hook_sequence(action="hook_combo", view="front", drop_front_elbow=True)
    lm_s_drop, ms = _make_hook_sequence(action="hook_combo", view="side", drop_front_elbow=True)
    res_drop = evaluate_series(
        "hook_combo",
        "left",
        {
            "front": series_from_raw(lm_f_drop, mf),
            "side": series_from_raw(lm_s_drop, ms),
        },
        cfg,
    )
    fl_drop = next(
        c for c in res_drop["checks"] if c["id"] == "front_hook:finish:front:hook_forearm_level"
    )
    assert fl_drop["status"] == "candidate"

    lm_f_miss, mf = _make_hook_sequence(action="hook_combo", view="front", mask_front_elbow=True)
    lm_s_miss, ms = _make_hook_sequence(action="hook_combo", view="side", mask_front_elbow=True)
    res_miss = evaluate_series(
        "hook_combo",
        "left",
        {
            "front": series_from_raw(lm_f_miss, mf),
            "side": series_from_raw(lm_s_miss, ms),
        },
        cfg,
    )
    fl_miss = next(
        c for c in res_miss["checks"] if c["id"] == "front_hook:finish:front:hook_forearm_level"
    )
    assert fl_miss["status"] == "unable"


def test_kick_measure_without_stance_start_records_issue_and_returns_empty():
    """缺少 stance:start 窗口时，低鞭腿相对基线测量不抛 KeyError 且安全返回空结果。"""
    from core.evaluation.rules.body_posture_rules import measure_head_down_rule
    from core.evaluation.rules.spec import RuleContext

    lm, _ = _make_kick_sequence(stance="left", view="front", n_kicks=1)
    mask = np.ones((len(lm), 33), dtype=bool)
    issues: list[str] = []
    ctx = RuleContext(
        view="front",
        action="step_front_low_kick",
        stance="left",
        params=FeedbackConfig(),
        phase_windows={},
        measurement_issues=issues,
    )
    bad, valid, _vals = measure_head_down_rule(
        lm,
        mask,
        lm[:8],
        mask[:8],
        ctx,
    )
    assert not bad.any()
    assert not valid.any()
    assert any("缺少起始护位窗口" in msg for msg in issues)


def test_step_front_low_kick_slow_uniform_pad_keeps_pre_pad_start_stance():
    """慢速匀速垫步（<0.80*torso/s）跨帧率、左右式、抖动与进框微顿均不得把 stance:start 拖入垫步。"""
    cfg = FeedbackConfig(pose_variant="heavy")
    torso = 0.30

    def _pad_states(views: dict, stance: str) -> dict[str, str]:
        jv = judge_views(views, "step_front_low_kick", stance, cfg)
        return {c.code: c.state for c in jv["side"][0] if c.check_id.startswith("pad_step:")}

    def _build_slow_views(
        *,
        stance: str = "left",
        fps: float = 30.0,
        stance_frames: int = 15,
        pad_frames: int = 20,
        pad_disp_torso: float = 0.50,
        pause_s: float = 0.35,
        jitter_torso: float = 0.0,
        jitter_sign: float = 1.0,
        init_offset_torso: float = 0.0,
        init_offset_frames: int = 0,
        walk_frames: int = 0,
        walk_pause_frames: int = 0,
    ) -> tuple[dict, int, int]:
        dir_x = 1.0 if stance == "left" else -1.0
        r_ak = sides_for_stance("rear", stance)[5]
        lm_f, mf = _make_kick_sequence(
            stance=stance,
            view="front",
            n_kicks=1,
            fps=fps,
            stance_frames=stance_frames,
            pad_frames=pad_frames,
            pad_disp=pad_disp_torso * torso,
            pad_overtake=None,
            pad_pause_s=pause_s,
        )
        lm_s, ms = _make_kick_sequence(
            stance=stance,
            view="side",
            n_kicks=1,
            fps=fps,
            stance_frames=stance_frames,
            pad_frames=pad_frames,
            pad_disp=pad_disp_torso * torso,
            pad_overtake=None,
            pad_pause_s=pause_s,
        )
        base_f0 = lm_f[:1].copy()
        base_s0 = lm_s[:1].copy()
        if init_offset_frames > 0 and init_offset_torso != 0.0:
            lm_s[:init_offset_frames, r_ak, 0] += init_offset_torso * torso * dir_x
        if jitter_torso > 0.0:
            for i in range(stance_frames):
                sign = jitter_sign if (i // 2) % 2 == 0 else -jitter_sign
                lm_s[i, r_ak, 0] += sign * jitter_torso * torso
        prefix = walk_pause_frames + walk_frames
        if prefix > 0:
            pre_f = np.repeat(base_f0, prefix, axis=0)
            pre_s = np.repeat(base_s0, prefix, axis=0)
            if walk_pause_frames > 0:
                shift0 = -walk_frames * 0.012 * dir_x
                pre_f[:walk_pause_frames, 25:33, 0] += shift0
                pre_s[:walk_pause_frames, 25:33, 0] += shift0
            for i in range(walk_frames):
                shift = (i - walk_frames) * 0.012 * dir_x
                pre_f[walk_pause_frames + i, 25:33, 0] += shift
                pre_s[walk_pause_frames + i, 25:33, 0] += shift
            lm_f = np.concatenate([pre_f, lm_f], axis=0)
            lm_s = np.concatenate([pre_s, lm_s], axis=0)
        views = {"front": series_from_raw(lm_f, mf), "side": series_from_raw(lm_s, ms)}
        return views, prefix, prefix + stance_frames

    # Case A：30fps 15f 站稳 + 20f/0.67s 慢垫步 0.48*torso + 0.35s 合法停顿（左式、右式、进框走动）
    for stance, walk_n in (("left", 0), ("right", 0), ("left", 20)):
        views_a, floor_a, true_pad_a = _build_slow_views(
            stance=stance,
            stance_frames=15,
            pad_frames=20,
            pad_disp_torso=0.48,
            pause_s=0.35,
            walk_frames=walk_n,
        )
        wins_a, _, _, _ = shared_timeline(views_a, "step_front_low_kick", stance, cfg)
        for view in ("front", "side"):
            st = wins_a[view][("stance", "start")]
            assert int(st[0]) >= floor_a and int(st[-1]) < true_pad_a
        pad_a = _pad_states(views_a, stance)
        assert pad_a["pad_step_missing"] == "pass" and pad_a["pad_step_pause"] == "pass"

    # Case B：15/30/60fps 同物理时长 0.67s 慢垫步 0.50*torso + 0.65s 超限停顿 -> 双路停垫步前且报停顿违规
    for fps, stance_n, pad_n in ((15.0, 9, 10), (30.0, 10, 20), (60.0, 21, 40)):
        views_b, _, true_pad_b = _build_slow_views(
            fps=fps,
            stance_frames=stance_n,
            pad_frames=pad_n,
            pad_disp_torso=0.50,
            pause_s=0.65,
        )
        wins_b, _, _, _ = shared_timeline(views_b, "step_front_low_kick", "left", cfg)
        assert int(wins_b["front"][("stance", "start")][-1]) < true_pad_b
        assert int(wins_b["side"][("stance", "start")][-1]) < true_pad_b
        pad_b = _pad_states(views_b, "left")
        assert pad_b["pad_step_missing"] == "pass" and pad_b["pad_step_pause"] == "violation"
    ev_b30 = evaluate_series(
        "step_front_low_kick",
        "left",
        _build_slow_views(stance_frames=10, pad_frames=20, pad_disp_torso=0.50, pause_s=0.65)[0],
        cfg,
    )
    ev_pad = {c["code"]: c["status"] for c in ev_b30["checks"] if c["segment"] == "pad_step"}
    assert ev_pad["pad_step_missing"] == "not_observed" and ev_pad["pad_step_pause"] == "candidate"

    # Case C：30fps 15f 站稳 + 25f/0.83s 慢垫步 0.55*torso + 0.0s 停顿 -> 双路停垫步前且垫步通过
    views_c, _, true_pad_c = _build_slow_views(
        stance_frames=15, pad_frames=25, pad_disp_torso=0.55, pause_s=0.0
    )
    wins_c, _, _, _ = shared_timeline(views_c, "step_front_low_kick", "left", cfg)
    assert int(wins_c["front"][("stance", "start")][-1]) < true_pad_c
    assert int(wins_c["side"][("stance", "start")][-1]) < true_pad_c
    pad_c = _pad_states(views_c, "left")
    assert pad_c["pad_step_missing"] == "pass" and pad_c["pad_step_pause"] == "pass"

    # Case D：30fps 15f ±0.035*torso 抖动 + 20f/0.67s 慢垫步 0.50*torso + 0.65s 停顿（正负起始相均成立）
    for sign in (1.0, -1.0):
        views_d, _, true_pad_d = _build_slow_views(
            stance_frames=15,
            pad_frames=20,
            pad_disp_torso=0.50,
            pause_s=0.65,
            jitter_torso=0.035,
            jitter_sign=sign,
        )
        wins_d, _, _, _ = shared_timeline(views_d, "step_front_low_kick", "left", cfg)
        assert int(wins_d["front"][("stance", "start")][-1]) < true_pad_d
        assert int(wins_d["side"][("stance", "start")][-1]) < true_pad_d
        pad_d = _pad_states(views_d, "left")
        assert pad_d["pad_step_missing"] == "pass" and pad_d["pad_step_pause"] == "violation"

    # 进框平坦微顿 + 略微抖动的真实垫步前站姿 + 慢垫步：必须保留真实站姿，不得误跳回进框微顿
    views_mp, floor_mp, true_pad_mp = _build_slow_views(
        stance_frames=20,
        pad_frames=20,
        pad_disp_torso=0.50,
        pause_s=0.35,
        jitter_torso=0.025,
        walk_frames=15,
        walk_pause_frames=8,
    )
    wins_mp, _, _, _ = shared_timeline(views_mp, "step_front_low_kick", "left", cfg)
    for view in ("front", "side"):
        st = wins_mp[view][("stance", "start")]
        assert int(st[0]) >= floor_mp and int(st[-1]) < true_pad_mp
    pad_mp = _pad_states(views_mp, "left")
    assert pad_mp["pad_step_missing"] == "pass" and pad_mp["pad_step_pause"] == "pass"

    # 垫步前站姿微向后蓄力/回稳（+0.06～+0.07*torso -> 0.00）叠慢速垫步：连续段最低基线防攀升，不丢弃精确离台帧
    for stance, init_off, pad_n, disp_t, pause_s, expect_pause in (
        ("left", 0.06, 25, 0.50, 0.35, "pass"),
        ("right", 0.06, 25, 0.50, 0.35, "pass"),
        ("left", 0.06, 25, 0.50, 0.0, "pass"),
        ("left", 0.07, 20, 0.48, 0.35, "pass"),
        ("left", 0.07, 20, 0.48, 0.65, "violation"),
    ):
        views_bs, _, true_pad_bs = _build_slow_views(
            stance=stance,
            stance_frames=10,
            pad_frames=pad_n,
            pad_disp_torso=disp_t,
            pause_s=pause_s,
            init_offset_torso=init_off,
            init_offset_frames=5,
        )
        wins_bs, _, _, _ = shared_timeline(views_bs, "step_front_low_kick", stance, cfg)
        assert int(wins_bs["front"][("stance", "start")][-1]) < true_pad_bs
        assert int(wins_bs["side"][("stance", "start")][-1]) < true_pad_bs
        pad_bs = _pad_states(views_bs, stance)
        assert pad_bs["pad_step_missing"] == "pass" and pad_bs["pad_step_pause"] == expect_pause
