# -*- coding: utf-8 -*-
"""公共迈步/垫步起动检测原语的跨动作一致性、双脚/单脚、左右式对称与平台离台边界单测。"""

from __future__ import annotations

import numpy as np
import pytest

from core.evaluation import FeedbackConfig, rule_series, series_from_raw
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.kick_events import segment_kick_events
from core.evaluation.kick_phases import kick_combo_windows
from core.evaluation.motion_input import prepare_motion_input
from core.evaluation.step_onset import detect_foot_onset_time
from core.evaluation.step_reps import step_combo_windows
from core.pose.landmarks import MOUTH_L, MOUTH_R, NOSE
from tests.test_low_kick_rules import make_kick_sequence

FPS = 30.0


def _pose_for_stance(stance: str) -> np.ndarray:
    """按左右式构造左右严格镜像的基础姿态（左式面朝 +x，右式面朝 -x）。"""
    dir_x = 1.0 if stance == "left" else -1.0
    pose = np.zeros((33, 4), dtype=np.float32)
    pose[:, :2] = (0.5, 0.5)
    pose[:, 3] = 1.0
    pose[NOSE, :2] = (0.50 + 0.06 * dir_x, 0.20)
    pose[MOUTH_L, :2] = (0.50 + 0.05 * dir_x, 0.22)
    pose[MOUTH_R, :2] = (0.50 + 0.05 * dir_x, 0.22)
    f_sh, f_el, f_wr, f_hp, f_kn, f_ak, f_hl, f_to = sides_for_stance("front", stance)
    r_sh, r_el, r_wr, r_hp, r_kn, r_ak, r_hl, r_to = sides_for_stance("rear", stance)
    for sh in (f_sh, r_sh):
        pose[sh, :2] = (0.50, 0.30)
    for el in (f_el, r_el):
        pose[el, :2] = (0.50 + 0.03 * dir_x, 0.42)
    for wr in (f_wr, r_wr):
        pose[wr, :2] = (0.50 + 0.05 * dir_x, 0.30)
    for hp in (f_hp, r_hp):
        pose[hp, :2] = (0.50, 0.60)
    for kn in (f_kn, r_kn):
        pose[kn, :2] = (0.50, 0.75)
    pose[[f_ak, f_hl, f_to], :2] = (
        (0.50 + 0.04 * dir_x, 0.90),
        (0.50 + 0.03 * dir_x, 0.92),
        (0.50 + 0.06 * dir_x, 0.92),
    )
    pose[[r_ak, r_hl, r_to], :2] = (
        (0.50 - 0.04 * dir_x, 0.90),
        (0.50 - 0.05 * dir_x, 0.92),
        (0.50 - 0.02 * dir_x, 0.92),
    )
    return pose


def _add_arm_punch(
    lm: np.ndarray, times: np.ndarray, stance: str, role: str, t0: float, dur: float, amp: float
) -> None:
    dir_x = 1.0 if stance == "left" else -1.0
    _, el, wr, *_ = sides_for_stance(role, stance)
    span = (times >= t0) & (times <= t0 + dur)
    reach = dir_x * amp * (1 - np.abs(2 * (times[span] - t0) / dur - 1))
    lm[span, wr, 0] += reach
    lm[span, el, 0] += reach * 0.5


def _add_foot_advance(
    lm: np.ndarray, times: np.ndarray, stance: str, role: str, t0: float, dur: float, disp: float
) -> None:
    dir_x = 1.0 if stance == "left" else -1.0
    _, _, _, _, _, ak, hl, to = sides_for_stance(role, stance)
    shift = dir_x * np.clip((times - t0) / dur, 0.0, 1.0) * disp
    lm[:, [ak, hl, to], 0] += shift[:, None]


def _combo_step_series(
    stance: str,
    *,
    front_step: tuple[float, float, float] | None = (0.90, 0.20, 0.09),
    rear_step: tuple[float, float, float] | None = (0.90, 0.20, 0.08),
    seconds: float = 5.0,
) -> dict:
    times = np.arange(int(seconds * FPS)) / FPS
    lm = np.repeat(_pose_for_stance(stance)[None], len(times), axis=0)
    if front_step is not None:
        _add_foot_advance(lm, times, stance, "front", *front_step)
    if rear_step is not None:
        _add_foot_advance(lm, times, stance, "rear", *rear_step)
    _add_arm_punch(lm, times, stance, "front", 1.50, 0.30, 0.22)
    _add_arm_punch(lm, times, stance, "rear", 1.90, 0.30, 0.22)
    return rule_series(lm, range(len(times)), FPS, 1.0)


def test_detect_foot_onset_time_roles_front_rear_and_earliest() -> None:
    cfg = FeedbackConfig()
    first_start_idx = int(round(1.50 * FPS))

    front_only = _combo_step_series("left", front_step=(0.90, 0.20, 0.09), rear_step=None)
    prep_f = prepare_motion_input(front_only, cfg)
    dual_t = detect_foot_onset_time(
        front_only,
        "left",
        prep_f.times,
        prep_f.torso,
        prep_f.stable,
        first_start_idx,
        roles=("front", "rear"),
        cfg=cfg,
    )
    rear_t = detect_foot_onset_time(
        front_only,
        "left",
        prep_f.times,
        prep_f.torso,
        prep_f.stable,
        first_start_idx,
        roles=("rear",),
        cfg=cfg,
    )
    assert dual_t is not None and 0.85 <= dual_t <= 0.95
    assert rear_t is None

    rear_only = _combo_step_series("left", front_step=None, rear_step=(0.90, 0.20, 0.09))
    prep_r = prepare_motion_input(rear_only, cfg)
    assert detect_foot_onset_time(
        rear_only,
        "left",
        prep_r.times,
        prep_r.torso,
        prep_r.stable,
        first_start_idx,
        roles=("front", "rear"),
        cfg=cfg,
    ) == pytest.approx(
        detect_foot_onset_time(
            rear_only,
            "left",
            prep_r.times,
            prep_r.torso,
            prep_r.stable,
            first_start_idx,
            roles=("rear",),
            cfg=cfg,
        )
    )

    staggered = _combo_step_series(
        "left", front_step=(1.05, 0.15, 0.09), rear_step=(0.80, 0.15, 0.09)
    )
    prep_s = prepare_motion_input(staggered, cfg)
    earliest = detect_foot_onset_time(
        staggered,
        "left",
        prep_s.times,
        prep_s.torso,
        prep_s.stable,
        first_start_idx,
        roles=("front", "rear"),
        cfg=cfg,
    )
    assert earliest is not None and earliest <= 0.85


@pytest.mark.parametrize(
    ("front_step", "rear_step", "roles"),
    [
        ((0.90, 0.20, 0.09), None, ("front", "rear")),
        (None, (0.90, 0.20, 0.09), ("rear",)),
        ((0.85, 0.20, 0.09), (0.95, 0.20, 0.09), ("front", "rear")),
    ],
)
def test_detect_foot_onset_time_left_right_symmetry_and_facing_fallback(
    front_step: tuple[float, float, float] | None,
    rear_step: tuple[float, float, float] | None,
    roles: tuple[str, ...],
) -> None:
    cfg = FeedbackConfig()
    first_start_idx = int(round(1.50 * FPS))
    s_left = _combo_step_series("left", front_step=front_step, rear_step=rear_step)
    s_right = _combo_step_series("right", front_step=front_step, rear_step=rear_step)
    prep_l = prepare_motion_input(s_left, cfg)
    prep_r = prepare_motion_input(s_right, cfg)

    onset_l = detect_foot_onset_time(
        s_left,
        "left",
        prep_l.times,
        prep_l.torso,
        prep_l.stable,
        first_start_idx,
        roles=roles,
        cfg=cfg,
    )
    onset_r = detect_foot_onset_time(
        s_right,
        "right",
        prep_r.times,
        prep_r.torso,
        prep_r.stable,
        first_start_idx,
        roles=roles,
        cfg=cfg,
    )
    assert onset_l is not None and onset_r is not None
    assert onset_l == pytest.approx(onset_r, abs=1e-6)

    # 鼻点缺失导致 baseline_facing 返回 0.0 时，仍回退口角推断朝向得到同一离台时刻
    lm_no_nose = s_right["landmarks"].copy()
    mask_no_nose = s_right["valid_mask"].copy()
    mask_no_nose[:, NOSE] = False
    masked_series = {**s_right, "landmarks": lm_no_nose, "valid_mask": mask_no_nose}
    onset_fallback = detect_foot_onset_time(
        masked_series,
        "right",
        prep_r.times,
        prep_r.torso,
        prep_r.stable,
        first_start_idx,
        roles=roles,
        cfg=cfg,
    )
    assert onset_fallback == pytest.approx(onset_r, abs=1e-6)


def test_detect_foot_onset_time_slow_climb_plateau_and_stable_onset_guard() -> None:
    cfg = FeedbackConfig()
    n = 90
    times = np.arange(n) / FPS
    lm = np.repeat(_pose_for_stance("left")[None], n, axis=0)
    # 0..19 稳态平台 -> 20..26 慢速微攀升（<=0.025*torso，仍属平台尾段）-> 27 起明显迈出，37..48 停顿，52 出拳
    lm[20:27, [28, 30, 32], 0] += np.linspace(0.0, 0.004, 7)[:, None]
    lm[27:37, [28, 30, 32], 0] += np.linspace(0.015, 0.09, 10)[:, None]
    lm[37:, [28, 30, 32], 0] += 0.09
    series = rule_series(lm, range(n), FPS, 1.0)
    torso = np.full(n, 0.30, dtype=float)
    stable = [np.arange(0, 20), np.arange(37, 49)]
    onset = detect_foot_onset_time(
        series, "left", times, torso, stable, 52, roles=("rear",), facing=1.0, cfg=cfg
    )
    assert onset is not None
    assert float(times[20]) < onset < float(times[37])

    # 守卫边界：当首稳态窗被后续缩短前窗遮蔽且仅剩更早结束的稳定段（stable_onset <= first_stable_end）时返回 None
    lm_guard = np.repeat(_pose_for_stance("left")[None], 60, axis=0)
    lm_guard[10:25, [28, 30, 32], 0] += 0.04
    lm_guard[25:, [28, 30, 32], 0] += 0.06
    guard_series = rule_series(lm_guard, range(60), FPS, 1.0)
    guard_stable = [np.arange(0, 25), np.arange(2, 10)]
    guarded = detect_foot_onset_time(
        guard_series,
        "left",
        times[:60],
        torso[:60],
        guard_stable,
        40,
        roles=("rear",),
        facing=1.0,
        cfg=cfg,
    )
    assert guarded is None


@pytest.mark.parametrize("stance", ["left", "right"])
@pytest.mark.parametrize(
    "action", ["step_straight_combo", "step_hook_combo", "step_front_low_kick"]
)
def test_step_onset_matches_step_and_kick_combo_diagnostics(action: str, stance: str) -> None:
    cfg = FeedbackConfig()
    if action == "step_front_low_kick":
        lm_s, ms = make_kick_sequence(stance=stance, view="side", n_kicks=1, pad_pause_s=0.35)
        series = series_from_raw(lm_s, ms)
        prep = prepare_motion_input(series, cfg)
        events = segment_kick_events(series, action, stance, prepared=prep)
        diag: dict = {}
        wins = kick_combo_windows(series, action, stance, cfg, diag, prepared=prep)
        direct = detect_foot_onset_time(
            series,
            stance,
            prep.times,
            prep.torso,
            prep.stable,
            int(events[0]["start_idx"]),
            roles=("rear",),
            cfg=cfg,
        )
        assert direct is not None
        assert diag["stanceStartBefore"] == pytest.approx(direct, abs=1e-9)
        assert float(prep.times[wins[("stance", "start")][-1]]) < 25 / FPS
        return

    series = _combo_step_series(stance)
    prep = prepare_motion_input(series, cfg)
    diag = {}
    wins = step_combo_windows(series, stance, cfg, diag, prepared=prep, action=action)
    first_start_t = min(ev["start"] for ev in diag["eventDetails"])
    first_start_idx = int(np.searchsorted(prep.times, first_start_t))
    direct = detect_foot_onset_time(
        series,
        stance,
        prep.times,
        prep.torso,
        prep.stable,
        first_start_idx,
        roles=("front", "rear"),
        cfg=cfg,
    )
    assert direct is not None
    assert diag["stanceStartBefore"] == pytest.approx(direct, abs=1e-9)
    assert float(prep.times[wins[("stance", "start")][-1]]) < direct
    assert set(wins[("step_footwork", "motion")].tolist()).isdisjoint(
        wins[("stance", "start")].tolist()
    )
