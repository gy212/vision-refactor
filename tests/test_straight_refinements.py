"""直拳逐项改进的站稳取帧、独立姿势判断与提醒合并契约。"""

from copy import deepcopy

import numpy as np
import pytest

from core.evaluation import default_threshold, evaluate_series, rule_series
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.hook_events import observe_hook
from core.evaluation.measures.guard import measure_guard_elbow_height
from core.evaluation.measures.torso import chain_torso
from core.evaluation.motion_events import leading_arc_mask, leading_plateau_peak
from core.evaluation.punch_events import observe_straight
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.guard_rules import measure_guard_back
from core.evaluation.rules.sanda_v5 import FeedbackConfig, rule_profile
from core.evaluation.rules.spec import RuleContext
from core.evaluation.rules.stance_rules import measure_stance_height
from core.evaluation.rules.straight_rules import (
    measure_arm_torso_angle,
    measure_extension_at_peak,
    measure_punch_extension,
    measure_punch_preelbow,
)
from core.evaluation.stance_windows import settled_stance_windows
from core.reporting import (
    build_report_model,
    format_report,
    group_action_issues,
    render_html_report,
)
from tests.test_feedback_html_export import make_html_test_record
from tests.test_step_straight_combo import ACTION, _base_pose, _series


def test_stance_uses_settled_final_period_without_visibility_edge_drag() -> None:
    series = _series(0, seconds=5)
    series["landmarks"][45:60, 16, 0] += np.arange(15) * 0.02
    windows = {("stance", "start"): np.arange(7)}
    reps = [{"start": 3.0}]
    original = deepcopy(windows)

    settled = settled_stance_windows(series, windows, reps, FeedbackConfig())
    chosen = settled[("stance", "start")]
    # 45..59 调整后进入 60..89 最终定型站姿，须选收敛后的末段居中窗而非早期 0..44 过渡段。
    assert chosen[0] >= 60 and chosen[-1] < 90
    # 屏蔽嘴部可见性不得把稳定站姿窗拉向边缘（不再按嘴/腕可见计数压倒时间居中）。
    series["valid_mask"][:75, [9, 10]] = False
    clearer = settled_stance_windows(series, windows, reps, FeedbackConfig())
    np.testing.assert_array_equal(clearer[("stance", "start")], chosen)
    np.testing.assert_array_equal(windows[("stance", "start")], original[("stance", "start")])
    assert reps == [{"start": 3.0}]


def test_stance_selection_does_not_search_for_a_correct_guard() -> None:
    series = _series(0, seconds=3)
    windows = {("stance", "start"): np.arange(7)}
    reps = [{"start": 2.0}]
    before = settled_stance_windows(series, windows, reps, FeedbackConfig())
    # 一只手持续偏低，另一只手已抬起。仍应检查同一段站姿，不寻找手更高的时刻。
    series["landmarks"][:, 16, 1] = 0.55
    after = settled_stance_windows(series, windows, reps, FeedbackConfig())
    np.testing.assert_array_equal(before[("stance", "start")], after[("stance", "start")])
    # 全部点看不到时，不能拿旧窗口冒充已站稳。
    series["valid_mask"][:] = False
    assert settled_stance_windows(series, windows, reps, FeedbackConfig()) == {}


def test_wrist_height_checks_shoulder_and_does_not_require_nose() -> None:
    lm = np.repeat(_base_pose()[None], 3, axis=0)
    lm[:, 15, 1] = [0.2, 0.3, 0.4]
    mask = np.ones(lm.shape[:2], bool)
    mask[:, 0] = False
    ctx = RuleContext(view="front", action=ACTION, stance="left", params=FeedbackConfig())

    bad, valid, _ = measure_stance_height("front", lm, mask, ctx)

    assert bad.tolist() == [False, False, True]
    assert valid.all()
    mask[:, 15] = False
    assert not measure_stance_height("front", lm, mask, ctx)[1].any()


def test_straight_arm_does_not_automatically_mean_shoulder_height() -> None:
    lm = np.repeat(_base_pose()[None], 2, axis=0)
    lm[0, 13, :2], lm[0, 15, :2] = (0.625, 0.425), (0.75, 0.55)
    lm[1, 13, :2], lm[1, 15, :2] = (0.625, 0.35), (0.75, 0.3)
    mask = np.ones(lm.shape[:2], bool)
    ctx = RuleContext(
        view="side",
        action=ACTION,
        stance="left",
        params=FeedbackConfig(),
    )

    extension, valid, _ = measure_punch_extension("front", lm, mask, ctx)
    height, height_valid, _ = measure_arm_torso_angle("front", lm, mask, ctx)

    assert valid.all() and height_valid.all()
    assert extension.tolist() == [False, True]
    assert height.tolist() == [True, False]
    mask[:, 13] = False
    assert not measure_punch_extension("front", lm, mask, ctx)[1].any()
    assert measure_arm_torso_angle("front", lm, mask, ctx)[1].all()


def test_grouped_reminders_keep_evidence_and_each_phase_verdict() -> None:
    record = make_html_test_record(action=ACTION)
    check = record["result"]["checks"][0]
    check.update(code="guard_elbow", phase="motion", phaseLabel="出拳中", review="confirmed")
    finish = {
        **deepcopy(check),
        "id": "finish",
        "phase": "finish",
        "phaseLabel": "打到头时",
        "review": "pending",
        "evidence": ["side:20"],
    }
    record["result"]["checks"] = [check, finish]
    model = build_report_model(record)
    original = deepcopy(model.all_checks)

    grouped = group_action_issues(model.candidate_checks, ACTION)

    assert len(grouped) == 1
    assert grouped[0].evidence_refs == ["front:10", "side:20"]
    assert grouped[0].review == "pending" and grouped[0].review_display == ""
    assert "出拳中" in grouped[0].phase_label and "打到头时" in grouped[0].phase_label
    assert model.all_checks == original
    assert model.counts.candidate_count == 2
    assert render_html_report(record).count('class="issue-card"') == 1
    # 结束时已恢复，就只提醒过程，不能复制过程的结论。
    finish["status"] = "not_observed"
    model = build_report_model(record)
    assert len(group_action_issues(model.candidate_checks, ACTION)) == 1
    assert model.all_checks[1].status == "not_observed"
    for action in ("front_straight", "rear_straight", "straight_combo"):
        assert len(group_action_issues(original, action)) == 1


def test_unrecognized_combo_keeps_its_own_last_visible_stance() -> None:
    series = _series(1, seconds=5)
    # 另一面能看到更晚的站姿，本面从第130张起看不清。
    series["valid_mask"][130:] = False
    series["landmarks"][80:130, 15, 1] = 0.42
    windows = {
        ("stance", "start"): np.arange(7),
        ("stance", "end"): np.arange(137, 144),
    }
    repetitions = []

    revised = settled_stance_windows(series, windows, repetitions, FeedbackConfig())

    ending = revised[("stance", "end")]
    assert ending[0] >= 80 and ending[-1] < 130
    lm, mask = series["landmarks"][ending], series["valid_mask"][ending]
    ctx = RuleContext(view="front", action=ACTION, stance="left", params=FeedbackConfig())
    bad, valid, _ = measure_stance_height("front", lm, mask, ctx)
    assert bad.all() and valid.all()
    assert repetitions == []


def test_stance_wrist_height_uses_front_view_across_models() -> None:
    from core.evaluation import build_checks

    for model in ("lite", "full", "heavy"):
        checks = {c["id"]: c for c in build_checks(ACTION, "left", pose_variant=model)}
        assert checks["stance:start:front:stance_height"]["primaryView"] == "front"
        assert checks["stance:end:front:stance_height"]["primaryView"] == "front"
        assert "availability" not in checks["stance:start:front:stance_height"]


def test_guard_return_is_not_back_pull_and_body_tilt_does_not_change_verdict() -> None:
    baseline = np.repeat(_base_pose()[None], 3, axis=0)
    baseline[:, 0, 0] = 0.8
    baseline[:, 14, :2] = (0.8, 0.5)
    lm = baseline.copy()
    # 前两张收回到身旁。最后一张肘才明显退到身体后面。
    lm[:, 14, :2] = [(0.5, 0.5), (0.55, 0.5), (0.4, 0.5)]
    mask = np.ones(lm.shape[:2], bool)
    ctx = RuleContext(view="side", action=ACTION, stance="left", params=FeedbackConfig())
    bad, valid, _ = measure_guard_back("rear", lm, mask, baseline, mask, ctx)
    assert bad.tolist() == [False, False, True]
    assert valid.all()

    angle = np.deg2rad(20)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tilted = lm.copy()
    tilted[:, :, :2] = lm[:, :, :2] @ rotation.T + (0.3, -0.1)
    moved = measure_guard_back("rear", tilted, mask, baseline, mask, ctx)
    np.testing.assert_array_equal(moved[0], bad)
    assert moved[1].all()
    mask[:, 14] = False
    assert not measure_guard_back("rear", lm, mask, baseline, mask, ctx)[1].any()


def test_guard_back_selects_expected_view_across_models() -> None:
    from core.evaluation import build_checks

    for model in ("lite", "full", "heavy"):
        checks = {c["id"]: c for c in build_checks(ACTION, "left", pose_variant=model)}
        assert checks["front_straight:motion:rear:guard_back"]["primaryView"] == "side"
        assert checks["front_straight:finish:rear:guard_back"]["primaryView"] == "side"
        assert checks["rear_straight:motion:front:guard_back"]["primaryView"] == "front"
        assert checks["rear_straight:finish:front:guard_back"]["primaryView"] == "front"


def test_punch_extension_checks_each_punch_at_its_fullest_reach() -> None:
    lm = np.repeat(_base_pose()[None], 6, axis=0)
    lm[:, 11, :2], lm[:, 13, :2], lm[:, 15, :2] = (0.4, 0.3), (0.6, 0.3), (0.6, 0.5)
    lm[1, 15, :2] = (0.8, 0.3)
    mask = np.ones(lm.shape[:2], bool)
    ctx = RuleContext(
        view="side",
        action=ACTION,
        stance="left",
        params=FeedbackConfig(),
        phase_windows={"front_straight:finish": np.array([10, 11, 12, 30, 31, 32])},
    )
    bad, valid, _ = measure_extension_at_peak("front", lm, mask, ctx)
    assert bad.tolist() == [False, False, False, True, True, True]
    assert valid.all()
    mask[1, 13] = False
    bad, valid, _ = measure_extension_at_peak("front", lm, mask, ctx)
    assert bad[valid].all()


def test_front_view_can_check_guard_elbow_and_missing_points_are_not_passes() -> None:
    lm = np.repeat(_base_pose()[None], 3, axis=0)
    lm[:, 11, :3], lm[:, 12, :3] = (0.4, 0.3, 0), (0.6, 0.3, 0)
    lm[:, 23, :3], lm[:, 24, :3] = (0.4, 0.6, 0), (0.6, 0.6, 0)
    lm[:, 0, :3] = (0.5, 0.15, -0.1)
    lm[:, 13, :3] = (0.4, 0.5, -0.1)
    baseline = lm.copy()
    lm[2, 13, 2] = 0.1
    mask = np.ones(lm.shape[:2], bool)
    ctx = RuleContext(view="front", action=ACTION, stance="left", params=FeedbackConfig())
    bad, valid, _ = measure_guard_back("front", lm, mask, baseline, mask, ctx)
    assert bad.tolist() == [False, False, True]
    assert valid.all()
    mask[:, 13] = False
    assert not measure_guard_back("front", lm, mask, baseline, mask, ctx)[1].any()


@pytest.mark.parametrize("status", ["candidate", "unable", "not_observed"])
def test_saved_reports_never_emit_legacy_trial_prefix(status) -> None:
    record = make_html_test_record(action=ACTION)
    check = record["result"]["checks"][0]
    check["status"] = status
    check["availability"] = {
        "state": "trial",
        "label": "试用中",
        "reason": "可能报错或漏查。",
    }
    record["result"].update(
        summary="分析完成",
        fusionMethod="action_rule_quality_weighted_v1",
        diagnostics={},
    )
    original = deepcopy(record)

    model = build_report_model(record)
    item = next(c for c in model.all_checks if c.id == check["id"])
    text = format_report(record)

    assert "试用" not in item.status_display
    assert "试用" not in item.name
    assert "试用检查" not in item.reason
    assert "（试用）" not in text
    assert "试用检查" not in render_html_report(record)
    assert record == original


@pytest.mark.parametrize(
    ("code", "angles"),
    [
        ("stance_elbow", [100, 85, 65]),
        ("stance_knee", [165, 178, 179.5]),
        ("shoulder_level", [90, 102, 112]),
    ],
)
def test_straight_tolerance_accepts_small_deviation_and_keeps_clear_errors(code, angles) -> None:
    from core.evaluation.rules.sanda_v5 import rule_profile

    lm = np.repeat(_base_pose()[None], 3, axis=0)
    angles = np.deg2rad(angles)
    if code == "stance_elbow":
        lm[:, 11, :2], lm[:, 13, :2] = (0.5, 0.3), (0.5, 0.5)
        lm[:, 15, :2] = np.column_stack((0.5 + 0.2 * np.sin(angles), 0.5 - 0.2 * np.cos(angles)))
    elif code == "stance_knee":
        for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
            lm[:, hip, :2], lm[:, knee, :2] = (0.5, 0.3), (0.5, 0.5)
            lm[:, ankle, :2] = np.column_stack(
                (0.5 + 0.2 * np.sin(angles), 0.5 - 0.2 * np.cos(angles))
            )
    else:
        lm[:, 11, :2], lm[:, 23, :2] = (0.5, 0.3), (0.5, 0.6)
        lm[:, 15, :2] = np.column_stack((0.5 + 0.2 * np.sin(angles), 0.3 + 0.2 * np.cos(angles)))
    mask = np.ones(lm.shape[:2], bool)
    cfg = FeedbackConfig()
    profile = rule_profile(ACTION, "left", cfg)
    rule = next(s for s in profile.rules if s.code.endswith(":" + code))
    ctx = RuleContext(view="side", action=ACTION, stance="left", params=cfg)
    bad, valid, _ = rule.check(lm, mask, lm, mask, ctx)
    assert valid.all()
    assert bad.tolist() == [False, False, True]
    mask[:, rule.required[0]] = False
    assert not rule.check(lm, mask, lm, mask, ctx)[1].any()
    # 同一个基础段在单拳与组合拳中使用同一测量和参数。
    for action in ("front_straight", "rear_straight", "straight_combo"):
        same = next(
            (r for r in rule_profile(action, "left", cfg).rules if r.code == rule.code),
            None,
        )
        if same is not None:
            actual, observed, _ = same.check(lm, np.ones_like(mask), lm, np.ones_like(mask), ctx)
            np.testing.assert_array_equal(actual, bad)
            assert observed.all()


def test_positive_sign_guard_preelbow_and_two_metric_stance_knee() -> None:
    """肘在肩下距离正向反转判定等价、运行时阈值动态更新、正值三态红线以及 stance_knee 单脚超标隔离。"""
    lm = np.repeat(_base_pose()[None], 4, axis=0)
    mask = np.ones(lm.shape[:2], bool)
    torso = np.ones(4, dtype=float)
    lm[:, 12, 1] = 0.50
    lm[:, 14, 1] = [0.75, 0.68, 0.67, 0.45]

    bad_ge, val_ge, det_ge = measure_guard_elbow_height(
        lm, mask, torso, 12, 14, default_threshold("elbow_raise")
    )
    assert val_ge.all() and bad_ge.tolist() == [False, False, True, True]
    assert det_ge["肘在肩下距离"][1] == "倍上身长"
    np.testing.assert_allclose(det_ge["肘在肩下距离"][0], [0.25, 0.18, 0.17, -0.05], atol=1e-6)

    # 后手起动前抬肘：默认 punch_elbow_raise=-0.10（要求 ≥ 0.10）；覆盖 -0.15 时动态升至 ≥ 0.15
    lm_pre = lm.copy()
    lm_pre[:, [11, 12], :2] = (0.50, 0.30)
    lm_pre[:, [23, 24], :2] = (0.50, 0.60)
    lm_pre[:, 14, 1] = [0.36, 0.33, 0.32, 0.25]
    ctx_def = RuleContext(view="side", action=ACTION, stance="left", params=FeedbackConfig())
    bad_p0, _, det_p0 = measure_punch_preelbow("rear", lm_pre, mask, ctx_def)
    assert "起动前肘在肩下距离" in det_p0 and det_p0["起动前肘在肩下距离"][1] == "倍上身长"
    assert bad_p0.tolist() == [False, False, True, True]

    cfg_strict = FeedbackConfig(punch_elbow_raise=-0.15)
    ctx_st = RuleContext(
        view="side",
        action="rear_straight",
        stance="left",
        phase_windows={"rear_straight:prepare": np.arange(4)},
        baseline=np.arange(4),
        params=cfg_strict,
    )
    out_pre = evaluate_rules(
        lm_pre, mask, rule_profile("rear_straight", "left", cfg_strict), context=ctx_st
    )
    pre_item = next(o for o in out_pre if o.spec.code.endswith(":punch_preelbow"))
    assert pre_item.state == "violation"
    assert pre_item.measurements[0]["targetText"] == "≥ 0.15 倍上身长"
    assert pre_item.measurements[0]["representativeValue"] is not None

    # 正值抬肘阈值（+0.06）与零值（0.0）：targetText 必须自然表达正语义，严禁渲染负数红线
    for cfg_val, expected_target in (
        (0.0, "≥ 0 倍上身长，不高于肩"),
        (0.06, "肘至多高于肩 0.06 倍上身长"),
    ):
        cfg_pos = FeedbackConfig(punch_elbow_raise=cfg_val)
        ctx_pos = RuleContext(
            view="side",
            action="rear_straight",
            stance="left",
            phase_windows={"rear_straight:prepare": np.arange(4)},
            baseline=np.arange(4),
            params=cfg_pos,
        )
        out_pos = evaluate_rules(
            lm_pre, mask, rule_profile("rear_straight", "left", cfg_pos), context=ctx_pos
        )
        pos_item = next(o for o in out_pos if o.spec.code.endswith(":punch_preelbow"))
        assert pos_item.measurements[0]["targetText"] == expected_target
        assert "-0.06" not in pos_item.measurements[0]["targetText"]

    # stance_knee：仅右膝偏直（>179°），左膝合规 -> 仅右膝角 exceeded=True
    lm_k = np.repeat(_base_pose()[None], 4, axis=0)
    lm_k[:, 23, :2], lm_k[:, 25, :2], lm_k[:, 27, :2] = (0.4, 0.6), (0.45, 0.75), (0.35, 0.90)
    lm_k[:, 24, :2], lm_k[:, 26, :2], lm_k[:, 28, :2] = (0.5, 0.6), (0.50, 0.75), (0.50, 0.90)
    ctx_kn = RuleContext(
        view="side",
        action="stance",
        stance="left",
        phase_windows={"stance:start": np.arange(4)},
        baseline=np.arange(4),
        params=FeedbackConfig(),
    )
    kn_out = next(
        o
        for o in evaluate_rules(
            lm_k, mask, rule_profile("stance", "left", FeedbackConfig()), context=ctx_kn
        )
        if o.spec.code == "stance:start::stance_knee"
    )
    kn_vals = {v["name"]: v for v in kn_out.measurements}
    assert kn_out.state == "violation"
    assert kn_vals["左膝角"]["exceeded"] is False
    assert kn_vals["右膝角"]["exceeded"] is True
    assert kn_vals["右膝角"]["targetText"] == "≤ 179°"


def _side_guard_pose(stance: str = "left") -> np.ndarray:
    """构造左右分肩、肘腕分明的侧面护位姿态（躯干长 = 0.30）。"""
    pose = _base_pose().copy()
    dir_x = 1.0 if stance == "left" else -1.0
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", stance)
    r_sh, r_el, r_wr, *_ = sides_for_stance("rear", stance)
    pose[0, :2] = (0.50 + 0.06 * dir_x, 0.20)
    pose[f_sh, :2] = (0.50 + 0.03 * dir_x, 0.30)
    pose[r_sh, :2] = (0.50 - 0.03 * dir_x, 0.30)
    pose[f_el, :2] = (0.50 + 0.06 * dir_x, 0.42)
    pose[r_el, :2] = (0.50 + 0.01 * dir_x, 0.42)
    pose[f_wr, :2] = (0.50 + 0.08 * dir_x, 0.30)
    pose[r_wr, :2] = (0.50 + 0.02 * dir_x, 0.30)
    return pose


def _front_guard_pose(stance: str = "left") -> np.ndarray:
    """构造正面标准护位姿态（双肩对称，躯干长 = 0.30）。"""
    pose = _base_pose().copy()
    pose[0, :2] = (0.50, 0.20)
    pose[11, :2], pose[12, :2] = (0.58, 0.30), (0.42, 0.30)
    pose[23, :2], pose[24, :2] = (0.55, 0.60), (0.45, 0.60)
    pose[13, :2], pose[14, :2] = (0.58, 0.42), (0.42, 0.42)
    f_wr = sides_for_stance("front", stance)[2]
    r_wr = sides_for_stance("rear", stance)[2]
    pose[f_wr, :2] = (0.53 if stance == "left" else 0.47, 0.26)
    pose[r_wr, :2] = (0.47 if stance == "left" else 0.53, 0.26)
    return pose


def test_leading_plateau_peak_shared_across_straight_and_hook_views() -> None:
    """公共前沿平台定峰边界（空/负基线/二段蓄力）及直拳/摆拳 1 秒滞留尾抖防漂移。"""
    times = np.arange(90, dtype=float) / 30.0
    assert (
        leading_arc_mask(np.array([], dtype=int), np.array([], dtype=float), 0.1, times).size == 0
    )

    # 负向偏移基线 + 1 秒平台 + 尾端 +5% 微抖：锁定首次到达平台前沿，不飘向尾端。
    sig = np.full(90, -0.40, dtype=float)
    sig[20:24] = np.linspace(-0.40, 0.10, 4)
    sig[24:55] = 0.10
    sig[52] = 0.125
    sig[55:59] = np.linspace(0.10, -0.40, 4)
    span = np.arange(20, 60)
    peak = leading_plateau_peak(sig, times, span, base=-0.40)
    assert 23 <= peak <= 30

    # 二段蓄力：先在 70%（0.35）停顿 0.4s，随后全力打出至 0.55，须定在真正的 0.55 全伸展帧。
    two_stage = np.zeros(70, dtype=float)
    two_stage[10:24] = 0.35
    two_stage[24:30] = 0.55
    assert 24 <= leading_plateau_peak(two_stage, times[:70], np.arange(10, 35), base=0.0) <= 29

    # 12 号报告场景：后手直拳（正/侧）伸直停顿 1.0 秒后在收拳初期微飘，峰值锁定在伸直前沿。
    cfg = FeedbackConfig()
    baseline = np.arange(15)
    lm_s = np.repeat(_side_guard_pose("left")[None], 110, axis=0)
    lm_f = np.repeat(_front_guard_pose("left")[None], 110, axis=0)
    base_s = lm_s[0].copy()
    base_f = lm_f[0].copy()
    for i in range(30, 72):
        if i <= 35:
            u = (i - 30) / 5.0
        elif i <= 65:
            u = 1.0
        else:
            u = max(0.0, (71 - i) / 6.0)
        lm_s[i, 14, :2] = (base_s[14, 0] + 0.11 * u, 0.30)
        lm_s[i, 16, :2] = (base_s[16, 0] + 0.22 * u, 0.30)
        lm_f[i, 16, :2] = (base_f[16, 0], base_f[16, 1] - 0.16 * u)
    # 第 63~65 帧模拟收拳初期肩略退导致位移微涨 +0.015，但肘已开始屈曲（<145°）。
    lm_s[63:66, 14, :2] = (base_s[14, 0] + 0.09, 0.38)
    lm_s[64, 16, 0] += 0.015
    lm_f[64, 16, 1] -= 0.015

    mask_s = np.ones((110, 33), dtype=bool)
    mask_f = np.ones((110, 33), dtype=bool)
    obs_s = observe_straight(
        lm_s,
        mask_s,
        times_long := np.arange(110, dtype=float) / 30.0,
        chain_torso(lm_s, mask_s),
        baseline,
        [baseline],
        "rear",
        "left",
        cfg,
        "side",
    )
    obs_f = observe_straight(
        lm_f,
        mask_f,
        times_long,
        chain_torso(lm_f, mask_f),
        baseline,
        [baseline],
        "rear",
        "left",
        cfg,
        "front",
    )
    assert len(obs_s.events) == 1 and 35 <= obs_s.events[0].peak <= 42
    assert len(obs_f.events) == 1 and 35 <= obs_f.events[0].peak <= 42

    res = evaluate_series(
        "rear_straight",
        "left",
        {
            "front": rule_series(lm_f, range(110), 30.0, 1.0),
            "side": rule_series(lm_s, range(110), 30.0, 1.0),
        },
    )
    by_id = {c["id"]: c for c in res["checks"]}
    assert by_id["rear_straight:finish:rear:punch_extension"]["status"] == "not_observed"
    assert by_id["rear_straight:motion:rear:punch_unrecovered"]["status"] == "candidate"

    # 同级摆拳：侧面长滞留带尾端微抖同样复用公共前沿定峰锁定首次到达前沿。
    lm_hk = np.repeat(_side_guard_pose("left")[None], 110, axis=0)
    for i in range(30, 72):
        if i <= 35:
            u = (i - 30) / 5.0
        elif i <= 65:
            u = 1.0
        else:
            u = max(0.0, (71 - i) / 6.0)
        lm_hk[i, 14, :2] = (base_s[14, 0] + 0.17 * u, 0.30)
        lm_hk[i, 16, :2] = (base_s[16, 0] + 0.16 * u, 0.30)
    lm_hk[64, 14, 0] += 0.015
    lm_hk[64, 16, 0] += 0.015
    obs_h = observe_hook(
        lm_hk,
        mask_s,
        times_long,
        chain_torso(lm_hk, mask_s),
        baseline,
        [baseline],
        "rear",
        "left",
        cfg,
        "side",
    )
    assert len(obs_h.events) == 1 and 35 <= obs_h.events[0].peak <= 42


@pytest.mark.parametrize("stance", ["left", "right"])
@pytest.mark.parametrize("punch_kind", ["straight", "hook"])
@pytest.mark.parametrize("drift_frames", [4, 10])
def test_side_occlusion_drift_does_not_create_nested_fake_punch(
    stance: str, punch_kind: str, drift_frames: int
) -> None:
    """打后手时侧面遮挡前臂漂移到伸直后手（4~10帧），直拳与摆拳均不得切出假前手事件（13号报告 E3）。"""
    n = 120
    times = np.arange(n, dtype=float) / 30.0
    baseline = np.arange(15)
    dir_x = 1.0 if stance == "left" else -1.0
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", stance)
    r_sh, r_el, r_wr, *_ = sides_for_stance("rear", stance)

    lm_s = np.repeat(_side_guard_pose(stance)[None], n, axis=0)
    lm_f = np.repeat(_front_guard_pose(stance)[None], n, axis=0)
    base_s = lm_s[0].copy()

    # E1 真实前手 [35..46]，E2 真实后手 [50..78]；在 E2 高潮期注入前手点位遮挡漂移。
    for i in range(35, 47):
        u = np.sin(np.pi * (i - 35) / 11.0)
        lm_s[i, f_el, :2] = (base_s[f_el, 0] + 0.11 * dir_x * u, 0.30)
        lm_s[i, f_wr, :2] = (base_s[f_wr, 0] + 0.22 * dir_x * u, 0.30)
    for i in range(50, 79):
        u = np.sin(np.pi * (i - 50) / 28.0)
        lm_s[i, r_el, :2] = (base_s[r_el, 0] + 0.12 * dir_x * u, 0.30)
        lm_s[i, r_wr, :2] = (base_s[r_wr, 0] + 0.24 * dir_x * u, 0.30)
        lm_s[i, 0, 1] += 0.03 * u  # 仅在 E2 期间低头：若造出假 E3 会污染前手 head_down 误报
    drift_slice = slice(60, 60 + drift_frames)
    lm_s[drift_slice, f_wr, :2] = lm_s[drift_slice, r_wr, :2]
    lm_s[drift_slice, f_el, :2] = lm_s[drift_slice, r_el, :2]

    cfg = FeedbackConfig()
    mask_s = np.ones((n, 33), dtype=bool)
    observer = observe_straight if punch_kind == "straight" else observe_hook
    obs_front = observer(
        lm_s,
        mask_s,
        times,
        chain_torso(lm_s, mask_s),
        baseline,
        [baseline],
        "front",
        stance,
        cfg,
        "side",
    )
    obs_rear = observer(
        lm_s,
        mask_s,
        times,
        chain_torso(lm_s, mask_s),
        baseline,
        [baseline],
        "rear",
        stance,
        cfg,
        "side",
    )
    assert len(obs_front.events) == 1 and obs_front.events[0].end < 50
    assert (
        len(obs_rear.events) == 1
        and 50 <= obs_rear.events[0].start
        and obs_rear.events[0].end >= 74
    )

    action = "step_straight_combo" if punch_kind == "straight" else "step_hook_combo"
    front_seg = f"front_{punch_kind}"
    rear_seg = f"rear_{punch_kind}"
    res = evaluate_series(
        action,
        stance,
        {
            "front": rule_series(lm_f, range(n), 30.0, 1.0),
            "side": rule_series(lm_s, range(n), 30.0, 1.0),
        },
    )
    diag = res["diagnostics"]["side"]
    assert diag["events"] == [front_seg, rear_seg]
    assert len(diag["repetitions"]) == 1 and diag["unpairedEventIds"] == []
    by_id = {c["id"]: c for c in res["checks"]}
    assert by_id[f"{front_seg}:motion::head_down"]["status"] == "not_observed"
    assert by_id[f"{rear_seg}:motion::head_down"]["status"] == "candidate"


def test_side_pure_label_swap_and_reverse_arm_drift_protection() -> None:
    """双腕瞬时标签纯互换须平滑桥接主拳并消除假事件；前手出拳时后手漂移亦同级过滤。"""
    n = 110
    times = np.arange(n, dtype=float) / 30.0
    baseline = np.arange(15)
    cfg = FeedbackConfig()
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", "left")
    r_sh, r_el, r_wr, *_ = sides_for_stance("rear", "left")

    # 1) 纯互换 4 帧（rear 伸出期间，60..63 帧 front/rear 手腕坐标对调，64 帧换回）
    lm_swap = np.repeat(_side_guard_pose("left")[None], n, axis=0)
    base_s = lm_swap[0].copy()
    for i in range(45, 78):
        u = np.sin(np.pi * (i - 45) / 32.0)
        lm_swap[i, r_el, :2] = (base_s[r_el, 0] + 0.12 * u, 0.30)
        lm_swap[i, r_wr, :2] = (base_s[r_wr, 0] + 0.24 * u, 0.30)
    swap_slice = slice(60, 64)
    saved_f = lm_swap[swap_slice, f_wr, :2].copy()
    lm_swap[swap_slice, f_wr, :2] = lm_swap[swap_slice, r_wr, :2]
    lm_swap[swap_slice, r_wr, :2] = saved_f
    mask = np.ones((n, 33), dtype=bool)
    torso = chain_torso(lm_swap, mask)
    assert (
        observe_straight(
            lm_swap, mask, times, torso, baseline, [baseline], "front", "left", cfg, "side"
        ).events
        == []
    )
    rear_swapped = observe_straight(
        lm_swap, mask, times, torso, baseline, [baseline], "rear", "left", cfg, "side"
    )
    assert (
        len(rear_swapped.events) == 1
        and rear_swapped.events[0].start <= 48
        and rear_swapped.events[0].end >= 74
    )

    # 2) 反向遮挡：前手打直拳期间，后手漂移到伸直前手（4 帧）不得造出假后手事件。
    lm_rev = np.repeat(_side_guard_pose("left")[None], n, axis=0)
    for i in range(45, 78):
        u = np.sin(np.pi * (i - 45) / 32.0)
        lm_rev[i, f_el, :2] = (base_s[f_el, 0] + 0.11 * u, 0.30)
        lm_rev[i, f_wr, :2] = (base_s[f_wr, 0] + 0.22 * u, 0.30)
    lm_rev[60:64, r_wr, :2] = lm_rev[60:64, f_wr, :2]
    lm_rev[60:64, r_el, :2] = lm_rev[60:64, f_el, :2]
    torso_rev = chain_torso(lm_rev, mask)
    assert (
        len(
            observe_straight(
                lm_rev, mask, times, torso_rev, baseline, [baseline], "front", "left", cfg, "side"
            ).events
        )
        == 1
    )
    assert (
        observe_straight(
            lm_rev, mask, times, torso_rev, baseline, [baseline], "rear", "left", cfg, "side"
        ).events
        == []
    )


@pytest.mark.parametrize("punch_kind", ["straight", "hook"])
def test_side_twist_retraction_does_not_swallow_rear_peak_and_boundaries(punch_kind: str) -> None:
    """边收前手边拧腰转肩出后手时前手不拖尾吞后手峰值；真实保持、连贯交叉与对侧缺帧不误伤。"""
    n = 110
    times = np.arange(n, dtype=float) / 30.0
    baseline = np.arange(15)
    cfg = FeedbackConfig()
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", "left")
    r_sh, r_el, r_wr, *_ = sides_for_stance("rear", "left")

    # 1) 边收前手边拧腰转肩出后手：前手 35..46 回收到护位，但 44..66 左肩后转 -0.07、右肩前转 +0.07。
    lm_tw = np.repeat(_side_guard_pose("left")[None], n, axis=0)
    base_s = lm_tw[0].copy()
    for i in range(35, 47):
        u = np.sin(np.pi * (i - 35) / 11.0)
        lm_tw[i, f_el, :2] = (base_s[f_el, 0] + 0.10 * u, 0.30)
        lm_tw[i, f_wr, :2] = (base_s[f_wr, 0] + 0.20 * u, 0.30)
    for i in range(44, 67):
        u = np.sin(np.pi * (i - 44) / 22.0)
        lm_tw[i, f_sh, 0] = base_s[f_sh, 0] - 0.07 * u
        lm_tw[i, r_sh, 0] = base_s[r_sh, 0] + 0.07 * u
        lm_tw[i, r_el, :2] = (base_s[r_el, 0] + 0.12 * u, 0.30)
        lm_tw[i, r_wr, :2] = (base_s[r_wr, 0] + 0.24 * u, 0.30)
    mask = np.ones((n, 33), dtype=bool)
    torso_tw = chain_torso(lm_tw, mask)
    observer = observe_straight if punch_kind == "straight" else observe_hook
    obs_f = observer(
        lm_tw, mask, times, torso_tw, baseline, [baseline], "front", "left", cfg, "side"
    )
    obs_r = observer(
        lm_tw, mask, times, torso_tw, baseline, [baseline], "rear", "left", cfg, "side"
    )
    assert len(obs_f.events) == 1 and len(obs_r.events) == 1
    assert obs_f.events[0].end < obs_r.events[0].peak

    # 2) 负向边界：真实前手打出后一直伸直保持（即使随后拧肩），不得被误裁回撤。
    lm_held = lm_tw.copy()
    lm_held[40:, f_wr, 0] = base_s[f_wr, 0] + 0.20
    lm_held[40:, f_el, 0] = base_s[f_el, 0] + 0.10
    obs_held = observer(
        lm_held,
        mask,
        times,
        chain_torso(lm_held, mask),
        baseline,
        [baseline],
        "front",
        "left",
        cfg,
        "side",
    )
    assert len(obs_held.events) == 1 and obs_held.events[0].ending == "held"

    # 3) 边界：边收边出交叉帧 + 对侧手腕完全遮挡时，真实出拳均正常保留。
    lm_cross = np.repeat(_side_guard_pose("left")[None], n, axis=0)
    for i in range(30, 42):
        u = np.sin(np.pi * (i - 30) / 11.0)
        lm_cross[i, f_wr, 0] = base_s[f_wr, 0] + 0.20 * u
    for i in range(38, 52):
        u = np.sin(np.pi * (i - 38) / 13.0)
        lm_cross[i, r_wr, 0] = base_s[r_wr, 0] + 0.24 * u
    torso_c = chain_torso(lm_cross, mask)
    ev_cf = observer(
        lm_cross, mask, times, torso_c, baseline, [baseline], "front", "left", cfg, "side"
    ).events
    ev_cr = observer(
        lm_cross, mask, times, torso_c, baseline, [baseline], "rear", "left", cfg, "side"
    ).events
    assert len(ev_cf) == 1 and len(ev_cr) == 1 and ev_cf[0].peak < ev_cr[0].start
    mask_no_rear = mask.copy()
    mask_no_rear[:, r_wr] = False
    assert (
        len(
            observer(
                lm_cross,
                mask_no_rear,
                times,
                chain_torso(lm_cross, mask_no_rear),
                baseline,
                [baseline],
                "front",
                "left",
                cfg,
                "side",
            ).events
        )
        == 1
    )


@pytest.mark.parametrize("punch_kind", ["straight", "hook"])
def test_side_drift_mask_propagates_to_tail_trim_and_hook_peak(punch_kind: str) -> None:
    """半回撤期间对侧手短时漂移必须屏蔽为 NaN 并透传至拖尾裁剪与摆拳定峰。"""
    n, cfg = 90, FeedbackConfig()
    times = np.arange(n, dtype=float) / 30.0
    baseline = np.arange(15)
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", "left")
    r_sh, r_el, r_wr, *_ = sides_for_stance("rear", "left")

    # 1) 审查反例：前手 25..36 出拳后 35..65 保持半回撤（35 回撤至 0.133、36..65 为 0.147），
    #    后手 40..70 在帧 55 达峰，前手肘腕于 52..56（0.167s < 0.25s）漂移至后手肘腕。
    lm_trim = np.repeat(_side_guard_pose("left")[None], n, axis=0)
    base_s = lm_trim[0].copy()
    for i in range(25, 35):
        u = np.sin(np.pi * (i - 25) / 10.0)
        lm_trim[i, f_el, :2] = (base_s[f_el, 0] + 0.10 * u, 0.30)
        lm_trim[i, f_wr, :2] = (base_s[f_wr, 0] + 0.20 * u, 0.30)
    lm_trim[35, f_wr, :2] = (base_s[f_wr, 0] + 0.040, 0.36)  # ext = 0.133（<= hook settle_cap）
    lm_trim[36:66, f_wr, :2] = (base_s[f_wr, 0] + 0.044, 0.36)  # ext = 0.147（微低半回撤护位）
    for i in range(40, 71):
        u = np.sin(np.pi * (i - 40) / 30.0)
        lm_trim[i, r_el, :2] = (base_s[r_el, 0] + 0.12 * u, 0.28)
        lm_trim[i, r_wr, :2] = (base_s[r_wr, 0] + 0.24 * u, 0.28)
    lm_trim[52:57, f_el, :2] = lm_trim[52:57, r_el, :2]
    lm_trim[52:57, f_wr, :2] = lm_trim[52:57, r_wr, :2]
    mask = np.ones((n, 33), dtype=bool)
    torso = chain_torso(lm_trim, mask)
    observer = observe_straight if punch_kind == "straight" else observe_hook
    obs_f = observer(
        lm_trim, mask, times, torso, baseline, [baseline], "front", "left", cfg, "side"
    )
    obs_r = observer(lm_trim, mask, times, torso, baseline, [baseline], "rear", "left", cfg, "side")
    assert len(obs_f.events) == 1 and len(obs_r.events) == 1
    assert np.isnan(obs_f.reach[52:57]).all()
    assert obs_f.events[0].end == 35 < obs_r.events[0].peak

    # 2) observe_hook._refine_hook_peak 必须跳过 this_drift 帧，不把微缩假小臂当峰值。
    if punch_kind == "hook":
        lm_pk = np.repeat(_side_guard_pose("left")[None], n, axis=0)
        for i, dx in zip(
            range(22, 33),
            (0.041, 0.060, 0.070, 0.080, 0.096, 0.080, 0.070, 0.065, 0.060, 0.058, 0.041),
            strict=True,
        ):
            el_dx = 0.086 if i == 26 else 0.040
            lm_pk[i, f_el, :2] = (base_s[f_el, 0] + el_dx, 0.30)
            lm_pk[i, f_wr, :2] = (base_s[f_wr, 0] + dx, 0.30)
        lm_pk[30:38, r_el, :2] = (base_s[r_el, 0] + 0.12, 0.22)
        lm_pk[30:38, r_wr, :2] = (base_s[r_wr, 0] + 0.24, 0.22)
        lm_pk[33:36, f_wr, :2] = lm_pk[33:36, r_wr, :2]
        lm_pk[33:36, f_el, :2] = lm_pk[33:36, r_wr, :2] - np.array([0.005, 0.0])
        lm_pk[36, f_wr, :2] = (base_s[f_wr, 0] + 0.041, 0.30)
        obs_h = observe_hook(
            lm_pk,
            mask,
            times,
            chain_torso(lm_pk, mask),
            baseline,
            [baseline],
            "front",
            "left",
            cfg,
            "side",
        )
        assert len(obs_h.events) == 1
        assert np.isnan(obs_h.reach[33:36]).all()
        assert obs_h.events[0].peak not in {33, 34, 35}
        assert obs_h.events[0].peak == 26
