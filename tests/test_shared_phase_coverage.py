"""公开入口必须用同一动作实例的实际录像覆盖，缺失次数不能被相邻动作代替。"""

from copy import deepcopy

import numpy as np
import pytest

from core.evaluation import FeedbackConfig, evaluate_series, judge_views, phase_windows, rule_series
from core.evaluation.action_timing import shared_timeline
from core.evaluation.kick_phases import kick_combo_windows
from core.evaluation.stance_windows import settled_stance_windows, zero_event_stance_windows
from core.evaluation.step_reps import step_combo_windows
from tests.test_hook_and_step_rules import stance_pose
from tests.test_step_straight_combo import _series


def _rapid_punches():
    series = _series(0, seconds=4)
    for start in (30, 35, 40, 45):
        series["landmarks"][start : start + 4, 16, 0] += 0.18
        series["landmarks"][start : start + 4, 14, 0] += 0.09
    return series


def _select(series, indices):
    result = deepcopy(series)
    for key in ("landmarks", "valid_mask"):
        result[key] = result[key][indices]
    for key in ("times", "frames"):
        result[key] = [result[key][i] for i in indices]
    return result


@pytest.mark.parametrize(
    "removed,repetition",
    [
        (range(44, 120), 4),  # 末尾整次缺失，前一次距离不足旧的 0.4 秒容差。
        (range(34, 39), 2),  # 录像头尾均完整，但中间整次缺失。
        ([31], 1),  # 同次阶段内部缺帧：相邻数组下标不代表原视频时间连续。
        ([44, 45, 46], 4),  # 最后一次只剩末帧，不能按部分画面宣布完整通过。
        ([45], 4),  # 同帧率本应存在的阶段首帧不能用采样误差掩盖。
    ],
)
def test_missing_instance_blocks_practice_and_shared_judging(removed, repetition):
    side = _rapid_punches()
    retained = np.setdiff1d(np.arange(len(side["times"])), list(removed))
    views = {"front": _select(side, retained), "side": side}
    practice = evaluate_series("rear_straight", "left", views)
    judged = judge_views(views, "rear_straight", "left", FeedbackConfig())
    check_id = "rear_straight:finish:front:guard_shoulder"
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["status"] == "unable"
    assert f"第 {repetition} 次" in check["reason"]
    assert "正面录像" in check["reason"]
    front = next(item for item in judged["front"][0] if item.check_id == check_id)
    assert front.state == "unable" and front.skip_reason == "phase_not_found"
    assert f"第 {repetition} 次" in front.detail
    # 护手现在只看正面；独立的侧面出拳检查不受正面缺帧连坐。
    side_check = next(
        item
        for item in judged["side"][0]
        if item.check_id == "rear_straight:finish:rear:shoulder_level"
    )
    assert side_check.state == "pass"
    # 仍保存实际已有的测量，不将整段录像伪装成没有任何画面。
    assert front.valid_frames > 0 and front.measurements
    coverage = practice["alignment"]["phases"]["rear_straight:finish"]
    assert not coverage["reliable"]
    missing = [i for i in coverage["views"]["front"]["instances"] if not i["covered"]]
    assert [i["repetition"] for i in missing] == [repetition]
    assert coverage["views"]["side"]["complete"]


def test_front_only_rule_uses_same_missing_instance_gate():
    side = _series(2)
    front = _select(side, np.flatnonzero(np.asarray(side["times"]) < 3.9))
    views = {"front": front, "side": side}
    practice = evaluate_series("step_straight_combo", "left", views)
    judged = judge_views(views, "step_straight_combo", "left", FeedbackConfig())
    check_id = "rear_straight:finish:front:guard_shoulder"
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["fusion"]["method"] == "primary_view"
    assert check["status"] == "unable" and "第 2 次" in check["reason"]
    exported = next(item for item in judged["front"][0] if item.check_id == check_id)
    assert exported.state == "unable" and "第 2 次" in exported.detail
    source_only = next(
        item
        for item in practice["checks"]
        if item["id"] == "rear_straight:finish:rear:shoulder_level"
    )
    assert source_only["status"] == "not_observed"


@pytest.mark.parametrize("stride,offset", [(1, 0.01), (2, 0.0), (2, 0.01)])
def test_real_sampling_boundaries_cover_the_same_instances(stride, offset):
    side = _rapid_punches()
    front = _select(side, np.arange(0, len(side["times"]), stride))
    front["times"] = [time + offset for time in front["times"]]
    views = {"front": front, "side": side}
    practice = evaluate_series("rear_straight", "left", views)
    judged = judge_views(views, "rear_straight", "left", FeedbackConfig())
    check_id = "rear_straight:finish:front:guard_shoulder"
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["status"] == "not_observed"
    assert next(item for item in judged["front"][0] if item.check_id == check_id).state == "pass"
    assert practice["alignment"]["phases"]["rear_straight:finish"]["reliable"]
    projected = practice["diagnostics"]["front"]["projectedPhaseInstances"]
    assert projected == practice["diagnostics"]["side"]["phaseInstances"]


@pytest.mark.parametrize("action", ["rear_straight", "straight_combo"])
def test_boundary_tolerance_avoids_phantom_none_repetition_and_false_unable(action):
    side = _series(1, seconds=5)
    front = deepcopy(side)
    # 制造 < 1e-6 秒的边界时间戳抖动：确保与 project_windows 保持同一 ±1e-6 边界容差。
    front["times"] = [
        float(t) - 5e-7 if i % 2 == 0 else float(t) + 5e-7 for i, t in enumerate(front["times"])
    ]
    # 确保正侧站好且前手/后手各检查项有有效点（仅关注切片与实例归属，不产 repetition=None 幽灵帧）。
    views = {"front": front, "side": side}
    practice = evaluate_series(action, "left", views)
    judged = judge_views(views, action, "left", FeedbackConfig())

    dynamic_checks = [c for c in practice["checks"] if c["segment"] != "stance"]
    for chk in dynamic_checks:
        assert all(d["repetition"] is not None for d in chk.get("evidenceDetails", [])), chk["id"]
    for chk in judged["front"][0]:
        if chk.segment != "stance":
            assert all(d["repetition"] is not None for d in chk.evidence_details), chk.check_id

    # 正面有效帧全满且在容差内时，recover（settled_tail）与 hip_turn（absence）不得误降 unable。
    recover_check = next(
        c for c in practice["checks"] if c["id"] == "rear_straight:recovered:rear:punch_recover"
    )
    assert recover_check["status"] != "unable"
    hip_check = next(
        c for c in practice["checks"] if c["id"] == "rear_straight:finish:rear:hip_turn"
    )
    assert hip_check["status"] != "unable"

    # 同级验证 per_instance（front_hook 以正面为计时源，侧面为投影机位）。
    hook_front = _series(0, seconds=4)
    hook_t = np.asarray(hook_front["times"])
    inside = (hook_t >= 1.5) & (hook_t <= 2.1)
    hook_front["landmarks"][inside, 15, 0] += 0.2 * (
        1 - np.abs(2 * (hook_t[inside] - 1.5) / 0.6 - 1)
    )
    hook_side = deepcopy(hook_front)
    hook_side["times"] = [
        float(t) - 5e-7 if i % 2 == 0 else float(t) + 5e-7 for i, t in enumerate(hook_side["times"])
    ]
    hook_practice = evaluate_series("front_hook", "left", {"front": hook_front, "side": hook_side})
    unrec = next(
        c for c in hook_practice["checks"] if c["id"] == "front_hook:motion:front:punch_unrecovered"
    )
    assert unrec["status"] != "unable"
    assert all(d["repetition"] is not None for d in unrec["evidenceDetails"])

    # 负向对照：真缺帧（后手动作过程内缺失 1 帧）仍必须被实例门控拦截为 unable。
    rear_peak = next(
        e["peak"]
        for e in practice["diagnostics"]["side"]["eventDetails"]
        if e["segment"] == "rear_straight"
    )
    mid_rear = int(np.searchsorted(side["times"], rear_peak))
    keep_idx = np.setdiff1d(np.arange(len(side["times"])), [mid_rear])
    res_gap = evaluate_series(
        "rear_straight", "left", {"front": _select(side, keep_idx), "side": side}
    )
    assert not res_gap["alignment"]["phases"]["rear_straight:motion"]["reliable"]


def test_zero_event_stance_split_protects_static_stance_and_aligns_dynamic_actions():
    assert zero_event_stance_windows((), split=False) == {}
    runs = (np.arange(0, 7), np.arange(8, 15), np.arange(40, 47), np.arange(48, 55))
    stat_wins = zero_event_stance_windows(runs, split=False)
    dyn_wins = zero_event_stance_windows(runs, split=True)
    np.testing.assert_array_equal(stat_wins[("stance", "start")], stat_wins[("stance", "end")])
    assert int(stat_wins[("stance", "start")][0]) >= 40
    assert int(dyn_wins[("stance", "start")][0]) < 15
    np.testing.assert_array_equal(dyn_wins[("stance", "end")], stat_wins[("stance", "end")])

    def _seq_elbow_transition(view: str) -> dict:
        def _at(angle_deg: float) -> np.ndarray:
            lm = stance_pose("left", view).copy()
            sh = lm[11, :2].astype(float)
            el = sh + np.array([-0.14, 0.12])
            lm[13, :2] = el
            ang = float(np.arctan2((sh - el)[1], (sh - el)[0])) - float(np.radians(angle_deg))
            lm[15, :2] = el + 0.16 * np.array([np.cos(ang), np.sin(ang)])
            return lm

        p65, p105 = _at(65.0), _at(105.0)
        lm = np.repeat(p65[None], 90, axis=0)
        for idx, alpha in enumerate(np.linspace(0.0, 1.0, 15)[1:-1], start=25):
            lm[idx] = (1.0 - alpha) * p65 + alpha * p105
        lm[38:] = p105
        return rule_series(lm, list(range(90)), 30.0, 1.0)

    cfg = FeedbackConfig()
    views = {"front": _seq_elbow_transition("front"), "side": _seq_elbow_transition("side")}
    expected_settled = np.arange(60, 67)

    # settled_stance_windows 显式关闭 split_zero_event_stance 时起止同落末段，默认则首尾分置。
    placeholder = {("stance", "start"): np.arange(7), ("stance", "end"): np.arange(7)}
    static_settled = settled_stance_windows(
        views["side"], placeholder, [], cfg, split_zero_event_stance=False
    )
    dynamic_settled = settled_stance_windows(
        views["side"], placeholder, [], cfg, split_zero_event_stance=True
    )
    np.testing.assert_array_equal(static_settled[("stance", "start")], expected_settled)
    np.testing.assert_array_equal(static_settled[("stance", "end")], expected_settled)
    assert int(dynamic_settled[("stance", "start")][-1]) < 27
    np.testing.assert_array_equal(dynamic_settled[("stance", "end")], expected_settled)

    # 静态 stance 跨 phase_windows / shared_timeline / evaluate_series / judge_views 均收敛到 60..66。
    pw_s = phase_windows(views["front"], "stance", "left", cfg)
    st_s, _, _, _ = shared_timeline(views, "stance", "left", cfg)
    ev_s = evaluate_series("stance", "left", views, cfg)
    jv_s = judge_views(views, "stance", "left", cfg)
    np.testing.assert_array_equal(pw_s[("stance", "start")], expected_settled)
    np.testing.assert_array_equal(st_s["front"][("stance", "start")], expected_settled)
    np.testing.assert_array_equal(st_s["side"][("stance", "end")], expected_settled)
    assert (
        next(c for c in ev_s["checks"] if c["id"] == "stance:start:front:stance_elbow")["status"]
        == "not_observed"
    )
    assert (
        next(c for c in jv_s["side"][0] if c.check_id == "stance:start:front:stance_elbow").state
        == "pass"
    )

    # 动态 0 事件在直调（phase_windows / step_combo_windows / kick_combo_windows）与 shared_timeline 均一致分置首末稳态段。
    direct_runners = {
        "front_straight": lambda a: phase_windows(views["side"], a, "left", cfg),
        "straight_combo": lambda a: phase_windows(views["side"], a, "left", cfg),
        "step_straight_combo": lambda a: step_combo_windows(
            views["side"], "left", cfg, {}, action=a
        ),
        "step_hook_combo": lambda a: step_combo_windows(views["side"], "left", cfg, {}, action=a),
        "front_low_kick": lambda a: kick_combo_windows(views["side"], a, "left", cfg, {}),
        "rear_low_kick": lambda a: kick_combo_windows(views["side"], a, "left", cfg, {}),
        "step_front_low_kick": lambda a: kick_combo_windows(views["side"], a, "left", cfg, {}),
    }
    for action, direct_fn in direct_runners.items():
        st_d, diag_d, _, _ = shared_timeline(views, action, "left", cfg)
        assert diag_d["side"]["events"] == []
        assert int(st_d["side"][("stance", "start")][-1]) < 27
        np.testing.assert_array_equal(st_d["side"][("stance", "end")], expected_settled)
        for view in ("front", "side"):
            np.testing.assert_array_equal(
                st_d[view][("stance", "start")], st_d["side"][("stance", "start")]
            )
            np.testing.assert_array_equal(st_d[view][("stance", "end")], expected_settled)
        direct_wins = direct_fn(action)
        np.testing.assert_array_equal(
            direct_wins[("stance", "start")], st_d["side"][("stance", "start")]
        )
        np.testing.assert_array_equal(
            direct_wins[("stance", "end")], st_d["side"][("stance", "end")]
        )
