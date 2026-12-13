"""公开入口必须用同一动作实例的实际录像覆盖，缺失次数不能被相邻动作代替。"""

from copy import deepcopy

import numpy as np
import pytest

from core.evaluation import (
    FeedbackConfig,
    evaluate_series,
    judge_views,
    phase_windows,
    rule_profile,
    rule_series,
)
from core.evaluation.action_timing import shared_timeline
from core.evaluation.kick_phases import kick_combo_windows
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleProfile, RuleSpec
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.evaluation.stance_windows import settled_stance_windows, zero_event_stance_windows
from core.evaluation.step_reps import step_combo_windows
from core.pose.landmarks import L_ELBOW, MOUTH_L, MOUTH_R, R_WRIST
from core.reporting import (
    build_exam_report_model,
    build_report_model,
    format_report,
    render_html_report,
)
from tests.test_hook_and_step_rules import stance_pose
from tests.test_instance_coverage import _combo_signal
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


def test_phase_coverage_missing_frame_preserves_other_rep_unmeasured_and_observed_values():
    """R2 P1-2：第 1 次整轮缺肘且第 2 次录像缺 1 帧时，练考均保留两次时段、各自原因与已有实测。"""
    cfg = FeedbackConfig()
    action = "step_straight_combo"
    cid = "rear_straight:finish:front:guard_elbow"

    lm_s = _combo_signal(("ok", "ok"))
    lm_f = _combo_signal(("ok", "ok"))
    lm_f[58:63, L_ELBOW, 3] = 0.0  # 第 1 次后直拳击出正面左肘 0/5 帧可见
    front_full = rule_series(lm_f, range(len(lm_f)), 30.0, 1.0)
    keep = [i for i in range(len(lm_f)) if i != 119]  # 仅去掉第 2 次正面第 119 帧，保留原帧号
    views = {
        "front": _select(front_full, keep),
        "side": rule_series(lm_s, range(len(lm_s)), 30.0, 1.0),
    }

    p_res = evaluate_series(action, "left", deepcopy(views), cfg)
    p_chk = next(c for c in p_res["checks"] if c["id"] == cid)
    judged = judge_views(deepcopy(views), action, "left", cfg)
    e_checks = fuse_exam_view_checks(judged, action, "left", cfg)
    e_chk = next(c for c in e_checks if c["check_id"] == cid)

    assert p_chk["status"] == "unable"
    assert "正面录像未完整覆盖第 2 次" in p_chk["reason"]
    assert e_chk["machine_status"] == "unable" and e_chk["effective_status"] == "unable"
    assert e_chk["needs_review"] is True and e_chk["applied_deduction"] == 0.0

    for meas in (p_chk["measurements"][0], e_chk["measurements"][0]):
        assert meas["validFrames"] == 4 and meas["totalFrames"] == 9
        assert meas["values"][0]["verdictValue"] is None and meas["values"][0]["exceeded"] is None
        rep1, rep2 = meas["instances"]
        assert rep1["repetition"] == 1 and rep1["passed"] is None and rep1["measured"] is False
        assert rep1["validFrames"] == 0 and rep1["totalFrames"] == 5 and rep1["values"] == []
        assert rep1["reason"] == "左肘 0/5 帧可见" and rep1["missingLandmarks"] == ["左肘"]
        assert rep1["startTime"] < rep1["endTime"]
        assert rep2["repetition"] == 2 and rep2["passed"] is None and rep2["measured"] is True
        assert rep2["validFrames"] == 4 and rep2["totalFrames"] == 4
        assert rep2["values"][0]["value"] == pytest.approx(0.433, abs=0.02)
        assert rep2["values"][0]["exceeded"] is None
        assert "正面录像未完整覆盖该次阶段" in rep2["reason"]
        assert rep2["startTime"] < rep2["endTime"]

    p_model = build_report_model(
        {"id": "7" * 32, "action": action, "stance": "left", "result": p_res}
    )
    e_model = build_exam_report_model(
        {
            "scoring_mode": "rules_only",
            "stance": "left",
            "combined_percent": 100,
            "actions": [
                {
                    "action": action,
                    "action_label": "上步前后手直拳组合",
                    "stance": "left",
                    "rule_score": 1.0,
                    "final_score": 1.0,
                    "checks": e_checks,
                }
            ],
        }
    )
    for mod in (p_model, e_model):
        chk = next(c for c in mod.all_checks if c.id == cid)
        assert any(
            "未测到轮次：第 1 次" in line and "左肘 0/5 帧可见" in line
            for line in chk.essential_lines
        )
        assert any(
            "第 1 次" in line and "左肘 0/5 帧可见（未测到）" in line for line in chk.detail_lines
        )
        assert any(
            "第 2 次" in line and "0.43 倍上身长" in line and "正面录像未完整覆盖该次阶段" in line
            for line in chk.detail_lines
        )
        assert not any("（达标）" in line for line in chk.detail_lines)

    # 整次缺失录像（第 2 次 0 帧）同样保留第 1 次实测与第 2 次录像缺覆盖归因
    front_short = _select(front_full, np.flatnonzero(np.asarray(front_full["times"]) < 3.9))
    short_p = evaluate_series(action, "left", {"front": front_short, "side": views["side"]}, cfg)
    short_chk = next(c for c in short_p["checks"] if c["id"] == cid)
    assert short_chk["status"] == "unable"
    s_rep1, s_rep2 = short_chk["measurements"][0]["instances"]
    assert s_rep1["repetition"] == 1 and s_rep1["reason"] == "左肘 0/5 帧可见"
    assert s_rep2["repetition"] == 2 and s_rep2["measured"] is False
    assert "正面录像未覆盖该次阶段（0 帧）" in s_rep2["reason"]
    assert s_rep2["startTime"] < s_rep2["endTime"]


def test_single_rep_missing_one_frame_keeps_measured_values_vs_zero_frame_control():
    """R3 P1-1：单轮动作录像少 1 帧（帧占比/尾窗/峰值规则）须保留已测帧数与实测值，仅 0 帧时记未测到。"""
    cfg = FeedbackConfig()
    action = "step_straight_combo"
    guard_id = "rear_straight:finish:front:guard_elbow"
    recover_id = "rear_straight:recovered:rear:punch_recover"

    # 1) 单轮 vs 双轮对照同一缺帧（删正面第 59 帧）：第 1 次护肘均须保留 4/4 与 0.43，不得标为未测到
    for modes in (("ok",), ("ok", "ok")):
        lm = _combo_signal(modes)
        front_full = rule_series(lm, range(len(lm)), 30.0, 1.0)
        keep = [i for i in range(len(lm)) if i != 59]
        views = {
            "front": _select(front_full, keep),
            "side": rule_series(lm, range(len(lm)), 30.0, 1.0),
        }
        p_res = evaluate_series(action, "left", deepcopy(views), cfg)
        p_chk = next(c for c in p_res["checks"] if c["id"] == guard_id)
        e_checks = fuse_exam_view_checks(
            judge_views(deepcopy(views), action, "left", cfg), action, "left", cfg
        )
        e_chk = next(c for c in e_checks if c["check_id"] == guard_id)

        assert p_chk["status"] == "unable"
        assert e_chk["machine_status"] == "unable" and e_chk["effective_status"] == "unable"
        assert e_chk["needs_review"] is True and e_chk["applied_deduction"] == 0.0
        for meas in (p_chk["measurements"][0], e_chk["measurements"][0]):
            rep1 = next(it for it in meas["instances"] if it["repetition"] == 1)
            assert rep1["passed"] is None and rep1["measured"] is True
            assert rep1["validFrames"] == 4 and rep1["totalFrames"] == 4
            assert rep1["values"][0]["value"] == pytest.approx(0.433, abs=0.02)
            assert rep1["values"][0]["exceeded"] is None
            assert "正面录像未完整覆盖该次阶段（仅 4 帧）" in rep1["reason"]
            assert rep1["startTime"] < rep1["endTime"]
        if len(modes) == 1:
            rec = {"id": "8" * 32, "action": action, "stance": "left", "result": p_res}
            p_mod = build_report_model(rec)
            chk_m = next(c for c in p_mod.all_checks if c.id == guard_id)
            assert not any("未测到轮次" in line for line in chk_m.essential_lines)
            assert any(
                "第 1 次" in line
                and "0.43 倍上身长" in line
                and "正面录像未完整覆盖该次阶段（仅 4 帧）" in line
                for line in chk_m.detail_lines
            )
            only_rec = {**rec, "result": {**p_res, "checks": [p_chk]}}
            assert "未测到" not in format_report(only_rec)
            assert "未测到" not in render_html_report(only_rec)

    # 2) 单轮尾窗规则（punch_recover）缺 1 帧（删正面第 76 帧）同样保留尾窗实测 0.10（6/6），不标未测到
    lm_rec_s = _combo_signal(("ok",))
    lm_rec_f = _combo_signal(("ok",))
    lm_rec_f[:, [MOUTH_L, MOUTH_R], :2] = (0.58, 0.29)
    lm_rec_f[75:79, R_WRIST, :2] = (0.58, 0.47)
    lm_rec_f[79:82, R_WRIST, :2] = (0.58, 0.32)
    f_rec_full = rule_series(lm_rec_f, range(len(lm_rec_f)), 30.0, 1.0)
    keep_rec = [i for i in range(len(lm_rec_f)) if i != 76]
    rec_p = evaluate_series(
        action,
        "left",
        {
            "front": _select(f_rec_full, keep_rec),
            "side": rule_series(lm_rec_s, range(len(lm_rec_s)), 30.0, 1.0),
        },
        cfg,
    )
    rec_chk = next(c for c in rec_p["checks"] if c["id"] == recover_id)
    assert rec_chk["status"] == "unable"
    r1 = rec_chk["measurements"][0]["instances"][0]
    assert r1["repetition"] == 1 and r1["measured"] is True and r1["passed"] is None
    assert r1["validFrames"] == 6 and r1["totalFrames"] == 6
    assert r1["values"][0]["value"] == pytest.approx(0.10, abs=0.01)
    assert "正面录像未完整覆盖该次阶段（仅 6 帧）" in r1["reason"]

    # 3) 反例：单轮整次 0 帧（正面删除第 58..62 帧）仍明确按 0 帧未测到补记
    lm_zero = _combo_signal(("ok",))
    f_zero_full = rule_series(lm_zero, range(len(lm_zero)), 30.0, 1.0)
    keep_zero = [i for i in range(len(lm_zero)) if i not in range(58, 63)]
    zero_p = evaluate_series(
        action,
        "left",
        {
            "front": _select(f_zero_full, keep_zero),
            "side": rule_series(lm_zero, range(len(lm_zero)), 30.0, 1.0),
        },
        cfg,
    )
    zero_chk = next(c for c in zero_p["checks"] if c["id"] == guard_id)
    assert zero_chk["status"] == "unable"
    z1 = zero_chk["measurements"][0]["instances"][0]
    assert z1["repetition"] == 1 and z1["measured"] is False and z1["passed"] is None
    assert z1["validFrames"] == 0 and z1["totalFrames"] == 0 and z1["values"] == []
    assert "正面录像未覆盖该次阶段（0 帧）" in z1["reason"]

    # 4) 单轮峰值规则（punch_extension）缺 1 帧（4/4 有效）同样保留 180.0° 与录像缺覆盖原因
    lm_pk = _combo_signal(("ok",))
    ctx_pk = RuleContext(
        view="side",
        action=action,
        stance="left",
        phase_windows={"front_straight:finish": np.array([43, 44, 46, 47])},
        phase_instances={"front_straight:finish": ((1, np.array([43, 44, 46, 47])),)},
        phase_coverage={
            "front_straight:finish": {
                "views": {
                    "side": {
                        "complete": False,
                        "reason": "侧面录像未完整覆盖第 1 次动作的击出阶段（1.433–1.567 秒）",
                        "instances": [
                            {
                                "segment": "front_straight",
                                "phase": "finish",
                                "repetition": 1,
                                "start": 43 / 30.0,
                                "end": 47 / 30.0,
                                "covered": False,
                                "observedFrames": 4,
                            }
                        ],
                    }
                }
            }
        },
        baseline=np.arange(17, 24),
        params=cfg,
    )
    pk_out = next(
        o
        for o in evaluate_rules(
            lm_pk,
            np.asarray(lm_pk[:, :, 3] > 0.5, bool),
            rule_profile(action, "left", cfg),
            context=ctx_pk,
        )
        if o.spec.code == "front_straight:finish:front:punch_extension"
    )
    assert pk_out.state == "unable" and pk_out.valid_frames == 4 and pk_out.total_frames == 4
    p1 = pk_out.instances[0]
    assert p1["repetition"] == 1 and p1["measured"] is True and p1["passed"] is None
    assert p1["validFrames"] == 4 and p1["totalFrames"] == 4
    assert p1["values"][0]["value"] == pytest.approx(180.0, abs=0.5)
    assert p1["values"][0]["exceeded"] is None
    assert "侧面录像未完整覆盖该次阶段（仅 4 帧）" in p1["reason"]


def test_dual_view_partial_missing_second_rep_not_swallowed_and_whole_window_unchanged():
    """R3 对抗回归：双机位 2 轮（第 1 次有效，第 2 次正面 0 帧+侧面 3 帧）不吞第 2 次，整窗站姿缺帧保持空实例。"""
    cfg = FeedbackConfig()
    lm = np.repeat(stance_pose("left", "front")[None], 12, axis=0)
    mask = np.ones((12, 33), dtype=bool)
    dual_spec = RuleSpec(
        "front_straight:finish:front:dual_probe",
        "双机位覆盖探针",
        lambda arr, *_a: (
            np.zeros(len(arr), dtype=bool),
            np.ones(len(arr), dtype=bool),
            {"肘在肩下距离": (np.full(len(arr), 0.35), "倍上身长")},
        ),
        (11, 13),
        "front",
        "front_straight:finish",
        PhaseVerdict(3, 0.6, 0.3),
        required_views=("front", "side"),
    )
    ctx_dual = RuleContext(
        view="front",
        action="step_straight_combo",
        stance="left",
        phase_windows={"front_straight:finish": np.arange(6)},
        phase_instances={"front_straight:finish": ((1, np.arange(6)),)},
        phase_coverage={
            "front_straight:finish": {
                "views": {
                    "front": {
                        "complete": False,
                        "reason": "正面录像未完整覆盖第 2 次动作的击出阶段（3.400–3.600 秒）",
                        "instances": [
                            {
                                "repetition": 1,
                                "start": 1.40,
                                "end": 1.60,
                                "covered": True,
                                "observedFrames": 6,
                            },
                            {
                                "repetition": 2,
                                "start": 3.40,
                                "end": 3.60,
                                "covered": False,
                                "observedFrames": 0,
                            },
                        ],
                    },
                    "side": {
                        "complete": False,
                        "reason": "侧面录像未完整覆盖第 2 次动作的击出阶段（3.430–3.630 秒）",
                        "instances": [
                            {
                                "repetition": 1,
                                "start": 1.40,
                                "end": 1.60,
                                "covered": True,
                                "observedFrames": 6,
                            },
                            {
                                "repetition": 2,
                                "start": 3.43,
                                "end": 3.63,
                                "covered": False,
                                "observedFrames": 3,
                            },
                        ],
                    },
                }
            }
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out = evaluate_rules(lm, mask, RuleProfile("p", (dual_spec,)), context=ctx_dual)[0]
    assert out.state == "unable" and out.skip_reason == "phase_not_found"
    assert [it["repetition"] for it in out.instances] == [1, 2]
    r1, r2 = out.instances
    assert r1["measured"] is True and r1["passed"] is None and r1["validFrames"] == 6
    assert r1["values"][0]["value"] == pytest.approx(0.35) and r1["values"][0]["exceeded"] is None
    assert r2["measured"] is False and r2["passed"] is None
    assert r2["validFrames"] == 0 and r2["totalFrames"] == 0 and r2["values"] == []
    assert r2["startTime"] == pytest.approx(3.40) and r2["endTime"] == pytest.approx(3.63)
    assert "正面录像未覆盖该次阶段（0 帧）" in r2["reason"]
    assert "侧面录像未完整覆盖该次阶段（仅 3 帧）" in r2["reason"]

    # 整窗规则（stance:start 无轮次号）缺 1 帧仍保持 instances == () 不退化
    ctx_stance = RuleContext(
        view="front",
        action="stance",
        stance="left",
        phase_windows={"stance:start": np.arange(6)},
        phase_coverage={
            "stance:start": {
                "views": {
                    "front": {
                        "complete": False,
                        "reason": "正面录像未完整覆盖起始护位阶段（0.000–0.200 秒）",
                        "instances": [
                            {
                                "repetition": None,
                                "start": 0.0,
                                "end": 0.2,
                                "covered": False,
                                "observedFrames": 6,
                            }
                        ],
                    }
                }
            }
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out_st = next(
        o
        for o in evaluate_rules(lm, mask, rule_profile("stance", "left", cfg), context=ctx_stance)
        if o.spec.code == "stance:start:front:stance_height"
    )
    assert out_st.state == "unable" and out_st.instances == ()
