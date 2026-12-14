"""练习、考试与批量最终结果共同保存双面测量的完整证据。"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from core.evaluation import FeedbackConfig, compare_dual_streams, evaluate_series, rule_profile
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.rule_checks import judge_view, judge_views
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.rule_targets import hook_bend_side_limit
from core.evaluation.rules.spec import RuleContext
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.evaluation.scoring.exam_pool import rule_reports
from core.foundation.jsonable import to_jsonable
from core.pose.landmarks import L_ELBOW, L_SHOULDER, L_WRIST, MOUTH_L, MOUTH_R, R_ELBOW, R_WRIST
from tests import golden_harness as H
from tests.test_hook_and_step_rules import _make_step_hook_views, _stance_pose, stance_pose
from tests.test_step_straight_combo import _series

ACTION = "step_straight_combo"
CHECK_ID = "stance:start::stance_width"
FIXTURES = Path(__file__).parent / "fixtures" / "pose33_v3"


def _paired_views():
    front, side = _series(1), _series(1)
    front["landmarks"][:, [29, 30, 31, 32], 0] = 0.5
    for series in (front, side):
        series["landmarks"][:, 11, 0] = 0.45
        series["landmarks"][:, 12, 0] = 0.55
    return {"front": front, "side": side}


def _check(checks):
    return next(check for check in checks if check.check_id == CHECK_ID)


def _exam(views):
    targets = {
        view: [
            {
                "name": "上步前后手直拳组合",
                "action": ACTION,
                "view": view,
                "series": series,
                "start": 0,
                "end": len(series["frames"]) - 1,
            }
        ]
        for view, series in views.items()
    }
    return rule_reports(targets["front"], targets["side"], FeedbackConfig())


def _batch(views):
    names = {view: f"evidence://{view}.mp4" for view in views}
    H.clear_registry()
    for view, series in views.items():
        H.register_video(names[view], series["landmarks"], width=720, height=720)
    try:
        with H.replay_context():
            return compare_dual_streams(
                FIXTURES / "front_template.npz",
                FIXTURES / "side_template.npz",
                names["front"],
                names["side"],
                pose_variant="full",
                enable_rules=True,
                rule_action=ACTION,
            )
    finally:
        H.clear_registry()


def _assert_complete(details, catalog):
    catalog = {frame["id"]: frame for frame in catalog}
    assert {item["view"] for item in details} == {"front", "side"}
    primaries = {item["ref"]: item for item in details if item["view"] == "front"}
    references = [item for item in details if item["view"] == "side"]
    assert primaries and references
    for detail in details:
        frame = catalog[detail["ref"]]
        assert detail["frame"] == frame["frame"]
        assert detail["timeSeconds"] == frame["timeSeconds"]
        assert len(frame["landmarks"]) == len(frame["validMask"]) == 33
        assert detail["requiredViews"] == ["front", "side"]
    for reference in references:
        primary = primaries[reference["referenceFor"]]
        assert reference["purpose"] == "reference"
        assert reference["timeSeconds"] == primary["timeSeconds"]
        assert reference["highlightJoints"] == [11, 12]
        assert primary["timingSource"] == "side"
        assert reference["timingSource"] == "own_view"


@pytest.mark.parametrize(
    ("width_ratio", "status"),
    [(0.69, "candidate"), (0.75, "not_observed"), (1.22, "not_observed"), (1.4, "candidate")],
)
def test_all_final_outputs_keep_the_same_paired_measurement_evidence(width_ratio, status):
    views = _paired_views()
    gap = 0.1 * width_ratio
    views["front"]["landmarks"][:, [29, 31], 0] = 0.5 - gap / 2
    views["front"]["landmarks"][:, [30, 32], 0] = 0.5 + gap / 2
    practice = evaluate_series(ACTION, "left", deepcopy(views))
    practice_check = next(check for check in practice["checks"] if check["id"] == CHECK_ID)
    judged = _check(judge_views(deepcopy(views), ACTION, "left", FeedbackConfig())["front"][0])
    exam = _check(_exam(deepcopy(views))[0]["checks"])
    batch = _check(_batch(deepcopy(views)).front_rule_checks)

    assert practice_check["status"] == status
    assert "0.7" in practice_check["standard"] and "肩宽" in practice_check["standard"]
    assert "1.35 倍肩宽" in practice_check["standard"]
    for action in ("stance", "rear_straight"):
        sibling = evaluate_series(action, "left", deepcopy(views))
        check = next(c for c in sibling["checks"] if c["id"] == CHECK_ID)
        assert check["status"] == status
        assert check["standard"] == practice_check["standard"]
    _assert_complete(practice_check["evidenceDetails"], practice["evidence"])
    for check in (judged, exam, batch):
        assert check.state == ("violation" if status == "candidate" else "pass")
        saved = json.loads(json.dumps(to_jsonable(check)))
        _assert_complete(saved["evidence_details"], saved["evidence_catalog"])
        # 入口权重可不同，但不能改变原画面、部位、来源及参照。
        observed = [
            {key: value for key, value in item.items() if key != "weight"}
            for item in saved["evidence_details"]
        ]
        expected = [
            {key: value for key, value in item.items() if key != "weight"}
            for item in practice_check["evidenceDetails"]
        ]
        assert observed == expected

    # 自定义收紧站距（0.8～1.2）时，判定结论与标准文案同步实时更新，报告文字与实际判断严格一致。
    tight_cfg = FeedbackConfig(stance_width_min=0.8, stance_width_max=1.2)
    tight_practice = evaluate_series(ACTION, "left", deepcopy(views), tight_cfg)
    tight_check = next(c for c in tight_practice["checks"] if c["id"] == CHECK_ID)
    tight_judged = _check(judge_views(deepcopy(views), ACTION, "left", tight_cfg)["front"][0])
    assert tight_check["status"] == "candidate"
    assert tight_judged.state == "violation"
    assert "0.80～1.20 倍肩宽" in tight_check["standard"]


@pytest.mark.parametrize("missing", ["time", "points", "view"])
def test_missing_paired_data_never_produces_reference_or_pass(missing):
    views = _paired_views()
    if missing == "time":
        # 错开 1.5 帧（50ms @30fps，最近帧差 16.7ms > 0.45*interval 参照容差，但仍在伴随观测 1*interval 内）。
        views["side"]["times"] = [time + 0.05 for time in views["side"]["times"]]
    elif missing == "points":
        views["side"]["valid_mask"][:, [11, 12]] = False
    else:
        views.pop("side")
    judged = _check(judge_views(views, ACTION, "left", FeedbackConfig())["front"][0])
    assert judged.state == "unable"
    if missing == "time":
        assert judged.evidence_details and judged.evidence_catalog
        assert all(detail["purpose"] != "reference" for detail in judged.evidence_details)
        primaries = [detail for detail in judged.evidence_details if detail["view"] == "front"]
        companions = [detail for detail in judged.evidence_details if detail["view"] == "side"]
        assert primaries and all(detail["purpose"] == "diagnostic" for detail in primaries)
        primary_refs = {detail["ref"] for detail in primaries}
        assert companions and all(
            detail["purpose"] == "observation"
            and detail["highlightJoints"] == []
            and detail["weight"] == 0.0
            and detail.get("referenceFor") in primary_refs
            for detail in companions
        )
    else:
        # 计时来源本身缺失，阶段没有定位，不能借其他阶段的帧冒充。
        assert not judged.evidence_details and not judged.evidence_catalog


def test_single_view_rule_output_records_own_original_times():
    series = _series(1)
    checks, _ = judge_view(series, "side", ACTION, "left", FeedbackConfig())
    details = [detail for check in checks for detail in check.evidence_details]
    assert details
    assert all(detail["timingSource"] == "own_view" for detail in details)
    assert all(detail["timeSeconds"] == series["times"][detail["frame"]] for detail in details)
    assert all(detail["purpose"] != "reference" for detail in details)


def test_unable_check_preserves_cause_and_null_verdict_fields():
    views = _paired_views()
    views.pop("side")
    cfg = FeedbackConfig()
    judged = _check(judge_views(views, ACTION, "left", cfg)["front"][0])
    assert judged.state == "unable"
    assert judged.instances == ()
    for item in judged.measurements:
        assert item["verdictValue"] is None
        assert item["verdictLabel"] == ""
        assert item["exceeded"] is None

    practice = evaluate_series(ACTION, "left", views, cfg)
    p_chk = next(c for c in practice["checks"] if c["id"] == CHECK_ID)
    assert p_chk["status"] == "unable"
    assert p_chk["reason"] and "未发现" not in p_chk["reason"]


def test_hook_bend_hip_pct_settled_tail_and_dual_fusion_reason():
    """验证摆拳 2 指标超标标记、翻胯 %、settledFrames/unable 与双视角融合结论。"""
    cfg = FeedbackConfig()
    lm_s = np.repeat(_stance_pose("left", "side")[None], 6, axis=0)
    lm_s[:, L_SHOULDER, :2] = (0.45, 0.35)
    lm_s[:, L_ELBOW, :2] = (0.65, 0.35)
    lm_s[:, L_WRIST, :2] = (0.50, 0.35)
    mask = np.ones(lm_s.shape[:2], bool)
    ctx_hk = RuleContext(
        view="side",
        action="front_hook",
        stance="left",
        phase_windows={"front_hook:finish": np.arange(6)},
        baseline=np.arange(6),
        params=cfg,
    )
    hk_out = next(
        o
        for o in evaluate_rules(lm_s, mask, rule_profile("front_hook", "left", cfg), context=ctx_hk)
        if o.spec.code == "front_hook:finish:front:hook_arm_bend"
    )
    hk_vals = {v["name"]: v for v in hk_out.measurements}
    assert hk_out.state == "violation"
    assert hk_vals["腕相对肘前向偏移"]["exceeded"] is False
    assert hk_vals["侧面小臂与大臂投影比"]["exceeded"] is True
    assert (
        hk_vals["侧面小臂与大臂投影比"]["targetText"] == "手腕在肘后 ≤ 0.50、在肘前 ≤ 0.70 倍大臂"
    )

    views = _make_step_hook_views(stance="left", reps=2)
    practice = evaluate_series("step_hook_combo", "left", views, cfg)
    by_id = {c["id"]: c for c in practice["checks"]}
    st_width = by_id["stance:end::stance_width"]
    assert st_width["measurements"][0]["verdictMode"] == "settled_tail"
    assert isinstance(st_width["measurements"][0]["settledFrames"], int)
    assert st_width["measurements"][0]["settledFrames"] > 0

    hip_chk = by_id["front_hook:finish:front:hip_turn"]
    hip_val = hip_chk["measurements"][0]["values"][0]
    assert hip_val["unit"] == "%" and hip_val["targetText"] == "≤ 80%"
    assert "本项按" not in hip_chk["reason"]

    sl_chk = by_id["front_hook:finish:front:shoulder_level"]
    assert len(sl_chk["measurements"]) == 2
    assert "正面" in sl_chk["reason"] and "侧面" in sl_chk["reason"]
    assert "本项按" not in sl_chk["reason"]

    judged = judge_views(views, "step_hook_combo", "left", cfg)
    fused = fuse_exam_view_checks(judged, "step_hook_combo", "left", cfg)
    exam_sl = next(c for c in fused if c["check_id"] == "front_hook:finish:front:shoulder_level")
    assert "正面" in exam_sl["reason"] and "侧面" in exam_sl["reason"]
    assert "正侧加权融合判定" not in exam_sl["reason"]

    single_front = evaluate_series("step_hook_combo", "left", {"front": views["front"]}, cfg)
    un = next(c for c in single_front["checks"] if c["code"] == "step_feet_together")
    assert un["status"] == "unable"
    assert un["reason"] and "未发现" not in un["reason"]


def _verdict_reason(out, view: str) -> str:
    return summarize_check_verdict(
        status=out.state,
        measurements=[
            {
                "view": view,
                "violationRatio": out.violation_ratio,
                "values": out.measurements,
                "instances": out.instances,
                "verdictMode": out.verdict_mode,
            }
        ],
    )


def test_partial_frame_ratio_violation_reports_violating_median_and_ratio():
    """P1-2：frame_ratio 30%–49% 超标时不得报达标全窗中位数，须输出超标帧中位与占比。"""
    cfg = FeedbackConfig()
    lm = np.repeat(stance_pose("left", "side")[None], 10, axis=0)
    lm[:4, R_ELBOW, 1] = 0.274  # (0.274 - 0.25) / 0.30 = 0.08 < 0.18
    lm[4:, R_ELBOW, 1] = 0.37  # (0.37 - 0.25) / 0.30 = 0.40 >= 0.18
    ctx = RuleContext(
        view="side",
        action="front_straight",
        stance="left",
        phase_windows={"front_straight:motion": np.arange(10)},
        baseline=np.arange(4),
        params=cfg,
    )
    out = next(
        o
        for o in evaluate_rules(
            lm, np.ones((10, 33), bool), rule_profile("front_straight", "left", cfg), context=ctx
        )
        if o.spec.code == "front_straight:motion:rear:guard_elbow"
    )
    assert out.state == "violation"
    val = out.measurements[0]
    assert val["median"] == pytest.approx(0.40)
    assert val["verdictValue"] == pytest.approx(0.08)
    assert val["verdictLabel"] == "超标帧中位"
    assert val["exceeded"] is True
    reason = _verdict_reason(out, "side")
    assert "40%" in reason and "0.08" in reason and "超标帧中位" in reason
    assert "实测中位 0.40" not in reason


def test_multi_rep_overall_pass_with_local_failing_rep_avoids_all_passed_copy():
    """P1-3：多次动作总体通过但存在局部未达标次时，不得误报「各次均达标」。"""
    cfg = FeedbackConfig()
    lm = np.repeat(stance_pose("left", "side")[None], 30, axis=0)
    lm[:, R_ELBOW, 1] = 0.37
    lm[10:16, R_ELBOW, 1] = 0.274
    ctx = RuleContext(
        view="side",
        action="front_straight",
        stance="left",
        phase_windows={"front_straight:motion": np.arange(30)},
        phase_instances={
            "front_straight:motion": (
                (1, np.arange(10)),
                (2, np.arange(10, 20)),
                (3, np.arange(20, 30)),
            )
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out_guard = next(
        o
        for o in evaluate_rules(
            lm, np.ones((30, 33), bool), rule_profile("front_straight", "left", cfg), context=ctx
        )
        if o.spec.code == "front_straight:motion:rear:guard_elbow"
    )
    assert out_guard.state == "pass"
    assert [inst["passed"] for inst in out_guard.instances] == [True, False, True]
    guard_reason = _verdict_reason(out_guard, "side")
    assert "各次均达标" not in guard_reason
    assert "总体未超标" in guard_reason and "第 2 次" in guard_reason and "0.40" in guard_reason

    sh, el, wr, *_ = sides_for_stance("front", "left")
    lm_ext = np.repeat(stance_pose("left", "side")[None], 36, axis=0)
    lm_ext[:, sh, :2], lm_ext[:, el, :2] = (0.45, 0.35), (0.65, 0.35)
    lm_ext[10:18, wr, :2] = (
        0.65 + 0.15 * np.cos(np.deg2rad(5.0)),
        0.35 + 0.15 * np.sin(np.deg2rad(5.0)),
    )
    lm_ext[30:32, wr, :2] = (
        0.65 + 0.15 * np.cos(np.deg2rad(20.0)),
        0.35 + 0.15 * np.sin(np.deg2rad(20.0)),
    )
    ctx_ext = RuleContext(
        view="side",
        action="front_straight",
        stance="left",
        phase_windows={"front_straight:finish": np.r_[10:18, 30:32]},
        phase_instances={"front_straight:finish": ((1, np.arange(10, 18)), (2, np.arange(30, 32)))},
        baseline=np.arange(4),
        params=cfg,
    )
    out_ext = next(
        o
        for o in evaluate_rules(
            lm_ext,
            np.ones((36, 33), bool),
            rule_profile("front_straight", "left", cfg),
            context=ctx_ext,
        )
        if o.spec.code == "front_straight:finish:front:punch_extension"
    )
    assert out_ext.state == "pass" and out_ext.verdict_mode == "peak_reach"
    assert [inst["passed"] for inst in out_ext.instances] == [True, False]
    assert out_ext.measurements[0]["verdictValue"] == pytest.approx(175.0)
    assert out_ext.measurements[0]["verdictLabel"] == "峰值"
    ext_reason = _verdict_reason(out_ext, "side")
    assert "各次均达标" not in ext_reason
    assert "总体未超标" in ext_reason and "175.0°" in ext_reason and "第 2 次" in ext_reason


def test_missing_phase_coverage_sanitizes_verdict_fields_and_instances():
    """P1-5：phase_coverage 缺失覆写为 unable 时须清空判定脏字段并保留现场统计。"""
    cfg = FeedbackConfig()
    lm = np.repeat(stance_pose("left", "front")[None], 10, axis=0)
    ctx = RuleContext(
        view="front",
        action="stance",
        stance="left",
        phase_windows={"stance:start": np.arange(10)},
        phase_coverage={
            "stance:start": {
                "views": {"front": {"complete": False, "reason": "正面录像未完整覆盖起始护位阶段"}}
            }
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out = next(
        o
        for o in evaluate_rules(
            lm, np.ones((10, 33), bool), rule_profile("stance", "left", cfg), context=ctx
        )
        if o.spec.code == "stance:start:front:stance_height"
    )
    assert out.state == "unable" and out.skip_reason == "phase_not_found"
    assert out.instances == () and out.settled_frames is None
    m = out.measurements[0]
    assert m["verdictValue"] is None and m["verdictLabel"] == "" and m["exceeded"] is None
    assert m["median"] is not None and m["targetText"]

    lm_s = np.repeat(stance_pose("left", "side")[None], 20, axis=0)
    ctx_s = RuleContext(
        view="side",
        action="front_straight",
        stance="left",
        phase_windows={"front_straight:motion": np.arange(20)},
        phase_instances={"front_straight:motion": ((1, np.arange(10)), (2, np.arange(10, 20)))},
        phase_coverage={
            "front_straight:motion": {
                "views": {"side": {"complete": False, "reason": "侧面录像未完整覆盖动作过程阶段"}}
            }
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out_s = next(
        o
        for o in evaluate_rules(
            lm_s,
            np.ones((20, 33), bool),
            rule_profile("front_straight", "left", cfg),
            context=ctx_s,
        )
        if o.spec.code == "front_straight:motion:rear:guard_elbow"
    )
    assert out_s.state == "unable" and out_s.settled_frames is None
    assert [inst["repetition"] for inst in out_s.instances] == [1, 2]
    assert all(
        inst["passed"] is None
        and "侧面录像未完整覆盖动作过程阶段" in inst["reason"]
        and all(v["exceeded"] is None for v in inst["values"])
        for inst in out_s.instances
    )
    ms = out_s.measurements[0]
    assert ms["verdictValue"] is None and ms["verdictLabel"] == "" and ms["exceeded"] is None
    assert ms["median"] is not None and ms["targetText"]


def test_hook_bend_side_limit_strips_front_limit_when_behind_elbow():
    """腕在肘后时摆拳弯臂上限只保留肘后红线，不得泄漏在肘前数值。"""
    cfg = FeedbackConfig()
    dual = "手腕在肘后 ≤ 0.50、在肘前 ≤ 0.70 倍大臂"
    assert hook_bend_side_limit(-0.30, dual, cfg) == ("手腕在肘后", "≤ 0.50 倍大臂")
    assert hook_bend_side_limit(0.20, dual, cfg) == ("手腕在肘前", "≤ 0.70 倍大臂")
    assert hook_bend_side_limit(0.0, dual, cfg) == ("手腕在肘前", "≤ 0.70 倍大臂")
    assert hook_bend_side_limit(-0.30, "手腕在肘后 ≤ 0.50 倍大臂", cfg) == (
        "手腕在肘后",
        "≤ 0.50 倍大臂",
    )
    assert hook_bend_side_limit(None, dual, cfg) == ("", dual)

    custom_cfg = FeedbackConfig(hook_bend_tight_ratio=0.42)
    assert hook_bend_side_limit(-0.30, "手腕在肘后 ≤ 0.42、在肘前 ≤ 0.70 倍大臂", custom_cfg) == (
        "手腕在肘后",
        "≤ 0.42 倍大臂",
    )
    assert hook_bend_side_limit(-0.30, "", custom_cfg) == ("手腕在肘后", "≤ 0.42 倍大臂")


@pytest.mark.parametrize(
    ("reps", "el_amp", "wr_amp", "practice_status", "exam_status"),
    [
        (1, 0.26, 0.06, "candidate", "violation"),
        (1, 0.24, 0.12, "not_observed", "pass"),
        (2, 0.24, 0.12, "not_observed", "pass"),
    ],
)
def test_hook_arm_bend_behind_elbow_e2e_reason_excludes_front_limit(
    reps, el_amp, wr_amp, practice_status, exam_status
):
    """腕在肘后的单窗违规、单窗通过与多轮全过均只输出肘后要求，不混入在肘前上限。"""
    cfg = FeedbackConfig()
    views = _make_step_hook_views(stance="left", reps=reps)
    _, f_el, f_wr, *_ = sides_for_stance("front", "left")
    lm_s = views["side"]["landmarks"]
    times = np.asarray(views["side"]["times"])
    for k in range(reps):
        f_start = 1.2 + 2.2 * k
        f_end = f_start + 0.32
        for i in np.flatnonzero((times >= f_start) & (times <= f_end)):
            u = np.sin(np.pi * (times[i] - f_start) / (f_end - f_start))
            lm_s[i, f_el, :2] = (0.56 + el_amp * u, 0.26)
            lm_s[i, f_wr, :2] = (0.58 + wr_amp * u, 0.25)

    cid = "front_hook:finish:front:hook_arm_bend"
    practice = evaluate_series("step_hook_combo", "left", deepcopy(views), cfg)
    p_chk = next(c for c in practice["checks"] if c["id"] == cid)
    assert p_chk["status"] == practice_status
    assert "手腕在肘后，要求 ≤ 0.50 倍大臂" in p_chk["reason"]
    assert "在肘前" not in p_chk["reason"]

    fused = fuse_exam_view_checks(
        judge_views(deepcopy(views), "step_hook_combo", "left", cfg), "step_hook_combo", "left", cfg
    )
    e_chk = next(c for c in fused if c["check_id"] == cid)
    assert e_chk["machine_status"] == exam_status
    assert "手腕在肘后，要求 ≤ 0.50 倍大臂" in e_chk["reason"]
    assert "在肘前" not in e_chk["reason"]


def test_arm_swing_multi_rep_mixed_failure_keeps_non_simultaneous_rep():
    """多次甩臂混合失败（单指标超标+异帧未同时达标）须在 L3 结论中同时保留两类失败轮次。"""
    cfg = FeedbackConfig()
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", "left")
    lm = np.repeat(stance_pose("left", "front")[None], 8, axis=0)
    # Rep 1：drop = 0.25（超标），elbow = 180°（达标）
    lm[:4, f_sh, :2] = (0.55, 0.25)
    lm[:4, f_el, :2] = (0.65, 0.2875)
    lm[:4, f_wr, :2] = (0.75, 0.325)
    # Rep 2：前两帧 drop = 0.55 / elbow = 90°，后两帧 drop = 0.25 / elbow = 180°（未同帧达标）
    lm[4:6, f_sh, :2] = (0.55, 0.25)
    lm[4:6, f_el, :2] = (0.55, 0.415)
    lm[4:6, f_wr, :2] = (0.715, 0.415)
    lm[6:8, f_sh, :2] = (0.55, 0.25)
    lm[6:8, f_el, :2] = (0.65, 0.2875)
    lm[6:8, f_wr, :2] = (0.75, 0.325)

    scope = "front_low_kick:finish"
    ctx = RuleContext(
        view="front",
        action="front_low_kick",
        stance="left",
        phase_windows={scope: np.arange(8)},
        phase_instances={scope: ((1, np.arange(4)), (2, np.arange(4, 8)))},
        baseline=np.arange(4),
        params=cfg,
    )
    out = next(
        o
        for o in evaluate_rules(
            lm, np.ones((8, 33), bool), rule_profile("front_low_kick", "left", cfg), context=ctx
        )
        if o.spec.code == "front_low_kick:finish:front:arm_swing"
    )
    assert out.state == "violation"
    assert [inst["passed"] for inst in out.instances] == [False, False]
    assert out.instances[0]["values"][0]["exceeded"] is True
    assert all(v["exceeded"] is False for v in out.instances[1]["values"])
    reason = _verdict_reason(out, "front")
    assert "第 1 次" in reason and "0.25" in reason
    assert "第 2 次未在同一帧同时达标" in reason

    # 全部轮次均为异帧未同时达标时，保持完整双指标说明不变。
    lm_all_split = np.concatenate([lm[4:8], lm[4:8]], axis=0)
    out_split = next(
        o
        for o in evaluate_rules(
            lm_all_split,
            np.ones((8, 33), bool),
            rule_profile("front_low_kick", "left", cfg),
            context=ctx,
        )
        if o.spec.code == "front_low_kick:finish:front:arm_swing"
    )
    split_reason = _verdict_reason(out_split, "front")
    assert "第 1、2 次未在同一帧同时达标（" in split_reason


@pytest.mark.parametrize("fps_pair", [(29.97, 30.0), (30.0, 29.97)])
def test_slight_fps_difference_retains_paired_reference_with_highlights(fps_pair):
    front_fps, side_fps = fps_pair
    views = _paired_views()
    views["front"]["times"] = [i / front_fps for i in range(len(views["front"]["frames"]))]
    views["side"]["times"] = [i / side_fps for i in range(len(views["side"]["frames"]))]

    practice = evaluate_series(ACTION, "left", deepcopy(views))
    check = next(c for c in practice["checks"] if c["id"] == CHECK_ID)
    judged = _check(judge_views(deepcopy(views), ACTION, "left", FeedbackConfig())["front"][0])

    for details in (check["evidenceDetails"], judged.evidence_details):
        primaries = [d for d in details if d["view"] == "front"]
        refs = [d for d in details if d["view"] == "side" and d["purpose"] == "reference"]
        assert primaries and refs
        assert not any(d["view"] == "side" and d["purpose"] == "observation" for d in details)
        by_ref = {d["ref"]: d for d in primaries}
        for ref in refs:
            assert ref["highlightJoints"] == [11, 12]
            assert ref["referenceFor"] in by_ref
            assert abs(ref["timeSeconds"] - by_ref[ref["referenceFor"]]["timeSeconds"]) <= (
                0.5 / min(front_fps, side_fps) + 1e-6
            )

    # 负向对照：微帧率差下若侧面肩部关键点本身遮挡，仍不得伪造 reference。
    views["side"]["valid_mask"][:, [11, 12]] = False
    masked = _check(judge_views(views, ACTION, "left", FeedbackConfig())["front"][0])
    assert not any(d["purpose"] == "reference" for d in masked.evidence_details)


def test_multi_rep_dual_metric_or_mixed_violation_recomputes_violating_median():
    """P2-3：多轮次双指标 OR 规则单轮同时 ≥25% 过高与 ≥25% 过低时，回填超标并重算超标帧中位。"""
    cfg = FeedbackConfig()
    f_sh, _, _, f_hp, _, f_ak, _, k_to = sides_for_stance("front", "left")
    r_sh, _, _, sup_hip, sup_kn, sup_ak, *_ = sides_for_stance("rear", "left")

    lm = np.repeat(stance_pose("left", "side")[None], 20, axis=0).astype(float)
    lm[:, [f_sh, r_sh], :2] = (0.50, 0.25)
    lm[:, [f_hp, sup_hip], :2] = (0.50, 0.55)  # torso = 0.30
    lm[:, sup_kn, :2] = (0.50, 0.75)
    lm[:, sup_ak, :2] = (0.50, 0.90)
    lm[:, f_ak, :2] = (0.62, 0.65)
    lm[:, k_to, 0] = 0.68
    lm[:, k_to, 1] = 0.65  # 默认合规：high=-0.333, low=-0.333

    # Rep 1 (0..7)：3/8 (37.5%) 过高 (+0.15) + 3/8 (37.5%) 过低 (+0.17) + 2/8 达标 -> 75% 违规但单项均 <50%
    lm[0:3, k_to, 1] = 0.505  # (0.55 - 0.505) / 0.30 = +0.15 (> 0.06)
    lm[3:6, k_to, 1] = 0.801  # (0.801 - 0.75) / 0.30 = +0.17 (> 0.08)
    # Rep 2 (8..15)：2/8 (25%) 过高 (+0.12) + 2/8 (25%) 过低 (+0.14) + 4/8 达标 -> 50% 违规但单项均 <50%
    lm[8:10, k_to, 1] = 0.514  # (0.55 - 0.514) / 0.30 = +0.12 (> 0.06)
    lm[10:12, k_to, 1] = 0.792  # (0.792 - 0.75) / 0.30 = +0.14 (> 0.08)
    # Rep 3 (16..19)：全合规（整窗 10/20 = 50% >= trigger_ratio=0.50）

    scope = "front_low_kick:finish"
    ctx = RuleContext(
        view="side",
        action="front_low_kick",
        stance="left",
        phase_windows={scope: np.arange(20)},
        phase_instances={scope: ((1, np.arange(8)), (2, np.arange(8, 16)), (3, np.arange(16, 20)))},
        baseline=np.arange(4),
        params=cfg,
    )
    out = next(
        o
        for o in evaluate_rules(
            lm, np.ones((20, 33), bool), rule_profile("front_low_kick", "left", cfg), context=ctx
        )
        if o.spec.code == "front_low_kick:finish:front:kick_height"
    )
    assert out.state == "violation"
    assert [inst["passed"] for inst in out.instances] == [False, False, True]

    rep1 = {v["name"]: v for v in out.instances[0]["values"]}
    rep2 = {v["name"]: v for v in out.instances[1]["values"]}
    rep3 = {v["name"]: v for v in out.instances[2]["values"]}
    assert rep1["脚尖高出支撑胯"]["exceeded"] is True
    assert rep1["脚尖高出支撑胯"]["value"] == pytest.approx(0.15)
    assert rep1["脚尖低于支撑膝"]["exceeded"] is True
    assert rep1["脚尖低于支撑膝"]["value"] == pytest.approx(0.17)
    assert rep2["脚尖高出支撑胯"]["exceeded"] is True
    assert rep2["脚尖高出支撑胯"]["value"] == pytest.approx(0.12)
    assert rep2["脚尖低于支撑膝"]["exceeded"] is True
    assert rep2["脚尖低于支撑膝"]["value"] == pytest.approx(0.14)
    assert rep3["脚尖高出支撑胯"]["exceeded"] is False
    assert rep3["脚尖低于支撑膝"]["exceeded"] is False

    reason = _verdict_reason(out, "side")
    assert "0.15 倍上身长" in reason and "0.17 倍上身长" in reason
    assert "-0.33" not in reason


def test_settled_tail_unable_preserves_observed_rep_tail_window_value():
    """R2 P1-1：收拳第 2 次缺测导致整体 unable 时，第 1 次须沿用原尾部稳定帧中位（0.10 而非全窗 0.60）。"""
    from core.evaluation.rule_checks import rule_series
    from tests.test_instance_coverage import _combo_signal

    cfg = FeedbackConfig()
    lm_s = _combo_signal(("ok", "ok"))
    lm_f = _combo_signal(("ok", "ok"))
    lm_f[:, [MOUTH_L, MOUTH_R], :2] = (0.58, 0.29)
    lm_f[75:79, R_WRIST, :2] = (0.58, 0.47)  # 前 4 帧腕嘴距 = 0.60 倍上身长
    lm_f[79:82, R_WRIST, :2] = (0.58, 0.32)  # 后 3 帧腕嘴距 = 0.10 倍上身长（尾 4 帧中位 0.10）
    lm_f[135:142, R_WRIST, :2] = (0.58, 0.32)

    views_ok = {
        "front": rule_series(lm_f.copy(), range(len(lm_f)), 30.0, 1.0),
        "side": rule_series(lm_s.copy(), range(len(lm_s)), 30.0, 1.0),
    }
    lm_f_masked = lm_f.copy()
    lm_f_masked[135:142, R_WRIST, 3] = 0.0  # 仅遮挡第 2 次收拳右腕，第 1 次画面与时段完全不变
    views_masked = {
        "front": rule_series(lm_f_masked, range(len(lm_f_masked)), 30.0, 1.0),
        "side": rule_series(lm_s.copy(), range(len(lm_s)), 30.0, 1.0),
    }

    cid = "rear_straight:recovered:rear:punch_recover"
    ok_p = next(
        c
        for c in evaluate_series(ACTION, "left", deepcopy(views_ok), cfg)["checks"]
        if c["id"] == cid
    )
    ok_rep1_val = ok_p["measurements"][0]["instances"][0]["values"][0]["value"]
    assert ok_p["status"] == "not_observed"
    assert ok_rep1_val == pytest.approx(0.10, abs=0.01)

    p_res = evaluate_series(ACTION, "left", deepcopy(views_masked), cfg)
    p_chk = next(c for c in p_res["checks"] if c["id"] == cid)
    e_judged = judge_views(deepcopy(views_masked), ACTION, "left", cfg)
    e_chk = next(
        c for c in fuse_exam_view_checks(e_judged, ACTION, "left", cfg) if c["check_id"] == cid
    )

    assert p_chk["status"] == "unable"
    assert e_chk["machine_status"] == "unable" and e_chk["effective_status"] == "unable"
    assert e_chk["needs_review"] is True and e_chk["applied_deduction"] == 0.0
    for meas in (p_chk["measurements"][0], e_chk["measurements"][0]):
        assert meas["settledFrames"] == 4
        assert meas["values"][0]["median"] == pytest.approx(ok_rep1_val, abs=1e-6)
        assert meas["values"][0]["verdictValue"] is None and meas["values"][0]["exceeded"] is None
        rep1, rep2 = meas["instances"]
        assert rep1["repetition"] == 1 and rep1["measured"] is True and rep1["passed"] is None
        assert rep1["values"][0]["value"] == pytest.approx(ok_rep1_val, abs=1e-6)
        assert rep1["values"][0]["exceeded"] is None
        assert rep2["repetition"] == 2 and rep2["measured"] is False and rep2["passed"] is None
        assert rep2["validFrames"] == 0 and rep2["totalFrames"] == 7 and rep2["values"] == []
        assert rep2["reason"] == "右腕 0/7 帧可见" and rep2["missingLandmarks"] == ["右腕"]
