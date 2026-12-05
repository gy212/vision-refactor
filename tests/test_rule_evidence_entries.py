"""练习、考试与批量最终结果共同保存双面测量的完整证据。"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from core.evaluation import FeedbackConfig, compare_dual_streams, evaluate_series, rule_profile
from core.evaluation.rule_checks import judge_view, judge_views
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.spec import RuleContext
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.evaluation.scoring.exam_pool import rule_reports
from core.foundation.jsonable import to_jsonable
from core.pose.landmarks import L_ELBOW, L_SHOULDER, L_WRIST
from tests import golden_harness as H
from tests.test_hook_and_step_rules import _make_step_hook_views, _stance_pose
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
    # 已保存的旧默认值不能盖过新批准标准，否则报告文字与实际判断不一致。
    old_config = FeedbackConfig(stance_width_min=0.8, stance_width_max=1.2)
    judged = _check(judge_views(deepcopy(views), ACTION, "left", old_config)["front"][0])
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


@pytest.mark.parametrize("missing", ["time", "points", "view"])
def test_missing_paired_data_never_produces_reference_or_pass(missing):
    views = _paired_views()
    if missing == "time":
        views["side"]["times"] = [time + 0.001 for time in views["side"]["times"]]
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
