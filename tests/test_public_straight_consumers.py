"""相同直拳在单拳、组合及所有分析入口中真正使用同一机位和测量。"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from core.evaluation import (
    ACTIONS,
    FeedbackConfig,
    compare_dual_streams,
    evaluate_series,
    rule_profile,
)
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.rule_checks import judge_views
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleSpec
from core.evaluation.rules.verdict_summary import build_verdict_metadata, summarize_check_verdict
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.evaluation.scoring.exam_pool import rule_reports
from core.foundation.jsonable import to_jsonable
from tests import golden_harness as H
from tests.test_hook_and_step_rules import stance_pose
from tests.test_shared_motion_timing import _single_punch
from tests.test_step_straight_combo import _series


FIXTURES = Path(__file__).parent / "fixtures" / "pose33_v3"


def _visible_side_punch(role, angle):
    front, side = _series(1), _series(1)
    shoulder, elbow, wrist = (11, 13, 15) if role == "front" else (12, 14, 16)
    # 固定肩腕的动作轨迹，以两条等长臂段构造指定肘角；正面同一肘被遮住。
    lm = side["landmarks"]
    chord = lm[:, wrist, :2] - lm[:, shoulder, :2]
    normal = np.column_stack((-chord[:, 1], chord[:, 0]))
    lm[:, elbow, :2] = (lm[:, shoulder, :2] + lm[:, wrist, :2]) / 2
    lm[:, elbow, :2] += normal * np.tan(np.deg2rad((180 - angle) / 2)) / 2
    front["valid_mask"][:, elbow] = False
    front["landmarks"][:, elbow, 3] = 0
    return {"front": front, "side": side}


def _exam(views, action):
    targets = {
        view: [
            {
                "name": ACTIONS[action],
                "action": action,
                "view": view,
                "series": series,
                "start": 0,
                "end": len(series["frames"]) - 1,
            }
        ]
        for view, series in views.items()
    }
    return rule_reports(targets["front"], targets["side"], FeedbackConfig())


def _batch(views, action):
    names = {view: f"consumer://{view}.mp4" for view in views}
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
                rule_action=action,
            )
    finally:
        H.clear_registry()


@pytest.mark.parametrize(
    ("action", "role"),
    [
        ("front_straight", "front"),
        ("rear_straight", "rear"),
        ("straight_combo", "front"),
        ("straight_combo", "rear"),
        ("step_straight_combo", "front"),
        ("step_straight_combo", "rear"),
    ],
)
@pytest.mark.parametrize(("angle", "status"), [(168.10, "not_observed"), (167.01, "candidate")])
def test_visible_punch_is_judged_in_every_composition_and_public_entry(action, role, angle, status):
    views = _visible_side_punch(role, angle)
    check_id = f"{role}_straight:finish:{role}:punch_extension"
    practice = evaluate_series(action, "left", deepcopy(views))
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["status"] == status
    assert "168°" in check["standard"]
    assert check["fusion"]["baseWeights"] == {"front": 0.0, "side": 1.0}
    assert {item["view"] for item in check["measurements"]} == {"side"}
    assert "availability" not in check

    judged = judge_views(deepcopy(views), action, "left", FeedbackConfig())
    exam = _exam(deepcopy(views), action)
    batch = _batch(deepcopy(views), action)
    outputs = [
        judged["side"][0],
        tuple(item for report in exam for item in report["checks"]),
        batch.side_rule_checks,
    ]
    expected_frames = [item["frame"] for item in check["evidenceDetails"]]
    for checks in outputs:
        result = next(item for item in checks if item.check_id == check_id)
        assert result.state == ("pass" if status == "not_observed" else "violation")
        assert result.view == "side"
        assert result.valid_frames == result.total_frames >= 3
        assert "试用" not in result.name
        assert [item["frame"] for item in result.evidence_details] == expected_frames
        assert result.measurements == tuple(check["measurements"][0]["values"])


@pytest.mark.parametrize("case", ["unpaired_front", "missing_side_reference"])
def test_review_cases_keep_the_same_events_and_verdicts_in_every_output(case):
    if case == "unpaired_front":
        series = _series(1)
        series["landmarks"][:, [14, 16], :] = _series(0)["landmarks"][:, [14, 16], :]
        views = {"front": deepcopy(series), "side": deepcopy(series)}
        action, source, segment = "step_straight_combo", "side", "front_straight"
    else:
        views = {"front": _single_punch(), "side": _single_punch()}
        views["side"]["valid_mask"][:, 0] = False
        views["side"]["landmarks"][:, 0, 3] = 0
        action, source, segment = "rear_straight", "front", "rear_straight"
    practice = evaluate_series(action, "left", deepcopy(views))
    judged = judge_views(deepcopy(views), action, "left", FeedbackConfig())
    exam = _exam(deepcopy(views), action)
    batch = _batch(deepcopy(views), action)
    expected = practice["sharedActionRecord"]
    assert expected["timingSource"] == source
    assert len(expected["eventDetails"]) == 1
    assert expected["eventDetails"][0]["segment"] == segment
    phases = [item for item in expected["phaseInstances"] if item["segment"] == segment]
    assert {"motion", "finish"} <= {item["phase"] for item in phases}
    assert to_jsonable(judged[source][1]["sharedActionRecord"]) == to_jsonable(expected)
    assert to_jsonable(exam[0]["sharedActionRecord"]) == to_jsonable(expected)
    assert to_jsonable(batch.shared_action_records) == [to_jsonable(expected)]
    check_id = f"{segment}:finish:{segment.split('_')[0]}:punch_extension"
    practice_check = next(item for item in practice["checks"] if item["id"] == check_id)
    for output in (
        judged["side"][0],
        tuple(item for report in exam for item in report["checks"]),
        batch.side_rule_checks,
    ):
        check = next(item for item in output if item.check_id == check_id)
        assert check.state in {"pass", "violation"}
        assert practice_check["status"] == (
            "candidate" if check.state == "violation" else "not_observed"
        )
        assert check.evidence_details


@pytest.mark.parametrize("angle,status", [(150, "candidate"), (174, "not_observed")])
def test_l3_l4_metadata_and_factual_reason_in_practice_and_exam(angle, status):
    views = _visible_side_punch("rear", angle)
    cfg = FeedbackConfig()
    action, stance = "rear_straight", "left"
    check_id = "rear_straight:finish:rear:punch_extension"

    practice = evaluate_series(action, stance, deepcopy(views), cfg)
    p_chk = next(c for c in practice["checks"] if c["id"] == check_id)
    assert p_chk["status"] == status
    m = p_chk["measurements"][0]
    assert m["verdictMode"] == "peak_reach"
    assert isinstance(m["triggerRatio"], float)
    assert m["settledFrames"] is None
    assert len(m["instances"]) == 1
    assert m["instances"][0]["repetition"] == 1
    assert m["instances"][0]["passed"] is (status == "not_observed")
    assert m["instances"][0]["startTime"] < m["instances"][0]["endTime"]

    val = m["values"][0]
    assert val["name"] == "出拳手肘夹角" and val["unit"] == "度"
    assert val["targetText"] == "≥ 168°"
    assert val["representativeValue"] is not None
    assert val["verdictValue"] is not None
    assert val["exceeded"] is (status == "candidate")
    assert val["verdictLabel"] == ("最高仅" if status == "candidate" else "最高达")

    # 练习 reason 须为直白实测结论，不得出现旧样板套话
    assert "出拳手肘夹角" in p_chk["reason"] and "168°" in p_chk["reason"]
    assert "本项按" not in p_chk["reason"] and "按动作与检查项权重" not in p_chk["reason"]

    # 考试 RuleCheck 保留 detail=""（golden 不变量），并在 fuse_exam_view_checks 产出同样直白 reason
    judged = judge_views(deepcopy(views), action, stance, cfg)
    raw_side = next(c for c in judged["side"][0] if c.check_id == check_id)
    assert raw_side.detail == ""
    assert raw_side.verdict_mode == "peak_reach" and len(raw_side.instances) == 1
    fused_exam = fuse_exam_view_checks(judged, action, stance, cfg)
    e_chk = next(c for c in fused_exam if c["check_id"] == check_id)
    assert "出拳手肘夹角" in e_chk["reason"] and "168°" in e_chk["reason"]
    assert "正侧加权融合判定" not in e_chk["reason"]


def test_elbow_extension_without_phase_instances_non_contiguous_runs():
    """无 phase_instances 且索引不连续时，直拳伸肘须按连续段汇总违规峰值且不伪造 repetition。"""
    cfg = FeedbackConfig()
    sh, el, wr, *_ = sides_for_stance("front", "left")

    def _run_punch(n_frames: int, run_specs: list[tuple[range, float]], indices: np.ndarray):
        lm = np.repeat(stance_pose("left", "side")[None], n_frames, axis=0)
        lm[:, sh, :2] = (0.45, 0.35)
        lm[:, el, :2] = (0.65, 0.35)
        for frame_rng, angle_deg in run_specs:
            rad = np.deg2rad(180.0 - angle_deg)
            lm[list(frame_rng), wr, :2] = (
                0.65 + 0.15 * np.cos(rad),
                0.35 + 0.15 * np.sin(rad),
            )
        ctx = RuleContext(
            view="side",
            action="front_straight",
            stance="left",
            phase_windows={"front_straight:finish": indices},
            baseline=np.arange(4),
            params=cfg,
        )
        return next(
            o
            for o in evaluate_rules(
                lm,
                np.ones((n_frames, 33), bool),
                rule_profile("front_straight", "left", cfg),
                context=ctx,
            )
            if o.spec.code == "front_straight:finish:front:punch_extension"
        )

    out_viol = _run_punch(16, [(range(2, 7), 180.0), (range(10, 15), 120.0)], np.r_[2:7, 10:15])
    assert out_viol.state == "violation"
    assert out_viol.instances == ()
    val_v = out_viol.measurements[0]
    assert val_v["verdictValue"] == pytest.approx(120.0, abs=0.5)
    assert val_v["verdictLabel"] == "最高仅"
    assert val_v["exceeded"] is True
    reason_v = summarize_check_verdict(
        status=out_viol.state,
        measurements=[
            {
                "view": "side",
                "violationRatio": out_viol.violation_ratio,
                "values": out_viol.measurements,
                "instances": out_viol.instances,
                "verdictMode": out_viol.verdict_mode,
            }
        ],
    )
    assert "120.0°" in reason_v and "最高仅" in reason_v and "180.0°" not in reason_v

    # 多段均不合格时取最差不合格连续段峰值；不足违规门槛通过时取全窗峰值。
    out_multi = _run_punch(
        24,
        [(range(2, 7), 180.0), (range(10, 15), 140.0), (range(18, 23), 120.0)],
        np.r_[2:7, 10:15, 18:23],
    )
    assert out_multi.state == "violation"
    assert out_multi.instances == ()
    assert out_multi.measurements[0]["verdictValue"] == pytest.approx(120.0, abs=0.5)
    assert out_multi.measurements[0]["verdictLabel"] == "最高仅"
    assert out_multi.measurements[0]["exceeded"] is True

    out_pass = _run_punch(18, [(range(2, 10), 180.0), (range(14, 16), 120.0)], np.r_[2:10, 14:16])
    assert out_pass.state == "pass"
    assert out_pass.instances == ()
    assert out_pass.measurements[0]["verdictValue"] == pytest.approx(180.0, abs=0.5)
    assert out_pass.measurements[0]["verdictLabel"] == "峰值"
    assert out_pass.measurements[0]["exceeded"] is False


def test_single_metric_peak_reach_violation_fallback_never_reports_passing_peak():
    """单一峰值可达规则在未命中失败轮次时仍须回退到违规子集峰值，禁止返回达标峰值。"""
    spec = RuleSpec(
        code="front_straight:finish:front:punch_extension",
        title="直拳伸肘",
        check=lambda lm, m, b, bm, c: (np.zeros(len(lm), bool), np.ones(len(lm), bool), {}),
        required=(11, 13, 15),
        view="side",
        scope="front_straight:finish",
        aggregation=PhaseVerdict(3, 0.6, 0.3, absence=True),
    )
    indices = np.arange(4)
    valid = np.ones(4, bool)
    bad = np.array([False, True, True, True])
    arr = np.array([180.0, 118.0, 122.0, 115.0])
    ctx = RuleContext(view="side", action="front_straight", stance="left")
    summaries, instances = build_verdict_metadata(
        spec,
        ctx,
        indices,
        valid,
        bad,
        valid,
        {"出拳手肘夹角": (arr, "度")},
        [(None, np.ones(4, bool))],
        (),
        issue=True,
        unable=False,
    )
    assert instances == ()
    assert summaries[0]["verdictValue"] == pytest.approx(122.0)
    assert summaries[0]["verdictLabel"] == "最高仅"
    assert summaries[0]["exceeded"] is True
