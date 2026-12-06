"""练习、考试与批量最终结果共同保存双面测量的完整证据。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from core.evaluation import FeedbackConfig, compare_dual_streams, evaluate_series
from core.evaluation.rule_checks import judge_view, judge_views
from core.evaluation.scoring.exam_pool import rule_reports
from core.foundation.jsonable import to_jsonable
from tests import golden_harness as H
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
    assert "0.7 倍肩宽" in practice_check["standard"]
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
    assert "0.8 倍肩宽" in tight_check["standard"]
    assert "1.2 倍肩宽" in tight_check["standard"]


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
