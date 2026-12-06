"""四个入口的最终 JSON 保留同一次识别的完整动作记录，包括空识别和缺失阶段。"""

from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from batch.batch_dual_compare import write_pose33_jsonl
from core.evaluation import (
    FeedbackConfig,
    compare_dual_templates,
    evaluate_series,
    judge_view,
    judge_views,
    rule_series,
)
from core.evaluation.action_catalog import action_segments
from core.evaluation import action_timing
from core.evaluation.action_events import ActionEvent
from core.evaluation.action_record import shared_action_record
from core.evaluation.event_phases import (
    combo_transition_windows,
    combo_unpaired_event_ids,
    filter_combo_events,
    observed_phase_windows,
)
from core.evaluation.motion_events import MotionEvent
from core.evaluation.scoring.exam_pool import rule_reports, score_exam_pools
from core.foundation import to_jsonable
from core.pose import Pose33RawSeries
from core.recording import write_result_json
from core.recording.steps import result_payload
from tests import golden_harness as H
from tests.test_rule_evidence_entries import ACTION, FIXTURES, _batch, _paired_views
from tests.test_step_straight_combo import _combo_with_nested_front_ghost, _series


def _views(case):
    views = _paired_views()
    if case == "zero_events":
        views = {view: _series(0) for view in views}
    elif case == "missing_phase":
        # 来源的前后手都完整；正面只录到第一拳中途。
        for key in ("landmarks", "valid_mask", "frames", "times"):
            views["front"][key] = views["front"][key][:49]
    return views


def _exam_result(views):
    def raw_series(video, **_kwargs):
        series = views[Path(video).stem]
        return Pose33RawSeries(
            series["landmarks"],
            {
                "fps": 30.0,
                "width": 720,
                "height": 720,
                "frame_count": len(series["frames"]),
                "start_frame": 0,
            },
        )

    def compare(templates, video, **_kwargs):
        return [
            SimpleNamespace(
                score=0.8, start_frame=0, end_frame=len(views[Path(video).stem]["frames"]) - 1
            )
            for _ in templates
        ]

    template = Path("上步前后手直拳组合.npz")
    return score_exam_pools(
        [template] if "front" in views else [],
        [template] if "side" in views else [],
        Path("front.mp4"),
        Path("side.mp4"),
        compare=compare,
        raw_series=raw_series,
        stop_evt=Event(),
    )


@pytest.mark.parametrize("case", ["complete", "zero_events", "missing_phase"])
def test_final_files_keep_one_complete_record_for_each_paired_action(case, tmp_path, monkeypatch):
    views = _views(case)
    calls = []
    detect = action_timing.step_combo_windows

    def detect_once(*args, **kwargs):
        calls.append(args[0])
        return detect(*args, **kwargs)

    monkeypatch.setattr(action_timing, "step_combo_windows", detect_once)
    practice = evaluate_series(ACTION, "left", deepcopy(views))
    assert len(calls) == 1
    judged = judge_views(deepcopy(views), ACTION, "left", FeedbackConfig())
    assert len(calls) == 2
    exam = _exam_result(deepcopy(views))
    assert len(calls) == 3
    batch = _batch(deepcopy(views))
    assert len(calls) == 4

    practice_path, exam_path, batch_path = (
        tmp_path / name for name in ("record.json", "result.json", "compare_results.jsonl")
    )
    practice_path.write_text(json.dumps(to_jsonable(practice)), encoding="utf-8")
    write_result_json(exam_path, {"result": result_payload(exam)})
    write_pose33_jsonl(batch_path, [(batch, {}, [], [], {})])
    expected = json.loads(practice_path.read_text())["sharedActionRecord"]
    exam_reports = json.loads(exam_path.read_text())["result"]["rule_checks"]
    batch_saved = json.loads(batch_path.read_text())
    assert judged["front"][1]["sharedActionRecord"] is judged["side"][1]["sharedActionRecord"]
    assert to_jsonable(judged["front"][1]["sharedActionRecord"]) == expected
    assert exam_reports[0]["sharedActionRecord"] == expected
    assert [report["sharedActionRecordReport"] for report in exam_reports] == [0, 0]
    assert "sharedActionRecord" not in exam_reports[1]
    assert batch_saved["shared_action_records"] == [expected]
    assert all("sharedActionRecord" not in check for check in batch_saved["front_rule_checks"])
    assert expected["sourceSelection"] == practice["alignment"]["sourceSelection"]
    assert expected["eventDetails"] == practice["diagnostics"]["side"]["eventDetails"]
    assert expected["phaseInstances"] == practice["diagnostics"]["side"]["phaseInstances"]
    assert expected["phases"] == to_jsonable(practice["alignment"]["phases"])
    if case == "zero_events":
        assert expected["eventDetails"] == expected["phaseInstances"] == []
        assert expected["timingSource"] == "side"
        assert expected["views"]["side"]["reason"]
    else:
        assert len(expected["eventDetails"]) == 2
        assert len(expected["phaseInstances"]) >= 4


@pytest.mark.parametrize("view", ["front", "side"])
def test_single_view_and_missing_timing_source_still_save_the_record(view, tmp_path):
    series = _series(1)
    practice = evaluate_series(ACTION, "left", {view: deepcopy(series)})
    _, diagnostics = judge_view(deepcopy(series), view, ACTION, "left", FeedbackConfig())
    exam = _exam_result({view: deepcopy(series)})
    path = tmp_path / "result.json"
    write_result_json(path, {"result": result_payload(exam)})
    record = practice["sharedActionRecord"]
    assert diagnostics["sharedActionRecord"] == record
    assert json.loads(path.read_text())["result"]["rule_checks"][0][
        "sharedActionRecord"
    ] == to_jsonable(record)
    assert record["inputViews"] == [view]
    if view == "front":
        assert record["timingSource"] is None
        assert record["sourceSelection"]["selectedView"] is None
        assert record["eventDetails"] == record["phaseInstances"] == []
        assert record["reason"]
    else:
        assert len(record["eventDetails"]) == 2


def test_single_video_two_segments_save_their_independent_records(tmp_path):
    video = "records://single.mp4"
    H.clear_registry()
    H.register_video(video, _series(2)["landmarks"], width=720, height=720)
    try:
        with H.replay_context():
            result = compare_dual_templates(
                FIXTURES / "front_template.npz",
                FIXTURES / "side_template.npz",
                video,
                pose_variant="full",
                enable_rules=True,
                rule_action=ACTION,
            )
    finally:
        H.clear_registry()
    path = tmp_path / "compare_results.jsonl"
    write_pose33_jsonl(path, [(result, {}, [], [], {})])
    records = json.loads(path.read_text())["shared_action_records"]
    assert [record["inputViews"] for record in records] == [["front"], ["side"]]
    assert records[0]["timingSource"] is None
    assert records[1]["timingSource"] == "side"


def test_exam_repeated_actions_reference_their_own_record():
    views = _paired_views()
    targets = {
        view: [
            {
                "name": "上步前后手直拳组合",
                "action": ACTION,
                "view": view,
                "series": deepcopy(series),
                "start": 0,
                "end": len(series["frames"]) - 1,
            }
            for _ in range(2)
        ]
        for view, series in views.items()
    }
    reports = rule_reports(targets["front"], targets["side"], FeedbackConfig())
    assert [report["sharedActionRecordReport"] for report in reports] == [0, 1, 0, 1]
    assert ["sharedActionRecord" in report for report in reports] == [True, True, False, False]


def test_shared_action_record_excludes_discarded_overlap_across_all_entries():
    side = _combo_with_nested_front_ghost()
    front = _series(1)
    views = {"front": front, "side": side}

    practice = evaluate_series(ACTION, "left", deepcopy(views))
    judged = judge_views(deepcopy(views), ACTION, "left", FeedbackConfig())
    exam = _exam_result(deepcopy(views))
    batch = _batch(deepcopy(views))

    record = to_jsonable(practice["sharedActionRecord"])
    assert record["eventCounts"] == {"side": {"front_straight": 1, "rear_straight": 1}}
    assert [ev["eventId"] for ev in record["eventDetails"]] == [
        "front_straight:1",
        "rear_straight:1",
    ]
    assert set(record["discardedOverlapEventIds"]) <= {"front_straight:2"}
    assert record["unpairedEventIds"] == []
    assert all(
        inst["end"] <= 1.85
        for inst in record["phaseInstances"]
        if inst["segment"] == "front_straight" and inst["phase"] in {"motion", "finish"}
    )
    assert to_jsonable(judged["front"][1]["sharedActionRecord"]) == record
    assert to_jsonable(result_payload(exam)["rule_checks"][0]["sharedActionRecord"]) == record
    assert to_jsonable(batch.shared_action_records) == [record]


def test_shared_action_record_tracks_second_line_filter_combo_discarded_overlap():
    import numpy as np

    times = np.arange(120) / 30.0
    baseline = np.arange(15)
    f_pair = ActionEvent("front_straight", MotionEvent(30, 35, 42, "returned"))
    r_pair = ActionEvent("rear_straight", MotionEvent(44, 50, 62, "returned"))
    f_ghost = ActionEvent("front_straight", MotionEvent(47, 50, 53, "returned"))
    f_extra = ActionEvent("front_straight", MotionEvent(80, 84, 88, "returned"))
    diag: dict = {"phaseInstances": [], "comboPairs": [], "unpairedEventIds": []}
    kept = filter_combo_events(
        [f_pair, r_pair, f_ghost, f_extra],
        baseline,
        times,
        "front_straight",
        "rear_straight",
        diag,
    )
    wins = observed_phase_windows(kept, times, [baseline], FeedbackConfig(), diag)
    combo_transition_windows(
        kept, baseline, times, "front_straight", "rear_straight", FeedbackConfig(), diag
    )
    diag["unpairedEventIds"] = combo_unpaired_event_ids(diag, "rear_straight")

    record = shared_action_record(
        ACTION,
        "left",
        {"side": diag},
        {"timingSource": "side", "phases": {}},
        {"side": "own_view"},
    )
    assert record["eventCounts"] == {"side": {"front_straight": 2, "rear_straight": 1}}
    assert record["discardedOverlapEventIds"] == ["front_straight:2"]
    assert record["unpairedEventIds"] == ["front_straight:2"]
    assert [ev["eventId"] for ev in record["eventDetails"]] == [
        "front_straight:1",
        "rear_straight:1",
        "front_straight:2",
    ]
    assert set(wins[("front_straight", "finish")].tolist()).isdisjoint(range(44, 63))
    assert not any(
        inst["segment"] == "front_straight"
        and inst["phase"] in {"motion", "finish"}
        and inst["start"] >= float(times[44])
        and inst["end"] <= float(times[62])
        for inst in record["phaseInstances"]
    )


@pytest.mark.parametrize(
    ("action", "front_seg", "rear_seg"),
    [
        ("step_straight_combo", "front_straight", "rear_straight"),
        ("straight_combo", "front_straight", "rear_straight"),
        ("step_hook_combo", "front_hook", "rear_hook"),
        ("hook_combo", "front_hook", "rear_hook"),
    ],
)
def test_filter_combo_events_strips_nested_ghost_before_pairing_rapid_front(
    action: str, front_seg: str, rear_seg: str
) -> None:
    import numpy as np

    times = np.arange(80) / 30.0
    baseline = np.arange(15)
    front_real = MotionEvent(24, 27, 31, "returned")
    front_ghost = MotionEvent(28, 34, 39, "returned")
    rear_real = MotionEvent(28, 35, 42, "returned")
    diag: dict = {"phaseInstances": [], "comboPairs": [], "unpairedEventIds": []}
    kept = filter_combo_events(
        [
            ActionEvent(front_seg, front_real),
            ActionEvent(front_seg, front_ghost),
            ActionEvent(rear_seg, rear_real),
        ],
        baseline,
        times,
        front_seg,
        rear_seg,
        diag,
    )
    assert [(ev.segment, ev.motion) for ev in kept] == [
        (front_seg, front_real),
        (rear_seg, rear_real),
    ]
    assert diag["discardedOverlapEventIds"] == [f"{front_seg}:2"]
    observed_phase_windows(kept, times, [baseline], FeedbackConfig(), diag)
    combo_transition_windows(kept, baseline, times, front_seg, rear_seg, FeedbackConfig(), diag)
    diag["unpairedEventIds"] = combo_unpaired_event_ids(diag, rear_seg)
    record = shared_action_record(
        action,
        "left",
        {"side": diag},
        {"timingSource": "side", "phases": {}},
        {"side": "own_view"},
    )
    assert record["eventCounts"] == {"side": {front_seg: 1, rear_seg: 1}}
    assert record["discardedOverlapEventIds"] == [f"{front_seg}:2"]
    assert record["unpairedEventIds"] == []
    assert len(diag["comboPairs"]) == 1
    assert diag["comboPairs"][0]["frontEventId"] == f"{front_seg}:1"
    assert diag["comboPairs"][0]["rearEventId"] == f"{rear_seg}:1"


@pytest.mark.parametrize(
    ("action", "front_seg", "rear_seg"),
    [
        ("step_straight_combo", "front_straight", "rear_straight"),
        ("straight_combo", "front_straight", "rear_straight"),
        ("step_hook_combo", "front_hook", "rear_hook"),
        ("hook_combo", "front_hook", "rear_hook"),
    ],
)
@pytest.mark.parametrize("with_nested_ghost", [False, True])
def test_filter_combo_events_preserves_compact_overlapping_one_two(
    action: str, front_seg: str, rear_seg: str, with_nested_ghost: bool
) -> None:
    import numpy as np

    times = np.arange(80) / 30.0
    baseline = np.arange(15)
    front_crisp = MotionEvent(20, 26, 32, "returned")
    rear_crisp = MotionEvent(25, 34, 42, "returned")
    observed = [ActionEvent(front_seg, front_crisp)]
    if with_nested_ghost:
        observed.append(ActionEvent(front_seg, MotionEvent(29, 36, 40, "returned")))
    observed.append(ActionEvent(rear_seg, rear_crisp))

    diag: dict = {"phaseInstances": [], "comboPairs": [], "unpairedEventIds": []}
    kept = filter_combo_events(observed, baseline, times, front_seg, rear_seg, diag)
    assert [(ev.segment, ev.motion) for ev in kept] == [
        (front_seg, front_crisp),
        (rear_seg, rear_crisp),
    ]
    assert diag["discardedOverlapEventIds"] == ([f"{front_seg}:2"] if with_nested_ghost else [])

    observed_phase_windows(kept, times, [baseline], FeedbackConfig(), diag)
    wins = combo_transition_windows(
        kept, baseline, times, front_seg, rear_seg, FeedbackConfig(), diag
    )
    assert len(diag["comboPairs"]) == 1
    assert diag["comboPairs"][0]["frontEventId"] == f"{front_seg}:1"
    assert diag["comboPairs"][0]["rearEventId"] == f"{rear_seg}:1"
    assert set(range(26, 35)) <= set(wins[("combo_transition", "motion")].tolist())
    assert combo_unpaired_event_ids(diag, rear_seg) == []


@pytest.mark.parametrize(
    ("action", "f_span", "r_span"),
    [
        ("straight_combo", (1.00, 1.20, 1.40), (1.12, 1.50, 1.90)),
        ("step_straight_combo", (1.00, 1.20, 1.40), (1.12, 1.50, 1.90)),
        ("hook_combo", (1.00, 1.25, 1.45), (1.08, 1.50, 1.90)),
        ("step_hook_combo", (1.00, 1.25, 1.45), (1.08, 1.50, 1.90)),
    ],
)
def test_evaluate_series_keeps_compact_overlapping_one_two_across_combos(
    action: str, f_span: tuple[float, float, float], r_span: tuple[float, float, float]
) -> None:
    import numpy as np

    fps = 30.0
    times = np.arange(int(4.0 * fps)) / fps
    base = _series(0)["landmarks"][0].copy()
    base[15, 1], base[13, 1] = 0.24, 0.36
    base[16, 1], base[14, 1] = 0.38, 0.48
    frames = np.repeat(base[None], len(times), axis=0)

    def _punch(wr: int, el: int, t0: float, tp: float, t1: float, amp: float) -> None:
        rising = (times >= t0) & (times <= tp)
        falling = (times > tp) & (times <= t1)
        reach = np.zeros_like(times)
        reach[rising] = amp * (times[rising] - t0) / (tp - t0)
        reach[falling] = amp * (t1 - times[falling]) / (t1 - tp)
        frames[:, wr, 0] += reach
        frames[:, el, 0] += reach * 0.90

    _punch(15, 13, *f_span, 0.22)
    _punch(16, 14, *r_span, 0.26)
    res = evaluate_series(
        action, "left", {"side": rule_series(frames, range(len(times)), fps, 1.0)}
    )
    diag = res["diagnostics"]["side"]
    front_seg, rear_seg = action_segments(action)[:2]
    assert [ev["segment"] for ev in diag["eventDetails"]] == [front_seg, rear_seg]
    assert res["sharedActionRecord"]["eventCounts"] == {"side": {front_seg: 1, rear_seg: 1}}
    assert diag["discardedOverlapEventIds"] == []
    assert diag["unpairedEventIds"] == []
    assert len(diag["comboPairs"]) == 1
    pair = diag["comboPairs"][0]
    assert pair["frontStart"] < pair["rearStart"] <= pair["frontPeak"] < pair["rearPeak"]
