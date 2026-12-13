# -*- coding: utf-8 -*-
"""上步前后手直拳组合（D-24、D-25）：侧面逐次切分、标定后的检查清单、练习次数与考试逐次评分。

合成序列是一个侧面左式考生（面向 +x）：起始护位 → 前手直拳 → 后手直拳 → 护位，按参数重复若干次。
"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation.matching import engine
from core.evaluation.phase_alignment import project_windows
from core.evaluation.phases import phase_windows
from core.evaluation.practice import evaluate_series
from core.evaluation.motion_events import MotionEvent
from core.evaluation.punch_events import reach_events, settled_returns
from core.evaluation.punch_phases import punch_detail_windows
from core.evaluation.action_timing import NEEDS_SIDE, shared_timeline
from core.evaluation.rule_checks import judge_views, rule_series, view_outcomes
from core.evaluation.rules.guard_rules import measure_guard_back, measure_guard_jaw
from core.evaluation.rules.punch_rules import (
    measure_punch_predrop,
    measure_punch_prepull,
    measure_punch_recover,
)
from core.evaluation.rules.sanda_v5 import (
    ACTIONS,
    FeedbackConfig,
    action_segments,
    build_checks,
    rule_profile,
)
from core.evaluation.rules.spec import RuleContext
from core.evaluation.rules.straight_rules import measure_punch_preelbow
from core.evaluation.scoring import exam_pool
from core.evaluation.step_reps import EXPECTED_REPETITIONS, step_combo_windows
from core.reporting import build_report_model, render_html_report

FPS = 30.0
ACTION = "step_straight_combo"
# 左式：前手是左手（15），后手是右手（16）。
FRONT_WRIST, REAR_WRIST = 15, 16


def _base_pose() -> np.ndarray:
    pose = np.zeros((33, 4), np.float32)
    pose[:, :2] = (0.5, 0.5)
    pose[:, 3] = 1.0
    pose[0, :2] = (0.56, 0.2)  # 鼻子在髋前方：面向 +x
    pose[[11, 12], :2] = (0.5, 0.3)
    pose[[13, 14], :2] = (0.53, 0.42)
    pose[[15, 16], :2] = (0.55, 0.3)
    pose[[23, 24], :2] = (0.5, 0.6)
    pose[[25, 26], :2] = (0.5, 0.75)
    pose[[27, 28], :2] = (0.5, 0.9)
    return pose


def _series(reps: int, *, seconds: float = 6.0) -> dict:
    """``reps`` 次组合：每次前手直拳 0.3 s，紧接后手直拳 0.3 s，两次之间回护位 1.2 s。"""
    times = np.arange(int(seconds * FPS)) / FPS
    punches = []
    for k in range(reps):
        t0 = 1.5 + 2.0 * k
        punches += [(FRONT_WRIST, t0, t0 + 0.3), (REAR_WRIST, t0 + 0.4, t0 + 0.7)]
    frames = np.repeat(_base_pose()[None], len(times), axis=0)
    for wrist, t0, t1 in punches:
        inside = (times >= t0) & (times <= t1)
        reach = 0.2 * (1 - np.abs(2 * (times[inside] - t0) / (t1 - t0) - 1))
        frames[inside, wrist, 0] += reach
        frames[inside, wrist - 2, 0] += reach / 2
    return rule_series(frames, range(len(times)), FPS, 1.0)


def test_two_reps_are_split_with_both_punches() -> None:
    diagnostics: dict = {}
    windows = step_combo_windows(_series(2), "left", FeedbackConfig(), diagnostics)
    assert diagnostics["reason"] == "已检测到完整动作"
    assert [r["index"] for r in diagnostics["repetitions"]] == [1, 2]
    for rep, t0 in zip(diagnostics["repetitions"], (1.5, 3.5)):
        assert rep["frontPeak"] == pytest.approx(t0 + 0.15, abs=0.05)
        assert rep["rearPeak"] == pytest.approx(t0 + 0.55, abs=0.05)
        assert rep["start"] < rep["frontPeak"] < rep["rearPeak"] < rep["end"]
    for key in (
        ("front_straight", "finish"),
        ("front_straight", "motion"),
        ("rear_straight", "finish"),
        ("rear_straight", "motion"),
        ("stance", "start"),
        ("stance", "end"),
    ):
        assert key in windows


@pytest.mark.parametrize("lost_return", [False, True])
def test_completed_front_punch_survives_a_long_pause_without_bridging_missing_points(
    lost_return,
) -> None:
    series = _series(1)
    times = np.asarray(series["times"])
    lm = series["landmarks"].copy()
    lm[:, [FRONT_WRIST, 13], 0] = _base_pose()[[FRONT_WRIST, 13], 0]
    moving = (times >= 0.7) & (times <= 1.0)
    lm[moving, FRONT_WRIST, 0] += 0.2 * (1 - np.abs(2 * (times[moving] - 0.7) / 0.3 - 1))
    if lost_return:
        lm[(times >= 0.9) & (times <= 1.3), FRONT_WRIST, 3] = 0
    diagnostics = {}

    windows = step_combo_windows(
        rule_series(lm, series["frames"], FPS, 1.0),
        "left",
        FeedbackConfig(),
        diagnostics,
    )

    rep = diagnostics["repetitions"][0]
    assert rep["frontPeak"] == (None if lost_return else pytest.approx(0.85, abs=0.02))
    assert (("front_straight", "finish") in windows) is not lost_return
    if not lost_return:
        assert times[windows[("front_straight", "motion")][-1]] <= 1.0


@pytest.mark.parametrize("reps", [1, 3])
def test_wrong_rep_count_is_judged_on_what_was_found(reps: int) -> None:
    diagnostics: dict = {}
    windows = step_combo_windows(_series(reps, seconds=8.0), "left", FeedbackConfig(), diagnostics)
    assert len(diagnostics["repetitions"]) == reps
    assert (
        diagnostics["reason"]
        == f"检测到 {reps} 次动作（应为 {EXPECTED_REPETITIONS} 次），按检测到的次数判定"
    )
    assert ("rear_straight", "finish") in windows


def test_no_rear_punch_is_reported() -> None:
    diagnostics: dict = {}
    step_combo_windows(_series(0), "left", FeedbackConfig(), diagnostics)
    assert diagnostics["reason"] == "未检测到后手直拳"
    assert diagnostics["repetitions"] == []


def test_downward_release_is_not_an_extra_punch() -> None:
    series = _series(1)
    times = np.asarray(series["times"])
    lm = series["landmarks"].copy()
    released = (times >= 4.0) & (times < 4.3)
    lm[released, REAR_WRIST, 0] += 0.12
    lm[released, REAR_WRIST, 1] += 0.18
    diagnostics = {}

    step_combo_windows(
        rule_series(lm, series["frames"], FPS, 1.0),
        "left",
        FeedbackConfig(),
        diagnostics,
    )

    assert len(diagnostics["repetitions"]) == 1


def test_stable_withdrawal_ends_before_exit_without_faking_a_held_return() -> None:
    reach = np.array([0, 0.4, 0.9, 0.5, 0.5, np.nan, 0.2, 0.2, 0.2, 0])
    stable = [np.arange(3, 5), np.arange(5, 7), np.arange(6, 9)]
    events = [MotionEvent(1, 2, 9, "returned"), MotionEvent(1, 2, 9, "held")]
    times, cfg = np.arange(len(reach)) / FPS, FeedbackConfig()

    result = settled_returns(events, reach, times, stable, cfg, rise=0.3)

    assert result[0] == MotionEvent(1, 2, 6, "returned")
    assert result[1] == events[1]
    assert settled_returns(events, reach, times, stable[:2], cfg, rise=0.3) == events
    assert (
        settled_returns(events, reach, times, stable, FeedbackConfig(min_valid=8), rise=0.3)
        == events
    )
    assert settled_returns(events, reach, times / 10, stable, cfg, rise=0.3) == events
    reach[8] = 0.5
    assert settled_returns(events, reach, times, [np.arange(6, 8)], cfg, rise=0.3) == events


@pytest.mark.parametrize("last_frame_jitter", [0.0, 0.001])
def test_held_punch_keeps_quality_window_without_claiming_recovery(
    last_frame_jitter,
) -> None:
    series = _series(1)
    times = np.asarray(series["times"])
    lm = series["landmarks"].copy()
    lm[times >= 2.05, REAR_WRIST, 0] = 0.75
    lm[-1, REAR_WRIST, 0] += last_frame_jitter
    diagnostics = {}
    held = rule_series(lm, series["frames"], FPS, 1.0)

    windows = step_combo_windows(held, "left", FeedbackConfig(), diagnostics)

    assert diagnostics["repetitions"][0]["ending"] == "held"
    assert ("rear_straight", "finish") in windows
    assert ("rear_straight", "recovered") not in windows
    result = evaluate_series(ACTION, "left", {"front": held, "side": held})
    model = build_report_model({"action": ACTION, "stance": "left", "result": result})
    assert "尚未观察到收回" in model.headline.subtitle


def test_missing_points_cannot_bridge_into_a_held_punch() -> None:
    times = np.arange(30) / FPS
    reach = np.zeros(30)
    reach[5:10] = 0.5
    reach[10:25] = np.nan
    reach[25:] = 0.5

    found = reach_events(
        reach, np.zeros(30), times, np.arange(3), FeedbackConfig(), rise=0.3, fall=0.12
    )

    assert found == []


def test_guard_back_tracks_elbow_relative_to_body_and_preserves_missing_points() -> None:
    baseline = np.repeat(_base_pose()[None], 6, axis=0)
    lm = baseline.copy()
    # 上步让全身平移，不能当成拉手；只有后三张肘相对肩后移。
    lm[:, :, 0] += 0.1
    lm[3:, 14, 0] -= 0.1
    mask = np.ones(lm.shape[:2], bool)
    context = RuleContext(view="side", action=ACTION, stance="left", params=FeedbackConfig())

    bad, valid, _ = measure_guard_back("rear", lm, mask, baseline, mask, context)

    assert bad.tolist() == [False] * 3 + [True] * 3
    assert valid.all()
    missing = mask.copy()
    missing[:, 14] = False
    assert not measure_guard_back("rear", lm, missing, baseline, mask, context)[1].any()
    # 前手正常收回至肩前，不按收回路程报错；继续拉到肩后才提示。
    lm[3:, 13, 0] -= 0.1
    bad, valid, _ = measure_guard_back("front", lm, mask, baseline, mask, context)
    assert bad.tolist() == [False] * 3 + [True] * 3
    assert valid.all()


def test_isolated_wrist_jumps_are_not_counted_as_repetitions() -> None:
    still = _series(0)
    landmarks = still["landmarks"].copy()
    landmarks[[60, 120], REAR_WRIST, 0] += 0.2
    series = rule_series(landmarks, still["frames"], FPS, 1.0)
    diagnostics: dict = {}

    windows = step_combo_windows(series, "left", FeedbackConfig(), diagnostics)

    assert diagnostics["repetitions"] == []
    assert ("rear_straight", "finish") not in windows


def test_front_view_shares_side_timing_and_needs_side() -> None:
    side = _series(2)
    front = rule_series(
        np.repeat(_base_pose()[None], len(side["times"]), axis=0),
        side["frames"],
        FPS,
        1.0,
    )
    judged = judge_views({"front": front, "side": side}, ACTION, "left", FeedbackConfig())
    assert judged["front"][1]["phaseSource"] == "side_synchronized_timing"
    assert len(judged["front"][1]["repetitions"]) == 2
    alone = judge_views({"front": front}, ACTION, "left", FeedbackConfig())
    assert alone["front"][1]["reason"] == NEEDS_SIDE


def test_project_windows_maps_runs_by_time() -> None:
    source = np.arange(10) / 10.0
    target = np.arange(20) / 20.0
    projected = project_windows({("a", "b"): np.array([2, 3, 4])}, source, target)
    assert projected[("a", "b")].tolist() == [4, 5, 6, 7, 8]
    assert project_windows({("a", "b"): np.array([9])}, source, target[:5]) == {}


def test_all_combo_checks_run_directly_across_models() -> None:
    checks = build_checks(ACTION, "left")
    assert len(checks) == 62
    assert all("availability" not in c and "blockedReason" not in c for c in checks)
    assert not {"stance_head", "vertical_fist"} & {c["code"] for c in checks}
    guards = [
        c
        for c in checks
        if c["segment"] != "stance" and c["code"] in {"guard_shoulder", "guard_elbow"}
    ]
    assert all(c["primaryView"] == ("side" if c["role"] == "rear" else "front") for c in guards)
    assert {c["primaryView"] for c in checks if c["code"] == "shoulder_level"} == {"side"}
    for model in ("lite", "full", "heavy"):
        assert build_checks(ACTION, "left", pose_variant=model) == checks
    assert [c for c in checks if c["segment"] != "step_footwork"] == build_checks(
        "straight_combo", "left"
    )
    assert len([c for c in checks if c["segment"] == "step_footwork"]) == 4
    assert action_segments(ACTION) == (*action_segments("straight_combo"), "step_footwork")
    assert ACTIONS[ACTION] == "上步前后手直拳组合"


def test_paired_torso_requires_synchronized_evidence() -> None:
    views = {}
    for view, width in (("front", 0.2), ("side", 0.05)):
        series = _series(0)
        lm = series["landmarks"].copy()
        lm[:, 11, 0], lm[:, 12, 0] = 0.5 - width / 2, 0.5 + width / 2
        views[view] = rule_series(lm, series["frames"], FPS, 1.0)

    def torso_check(result):
        return next(c for c in result["checks"] if c["id"] == "stance:start::stance_torso")

    full = torso_check(evaluate_series(ACTION, "left", views))
    assert full["status"] == "candidate"
    judged = judge_views(views, ACTION, "left", FeedbackConfig())
    assert next(c for c in judged["front"][0] if c.code == "stance_torso").state == "violation"

    targets = {
        view: {
            "name": view,
            "view": view,
            "action": ACTION,
            "series": series,
            "start": 0,
            "end": len(series["times"]) - 1,
        }
        for view, series in views.items()
    }
    exam_reports = exam_pool.rule_reports([targets["front"]], [targets["side"]], FeedbackConfig())
    torso_reports = [
        c for report in exam_reports for c in report["checks"] if c.code == "stance_torso"
    ]
    assert torso_reports
    assert all(c.state == "violation" and "试用" not in c.detail for c in torso_reports)

    heavy = torso_check(
        evaluate_series(ACTION, "left", views, FeedbackConfig(pose_variant="heavy"))
    )
    assert heavy["status"] == "candidate"

    views["side"]["landmarks"][:, [11, 12], 0] = (0.4, 0.6)
    assert torso_check(evaluate_series(ACTION, "left", views))["status"] == "not_observed"
    views["side"]["times"] = [time + 0.001 for time in views["side"]["times"]]
    assert torso_check(evaluate_series(ACTION, "left", views))["status"] == "unable"

    views["side"]["times"] = views["front"]["times"]
    views["side"]["valid_mask"][:, 11] = False
    assert torso_check(evaluate_series(ACTION, "left", views))["status"] == "unable"
    assert (
        torso_check(evaluate_series(ACTION, "left", {"front": views["front"]}))["status"]
        == "unable"
    )


def test_prepull_uses_original_guard_and_excludes_recovery() -> None:
    series = _series(1)
    times = np.asarray(series["times"])
    lm = series["landmarks"].copy()
    lm[(times >= 1.6) & (times <= 1.9), REAR_WRIST, 0] -= 0.1
    # 教师允许从下方绕回，不能放进预摆或收回后的检查窗口。
    lm[(times >= 2.1) & (times < 2.2), REAR_WRIST, 1] += 0.1
    series = rule_series(lm, series["frames"], FPS, 1.0)
    cfg = FeedbackConfig()

    windows = step_combo_windows(series, "left", cfg, {})
    outcomes = view_outcomes(
        "side", series, windows, rule_profile(ACTION, "left", cfg), ACTION, "left", cfg
    )

    assert times[windows[("stance", "start")][-1]] < 1.0
    assert outcomes["rear_straight:prepare:rear:punch_prepull"].state == "violation"
    recovered = windows[("rear_straight", "recovered")]
    assert times[recovered[0]] >= 2.2


@pytest.mark.parametrize(
    "code,joint,axis,wrong,normal",
    [
        ("punch_predrop", 16, 1, 0.40, 0.30),
        ("punch_prepull", 16, 0, 0.40, 0.75),
        ("punch_preelbow", 14, 1, 0.28, 0.42),
        ("punch_recover", 16, 1, 0.70, 0.45),
        ("guard_jaw", 16, 1, 0.70, 0.45),
    ],
)
def test_straight_measurements_keep_validity_and_direction(
    code, joint, axis, wrong, normal
) -> None:
    baseline = np.repeat(_base_pose()[None], 6, axis=0)
    lm = baseline.copy()
    lm[:3, joint, axis] = wrong
    lm[3:, joint, axis] = normal
    mask = np.ones(lm.shape[:2], bool)
    context = RuleContext(view="side", action=ACTION, stance="left", params=FeedbackConfig())

    dispatch = {
        "punch_predrop": lambda r, pts, m, b, bm, c: measure_punch_predrop(r, pts, m, b, bm, c),
        "punch_prepull": lambda r, pts, m, b, bm, c: measure_punch_prepull(r, pts, m, b, bm, c),
        "punch_preelbow": lambda r, pts, m, _b, _bm, c: measure_punch_preelbow(r, pts, m, c),
        "punch_recover": lambda r, pts, m, _b, _bm, c: measure_punch_recover(r, pts, m, c),
        "guard_jaw": lambda r, pts, m, _b, _bm, c: measure_guard_jaw(r, pts, m, c),
    }
    measure_fn = dispatch[code]
    bad, valid, _ = measure_fn("rear", lm, mask, baseline, mask, context)

    assert bad.tolist() == [True] * 3 + [False] * 3
    assert valid.all()
    mask[:, joint] = False
    _, valid, _ = measure_fn("rear", lm, mask, baseline, np.ones_like(mask), context)
    assert not valid.any()


def test_legacy_pending_check_falls_back_to_unable_with_recorded_reason() -> None:
    check = next(c for c in build_checks(ACTION, "left") if c["code"] == "punch_predrop")
    check.update(
        status="pending_rule",
        reason="教师已确认，旧记录尚未开启",
        availability={"state": "validation_pending", "label": "待样本验证"},
    )
    record = {"action": ACTION, "stance": "left", "result": {"checks": [check]}}

    model = build_report_model(record)

    assert model.counts.verify_conservation()
    assert model.unable_checks[0].status == "unable"
    assert "教师已确认" in model.unable_checks[0].reason
    assert any(check["id"] in {c.id for c in stage.checks} for stage in model.phases)
    assert "未自动检查" not in render_html_report(record)


def test_practice_reports_repetition_count() -> None:
    side = _series(1, seconds=5.0)
    front = rule_series(
        np.repeat(_base_pose()[None], len(side["times"]), axis=0),
        side["frames"],
        FPS,
        1.0,
    )
    result = evaluate_series(ACTION, "left", {"front": front, "side": side})
    assert result["repetitions"]["expected"] == 2 and result["repetitions"]["detected"] == 1
    assert "检测到 1 次动作，应做 2 次" in result["summary"]
    elbow = next(c for c in result["checks"] if c["code"] == "guard_elbow")
    assert elbow["parameterOverrides"]["elbow_raise"] == pytest.approx(-0.18)
    assert "repetitions" not in evaluate_series(
        "straight_combo", "left", {"front": front, "side": side}
    )


def test_practice_count_warning_reaches_report_banner() -> None:
    side = _series(1, seconds=5.0)
    front = rule_series(
        np.repeat(_base_pose()[None], len(side["times"]), axis=0),
        side["frames"],
        FPS,
        1.0,
    )
    result = evaluate_series(ACTION, "left", {"front": front, "side": side})
    record = {"action": ACTION, "stance": "left", "result": result}
    warning = "检测到 1 次动作，应做 2 次"

    model = build_report_model(record)

    assert warning in model.headline.subtitle
    assert warning in render_html_report(record)


def test_adjacent_repetitions_cannot_reuse_the_same_match(monkeypatch) -> None:
    query = np.random.default_rng(49).normal(size=(10, 22, 2)).astype(np.float32)
    features = np.full((100, 22, 2), 20.0, np.float32)
    features[30:40] = query
    template = SimpleNamespace(
        path=Path("step.npz"),
        features=query,
        layout="pose33_v3",
    )
    monkeypatch.setattr(
        engine,
        "template_features",
        lambda *args, **kwargs: (features, FPS, None, "heavy", 1),
    )
    windows = exam_pool.rep_windows([(1.0, 1.3), (1.4, 1.7)], FPS)

    first, second = engine.match_video_windows(
        [template.path],
        "synthetic.mp4",
        windows,
        load=lambda path: template,
    )[0]

    assert first.end_frame < second.start_frame
    assert first.score > second.score


def test_match_video_windows_matches_each_range_with_whole_video_frames(
    monkeypatch,
) -> None:
    seq = np.zeros((100, 3), np.float32)
    seen = []
    monkeypatch.setattr(engine, "template_features", lambda *a, **k: (seq, 30.0, None, "heavy", 1))

    def match(window, templates, **_kw):
        seen.append(len(window))
        return [
            engine.TemplateMatch(
                template=SimpleNamespace(path=Path(f"t{i}.npz")),
                start_frame=1,
                end_frame=5,
                cost=1.0,
                avg_cost=0.1,
                score=0.5 + i / 10,
            )
            for i in range(len(templates))
        ]

    monkeypatch.setattr(engine, "match_templates", match)
    out = engine.match_video_windows(
        ["a", "b"],
        "v.mp4",
        [(10, 40), (60, 200), (120, 130)],
        load=lambda p: SimpleNamespace(layout="pose33_v3", path=p),
    )
    assert seen == [31, 40]  # 第二个范围截到视频末尾，第三个超出视频被跳过
    assert len(out) == 2 and [len(per) for per in out] == [2, 2]
    assert [(r.start_frame, r.end_frame) for r in out[0]] == [(11, 15), (61, 65)]
    assert [r.score for r in out[1]] == [0.6, 0.6]


def _result(score: float, start: int, end: int) -> SimpleNamespace:
    return SimpleNamespace(score=score, start_frame=start, end_frame=end)


@pytest.fixture
def pool(monkeypatch, tmp_path):
    def no_rules():
        raise ValueError("规则配置不参与本组用例")

    monkeypatch.setattr(exam_pool, "load_feedback_config", no_rules)
    calls: dict = {"windows": [], "plain": []}

    def compare(templates, video, **_kw):
        calls["plain"].append([Path(t).stem for t in templates])
        return [_result(0.4, 0, 30) for _ in templates]

    def compare_windows(templates, video, windows, **_kw):
        calls["windows"].append((Path(video).name, list(windows)))
        return [
            [_result(0.6 + 0.2 * i, a + 1, b - 1) for i, (a, b) in enumerate(windows)]
            for _ in templates
        ]

    def raw_series(video, **_kw):
        return SimpleNamespace(meta={"fps": FPS})

    tpls = [tmp_path / "上步前后手直拳组合.npz", tmp_path / "直拳.npz"]
    return SimpleNamespace(
        calls=calls,
        compare=compare,
        compare_windows=compare_windows,
        raw_series=raw_series,
        tpls=tpls,
    )


def test_exam_scores_each_rep_and_averages(monkeypatch, pool) -> None:
    monkeypatch.setattr(exam_pool, "action_side_repetitions", lambda *_a: [(1.0, 2.0), (3.0, 4.0)])
    res = exam_pool.score_exam_pools(
        pool.tpls,
        pool.tpls,
        Path("f.mp4"),
        Path("s.mp4"),
        compare=pool.compare,
        raw_series=pool.raw_series,
        stop_evt=Event(),
        compare_windows=pool.compare_windows,
    )
    assert pool.calls["windows"] == [
        ("f.mp4", [(15, 74), (75, 135)]),
        ("s.mp4", [(15, 74), (75, 135)]),
    ]
    assert pool.calls["plain"] == [["直拳"], ["直拳"]]
    step = [d for d in res.action_scores if d["name"] == "上步前后手直拳组合"]
    assert len(step) == 2
    for detail in step:
        assert detail["score"] == pytest.approx(0.7)
        assert [r["score"] for r in detail["repetitions"]] == pytest.approx([0.6, 0.8])
        assert (detail["start"], detail["end"]) == (16, 134)
        assert "repetition_note" not in detail
    assert res.front_score == pytest.approx((0.7 + 0.4) / 2)


def test_exam_notes_incomplete_reps_and_missing_window_compare(monkeypatch, pool) -> None:
    monkeypatch.setattr(exam_pool, "action_side_repetitions", lambda *_a: [(1.0, 2.0)])
    res = exam_pool.score_exam_pools(
        pool.tpls[:1],
        [],
        Path("f.mp4"),
        Path("s.mp4"),
        compare=pool.compare,
        raw_series=pool.raw_series,
        stop_evt=Event(),
        compare_windows=pool.compare_windows,
    )
    assert res.action_scores[0]["score"] == pytest.approx(0.6)
    assert res.action_scores[0]["repetition_note"].startswith("检测到 1 次动作")

    monkeypatch.setattr(exam_pool, "action_side_repetitions", lambda *_a: [])
    res = exam_pool.score_exam_pools(
        pool.tpls[:1],
        [],
        Path("f.mp4"),
        Path("s.mp4"),
        compare=pool.compare,
        raw_series=pool.raw_series,
        stop_evt=Event(),
        compare_windows=pool.compare_windows,
    )
    assert res.action_scores[0]["score"] == pytest.approx(0.4)
    assert res.action_scores[0]["repetition_note"] == "未切出动作次数，按整段匹配一次"

    res = exam_pool.score_exam_pools(
        pool.tpls[:1],
        [],
        Path("f.mp4"),
        Path("s.mp4"),
        compare=pool.compare,
        raw_series=pool.raw_series,
        stop_evt=Event(),
    )
    assert res.action_scores[0]["repetition_note"] == "未接入逐次比对，按整段匹配一次"


def test_exam_rule_target_is_whole_clip_for_step_combo(monkeypatch) -> None:
    calls = []

    def fake_slice(series, **kw):
        calls.append(kw)
        return np.zeros((1, 33, 4)), {
            "start_frame": kw.get("start_frame", 0),
            "end_frame": kw.get("end_frame", 99),
        }

    monkeypatch.setattr(exam_pool, "slice_pose_raw_series", fake_slice)
    monkeypatch.setattr(exam_pool, "series_from_raw", lambda lm, meta: {})
    series = SimpleNamespace(meta={"fps": FPS})
    detail = {"name": "x", "start": 200, "end": 260}
    whole = exam_pool.rule_target(series, detail, ACTION, "front")
    windowed = exam_pool.rule_target(series, detail, "straight_combo", "front")
    assert calls == [
        {},
        {"start_frame": 170, "end_frame": 290},
    ]  # 上步组合取整段；其它动作按匹配窗口放宽 1 s
    assert (whole["start"], whole["end"]) == (0, 99) and (
        windowed["start"],
        windowed["end"],
    ) == (
        170,
        290,
    )


@pytest.mark.parametrize("front_state", ["missing", "hidden"])
def test_side_punch_check_survives_an_unusable_front_view(front_state):
    side, front = _series(2), _series(2)
    views = {"side": side}
    if front_state == "hidden":
        front["valid_mask"][:] = False
        views["front"] = front
    result = evaluate_series(ACTION, "left", views)
    checks = {check["id"]: check for check in result["checks"]}
    check = checks["rear_straight:finish:rear:shoulder_level"]
    assert check["status"] == "not_observed"
    assert {m["view"] for m in check["measurements"]} == {"side"}
    assert all(ref.startswith("side:") for ref in check["evidence"])
    assert checks["rear_straight:motion:front:guard_shoulder"]["status"] == "unable"
    assert checks["stance:start::stance_torso"]["status"] == "unable"


def test_multi_rep_per_instance_and_runtime_override_metadata():
    """验证两次动作 per_instance 逐次元数据（step_follow_missing）与直白结论。"""
    views = {"front": _series(2), "side": _series(2)}
    result = evaluate_series(ACTION, "left", views)
    checks = {c["id"]: c for c in result["checks"]}

    gap = checks["step_footwork:motion:rear:step_follow_missing"]
    assert gap["measurements"][0]["verdictMode"] == "per_instance"
    assert len(gap["measurements"][0]["instances"]) == 2
    assert [it["repetition"] for it in gap["measurements"][0]["instances"]] == [1, 2]
    assert gap["measurements"][0]["values"][0]["targetText"] == "≥ 0.25 倍上身长"
    assert "本项按" not in gap["reason"]

    ext = checks["rear_straight:finish:rear:punch_extension"]
    assert len(ext["measurements"][0]["instances"]) == 2
    assert ext["measurements"][0]["values"][0]["name"] == "出拳手肘夹角"
    assert ext["measurements"][0]["values"][0]["targetText"] == "≥ 168°"
    assert "本项按" not in ext["reason"]


def _add_punch(
    frames: np.ndarray, times: np.ndarray, wrist: int, t0: float, dur: float, amp: float
) -> None:
    span = (times >= t0) & (times <= t0 + dur)
    reach = amp * (1 - np.abs(2 * (times[span] - t0) / dur - 1))
    frames[span, wrist, 0] += reach
    frames[span, wrist - 2, 0] += reach / 2


def _combo_with_nested_front_ghost(*, tight_gap: bool = False) -> dict:
    """构造 1 次前后手组合，并在后手峰值区间内注入 5 帧伪造嵌套前手漂移事件。"""
    times = np.arange(int(5.0 * FPS)) / FPS
    frames = np.repeat(_base_pose()[None], len(times), axis=0)
    _add_punch(frames, times, FRONT_WRIST, 1.50, 0.30, 0.20)
    frames[(times >= 1.50) & (times <= 1.80), 13, 1] = 0.30
    r_start = 1.74 if tight_gap else 1.90
    _add_punch(frames, times, REAR_WRIST, r_start, 0.50, 0.25)
    ghost = (times >= r_start + 0.16) & (times <= r_start + 0.30)
    frames[ghost, FRONT_WRIST, 0] += 0.22
    frames[ghost, 14, 1] = 0.15
    return rule_series(frames, range(len(times)), FPS, 1.0)


def _combo_windows(series: dict, action: str, diag: dict | None = None) -> dict:
    cfg = FeedbackConfig()
    out = {} if diag is None else diag
    if action.startswith("step_"):
        return step_combo_windows(series, "left", cfg, out, action=action)
    return phase_windows(series, action, "left", cfg, out, view="side")


@pytest.mark.parametrize(
    "action", ["step_straight_combo", "straight_combo", "step_hook_combo", "hook_combo"]
)
def test_combo_discards_nested_front_ghost_while_keeping_disjoint_unpaired(action: str) -> None:
    front_seg, rear_seg = action_segments(action)[:2]
    series = _combo_with_nested_front_ghost()
    res = evaluate_series(action, "left", {"side": series})
    diag = res["diagnostics"]["side"]
    assert [e["segment"] for e in diag["eventDetails"]] == [front_seg, rear_seg]
    assert set(diag["discardedOverlapEventIds"]) <= {f"{front_seg}:2"}
    assert diag["unpairedEventIds"] == []
    phases = [p for p in diag["phaseInstances"] if p["segment"] == front_seg]
    core = [p for p in phases if p["phase"] in {"motion", "finish"}]
    assert core and all(inst["end"] <= 1.85 for inst in core)
    checks = {c["id"]: c for c in res["checks"]}
    assert checks[f"{front_seg}:motion:rear:guard_elbow"]["status"] == "not_observed"
    front_checks = [c for c in checks.values() if c["segment"] == front_seg]
    assert all(d["timeSeconds"] <= 1.85 for c in front_checks for d in c.get("evidenceDetails", []))

    extra_lm = series["landmarks"].copy()
    _add_punch(extra_lm, np.asarray(series["times"]), FRONT_WRIST, 3.20, 0.30, 0.20)
    extra_diag: dict = {}
    _combo_windows(rule_series(extra_lm, series["frames"], FPS, 1.0), action, extra_diag)
    eid = f"{front_seg}:2"
    assert extra_diag["unpairedEventIds"] == [eid]
    assert any(p["eventId"] == eid and p["phase"] == "finish" for p in extra_diag["phaseInstances"])


@pytest.mark.parametrize(
    "action", ["step_straight_combo", "straight_combo", "step_hook_combo", "hook_combo"]
)
def test_rear_prepare_truncated_by_paired_front_and_omitted_when_tight(action: str) -> None:
    front_seg, rear_seg = action_segments(action)[:2]
    gap_wins = _combo_windows(_series(1), action)
    assert int(gap_wins[(rear_seg, "prepare")][0]) > int(gap_wins[(front_seg, "motion")][-1])
    assert int(gap_wins[(rear_seg, "prepare")][-1]) < int(gap_wins[(rear_seg, "motion")][0])

    ghost_tight = _combo_with_nested_front_ghost(tight_gap=True)
    tight = evaluate_series(action, "left", {"side": ghost_tight})
    tight_insts = tight["diagnostics"]["side"]["phaseInstances"]
    assert not any(p["segment"] == rear_seg and p["phase"] == "prepare" for p in tight_insts)
    pre = {c["id"]: c for c in tight["checks"]}[f"{rear_seg}:prepare:rear:punch_predrop"]
    assert pre["status"] == "unable"
    if action == "step_straight_combo":
        ev, t = [MotionEvent(20, 24, 28, "returned")], np.arange(40) / FPS
        solo = punch_detail_windows(t, ev, [], segment="rear_straight", phase_instances=[])
        assert int(solo[("rear_straight", "prepare")][0]) == 8


@pytest.mark.parametrize("action", ["step_straight_combo", "step_hook_combo"])
def test_step_footwork_disjoint_from_stance_and_guards_pre_punch_pause(action: str) -> None:
    cfg = FeedbackConfig()
    base_wins = step_combo_windows(_series(2), "left", cfg, {}, action=action)
    fw = set(base_wins[("step_footwork", "motion")].tolist())
    assert fw.isdisjoint(base_wins[("stance", "start")].tolist())
    assert fw.isdisjoint(base_wins[("stance", "end")].tolist())

    times = np.arange(int(5.0 * FPS)) / FPS
    lm = np.repeat(_base_pose()[None], len(times), axis=0)
    lm[:, [27, 29, 31], 0], lm[:, [28, 30, 32], 0] = 0.56, 0.44
    shift = np.clip((times - 0.90) / 0.20, 0.0, 1.0) * 0.09
    lm[:, [27, 29, 31], 0] += shift[:, None]
    lm[:, [28, 30, 32], 0] += (shift * 0.9)[:, None]
    _add_punch(lm, times, FRONT_WRIST, 1.50, 0.30, 0.22)
    _add_punch(lm, times, REAR_WRIST, 1.90, 0.30, 0.22)
    side = rule_series(lm, range(len(times)), FPS, 1.0)
    front = rule_series(lm.copy(), range(len(times)), FPS, 1.0)
    wins, diags, _, _ = shared_timeline({"front": front, "side": side}, action, "left", cfg)
    assert diags["side"]["stanceStartBefore"] < 1.10
    assert all(times[wins[v][("stance", "start")][-1]] < 1.10 for v in ("front", "side"))
    step_set = set(wins["side"][("step_footwork", "motion")].tolist())
    assert step_set.isdisjoint(wins["side"][("stance", "start")].tolist())
    assert step_set.isdisjoint(wins["side"][("stance", "end")].tolist())
    assert times[wins["side"][("step_footwork", "motion")][0]] <= 0.95
