"""公开评估结果的证据来源须完整进入 HTML 和结果页共用的选图能力。"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation.rules.engine import evaluate_rules
from core.evaluation import evaluate_series
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleProfile, RuleSpec
from core.reporting import (
    build_report_model,
    evidence_caption,
    format_report,
    group_action_issues,
    render_html_report,
    select_evidence,
)
from tests.test_feedback_html_export import make_html_test_record
from tests.test_step_straight_combo import _series


def _record_with_evidence(*, grouped=False, paired=False):
    record = make_html_test_record(action="step_straight_combo" if grouped else "rear_straight")
    original = record["result"]["checks"][0]
    original.update(
        id="rear_straight:motion:front:guard_elbow",
        segment="rear_straight",
        code="guard_elbow",
        phase="motion",
        phaseLabel="动作过程",
        evidence=["front:10", "front:11", "front:12", "side:10", "side:11", "side:12"],
        measurements=[
            {
                "view": view,
                "issueObserved": observed,
                "violationRatio": float(observed),
                "validFrames": 30,
                "totalFrames": 30,
                "validRatio": 1.0,
                "values": [],
            }
            for view, observed in (("front", False), ("side", True))
        ],
        fusion={
            "baseWeights": {"front": 0.2, "side": 0.8},
            "effectiveWeights": {},
            "method": "weighted_support",
            "support": 0.8,
        },
    )
    checks = [original]
    if grouped:
        finish = deepcopy(original)
        finish.update(
            id="rear_straight:finish:front:guard_elbow",
            phase="finish",
            phaseLabel="动作结束瞬间",
            evidence=[f"{v}:{f}" for v in ("front", "side") for f in (20, 21, 22)],
        )
        checks.append(finish)
    for check in checks:
        check["evidenceDetails"] = [
            {
                "ref": ref,
                "checkId": check["id"],
                "phaseLabel": check["phaseLabel"],
                "view": ref.partition(":")[0],
                "highlightJoints": [11, 13, 15],
                "purpose": "reference"
                if paired and ref.startswith("front:")
                else "violation"
                if ref.startswith("side:")
                else "observation",
                "weight": 0.8 if ref.startswith("side:") else 0.2,
            }
            for ref in check["evidence"]
        ]
    record["result"]["checks"] = checks
    record["result"]["evidence"] = [
        {
            "id": ref,
            "view": ref.partition(":")[0],
            "frame": int(ref.partition(":")[2]),
            "timeSeconds": int(ref.partition(":")[2]) / 30,
        }
        for check in checks
        for ref in check["evidence"]
    ]
    return record


def _render_requests(monkeypatch, record, **kwargs):
    requested = []

    def capture(path, frame, **options):
        requested.append((path.stem, frame, options.get("highlight_joints")))
        return np.zeros((12, 12, 3), np.uint8)

    monkeypatch.setattr(
        "core.reporting.html.renderer.resolve_record_video_path",
        lambda root, record_id, view, videos: Path(view + ".mp4"),
    )
    monkeypatch.setattr("core.reporting.html.renderer.extract_evidence_frame", capture)
    rendered = render_html_report(record, history_root=Path.cwd(), **kwargs)
    return requested, rendered


def test_final_html_uses_supporting_view_and_saved_measured_joints(monkeypatch):
    record = _record_with_evidence()
    requested, rendered = _render_requests(monkeypatch, record)

    assert requested == [("front", 10, {11, 13, 15}), ("side", 10, {11, 13, 15})]
    assert "侧面问题依据" in rendered and "正面观测画面" in rendered
    assert "旧记录未保存测量部位" not in rendered


def test_grouped_phases_keep_each_members_views_and_review(monkeypatch):
    record = _record_with_evidence(grouped=True, paired=True)
    record["result"]["checks"][0]["review"] = "confirmed"
    original = deepcopy(record)
    requested, rendered = _render_requests(monkeypatch, record)
    model = build_report_model(record)
    grouped = group_action_issues(model.candidate_checks, record["action"])

    assert [(view, frame) for view, frame, _ in requested] == [
        ("front", 10),
        ("side", 10),
        ("front", 20),
        ("side", 20),
    ]
    assert len(grouped[0].members) == 2
    assert [member.review for member in grouped[0].members] == ["confirmed", "pending"]
    assert grouped[0].detail_lines.count("观察机位：双视角融合（正面、侧面）") == 1
    assert "动作过程" in grouped[0].detail_lines and "动作结束瞬间" in grouped[0].detail_lines
    assert "动作过程：教师已确认" in rendered and "动作结束瞬间：待教师复核" in rendered
    assert "正面测量参照" in rendered
    assert model.counts.candidate_count == 2
    assert record == original


def test_image_budget_names_omitted_phase_and_view(monkeypatch):
    record = _record_with_evidence(grouped=True)
    requested, rendered = _render_requests(monkeypatch, record, max_images=2)

    assert len(requested) == 2
    assert "动作结束瞬间 · 侧面问题依据" in rendered
    assert "图片数量已达上限，本阶段此机位图片已省略" in rendered


def test_legacy_saved_weights_select_views_without_current_rule_inference(monkeypatch):
    record = _record_with_evidence()
    del record["result"]["checks"][0]["evidenceDetails"]
    original = deepcopy(record)

    def unexpected(*args, **kwargs):
        raise AssertionError("读取旧检查不能查询当前规则定义")

    monkeypatch.setattr("core.evaluation.rules.sanda_v5.build_checks", unexpected)
    requested, rendered = _render_requests(monkeypatch, record)

    assert [(view, frame) for view, frame, _ in requested] == [("front", 10), ("side", 10)]
    assert all(joints is None for _, _, joints in requested)
    assert "旧记录未保存测量部位，未加问题标记" in rendered
    assert record == original


def test_shared_frame_keeps_each_checks_own_markers(monkeypatch):
    record = _record_with_evidence()
    first = record["result"]["checks"][0]
    first["evidence"] = ["side:10"]
    first["evidenceDetails"] = [first["evidenceDetails"][3]]
    second = deepcopy(first)
    second["id"] = "rear_straight:motion:rear:guard_elbow"
    second["evidenceDetails"][0].update(checkId=second["id"], highlightJoints=[12, 14, 16])
    record["result"]["checks"] = [first, second]

    requested, _ = _render_requests(monkeypatch, record)

    assert requested == [("side", 10, {11, 13, 15}), ("side", 10, {12, 14, 16})]
    assert "highlightJoints" not in record["result"]["evidence"][0]


def test_engine_retains_middle_repetition_evidence_without_changing_verdict():
    windows = [np.arange(i, i + 3) for i in (0, 5, 10, 15)]
    indices = np.concatenate(windows)

    def measured(lm, mask, baseline, baseline_mask, context):
        return np.ones(len(lm), bool), np.ones(len(lm), bool), {}

    spec = RuleSpec(
        "test", "测试", measured, (11, 13, 15), "side", "punch:finish", PhaseVerdict(3, 0.5, 0.3)
    )
    outcome = evaluate_rules(
        np.zeros((18, 33, 4)),
        np.ones((18, 33), bool),
        RuleProfile("test", (spec,)),
        context=RuleContext(
            "side", "rear_straight", phase_windows={spec.scope: indices}, baseline=np.arange(3)
        ),
    )[0]

    assert outcome.state == "violation" and outcome.violation_ratio == 1.0
    assert outcome.valid_frames == outcome.total_frames == 12
    assert outcome.evidence_frames == tuple(indices)


def test_saved_repetitions_are_preserved_by_shared_selection():
    record = _record_with_evidence()
    check = record["result"]["checks"][0]
    for detail in check["evidenceDetails"]:
        detail["repetition"] = int(detail["ref"].partition(":")[2]) - 9
    model = build_report_model(record)

    selected = select_evidence(model.all_checks[0], model.evidence_catalog)

    assert {(item.repetition, item.view) for item in selected} == {
        (number, view) for number in (1, 2, 3) for view in ("front", "side")
    }


def test_instance_sampling_keeps_aggregate_numbers_and_does_not_invent_local_violations():
    def measured(lm, mask, baseline, baseline_mask, context):
        return np.arange(len(lm)) < 4, np.ones(len(lm), bool), {}

    spec = RuleSpec(
        "test", "测试", measured, (11,), "side", "punch:motion", PhaseVerdict(3, 0.5, 0.3)
    )
    context = RuleContext(
        "side", "rear_straight", phase_windows={spec.scope: np.arange(8)}, baseline=np.arange(3)
    )
    frames = np.zeros((8, 33, 4))
    valid = np.ones((8, 33), bool)
    profile = RuleProfile("test", (spec,))
    before = evaluate_rules(frames, valid, profile, context=context)[0]
    after = evaluate_rules(
        frames,
        valid,
        profile,
        context=replace(
            context, phase_instances={spec.scope: ((1, np.arange(4)), (2, np.arange(4, 8)))}
        ),
    )[0]

    assert replace(after, evidence_frames=(), evidence_instances=()) == replace(
        before, evidence_frames=(), evidence_instances=()
    )
    assert {(item.repetition, item.purpose) for item in after.evidence_instances} == {
        (1, "violation"),
        (2, "observation"),
    }


def test_tk_uses_shared_selection_and_never_borrows_unrelated_frames(monkeypatch):
    pytest.importorskip("tkinter")
    from apps.tk.views.practice_result.evidence_view import EvidenceView

    record = _record_with_evidence()
    check = record["result"]["checks"][0]
    check["evidence"] = ["side:10", "side:11"]
    model = build_report_model(record)
    requested = []

    class Value:
        def __init__(self, value: str = "") -> None:
            self.value = value

        def set(self, value):
            self.value = value

        def get(self):
            return self.value

    boxes = {
        view: SimpleNamespace(
            view=view,
            view_label=view,
            title_var=Value(f"{view}视角"),
            show_text=lambda text: None,
        )
        for view in ("front", "side")
    }
    panel = SimpleNamespace(
        boxes=boxes,
        reset_frames=lambda: None,
        _show_evidence=lambda box, record, selected, ev, path: requested.append(
            (box.view, selected.ref)
        ),
    )
    EvidenceView.load_frames(panel, record, model.all_checks[0], model.evidence_catalog, Path.cwd())

    assert requested == [("side", "side:10")]


def test_paired_measurement_keeps_reference_view_from_same_sample_time():
    from core.evaluation.rules.evidence import build_rule_evidence
    from core.evaluation.rules.spec import RuleEvidence, RuleOutcome
    from core.evaluation import FeedbackConfig, rule_profile

    front, side = _series(1), _series(1)
    side["frames"] = [index + 100 for index in side["frames"]]
    side["valid_mask"][:, [29, 30, 31, 32]] = False
    spec = next(
        spec
        for spec in rule_profile("step_straight_combo", "left", FeedbackConfig()).rules
        if spec.code == "stance:start::stance_width"
    )
    check = {"id": spec.code, "segment": "stance", "phase": "start"}
    outcome = RuleOutcome(
        spec,
        "violation",
        None,
        1.0,
        3,
        3,
        evidence_frames=(10,),
        evidence_instances=(RuleEvidence(10, purpose="violation"),),
    )

    bundle = build_rule_evidence(
        check,
        "front",
        outcome,
        {"front": front, "side": side},
        {"front": {"timingSource": "side"}, "side": {"timingSource": "own_view"}},
    )

    assert list(bundle.frames) == ["front:10", "side:110"]
    primary, reference = bundle.details
    assert reference["purpose"] == "reference"
    assert reference["referenceFor"] == primary["ref"]
    assert reference["timeSeconds"] == primary["timeSeconds"]
    assert reference["highlightJoints"] == [11, 12]
    assert reference["timingSource"] == "own_view"
    assert "purpose" not in bundle.frames["side:110"]


def test_public_evaluation_to_html_keeps_side_judgment_and_correct_arm(monkeypatch):
    series = _series(1)
    angle = np.deg2rad(65)
    series["landmarks"][:, 11, :2] = (0.5, 0.3)
    series["landmarks"][:, 13, :2] = (0.5, 0.5)
    series["landmarks"][:, 15, :2] = (0.5 + 0.2 * np.sin(angle), 0.5 - 0.2 * np.cos(angle))
    result = evaluate_series("rear_straight", "left", {"front": series, "side": deepcopy(series)})
    check = next(c for c in result["checks"] if c["id"] == "stance:start:front:stance_elbow")
    assert check["status"] == "candidate"
    assert all(d["strategy"] == "elbow_angle_range" for d in check["evidenceDetails"])
    record = make_html_test_record(action="rear_straight")
    record["result"] = {**result, "checks": [check]}

    requested, rendered = _render_requests(monkeypatch, record)

    assert [view for view, _, _ in requested] == ["front", "side"]
    assert requested[0][1] == requested[1][1]
    assert requested[0][2] is None
    assert requested[1][2] == {11, 13, 15}
    assert "侧面问题依据" in rendered and "正面观测画面" in rendered

    # 单摄（仅侧面）不补造正面画面，保持侧面问题依据与高亮部位。
    side_only = evaluate_series("rear_straight", "left", {"side": deepcopy(series)})
    side_check = next(
        c for c in side_only["checks"] if c["id"] == "stance:start:front:stance_elbow"
    )
    side_record = make_html_test_record(action="rear_straight")
    side_record["result"] = {**side_only, "checks": [side_check]}
    side_requested, _ = _render_requests(monkeypatch, side_record)
    assert [view for view, _, _ in side_requested] == ["side", "side"]
    assert all(joints == {11, 13, 15} for _, _, joints in side_requested)


def test_public_paired_width_records_reference_shoulders_when_feet_are_occluded():
    front, side = _series(1), _series(1)
    front["landmarks"][:, [29, 30, 31, 32], 0] = 0.5
    for series in (front, side):
        series["landmarks"][:, 11, 0] = 0.45
        series["landmarks"][:, 12, 0] = 0.55
    side["valid_mask"][:, [29, 30, 31, 32]] = False

    result = evaluate_series("step_straight_combo", "left", {"front": front, "side": side})
    check = next(c for c in result["checks"] if c["id"] == "stance:start::stance_width")

    assert check["status"] == "candidate"
    references = [d for d in check["evidenceDetails"] if d["purpose"] == "reference"]
    assert references and all(d["view"] == "side" for d in references)
    assert all(d["highlightJoints"] == [11, 12] for d in references)


def test_reanalysis_preserves_old_rule_evidence_and_review(tmp_path):
    from datetime import datetime, timezone
    from core.services import HistoryStore

    original = _record_with_evidence()["result"]
    original["checks"][0]["review"] = "confirmed"
    source = tmp_path / "front.mp4"
    source.write_bytes(b"injected analysis")
    store = HistoryStore(
        tmp_path / "history", clock=lambda: datetime(2026, 11, 6, tzinfo=timezone.utc)
    )
    identity = {"studentId": "001", "studentName": "", "action": "rear_straight", "stance": "left"}
    first = store.add(identity, source, None, analyzer=lambda *a, **k: deepcopy(original))
    changed = deepcopy(original)
    changed["ruleVersion"] = "new-version"
    changed["checks"][0]["evidenceDetails"][0]["highlightJoints"] = [12, 14, 16]
    changed["checks"][0]["review"] = "pending"

    updated = store.reanalyze(first["id"], analyzer=lambda *a, **k: changed)
    reread = store.get(first["id"])

    assert reread["schemaVersion"] == 1 and reread["revision"] == updated["revision"] == 2
    assert reread["previousResults"][0]["result"] == original
    assert reread["result"] == changed


def test_unpaired_front_punch_does_not_change_combination_evidence_number():
    series = _series(1)
    times = np.asarray(series["times"])
    inside = (times >= 0.6) & (times <= 0.9)
    reach = 0.2 * (1 - np.abs(2 * (times[inside] - 0.6) / 0.3 - 1))
    series["landmarks"][inside, 15, 0] += reach
    series["landmarks"][inside, 13, 0] += reach / 2

    result = evaluate_series(
        "step_straight_combo", "left", {"front": series, "side": deepcopy(series)}
    )

    assert result["repetitions"]["detected"] == 1
    assert result["diagnostics"]["side"]["unpairedEventIds"] == [
        "front_straight:1",
        "front_straight:2",
    ]
    # 基础事件各自保留真实序号（前手 2 次、后手 1 次），组合级步法与计次保持 1 次不变。
    for segment, phase, expected in (
        ("front_straight", "finish", {1, 2}),
        ("rear_straight", "finish", {1}),
        ("step_footwork", "motion", {1}),
    ):
        details = [
            detail
            for check in result["checks"]
            if check["segment"] == segment and check["phase"] == phase
            for detail in check.get("evidenceDetails", [])
        ]
        assert details and {detail["repetition"] for detail in details} == expected


def test_four_motion_instances_keep_each_repetition_in_final_html(monkeypatch):
    series = _series(0, seconds=4)
    for start in (30, 35, 40, 45):
        series["landmarks"][start : start + 4, 16, 0] += 0.18
        series["landmarks"][start : start + 4, 14, 0] += 0.09
    series["landmarks"][29:50, 13, 1] = 0.20  # 四次打拳时护手肘都高于肩。
    result = evaluate_series("rear_straight", "left", {"front": deepcopy(series), "side": series})
    check = next(c for c in result["checks"] if c["id"] == "rear_straight:motion:front:guard_elbow")

    assert check["status"] == "candidate"
    assert {detail["repetition"] for detail in check["evidenceDetails"]} == {1, 2, 3, 4}
    record = make_html_test_record(action="rear_straight")
    record["result"] = {**result, "checks": [check]}

    requested, rendered = _render_requests(monkeypatch, record)

    assert {32, 37, 42, 47} <= {frame for _, frame, _ in requested}
    for repetition in (1, 2, 3, 4):
        assert f"第{repetition}次 · 动作过程 · 正面问题依据" in rendered
    no_root = render_html_report(record)
    assert "第3次 · 动作过程 · 正面问题依据" in no_root
    assert "未指定历史目录，跳过截帧" in no_root


@pytest.mark.parametrize("checks_present", [False, True])
def test_old_missing_or_empty_checklist_never_imports_todays_rules(checks_present, monkeypatch):
    record = {
        "schemaVersion": 1,
        "id": "b" * 32,
        "studentId": "002",
        "action": "step_straight_combo",
        "stance": "left",
        "result": {"schemaVersion": 1, "summary": "当时保存的结果摘要"},
    }
    if checks_present:
        record["result"]["checks"] = []
    original = deepcopy(record)

    def unexpected(*args, **kwargs):
        raise AssertionError("读取旧记录不能查询当前检查目录")

    monkeypatch.setattr("core.evaluation.rules.sanda_v5.build_checks", unexpected)
    model = build_report_model(record)
    html = render_html_report(record)
    text = format_report(record)

    assert model.counts.total_checks == 0 and model.all_checks == []
    for output in (html, text, model.headline.subtitle):
        assert "当时保存的结果摘要" in output
        assert "未保存详细检查清单" in output
        assert "80°" not in output and "试用" not in output
    assert record == original


def test_dual_view_html_embeds_both_views_for_every_issue_without_capping(monkeypatch):
    series = _series(1)
    angle = np.deg2rad(65)
    series["landmarks"][:, 11, :2] = (0.5, 0.3)
    series["landmarks"][:, 13, :2] = (0.5, 0.5)
    series["landmarks"][:, 15, :2] = (0.5 + 0.2 * np.sin(angle), 0.5 - 0.2 * np.cos(angle))
    # 模拟双摄轻微帧率差异（29.97fps vs 30fps），伴随视角仍按同采样时刻匹配。
    front = deepcopy(series)
    front["times"] = [t * (30.0 / 29.97) for t in front["times"]]
    result = evaluate_series("step_straight_combo", "left", {"front": front, "side": series})
    record = make_html_test_record(action="step_straight_combo")
    record["result"] = result

    model = build_report_model(record)
    issues = group_action_issues(model.candidate_checks, model.header.action)
    assert len(issues) > 6
    for issue in issues:
        picked = select_evidence(issue, model.evidence_catalog)
        assert {item.view for item in picked} == {"front", "side"}
        # HTML 与 Tk 按视图筛选取到同一时刻的正侧配对。
        front_pick = select_evidence(issue, model.evidence_catalog, view="front")[0]
        side_pick = select_evidence(issue, model.evidence_catalog, view="side")[0]
        assert (front_pick.view, side_pick.view) == ("front", "side")
        t_front = model.evidence_catalog[front_pick.ref]["timeSeconds"]
        t_side = model.evidence_catalog[side_pick.ref]["timeSeconds"]
        assert abs(t_front - t_side) <= 0.04
    # 29.97fps vs 30fps 下进入 unable 的双摄配对规则同样保留正侧同刻双图（含伴随观测）
    paired_unable = [
        c
        for c in model.unable_checks
        if c.code in {"stance_width", "stance_torso", "step_feet_together"}
    ]
    assert paired_unable
    for chk in paired_unable:
        picked = select_evidence(chk, model.evidence_catalog)
        assert {item.view for item in picked} == {"front", "side"}

    requested, rendered = _render_requests(monkeypatch, record)
    assert len(requested) >= len(issues) * 2
    assert "图片数量已达上限" not in rendered


def test_companion_observation_matches_selected_primary_sample_across_html_and_tk():
    record = _record_with_evidence()
    check = record["result"]["checks"][0]
    check["evidence"] = ["front:10", "front:11", "side:10", "side:11"]
    check["evidenceDetails"] = [
        {
            "ref": "side:10",
            "checkId": check["id"],
            "phaseLabel": check["phaseLabel"],
            "view": "side",
            "highlightJoints": [11, 13, 15],
            "purpose": "violation",
            "weight": 0.6,
        },
        {
            "ref": "side:11",
            "checkId": check["id"],
            "phaseLabel": check["phaseLabel"],
            "view": "side",
            "highlightJoints": [11, 13, 15],
            "purpose": "violation",
            "weight": 1.0,
        },
        # 正面列表中 front:10 排在 front:11 前，但主图选中 side:11，伴随图必须跟随匹配 front:11。
        {
            "ref": "front:10",
            "checkId": check["id"],
            "phaseLabel": check["phaseLabel"],
            "view": "front",
            "highlightJoints": [],
            "purpose": "observation",
            "referenceFor": "side:10",
            "weight": 0.0,
        },
        {
            "ref": "front:11",
            "checkId": check["id"],
            "phaseLabel": check["phaseLabel"],
            "view": "front",
            "highlightJoints": [],
            "purpose": "observation",
            "referenceFor": "side:11",
            "weight": 0.0,
        },
    ]
    model = build_report_model(record)
    picked_all = select_evidence(model.all_checks[0], model.evidence_catalog)
    picked_front = select_evidence(model.all_checks[0], model.evidence_catalog, view="front")
    picked_side = select_evidence(model.all_checks[0], model.evidence_catalog, view="side")
    assert [item.ref for item in picked_all] == ["front:11", "side:11"]
    assert [item.ref for item in picked_side] == ["side:11"]
    assert [item.ref for item in picked_front] == ["front:11"]


def test_single_frame_companion_hiccup_picks_synchronized_pair_and_never_pairs_dangling():
    series = _series(1)
    angle = np.deg2rad(65)
    series["landmarks"][:, 11, :2] = (0.5, 0.3)
    series["landmarks"][:, 13, :2] = (0.5, 0.5)
    series["landmarks"][:, 15, :2] = (0.5 + 0.2 * np.sin(angle), 0.5 - 0.2 * np.cos(angle))
    baseline = evaluate_series("rear_straight", "left", {"front": deepcopy(series), "side": series})
    base_check = next(c for c in baseline["checks"] if c["id"] == "stance:start:front:stance_elbow")
    first_side_frame = next(
        d["frame"] for d in base_check["evidenceDetails"] if d["view"] == "side"
    )

    # 伴随视角仅首帧漏检时，HTML 与 Tk 均须择优选中后续同刻成对帧，而非拼凑不同时刻的正侧画面。
    front_hiccup = deepcopy(series)
    front_hiccup["valid_mask"][first_side_frame] = False
    result = evaluate_series(
        "rear_straight", "left", {"front": front_hiccup, "side": deepcopy(series)}
    )
    check = next(c for c in result["checks"] if c["id"] == "stance:start:front:stance_elbow")
    record = make_html_test_record(action="rear_straight")
    record["result"] = {**result, "checks": [check]}
    model = build_report_model(record)
    picked = select_evidence(model.all_checks[0], model.evidence_catalog)
    front_pick = select_evidence(model.all_checks[0], model.evidence_catalog, view="front")[0]
    side_pick = select_evidence(model.all_checks[0], model.evidence_catalog, view="side")[0]
    assert [item.ref for item in picked] == [front_pick.ref, side_pick.ref]
    assert side_pick.ref != f"side:{first_side_frame}"
    assert front_pick.reference_for == side_pick.ref
    assert (
        model.evidence_catalog[front_pick.ref]["timeSeconds"]
        == model.evidence_catalog[side_pick.ref]["timeSeconds"]
    )

    # 高权重主图无伴随帧时，不得把低权重主图的悬空伴随图错配到高权重主图上。
    dangling = _record_with_evidence()
    dc = dangling["result"]["checks"][0]
    dc["evidence"] = ["front:10", "side:10", "side:11"]
    dc["evidenceDetails"] = [
        {
            "ref": "front:10",
            "checkId": dc["id"],
            "phaseLabel": dc["phaseLabel"],
            "view": "front",
            "highlightJoints": [],
            "purpose": "observation",
            "referenceFor": "side:10",
            "weight": 0.0,
        },
        {
            "ref": "side:10",
            "checkId": dc["id"],
            "phaseLabel": dc["phaseLabel"],
            "view": "side",
            "highlightJoints": [11, 13, 15],
            "purpose": "violation",
            "weight": 0.6,
        },
        {
            "ref": "side:11",
            "checkId": dc["id"],
            "phaseLabel": dc["phaseLabel"],
            "view": "side",
            "highlightJoints": [11, 13, 15],
            "purpose": "violation",
            "weight": 1.0,
        },
    ]
    dm = build_report_model(dangling)
    assert [item.ref for item in select_evidence(dm.all_checks[0], dm.evidence_catalog)] == [
        "side:11",
        "side:10",
    ]
    assert select_evidence(dm.all_checks[0], dm.evidence_catalog, view="front") == []


def test_companion_observation_handles_dropped_frame_and_rejects_disjoint_seam():
    from core.evaluation import FeedbackConfig, rule_profile
    from core.evaluation.rule_checks import judge_views
    from core.evaluation.rules.evidence import build_rule_evidence
    from core.evaluation.rules.spec import RuleEvidence, RuleOutcome

    # 30fps 伴随视角丢帧（含浮点 1-ULP 临界帧 45）仍须正常匹配伴随观测图。
    series = _series(1)
    front_drop = deepcopy(series)
    keep = [i for i in range(len(series["times"])) if i not in (1, 2, 45)]
    front_drop["landmarks"] = front_drop["landmarks"][keep]
    front_drop["valid_mask"] = front_drop["valid_mask"][keep]
    front_drop["frames"] = [front_drop["frames"][i] for i in keep]
    front_drop["times"] = [front_drop["times"][i] for i in keep]
    spec = next(
        sp
        for sp in rule_profile("rear_straight", "left", FeedbackConfig()).rules
        if sp.code == "stance:start:front:stance_elbow"
    )
    dropped_bundle = build_rule_evidence(
        {"id": spec.code, "segment": "stance", "phase": "start"},
        "side",
        RuleOutcome(
            spec,
            "violation",
            None,
            1.0,
            3,
            3,
            evidence_frames=(45,),
            evidence_instances=(RuleEvidence(45, purpose="violation"),),
        ),
        {"front": front_drop, "side": series},
        {},
    )
    assert [d["view"] for d in dropped_bundle.details] == ["side", "front"]
    assert dropped_bundle.details[1]["referenceFor"] == "side:45"
    assert abs(dropped_bundle.details[1]["timeSeconds"] - 45 / 30.0) <= 1 / 30.0 + 1e-6

    # 时间区间互不重叠（[0..1.967s] vs [2.0..3.967s]）不得在接缝处跨段误配伴随画面。
    f_dis = {
        "landmarks": np.zeros((60, 33, 4)),
        "valid_mask": np.ones((60, 33), bool),
        "frames": list(range(60)),
        "times": [i / 30.0 for i in range(60)],
    }
    s_dis = {
        "landmarks": np.zeros((60, 33, 4)),
        "valid_mask": np.ones((60, 33), bool),
        "frames": list(range(60)),
        "times": [2.0 + i / 30.0 for i in range(60)],
    }
    bundle = build_rule_evidence(
        {"id": spec.code, "segment": "stance", "phase": "start"},
        "side",
        RuleOutcome(
            spec,
            "violation",
            None,
            1.0,
            3,
            3,
            evidence_frames=(0,),
            evidence_instances=(RuleEvidence(0, purpose="violation"),),
        ),
        {"front": f_dis, "side": s_dis},
        {},
    )
    assert [d["view"] for d in bundle.details] == ["side"]

    # 双视角规则（spec.view == "any"）在 judge_views（考试/batch）下不得重复附带另一视角空高亮伴随图。
    judged = judge_views(
        {"front": deepcopy(series), "side": deepcopy(series)},
        "front_hook",
        "left",
        FeedbackConfig(),
    )
    for view in ("front", "side"):
        hook_check = next(
            c for c in judged[view][0] if c.check_id == "front_hook:finish:front:shoulder_level"
        )
        assert hook_check.evidence_details
        assert {d["view"] for d in hook_check.evidence_details} == {view}


def test_paired_rule_unable_keeps_companion_observation_and_prefers_reference():
    # 1) 侧面单肩遮挡致双摄 paired 规则判 unable 时，须保留侧面同刻观测画面
    front, side = _series(1), _series(1)
    side["valid_mask"][:, 11] = False
    res = evaluate_series("step_straight_combo", "left", {"front": front, "side": side})
    model = build_report_model(
        {"id": "a" * 32, "action": "step_straight_combo", "stance": "left", "result": res}
    )
    chk = next(c for c in model.all_checks if c.id == "stance:start::stance_width")
    assert chk.status == "unable"
    picked = select_evidence(chk, model.evidence_catalog)
    assert {item.view for item in picked} == {"front", "side"}
    side_picks = select_evidence(chk, model.evidence_catalog, view="side")
    assert len(side_picks) == 1 and side_picks[0].purpose == "observation"

    # 2) 同级主图择优时，带测量参照（reference）的采样优先于仅带伴随观测（observation）的采样
    rec = _record_with_evidence()
    c0 = rec["result"]["checks"][0]
    c0["evidence"] = ["front:10", "side:10", "front:11", "side:11"]
    entries = (
        ("front:10", "front", [11], "violation", "", 1.0),
        ("side:10", "side", [], "observation", "front:10", 0.0),
        ("front:11", "front", [11], "violation", "", 1.0),
        ("side:11", "side", [11], "reference", "front:11", 1.0),
    )
    c0["evidenceDetails"] = [
        {
            "ref": ref,
            "checkId": c0["id"],
            "phaseLabel": c0["phaseLabel"],
            "view": view,
            "highlightJoints": joints,
            "purpose": purpose,
            "referenceFor": ref_for,
            "weight": weight,
        }
        for ref, view, joints, purpose, ref_for, weight in entries
    ]
    pref_model = build_report_model(rec)
    pref_picks = select_evidence(pref_model.all_checks[0], pref_model.evidence_catalog)
    assert [(p.ref, p.purpose) for p in pref_picks] == [
        ("front:11", "violation"),
        ("side:11", "reference"),
    ]


def _detail_entry(
    check: dict,
    ref: str,
    purpose: str,
    *,
    rep: int | None = 1,
    joints: list[int] | None = None,
    ref_for: str = "",
    weight: float = 1.0,
    representative: bool = False,
) -> dict:
    return {
        "ref": ref,
        "checkId": check["id"],
        "segment": check["segment"],
        "phase": check["phase"],
        "phaseLabel": check["phaseLabel"],
        "view": ref.partition(":")[0],
        "highlightJoints": [11, 13, 15] if joints is None else joints,
        "purpose": purpose,
        "repetition": rep,
        "referenceFor": ref_for,
        "weight": weight,
        "representative": representative,
    }


def test_select_evidence_reading_order_dedup_and_normal_repetition_filtering(monkeypatch):
    # 1) 合并卡按 repetition 升序（None 置末）-> 阶段时间序 -> front 在 side 前；跨成员同帧等价高亮去重且保留更强语义。
    rec = _record_with_evidence(grouped=True)
    motion, finish = rec["result"]["checks"]
    motion.update(
        segment="front_straight",
        segmentLabel="前手直拳",
        id="front_straight:motion:front:guard_elbow",
        evidence=["side:10", "front:10", "side:11", "front:11", "side:12", "front:12"],
    )
    finish.update(
        segment="front_straight",
        segmentLabel="前手直拳",
        id="front_straight:finish:front:guard_elbow",
        evidence=["side:10", "front:10", "side:20", "front:20", "side:12"],
    )
    motion["evidenceDetails"] = [
        _detail_entry(motion, "side:10", "observation", rep=1, joints=[11, 13, 15], weight=0.5),
        _detail_entry(motion, "front:10", "violation", rep=1, joints=[11, 13, 15], weight=1.0),
        _detail_entry(motion, "side:11", "violation", rep=2, weight=1.0),
        _detail_entry(motion, "front:11", "reference", rep=2, ref_for="side:11", weight=0.8),
        _detail_entry(motion, "side:12", "violation", rep=None, weight=1.0),
        _detail_entry(motion, "front:12", "observation", rep=None, ref_for="side:12", weight=0.0),
    ]
    finish["evidenceDetails"] = [
        # 与 motion 第1次同帧且等价高亮 [15, 13, 11]，去重后保留语义更强的 violation（side:10 取 finish 的 violation）
        _detail_entry(finish, "side:10", "violation", rep=1, joints=[15, 13, 11], weight=1.0),
        _detail_entry(finish, "front:10", "observation", rep=1, joints=[15, 13, 11], weight=0.5),
        _detail_entry(finish, "side:20", "violation", rep=2, weight=1.0),
        _detail_entry(finish, "front:20", "reference", rep=2, ref_for="side:20", weight=0.8),
        # 同一 ref 但高亮关节集合不同时保留独立条目
        _detail_entry(finish, "side:12", "violation", rep=None, joints=[23, 25], weight=1.0),
    ]
    rec["result"]["evidence"] = [
        {"id": f"{v}:{f}", "view": v, "frame": f, "timeSeconds": f / 30.0}
        for v in ("front", "side")
        for f in (10, 11, 12, 20)
    ]
    model = build_report_model(rec)
    grouped = group_action_issues(model.candidate_checks, "step_straight_combo")[0]
    picked = select_evidence(grouped, model.evidence_catalog)
    assert [(p.repetition, p.phase, p.view, p.ref, p.purpose) for p in picked] == [
        (1, "motion", "front", "front:10", "violation"),
        (1, "finish", "side", "side:10", "violation"),
        (2, "motion", "front", "front:11", "reference"),
        (2, "motion", "side", "side:11", "violation"),
        (2, "finish", "front", "front:20", "reference"),
        (2, "finish", "side", "side:20", "violation"),
        (None, "motion", "front", "front:12", "observation"),
        (None, "motion", "side", "side:12", "violation"),
        (None, "finish", "side", "side:12", "violation"),
    ]
    requested, rendered = _render_requests(monkeypatch, rec)
    assert [(v, f) for v, f, _ in requested] == [
        ("front", 10),
        ("side", 10),
        ("front", 11),
        ("side", 11),
        ("front", 20),
        ("side", 20),
        ("front", 12),
        ("side", 12),
        ("side", 12),
    ]
    assert "前手直拳 · 第1次 · 动作过程 · 正面问题依据" in rendered

    # 2) candidate 卡含违规次时过滤正常观测次（含仅服务正常观测的 reference）；unable/not_observed/全无 violation 时全保留。
    filtered_rec = _record_with_evidence()
    chk = filtered_rec["result"]["checks"][0]
    chk["evidence"] = ["front:10", "side:10", "front:11", "side:11"]
    chk["evidenceDetails"] = [
        _detail_entry(chk, "side:10", "violation", rep=1, weight=1.0),
        _detail_entry(chk, "front:10", "reference", rep=1, ref_for="side:10", weight=0.8),
        _detail_entry(chk, "side:11", "observation", rep=2, weight=0.8),
        _detail_entry(chk, "front:11", "reference", rep=2, ref_for="side:11", weight=0.8),
    ]
    fm = build_report_model(filtered_rec)
    assert [p.ref for p in select_evidence(fm.all_checks[0], fm.evidence_catalog)] == [
        "front:10",
        "side:10",
    ]
    # 第1次仅有 side 违规时，按 view="front" 查询不得漏出第2次正常正面画面。
    chk["evidenceDetails"] = [d for d in chk["evidenceDetails"] if d["ref"] != "front:10"]
    fm_side_only = build_report_model(filtered_rec)
    assert (
        select_evidence(fm_side_only.all_checks[0], fm_side_only.evidence_catalog, view="front")
        == []
    )

    for status, purpose in (
        ("unable", "diagnostic"),
        ("not_observed", "observation"),
        ("candidate", "observation"),
    ):
        keep_rec = _record_with_evidence()
        kc = keep_rec["result"]["checks"][0]
        kc["status"] = status
        kc["evidence"] = ["side:10", "side:11"]
        kc["evidenceDetails"] = [
            _detail_entry(kc, "side:10", purpose, rep=1),
            _detail_entry(kc, "side:11", "observation", rep=2),
        ]
        km = build_report_model(keep_rec)
        assert [p.repetition for p in select_evidence(km.all_checks[0], km.evidence_catalog)] == [
            1,
            2,
        ]


def test_representative_peak_not_downgraded_and_caption_includes_segment():
    rec = _record_with_evidence()
    chk = rec["result"]["checks"][0]
    chk.update(segment="front_straight", segmentLabel="前手直拳")
    chk["evidence"] = ["side:10", "front:10", "side:11"]
    chk["evidenceDetails"] = [
        _detail_entry(chk, "side:11", "violation", rep=1, weight=1.0, representative=True),
        _detail_entry(chk, "side:10", "violation", rep=1, weight=1.0, representative=False),
        _detail_entry(chk, "front:10", "observation", rep=1, ref_for="side:10", weight=0.0),
    ]
    model = build_report_model(rec)
    picked = select_evidence(model.all_checks[0], model.evidence_catalog)
    assert picked[0].ref == "side:11" and picked[0].representative is True
    assert all(p.ref != "front:10" for p in picked)

    cap_punch = evidence_caption(picked[0], model.evidence_catalog["side:11"])
    assert cap_punch.startswith("前手直拳 · 第1次 · 动作过程 · 侧面问题依据")

    stance_rec = _record_with_evidence()
    sc = stance_rec["result"]["checks"][0]
    sc.update(segment="stance", segmentLabel="实战式", phase="start", phaseLabel="开始实战式")
    sc["evidence"] = ["front:10"]
    sc["evidenceDetails"] = [_detail_entry(sc, "front:10", "violation", rep=None)]
    stance_model = build_report_model(stance_rec)
    stance_pick = select_evidence(stance_model.all_checks[0], stance_model.evidence_catalog)[0]
    assert evidence_caption(stance_pick, stance_model.evidence_catalog["front:10"]).startswith(
        "开始实战式 · 正面问题依据"
    )
