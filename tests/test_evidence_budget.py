"""正式报告的有限图片名额优先覆盖各阶段和次数的判定依据。"""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.reporting import (
    build_report_model,
    group_action_issues,
    render_html_report,
    select_evidence,
)
from core.reporting.evidence_selection import prioritize_evidence
from tests.test_evidence_contract import _record_with_evidence, _render_requests


def _decoded(requested):
    return [(view, frame) for view, frame, _ in requested]


def _add_prior_issues(record, count, *, with_observation=False):
    template = deepcopy(record["result"]["checks"][0])
    preceding = []
    for number in range(count):
        check = deepcopy(template)
        check.update(id=f"prior:{number}", phase="start", phaseLabel="开始实战式")
        details = []
        for view in ("side", "front") if with_observation else ("side",):
            detail = deepcopy(next(d for d in template["evidenceDetails"] if d["view"] == view))
            ref = f"{view}:{100 + number}"
            detail.update(ref=ref, checkId=check["id"], phaseLabel=check["phaseLabel"])
            details.append(detail)
            record["result"]["evidence"].append(
                {"id": ref, "view": view, "frame": 100 + number, "timeSeconds": number + 10.0}
            )
        check["evidenceDetails"] = details
        check["evidence"] = [detail["ref"] for detail in details]
        preceding.append(check)
    record["result"]["checks"] = preceding + record["result"]["checks"]


def test_two_slots_keep_process_and_finish_problem_images(monkeypatch):
    record = _record_with_evidence(grouped=True)
    requested, rendered = _render_requests(monkeypatch, record, max_images=2)

    assert _decoded(requested) == [("side", 20), ("side", 10)]
    assert "动作结束瞬间 · 侧面问题依据 · 0.667s · 第20帧（图片数量" not in rendered
    assert "动作过程 · 正面观测画面 · 0.333s · 第10帧（图片数量" in rendered


def test_default_remaining_two_slots_keep_both_stages(monkeypatch):
    record = _record_with_evidence(grouped=True)
    _add_prior_issues(record, 10)
    # 默认不设总图数上限：全部问题的正侧截图均完整内嵌。
    default_requested, default_rendered = _render_requests(monkeypatch, record)
    assert len(default_requested) == 14
    assert ("front", 10) in _decoded(default_requested)
    assert ("front", 20) in _decoded(default_requested)
    assert "图片数量已达上限" not in default_rendered

    # 显式传入 max_images=12 时，剩余两个名额仍优先保留结束与过程两阶段主图（结束优先于过程）。
    requested, rendered = _render_requests(monkeypatch, record, max_images=12)

    assert _decoded(requested) == [("side", 100), ("side", 20), ("side", 10)] + [
        ("side", 100 + i) for i in range(1, 10)
    ]
    assert rendered.count("data:image/jpeg;base64,") == 12


def test_second_problem_view_does_not_replace_another_stages_first_image(monkeypatch):
    record = _record_with_evidence(grouped=True)
    for check in record["result"]["checks"]:
        for detail in check["evidenceDetails"]:
            detail["purpose"] = "violation"
    requested, _ = _render_requests(monkeypatch, record, max_images=2)

    assert _decoded(requested) == [("side", 20), ("side", 10)]


def test_prior_cards_observations_cannot_consume_later_stages_budget(monkeypatch):
    record = _record_with_evidence(grouped=True)
    _add_prior_issues(record, 5, with_observation=True)
    requested, _ = _render_requests(monkeypatch, record, max_images=7)

    assert _decoded(requested) == [("side", 100), ("side", 20), ("side", 10)] + [
        ("side", 100 + i) for i in range(1, 5)
    ]


def test_every_repetition_gets_support_before_observation(monkeypatch):
    record = _record_with_evidence(grouped=True)
    for check in record["result"]["checks"]:
        for detail in check["evidenceDetails"]:
            detail["repetition"] = int(detail["ref"].partition(":")[2]) % 10 + 1
    model = build_report_model(record)
    grouped = group_action_issues(model.candidate_checks, record["action"])[0]
    selected = select_evidence(grouped, model.evidence_catalog)
    prioritized = prioritize_evidence(selected)
    requested, _ = _render_requests(monkeypatch, record, max_images=6)

    assert [(item.repetition, item.phase, item.view) for item in selected] == [
        (rep, phase, view)
        for rep in (1, 2, 3)
        for phase in ("motion", "finish")
        for view in ("front", "side")
    ]
    assert {(item.check_id, item.repetition) for item in prioritized[:6]} == {
        (check["id"], repetition)
        for check in record["result"]["checks"]
        for repetition in (1, 2, 3)
    }
    assert _decoded(requested) == [("side", frame) for frame in (20, 21, 22, 10, 11, 12)]


def test_required_reference_uses_primary_sample_and_precedes_observation(monkeypatch):
    record = _record_with_evidence(grouped=True, paired=True)
    process = record["result"]["checks"][0]
    # 参照的保存顺序与主图不同，只能取主图实际使用的同采样参照。
    process["evidenceDetails"].reverse()
    for detail in process["evidenceDetails"]:
        if detail["view"] == "side":
            detail["weight"] = 1.0 if detail["ref"] == "side:10" else 0.8
        else:
            detail["referenceFor"] = detail["ref"].replace("front:", "side:")
    requested, rendered = _render_requests(monkeypatch, record, max_images=4)

    assert _decoded(requested) == [("side", 20), ("side", 10), ("front", 20), ("front", 10)]
    assert "正面测量参照" in rendered
    assert "正面问题依据" not in rendered


def test_shared_frame_keeps_each_repetition_caption_with_one_image_slot(monkeypatch):
    record = _record_with_evidence()
    check = record["result"]["checks"][0]
    detail = next(d for d in check["evidenceDetails"] if d["ref"] == "side:10")
    check["evidence"] = ["side:10"]
    check["evidenceDetails"] = [{**detail, "repetition": n} for n in (1, 2)]
    requested, rendered = _render_requests(monkeypatch, record, max_images=1)

    assert _decoded(requested) == [("side", 10)]
    assert "第1次 · 动作过程 · 侧面问题依据" in rendered
    assert "第2次 · 动作过程 · 侧面问题依据" in rendered
    assert "图片数量已达上限" not in rendered


def test_reference_for_observation_cannot_displace_another_stages_problem(monkeypatch):
    record = _record_with_evidence(grouped=True, paired=True)
    process, finish = record["result"]["checks"]
    for check in (process, finish):
        for detail in check["evidenceDetails"]:
            detail["repetition"] = 1
            if detail["purpose"] == "reference":
                detail["referenceFor"] = detail["ref"].replace("front:", "side:")
    for detail in process["evidenceDetails"]:
        if detail["ref"].endswith(":11"):
            detail["repetition"] = 2
            if detail["view"] == "side":
                detail["purpose"] = "observation"
    requested, _ = _render_requests(monkeypatch, record, max_images=4)

    assert _decoded(requested) == [("side", 20), ("side", 10), ("front", 20), ("front", 10)]


def test_customer_sized_report_keeps_finish_diagnostic_with_default_budget(monkeypatch):
    record = _record_with_evidence()
    template = deepcopy(record["result"]["checks"][0])
    checks, catalog = [], []
    for number in range(17):
        check = deepcopy(template)
        unable = number >= 7
        phase = "finish" if number >= 12 else "motion" if unable else "start"
        label = {"start": "开始实战式", "motion": "动作过程", "finish": "动作结束瞬间"}[phase]
        check.update(
            id=f"rear_straight:{phase}:front:item{number}",
            code=f"item{number}",
            status="unable" if unable else "candidate",
            phase=phase,
            phaseLabel=label,
            reason="左腕有效帧不足" if unable else "发现疑似问题",
        )
        check["evidenceDetails"] = []
        for view, purpose in (
            ("side", "diagnostic" if unable else "violation"),
            ("front", "reference"),
        ):
            frame = 100 + number
            ref = f"{view}:{frame}"
            check["evidenceDetails"].append(
                {
                    "ref": ref,
                    "checkId": check["id"],
                    "phaseLabel": label,
                    "view": view,
                    "purpose": purpose,
                    "weight": 1,
                    "highlightJoints": [11, 15],
                    "referenceFor": f"side:{frame}" if view == "front" else "",
                }
            )
            catalog.append({"id": ref, "view": view, "frame": frame, "timeSeconds": frame / 30})
        check["evidence"] = [detail["ref"] for detail in check["evidenceDetails"]]
        checks.append(check)
    record["result"]["checks"] = checks
    record["result"]["evidence"] = catalog

    # 默认不截断：17 项检查 × 正侧双视角 = 34 张全部输出。
    full_requested, full_rendered = _render_requests(monkeypatch, record)
    assert len(full_requested) == 34
    assert "图片数量已达上限" not in full_rendered
    assert "动作结束瞬间 · 侧面未能判定的取帧 · 3.733s · 第112帧" in full_rendered
    assert "动作结束瞬间 · 正面测量参照 · 3.733s · 第112帧" in full_rendered

    # 显式设置 max_images=12 时，仍按公共优先级保留动作结束瞬间诊断图。
    requested, rendered = _render_requests(monkeypatch, record, max_images=12)

    assert len(requested) == 12
    assert ("side", 112) in _decoded(requested)
    assert "动作结束瞬间 · 侧面未能判定的取帧 · 3.733s · 第112帧（图片数量" not in rendered
    assert "动作结束瞬间 · 侧面未能判定的取帧 · 3.733s · 第112帧" in rendered


def _write_solid_video(path: Path, frames: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), (i * 20) % 255, dtype=np.uint8))
    writer.release()


def _budget_failure_record(
    rec_id: str,
    *,
    videos: dict[str, str],
    front_frame: int = 5,
) -> dict:
    record = _record_with_evidence()
    record["id"] = rec_id
    record["videos"] = videos
    check = record["result"]["checks"][0]
    check["evidence"] = [f"front:{front_frame}", "side:5"]
    check["evidenceDetails"] = [
        {
            "ref": f"front:{front_frame}",
            "checkId": check["id"],
            "phaseLabel": "动作过程",
            "view": "front",
            "highlightJoints": [11],
            "purpose": "violation",
            "repetition": 1,
            "weight": 1.0,
        },
        {
            "ref": "side:5",
            "checkId": check["id"],
            "phaseLabel": "动作过程",
            "view": "side",
            "highlightJoints": [12],
            "purpose": "violation",
            "repetition": 1,
            "weight": 0.9,
        },
    ]
    secondary = deepcopy(check)
    secondary["id"] = "rear_straight:finish:front:guard_elbow_2"
    secondary["phase"] = "finish"
    secondary["phaseLabel"] = "动作结束瞬间"
    secondary["evidence"] = ["side:6"]
    secondary["evidenceDetails"] = [
        {
            "ref": "side:6",
            "checkId": secondary["id"],
            "phaseLabel": "动作结束瞬间",
            "view": "side",
            "highlightJoints": [12],
            "purpose": "observation",
            "repetition": 2,
            "weight": 0.5,
        }
    ]
    record["result"]["checks"].append(secondary)
    record["result"]["evidence"] = [
        {"id": f"front:{front_frame}", "view": "front", "frame": front_frame, "timeSeconds": 0.2},
        {"id": "side:5", "view": "side", "frame": 5, "timeSeconds": 0.2},
        {"id": "side:6", "view": "side", "frame": 6, "timeSeconds": 0.24},
    ]
    return record


@pytest.mark.parametrize(
    ("scenario", "expected_front_reason"),
    [
        ("empty_path", "原录像文件不可用"),
        ("missing_file", "原录像文件不可用"),
        ("out_of_range", "截帧解码失败"),
        ("negative_frame", "截帧解码失败"),
    ],
)
def test_max_images_preserves_prior_failure_reasons(
    tmp_path: Path, scenario: str, expected_front_reason: str
):
    rec_id = "c" * 32
    rec_dir = tmp_path / rec_id
    rec_dir.mkdir(parents=True)
    _write_solid_video(rec_dir / "side.mp4", 10)
    if scenario in {"out_of_range", "negative_frame"}:
        _write_solid_video(rec_dir / "front.mp4", 5)

    videos = {"front": "" if scenario == "empty_path" else "front.mp4", "side": "side.mp4"}
    front_frame = 999 if scenario == "out_of_range" else (-5 if scenario == "negative_frame" else 5)
    record = _budget_failure_record(rec_id, videos=videos, front_frame=front_frame)

    rendered = render_html_report(record, history_root=tmp_path, max_images=1)

    assert rendered.count("data:image/jpeg;base64,") == 1
    assert f"第{front_frame}帧（{expected_front_reason}）" in rendered
    assert f"第{front_frame}帧（图片数量已达上限" not in rendered
    assert "第6帧（图片数量已达上限，本阶段此机位图片已省略）" in rendered


def test_multi_action_shared_check_id_keeps_all_primary_violations_above_observations(
    tmp_path: Path,
):
    from core.reporting import build_exam_report_model, render_exam_html

    front_vid = tmp_path / "front.mp4"
    side_vid = tmp_path / "side.mp4"
    _write_solid_video(front_vid, 12)
    _write_solid_video(side_vid, 12)

    def _shared_id_check(action: str, label: str, frame: int) -> dict:
        f_ref, s_ref = f"front:{frame}", f"side:{frame}"
        return {
            "check_id": "stance:start:front:stance_elbow",
            "action": action,
            "action_label": label,
            "phase": "start",
            "name": "前手大小臂夹角过小",
            "body_part": "前侧臂肘（左）",
            "description": "夹角过小",
            "view": "front",
            "machine_status": "violation",
            "effective_status": "violation",
            "deduction_points": 5.0,
            "applied_deduction": 5.0,
            "evidence_details": [
                {
                    "ref": f_ref,
                    "checkId": "stance:start:front:stance_elbow",
                    "phaseLabel": "开始实战式",
                    "view": "front",
                    "highlightJoints": [11, 13, 15],
                    "purpose": "violation",
                    "weight": 1.0,
                },
                {
                    "ref": s_ref,
                    "checkId": "stance:start:front:stance_elbow",
                    "phaseLabel": "开始实战式",
                    "view": "side",
                    "highlightJoints": [],
                    "purpose": "observation",
                    "referenceFor": f_ref,
                    "weight": 0.0,
                },
            ],
            "evidence_catalog": [
                {"id": f_ref, "view": "front", "frame": frame, "timeSeconds": frame / 10.0},
                {"id": s_ref, "view": "side", "frame": frame, "timeSeconds": frame / 10.0},
            ],
        }

    payload = {
        "scoring_mode": "rules_only",
        "stance": "left",
        "similarity_weight": 0.0,
        "rule_weight": 1.0,
        "combined_percent": 90,
        "actions": [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": None,
                "rule_score": 0.95,
                "final_score": 0.95,
                "checks": [_shared_id_check("front_straight", "前手直拳", 1)],
            },
            {
                "action": "step_straight_combo",
                "action_label": "上步前后手直拳组合",
                "similarity_score": None,
                "rule_score": 0.95,
                "final_score": 0.95,
                "checks": [_shared_id_check("step_straight_combo", "上步前后手直拳组合", 4)],
            },
        ],
    }
    model = build_exam_report_model(payload)
    assert model.all_checks[0].id != model.all_checks[1].id
    assert model.all_checks[0].evidence_details[0]["checkId"] == model.all_checks[0].id
    assert model.all_checks[1].evidence_details[0]["checkId"] == model.all_checks[1].id

    html_out = render_exam_html(
        model,
        video_paths={"front": front_vid, "side": side_vid},
        max_images=2,
        max_image_edge=160,
    )
    assert html_out.count("data:image/jpeg;base64,") == 2
    assert "第1帧" in html_out and "第4帧" in html_out
    assert "正面问题依据 · 0.100s · 第1帧（图片数量已达上限" not in html_out
    assert "正面问题依据 · 0.400s · 第4帧（图片数量已达上限" not in html_out
    assert "图片数量已达上限，本阶段此机位图片已省略" in html_out


def test_unable_diagnostics_do_not_starve_motion_violation_cards_under_budget(monkeypatch):
    """有限图额下同优先级桶内真实 motion 违规卡优先于 start/end/finish 折叠 unable 诊断图。"""
    record = _record_with_evidence()
    template = deepcopy(record["result"]["checks"][0])
    checks, catalog = [], []
    for number in range(5):
        check = deepcopy(template)
        frame = 10 + number
        ref = f"side:{frame}"
        check.update(
            id=f"front_straight:motion:front:issue{number}",
            code=f"issue{number}",
            status="candidate",
            phase="motion",
            phaseLabel="动作过程",
            reason="发现疑似问题",
            evidence=[ref],
            evidenceDetails=[
                {
                    "ref": ref,
                    "checkId": f"front_straight:motion:front:issue{number}",
                    "phase": "motion",
                    "phaseLabel": "动作过程",
                    "view": "side",
                    "purpose": "violation",
                    "weight": 1.0,
                    "highlightJoints": [11, 15],
                }
            ],
        )
        checks.append(check)
        catalog.append({"id": ref, "view": "side", "frame": frame, "timeSeconds": frame / 30.0})
    for number in range(8):
        check = deepcopy(template)
        frame = 100 + number
        ref = f"side:{frame}"
        check.update(
            id=f"stance:end:front:unable{number}",
            code=f"unable{number}",
            status="unable",
            phase="end",
            phaseLabel="结束实战式",
            reason="关键点有效帧不足",
            evidence=[ref],
            evidenceDetails=[
                {
                    "ref": ref,
                    "checkId": f"stance:end:front:unable{number}",
                    "phase": "end",
                    "phaseLabel": "结束实战式",
                    "view": "side",
                    "purpose": "diagnostic",
                    "weight": 1.0,
                    "highlightJoints": [11, 15],
                }
            ],
        )
        checks.append(check)
        catalog.append({"id": ref, "view": "side", "frame": frame, "timeSeconds": frame / 30.0})
    record["result"]["checks"] = checks
    record["result"]["evidence"] = catalog

    requested, rendered = _render_requests(monkeypatch, record, max_images=8)
    decoded = _decoded(requested)
    assert len(decoded) == 8
    # 全部 5 张真实 motion 违规主图必须完整保留，剩余 3 个名额再分给 unable 诊断图
    for frame in range(10, 15):
        assert ("side", frame) in decoded
    assert sum(1 for _, frame in decoded if frame >= 100) == 3
    for frame in range(10, 15):
        assert f"第{frame}帧（图片数量已达上限" not in rendered

    # 直接校验 prioritize_evidence：同级桶内 violation 及配套 reference 均优先于 diagnostic
    from core.reporting.evidence_selection import prioritize_evidence

    model = build_report_model(record)
    ordered = prioritize_evidence(
        [
            selected
            for check in [*model.candidate_checks, *model.unable_checks]
            for selected in select_evidence(check, model.evidence_catalog)
        ]
    )
    top8_ids = [item.check_id for item in ordered[:8]]
    for number in range(5):
        assert f"front_straight:motion:front:issue{number}" in top8_ids


def test_engine_and_selection_pick_peak_deviation_frame_over_entry_edge():
    """过程违规规则标记最大偏离峰值代表帧，select_evidence 优先将其排在首位。"""
    from core.evaluation.rules.engine import evaluate_rules
    from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleProfile, RuleSpec

    vals = np.array([0.1, 0.1, 0.35, 0.50, 0.65, 0.90, 0.45, 0.40])
    bad = vals > 0.30
    spec = RuleSpec(
        "peak_rule",
        "峰值偏离测试",
        lambda *_a: (bad.copy(), np.ones(8, dtype=bool), {"偏离度": (vals.copy(), "单位")}),
        (11,),
        "side",
        "front_straight:motion",
        PhaseVerdict(3, 0.5, 0.3),
    )
    outcome = evaluate_rules(
        np.zeros((8, 33, 4)),
        np.ones((8, 33), dtype=bool),
        RuleProfile("p", (spec,)),
        context=RuleContext(
            "side",
            "front_straight",
            phase_windows={"front_straight:motion": np.arange(8)},
            baseline=np.arange(3),
        ),
    )[0]
    assert outcome.state == "violation"
    rep_items = [item for item in outcome.evidence_instances if item.representative]
    assert len(rep_items) == 1 and rep_items[0].frame == 5

    record = {
        "id": "r" * 32,
        "action": "front_straight",
        "stance": "left",
        "result": {
            "schemaVersion": 1,
            "checks": [
                {
                    "id": "front_straight:motion:rear:guard_elbow",
                    "segment": "front_straight",
                    "phase": "motion",
                    "phaseLabel": "动作过程",
                    "code": "guard_elbow",
                    "name": "抬肘",
                    "bodyPart": "后手",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "疑似问题",
                    "evidence": ["side:2", "side:5", "side:7"],
                    "evidenceDetails": [
                        {
                            "ref": f"side:{f}",
                            "checkId": "front_straight:motion:rear:guard_elbow",
                            "phase": "motion",
                            "phaseLabel": "动作过程",
                            "view": "side",
                            "highlightJoints": [12, 14, 16],
                            "purpose": "violation",
                            "weight": 1.0,
                            **({"representative": True} if f == 5 else {}),
                        }
                        for f in (2, 5, 7)
                    ],
                }
            ],
            "evidence": [
                {"id": f"side:{f}", "view": "side", "frame": f, "timeSeconds": f / 30.0}
                for f in (2, 5, 7)
            ],
        },
    }
    model = build_report_model(record)
    picked = select_evidence(model.all_checks[0], model.evidence_catalog)
    assert picked[0].ref == "side:5"


def test_budget_prioritizes_distinct_segments_and_renders_cards_in_reading_order(monkeypatch):
    """有限图额按 segment 分开计数防前/后手互抢，且渲染每张卡时仍恢复正侧阅读序。"""
    record = _record_with_evidence(grouped=True)
    front_1 = deepcopy(record["result"]["checks"][0])
    front_1.update(
        id="front_straight:motion:rear:guard_elbow",
        segment="front_straight",
        segmentLabel="前手直拳",
        evidence=["front:10", "side:10"],
    )
    front_1["evidenceDetails"] = [
        {**d, "checkId": front_1["id"], "segment": "front_straight"}
        for d in front_1["evidenceDetails"]
        if d["ref"] in {"front:10", "side:10"}
    ]
    front_2 = deepcopy(front_1)
    front_2.update(
        id="front_straight:motion:rear:guard_back",
        code="guard_back",
        evidence=["front:11", "side:11"],
    )
    for d in front_2["evidenceDetails"]:
        d.update(ref=d["ref"].replace(":10", ":11"), checkId=front_2["id"])
    rear_1 = deepcopy(front_1)
    rear_1.update(
        id="rear_straight:motion:front:guard_elbow",
        segment="rear_straight",
        segmentLabel="后手直拳",
        evidence=["front:20", "side:20"],
    )
    for d in rear_1["evidenceDetails"]:
        d.update(ref=d["ref"].replace(":10", ":20"), checkId=rear_1["id"], segment="rear_straight")
    record["result"]["checks"] = [front_1, front_2, rear_1]

    model = build_report_model(record)
    ordered = prioritize_evidence(
        [
            selected
            for check in model.candidate_checks
            for selected in select_evidence(check, model.evidence_catalog)
        ]
    )
    assert [(item.segment, item.view) for item in ordered[:2]] == [
        ("front_straight", "side"),
        ("rear_straight", "side"),
    ]
    requested, rendered = _render_requests(monkeypatch, record, max_images=2)
    assert _decoded(requested) == [("side", 10), ("side", 20)]
    assert rendered.index(
        "前手直拳 · 动作过程 · 正面观测画面 · 0.333s · 第10帧（图片数量已达上限"
    ) < rendered.index("前手直拳 · 动作过程 · 侧面问题依据 · 0.333s · 第10帧")
