# -*- coding: utf-8 -*-
"""动作规则标准中文文案与名称按生效 FeedbackConfig 动态渲染测试。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from core.evaluation import (
    RULE_THRESHOLD_SPECS,
    ExamScoringConfig,
    FeedbackConfig,
    build_checks,
    catalog_checks,
    compare_dual_streams,
    evaluate_series,
    judge_views,
    rule_profile,
    save_rule_threshold_overrides,
    score_exam,
    select_practice_checks,
    series_from_raw,
    threshold_spec,
)
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.rule_definitions import resolve_blueprint, resolve_rule
from core.evaluation.rules.rule_descriptions import RULES, render_rule_meta
from core.evaluation.rules.rule_targets import effective_rule_params, metric_target_text
from core.evaluation.rules.segment_blueprints import SEGMENT_CHECK_BLUEPRINTS
from core.evaluation.rules.spec import RuleContext
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.evaluation.scoring import freeze_exam_rule_config
from tests import golden_harness as H
from tests.test_exam_rule_snapshot import _tilted_punch_series
from tests.test_rule_thresholds import _base_stance_pose, _front_stance_pose

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"
FORBIDDEN_JARGON = ("躯干长", "正交机位", "垂向位置", "归一肩宽比", "锁定角")
COLLOQUIAL_ESTIMATES = (
    "约三分之一",
    "约一拳高",
    "约五分之一",
    "约一成",
    "约半个上身长",
    "四分之一上身长",
    "五分之一上身长",
    "约一拳距离",
    "约半拳余量",
    "约 60°",
    "约 135°",
)


def _index_by_id(checks: list[dict]) -> dict[str, dict]:
    return {item["id"]: item for item in checks}


def test_default_catalog_has_zero_jargon_zero_colloquial_estimates_and_48_standards() -> None:
    left = catalog_checks("left")
    right = catalog_checks("right")
    assert len(left) == 144
    assert len(right) == 144
    assert catalog_checks("left", cfg=FeedbackConfig()) == left

    for item in (*left, *right):
        text = f"{item['name']} {item['standard']}"
        assert item["standard"].count("；判定：") == 1, (
            f"{item['id']} 非两段式标准: {item['standard']}"
        )
        for term in FORBIDDEN_JARGON:
            assert term not in text, f"{item['id']} 含禁用黑话 {term!r}: {text}"
        for est in COLLOQUIAL_ESTIMATES:
            assert est not in text, f"{item['id']} 含静态口语估算 {est!r}: {text}"

    left_standards = {item["standard"] for item in left}
    right_standards = {item["standard"] for item in right}
    assert left_standards == right_standards
    assert len(left_standards) == 48

    defaults = FeedbackConfig()
    for code, expected in RULES.items():
        assert render_rule_meta(code) == expected
        assert render_rule_meta(code, defaults) == expected


def test_representative_thresholds_render_dynamically_without_cross_talk() -> None:
    default_by_id = _index_by_id(catalog_checks("left"))

    # 1) stance_elbow_min + stance_elbow_max：名称、标准文案与 parameterOverrides 同步更新
    cfg_elbow = FeedbackConfig(stance_elbow_min=85.0, stance_elbow_max=130.0)
    elbow_chk = _index_by_id(build_checks("stance", "left", cfg=cfg_elbow))[
        "stance:start:front:stance_elbow"
    ]
    assert elbow_chk["name"] == "前手肘角不在85°～130°"
    assert "前手肘角保持在 85°～130°" in elbow_chk["standard"]
    assert elbow_chk["parameterOverrides"] == {
        "stance_elbow_min": 85.0,
        "stance_elbow_max": 130.0,
    }

    # 1b) stance_rear_guard_max：标准文案与 parameterOverrides 同步更新
    cfg_rear = FeedbackConfig(stance_rear_guard_max=0.38)
    rear_chk = _index_by_id(build_checks("stance", "left", cfg=cfg_rear))[
        "stance:start:rear:stance_rear_guard"
    ]
    assert "0.38 倍上身长" in rear_chk["standard"]
    assert rear_chk["parameterOverrides"]["stance_rear_guard_max"] == pytest.approx(0.38)

    # 2) stance_knee_max：实战式与拳法共享段同步更新
    cfg_knee = FeedbackConfig(stance_knee_max=172.0)
    for action, cid in (
        ("stance", "stance:start::stance_knee"),
        ("rear_hook", "rear_hook:motion::stance_knee"),
    ):
        chk = _index_by_id(build_checks(action, "left", cfg=cfg_knee))[cid]
        assert "172°" in chk["standard"]
        assert "179°" not in chk["standard"]
        assert chk["parameterOverrides"]["stance_knee_max"] == 172.0

    # 3) stance_torso_frontal_ratio：同步显示换算后的侧身角度与肩宽比
    ratio_25 = threshold_spec("stance_torso_frontal_ratio").from_display(25.0)
    cfg_torso = FeedbackConfig(stance_torso_frontal_ratio=ratio_25)
    torso_chk = _index_by_id(build_checks("stance", "left", cfg=cfg_torso))[
        "stance:start::stance_torso"
    ]
    assert f"{ratio_25:.2f} 倍" in torso_chk["standard"]
    assert "约侧身 ≥ 25°" in torso_chk["standard"]
    assert torso_chk["parameterOverrides"]["stance_torso_frontal_ratio"] == pytest.approx(ratio_25)

    # 4) elbow_raise / punch_elbow_raise：负值、零值、正值三态均自然表达且零负红线
    cfg_raise_below = FeedbackConfig(elbow_raise=-0.12, punch_elbow_raise=-0.05)
    by_raise = _index_by_id(catalog_checks("left", cfg=cfg_raise_below))
    assert (
        "肘在肩下距离 ≥ 0.12 倍上身长"
        in by_raise["front_straight:motion:rear:guard_elbow"]["standard"]
    )
    assert (
        "起动前肘在肩下距离 ≥ 0.05 倍上身长"
        in by_raise["rear_straight:prepare:rear:punch_preelbow"]["standard"]
    )

    cfg_raise_zero = FeedbackConfig(elbow_raise=0.0, punch_elbow_raise=0.0)
    by_zero = _index_by_id(catalog_checks("left", cfg=cfg_raise_zero))
    assert (
        "肘在肩下距离 ≥ 0 倍上身长（不高于肩）"
        in by_zero["front_straight:motion:rear:guard_elbow"]["standard"]
    )
    assert (
        "起动前肘在肩下距离 ≥ 0 倍上身长（不高于肩）"
        in by_zero["rear_straight:prepare:rear:punch_preelbow"]["standard"]
    )

    cfg_raise_above = FeedbackConfig(elbow_raise=0.06, punch_elbow_raise=0.08)
    by_above = _index_by_id(catalog_checks("left", cfg=cfg_raise_above))
    guard_above_std = by_above["front_straight:motion:rear:guard_elbow"]["standard"]
    pre_above_std = by_above["rear_straight:prepare:rear:punch_preelbow"]["standard"]
    assert "肘至多高于肩 0.06 倍上身长" in guard_above_std and "-0.06" not in guard_above_std
    assert "起动前肘至多高于肩 0.08 倍上身长" in pre_above_std and "-0.08" not in pre_above_std

    # 5) shoulder_height vs hook_shoulder_height：直拳齐肩与摆拳齐肩互不串扰
    cfg_sh = FeedbackConfig(shoulder_height=0.22)
    by_sh = _index_by_id(catalog_checks("left", cfg=cfg_sh))
    assert "0.22 倍" in by_sh["rear_straight:finish:rear:shoulder_level"]["standard"]
    assert (
        by_sh["rear_hook:finish:rear:shoulder_level"]["standard"]
        == default_by_id["rear_hook:finish:rear:shoulder_level"]["standard"]
    )
    assert by_sh["rear_hook:finish:rear:shoulder_level"]["parameterOverrides"][
        "shoulder_height"
    ] == pytest.approx(0.20)

    cfg_hook_sh = FeedbackConfig(hook_shoulder_height=0.26)
    by_hook_sh = _index_by_id(catalog_checks("left", cfg=cfg_hook_sh))
    assert "0.26 倍" in by_hook_sh["rear_hook:finish:rear:shoulder_level"]["standard"]
    assert (
        by_hook_sh["rear_straight:finish:rear:shoulder_level"]["standard"]
        == default_by_id["rear_straight:finish:rear:shoulder_level"]["standard"]
    )
    assert by_hook_sh["rear_straight:finish:rear:shoulder_level"]["parameterOverrides"][
        "shoulder_height"
    ] == pytest.approx(0.17)

    # 6) kick_guard_drop_side vs kick_guard_drop_front vs guard_shoulder_drop：三者独立拆分、互不串扰
    cfg_drop_side = FeedbackConfig(kick_guard_drop_side=0.40)
    by_ds = _index_by_id(catalog_checks("left", cfg=cfg_drop_side))
    f_kick_ds = by_ds["front_low_kick:finish:rear:guard_shoulder"]
    r_kick_ds = by_ds["rear_low_kick:finish:front:guard_shoulder"]
    assert f_kick_ds["parameterOverrides"]["guard_shoulder_drop"] == pytest.approx(0.40)
    assert r_kick_ds["parameterOverrides"]["guard_shoulder_drop"] == pytest.approx(0.25)
    assert "前低鞭腿" in f_kick_ds["standard"] and "0.40 倍上身长" in f_kick_ds["standard"]
    assert "0.25" not in f_kick_ds["standard"]
    assert (
        r_kick_ds["standard"]
        == default_by_id["rear_low_kick:finish:front:guard_shoulder"]["standard"]
    )
    assert (
        by_ds["front_straight:finish:rear:guard_shoulder"]["standard"]
        == default_by_id["front_straight:finish:rear:guard_shoulder"]["standard"]
    )

    cfg_drop_front = FeedbackConfig(kick_guard_drop_front=0.28)
    by_df = _index_by_id(catalog_checks("left", cfg=cfg_drop_front))
    f_kick_df = by_df["front_low_kick:finish:rear:guard_shoulder"]
    r_kick_df = by_df["rear_low_kick:finish:front:guard_shoulder"]
    assert f_kick_df["parameterOverrides"]["guard_shoulder_drop"] == pytest.approx(0.35)
    assert r_kick_df["parameterOverrides"]["guard_shoulder_drop"] == pytest.approx(0.28)
    assert "后低鞭腿" in r_kick_df["standard"] and "0.28 倍上身长" in r_kick_df["standard"]
    assert "0.35" not in r_kick_df["standard"]
    assert (
        f_kick_df["standard"]
        == default_by_id["front_low_kick:finish:rear:guard_shoulder"]["standard"]
    )
    assert (
        by_df["front_straight:finish:rear:guard_shoulder"]["standard"]
        == default_by_id["front_straight:finish:rear:guard_shoulder"]["standard"]
    )

    cfg_drop_punch = FeedbackConfig(guard_shoulder_drop=0.12)
    by_dp = _index_by_id(catalog_checks("left", cfg=cfg_drop_punch))
    assert "0.12 倍" in by_dp["front_straight:finish:rear:guard_shoulder"]["standard"]
    assert (
        by_dp["front_low_kick:finish:rear:guard_shoulder"]["standard"]
        == default_by_id["front_low_kick:finish:rear:guard_shoulder"]["standard"]
    )
    assert (
        by_dp["rear_low_kick:finish:front:guard_shoulder"]["standard"]
        == default_by_id["rear_low_kick:finish:front:guard_shoulder"]["standard"]
    )

    # 7) punch_recovery vs kick_guard_jaw_dist：直摆护颚与踢腿护颚互不串扰
    cfg_jaw = FeedbackConfig(kick_guard_jaw_dist=0.42)
    by_jaw = _index_by_id(catalog_checks("left", cfg=cfg_jaw))
    assert "0.42 倍" in by_jaw["rear_low_kick:finish:front:guard_jaw"]["standard"]
    assert "0.34 倍" in by_jaw["rear_straight:finish:front:guard_jaw"]["standard"]

    # 8) 时长、百分比与精细低头阈值
    cfg_misc = FeedbackConfig(
        punch_unrecovered_hold_seconds=0.60,
        hip_turn_width_ratio=0.75,
        head_down_drop=0.05,
    )
    by_misc = _index_by_id(catalog_checks("left", cfg=cfg_misc))
    assert "0.60 秒" in by_misc["front_straight:motion:front:punch_unrecovered"]["standard"]
    assert "75%" in by_misc["front_straight:finish:front:hip_turn"]["standard"]
    assert "75%" in by_misc["rear_straight:finish:rear:hip_turn"]["standard"]
    assert "0.05 倍" in by_misc["front_low_kick:finish::head_down"]["standard"]


def test_all_48_thresholds_propagate_through_all_catalog_and_resolve_apis() -> None:
    base_catalog = _index_by_id(catalog_checks("left"))
    for spec in RULE_THRESHOLD_SPECS:
        mid = 0.5 * (spec.min_display + spec.max_display)
        candidate_display = (
            mid if abs(mid - spec.to_display(spec.default_internal)) > 1e-3 else spec.min_display
        )
        custom_internal = spec.from_display(candidate_display)
        if spec.key == "stance_knee_max" and custom_internal >= 180.0:
            custom_internal = 172.0
        cfg = FeedbackConfig(**{spec.key: custom_internal})
        updated = _index_by_id(catalog_checks("left", cfg=cfg))
        changed_stds = [
            cid for cid, chk in updated.items() if chk["standard"] != base_catalog[cid]["standard"]
        ]
        assert changed_stds, f"阈值 {spec.key} 修改后未触发任何标准文案动态变化"
        for item in updated.values():
            for term in FORBIDDEN_JARGON:
                assert term not in item["standard"]

    # 验证 resolve_blueprint / resolve_rule / select_practice_checks / rule_profile 一致透传 cfg
    cfg = FeedbackConfig(stance_elbow_min=85.0, stance_elbow_max=130.0)
    bp = next(
        b
        for b in SEGMENT_CHECK_BLUEPRINTS["stance"]
        if b.code == "stance_elbow" and b.phase == "start"
    )
    resolved_bp = resolve_blueprint("stance", bp, "left", cfg=cfg)
    assert resolved_bp.name == "前手肘角不在85°～130°"
    assert "85°～130°" in resolved_bp.standard

    enabled, _, _ = select_practice_checks("stance", "left", cfg=cfg)
    stance_elbow_dict = _index_by_id(enabled)["stance:start:front:stance_elbow"]
    assert stance_elbow_dict["name"] == resolved_bp.name
    assert stance_elbow_dict["standard"] == resolved_bp.standard

    resolved_rule = resolve_rule(stance_elbow_dict, "left", cfg=cfg)
    assert resolved_rule.name == resolved_bp.name
    assert resolved_rule.standard == resolved_bp.standard

    profile = rule_profile("stance", "left", cfg)
    elbow_spec = next(r for r in profile.rules if r.code == "stance:start:front:stance_elbow")
    assert elbow_spec.title == "前手肘角不在85°～130°"


def test_end_to_end_practice_judge_exam_and_dual_sync_dynamic_text(tmp_path: Path) -> None:
    # 构造 120° 肘角 + 约 25° 侧身肩宽（默认通过，收紧到 max=110° 判违规）
    n = 20
    front_lm = np.repeat(_front_stance_pose()[None], n, axis=0).astype(float)
    side_lm = np.repeat(_base_stance_pose()[None], n, axis=0).astype(float)
    side_lm[:, 11, :2] = (0.5, 0.3)
    side_lm[:, 13, :2] = (0.6, 0.4)
    side_lm[:, 15, :2] = (
        0.6 + 0.15 * np.cos(np.deg2rad(15.0)),
        0.4 - 0.15 * np.sin(np.deg2rad(15.0)),
    )
    meta = {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}
    views = {
        "front": series_from_raw(front_lm, meta),
        "side": series_from_raw(side_lm, meta),
    }

    custom_cfg = FeedbackConfig(stance_elbow_min=85.0, stance_elbow_max=110.0)
    practice_res = evaluate_series("stance", "left", views, custom_cfg)
    elbow_chk = _index_by_id(practice_res["checks"])["stance:start:front:stance_elbow"]
    assert elbow_chk["status"] == "candidate"
    assert elbow_chk["name"] == "前手肘角不在85°～110°"
    assert "85°～110°" in elbow_chk["standard"]
    assert elbow_chk["parameterOverrides"] == {
        "stance_elbow_min": 85.0,
        "stance_elbow_max": 110.0,
    }

    judged = judge_views(views, "stance", "left", custom_cfg)
    judged_elbow = next(
        c for c in judged["side"][0] if c.check_id == "stance:start:front:stance_elbow"
    )
    assert judged_elbow.state == "violation"
    assert judged_elbow.name == "前手肘角不在85°～110°"

    # Exam：冻结的 rule_config 透传到 fuse_exam_view_checks -> exam_scoring["actions"][0]["checks"]
    front_s = _tilted_punch_series("front")
    side_s = _tilted_punch_series("side", tilt_dx=0.08)
    exam_cfg = freeze_exam_rule_config(
        ExamScoringConfig(actions=("front_straight",), stance="left", scoring_mode="rules_only"),
        rule_cfg=FeedbackConfig(
            trunk_sagittal_lean_angle=45.0, stance_elbow_min=85.0, stance_elbow_max=130.0
        ),
    )
    exam_res = score_exam(
        tmp_path / "front.mp4",
        tmp_path / "side.mp4",
        exam_cfg,
        raw_series=lambda v, **_k: front_s if "front" in Path(v).name else side_s,
        stop_evt=Event(),
    )
    assert exam_res.exam_scoring is not None
    exam_checks = {c["check_id"]: c for c in exam_res.exam_scoring["actions"][0]["checks"]}
    assert exam_checks["stance:start:front:stance_elbow"]["name"] == "前手肘角不在85°～130°"
    assert "85°～130°" in exam_checks["stance:start:front:stance_elbow"]["standard"]
    assert "45°" in exam_checks["front_straight:finish::trunk_lean_sagittal"]["standard"]
    assert exam_checks["front_straight:finish::trunk_lean_sagittal"]["effective_status"] == "pass"

    # Dual / Batch：保存自定义阈值到隔离的 feedback_config.json 后，compare_dual_streams 同步渲染动态 name
    save_rule_threshold_overrides({"stance_elbow_min": 85.0, "stance_elbow_max": 130.0})
    H.clear_registry()
    H.register_video("dyn://front.mp4", front_s.landmarks, fps=30.0, width=720, height=720)
    H.register_video("dyn://side.mp4", side_s.landmarks, fps=30.0, width=720, height=720)
    try:
        with H.replay_context():
            dual_res = compare_dual_streams(
                FIXTURES / "front_template.npz",
                FIXTURES / "side_template.npz",
                "dyn://front.mp4",
                "dyn://side.mp4",
                pose_variant="full",
                enable_rules=True,
                rule_action="stance",
            )
    finally:
        H.clear_registry()
    assert dual_res.side_rule_checks is not None
    dual_elbow = next(
        c for c in dual_res.side_rule_checks if c.check_id == "stance:start:front:stance_elbow"
    )
    assert dual_elbow.name == "前手肘角不在85°～130°"

    # 显式传入 rule_cfg 时优先生效
    with H.replay_context():
        H.register_video("dyn://front2.mp4", front_s.landmarks, fps=30.0, width=720, height=720)
        H.register_video("dyn://side2.mp4", side_s.landmarks, fps=30.0, width=720, height=720)
        try:
            dual_explicit = compare_dual_streams(
                FIXTURES / "front_template.npz",
                FIXTURES / "side_template.npz",
                "dyn://front2.mp4",
                "dyn://side2.mp4",
                pose_variant="full",
                enable_rules=True,
                rule_action="stance",
                rule_cfg=replace(FeedbackConfig(), stance_elbow_min=78.0, stance_elbow_max=142.0),
            )
        finally:
            H.clear_registry()
    assert dual_explicit.side_rule_checks is not None
    explicit_elbow = next(
        c for c in dual_explicit.side_rule_checks if c.check_id == "stance:start:front:stance_elbow"
    )
    assert explicit_elbow.name == "前手肘角不在78°～142°"


def test_rule_targets_wire_all_nine_thresholds_and_elbow_raise_three_states() -> None:
    """9 项动态绑定/实战式阈值均实时同步至 rule_targets，抬肘负/零/正三态均不输出负红线。"""
    ratio_25 = threshold_spec("stance_torso_frontal_ratio").from_display(25.0)
    custom_cfg = FeedbackConfig(
        stance_elbow_min=85.0,
        stance_elbow_max=130.0,
        stance_rear_guard_max=0.38,
        stance_torso_frontal_ratio=ratio_25,
        hook_shoulder_height=0.26,
        kick_guard_drop_side=0.42,
        kick_guard_drop_front=0.28,
        kick_guard_back_side=0.40,
        kick_guard_back_front=0.22,
        kick_guard_jaw_dist=0.44,
    )
    assert metric_target_text("前手肘角", custom_cfg) == "85～130°"
    assert metric_target_text("后手肘离上身中段距离", custom_cfg) == "≤ 0.38 倍上身长"
    # P2-2：stance_torso 肩宽比目标与标准文案统一为 2 位小数，同时保留 head_down_drop 3 位小数精度
    assert metric_target_text("正面与侧面肩宽比", FeedbackConfig()) == "≤ 1.73 倍"
    assert metric_target_text("正面与侧面肩宽比", custom_cfg) == f"≤ {ratio_25:.2f} 倍"
    assert (
        metric_target_text("鼻尖相对站姿下沉量", FeedbackConfig(head_down_drop=0.035))
        == "≤ 0.035 倍上身长"
    )
    for cfg_case, expected_lim in (
        (FeedbackConfig(), "≤ 1.73 倍"),
        (custom_cfg, f"≤ {ratio_25:.2f} 倍"),
    ):
        torso_std = _index_by_id(build_checks("stance", "left", cfg=cfg_case))[
            "stance:start::stance_torso"
        ]["standard"]
        assert expected_lim in torso_std
        lm_t = np.zeros((4, 33, 4), dtype=float)
        mask_t = np.ones((4, 33), dtype=bool)
        ctx_t = RuleContext(
            view="front",
            action="stance",
            stance="left",
            phase_windows={"stance:start": np.arange(4)},
            baseline=np.arange(4),
            params=cfg_case,
            paired_torso=(np.full(4, 2.5), np.ones(4, dtype=bool)),
        )
        out_t = next(
            o
            for o in evaluate_rules(
                lm_t, mask_t, rule_profile("stance", "left", cfg_case), context=ctx_t
            )
            if o.spec.code == "stance:start::stance_torso"
        )
        assert out_t.measurements[0]["targetText"] == expected_lim
        reason_t = summarize_check_verdict(
            status=out_t.state,
            measurements=[
                {
                    "view": "front",
                    "verdictMode": out_t.verdict_mode,
                    "violationRatio": out_t.violation_ratio,
                    "values": out_t.measurements,
                    "instances": out_t.instances,
                }
            ],
        )
        assert f"要求 {expected_lim}" in reason_t
        assert "1.732" not in reason_t and "2.145" not in reason_t

    # 6 项经 param_bindings 重映射的规则均经 effective_rule_params 实时反映自定义值
    remapped_cases = (
        ("rear_hook", "rear_hook:finish:rear:shoulder_level", "拳肩高度差", "≤ 0.26 倍上身长"),
        (
            "front_low_kick",
            "front_low_kick:finish:rear:guard_shoulder",
            "护手腕掉到肩下距离",
            "≤ 0.42 倍上身长",
        ),
        (
            "rear_low_kick",
            "rear_low_kick:finish:front:guard_shoulder",
            "护手腕掉到肩下距离",
            "≤ 0.28 倍上身长",
        ),
        (
            "front_low_kick",
            "front_low_kick:finish:rear:guard_back",
            "护手肘退到身后距离",
            "≤ 0.40 倍上身长",
        ),
        (
            "rear_low_kick",
            "rear_low_kick:finish:front:guard_back",
            "护手肘退到身后距离",
            "≤ 0.22 倍上身长",
        ),
        (
            "rear_low_kick",
            "rear_low_kick:finish:front:guard_jaw",
            "护手腕离嘴边距离",
            "≤ 0.44 倍上身长",
        ),
    )
    for action, code, metric_name, expected_target in remapped_cases:
        spec = next(r for r in rule_profile(action, "left", custom_cfg).rules if r.code == code)
        ctx = RuleContext(view="side", action=action, stance="left", params=custom_cfg)
        eff = effective_rule_params(spec, ctx)
        assert metric_target_text(metric_name, eff) == expected_target

    # 抬肘负/零/正三态 targetText 与 summarize_check_verdict 无负红线
    for metric_name, field_name in (
        ("肘在肩下距离", "elbow_raise"),
        ("起动前肘在肩下距离", "punch_elbow_raise"),
    ):
        assert (
            metric_target_text(metric_name, FeedbackConfig(**{field_name: -0.14}))
            == "≥ 0.14 倍上身长"
        )
        assert (
            metric_target_text(metric_name, FeedbackConfig(**{field_name: 0.0}))
            == "≥ 0 倍上身长，不高于肩"
        )
        pos_target = metric_target_text(metric_name, FeedbackConfig(**{field_name: 0.06}))
        assert pos_target == "肘至多高于肩 0.06 倍上身长"
        assert "-0.06" not in pos_target

    reason = summarize_check_verdict(
        status="candidate",
        measurements=[
            {
                "view": "side",
                "verdictMode": "frame_ratio",
                "violationRatio": 0.8,
                "values": [
                    {
                        "name": "肘在肩下距离",
                        "unit": "倍上身长",
                        "median": -0.10,
                        "verdictValue": -0.10,
                        "verdictLabel": "实测中位",
                        "targetText": metric_target_text(
                            "肘在肩下距离", FeedbackConfig(elbow_raise=0.06)
                        ),
                        "exceeded": True,
                    }
                ],
            }
        ],
    )
    assert "要求 肘至多高于肩 0.06 倍上身长" in reason
    assert "-0.06" not in reason
