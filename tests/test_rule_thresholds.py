# -*- coding: utf-8 -*-
"""48 项纯判定阈值目录、反直觉换算、差量持久化、蓝图动态绑定与隔离回归。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
import json
import math
from pathlib import Path

import numpy as np
import pytest

from core.evaluation import (
    RULE_THRESHOLD_DEFAULTS,
    RULE_THRESHOLD_SPECS,
    FeedbackConfig,
    customized_rule_thresholds,
    default_threshold,
    diff_rule_thresholds,
    evaluate_series,
    feedback_config_path,
    format_threshold_display,
    judge_view,
    load_feedback_config,
    reset_rule_threshold_overrides,
    rule_profile,
    save_rule_threshold_overrides,
    series_from_raw,
    threshold_groups,
    threshold_spec,
    validate_rule_threshold_values,
)
from core.evaluation.action_catalog import ACTION_DEFINITIONS
from core.evaluation.measures.feet import (
    STEP_SIDE_VIEW_PROJECTION_RATIO,
    measure_step_feet_together,
)
from core.evaluation.paired_torso import paired_torso_check, paired_torso_measurements
from core.evaluation.rules import feedback_config as feedback_config_mod
from core.evaluation.rules import rule_descriptions as rule_descriptions_mod
from core.evaluation.rules import rule_targets as rule_targets_mod
from core.evaluation.rules.rule_definitions import CheckBlueprint, resolve_blueprint
from core.evaluation.rules.sanda_v5 import default_front_weights
from core.evaluation.rules.segment_blueprints import SEGMENT_CHECK_BLUEPRINTS
from core.evaluation.rules.spec import RuleContext
from core.pose.landmarks import L_HEEL, L_SHOULDER, R_HEEL, R_SHOULDER


def _base_stance_pose() -> np.ndarray:
    """构造面向 +x 的左式实战式合成 Pose33 帧（肩胯高 0.30）。"""
    pose = np.zeros((33, 4), np.float32)
    pose[:, :2] = (0.5, 0.5)
    pose[:, 3] = 1.0
    pose[0, :2] = (0.56, 0.2)
    pose[[9, 10], :2] = [(0.54, 0.23), (0.54, 0.23)]
    pose[[11, 12], :2] = (0.5, 0.3)
    pose[[13, 14], :2] = (0.53, 0.42)
    pose[[15, 16], :2] = (0.55, 0.28)
    pose[[23, 24], :2] = (0.5, 0.6)
    pose[[25, 26], :2] = (0.5, 0.75)
    pose[[27, 28], :2] = (0.5, 0.9)
    pose[[29, 30], :2] = (0.49, 0.92)
    pose[[31, 32], :2] = (0.52, 0.92)
    return pose


def _front_stance_pose() -> np.ndarray:
    """构造正面左右对称站姿（肩宽 0.20、躯干 0.30）。"""
    pose = _base_stance_pose()
    pose[0, :2] = (0.5, 0.16)
    pose[[9, 10], :2] = [(0.48, 0.2), (0.52, 0.2)]
    pose[[11, 12], :2] = [(0.4, 0.3), (0.6, 0.3)]
    pose[[13, 14], :2] = [(0.38, 0.43), (0.62, 0.43)]
    pose[[15, 16], :2] = [(0.44, 0.24), (0.56, 0.24)]
    pose[[23, 24], :2] = [(0.43, 0.6), (0.57, 0.6)]
    pose[[25, 26], :2] = [(0.42, 0.75), (0.58, 0.75)]
    pose[[27, 28], :2] = [(0.41, 0.9), (0.59, 0.9)]
    pose[[29, 30], :2] = [(0.40, 0.92), (0.60, 0.92)]
    pose[[31, 32], :2] = [(0.42, 0.93), (0.58, 0.93)]
    return pose


def test_catalog_covers_48_specs_aligned_defaults_and_plain_descriptions():
    assert len(RULE_THRESHOLD_SPECS) == 48
    keys = [spec.key for spec in RULE_THRESHOLD_SPECS]
    assert len(set(keys)) == 48

    cfg_fields = {f.name for f in fields(FeedbackConfig)}
    assert set(keys) < cfg_fields

    defaults = FeedbackConfig()
    assert defaults.stance_elbow_min == pytest.approx(80.0)
    assert defaults.stance_knee_max == pytest.approx(179.0)
    assert defaults.punch_level_deviation == pytest.approx(15.0)
    assert defaults.elbow_raise == pytest.approx(-0.18)
    assert defaults.shoulder_height == pytest.approx(0.17)
    assert defaults.hook_shoulder_height == pytest.approx(0.20)
    assert defaults.stance_elbow_max == pytest.approx(135.0)
    assert defaults.stance_rear_guard_max == pytest.approx(0.50)
    assert defaults.stance_torso_frontal_ratio == pytest.approx(math.sqrt(3.0))

    forbidden_jargon = ("躯干长", "正交机位", "垂向位置", "归一肩宽比", "锁定角")
    grouped_keys: list[str] = []
    for gid, glabel, specs in threshold_groups():
        assert gid and glabel and specs
        for spec in specs:
            grouped_keys.append(spec.key)
            assert threshold_spec(spec.key) == spec
            assert getattr(defaults, spec.key) == pytest.approx(spec.default_internal)
            disp = spec.to_display(spec.default_internal)
            assert spec.min_display - 1e-6 <= disp <= spec.max_display + 1e-6
            assert spec.label and spec.description and spec.scope_note
            for term in forbidden_jargon:
                assert term not in spec.label
                assert term not in spec.description
                assert term not in spec.scope_note

    assert grouped_keys == keys
    assert {
        "hook_shoulder_height",
        "kick_guard_drop_side",
        "kick_guard_drop_front",
        "kick_guard_back_side",
        "kick_guard_back_front",
        "kick_guard_elbow_flare",
        "kick_guard_jaw_dist",
    } <= set(keys)
    with pytest.raises(KeyError):
        threshold_spec("not_a_rule_threshold")


def test_ssot_removes_legacy_param_dicts_and_aligns_low_kick_scopes() -> None:
    for legacy_dict_name in ("PARAMS", "HOOK_GUARD_PARAMS", "HOOK_SHOULDER_PARAMS", "KICK_PARAMS"):
        assert not hasattr(rule_descriptions_mod, legacy_dict_name)
    assert not hasattr(rule_targets_mod, "BLUEPRINT_OVERRIDES")
    bp_fields = {f.name for f in fields(CheckBlueprint)}
    assert "param_overrides" not in bp_fields
    assert "standard_key" not in bp_fields

    assert isinstance(RULE_THRESHOLD_DEFAULTS, Mapping)
    assert len(RULE_THRESHOLD_DEFAULTS) == 48
    with pytest.raises(TypeError):
        RULE_THRESHOLD_DEFAULTS["stance_elbow_min"] = 0.0  # type: ignore[index]

    defaults = FeedbackConfig()
    field_defaults = {f.name: f.default for f in fields(FeedbackConfig)}
    for spec in RULE_THRESHOLD_SPECS:
        assert RULE_THRESHOLD_DEFAULTS[spec.key] == pytest.approx(spec.default_internal)
        assert default_threshold(spec.key) == pytest.approx(spec.default_internal)
        assert field_defaults[spec.key] == pytest.approx(spec.default_internal)
        assert getattr(defaults, spec.key) == pytest.approx(spec.default_internal)
    with pytest.raises(KeyError):
        default_threshold("not_a_rule_threshold")

    low_kick_actions = [k for k in ACTION_DEFINITIONS if "low_kick" in k]
    assert low_kick_actions == ["step_front_low_kick", "front_low_kick", "rear_low_kick"]
    assert "step_rear_low_kick" not in ACTION_DEFINITIONS

    forbidden_kick_phrases = ("上步后低鞭腿", "4个低鞭腿", "4 个低鞭腿", "上步前/后低鞭腿")
    for spec in RULE_THRESHOLD_SPECS:
        text = f"{spec.group_label} {spec.label} {spec.scope_note} {spec.description}"
        for phrase in forbidden_kick_phrases:
            assert phrase not in text, f"{spec.key} 含错误低鞭腿范围文案 {phrase!r}: {text}"

    for pad_key in ("pad_step_min_disp", "pad_step_overtake_max", "pad_step_pause_max"):
        assert threshold_spec(pad_key).scope_note == "仅上步前低鞭腿"
    for rear_kick_key in ("kick_guard_drop_front", "kick_guard_back_front", "kick_guard_jaw_dist"):
        assert threshold_spec(rear_kick_key).scope_note == "仅后低鞭腿"
    for shared_kick_key in (
        "kick_guard_elbow_flare",
        "head_down_drop",
        "body_lean_angle",
        "hip_turn_width_ratio",
        "kick_height_hip_margin",
        "kick_height_knee_margin",
        "foot_flexed_min_angle",
        "arm_swing_drop",
        "arm_swing_min_angle",
    ):
        assert "3个低鞭腿" in threshold_spec(shared_kick_key).scope_note


def test_six_counter_intuitive_conversions_roundtrip_and_formatting():
    cases = (
        ("elbow_raise", -0.18, 18.0, "18%"),
        ("punch_elbow_raise", -0.10, 10.0, "10%"),
        ("hip_turn_width_ratio", 0.80, 80.0, "80%"),
        ("hook_bend_tight_ratio", 0.50, 50.0, "50%"),
        ("hook_bend_straight_ratio", 0.70, 70.0, "70%"),
        ("stance_torso_frontal_ratio", math.sqrt(3.0), 30.0, "30°"),
    )
    for key, internal, expected_disp, expected_text in cases:
        spec = threshold_spec(key)
        assert spec.to_display(internal) == pytest.approx(expected_disp, abs=1e-9)
        assert spec.from_display(expected_disp) == pytest.approx(internal, abs=1e-9)
        assert format_threshold_display(spec, internal) == expected_text

    assert format_threshold_display(threshold_spec("stance_elbow_min"), 80.0) == "80°"
    assert format_threshold_display(threshold_spec("punch_recovery"), 0.34) == "0.34 倍上身长"
    assert format_threshold_display(threshold_spec("elbow_raise"), 0.10) == "-10%（高过肩部）"

    torso_spec = threshold_spec("stance_torso_frontal_ratio")
    for angle in (10.0, 22.5, 30.0, 45.0, 60.0):
        ratio = torso_spec.from_display(angle)
        assert torso_spec.to_display(ratio) == pytest.approx(angle, abs=1e-9)

    for bad_angle in (0.0, -5.0, 90.0, 120.0, float("nan")):
        with pytest.raises(ValueError):
            torso_spec.from_display(bad_angle)
    for bad_ratio in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            torso_spec.to_display(bad_ratio)


def test_validation_bounds_and_cross_constraints():
    min_payload = {s.key: s.from_display(s.min_display) for s in RULE_THRESHOLD_SPECS}
    min_payload["stance_elbow_max"] = 135.0
    min_payload["stance_width_max"] = 1.35
    assert set(validate_rule_threshold_values(min_payload)) == set(min_payload)

    max_payload = {s.key: s.from_display(s.max_display) for s in RULE_THRESHOLD_SPECS}
    max_payload["stance_elbow_min"] = 80.0
    max_payload["stance_width_min"] = 0.70
    assert set(validate_rule_threshold_values(max_payload)) == set(max_payload)

    for bad_payload in (
        {"unknown_key": 1.0},
        {"stance_elbow_min": True},
        {"stance_elbow_min": float("nan")},
        {"stance_elbow_min": 44.0},
        {"stance_elbow_max": 176.0},
        {"stance_knee_max": 180.0},
        {
            "stance_torso_frontal_ratio": threshold_spec("stance_torso_frontal_ratio").from_display(
                65.0
            )
        },
        {"stance_elbow_min": 120.0, "stance_elbow_max": 110.0},
        {"stance_width_min": 1.10, "stance_width_max": 1.00},
    ):
        with pytest.raises(ValueError):
            validate_rule_threshold_values(bad_payload)

    for bad_kw in (
        {"stance_elbow_min": 140.0},
        {"stance_elbow_max": 185.0},
        {"stance_elbow_min": 110.0, "stance_elbow_max": 110.0},
        {"stance_width_min": 1.4, "stance_width_max": 1.2},
        {"stance_torso_frontal_ratio": 0.0},
        {"stance_knee_max": 180.0},
    ):
        with pytest.raises(ValueError):
            FeedbackConfig(**bad_kw)


def test_differential_persistence_lifecycle_and_test_isolation():
    real_root = Path(feedback_config_mod.__file__).resolve().parents[3]
    cfg_path = feedback_config_path()
    assert cfg_path.parent != real_root
    assert not cfg_path.exists()
    assert customized_rule_thresholds(FeedbackConfig()) == {}

    ui_roundtrip = {
        s.key: s.from_display(round(s.to_display(s.default_internal), s.digits))
        for s in RULE_THRESHOLD_SPECS
    }
    cfg = save_rule_threshold_overrides(ui_roundtrip)
    assert customized_rule_thresholds(cfg) == {}
    assert not cfg_path.exists()

    manual_weights = default_front_weights()
    manual_weights["stance"]["stance_elbow"] = 0.35
    cfg_path.write_text(
        json.dumps({"sample_fps": 15.0, "front_weights": manual_weights}, ensure_ascii=False),
        encoding="utf-8",
    )
    saved = save_rule_threshold_overrides(
        {
            **ui_roundtrip,
            "stance_elbow_min": 75.0,
            "kick_guard_drop_side": 0.42,
        }
    )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw == {
        "sample_fps": 15.0,
        "front_weights": manual_weights,
        "stance_elbow_min": 75.0,
        "kick_guard_drop_side": 0.42,
    }
    assert saved.sample_fps == 15.0
    assert saved.front_weights["stance"]["stance_elbow"] == 0.35
    assert load_feedback_config() == saved
    assert diff_rule_thresholds(saved) == {
        "stance_elbow_min": 75.0,
        "kick_guard_drop_side": 0.42,
    }
    assert set(customized_rule_thresholds(saved)) == {"stance_elbow_min", "kick_guard_drop_side"}

    with pytest.raises(ValueError):
        save_rule_threshold_overrides({"stance_elbow_min": 10.0})
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == raw

    updated = save_rule_threshold_overrides({"hook_shoulder_height": 0.25})
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {
        "sample_fps": 15.0,
        "front_weights": manual_weights,
        "hook_shoulder_height": 0.25,
    }
    assert updated.stance_elbow_min == 80.0
    assert updated.hook_shoulder_height == 0.25

    reset_with_manual = reset_rule_threshold_overrides()
    assert reset_with_manual.hook_shoulder_height == 0.20
    assert reset_with_manual.sample_fps == 15.0
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {
        "sample_fps": 15.0,
        "front_weights": manual_weights,
    }

    cfg_path.unlink()
    save_rule_threshold_overrides({"stance_elbow_max": 145.0})
    assert cfg_path.is_file()
    reset_clean = reset_rule_threshold_overrides()
    assert reset_clean == FeedbackConfig()
    assert not cfg_path.exists()
    assert customized_rule_thresholds(None) == {}


def test_previously_overridden_and_hardcoded_rules_honor_live_config():
    # 1) 实战式肘角上下限 & 后手肘贴身距离：真实判别路径（judge_view）动态生效
    lm_stance = np.repeat(_base_stance_pose()[None], 20, axis=0).astype(float)
    # 前手 120° 向前架起护位（肩 (0.5, 0.3) -> 肘 (0.6, 0.4) -> 腕向右上方抬起成 120°）
    lm_stance[:, 11, :2], lm_stance[:, 13, :2] = (0.5, 0.3), (0.6, 0.4)
    lm_stance[:, 15, :2] = (
        0.6 + 0.15 * math.cos(math.radians(15.0)),
        0.4 - 0.15 * math.sin(math.radians(15.0)),
    )
    # 后手肘离肩胯中点约 0.35 倍上身长（默认 <=0.50 通过；收紧到 0.30 违规）
    lm_stance[:, 12, :2] = (0.5, 0.3)
    lm_stance[:, 24, :2] = (0.5, 0.6)
    lm_stance[:, 14, :2] = (0.5 - 0.105, 0.45)
    series_stance = series_from_raw(
        lm_stance, {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}
    )

    checks_default, _ = judge_view(series_stance, "side", "stance", "left", FeedbackConfig())
    by_code = {c.code: c for c in checks_default}
    assert by_code["stance_elbow"].state == "pass"

    checks_tight, _ = judge_view(
        series_stance,
        "side",
        "stance",
        "left",
        FeedbackConfig(stance_elbow_max=110.0),
    )
    assert {c.code: c for c in checks_tight}["stance_elbow"].state == "violation"

    checks_rear_tight, _ = judge_view(
        series_stance,
        "front",
        "stance",
        "left",
        FeedbackConfig(stance_rear_guard_max=0.30),
    )
    assert {c.code: c for c in checks_rear_tight}["stance_rear_guard"].state == "violation"

    # 2) stance_knee_max 在摆拳中不再被 PARAMS 覆写死锁为 179°
    lm_hook = np.repeat(_base_stance_pose()[None], 4, axis=0).astype(float)
    knee_rad = np.deg2rad(172.0)
    for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
        lm_hook[:, hip, :2], lm_hook[:, knee, :2] = (0.5, 0.6), (0.5, 0.75)
        lm_hook[:, ankle, :2] = (0.5 + 0.15 * np.sin(knee_rad), 0.75 - 0.15 * np.cos(knee_rad))
    hook_profile = rule_profile("rear_hook", "left", FeedbackConfig())
    knee_rule = next(r for r in hook_profile.rules if r.code == "rear_hook:motion::stance_knee")
    ctx_default = RuleContext(
        view="side", action="rear_hook", stance="left", params=FeedbackConfig()
    )
    ctx_tight_knee = RuleContext(
        view="side",
        action="rear_hook",
        stance="left",
        params=FeedbackConfig(stance_knee_max=165.0),
    )
    mask = np.ones(lm_hook.shape[:2], bool)
    assert not knee_rule.check(lm_hook, mask, lm_hook, mask, ctx_default)[0].any()
    assert knee_rule.check(lm_hook, mask, lm_hook, mask, ctx_tight_knee)[0].all()

    # 3) 摆拳齐肩与直拳齐肩彻底解耦：互不干扰
    lm_sh = np.repeat(_base_stance_pose()[None], 4, axis=0).astype(float)
    lm_sh[:, 12, :2] = (0.5, 0.30)
    lm_sh[:, 24, :2] = (0.5, 0.60)
    lm_sh[:, 16, :2] = (0.5, 0.354)  # |height| = 0.18 (>0.17 直拳错, <=0.20 摆拳对)
    hook_lvl = next(
        r
        for r in rule_profile("rear_hook", "left", FeedbackConfig()).rules
        if r.code == "rear_hook:finish:rear:shoulder_level"
    )
    straight_lvl = next(
        r
        for r in rule_profile("rear_straight", "left", FeedbackConfig()).rules
        if r.code == "rear_straight:finish:rear:shoulder_level"
    )
    assert not hook_lvl.check(lm_sh, mask, lm_sh, mask, ctx_default)[0].any()
    assert straight_lvl.check(lm_sh, mask, lm_sh, mask, ctx_default)[0].all()

    ctx_hook_tight = RuleContext(
        view="any",
        action="rear_hook",
        stance="left",
        params=FeedbackConfig(hook_shoulder_height=0.12, shoulder_height=0.30),
    )
    assert hook_lvl.check(lm_sh, mask, lm_sh, mask, ctx_hook_tight)[0].all()
    assert not straight_lvl.check(lm_sh, mask, lm_sh, mask, ctx_hook_tight)[0].any()

    hook_bp = next(
        bp for bp in SEGMENT_CHECK_BLUEPRINTS["rear_hook"] if bp.code == "shoulder_level"
    )
    resolved_hook = resolve_blueprint(
        "rear_hook", hook_bp, "left", cfg=FeedbackConfig(hook_shoulder_height=0.12)
    )
    assert resolved_hook.parameter_overrides["shoulder_height"] == pytest.approx(0.12)

    # 4) 踢腿护手变体参数（前/后低鞭腿掉肩、后拉、护颚）不再被 KICK_PARAMS 静默覆写
    lm_kick = np.repeat(_base_stance_pose()[None], 6, axis=0).astype(float)
    lm_kick[:, 0, :2] = (0.56, 0.15)
    lm_kick[:, [9, 10], :2] = [(0.54, 0.19), (0.54, 0.19)]
    lm_kick[:, 12, :2] = (0.5, 0.30)
    lm_kick[:, 24, :2] = (0.5, 0.60)
    lm_kick[:, 14, :2] = (0.35, 0.42)  # 后肘在肩后 0.50*torso（>0.32, <0.80）
    lm_kick[:, 16, :2] = (0.55, 0.39)  # 后腕低于肩 0.30*torso（<=0.35 对，>0.20 错）
    lm_kick[:, 15, :2] = (0.45, 0.28)  # 前腕距嘴约 0.42*torso（>0.34, <0.60）
    kick_mask = np.ones(lm_kick.shape[:2], bool)

    front_kick_rules = {
        r.code: r for r in rule_profile("front_low_kick", "left", FeedbackConfig()).rules
    }
    rear_kick_rules = {
        r.code: r for r in rule_profile("rear_low_kick", "left", FeedbackConfig()).rules
    }
    ctx_k_default = RuleContext(
        view="side", action="front_low_kick", stance="left", params=FeedbackConfig()
    )
    ctx_k_custom = RuleContext(
        view="side",
        action="front_low_kick",
        stance="left",
        params=FeedbackConfig(
            kick_guard_back_side=0.80,
            kick_guard_drop_side=0.20,
            kick_guard_jaw_dist=0.60,
        ),
    )
    f_gb = front_kick_rules["front_low_kick:finish:rear:guard_back"]
    f_gs = front_kick_rules["front_low_kick:finish:rear:guard_shoulder"]
    r_gj = rear_kick_rules["rear_low_kick:finish:front:guard_jaw"]
    assert f_gb.check(lm_kick, kick_mask, lm_kick, kick_mask, ctx_k_default)[0].all()
    assert not f_gb.check(lm_kick, kick_mask, lm_kick, kick_mask, ctx_k_custom)[0].any()
    assert not f_gs.check(lm_kick, kick_mask, lm_kick, kick_mask, ctx_k_default)[0].any()
    assert f_gs.check(lm_kick, kick_mask, lm_kick, kick_mask, ctx_k_custom)[0].all()
    assert r_gj.check(lm_kick, kick_mask, lm_kick, kick_mask, ctx_k_default)[0].all()
    assert not r_gj.check(lm_kick, kick_mask, lm_kick, kick_mask, ctx_k_custom)[0].any()


def test_stance_torso_frontal_ratio_decoupled_from_step_feet_together():
    assert STEP_SIDE_VIEW_PROJECTION_RATIO == pytest.approx(math.sqrt(3.0))

    n = 20
    front = {
        "landmarks": np.repeat(_front_stance_pose()[None], n, axis=0),
        "valid_mask": np.ones((n, 33), bool),
        "times": [i / 30.0 for i in range(n)],
    }
    side = {
        "landmarks": np.repeat(_base_stance_pose()[None], n, axis=0),
        "valid_mask": np.ones((n, 33), bool),
        "times": [i / 30.0 for i in range(n)],
    }
    # 设正/侧肩宽比约为 2.5（大于 √3≈1.732，小于 3.0）
    front["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.625, 0.375)
    side["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.55, 0.45)
    # 前 10 帧设为侧身肩宽比 ~1.25（<= √3），两脚跟并拢仅 0.5 倍侧肩宽（违规）
    front["landmarks"][:10, [L_SHOULDER, R_SHOULDER], 0] = (0.5625, 0.4375)
    side["landmarks"][:10, [L_HEEL, R_HEEL], 0] = (0.525, 0.475)
    side["landmarks"][10:, [L_HEEL, R_HEEL], 0] = (0.525, 0.475)

    paired = paired_torso_measurements({"front": front, "side": side})
    torso_fn = paired_torso_check("stance:start")
    lm_dummy = side["landmarks"][10:]
    mask_dummy = side["valid_mask"][10:]
    win = {"stance:start": np.arange(10, 20)}

    bad_def, val_def, _ = torso_fn(
        lm_dummy,
        mask_dummy,
        lm_dummy,
        mask_dummy,
        RuleContext(
            view="front",
            action="stance",
            stance="left",
            phase_windows=win,
            params=FeedbackConfig(),
            paired_torso=paired["front"],
        ),
    )
    bad_rel, val_rel, _ = torso_fn(
        lm_dummy,
        mask_dummy,
        lm_dummy,
        mask_dummy,
        RuleContext(
            view="front",
            action="stance",
            stance="left",
            phase_windows=win,
            params=FeedbackConfig(stance_torso_frontal_ratio=3.0),
            paired_torso=paired["front"],
        ),
    )
    bad_none, val_none, _ = torso_fn(
        lm_dummy,
        mask_dummy,
        lm_dummy,
        mask_dummy,
        RuleContext(
            view="front",
            action="stance",
            stance="left",
            phase_windows=win,
            params=None,
            paired_torso=paired["front"],
        ),
    )
    assert val_def.all() and bad_def.all()
    assert val_rel.all() and not bad_rel.any()
    assert val_none.all() and bad_none.all()

    step_rule = next(
        r
        for r in rule_profile(
            "step_hook_combo", "left", FeedbackConfig(stance_torso_frontal_ratio=3.0)
        ).rules
        if r.code == "step_footwork:motion::step_feet_together"
    )
    step_ctx = RuleContext(
        view="side",
        action="step_hook_combo",
        stance="left",
        phase_windows={"step_footwork:motion": np.arange(n)},
        params=FeedbackConfig(stance_torso_frontal_ratio=3.0),
        paired_torso=paired["side"],
    )
    step_bad, step_valid, _ = step_rule.check(
        side["landmarks"], side["valid_mask"], side["landmarks"], side["valid_mask"], step_ctx
    )
    assert step_valid[:10].all() and not step_valid[10:].any()
    assert step_bad[:10].all()

    direct_bad, direct_valid, _ = measure_step_feet_together(
        side["landmarks"], side["valid_mask"], paired["side"], np.arange(n), min_ratio=1.0
    )
    assert direct_valid[:10].all() and not direct_valid[10:].any() and direct_bad[:10].all()

    # 同步确认 evaluate_series 端到端链路使用新配置生效
    res = evaluate_series(
        "stance",
        "left",
        {
            "front": series_from_raw(
                front["landmarks"], {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}
            ),
            "side": series_from_raw(
                side["landmarks"], {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}
            ),
        },
        FeedbackConfig(stance_torso_frontal_ratio=3.0),
    )
    torso_chk = next(c for c in res["checks"] if c["id"] == "stance:start::stance_torso")
    assert torso_chk["status"] == "not_observed"


def test_corrupt_config_overwrite_invalid_and_force_reset_contracts():
    cfg_path = feedback_config_path()

    # 1) 损坏 JSON：默认严格抛错不丢文件；overwrite_invalid=True / force=True 可覆盖或清理
    cfg_path.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        save_rule_threshold_overrides({"stance_elbow_min": 75.0})
    with pytest.raises(ValueError):
        reset_rule_threshold_overrides()
    assert cfg_path.read_text(encoding="utf-8") == "{broken json"

    clean_cfg = save_rule_threshold_overrides({}, overwrite_invalid=True)
    assert clean_cfg == FeedbackConfig()
    assert not cfg_path.exists()

    cfg_path.write_text("{broken json", encoding="utf-8")
    repaired_cfg = save_rule_threshold_overrides({"stance_elbow_min": 75.0}, overwrite_invalid=True)
    assert repaired_cfg.stance_elbow_min == pytest.approx(75.0)
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"stance_elbow_min": 75.0}

    cfg_path.write_text("{broken json", encoding="utf-8")
    forced_cfg = reset_rule_threshold_overrides(force=True)
    assert forced_cfg == FeedbackConfig()
    assert not cfg_path.exists()

    # 2) 非法非阈值键：默认拒写拒删；overwrite_invalid=True / force=True 可放弃损坏内容完成修复
    bad_manual_text = json.dumps({"sample_fps": 12.0, "pose_variant": "ultra"})
    cfg_path.write_text(bad_manual_text, encoding="utf-8")
    with pytest.raises(ValueError):
        save_rule_threshold_overrides({"stance_elbow_min": 74.0})
    with pytest.raises(ValueError):
        reset_rule_threshold_overrides()
    assert cfg_path.read_text(encoding="utf-8") == bad_manual_text

    saved_clean = save_rule_threshold_overrides({"stance_elbow_min": 74.0}, overwrite_invalid=True)
    assert saved_clean == FeedbackConfig(stance_elbow_min=74.0)
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"stance_elbow_min": 74.0}

    cfg_path.write_text(json.dumps({"pose_variant": "ultra"}), encoding="utf-8")
    assert reset_rule_threshold_overrides(force=True) == FeedbackConfig()
    assert not cfg_path.exists()

    # 3) 仅阈值损坏且含合法手工非阈值键：修复/重置阈值同时保留合法手工键
    cfg_path.write_text(
        json.dumps({"sample_fps": 12.0, "stance_elbow_min": "oops"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_feedback_config()
    saved_with_manual = save_rule_threshold_overrides({"stance_elbow_min": 76.0})
    assert saved_with_manual.sample_fps == pytest.approx(12.0)
    assert saved_with_manual.stance_elbow_min == pytest.approx(76.0)

    cfg_path.write_text(
        json.dumps({"sample_fps": 12.0, "stance_elbow_min": "oops"}),
        encoding="utf-8",
    )
    reset_with_manual = reset_rule_threshold_overrides()
    assert reset_with_manual == FeedbackConfig(sample_fps=12.0)
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"sample_fps": 12.0}
