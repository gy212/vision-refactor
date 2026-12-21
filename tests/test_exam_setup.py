# -*- coding: utf-8 -*-
"""考试配置控制器测试：偏好读写、模板校验绑定、三种计分模式与单/多动作约束、共享规则扣分持久化、5 节拍与 ROI 校验。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from core.evaluation import ActionTemplateBinding, ExamScoringConfig, catalog_checks
from core.foundation import (
    EXAM_DEFAULT_DEDUCTION,
    EXAM_ROI,
    EXAM_ROI_ROTATE,
    EXAM_RULE_DEDUCTIONS,
    PRACTICE_DISABLED_CHECKS,
    PreferenceStore,
    load_practice_disabled_checks,
)
from core.workflows import ExamSessionConfig

from apps.tk.controllers.exam_setup import (
    TIMING_FIELD_SPECS,
    ExamSetupController,
    action_sequence_summary,
    normalize_actions_order,
    normalize_hybrid_weights,
    parse_timing_config,
    parse_weight_percent,
    template_requirement_summary,
    validate_roi_tuple,
    validate_template_file,
    weight_pair_from_similarity_percent,
)


def _write_tpl(
    path: Path,
    *,
    variant: str = "heavy",
    layout: str = "pose33_v3",
    features: np.ndarray | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((6, 22, 2), np.float32) if features is None else features
    meta = {"pose_variant": variant, "feature_layout": layout}
    np.savez_compressed(path, features=arr, meta=np.array(meta, dtype=object))
    return path


def _store(tmp_path: Path) -> PreferenceStore:
    target = tmp_path / "user_prefs.json"
    return PreferenceStore(lambda: target)


def test_exam_setup_defaults_and_config_roundtrip_preserves_unknown_prefs(tmp_path: Path) -> None:
    pref_path = tmp_path / "user_prefs.json"
    pref_path.write_text(json.dumps({"custom_other_key": {"keep": 1}}), encoding="utf-8")
    ctrl = ExamSetupController(PreferenceStore(lambda: pref_path))

    initial = ctrl.load_config()
    assert initial.actions == ()
    assert initial.stance == "left"
    assert initial.scoring_mode == "hybrid"
    assert initial.similarity_weight == pytest.approx(0.4)
    assert initial.rule_weight == pytest.approx(0.6)
    assert initial.default_deduction == pytest.approx(5.0)
    assert initial.rule_deductions == {}
    assert initial.disabled_checks == ()

    front_tpl = _write_tpl(tmp_path / "f_straight.npz")
    cfg = ExamScoringConfig(
        actions=("front_straight", "front_low_kick"),
        stance="right",
        scoring_mode="hybrid",
        similarity_weight=0.35,
        rule_weight=0.65,
        default_deduction=6.0,
        rule_deductions={"stance:start:front:stance_elbow": 8.5},
        disabled_checks=("stance:start:front:stance_elbow",),
        templates={
            "front_straight": ActionTemplateBinding("front_straight", front_template=front_tpl)
        },
    )
    saved = ctrl.save_config(cfg)
    reloaded = ctrl.load_config()
    assert reloaded == saved
    assert reloaded.actions == ("front_straight", "front_low_kick")
    assert reloaded.stance == "right"
    assert reloaded.similarity_weight == pytest.approx(0.35)
    assert reloaded.rule_weight == pytest.approx(0.65)
    raw = json.loads(pref_path.read_text(encoding="utf-8"))
    assert raw["custom_other_key"] == {"keep": 1}


def test_template_requirement_summary_and_validation_across_modes(tmp_path: Path) -> None:
    ctrl = ExamSetupController(_store(tmp_path))

    # 0 动作 -> 未就绪
    need0, hint0 = template_requirement_summary((), "rules_only")
    assert need0 is False
    assert "至少 1 个" in hint0
    assert "尚未选择" in action_sequence_summary(())

    # 单动作 + rules_only：允许免模板
    ctrl.set_actions(["front_straight"])
    ctrl.set_scoring_mode("rules_only")
    need_tpl, hint = template_requirement_summary(("front_straight",), "rules_only")
    assert need_tpl is False
    assert "免绑定模板" in hint
    assert "单动作" in action_sequence_summary(("front_straight",))
    assert ctrl.validate_config() == []

    # 单动作 + hybrid / template_only：必须绑定至少一侧可用模板
    for mode in ("hybrid", "template_only"):
        ctrl.set_scoring_mode(mode)
        need, _ = template_requirement_summary(("front_straight",), mode)
        assert need is True
        errs = ctrl.validate_config()
        assert len(errs) == 1 and "至少需要绑定" in errs[0]

    # 多动作连打：即使 rules_only 也必须每个动作都有模板
    ctrl.set_actions(["front_straight", "front_low_kick"])
    ctrl.set_scoring_mode("rules_only")
    need_multi, hint_multi = template_requirement_summary(
        ("front_straight", "front_low_kick"), "rules_only"
    )
    assert need_multi is True
    assert "多动作连打" in hint_multi
    assert "多动作连打" in action_sequence_summary(("front_straight", "front_low_kick"))
    assert len(ctrl.validate_config()) == 2

    tpl_a = _write_tpl(tmp_path / "a.npz")
    tpl_b = _write_tpl(tmp_path / "b.npz")
    ctrl.bind_template("front_straight", "front", tpl_a)
    assert len(ctrl.validate_config()) == 1
    ctrl.bind_template("front_low_kick", "side", tpl_b)
    assert ctrl.validate_config() == []

    # 清除后再校验即拦截；保留另一个动作模板
    ctrl.clear_template("front_low_kick", "side")
    assert len(ctrl.validate_config()) == 1
    assert "front_straight" in ctrl.load_config().templates
    assert "front_low_kick" not in ctrl.load_config().templates


def test_template_binding_rejects_invalid_files_and_inputs(tmp_path: Path) -> None:
    ctrl = ExamSetupController(_store(tmp_path))

    # 缺失文件
    with pytest.raises(ValueError, match="不存在"):
        ctrl.bind_template("stance", "front", tmp_path / "missing.npz")

    # 非 heavy 模型
    lite_tpl = _write_tpl(tmp_path / "lite.npz", variant="lite")
    with pytest.raises(ValueError, match="heavy"):
        ctrl.bind_template("stance", "front", lite_tpl)

    # 非法布局与非有限特征
    bad_layout = _write_tpl(tmp_path / "bad_layout.npz", layout="pose_v1")
    with pytest.raises(ValueError, match="布局"):
        ctrl.bind_template("stance", "side", bad_layout)

    nan_arr = np.full((4, 22, 2), np.nan, dtype=np.float32)
    nan_tpl = _write_tpl(tmp_path / "nan.npz", features=nan_arr)
    with pytest.raises(ValueError, match="非有限"):
        validate_template_file(nan_tpl)

    # 非法动作/视角/空路径
    with pytest.raises(ValueError):
        validate_template_file("")
    with pytest.raises(ValueError):
        validate_template_file(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="不支持的考试动作"):
        ctrl.bind_template("unknown_act", "front", lite_tpl)
    with pytest.raises(ValueError, match="front 或 side"):
        ctrl.bind_template("stance", "top", lite_tpl)


def test_weights_stance_actions_and_shared_rules_deductions_sync(tmp_path: Path) -> None:
    store = _store(tmp_path)
    ctrl = ExamSetupController(store)

    # 权重百分比与混合归一化
    assert weight_pair_from_similarity_percent(30) == pytest.approx((0.3, 0.7))
    assert normalize_hybrid_weights(2, 3) == pytest.approx((0.4, 0.6))
    with pytest.raises(ValueError):
        normalize_hybrid_weights(0, 0)
    with pytest.raises(ValueError):
        parse_weight_percent(101)
    with pytest.raises(ValueError):
        parse_weight_percent(-1)

    ctrl.set_hybrid_weights(25)
    ctrl.set_stance("right")
    cfg = ctrl.load_config()
    assert (cfg.similarity_weight, cfg.rule_weight) == pytest.approx((0.25, 0.75))
    assert cfg.stance == "right"

    with pytest.raises(ValueError):
        ctrl.set_stance("center")
    with pytest.raises(ValueError):
        ctrl.set_scoring_mode("bad_mode")
    with pytest.raises(ValueError):
        normalize_actions_order(["stance", "not_a_real_action"])

    # 共享规则开关与扣分持久化（练考同标）
    all_ids = [item["id"] for item in catalog_checks("left")]
    cid_a, cid_b = all_ids[0], all_ids[1]
    updated = ctrl.save_shared_rules_and_deductions(
        [cid_a, " ", cid_a], default_deduction=7.5, rule_deductions={cid_b: 12.0}
    )
    assert updated.disabled_checks == (cid_a,)
    assert load_practice_disabled_checks(store) == (cid_a,)
    assert store.get(PRACTICE_DISABLED_CHECKS) == (cid_a,)
    assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(7.5)
    assert store.get(EXAM_RULE_DEDUCTIONS) == {cid_b: 12.0}

    # 关闭某个动作全部检查项时，非 template_only 应拦截
    stance_ids = [item["id"] for item in catalog_checks("left") if item["segment"] == "stance"]
    ctrl.set_actions(["stance"])
    ctrl.set_scoring_mode("rules_only")
    ctrl.save_shared_rules_and_deductions(stance_ids, 5.0, {})
    assert any("至少需要保留 1 个开启的检查项" in err for err in ctrl.validate_config())
    ctrl.set_scoring_mode("template_only")
    ctrl.bind_template("stance", "front", _write_tpl(tmp_path / "stance_f.npz"))
    assert ctrl.validate_config() == []

    # 非法扣分不得覆盖已保存数据
    for bad_ded in (-1.0, 105.0, math.nan, True):
        with pytest.raises(ValueError):
            ctrl.save_shared_rules_and_deductions([cid_a], bad_ded, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ctrl.save_shared_rules_and_deductions([cid_a], 5.0, {"": 3.0})
    with pytest.raises(ValueError):
        ctrl.save_shared_rules_and_deductions([cid_a], 5.0, {cid_b: 150.0})
    assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(5.0)


def test_timing_parameters_and_roi_validation_roundtrip(tmp_path: Path) -> None:
    pref_file = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: pref_file)
    ctrl = ExamSetupController(store)

    # 默认节拍参数
    assert ctrl.load_timing() == ExamSessionConfig()
    assert len(TIMING_FIELD_SPECS) == 5

    # 保存合法节拍参数并读回
    saved_timing = ctrl.save_timing(
        {
            "post_call_guard_s": "2.5",
            "inter_student_gap_s": "1.0",
            "enter_stable_s": "1.2",
            "empty_hold_s": "2.5",
            "min_record_s": "4.0",
        }
    )
    assert saved_timing == ExamSessionConfig(2.5, 1.0, 1.2, 2.5, 4.0)
    assert ctrl.load_timing() == saved_timing

    # 恢复默认节拍
    assert ctrl.reset_timing() == ExamSessionConfig()

    # 节拍越界与非法输入校验
    for bad_payload in (
        {"post_call_guard_s": "-0.1"},
        {"post_call_guard_s": "61"},
        {"enter_stable_s": "35"},
        {"min_record_s": "301"},
        {"empty_hold_s": "abc"},
        {"min_record_s": ""},
        {"post_call_guard_s": True},
        {"post_call_guard_s": math.nan},
    ):
        with pytest.raises(ValueError):
            parse_timing_config(bad_payload)  # type: ignore[arg-type]

    # 持久化文件中节拍越界时 load_timing 安全回退默认
    pref_file.write_text(json.dumps({"exam_post_call_guard_s": 999.0}), encoding="utf-8")
    assert ctrl.load_timing().post_call_guard_s == 1.5

    # ROI 校验与读写
    assert validate_roi_tuple(("0.1", "0.2", "0.8", "0.9")) == pytest.approx((0.1, 0.2, 0.8, 0.9))
    saved_roi = ctrl.save_roi((0.15, 0.2, 0.85, 0.9), rotate=90)
    assert saved_roi == pytest.approx((0.15, 0.2, 0.85, 0.9))
    assert ctrl.load_roi() == pytest.approx((0.15, 0.2, 0.85, 0.9))
    assert store.get(EXAM_ROI) == pytest.approx((0.15, 0.2, 0.85, 0.9))
    assert store.get(EXAM_ROI_ROTATE) == 90

    for bad_roi in (
        (0.1, 0.2, 0.8),
        (0.6, 0.2, 0.4, 0.9),
        (0.1, 0.8, 0.5, 0.3),
        (-0.1, 0.1, 0.8, 0.9),
        (0.1, 0.1, 1.2, 0.9),
        (0.1, 0.1, math.nan, 0.9),
    ):
        with pytest.raises(ValueError):
            validate_roi_tuple(bad_roi)


def test_p1_21_timing_upper_bound_non_hybrid_weights_and_save_config_preserves_practice_checks(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    ctrl = ExamSetupController(store)

    # [P1-21] parse_timing_config 允许合法 min_record_s ∈ (100, 300]
    for valid_min_s, expected in (("120", 120.0), ("300", 300.0)):
        parsed = parse_timing_config(
            {
                "post_call_guard_s": "1.5",
                "inter_student_gap_s": "1.5",
                "enter_stable_s": "0.8",
                "empty_hold_s": "1.5",
                "min_record_s": valid_min_s,
            }
        )
        assert parsed.min_record_s == expected

    # 非 hybrid 模式下 save_config 严拦截 bool / NaN / Inf 权重
    for bad_sim, bad_rule in (
        (True, 0.6),
        (0.4, False),
        (math.nan, 0.6),
        (0.4, math.inf),
        (-0.1, 1.0),
    ):
        with pytest.raises(ValueError):
            ctrl.save_config(
                ExamScoringConfig(
                    actions=("stance",),
                    scoring_mode="rules_only",
                    similarity_weight=bad_sim,  # type: ignore[arg-type]
                    rule_weight=bad_rule,  # type: ignore[arg-type]
                )
            )

    # [P0-8] ExamSetupController.save_config 不再顺带覆写全局 PRACTICE_DISABLED_CHECKS
    cid0 = catalog_checks("left")[0]["id"]
    ctrl.save_shared_rules_and_deductions([cid0], default_deduction=5.0, rule_deductions={})
    saved = ctrl.save_config(
        ExamScoringConfig(
            actions=("stance",),
            scoring_mode="rules_only",
            disabled_checks=("other_should_not_override",),
        )
    )
    assert store.get(PRACTICE_DISABLED_CHECKS) == (cid0,)
    assert saved.disabled_checks == (cid0,)
    assert ctrl.load_config().disabled_checks == (cid0,)


def test_save_advanced_atomic_single_write_and_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pref_file = tmp_path / "user_prefs.json"
    pref_file.write_text(json.dumps({"future_key": {"keep": [1, 2]}}), encoding="utf-8")
    store = PreferenceStore(lambda: pref_file)
    ctrl = ExamSetupController(store)

    writes: list[tuple[dict[object, object], bool]] = []
    orig_update = PreferenceStore.update

    def _spy(self: PreferenceStore, values: dict[object, object], *, strict: bool = False) -> None:
        writes.append((dict(values), strict))
        return orig_update(self, values, strict=strict)

    monkeypatch.setattr(PreferenceStore, "update", _spy)
    third = 1.0 / 3.0
    draft = ctrl.save_advanced(
        {
            "post_call_guard_s": "1.5",
            "inter_student_gap_s": "2.3456789",
            "enter_stable_s": "0.8",
            "empty_hold_s": "2.0",
            "min_record_s": "3.5",
        },
        (repr(third), "0.2345", "0.8", "0.95"),
        rotate=90,
    )
    assert len(writes) == 1
    assert writes[0][1] is True
    assert draft.timing.inter_student_gap_s == 2.3456789
    assert draft.roi[0] == third
    assert draft.roi[1] == 0.2345
    assert draft.rotate == 90
    assert ctrl.load_timing().inter_student_gap_s == 2.3456789
    assert ctrl.load_roi()[0] == third
    assert ctrl.load_roi()[1] == 0.2345
    assert store.get(EXAM_ROI_ROTATE) == 90
    raw = json.loads(pref_file.read_text(encoding="utf-8"))
    assert raw["future_key"] == {"keep": [1, 2]}


def test_save_advanced_partial_invalid_and_os_error_zero_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pref_file = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: pref_file)
    ctrl = ExamSetupController(store)
    ctrl.save_advanced(ExamSessionConfig(inter_student_gap_s=2.0), (0.2, 0.1, 0.8, 0.9), rotate=0)
    before_bytes = pref_file.read_bytes()

    writes: list[dict[object, object]] = []
    orig_update = PreferenceStore.update

    def _spy(self: PreferenceStore, values: dict[object, object], **kwargs: object) -> None:
        writes.append(dict(values))
        return orig_update(self, values, **kwargs)

    monkeypatch.setattr(PreferenceStore, "update", _spy)

    # 合法节拍 + 非法 ROI：整组拒收，零写盘
    valid_timing = {
        "post_call_guard_s": "1.5",
        "inter_student_gap_s": "3",
        "enter_stable_s": "0.8",
        "empty_hold_s": "2.0",
        "min_record_s": "3.0",
    }
    for bad_roi in (
        ("0.9", "0.1", "0.8", "0.9"),
        ("0.2", "0.1", "1.5", "0.9"),
        ("abc", "0.1", "0.8", "0.9"),
        (True, "0.1", "0.8", "0.9"),
        (math.nan, "0.1", "0.8", "0.9"),
        ("0.2", "0.1", "0.8"),
    ):
        with pytest.raises(ValueError):
            ctrl.save_advanced(valid_timing, bad_roi)

    # 非法节拍 + 合法 ROI：整组拒收，零写盘
    for bad_gap in ("-1", "999", "", True, math.inf):
        with pytest.raises(ValueError):
            ctrl.save_advanced(
                {**valid_timing, "inter_student_gap_s": bad_gap}, (0.2, 0.1, 0.8, 0.9)
            )

    # 非法旋转角：整组拒收，零写盘
    for bad_rot in (True, 1.5, "90"):
        with pytest.raises(ValueError):
            ctrl.save_advanced(valid_timing, (0.2, 0.1, 0.8, 0.9), rotate=bad_rot)  # type: ignore[arg-type]

    assert writes == []
    assert pref_file.read_bytes() == before_bytes
    assert ctrl.load_timing().inter_student_gap_s == 2.0
    assert ctrl.load_roi() == pytest.approx((0.2, 0.1, 0.8, 0.9))

    # 持久化文件含 bool 节拍值时安全回退默认
    pref_file.write_text(
        json.dumps({"exam_inter_student_gap_s": True, "exam_min_record_s": False}),
        encoding="utf-8",
    )
    loaded = ctrl.load_timing()
    assert loaded.inter_student_gap_s == 2.0
    assert loaded.min_record_s == 3.0

    # 写盘抛出 OSError 时原样传播且磁盘旧内容保持不变
    pref_file.write_bytes(before_bytes)

    def _fail_update(_self: PreferenceStore, _vals: dict[object, object], **_kw: object) -> None:
        raise OSError("模拟磁盘只读")

    monkeypatch.setattr(PreferenceStore, "update", _fail_update)
    with pytest.raises(OSError, match="模拟磁盘只读"):
        ctrl.save_advanced(valid_timing, (0.25, 0.15, 0.75, 0.85))
    assert pref_file.read_bytes() == before_bytes
