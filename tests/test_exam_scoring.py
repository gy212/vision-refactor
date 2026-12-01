# -*- coding: utf-8 -*-
"""考试系统 v2 评分与规则融合回归测试（Wave 1：L0/L3 核心契约）。"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    POSE33_BASELINE,
    ActionTemplateBinding,
    ExamScoringConfig,
    FeedbackConfig,
    apply_review_override,
    exam_scoring_config_from_prefs,
    fuse_exam_view_checks,
    judge_views,
    load_template,
    match_templates,
    match_video,
    recalculate_exam_scores,
    score_exam,
    select_practice_checks,
    series_from_raw,
    template_features,
    validate_exam_scoring_config,
)
from core.evaluation.rules.adapters import RuleCheck
from core.evaluation.rules.sanda_v5 import check_view_weights
from core.foundation.prefs import (
    EXAM_ACTION_TEMPLATES,
    EXAM_ACTIONS,
    EXAM_DEFAULT_DEDUCTION,
    EXAM_RULE_DEDUCTIONS,
    EXAM_RULE_WEIGHT,
    EXAM_SCORING_MODE,
    EXAM_SIMILARITY_WEIGHT,
    EXAM_STANCE,
    PRACTICE_DISABLED_CHECKS,
    PreferenceStore,
)
from core.pose import Pose33RawSeries, mirror_pose_features
from tests import golden_harness as H
from tests.eval_diff import synth_practice as sp

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"


def _write_tpl(
    path: Path,
    *,
    variant: str = "heavy",
    layout: str = "pose33_v3",
    features: np.ndarray | None = None,
    meta_extra: dict | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pose_variant": variant, "feature_layout": layout}
    if meta_extra:
        meta.update(meta_extra)
    arr = np.zeros((5, 22, 2), np.float32) if features is None else features
    np.savez_compressed(path, features=arr, meta=np.array(meta, dtype=object))
    return path


def _synth_series(action: str, stance: str, view: str, seed: int = 7) -> Pose33RawSeries:
    lm, detected = sp.landmarks(action, stance, view, seed)
    lm = lm.astype(np.float32)
    lm[~detected, :, 3] = 0.0
    return Pose33RawSeries(
        landmarks=lm,
        meta={
            "video": f"{action}_{stance}_{view}.mp4",
            "fps": sp.FPS,
            "frame_count": len(lm),
            "width": sp.W,
            "height": sp.H,
            "start_frame": 0,
            "valid_conf_thr": 0.5,
        },
    )


def _make_check(
    check_id: str,
    *,
    view: str,
    state: str,
    code: str = "code",
    name: str = "测试项",
    segment: str = "front_hook",
    phase: str = "punch",
    skip_reason: str | None = None,
    detail: str = "",
) -> RuleCheck:
    return RuleCheck(
        check_id=check_id,
        code=code,
        name=name,
        segment=segment,
        phase=phase,
        view=view,
        state=state,  # type: ignore[arg-type]
        skip_reason=skip_reason,  # type: ignore[arg-type]
        violation_ratio=1.0 if state == "violation" else 0.0,
        valid_frames=10 if state != "unable" else 0,
        total_frames=10,
        detail=detail,
    )


def test_validate_exam_scoring_config_enforces_action_template_and_weight_rules(
    tmp_path: Path,
) -> None:
    good_tpl = _write_tpl(tmp_path / "ok.npz")
    bad_tpl = _write_tpl(tmp_path / "bad.npz", variant="full")

    # 1. 空动作 / 非法动作 / 重复动作 / 非法左右式
    assert validate_exam_scoring_config(ExamScoringConfig(actions=()))
    assert validate_exam_scoring_config(ExamScoringConfig(actions=("unknown_act",)))
    assert validate_exam_scoring_config(
        ExamScoringConfig(
            actions=("front_straight", "front_straight"),
            scoring_mode="rules_only",
        )
    )
    assert validate_exam_scoring_config(
        ExamScoringConfig(
            actions=("front_straight",),
            stance="center",  # type: ignore[arg-type]
            scoring_mode="rules_only",
        )
    )

    # 2. 单动作 + rules_only 允许免模板
    single_rules_cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="left",
        scoring_mode="rules_only",
    )
    assert validate_exam_scoring_config(single_rules_cfg) == []

    # 3. 只要是 hybrid / template_only 或多动作连打，每个选中动作必须至少绑定正/侧其中一侧可用模板
    assert validate_exam_scoring_config(
        ExamScoringConfig(actions=("front_straight",), scoring_mode="hybrid")
    )
    assert validate_exam_scoring_config(
        ExamScoringConfig(actions=("front_straight",), scoring_mode="template_only")
    )
    assert validate_exam_scoring_config(
        ExamScoringConfig(
            actions=("front_straight", "front_low_kick"),
            scoring_mode="rules_only",
            templates={
                "front_straight": ActionTemplateBinding(
                    "front_straight", front_template=str(good_tpl)
                )
            },
        )
    )
    assert validate_exam_scoring_config(
        ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="hybrid",
            templates={
                "front_straight": ActionTemplateBinding(
                    "front_straight", front_template=str(bad_tpl)
                )
            },
        )
    )

    # 4. hybrid 权重必须非负且不能同时为 0；全关检查项在有规则的模式下拒绝
    assert validate_exam_scoring_config(
        ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="hybrid",
            similarity_weight=0.0,
            rule_weight=0.0,
            templates={
                "front_straight": ActionTemplateBinding(
                    "front_straight", front_template=str(good_tpl)
                )
            },
        )
    )
    all_checks, _, _ = select_practice_checks("front_straight", "left")
    assert validate_exam_scoring_config(
        ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="rules_only",
            disabled_checks=tuple(c["id"] for c in all_checks),
        )
    )


def test_exam_scoring_config_from_prefs_shares_disabled_checks(tmp_path: Path) -> None:
    tpl = _write_tpl(tmp_path / "tpl.npz")
    prefs_file = tmp_path / "prefs.json"
    store = PreferenceStore(lambda: prefs_file)
    store.update(
        {
            PRACTICE_DISABLED_CHECKS: ["front_straight:punch:front:guard_jaw"],
            EXAM_SCORING_MODE: "hybrid",
            EXAM_SIMILARITY_WEIGHT: 0.3,
            EXAM_RULE_WEIGHT: 0.7,
            EXAM_DEFAULT_DEDUCTION: 6.0,
            EXAM_RULE_DEDUCTIONS: {"stance:start:front:stance_width": 9.0},
            EXAM_STANCE: "right",
            EXAM_ACTIONS: ["front_straight"],
            EXAM_ACTION_TEMPLATES: {"front_straight": {"side": str(tpl)}},
        }
    )

    cfg = exam_scoring_config_from_prefs(store)
    assert cfg.actions == ("front_straight",)
    assert cfg.stance == "right"
    assert cfg.scoring_mode == "hybrid"
    assert cfg.similarity_weight == pytest.approx(0.3)
    assert cfg.rule_weight == pytest.approx(0.7)
    assert cfg.default_deduction == pytest.approx(6.0)
    assert cfg.rule_deductions == {"stance:start:front:stance_width": 9.0}
    assert cfg.disabled_checks == ("front_straight:punch:front:guard_jaw",)
    assert cfg.templates["front_straight"].side_template == tpl
    assert validate_exam_scoring_config(cfg) == []


def test_fuse_exam_view_checks_dedups_any_view_and_handles_unable_and_reviews() -> None:
    cfg = FeedbackConfig()
    catalog, _, _ = select_practice_checks("front_hook", "left")
    dual_meta = next(
        c
        for c in catalog
        if (w := check_view_weights(c, cfg)).get("front", 0.0) > 0 and w.get("side", 0.0) > 0
    )
    single_front_meta = next(
        c
        for c in catalog
        if check_view_weights(c, cfg).get("front", 0.0) > 0
        and check_view_weights(c, cfg).get("side", 0.0) == 0.0
    )
    single_side_meta = next(
        c
        for c in catalog
        if check_view_weights(c, cfg).get("side", 0.0) > 0
        and check_view_weights(c, cfg).get("front", 0.0) == 0.0
    )

    # 双视角同时报 violation 时，view="any" 仅融合为唯一一行且绝不双倍扣分；
    # single_front 为 unable（不扣分、需复核）；single_side 为 pass。
    view_reports = {
        "front": (
            _make_check(dual_meta["id"], view="front", state="violation"),
            _make_check(
                single_front_meta["id"],
                view="front",
                state="unable",
                skip_reason="occluded",
            ),
        ),
        "side": (
            _make_check(dual_meta["id"], view="side", state="violation"),
            _make_check(single_side_meta["id"], view="side", state="pass"),
        ),
    }

    fused = fuse_exam_view_checks(
        view_reports,
        "front_hook",
        "left",
        cfg,
        default_deduction=5.0,
        rule_deductions={dual_meta["id"]: 8.0},
    )
    by_id = {c["check_id"]: c for c in fused}
    assert len([c for c in fused if c["check_id"] == dual_meta["id"]]) == 1

    dual_row = by_id[dual_meta["id"]]
    assert dual_row["view"] == "any"
    assert dual_row["machine_status"] == "violation"
    assert dual_row["effective_status"] == "violation"
    assert dual_row["deduction_points"] == pytest.approx(8.0)
    assert dual_row["applied_deduction"] == pytest.approx(8.0)
    assert dual_row["needs_review"] is False
    assert dual_row["action_label"]

    unable_row = by_id[single_front_meta["id"]]
    assert unable_row["machine_status"] == "unable"
    assert unable_row["effective_status"] == "unable"
    assert unable_row["applied_deduction"] == 0.0
    assert unable_row["needs_review"] is True

    # 覆盖全部 5 种复核改判 + None 恢复机判 + SSOT 重算
    revoked = apply_review_override(dual_row, {"verdict": "pass", "note": "视角遮挡"})
    assert revoked["effective_status"] == "pass"
    assert revoked["applied_deduction"] == 0.0
    assert revoked["review"]["status"] == "revoked"

    confirmed = apply_review_override(dual_row, {"verdict": "violation", "note": "确有违规"})
    assert confirmed["applied_deduction"] == pytest.approx(8.0)
    assert confirmed["review"]["status"] == "confirmed"

    adj_viol = apply_review_override(unable_row, {"verdict": "violation"})
    assert adj_viol["effective_status"] == "violation"
    assert adj_viol["applied_deduction"] == pytest.approx(5.0)
    assert adj_viol["needs_review"] is False
    assert adj_viol["review"]["status"] == "adjudicated_violation"

    adj_pass = apply_review_override(unable_row, {"verdict": "pass"})
    assert adj_pass["effective_status"] == "pass"
    assert adj_pass["applied_deduction"] == 0.0
    assert adj_pass["needs_review"] is False
    assert adj_pass["review"]["status"] == "adjudicated_pass"

    pass_row = by_id[single_side_meta["id"]]
    pass_to_viol = apply_review_override(pass_row, {"verdict": "violation"})
    assert pass_to_viol["effective_status"] == "violation"
    assert pass_to_viol["applied_deduction"] == pytest.approx(5.0)
    assert pass_to_viol["review"]["status"] == "adjudicated_violation"

    restored = apply_review_override(revoked, None)
    assert restored["effective_status"] == "violation"
    assert restored["applied_deduction"] == pytest.approx(8.0)
    assert restored["review"] is None

    # SSOT 汇总与复核重算
    summary = recalculate_exam_scores(
        [{"action": "front_hook", "similarity_score": 0.9, "checks": fused}],
        scoring_mode="hybrid",
        similarity_weight=2.0,
        rule_weight=3.0,
        default_deduction=5.0,
        rule_deductions={dual_meta["id"]: 8.0},
        reviews={
            ("front_hook", dual_meta["id"]): {"verdict": "pass", "note": "撤销"},
            ("front_hook", single_front_meta["id"]): {"verdict": "violation"},
        },
        stance="left",
    )
    assert summary["effective_similarity_weight"] == pytest.approx(0.4)
    assert summary["effective_rule_weight"] == pytest.approx(0.6)
    assert summary["total_deduction_points"] == pytest.approx(5.0)
    assert summary["rule_score"] == pytest.approx(0.95)
    assert summary["combined_score"] == pytest.approx(0.4 * 0.9 + 0.6 * 0.95)
    assert summary["needs_review_count"] == 0

    # 超出 100 分扣分下限截断为 0
    clamped = recalculate_exam_scores(
        [{"action": "front_hook", "similarity_score": None, "checks": [dual_row, unable_row]}],
        scoring_mode="rules_only",
        default_deduction=60.0,
        rule_deductions={dual_meta["id"]: 80.0},
        reviews={("front_hook", single_front_meta["id"]): {"verdict": "violation"}},
    )
    assert clamped["actions"][0]["rule_score"] == 0.0
    assert clamped["combined_percent"] == 0


def test_shared_disabled_checks_filters_judge_views_and_score_exam() -> None:
    front_s = _synth_series("front_straight", "left", "front")
    side_s = _synth_series("front_straight", "left", "side")
    cfg = FeedbackConfig()
    checks, _, _ = select_practice_checks("front_straight", "left")
    disabled_id = next(c["id"] for c in checks if c["code"] == "guard_jaw")

    raw_reports = judge_views(
        {
            "front": series_from_raw(front_s.landmarks, front_s.meta),
            "side": series_from_raw(side_s.landmarks, side_s.meta),
        },
        "front_straight",
        "left",
        cfg,
        disabled_checks=(disabled_id,),
    )
    assert disabled_id not in {c.check_id for c in raw_reports["front"][0]}
    assert disabled_id not in {c.check_id for c in raw_reports["side"][0]}

    exam_cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="left",
        scoring_mode="rules_only",
        disabled_checks=(disabled_id,),
    )
    res = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        exam_cfg,
        compare=lambda *_a, **_k: pytest.fail("单动作 rules_only 免模板时不应执行模板比对"),
        raw_series=lambda video, **_k: front_s if "front" in Path(video).name else side_s,
        stop_evt=Event(),
    )
    assert res.front_score is None
    assert res.side_score is None
    assert res.exam_scoring is not None
    action_entry = res.exam_scoring["actions"][0]
    fused_ids = {c["check_id"] for c in action_entry["checks"]}
    assert disabled_id not in fused_ids
    assert res.combined_score == pytest.approx(action_entry["rule_score"])


def test_multi_action_slices_whole_clip_window_and_ignores_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 模板文件名故意写成无意义 stem，验证按 exam_config.actions 显式编排动作。
    t_step = _write_tpl(tmp_path / "item_alpha.npz")
    t_kick = _write_tpl(tmp_path / "item_beta.npz")
    front_s = _synth_series("step_straight_combo", "left", "front")
    side_s = _synth_series("step_straight_combo", "left", "side")

    from core.evaluation.scoring import exam_pool

    recorded_windows: list[tuple[str, int, int]] = []
    orig_rule_target = exam_pool.rule_target

    def spy_rule_target(series, detail, action, view, *, is_multi_action=False):
        target = orig_rule_target(series, detail, action, view, is_multi_action=is_multi_action)
        recorded_windows.append((f"{action}:{view}", target["start"], target["end"]))
        return target

    monkeypatch.setattr(exam_pool, "rule_target", spy_rule_target)

    # 先测单动作：whole_clip 动作应保留整段序列
    single_cfg = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="hybrid",
        templates={
            "step_straight_combo": ActionTemplateBinding(
                "step_straight_combo", front_template=str(t_step)
            )
        },
    )
    score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        single_cfg,
        compare=lambda tpls, *_a, **_k: [
            SimpleNamespace(score=0.8, start_frame=20, end_frame=40) for _ in tpls
        ],
        raw_series=lambda video, **_k: front_s if "front" in Path(video).name else side_s,
        stop_evt=Event(),
        compare_windows=None,
    )
    assert ("step_straight_combo:front", 0, len(front_s.landmarks) - 1) in recorded_windows

    # 再测多动作连打：即使是 whole_clip 动作（step_straight_combo / front_low_kick），也必须按匹配窗 ±1s 切片防串扰
    recorded_windows.clear()
    multi_cfg = ExamScoringConfig(
        actions=("step_straight_combo", "front_low_kick"),
        scoring_mode="hybrid",
        similarity_weight=0.5,
        rule_weight=0.5,
        templates={
            "step_straight_combo": ActionTemplateBinding(
                "step_straight_combo", front_template=str(t_step), side_template=str(t_step)
            ),
            "front_low_kick": ActionTemplateBinding(
                "front_low_kick", front_template=str(t_kick), side_template=str(t_kick)
            ),
        },
    )
    res = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        multi_cfg,
        compare=lambda tpls, *_a, **_k: [
            SimpleNamespace(
                score=0.9 if i == 0 else 0.7, start_frame=10 + i * 50, end_frame=25 + i * 50
            )
            for i, _ in enumerate(tpls)
        ],
        raw_series=lambda video, **_k: front_s if "front" in Path(video).name else side_s,
        stop_evt=Event(),
        compare_windows=None,
    )
    step_front_win = next(w for w in recorded_windows if w[0] == "step_straight_combo:front")
    kick_front_win = next(w for w in recorded_windows if w[0] == "front_low_kick:front")
    # step 窗口从 10-30 -> [0, 55]，kick 窗口从 60-75 -> [30, len-1]，不会把全视频误当该动作！
    assert step_front_win[2] < len(front_s.landmarks) - 1
    assert kick_front_win[1] > 0
    assert res.exam_scoring is not None
    assert [a["action"] for a in res.exam_scoring["actions"]] == [
        "step_straight_combo",
        "front_low_kick",
    ]
    assert res.exam_scoring["similarity_score"] == pytest.approx(0.8)


def test_right_stance_mirrors_default_left_template_without_drifting_left(
    tmp_path: Path,
) -> None:
    tpl_path = FIX_DIR / "front_template.npz"
    tpl = load_template(tpl_path)
    raw = np.asarray(
        np.load(FIX_DIR / "front_src_raw.npz", allow_pickle=True)["landmarks"],
        dtype=np.float32,
    )

    H.clear_registry()
    H.register_video("golden://left_src.mp4", raw, fps=30.0)
    with H.replay_context():
        # 1. 左式基线与不传 target_stance 完全一致
        res_none = match_video([tpl_path], "golden://left_src.mp4", stop_evt=Event())
        res_left = match_video(
            [tpl_path], "golden://left_src.mp4", stop_evt=Event(), target_stance="left"
        )
        assert res_none[0].score == pytest.approx(res_left[0].score)

        # 2. 对黄金左式特征做水平镜像得到“右式考生特征序列”，匹配默认（左式）模板时，
        # target_stance="right" 应镜像回左式后再 DTW，拿到与左式一致的高分。
        left_seq, _fps, _views, _pv, _workers = template_features(
            tpl, Path("golden://left_src.mp4"), pose_variant=None, workers=1
        )
        right_seq = mirror_pose_features(left_seq, layout=tpl.layout)

        right_on_left_tpl = match_templates(
            right_seq,
            [tpl],
            layout=tpl.layout,
            baseline=POSE33_BASELINE,
            target_stance="right",
        )
        left_on_left_tpl = match_templates(
            left_seq,
            [tpl],
            layout=tpl.layout,
            baseline=POSE33_BASELINE,
            target_stance="left",
        )
        assert right_on_left_tpl[0].score == pytest.approx(left_on_left_tpl[0].score, abs=1e-4)
        assert right_on_left_tpl[0].score >= 0.90

        # 3. 若模板本身显式标明了 meta={"stance": "right"}，target_stance="right" 不得二次镜像。
        right_tpl_path = _write_tpl(
            tmp_path / "right_tpl.npz",
            features=tpl.features,
            meta_extra={
                "pose_variant": tpl.meta.get("pose_variant", "heavy"),
                "feature_layout": tpl.layout,
                "normalizer_version": tpl.normalizer_version,
                "stance": "right",
            },
        )
        right_tpl = load_template(right_tpl_path)
        same_stance_match = match_templates(
            left_seq,
            [right_tpl],
            layout=right_tpl.layout,
            baseline=POSE33_BASELINE,
            target_stance="right",
        )
        assert same_stance_match[0].score == pytest.approx(left_on_left_tpl[0].score, abs=1e-4)

    # 4. score_exam 选 right 时透传 target_stance="right" 且规则检查写入 right
    front_r = _synth_series("front_straight", "right", "front")
    side_r = _synth_series("front_straight", "right", "side")
    seen_target_stances: list[str | None] = []

    def spy_compare(templates, video, **kwargs):
        seen_target_stances.append(kwargs.get("target_stance"))
        return [SimpleNamespace(score=0.85, start_frame=10, end_frame=25) for _ in templates]

    right_exam_cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="right",
        scoring_mode="hybrid",
        templates={
            "front_straight": ActionTemplateBinding(
                "front_straight",
                front_template=str(_write_tpl(tmp_path / "right_front.npz")),
                side_template=str(_write_tpl(tmp_path / "right_side.npz")),
            )
        },
    )
    res_exam = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        right_exam_cfg,
        compare=spy_compare,
        raw_series=lambda video, **_k: front_r if "front" in Path(video).name else side_r,
        stop_evt=Event(),
    )
    assert seen_target_stances == ["right", "right"]
    assert res_exam.exam_scoring is not None
    assert res_exam.exam_scoring["stance"] == "right"
    assert all(r["stance"] == "right" for r in res_exam.rule_checks)
