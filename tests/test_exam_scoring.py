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
    sides_for_stance,
    validate_exam_scoring_config,
)
from core.evaluation.matching.engine import swap_raw_landmarks_lr
from core.evaluation.rules.adapters import RuleCheck
from core.evaluation.rules.sanda_v5 import check_view_weights
from core.evaluation.scoring.exam_pool import action_side_repetitions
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
from core.pose import Pose33RawSeries, mirror_pose_features, normalize_pose_xy_v3_batch
from core.pose.landmarks import MOUTH_L, MOUTH_R, NOSE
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
    )
    step_front_win = next(w for w in recorded_windows if w[0] == "step_straight_combo:front")
    kick_front_win = next(w for w in recorded_windows if w[0] == "front_low_kick:front")
    # step 窗口从 10-25 -> [0, 42]，kick 窗口从 60-75 -> [43, 105]，不会把全视频误当该动作！
    assert step_front_win[2] < len(front_s.landmarks) - 1
    assert kick_front_win[1] > 0
    assert res.exam_scoring is not None
    assert [a["action"] for a in res.exam_scoring["actions"]] == [
        "step_straight_combo",
        "front_low_kick",
    ]
    assert res.exam_scoring["similarity_score"] == pytest.approx(0.8)


def _synth_3d_punch_raw(view: str, stance: str, *, yaw_deg: float = 20.0) -> np.ndarray:
    """从 3D 对称人体骨架投影到固定正面或固定侧面机位（含 yaw 引起的纯侧/斜侧肩宽比变化）。"""
    n_frames = 30
    t = np.linspace(0.0, 1.0, n_frames)
    ext = np.sin(np.pi * t) * 0.40
    p_local = np.zeros((n_frames, 33, 3), dtype=np.float64)
    p_local[:, 0] = [0.0, -0.45, 0.02]
    p_local[:, 11] = [0.20, -0.25, 0.0]
    p_local[:, 12] = [-0.20, -0.25, 0.0]
    p_local[:, 13] = [0.22, -0.10, 0.12]
    p_local[:, 13, 2] += 0.5 * ext
    p_local[:, 15] = [0.18, -0.20, 0.25]
    p_local[:, 15, 2] += ext
    p_local[:, 14] = [-0.22, -0.08, 0.02]
    p_local[:, 16] = [-0.14, -0.28, 0.10]
    p_local[:, 23] = [0.13, 0.15, 0.0]
    p_local[:, 24] = [-0.13, 0.15, 0.0]
    p_local[:, 25] = [0.15, 0.55, 0.12]
    p_local[:, 26] = [-0.15, 0.55, -0.12]
    p_local[:, 27] = [0.16, 0.95, 0.18]
    p_local[:, 28] = [-0.16, 0.95, -0.18]
    p_local[:, 29:33] = p_local[:, 27:31] + np.array([0.0, 0.03, 0.04])
    p_local[:, 17:23] = p_local[:, 15:17].repeat(3, axis=1)

    th = np.deg2rad(-yaw_deg)
    c, s = np.cos(th), np.sin(th)
    p3d = p_local.copy()
    p3d[..., 0] = c * p_local[..., 0] + s * p_local[..., 2]
    p3d[..., 2] = -s * p_local[..., 0] + c * p_local[..., 2]
    if stance == "right":
        p3d = swap_raw_landmarks_lr(p3d)
        p3d[..., 0] *= -1.0

    lm = np.zeros((n_frames, 33, 4), dtype=np.float32)
    u_coord = p3d[..., 0] if view == "front" else p3d[..., 2]
    lm[..., 0] = 0.5 + u_coord * 0.3
    lm[..., 1] = 0.5 + p3d[..., 1] * 0.3
    lm[..., 3] = 1.0
    return lm


def test_cross_stance_matches_front_and_fixed_side_symmetrically(tmp_path: Path) -> None:
    """[P0-2] 正面水平镜像、固定侧面在归一化前互换原始左右点，左右双向对称且左式零漂移。"""
    front_left_raw = _synth_3d_punch_raw("front", "left", yaw_deg=15.0)
    front_right_raw = _synth_3d_punch_raw("front", "right", yaw_deg=15.0)
    side_pure_left_raw = _synth_3d_punch_raw("side", "left", yaw_deg=5.0)
    side_pure_right_raw = _synth_3d_punch_raw("side", "right", yaw_deg=5.0)
    side_oblique_left_raw = _synth_3d_punch_raw("side", "left", yaw_deg=45.0)
    side_oblique_right_raw = _synth_3d_punch_raw("side", "right", yaw_deg=45.0)
    golden_side_left_raw = np.asarray(
        np.load(FIX_DIR / "side_src_raw.npz", allow_pickle=True)["landmarks"], dtype=np.float32
    )
    golden_side_right_raw = swap_raw_landmarks_lr(golden_side_left_raw)

    # 验证斜侧视肩宽/躯干长确 >= 0.35，纯侧视 < 0.35
    for arr, expect_ge in ((side_pure_left_raw, False), (side_oblique_left_raw, True)):
        ls, rs, lh, rh = arr[:, 11, :2], arr[:, 12, :2], arr[:, 23, :2], arr[:, 24, :2]
        wr = np.linalg.norm(ls - rs, axis=1) / (
            np.linalg.norm(0.5 * (ls + rs) - 0.5 * (lh + rh), axis=1) + 1e-6
        )
        assert bool(wr.mean() >= 0.35) is expect_ge

    def _make_tpl(name: str, raw: np.ndarray, *, stance: str) -> Path:
        feats, ok = normalize_pose_xy_v3_batch(raw)
        assert ok.all()
        return _write_tpl(
            tmp_path / name,
            features=feats,
            meta_extra={
                "pose_variant": "heavy",
                "feature_layout": "pose33_v3",
                "normalizer_version": "v3",
                "stance": stance,
            },
        )

    f_tpl_l = _make_tpl("f_l.npz", front_left_raw, stance="left")
    f_tpl_r = _make_tpl("f_r.npz", front_right_raw, stance="right")
    s_pure_tpl_l = _make_tpl("sp_l.npz", side_pure_left_raw, stance="left")
    s_pure_tpl_r = _make_tpl("sp_r.npz", side_pure_right_raw, stance="right")
    s_obl_tpl_l = _make_tpl("so_l.npz", side_oblique_left_raw, stance="left")
    s_obl_tpl_r = _make_tpl("so_r.npz", side_oblique_right_raw, stance="right")

    H.clear_registry()
    H.register_video("golden://f_left.mp4", front_left_raw, fps=30.0)
    H.register_video("golden://f_right.mp4", front_right_raw, fps=30.0)
    H.register_video("golden://sp_left.mp4", side_pure_left_raw, fps=30.0)
    H.register_video("golden://sp_right.mp4", side_pure_right_raw, fps=30.0)
    H.register_video("golden://so_left.mp4", side_oblique_left_raw, fps=30.0)
    H.register_video("golden://so_right.mp4", side_oblique_right_raw, fps=30.0)
    H.register_video("golden://gs_right.mp4", golden_side_right_raw, fps=30.0)

    with H.replay_context():
        # 1. 正面：右式对左式模板 & 左式对右式模板 & 左式基线零漂移
        assert match_video([f_tpl_l], "golden://f_left.mp4", view="front")[
            0
        ].score == pytest.approx(
            match_video([f_tpl_l], "golden://f_left.mp4", target_stance="left", view="front")[
                0
            ].score
        )
        assert (
            match_video([f_tpl_l], "golden://f_right.mp4", target_stance="right", view="front")[
                0
            ].score
            >= 0.999
        )
        assert (
            match_video([f_tpl_r], "golden://f_left.mp4", target_stance="left", view="front")[
                0
            ].score
            >= 0.999
        )
        assert (
            match_video([f_tpl_r], "golden://f_right.mp4", target_stance="right", view="front")[
                0
            ].score
            >= 0.999
        )

        # 2. 固定侧面（纯侧 wr<0.35 + 斜侧 wr>=0.35 + golden side_src_raw）：归一化前互换得满分 1.0
        for tpl_l, tpl_r, vid_l, vid_r, right_raw in (
            (
                s_pure_tpl_l,
                s_pure_tpl_r,
                "golden://sp_left.mp4",
                "golden://sp_right.mp4",
                side_pure_right_raw,
            ),
            (
                s_obl_tpl_l,
                s_obl_tpl_r,
                "golden://so_left.mp4",
                "golden://so_right.mp4",
                side_oblique_right_raw,
            ),
        ):
            assert (
                match_video([tpl_l], vid_r, target_stance="right", view="side")[0].score >= 0.9999
            )
            assert match_video([tpl_r], vid_l, target_stance="left", view="side")[0].score >= 0.9999
            assert (
                match_video([tpl_r], vid_r, target_stance="right", view="side")[0].score >= 0.9999
            )
            bad_norm, _ = normalize_pose_xy_v3_batch(right_raw)
            tpl_loaded = load_template(tpl_l)
            bad_post = match_templates(
                mirror_pose_features(bad_norm, layout="pose33_v3"), [tpl_loaded], layout="pose33_v3"
            )
            assert bad_post[0].score < 0.7

        assert (
            match_video(
                [FIX_DIR / "side_template.npz"],
                "golden://gs_right.mp4",
                target_stance="right",
                view="side",
            )[0].score
            >= 0.9999
        )

        # 3. score_exam 端到端：左式考试配右式模板同样透传 target_stance="left"，右式考试配左式模板满分同构
        left_on_right_cfg = ExamScoringConfig(
            actions=("front_straight",),
            stance="left",
            scoring_mode="template_only",
            templates={
                "front_straight": ActionTemplateBinding(
                    "front_straight", str(f_tpl_r), str(s_obl_tpl_r)
                )
            },
        )
        seen_stances: list[tuple[str | None, str | None]] = []

        def spy_cmp(tpls, vid, **kwargs):
            seen_stances.append((kwargs.get("view"), kwargs.get("target_stance")))
            return [SimpleNamespace(score=1.0, start_frame=0, end_frame=29) for _ in tpls]

        score_exam(
            Path("golden://f_left.mp4"),
            Path("golden://so_left.mp4"),
            left_on_right_cfg,
            compare=spy_cmp,
            stop_evt=Event(),
        )
        assert seen_stances == [("front", "left"), ("side", "left")]

        res_lr = score_exam(
            Path("golden://f_left.mp4"),
            Path("golden://so_left.mp4"),
            left_on_right_cfg,
            stop_evt=Event(),
        )
        assert res_lr.front_score == pytest.approx(1.0, abs=1e-4)
        assert res_lr.side_score == pytest.approx(1.0, abs=1e-4)

        right_on_left_cfg = ExamScoringConfig(
            actions=("front_straight",),
            stance="right",
            scoring_mode="template_only",
            templates={
                "front_straight": ActionTemplateBinding(
                    "front_straight", str(f_tpl_l), str(s_obl_tpl_l)
                )
            },
        )
        res_rl = score_exam(
            Path("golden://f_right.mp4"),
            Path("golden://so_right.mp4"),
            right_on_left_cfg,
            stop_evt=Event(),
        )
        assert res_rl.front_score == pytest.approx(1.0, abs=1e-4)
        assert res_rl.side_score == pytest.approx(1.0, abs=1e-4)
    H.clear_registry()


def _make_combo_12s(kind: str, view: str) -> np.ndarray:
    """构造 12 秒（360 帧）连打合成原始序列：0-6s 为前段单动作，6-12s 为后段 2 次 per_repetition 动作。"""
    fps, n = 30.0, 360
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.96
    f_sh, f_el, f_wr, f_hp, f_kn, f_ak, f_hl, f_to = sides_for_stance("front", "left")
    r_sh, r_el, r_wr, r_hp, r_kn, r_ak, r_hl, r_to = sides_for_stance("rear", "left")
    base_pts = (
        {
            NOSE: (0.54, 0.14),
            MOUTH_L: (0.53, 0.16),
            MOUTH_R: (0.53, 0.16),
            f_sh: (0.50, 0.28),
            r_sh: (0.50, 0.28),
            f_hp: (0.50, 0.58),
            r_hp: (0.50, 0.58),
            f_el: (0.54, 0.36),
            f_wr: (0.58, 0.22),
            r_el: (0.53, 0.36),
            r_wr: (0.56, 0.22),
            f_kn: (0.58, 0.74),
            f_ak: (0.62, 0.90),
            f_hl: (0.61, 0.92),
            f_to: (0.65, 0.92),
            r_kn: (0.43, 0.74),
            r_ak: (0.41, 0.90),
            r_hl: (0.40, 0.92),
            r_to: (0.44, 0.92),
        }
        if view == "side"
        else {
            NOSE: (0.50, 0.14),
            f_sh: (0.40, 0.28),
            r_sh: (0.60, 0.28),
            f_el: (0.40, 0.36),
            f_wr: (0.44, 0.22),
            r_el: (0.60, 0.36),
            r_wr: (0.56, 0.22),
            f_hp: (0.44, 0.58),
            r_hp: (0.56, 0.58),
            f_kn: (0.50, 0.74),
            r_kn: (0.50, 0.74),
            f_ak: (0.50, 0.90),
            r_ak: (0.50, 0.90),
        }
    )
    for idx, xy in base_pts.items():
        lm[:, idx, :2] = xy
    if kind == "punch":
        times = np.arange(n) / fps
        for t0 in (1.5, 7.5, 9.5):
            for wrist, elbow, ps, pe in (
                (f_wr, f_el, t0, t0 + 0.3),
                (r_wr, r_el, t0 + 0.4, t0 + 0.7),
            ):
                inside = (times >= ps) & (times <= pe)
                reach = 0.22 * (1.0 - np.abs(2.0 * (times[inside] - ps) / (pe - ps) - 1.0))
                if view == "side":
                    lm[inside, wrist, 0] += reach
                    lm[inside, elbow, 0] += 0.5 * reach
                else:
                    lm[inside, wrist, 1] -= 0.08 * reach / 0.22
        return lm

    for s_f, kn, ak, hl, to, bx, dx in (
        (45, f_kn, f_ak, f_hl, f_to, 0.62, 0.22),
        (225, r_kn, r_ak, r_hl, r_to, 0.41, 0.42),
        (285, r_kn, r_ak, r_hl, r_to, 0.41, 0.42),
    ):
        for i in range(s_f, s_f + 23):
            u = (i - s_f) / 10.0 if i <= s_f + 10 else (s_f + 22 - i) / 12.0
            if view == "side":
                ay = 0.90 - 0.25 * u
                ax = bx + dx * u
                lm[i, ak, :2] = (ax, ay)
                lm[i, kn, :2] = (ax - 0.08, 0.55 + (ay - 0.55) * 0.55)
                lm[i, to, :2] = (ax + 0.04, ay)
                lm[i, hl, :2] = (ax - 0.02, ay + 0.02)
            else:
                lm[i, ak, 1] = 0.90 - 0.25 * u
                lm[i, kn, 1] = 0.74 - 0.15 * u
    return lm


@pytest.mark.parametrize(
    ("kind", "actions"),
    [
        ("punch", ("straight_combo", "step_straight_combo")),
        ("kick", ("front_low_kick", "rear_low_kick")),
    ],
)
def test_multi_action_12s_isolates_per_repetition_slicing_with_default_windows(
    kind: str, actions: tuple[str, str], tmp_path: Path
) -> None:
    """[P0-3] 12s 连打含 per_repetition 动作在默认 compare_windows 下必须先切片再切次，绝不吞入前段动作。"""
    front_raw, side_raw = _make_combo_12s(kind, "front"), _make_combo_12s(kind, "side")
    full_raw = Pose33RawSeries(
        side_raw, {"fps": 30.0, "width": 720, "height": 720, "frame_count": 360, "start_frame": 0}
    )
    assert len(action_side_repetitions(full_raw, actions[1], FeedbackConfig())) == 3

    def _tpl(name: str, raw: np.ndarray, lo: int, hi: int) -> Path:
        feats, _ = normalize_pose_xy_v3_batch(raw[lo:hi])
        return _write_tpl(
            tmp_path / name,
            features=feats,
            meta_extra={
                "pose_variant": "heavy",
                "feature_layout": "pose33_v3",
                "normalizer_version": "v3",
            },
        )

    cfg = ExamScoringConfig(
        actions=actions,
        scoring_mode="hybrid",
        templates={
            actions[0]: ActionTemplateBinding(
                actions[0],
                str(_tpl(f"{kind}_f0.npz", front_raw, 40, 75)),
                str(_tpl(f"{kind}_s0.npz", side_raw, 40, 75)),
            ),
            actions[1]: ActionTemplateBinding(
                actions[1],
                str(_tpl(f"{kind}_f1.npz", front_raw, 220, 255)),
                str(_tpl(f"{kind}_s1.npz", side_raw, 220, 255)),
            ),
        },
    )
    H.clear_registry()
    H.register_video(f"golden://{kind}_f12.mp4", front_raw, fps=30.0, width=720, height=720)
    H.register_video(f"golden://{kind}_s12.mp4", side_raw, fps=30.0, width=720, height=720)
    with H.replay_context():
        res = score_exam(
            Path(f"golden://{kind}_f12.mp4"),
            Path(f"golden://{kind}_s12.mp4"),
            cfg,
            stop_evt=Event(),
        )
    H.clear_registry()

    assert res.exam_scoring is not None
    second = res.exam_scoring["actions"][1]
    assert second["action"] == actions[1] and len(second["repetitions"]) == 2
    assert (
        all(rep["start"] >= 180 for rep in second["repetitions"])
        and "repetition_note" not in second
    )
    assert len(res.action_scores[1]["repetitions"]) == 2
    ev_details = second["shared_action_record"]["eventDetails"]
    assert ev_details and all(float(ev["start"]) >= 6.0 for ev in ev_details)


def test_recalculate_exam_scores_right_stance_idempotent_confirmed_and_sim_validation() -> None:
    """[P1-8] 右式连续重算幂等、confirmed 保持原机判且拒 unable、similarity_score 严校验。"""
    pass_chk = {
        **_make_check("c_pass", view="front", state="pass").__dict__,
        "machine_status": "pass",
        "deduction_points": 10.0,
    }
    viol_chk = {
        **_make_check("c_viol", view="front", state="violation").__dict__,
        "machine_status": "violation",
        "deduction_points": 10.0,
    }
    unable_chk = {
        **_make_check("c_unable", view="front", state="unable").__dict__,
        "machine_status": "unable",
        "deduction_points": 10.0,
    }

    r1 = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "stance": "right",
                "similarity_score": 0.9,
                "checks": [pass_chk],
            }
        ],
        stance="right",
    )
    r2 = recalculate_exam_scores(r1["actions"])
    assert r1["stance"] == "right" and r1["actions"][0]["stance"] == "right"
    assert r2["stance"] == "right" and r2["actions"][0]["stance"] == "right"

    pass_confirmed = apply_review_override(pass_chk, {"status": "confirmed", "note": "确认通过"})
    assert (
        pass_confirmed["effective_status"] == "pass" and pass_confirmed["applied_deduction"] == 0.0
    )
    assert pass_confirmed["review"]["verdict"] == "pass"

    viol_confirmed = apply_review_override(viol_chk, {"status": "confirmed"})
    assert viol_confirmed["effective_status"] == "violation" and viol_confirmed[
        "applied_deduction"
    ] == pytest.approx(10.0)

    with pytest.raises(ValueError, match="confirmed"):
        apply_review_override(unable_chk, {"status": "confirmed"})

    for bad_sim in (
        True,
        False,
        -0.01,
        1.01,
        85.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        "0.8",
    ):
        with pytest.raises(ValueError):
            recalculate_exam_scores(
                [{"action": "front_straight", "similarity_score": bad_sim, "checks": [pass_chk]}],
                scoring_mode="template_only",
            )
