# -*- coding: utf-8 -*-
"""目标肢体发力段分解、小投影/伴随转体恢复、互补组合段、非对称双臂起伏与重叠实例边界回归。"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    recalculate_exam_scores,
    score_exam,
)
from core.evaluation.scoring.exam_action_phases import (
    extract_channel_core,
    segments_respect_catalog_order,
)
from core.evaluation.scoring.exam_clock import ViewClock
from core.evaluation.scoring.exam_instances import DynamicMatchEvidence, discover_action_instances
from core.pose.extract import pose_cache
from core.reporting import build_exam_report_model, render_exam_html, render_report_text
from tests.test_exam_dual_alignment import (
    _combo_punch_clip,
    _expected_dtw_score,
    _inject_pose_cache,
    _punch_clip,
    _save_tpl,
)


@pytest.mark.parametrize("scale", [0.04, 0.0])
def test_small_z_projection_blocks_cross_round_and_keeps_same_round(
    tmp_path: Path, scale: float
) -> None:
    """正面沿深度轴小投影或零投影时，跨轮仍须重对齐至单轮实例，同轮保留满分。"""
    f_good, s_good = _punch_clip("front"), _punch_clip("side")
    s_dev = _punch_clip("side", deviated=True)
    f_guard, s_guard = np.repeat(f_good[:1], 60, axis=0), np.repeat(s_good[:1], 60, axis=0)
    f_tiny = f_good[:1] + scale * (f_good - f_good[:1])

    ft, qf = _save_tpl(
        tmp_path / f"z_f_{scale}.npz", np.concatenate([f_guard, f_tiny]), view="front"
    )
    st, qs = _save_tpl(
        tmp_path / f"z_s_{scale}.npz", np.concatenate([s_guard, s_good]), view="side"
    )
    expected_best = max(
        0.5 * (_expected_dtw_score(qf, f_guard) + _expected_dtw_score(qs, s_good)),
        0.5 * (_expected_dtw_score(qf, f_tiny) + _expected_dtw_score(qs, s_dev)),
    )
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", ft, st)},
    )
    fv, sv = tmp_path / f"z_f_{scale}.mp4", tmp_path / f"z_s_{scale}.mp4"
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_guard, f_tiny]))
        _inject_pose_cache(sv, np.concatenate([s_good, s_dev]))
        res_cross = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())

    assert res_cross.combined_score == pytest.approx(expected_best, abs=1e-4)
    assert res_cross.front_segment is not None and res_cross.front_segment[1] <= 59
    assert res_cross.side_segment is not None and res_cross.side_segment[1] <= 59
    assert res_cross.exam_scoring is not None
    align = res_cross.exam_scoring["actions"][0]["dual_alignment"]
    assert align["status"] == "realigned" and align["conflict"] is True

    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_guard, f_tiny]))
        _inject_pose_cache(sv, np.concatenate([s_guard, s_good]))
        res_same = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
    assert res_same.combined_percent == 100
    if scale > 0.0:
        assert res_same.exam_scoring is not None
        assert res_same.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"


@pytest.mark.parametrize("ratio", [0.75, 0.90])
def test_front_torso_twist_counter_pull_blocks_cross_round_and_keeps_same_round(
    tmp_path: Path, ratio: float
) -> None:
    """正面出拳时非出拳手 75%–90% 反 X 同 Y 转体伴随移动不得抹空发力核心，跨轮禁拼满分。"""
    f_good, s_good = _punch_clip("front"), _punch_clip("side")
    s_dev = _punch_clip("side", deviated=True)
    f_guard, s_guard = np.repeat(f_good[:1], 60, axis=0), np.repeat(s_good[:1], 60, axis=0)

    f_tw = f_good.copy()
    dx_l = f_good[:, 13:23:2, 0] - f_good[:1, 13:23:2, 0]
    dy_l = f_good[:, 13:23:2, 1] - f_good[:1, 13:23:2, 1]
    f_tw[:, 14:24:2, 0] = f_good[:1, 14:24:2, 0] - ratio * dx_l
    f_tw[:, 14:24:2, 1] = f_good[:1, 14:24:2, 1] + ratio * dy_l

    ft, qf = _save_tpl(
        tmp_path / f"tw_f_{ratio}.npz", np.concatenate([f_guard, f_tw]), view="front"
    )
    st, qs = _save_tpl(
        tmp_path / f"tw_s_{ratio}.npz", np.concatenate([s_guard, s_good]), view="side"
    )
    expected_best = max(
        0.5 * (_expected_dtw_score(qf, f_guard) + _expected_dtw_score(qs, s_good)),
        0.5 * (_expected_dtw_score(qf, f_tw) + _expected_dtw_score(qs, s_dev)),
    )
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", ft, st)},
    )
    fv, sv = tmp_path / f"tw_f_{ratio}.mp4", tmp_path / f"tw_s_{ratio}.mp4"
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_guard, f_tw]))
        _inject_pose_cache(sv, np.concatenate([s_good, s_dev]))
        res_cross = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())

    assert res_cross.combined_percent is not None and res_cross.combined_percent < 100
    assert res_cross.combined_score == pytest.approx(expected_best, abs=1e-4)
    assert res_cross.exam_scoring is not None
    assert res_cross.exam_scoring["actions"][0]["dual_alignment"]["status"] == "realigned"

    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_guard, f_tw]))
        _inject_pose_cache(sv, np.concatenate([s_guard, s_good]))
        res_same = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
    assert res_same.combined_percent == 100
    assert res_same.exam_scoring is not None
    assert res_same.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"


@pytest.mark.parametrize("scale", [0.04, 0.0])
def test_complementary_combo_views_preserve_full_match_and_block_cross_round(
    tmp_path: Path, scale: float
) -> None:
    """组合拳双视角各自仅看清不同拳段时，精确同轮保留 100 分，跨轮与倒序仍被拦下。"""
    ff = _combo_punch_clip("front", rear_hand=False)
    fr = _combo_punch_clip("front", rear_hand=True)
    sf = _combo_punch_clip("side", rear_hand=False)
    sr = _combo_punch_clip("side", rear_hand=True)
    fc = np.concatenate([ff[:1] + scale * (ff - ff[:1]), fr])
    sc = np.concatenate([sf, sr[:1] + scale * (sr - sr[:1])])

    ft, _ = _save_tpl(tmp_path / f"cc_f_{scale}.npz", fc, view="front")
    st, _ = _save_tpl(tmp_path / f"cc_s_{scale}.npz", sc, view="side")
    fv, sv = tmp_path / f"cc_f_{scale}.mp4", tmp_path / f"cc_s_{scale}.mp4"

    for mode in ("template_only", "hybrid"):
        cfg = ExamScoringConfig(
            actions=("straight_combo",),
            scoring_mode=mode,
            templates={"straight_combo": ActionTemplateBinding("straight_combo", ft, st)},
        )
        with pose_cache():
            _inject_pose_cache(fv, fc)
            _inject_pose_cache(sv, sc)
            res = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
        assert res.exam_scoring is not None
        assert res.exam_scoring["similarity_score"] == pytest.approx(1.0, abs=1e-4)
        align = res.exam_scoring["actions"][0]["dual_alignment"]
        assert align["status"] == "agreed" and align["conflict"] is False
        assert res.front_segment == (0, 105)
        if scale > 0.0:
            assert res.side_segment == (0, 105)
        if mode == "template_only":
            assert res.combined_percent == 100

    # 跨轮反例：正面第 2 轮命中完整组合、侧面第 1 轮命中且第 2 轮偏移 -> 严禁拼 100
    f_guard = np.repeat(fc[:1], 120, axis=0)
    s_dev = np.concatenate(
        [_punch_clip("side", deviated=True), _punch_clip("side", deviated=True, rear_hand=True)]
    )
    cfg_tpl = ExamScoringConfig(
        actions=("straight_combo",),
        scoring_mode="template_only",
        templates={"straight_combo": ActionTemplateBinding("straight_combo", ft, st)},
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_guard, fc]))
        _inject_pose_cache(sv, np.concatenate([sc, s_dev]))
        res_cross = score_exam(fv, sv, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_cross.combined_percent is not None and res_cross.combined_percent < 100
    assert res_cross.exam_scoring is not None
    assert res_cross.exam_scoring["actions"][0]["dual_alignment"]["status"] == "realigned"

    # 目录前后序校验：前手晚于后手时返回 False
    assert segments_respect_catalog_order(
        "straight_combo", {"rear_straight": (2.5, 3.5)}, {"front_straight": (0.5, 1.5)}, tol=0.1
    )
    assert not segments_respect_catalog_order(
        "straight_combo", {"rear_straight": (0.5, 1.5)}, {"front_straight": (2.5, 3.5)}, tol=0.1
    )


def test_asymmetric_fifty_percent_bilateral_bob_and_slow_drift_preserve_real_punch(
    tmp_path: Path,
) -> None:
    """50% 左右幅差的双手同向起伏准备段不压过真实出拳，同轮保留 100 分、跨轮对齐真实第 1 轮。"""
    f_good, s_good = _punch_clip("front"), _punch_clip("side")
    s_dev = _punch_clip("side", deviated=True)
    f_guard, s_guard = np.repeat(f_good[:1], 60, axis=0), np.repeat(s_good[:1], 60, axis=0)
    u = np.sin(np.linspace(0, np.pi, 45))[:, None]

    f_bob = np.repeat(f_good[:1], 45, axis=0).copy()
    s_bob = np.repeat(s_good[:1], 45, axis=0).copy()
    for arr in (f_bob, s_bob):
        arr[:, 15:23:2, 1] += 0.12 * u
        arr[:, 13, 1] += 0.06 * u[:, 0]
        arr[:, 16:24:2, 1] += 0.06 * u
        arr[:, 14, 1] += 0.03 * u[:, 0]

    f_tpl_seq = np.concatenate([f_bob, f_guard, f_good])
    s_tpl_seq = np.concatenate([s_bob, s_guard, s_good])
    ft, qf = _save_tpl(tmp_path / "b50_f.npz", f_tpl_seq, view="front")
    st, qs = _save_tpl(tmp_path / "b50_s.npz", s_tpl_seq, view="side")
    r1_dual = 0.5 * (
        _expected_dtw_score(qf, np.concatenate([f_bob, f_guard]))
        + _expected_dtw_score(qs, np.concatenate([s_bob, s_good]))
    )
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", ft, st)},
    )
    fv, sv = tmp_path / "b50_f.mp4", tmp_path / "b50_s.mp4"

    with pose_cache():
        _inject_pose_cache(fv, f_tpl_seq)
        _inject_pose_cache(sv, s_tpl_seq)
        res_same = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
    assert res_same.combined_percent == 100
    assert res_same.front_segment == (0, 150) and res_same.side_segment == (0, 150)
    assert res_same.exam_scoring is not None
    assert res_same.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"

    with pose_cache():
        _inject_pose_cache(fv, f_tpl_seq)
        _inject_pose_cache(sv, np.concatenate([s_bob, s_good, s_dev]))
        res_cross = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
    assert res_cross.combined_percent == 99
    assert res_cross.combined_score == pytest.approx(r1_dual, abs=1e-4)
    assert res_cross.side_segment == (0, 90)
    assert res_cross.exam_scoring is not None
    assert res_cross.exam_scoring["actions"][0]["dual_alignment"]["status"] == "realigned"

    # 长时长低幅缓动（90 帧 0.10）不得凭帧数累加压过真实短促出拳峰值（20 帧 0.45）
    d_prof = np.zeros(180, dtype=np.float64)
    v_prof = np.zeros(180, dtype=np.float64)
    d_prof[10:100] = 0.10
    v_prof[10:100] = 0.005
    d_prof[130:150] = 0.45 * np.sin(np.linspace(0, np.pi, 20))
    v_prof[130:150] = 0.06
    core = extract_channel_core(d_prof, v_prof, fps=30.0)
    assert core is not None and core[0] >= 125 and core[1] <= 155


def test_overlapping_disjoint_cores_preserve_active_bounds_in_discovered_instances() -> None:
    """不相交但部分重叠的双核心拆分为候选实例时，每个实例的 window_s 必须完整包裹自身 active_s。"""
    t_arr = np.arange(240, dtype=np.float64) / 30.0
    clk = ViewClock(
        fps=30.0,
        n_frames=240,
        times=t_arr,
        decoded=np.ones(240, dtype=bool),
        detected=np.ones(240, dtype=bool),
        from_ms=False,
    )
    zeros = np.zeros((240, 22, 2), dtype=np.float32)

    ev_ov = DynamicMatchEvidence(
        is_dynamic=True,
        front_feats=zeros,
        side_feats=zeros,
        front_active_sec=(0.5, 3.5),
        side_active_sec=(2.5, 5.5),
    )
    insts = discover_action_instances(ev_ov, clk, clk)
    assert len(insts) == 2
    for inst in insts:
        assert inst.window_s[0] <= inst.active_s[0]
        assert inst.window_s[1] >= inst.active_s[1]
        assert 0.0 <= inst.window_s[0] <= inst.window_s[1] <= float(t_arr[-1])

    ev_sep = DynamicMatchEvidence(
        is_dynamic=True,
        front_feats=zeros,
        side_feats=zeros,
        front_active_sec=(2.0, 3.0),
        side_active_sec=(4.0, 5.0),
    )
    sep_insts = discover_action_instances(ev_sep, clk, clk)
    assert len(sep_insts) == 2
    assert sep_insts[0].window_s[1] < sep_insts[1].window_s[0]
    for inst in sep_insts:
        assert inst.window_s[0] <= inst.active_s[0] and inst.window_s[1] >= inst.active_s[1]


def test_hybrid_zero_checks_with_unavailable_similarity_never_claims_completed() -> None:
    """混合模式无规则项且模板相似度不可用时，标题须提示复核与暂定分，严禁误报考试评定完成。"""
    es_all = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "stance": "left",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "双摄无共同有效覆盖",
                "checks": [],
            }
        ],
        scoring_mode="hybrid",
    )
    m_all = build_exam_report_model(es_all, student_id="Z1", student_name="甲")
    assert "考试评定完成" not in m_all.headline.title
    assert "模板相似度不可用" in m_all.headline.title and "请考官复核" in m_all.headline.title
    assert "暂定得分" in m_all.headline.title
    assert m_all.headline.status_tone == "notice" and m_all.headline.level == "warning"
    assert "当前综合分为规则暂定分" in m_all.headline.subtitle

    es_part = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "stance": "left",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "双摄无共同有效覆盖",
                "checks": [],
            },
            {"action": "rear_straight", "stance": "left", "similarity_score": 0.60, "checks": []},
        ],
        scoring_mode="hybrid",
    )
    m_part = build_exam_report_model(es_part, student_id="Z2", student_name="乙")
    assert "考试评定完成" not in m_part.headline.title
    assert (
        "部分动作模板相似度不可用" in m_part.headline.title
        and "请考官复核" in m_part.headline.title
    )
    assert (
        "前手直拳" in m_part.headline.subtitle and "后手直拳的模板成绩" in m_part.headline.subtitle
    )
    assert "当前综合分为规则暂定分" not in m_part.headline.subtitle
    assert "部分动作模板相似度不可用" in render_report_text(m_part)
    assert "部分动作模板相似度不可用" in render_exam_html(m_part)

    es_ok = recalculate_exam_scores(
        [{"action": "front_straight", "stance": "left", "similarity_score": 0.90, "checks": []}],
        scoring_mode="hybrid",
    )
    m_ok = build_exam_report_model(es_ok, student_id="Z3", student_name="丙")
    assert "考试评定完成" in m_ok.headline.title and m_ok.headline.status_tone == "info"


def _wrong_posture_clip(base_frame: np.ndarray, n: int) -> np.ndarray:
    arr = np.repeat(base_frame[:1], n, axis=0).copy()
    arr[:, 15:23:2, :2] = (0.1, 0.9)
    arr[:, 16:24:2, :2] = (0.9, 0.9)
    return arr


def test_pre_punch_static_guard_never_masks_wrong_posture_single_or_two_rounds(
    tmp_path: Path,
) -> None:
    """出拳前静态护位严禁掩盖出拳期错姿：短核心经 #98 门禁拒分，足长核心诚实计 66 分。"""
    f_punch = _punch_clip("front", duration_s=1.0)
    s_punch = _punch_clip("side", duration_s=1.0)
    f_guard = np.repeat(f_punch[:1], 30, axis=0)
    s_guard = np.repeat(s_punch[:1], 30, axis=0)
    f_tpl_seq = np.concatenate([f_guard, f_punch], axis=0)
    s_tpl_seq = np.concatenate([s_guard, s_punch], axis=0)
    f_tpl, _ = _save_tpl(tmp_path / "guard_f.npz", f_tpl_seq, view="front")
    s_tpl, _ = _save_tpl(tmp_path / "guard_s.npz", s_tpl_seq, view="side")

    f_wrong35 = _wrong_posture_clip(f_punch, 35)
    s_wrong35 = _wrong_posture_clip(s_punch, 35)

    # 1. 短发力核心（14f < #98 有效覆盖门禁 21f）：正面错姿、紧贴边界帧与双轮均不合格时，不得凑出虚假高分
    b6_f = np.concatenate([f_guard[:25], f_wrong35], axis=0)
    b6_s = s_tpl_seq
    fv, sv = tmp_path / "b6_f.mp4", tmp_path / "b6_s.mp4"
    for mode in ("template_only", "hybrid"):
        cfg = ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode=mode,
            templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
        )
        with pose_cache():
            _inject_pose_cache(fv, b6_f)
            _inject_pose_cache(sv, b6_s)
            res = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
        assert res.exam_scoring is not None
        assert res.exam_scoring["similarity_score"] is None
        assert res.exam_scoring.get("similarity_unavailable") is True
        if mode == "template_only":
            assert res.combined_score is None and res.combined_percent is None

    b6_late_f = np.concatenate(
        [np.repeat(f_punch[:1], 46, axis=0), _wrong_posture_clip(f_punch, 14)]
    )
    cfg_tpl = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, b6_late_f)
        _inject_pose_cache(sv, b6_s)
        res_late = score_exam(fv, sv, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_late.combined_score is None and res_late.combined_percent is None
    assert res_late.exam_scoring is not None and res_late.exam_scoring.get("similarity_unavailable")

    b4_f = np.concatenate([f_tpl_seq, f_guard[:25], f_wrong35], axis=0)
    b4_s = np.concatenate([s_guard[:25], s_wrong35, s_tpl_seq], axis=0)
    with pose_cache():
        _inject_pose_cache(fv, b4_f)
        _inject_pose_cache(sv, b4_s)
        res_b4 = score_exam(fv, sv, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_b4.combined_score is None and res_b4.combined_percent is None
    assert res_b4.exam_scoring is not None and res_b4.exam_scoring.get("similarity_unavailable")

    # 2. 足长发力核心（29f >= #98 27f 覆盖门禁）：出拳期紧缩重匹配通过门禁，诚实计出 66 分且锁定发力窗
    f_p2 = _punch_clip("front", duration_s=2.0)
    s_p2 = _punch_clip("side", duration_s=2.0)
    f_g15, s_g15 = np.repeat(f_p2[:1], 15, axis=0), np.repeat(s_p2[:1], 15, axis=0)
    f_t2_seq, s_t2_seq = (
        np.concatenate([f_g15, f_p2], axis=0),
        np.concatenate([s_g15, s_p2], axis=0),
    )
    f_t2, q_f2 = _save_tpl(tmp_path / "guard2_f.npz", f_t2_seq, view="front")
    s_t2, q_s2 = _save_tpl(tmp_path / "guard2_s.npz", s_t2_seq, view="side")
    f_w50 = _wrong_posture_clip(f_p2, 50)
    honest_wide = 0.5 * (
        _expected_dtw_score(q_f2, f_w50[6:35]) + _expected_dtw_score(q_s2, s_t2_seq)
    )
    assert honest_wide < 0.70
    cfg_w = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_t2, s_t2)},
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_g15, f_p2[:10], f_w50], axis=0))
        _inject_pose_cache(sv, s_t2_seq)
        res_w = score_exam(fv, sv, cfg_w, parallel=False, stop_evt=Event())
    assert res_w.combined_score == pytest.approx(honest_wide, abs=1e-4)
    assert res_w.combined_percent == int(round(honest_wide * 100))
    assert res_w.front_segment is not None and res_w.front_segment[0] >= 31


def test_leading_guard_cross_round_blocks_pre_punch_collapse_and_keeps_zero_scale_same_round(
    tmp_path: Path,
) -> None:
    """模板含 30f 前导静止时，常规与 0.04x 跨轮须诚实落至同轮真实出拳而非护位塌缩，0.0x 同轮保持满分。"""
    f_punch = _punch_clip("front", duration_s=1.0)
    s_punch = _punch_clip("side", duration_s=1.0)
    f_dev = _punch_clip("front", duration_s=1.0, deviated=True)
    s_dev = _punch_clip("side", duration_s=1.0, deviated=True)
    f_guard = np.repeat(f_punch[:1], 30, axis=0)
    s_guard = np.repeat(s_punch[:1], 30, axis=0)
    f_tpl_seq = np.concatenate([f_guard, f_punch], axis=0)
    s_tpl_seq = np.concatenate([s_guard, s_punch], axis=0)
    f_tpl, q_f = _save_tpl(tmp_path / "lg_f.npz", f_tpl_seq, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "lg_s.npz", s_tpl_seq, view="side")
    fv, sv = tmp_path / "lg_f.mp4", tmp_path / "lg_s.mp4"

    # 1. 常规跨轮：第 2 轮短核心退化被 #98 与阶段护栏拦截，诚实选中第 1 轮双面同次真实出拳（98 分 < 100）
    cr_f = np.concatenate([f_guard, f_punch, f_guard, f_dev], axis=0)
    cr_s = np.concatenate([s_guard, s_dev, s_guard, s_punch], axis=0)
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, cr_f)
        _inject_pose_cache(sv, cr_s)
        res_cr = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
    exp_cr_r1 = 0.5 * (
        _expected_dtw_score(q_f, f_tpl_seq)
        + _expected_dtw_score(q_s, np.concatenate([s_guard, s_dev]))
    )
    assert res_cr.combined_percent is not None and res_cr.combined_percent <= 98
    assert res_cr.combined_score == pytest.approx(exp_cr_r1, abs=1e-4)
    assert res_cr.front_segment is not None and res_cr.front_segment[1] <= 59
    assert res_cr.side_segment is not None and res_cr.side_segment[1] <= 59

    # 2. 0.04x 模板跨轮：同样不得借前导护位打出 100 分，诚实落在第 1 轮真实双面同次出拳
    f004 = f_punch[:1] + 0.04 * (f_punch - f_punch[:1])
    f004_tpl_seq = np.concatenate([f_guard, f004], axis=0)
    f004_tpl, q_f004 = _save_tpl(tmp_path / "lg_f004.npz", f004_tpl_seq, view="front")
    cfg004 = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f004_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_guard, f004, f_guard, f_dev], axis=0))
        _inject_pose_cache(sv, cr_s)
        res_004 = score_exam(fv, sv, cfg004, parallel=False, stop_evt=Event())
    exp_004_r1 = 0.5 * (
        _expected_dtw_score(q_f004, f004_tpl_seq)
        + _expected_dtw_score(q_s, np.concatenate([s_guard, s_dev]))
    )
    assert res_004.combined_percent is not None and res_004.combined_percent < 100
    assert res_004.combined_score == pytest.approx(exp_004_r1, abs=1e-4)
    assert res_004.front_segment is not None and res_004.front_segment[1] <= 59
    assert res_004.side_segment is not None and res_004.side_segment[1] <= 59

    # 3. 0.0x 同轮（30f 前导护位）：正面全程静态零投影与侧面标准出拳同轮仍保持 100 分不退化
    f000_seq = np.repeat(f_punch[:1], 60, axis=0)
    f000_tpl, _ = _save_tpl(tmp_path / "lg_f000.npz", f000_seq, view="front")
    cfg000 = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f000_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, f000_seq)
        _inject_pose_cache(sv, s_tpl_seq)
        res_000 = score_exam(fv, sv, cfg000, parallel=False, stop_evt=Event())
    assert res_000.combined_percent == 100
    assert res_000.combined_score == pytest.approx(1.0, abs=1e-4)


def test_dual_alignment_seam_with_single_view_unavailable_preserves_fallback_and_no_crash(
    tmp_path: Path,
) -> None:
    """#97 × #98 接缝：单侧有效帧不足返回 available=False/score=None 时，平滑降级为单侧并保留说明。"""
    f_good, s_good = _punch_clip("front"), _punch_clip("side")
    f_tpl, _ = _save_tpl(tmp_path / "seam_f.npz", f_good, view="front")
    s_tpl, _ = _save_tpl(tmp_path / "seam_s.npz", s_good, view="side")
    fv, sv = tmp_path / "seam_f.mp4", tmp_path / "seam_s.mp4"
    det_bad = np.zeros(len(f_good), dtype=bool)
    det_bad[:3] = True
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, f_good, detected=det_bad)
        _inject_pose_cache(sv, s_good)
        res = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
    assert res.front_score is None and res.side_score == pytest.approx(1.0, abs=1e-4)
    assert res.combined_percent == 100
    assert res.exam_scoring is not None
    assert "正面" in str(res.exam_scoring.get("similarity_note") or "")
    assert res.exam_scoring["actions"][0].get("dual_alignment") is None
