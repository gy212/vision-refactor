# -*- coding: utf-8 -*-
"""Issue #98 回归测试：无效关键点占位坐标隔离、掩码 DTW、覆盖率闸门与考试不可用表达。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apps.tk.controllers.compare import compare_report
from apps.tk.controllers.exam_display import format_score_table_row
from apps.tk.controllers.recording_status import compare_display
from core.evaluation import (
    COMPARE,
    EXAM_POOL_TEMPLATES,
    POSE33_BASELINE,
    ActionTemplateBinding,
    ExamScoringConfig,
    compare_dual_streams,
    load_template,
    match_query,
    match_templates,
    match_video,
    recalculate_exam_scores,
    score_exam,
    score_from_avg_cost,
)
from core.pose import (
    EngineSpec,
    PoseSequence,
    SourceMeta,
    derive_valid_mask,
    mirror_joint_valid_mask,
    mirror_pose_features,
    normalize_pose_body_core_v1,
    normalize_pose_xy_v3_batch_with_mask,
    normalize_pose_xy_v3_with_mask,
    swap_raw_landmarks_lr,
)
from core.recording import SegmentUpdate, result_payload
from core.reporting import build_exam_report_model, export_exam_html, render_report_text
from core.services import create_template_from_video
from core.workflows import (
    ExamCandidate,
    ExamScorebook,
    apply_segment_update,
    export_row_html,
    write_scorebook_xlsx,
)
from core.workflows.exam.records import row_from_dict, row_to_dict
from tests import golden_harness as H
from tests.tk_headless_doubles import headless_tk  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pose_clip(
    n_frames: int = 16,
    *,
    r: float = 0.3499,
    dynamic: bool = False,
) -> np.ndarray:
    """构造与 Issue #98 最小复现脚本同构的 (T, 33, 4) 合成姿态序列。"""
    p = np.zeros((n_frames, 33, 4), dtype=np.float32)
    p[:, :, :2] = (0.50, 0.46)
    p[:, :, 3] = 1.0
    for side, s in ((0, 1), (1, -1)):
        p[:, 11 + side, :2] = (0.5 + 0.15 * s * r, 0.30)
        p[:, 13 + side, :2] = (0.5 + 0.07 * s, 0.43)
        p[:, 15 + side : 23 : 2, :2] = (0.5 + 0.10 * s, 0.28)
        p[:, 23 + side, :2] = (0.5 + 0.04 * s, 0.60)
        p[:, 25 + side, :2] = (0.5 + 0.06 * s, 0.76)
        p[:, 27 + side : 33 : 2, :2] = (0.5 + 0.09 * s, 0.93)
    if dynamic:
        t = np.linspace(0.0, 2.0 * np.pi, n_frames, dtype=np.float32)
        p[:, 15, 0] += 0.08 * np.sin(t)
        p[:, 16, 0] -= 0.06 * np.cos(t)
        p[:, 13, 1] += 0.04 * np.sin(t)
    return p


def _make_pose_sequence(raw: np.ndarray, detected: np.ndarray | None = None) -> PoseSequence:
    n = int(raw.shape[0])
    det = np.ones((n,), dtype=bool) if detected is None else np.asarray(detected, dtype=bool)
    meta = SourceMeta(
        video="synthetic.mp4",
        fps=30.0,
        fps_reported=30.0,
        frame_count=n,
        width=640,
        height=480,
        engine=EngineSpec(pose_variant="heavy", running_mode="video", enable_hands=False),
        profile="formal",
        tracking="sequential",
        validity_policy="mediapipe_visibility",
        valid_conf_thr=0.5,
        frames_scanned=n,
    )
    return PoseSequence(
        landmarks=raw.astype(np.float64),
        detected=det,
        decoded=np.ones((n,), dtype=bool),
        frame_index=np.arange(n, dtype=np.int64),
        t_ms=np.arange(n, dtype=np.int64) * 33,
        source_wh=np.tile(np.array([[640, 480]], dtype=np.int64), (n, 1)),
        meta=meta,
    )


def _score_pct(avg_cost: float) -> float:
    return round(100.0 * score_from_avg_cost(avg_cost, POSE33_BASELINE), 5)


# --------------------------------------------------------------------------- #
# 1) L2 归一化：锚点有效性与局部非锚点隔离、PoseSequence 补帧掩码
# --------------------------------------------------------------------------- #
def test_hidden_wrist_placeholders_do_not_change_normalized_features_or_score():
    """Issue #98 核心反例：隐藏左腕 15 后任意改动占位坐标，特征与 DTW 得分完全一致。"""
    q_raw = _make_pose_clip(16)
    q, q_ok, q_mask = normalize_pose_xy_v3_batch_with_mask(q_raw)
    assert q_ok.all() and q_mask.all()

    a = _make_pose_clip(16)
    a[:, 15, 3] = 0.0
    b = a.copy()
    b[:, 15, :2] = (0.02, 0.86)
    c = a.copy()
    c[:, 15, :2] = (np.nan, 99.0)

    ma, mb = derive_valid_mask(a), derive_valid_mask(b)
    assert np.array_equal(ma, mb) and np.array_equal(a[ma], b[mb])

    fa, va, ja = normalize_pose_xy_v3_batch_with_mask(a)
    fb, vb, jb = normalize_pose_xy_v3_batch_with_mask(b)
    fc, vc, jc = normalize_pose_xy_v3_batch_with_mask(c)
    assert va.all() and vb.all() and vc.all()
    assert np.array_equal(fa, fb) and np.array_equal(fa, fc)
    assert np.array_equal(ja, jb) and np.array_equal(ja, jc)
    assert not ja[:, 4].any()
    assert np.all(fa[:, 4, :] == 0.0)

    ra = match_query(q, fa, query_mask=q_mask, seq_mask=ja)
    rb = match_query(q, fb, query_mask=q_mask, seq_mask=jb)
    rc = match_query(q, fc, query_mask=q_mask, seq_mask=jc)
    assert ra.available and rb.available and rc.available
    assert _score_pct(ra.avg_cost) == 100.0
    assert ra == rb == rc


@pytest.mark.parametrize("anchor_idx", [11, 12, 23, 24])
def test_invalid_anchor_rejects_frame_regardless_of_placeholder(anchor_idx: int):
    """任一躯干锚点（11/12/23/24）无效时，v3 与 body_core_v1 均拒绝构造坐标系。"""
    q, _q_ok, q_mask = normalize_pose_xy_v3_batch_with_mask(_make_pose_clip(16))
    a = _make_pose_clip(16)
    a[:, anchor_idx, 3] = 0.0
    b = a.copy()
    b[:, anchor_idx, :2] = (0.02, 0.86)

    fa, va, ja = normalize_pose_xy_v3_batch_with_mask(a)
    fb, vb, jb = normalize_pose_xy_v3_batch_with_mask(b)
    assert not va.any() and not vb.any()
    assert not ja.any() and not jb.any()
    assert np.array_equal(fa, fb)
    assert normalize_pose_body_core_v1(a[0]) is None
    assert normalize_pose_body_core_v1(b[0]) is None

    ra = match_query(q, fa, query_mask=q_mask, seq_mask=ja)
    rb = match_query(q, fb, query_mask=q_mask, seq_mask=jb)
    assert not ra.available and not rb.available
    assert ra.unavailable_reason == rb.unavailable_reason


def test_visible_wrist_movement_preserves_score_sensitivity():
    """左腕 15 真实可见且移位至 (0.02, 0.86) 时，得分按原有灵敏度下降至 ~52.31816。"""
    q, _q_ok, q_mask = normalize_pose_xy_v3_batch_with_mask(_make_pose_clip(16))
    moved = _make_pose_clip(16)
    moved[:, 15, :2] = (0.02, 0.86)
    fm, vm, jm = normalize_pose_xy_v3_batch_with_mask(moved)
    assert vm.all() and jm.all()

    res = match_query(q, fm, query_mask=q_mask, seq_mask=jm)
    assert res.available
    assert _score_pct(res.avg_cost) == pytest.approx(52.31816, abs=1e-4)


def test_pose_sequence_forward_filled_frames_stay_invalid_in_mask():
    """PoseSequence.features_with_mask 保留 HOLD_LAST_FEATURE 兼容特征，但补帧在掩码中恒为 False。"""
    raw = _make_pose_clip(6, dynamic=True)
    raw[2, 11, 3] = 0.0  # 锚点无效帧
    det = np.array([False, True, True, False, True, True], dtype=bool)
    seq = _make_pose_sequence(raw, detected=det)
    feats, mask = seq.features_with_mask(normalize_pose_xy_v3_with_mask_fn := _v3_norm(), (22, 2))
    del normalize_pose_xy_v3_with_mask_fn
    assert feats.shape == (6, 22, 2)
    assert mask.shape == (6, 22)
    # 第 0 帧（首帧缺检补零）、第 2 帧（锚点无效前向复制）、第 3 帧（缺检前向复制）均不可冒充有效观测
    assert not mask[0].any() and not mask[2].any() and not mask[3].any()
    assert mask[1].all() and mask[4].all() and mask[5].all()
    assert np.array_equal(feats[2], feats[1])
    assert np.array_equal(feats[3], feats[1])


def _v3_norm():
    from core.pose import normalize_pose_xy_v3

    return normalize_pose_xy_v3


# --------------------------------------------------------------------------- #
# 2) L3 掩码 DTW 边界：全缺、重遮挡、单帧不拉长、首帧缺失、中途重现、跨左右式
# --------------------------------------------------------------------------- #
def test_undetected_heavy_occlusion_and_single_valid_frame_are_rejected():
    """整段未检出、重遮挡（6/22）与 30 帧中仅 1 帧有效均必须明确判不可用，不得给伪分数。"""
    q, _q_ok, q_mask = normalize_pose_xy_v3_batch_with_mask(_make_pose_clip(16, dynamic=True))

    # 全缺
    undet = np.zeros((16, 33, 4), dtype=np.float32)
    fu, _vu, ju = normalize_pose_xy_v3_batch_with_mask(undet, detected=np.zeros(16, dtype=bool))
    ru = match_query(q, fu, query_mask=q_mask, seq_mask=ju)
    assert not ru.available and "未检出有效姿态帧" in ru.unavailable_reason

    # 重遮挡：仅 4 个躯干锚点 + 双肘可见（6/22 < 11/22）
    occ = _make_pose_clip(16, dynamic=True)
    occ[:, :, 3] = 0.0
    occ[:, [11, 12, 13, 14, 23, 24], 3] = 1.0
    fo, vo, jo = normalize_pose_xy_v3_batch_with_mask(occ)
    assert vo.all()  # 锚点本身仍有效
    ro = match_query(q, fo, query_mask=q_mask, seq_mask=jo)
    assert not ro.available  # 但单帧共同有效关节数不足，不得奖励遮挡

    # 30 帧仅 1 帧有效：不得靠 DTW 竖直拉长出分
    sparse = _make_pose_clip(30, dynamic=True)
    det_one = np.zeros(30, dtype=bool)
    det_one[10] = True
    fs, _vs, js = normalize_pose_xy_v3_batch_with_mask(sparse, detected=det_one)
    rs = match_query(q, fs, query_mask=q_mask, seq_mask=js)
    assert not rs.available and "有效姿态帧不足" in rs.unavailable_reason


def test_leading_missing_frames_and_joint_reappearing_mid_clip():
    """首帧缺失时子序列 DTW 跳过缺失前缀拿到满分；关节中途隐藏再重现时仅对可见段敏感。"""
    dyn = _make_pose_clip(16, dynamic=True)
    q, _q_ok, q_mask = normalize_pose_xy_v3_batch_with_mask(dyn)

    # 前 5 帧未检出 + 16 帧正常动态动作
    lead = np.concatenate([np.zeros((5, 33, 4), dtype=np.float32), dyn], axis=0)
    det = np.array([False] * 5 + [True] * 16, dtype=bool)
    fl, _vl, jl = normalize_pose_xy_v3_batch_with_mask(lead, detected=det)
    rl = match_query(q, fl, query_mask=q_mask, seq_mask=jl)
    assert rl.available
    assert _score_pct(rl.avg_cost) == 100.0
    assert rl.end_frame == 20

    # 左腕前半段隐藏（随意占位），后半段恢复可见
    reappear_a = dyn.copy()
    reappear_a[:8, 15, 3] = 0.0
    reappear_b = reappear_a.copy()
    reappear_b[:8, 15, :2] = (0.01, 0.99)
    fa, _va, ja = normalize_pose_xy_v3_batch_with_mask(reappear_a)
    fb, _vb, jb = normalize_pose_xy_v3_batch_with_mask(reappear_b)
    ra = match_query(q, fa, query_mask=q_mask, seq_mask=ja)
    rb = match_query(q, fb, query_mask=q_mask, seq_mask=jb)
    assert ra.available and rb.available
    assert _score_pct(ra.avg_cost) == 100.0
    assert ra == rb

    # 在恢复可见的后半段移动左腕 -> 分数必须明显下降（对可见差保持敏感）
    reappear_moved = reappear_a.copy()
    reappear_moved[8:, 15, :2] = (0.02, 0.86)
    fm, _vm, jm = normalize_pose_xy_v3_batch_with_mask(reappear_moved)
    rm = match_query(q, fm, query_mask=q_mask, seq_mask=jm)
    assert rm.available and _score_pct(rm.avg_cost) < 98.0


def test_cross_stance_mask_swaps_symmetrically_for_front_mirror_and_side_swap():
    """正面水平镜像与固定侧面原始互换均须同步互换逐关节掩码，不因单侧遮挡失配。"""
    base = _make_pose_clip(16, r=0.8, dynamic=True)
    # 模板（左式）隐藏左腕 15
    tpl_raw = base.copy()
    tpl_raw[:, 15, 3] = 0.0
    tpl_f, _ok, tpl_m = normalize_pose_xy_v3_batch_with_mask(tpl_raw)

    # 学员（右式正面镜像）对应位置在右腕 16（mirror 后与模板左腕 15 对齐）
    stu_f = mirror_pose_features(tpl_f)
    stu_m = mirror_joint_valid_mask(tpl_m)
    tpl_obj = SimpleNamespace(
        path=Path("tpl_left.npz"),
        features=tpl_f,
        valid_mask=tpl_m,
        layout="pose33_v3",
        normalizer_version="v3",
        meta={"stance": "left", "view": "front", "pose_variant": "heavy"},
    )
    (m_front,) = match_templates(
        stu_f, [tpl_obj], layout="pose33_v3", target_stance="right", view="front", seq_mask=stu_m
    )
    assert m_front.available and m_front.score == pytest.approx(1.0, abs=1e-6)

    # 固定侧面原始互换：swap_raw_landmarks_lr 把原始右腕 16 换到左腕 15
    swapped_raw = swap_raw_landmarks_lr(tpl_raw)
    f_single, m_single = normalize_pose_xy_v3_with_mask(swapped_raw[0])
    assert f_single is not None and not m_single[5]  # R_WRIST(idx 5) 变为无效
    side_seq = _make_pose_sequence(swapped_raw)
    f_swap, m_swap = side_seq.features_with_mask(_v3_norm(), (22, 2), swap_lr=True)
    assert np.array_equal(f_swap, tpl_f)
    assert np.array_equal(m_swap, tpl_m)


# --------------------------------------------------------------------------- #
# 3) 模板落盘与旧模板兼容读取（不从旧特征臆造历史掩码）
# --------------------------------------------------------------------------- #
def test_new_template_persists_valid_mask_and_legacy_template_does_not_fabricate(tmp_path: Path):
    """新模板保存 valid_mask；旧模板缺 valid_mask 时返回 None，且仍执行学员侧 valid_mask。"""
    src = _make_pose_clip(24, r=0.8, dynamic=True)
    src[:, 15, 3] = 0.0  # 模板侧左腕不可见
    src[:, 15, :2] = (0.05, 0.92)

    H.clear_registry()
    H.register_video("golden://tpl_src.mp4", src, fps=30.0)
    try:
        with H.replay_context():
            new_tpl_path = create_template_from_video(
                "golden://tpl_src.mp4",
                pose_variant="heavy",
                out_path=tmp_path / "new_tpl.npz",
                auto_crop=False,
            )
    finally:
        H.clear_registry()

    loaded_new = load_template(new_tpl_path, COMPARE)
    assert loaded_new.valid_mask is not None
    assert loaded_new.valid_mask.shape == loaded_new.features.shape[:2]
    assert not loaded_new.valid_mask[:, 4].any()

    # 剥离 valid_mask 构造旧模板，验证加载时不臆造掩码且学员侧占位仍完全隔离
    legacy_path = tmp_path / "legacy_tpl.npz"
    with np.load(new_tpl_path, allow_pickle=True) as d:
        np.savez_compressed(legacy_path, features=d["features"], meta=d["meta"])
    loaded_legacy = load_template(legacy_path, COMPARE)
    assert loaded_legacy.valid_mask is None

    stu_a = _make_pose_clip(24, r=0.8, dynamic=True)
    stu_a[:, 15, 3] = 0.0
    stu_b = stu_a.copy()
    stu_b[:, 15, :2] = (0.01, 0.95)
    H.clear_registry()
    H.register_video("golden://stu_a.mp4", stu_a, fps=30.0)
    H.register_video("golden://stu_b.mp4", stu_b, fps=30.0)
    try:
        with H.replay_context():
            (res_a,) = match_video([legacy_path], "golden://stu_a.mp4", pose_variant="heavy")
            (res_b,) = match_video([legacy_path], "golden://stu_b.mp4", pose_variant="heavy")
    finally:
        H.clear_registry()
    assert res_a.available and res_b.available
    assert res_a.score == pytest.approx(res_b.score, abs=1e-7)
    assert res_a.score == pytest.approx(1.0, abs=1e-6)


def test_builtin_repo_templates_load_cleanly_without_fabricated_mask():
    """仓库内置模板按 EXAM_POOL 契约正常加载，旧模板不臆造 valid_mask。"""
    for suffix in ("正面", "侧面"):
        path = REPO_ROOT / "templates" / f"上步前后手直拳组合_{suffix}.npz"
        if not path.is_file():
            continue
        tpl = load_template(path, EXAM_POOL_TEMPLATES)
        assert tpl.features.ndim == 3 and tpl.features.shape[1:] == (22, 2)
        assert tpl.valid_mask is None


# --------------------------------------------------------------------------- #
# 4) 考试评分（单侧缺失、双侧缺失 hybrid vs template_only）与全链路下游消费
# --------------------------------------------------------------------------- #
def _build_heavy_template(tmp_path: Path, name: str, raw: np.ndarray) -> Path:
    H.clear_registry()
    H.register_video(f"golden://{name}.mp4", raw, fps=30.0)
    try:
        with H.replay_context():
            return create_template_from_video(
                f"golden://{name}.mp4",
                pose_variant="heavy",
                out_path=tmp_path / f"{name}.npz",
                auto_crop=False,
            )
    finally:
        H.clear_registry()


def test_exam_scoring_single_side_and_both_sides_unavailable_end_to_end(
    tmp_path: Path,
    headless_tk,  # noqa: F811
):
    """覆盖单侧未检出、双侧未检出（hybrid 保留规则暂定分 / template_only 显式不可用）及报表/台账/UI 消费。"""
    good_front = _make_pose_clip(24, r=0.8, dynamic=True)
    good_side = _make_pose_clip(24, r=0.25, dynamic=True)
    empty_clip = np.zeros((24, 33, 4), dtype=np.float32)

    f_tpl = _build_heavy_template(tmp_path, "front_tpl", good_front)
    s_tpl = _build_heavy_template(tmp_path, "side_tpl", good_side)

    cfg_tpl = ExamScoringConfig(
        actions=("stance",),
        stance="left",
        scoring_mode="template_only",
        templates={"stance": ActionTemplateBinding("stance", f_tpl, s_tpl)},
    )
    cfg_hybrid = replace(cfg_tpl, scoring_mode="hybrid", similarity_weight=0.4, rule_weight=0.6)

    H.clear_registry()
    H.register_video("golden://good_front.mp4", good_front, fps=30.0)
    H.register_video("golden://good_side.mp4", good_side, fps=30.0)
    H.register_video("golden://empty_front.mp4", empty_clip, fps=30.0)
    H.register_video("golden://empty_side.mp4", empty_clip, fps=30.0)
    try:
        with H.replay_context():
            # A) 仅正面未检出、侧面有效 -> 仅用侧面相似度并记录说明
            one_side = score_exam(
                Path("golden://empty_front.mp4"),
                Path("golden://good_side.mp4"),
                cfg_tpl,
                parallel=False,
            )
            assert one_side.front_score is None
            assert one_side.side_score == pytest.approx(1.0, abs=1e-5)
            assert one_side.combined_percent == 100
            assert one_side.exam_scoring is not None
            assert "正面模板相似度不可用" in one_side.exam_scoring.get("similarity_note", "")

            # B) 双侧均未检出 + hybrid -> 不抛错、不给伪相似度分、暂按规则分给暂定综合分
            both_hybrid = score_exam(
                Path("golden://empty_front.mp4"),
                Path("golden://empty_side.mp4"),
                cfg_hybrid,
                parallel=False,
            )
            assert both_hybrid.front_score is None and both_hybrid.side_score is None
            assert both_hybrid.exam_scoring is not None
            assert both_hybrid.exam_scoring["similarity_score"] is None
            assert both_hybrid.exam_scoring["similarity_unavailable"] is True
            assert both_hybrid.exam_scoring["template_needs_review"] is True
            assert both_hybrid.combined_score == pytest.approx(
                both_hybrid.exam_scoring["rule_score"], abs=1e-6
            )
            # 复核重算幂等，保留 similarity_unavailable 标记与原因
            recalc = recalculate_exam_scores(
                both_hybrid.exam_scoring["actions"],
                scoring_mode="hybrid",
                similarity_weight=0.4,
                rule_weight=0.6,
                stance="left",
            )
            assert recalc["similarity_unavailable"] is True
            assert recalc["combined_score"] == pytest.approx(both_hybrid.combined_score, abs=1e-6)

            # C) 双侧均未检出 + template_only -> combined_score/combined_percent 均为 None
            both_tpl = score_exam(
                Path("golden://empty_front.mp4"),
                Path("golden://empty_side.mp4"),
                cfg_tpl,
                parallel=False,
            )
            assert both_tpl.front_score is None and both_tpl.side_score is None
            assert both_tpl.combined_score is None and both_tpl.combined_percent is None
            assert both_tpl.exam_scoring is not None
            assert both_tpl.exam_scoring["similarity_unavailable"] is True

            # D) compare_dual_streams 单侧/双侧未检出不崩溃
            dual_one = compare_dual_streams(
                f_tpl,
                s_tpl,
                "golden://empty_front.mp4",
                "golden://good_side.mp4",
                pose_variant="heavy",
            )
            assert dual_one.front_score is None and dual_one.side_score is not None
            assert dual_one.combined_percent is not None
            assert dual_one.front_unavailable_reason

            dual_none = compare_dual_streams(
                f_tpl,
                s_tpl,
                "golden://empty_front.mp4",
                "golden://empty_side.mp4",
                pose_variant="heavy",
            )
            assert dual_none.front_score is None and dual_none.side_score is None
            assert dual_none.combined_score is None and dual_none.combined_percent is None
    finally:
        H.clear_registry()

    # E) 验证 hybrid 模式下模板不可用时保留真实规则扣分且可正常复核改判
    hybrid_with_violation = recalculate_exam_scores(
        [
            {
                "action": "stance",
                "action_label": "实战式",
                "stance": "left",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "正面/侧面有效姿态覆盖不足",
                "checks": [
                    {
                        "check_id": "stance:start:front:stance_height",
                        "machine_status": "violation",
                        "effective_status": "violation",
                        "deduction_points": 5.0,
                        "applied_deduction": 5.0,
                        "needs_review": False,
                    }
                ],
            }
        ],
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=5.0,
        stance="left",
    )
    assert hybrid_with_violation["similarity_unavailable"] is True
    assert hybrid_with_violation["similarity_score"] is None
    assert hybrid_with_violation["rule_score"] == pytest.approx(0.95, abs=1e-6)
    assert hybrid_with_violation["combined_score"] == pytest.approx(0.95, abs=1e-6)
    assert hybrid_with_violation["combined_percent"] == 95
    assert hybrid_with_violation["total_deduction_points"] == pytest.approx(5.0, abs=1e-6)

    # F) 验证下游台账、持久化、导出、文本/HTML 报告与 Tk 适配层均不崩溃
    payload = result_payload(both_tpl)
    assert payload["combined_score"] is None and payload["combined_percent"] is None

    cand = ExamCandidate(order=1, student_id="S001", name="张三")
    book = ExamScorebook(
        path=tmp_path / "scorebook.xlsx",
        run_dir=tmp_path,
        exam_config=cfg_tpl,
    )
    book.load_candidates([cand])
    book.bind_segment(book.rows[0], segment_id="seg_001", segment_dir=str(tmp_path))
    update = SegmentUpdate(
        segment_id="seg_001",
        status="completed",
        message="考试评分完成",
        front_score=payload["front_score"],
        side_score=payload["side_score"],
        combined_percent=payload["combined_percent"],
        action_scores=tuple(payload["action_scores"]),
        exam_scoring=payload["exam_scoring"],
    )
    updated_row = apply_segment_update(book, update)
    assert updated_row is not None
    assert updated_row.combined_percent is None
    assert updated_row.warnings  # 记录了不可用原因

    restored = row_from_dict(row_to_dict(updated_row, run_dir=tmp_path))
    assert restored.combined_percent is None
    write_scorebook_xlsx(tmp_path / "out.xlsx", [updated_row])
    assert (tmp_path / "out.xlsx").is_file()

    model = build_exam_report_model(both_tpl.exam_scoring, student_id="S001", student_name="张三")
    assert model.exam_score_summary is not None
    assert model.exam_score_summary.combined_percent is None
    assert model.exam_score_summary.similarity_unavailable is True
    text_out = render_report_text(model)
    assert "暂无法评定" in text_out and "不可用" in text_out

    html_path = export_exam_html(model, tmp_path / "report.html")
    assert "暂无法评定" in html_path.read_text(encoding="utf-8")
    row_html_path = export_row_html(updated_row, tmp_path / "row_report.html", scorebook=book)
    assert row_html_path.is_file()

    table_cols = format_score_table_row(updated_row)
    assert table_cols[4] == "不可用" and table_cols[7] == "—"
    _lbl, score_line, _err = compare_display(update)
    assert "综合：-" in score_line
    with headless_tk.modules("apps.tk.views.practice_result.exam_view_types") as (
        (view_types_mod,),
        _tcl_err,
    ):
        banner = view_types_mod.resolve_exam_banner(model)
        assert banner.combined_percent is None and banner.similarity_unavailable is True
        tabs = view_types_mod.resolve_exam_action_tabs(model, score_banner=banner)
        assert len(tabs) == 1 and tabs[0].final_percent is None

    unavail_res = SimpleNamespace(
        template_path=f_tpl,
        score=None,
        avg_cost=None,
        cost=None,
        start_frame=0,
        end_frame=0,
        fps=30.0,
        pose_variant="heavy",
        workers_used=1,
        available=False,
        unavailable_reason="未检出有效姿态帧",
    )
    acts, info, cmp_payload = compare_report([unavail_res], "empty.mp4", workers=1)
    assert acts == [] and cmp_payload["combined_percent"] is None
    assert "暂无法评分" in info
    book.close()


def test_long_video_isolated_valid_frame_cannot_stretch_to_fake_score() -> None:
    """前段有效远离模板 + 后段遮挡仅孤立单有效帧（或极短有效岛）不可通过竖直拉长出伪高分；全有效错动作仍正常给低分。"""
    t = np.linspace(0.0, 1.0, 20, dtype=np.float32)[:, None, None]
    q = np.zeros((20, 22, 2), dtype=np.float32)
    q[:, :, 0] = np.linspace(-0.5, 0.5, 22, dtype=np.float32)[None, :] + 0.3 * t[:, :, 0]
    q[:, :, 1] = np.linspace(-0.5, 0.5, 22, dtype=np.float32)[None, :] - 0.2 * t[:, :, 0]
    qm = np.ones((20, 22), dtype=bool)

    seq = np.zeros((60, 22, 2), dtype=np.float32)
    sm = np.zeros((60, 22), dtype=bool)
    seq[:20] = q[0] + 3.0  # 前 20 帧有效站姿（远离模板，全局有效帧 21 >= 7）
    sm[:20] = True
    seq[40] = q[10]  # 遮挡段内仅第 40 帧单帧有效且接近模板
    sm[40] = True
    single_island = match_query(q, seq, query_mask=qm, seq_mask=sm)
    assert not single_island.available
    assert "连续有效姿态帧不足" in single_island.unavailable_reason

    # 3 帧短有效岛（仍低于 min_distinct=7）同样拒出分
    seq[39:42] = q[9:12]
    sm[39:42] = True
    tiny_island = match_query(q, seq, query_mask=qm, seq_mask=sm)
    assert not tiny_island.available

    # 对照：整段 60 帧全有效但姿态完全远离模板（真实错动作），应给出低分而非误报“有效姿态不足”
    mismatch_seq = np.broadcast_to(q[0] + 3.0, (60, 22, 2)).copy()
    mismatch_mask = np.ones((60, 22), dtype=bool)
    full_valid_mismatch = match_query(q, mismatch_seq, query_mask=qm, seq_mask=mismatch_mask)
    assert full_valid_mismatch.available
    assert score_from_avg_cost(full_valid_mismatch.avg_cost, POSE33_BASELINE) < 0.2


def test_backfill_result_json_allows_explicit_unavailable_and_rejects_corrupt(
    tmp_path: Path,
) -> None:
    """template_only 显式不可用 result.json 应回填 completed 并同步告警；缺分/越界损坏件仍拒收。"""
    import json
    from core.workflows.exam.persistence import load_exam_session
    from core.workflows.exam.records import EXAM_SESSION_FILENAME

    run_dir = tmp_path / "exam_unavail_backfill"
    cases = {
        "seg_tpl": {
            "combined_score": None,
            "combined_percent": None,
            "exam_scoring": {
                "scoring_mode": "template_only",
                "combined_score": None,
                "combined_percent": None,
                "similarity_score": None,
                "rule_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "双视角均未检出有效姿态帧",
                "actions": [
                    {"action": "front_straight", "action_label": "前手直拳", "final_score": None}
                ],
            },
        },
        "seg_legacy": {
            "combined_score": None,
            "combined_percent": None,
            "action_scores": [
                {
                    "name": "前手直拳",
                    "score": None,
                    "available": False,
                    "unavailable_reason": "有效姿态覆盖不足",
                }
            ],
        },
        "seg_missing": {"exam_scoring": {"scoring_mode": "hybrid"}},
        "seg_corrupt": {
            "exam_scoring": {
                "scoring_mode": "template_only",
                "combined_score": 5.0,
                "combined_percent": 999,
                "similarity_unavailable": True,
            }
        },
    }
    rows = []
    for idx, (seg_id, res_body) in enumerate(cases.items(), start=1):
        seg_dir = run_dir / seg_id
        seg_dir.mkdir(parents=True)
        (seg_dir / "result.json").write_text(
            json.dumps({"status": "completed", "result": res_body}, ensure_ascii=False),
            encoding="utf-8",
        )
        rows.append(
            {
                "candidate": {"order": idx, "student_id": f"S{idx}", "name": f"生{idx}"},
                "status": "processing",
                "segment_id": seg_id,
            }
        )
    (run_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "unavail_backfill",
                "phase": "running",
                "roster": [r["candidate"] for r in rows],
                "rows": rows,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_exam_session(run_dir)
    r_tpl, r_legacy, r_missing, r_corrupt = loaded.scorebook.rows
    assert (
        r_tpl.status == "completed"
        and r_tpl.combined_score is None
        and r_tpl.combined_percent is None
    )
    assert r_tpl.exam_scoring is not None and r_tpl.exam_scoring["similarity_unavailable"] is True
    assert "双视角均未检出有效姿态帧" in r_tpl.warnings
    assert (
        r_legacy.status == "completed"
        and r_legacy.combined_score is None
        and r_legacy.combined_percent is None
    )
    assert "有效姿态覆盖不足" in r_legacy.warnings
    assert r_missing.status == "processing" and r_corrupt.status == "processing"
    assert any("seg_missing" in w and "拒绝改写为 completed" in w for w in loaded.warnings)
    assert any("seg_corrupt" in w and "拒绝改写为 completed" in w for w in loaded.warnings)
    loaded.scorebook.close()
