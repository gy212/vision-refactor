# -*- coding: utf-8 -*-
"""遮挡静止段裁剪、代表周期选窗与合格路径关节误差统计回归。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.evaluation import (
    active_window,
    compare_dual_streams,
    match_query_with_mirror,
    multi_subsequence_matches,
    select_representative_cycle_range,
)
from core.evaluation.matching.repetition import _repeated_matches_with_best
from core.evaluation.templates import load_template
from core.pose import (
    BODY_CORE_V1,
    POSE33_V3,
    normalize_pose_body_core_v1,
    normalize_pose_xy_v3_batch_with_mask,
)
from core.services.template_quality import assess_template_quality
from core.services.templates import create_template_from_video
from tests import golden_harness as H


def _base_pose(n: int) -> np.ndarray:
    """构造正对镜头的标准站立骨架 ``(n, 33, 4)``。"""
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.99
    coords = {
        11: (0.65, 0.35),
        12: (0.35, 0.35),
        13: (0.72, 0.48),
        14: (0.28, 0.48),
        15: (0.76, 0.42),
        16: (0.24, 0.42),
        17: (0.78, 0.41),
        18: (0.22, 0.41),
        19: (0.77, 0.40),
        20: (0.23, 0.40),
        21: (0.75, 0.41),
        22: (0.25, 0.41),
        23: (0.60, 0.65),
        24: (0.40, 0.65),
        25: (0.62, 0.80),
        26: (0.38, 0.80),
        27: (0.62, 0.94),
        28: (0.38, 0.94),
        29: (0.63, 0.96),
        30: (0.37, 0.96),
        31: (0.60, 0.96),
        32: (0.40, 0.96),
    }
    for idx, (x, y) in coords.items():
        lm[:, idx, 0] = x
        lm[:, idx, 1] = y
    return lm


def test_stationary_occlusion_does_not_hijack_auto_crop_or_dual_matching(tmp_path: Path):
    """静止尾段的单点遮挡与恢复不产生虚假位移，自动制模与双流匹配均保留前段真实动作。"""
    clean = _base_pose(180)
    wave = np.sin(np.linspace(0.0, np.pi, 21, dtype=np.float32))
    clean[20:41, 13, 0] += 0.10 * wave
    clean[20:41, 15, 0] += 0.18 * wave

    occluded = clean.copy()
    for start in (110, 120, 130, 140):
        occluded[start : start + 5, 16, 3] = 0.0

    # 对照：尾段真的发生动作时，自动裁剪应选到尾段真实运动
    tail_moved = _base_pose(180)
    tail_moved[115:145, 16, 0] -= 0.20 * np.sin(np.linspace(0.0, np.pi, 30, dtype=np.float32))

    H.clear_registry()
    H.register_video("occ://clean180.mp4", clean, fps=30.0)
    H.register_video("occ://occ180.mp4", occluded, fps=30.0)
    H.register_video("occ://tail_moved.mp4", tail_moved, fps=30.0)
    tpl_clean = tmp_path / "clean.npz"
    tpl_occ = tmp_path / "occ.npz"
    tpl_tail = tmp_path / "tail.npz"
    try:
        with H.replay_context():
            create_template_from_video(
                "occ://clean180.mp4", pose_variant="full", out_path=tpl_clean
            )
            create_template_from_video("occ://occ180.mp4", pose_variant="full", out_path=tpl_occ)
            create_template_from_video(
                "occ://tail_moved.mp4", pose_variant="full", out_path=tpl_tail
            )
            res_clean = compare_dual_streams(
                tpl_clean,
                tpl_clean,
                "occ://clean180.mp4",
                "occ://clean180.mp4",
                pose_variant="full",
                enable_rules=False,
            )
            res_occ = compare_dual_streams(
                tpl_clean,
                tpl_clean,
                "occ://occ180.mp4",
                "occ://occ180.mp4",
                pose_variant="full",
                enable_rules=False,
            )
    finally:
        H.clear_registry()

    loaded_clean = load_template(tpl_clean)
    loaded_occ = load_template(tpl_occ)
    loaded_tail = load_template(tpl_tail)
    # 遮挡模板与无遮挡模板裁出完全一致的前段真实动作区间，且左腕位移幅度未丢失
    assert loaded_occ.raw_meta["start_frame"] == loaded_clean.raw_meta["start_frame"]
    assert loaded_occ.raw_meta["end_frame"] == loaded_clean.raw_meta["end_frame"]
    assert loaded_occ.raw_meta["start_frame"] <= 20
    assert loaded_occ.raw_meta["end_frame"] >= 40
    lw_span = float(np.ptp(loaded_occ.features[:, 4, 0]))
    assert lw_span > 0.4

    # 双流比对仍命中前段真实动作并保持满分
    assert res_occ.front_score == pytest.approx(res_clean.front_score, abs=1e-4)
    assert res_occ.front_score == pytest.approx(1.0, abs=1e-4)
    assert res_occ.front_matches[0].start_frame <= 20
    assert res_occ.front_matches[0].end_frame >= 40

    # 真实移动对照仍可正确定位到尾段
    assert loaded_tail.raw_meta["start_frame"] >= 95
    assert loaded_tail.raw_meta["end_frame"] >= 140


def test_stationary_occlusion_quality_warning_and_legacy_maskless_window():
    """纯静止片段仅右腕闪烁遮挡时仍触发静止告警；无掩码历史特征保持兼容行为。"""
    still = _base_pose(60)
    for start in (10, 20, 30, 40):
        still[start : start + 4, 16, 3] = 0.0
    feats, _ok, mask = normalize_pose_xy_v3_batch_with_mask(still)
    report = assess_template_quality(
        None, feats, 0, len(feats) - 1, seg_valid_mask=mask, validate_quality=False
    )
    assert any("几乎静止" in w for w in report.warnings)

    # 无掩码历史模板：active_window / select_representative_cycle_range 正常执行不报错
    win_no_mask, off_no_mask = active_window(feats, None, valid_mask=None)
    assert win_no_mask.shape[0] > 0 and off_no_mask >= 0
    c_s, c_e = select_representative_cycle_range(feats, fps=30.0, valid_mask=None)
    assert 0 <= c_s < c_e <= len(feats)


def test_joint_error_stats_ignores_excluded_isolated_head_and_tail_frames(tmp_path: Path):
    """评分排除片头/片尾更低代价孤帧后，关节误差表仍对齐真实命中段与镜像方向。"""
    tpl = _base_pose(16)
    tpl[:, 16, 0] += 0.018 * np.sin(np.linspace(0.0, 2.0 * np.pi, 16, dtype=np.float32))
    stu = tpl.copy()
    stu[:, 15, 0] += 0.18

    gap = np.zeros((16, 33, 4), dtype=np.float32)
    head_iso = np.concatenate([tpl[:1], gap, stu], axis=0)
    tail_iso = np.concatenate([stu, gap, tpl[:1]], axis=0)

    # 镜像对照：左右不对称的实战式模板与左右镜像学员，片头放一帧原模板孤帧（不可入选）
    asym_tpl = tpl.copy()
    asym_tpl[:, 13, 1] -= 0.06
    asym_tpl[:, 15, 1] -= 0.10
    asym_stu = asym_tpl.copy()
    asym_stu[:, 15, 0] += 0.18
    mirrored_stu = asym_stu.copy()
    mirrored_stu[:, :, 0] = 1.0 - mirrored_stu[:, :, 0]
    for left_i, right_i in (
        (11, 12),
        (13, 14),
        (15, 16),
        (17, 18),
        (19, 20),
        (21, 22),
        (23, 24),
        (25, 26),
        (27, 28),
        (29, 30),
        (31, 32),
    ):
        tmp_l = mirrored_stu[:, left_i].copy()
        mirrored_stu[:, left_i] = mirrored_stu[:, right_i]
        mirrored_stu[:, right_i] = tmp_l
    mirrored_head = np.concatenate([asym_tpl[:1], gap, mirrored_stu], axis=0)

    H.clear_registry()
    H.register_video("iso://tpl.mp4", tpl, fps=30.0)
    H.register_video("iso://stu.mp4", stu, fps=30.0)
    H.register_video("iso://head.mp4", head_iso, fps=30.0)
    H.register_video("iso://tail.mp4", tail_iso, fps=30.0)
    H.register_video("iso://asym_tpl.mp4", asym_tpl, fps=30.0)
    H.register_video("iso://mirrored_head.mp4", mirrored_head, fps=30.0)
    tpl_path = tmp_path / "tpl16.npz"
    asym_tpl_path = tmp_path / "asym_tpl16.npz"
    try:
        with H.replay_context():
            create_template_from_video(
                "iso://tpl.mp4", pose_variant="full", out_path=tpl_path, auto_crop=False
            )
            create_template_from_video(
                "iso://asym_tpl.mp4", pose_variant="full", out_path=asym_tpl_path, auto_crop=False
            )

            def _run(key: str, template_file: Path = tpl_path):
                res = compare_dual_streams(
                    template_file,
                    template_file,
                    key,
                    key,
                    pose_variant="full",
                    enable_rules=False,
                    enable_error_analysis=True,
                    is_static=True,
                )
                assert res.front_joint_errors is not None
                by_joint = {s.joint: s for s in res.front_joint_errors}
                return res, by_joint

            base_res, base_j = _run("iso://stu.mp4")
            head_res, head_j = _run("iso://head.mp4")
            tail_res, tail_j = _run("iso://tail.mp4")
            mir_res, mir_j = _run("iso://mirrored_head.mp4", asym_tpl_path)
    finally:
        H.clear_registry()

    assert base_res.front_score == pytest.approx(0.8333333, abs=1e-4)
    assert (base_res.front_matches[0].start_frame, base_res.front_matches[0].end_frame) == (0, 15)
    assert base_j["L_WRIST"].mean_dist == pytest.approx(0.60, abs=1e-4)
    assert base_j["L_WRIST"].valid_frames == 16
    assert base_j["R_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-5)
    assert base_j["R_WRIST"].valid_frames == 16

    for label, res, by_j, exp_span in (
        ("head", head_res, head_j, (17, 32)),
        ("tail", tail_res, tail_j, (0, 15)),
    ):
        assert res.front_score == pytest.approx(base_res.front_score, abs=1e-6), label
        assert (res.front_matches[0].start_frame, res.front_matches[0].end_frame) == exp_span
        assert by_j["L_WRIST"].mean_dist == pytest.approx(0.60, abs=1e-4)
        assert by_j["L_WRIST"].valid_frames == 16
        assert by_j["R_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-5)
        assert by_j["R_WRIST"].valid_frames == 16

    # 镜像对照同样排除片头孤帧，命中 17..32 且误差统计沿用镜像方向（首关节换名 R_SHOULDER）
    assert mir_res.front_score == pytest.approx(base_res.front_score, abs=1e-4)
    assert (mir_res.front_matches[0].start_frame, mir_res.front_matches[0].end_frame) == (17, 32)
    assert mir_res.front_joint_errors[0].joint == "R_SHOULDER"
    assert mir_j["L_WRIST"].mean_dist == pytest.approx(0.60, abs=1e-3)
    assert mir_j["L_WRIST"].valid_frames == 16
    assert mir_j["R_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-4)
    assert mir_j["R_WRIST"].valid_frames == 16


def _mirror_raw_pose(lm: np.ndarray) -> np.ndarray:
    mir = lm.copy()
    mir[:, :, 0] = 1.0 - mir[:, :, 0]
    for left_i, right_i in (
        (11, 12),
        (13, 14),
        (15, 16),
        (17, 18),
        (19, 20),
        (21, 22),
        (23, 24),
        (25, 26),
        (27, 28),
        (29, 30),
        (31, 32),
    ):
        tmp_l = mir[:, left_i].copy()
        mir[:, left_i] = mir[:, right_i]
        mir[:, right_i] = tmp_l
    return mir


def test_short_window_reuses_mirror_selection_for_score_errors_and_single_match(tmp_path: Path):
    """30 帧模板配 10/11/14/15 帧短窗：10 帧拒评，11/14/15 帧镜像与原向均得满分且误差为零。"""
    tpl30 = _base_pose(30)
    tpl30[:, 15, 0] += 0.20
    tpl30[:, 13, 0] += 0.10
    mir30 = _mirror_raw_pose(tpl30)

    H.clear_registry()
    H.register_video("short://tpl30.mp4", tpl30, fps=30.0)
    for n in (10, 11, 14, 15):
        H.register_video(f"short://mir{n}.mp4", mir30[:n], fps=30.0)
        H.register_video(f"short://orig{n}.mp4", tpl30[:n], fps=30.0)
    tpl_path = tmp_path / "tpl30.npz"
    try:
        with H.replay_context():
            create_template_from_video(
                "short://tpl30.mp4", pose_variant="full", out_path=tpl_path, auto_crop=False
            )
            for n in (10, 11, 14, 15):
                res_m = compare_dual_streams(
                    tpl_path,
                    tpl_path,
                    f"short://mir{n}.mp4",
                    f"short://mir{n}.mp4",
                    pose_variant="full",
                    enable_rules=False,
                    enable_error_analysis=True,
                    is_static=True,
                )
                res_o = compare_dual_streams(
                    tpl_path,
                    tpl_path,
                    f"short://orig{n}.mp4",
                    f"short://orig{n}.mp4",
                    pose_variant="full",
                    enable_rules=False,
                    enable_error_analysis=True,
                    is_static=True,
                )
                if n == 10:
                    assert res_m.front_score is None and res_m.front_joint_errors is None
                    assert res_o.front_score is None and res_o.front_joint_errors is None
                    continue
                assert res_m.front_score == pytest.approx(1.0, abs=1e-5)
                assert res_m.front_joint_errors is not None
                assert res_m.front_joint_errors[0].joint == "R_SHOULDER"
                jm = {s.joint: s for s in res_m.front_joint_errors}
                assert jm["L_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-5)
                assert jm["R_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-5)

                assert res_o.front_score == pytest.approx(1.0, abs=1e-5)
                assert res_o.front_joint_errors is not None
                assert res_o.front_joint_errors[0].joint == "L_SHOULDER"
                jo = {s.joint: s for s in res_o.front_joint_errors}
                assert jo["L_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-5)
                assert jo["R_WRIST"].mean_dist == pytest.approx(0.0, abs=1e-5)
    finally:
        H.clear_registry()

    # 离线剖析复用的公开单次选优入口在 10/11/14 帧短窗保持一致语义
    f_tpl, _ok, m_tpl = normalize_pose_xy_v3_batch_with_mask(tpl30)
    f_mir, _ok2, m_mir = normalize_pose_xy_v3_batch_with_mask(mir30)
    assert not match_query_with_mirror(
        f_tpl, f_mir[:10], query_mask=m_tpl, seq_mask=m_mir[:10]
    ).available
    for n in (11, 14):
        m = match_query_with_mirror(f_tpl, f_mir[:n], query_mask=m_tpl, seq_mask=m_mir[:n])
        assert m.available and m.avg_cost == pytest.approx(0.0, abs=1e-5)


def test_public_multi_subsequence_and_repeated_matches_infer_12pt_and_22pt_layouts():
    """公开匹配入口省略 layout 时自动识别 12 点与 22 点布局，显式冲突仍抛 ValueError。"""
    raw = _base_pose(30)
    raw[:, 15, 0] += 0.15
    mir_raw = _mirror_raw_pose(raw)

    x12 = np.stack([normalize_pose_body_core_v1(raw[t]) for t in range(30)], axis=0)
    x12_mir = np.stack([normalize_pose_body_core_v1(mir_raw[t]) for t in range(30)], axis=0)
    m12 = np.ones((30, 12), dtype=bool)
    x22, _ok, m22 = normalize_pose_xy_v3_batch_with_mask(raw)
    x22_mir, _ok2, _m22_mir = normalize_pose_xy_v3_batch_with_mask(mir_raw)

    for feats, mir_feats, mask, ok_layout, bad_layout in (
        (x12, x12_mir, m12, BODY_CORE_V1, POSE33_V3),
        (x22, x22_mir, m22, POSE33_V3, BODY_CORE_V1),
    ):
        for use_mask in (False, True):
            kw = {"query_mask": mask, "seq_mask": mask} if use_mask else {}
            m_def = multi_subsequence_matches(feats, feats, **kw)
            m_exp = multi_subsequence_matches(feats, feats, layout=ok_layout, **kw)
            m_str = multi_subsequence_matches(feats, feats, layout=ok_layout.name, **kw)
            assert m_def and m_def[0].avg_cost == pytest.approx(0.0, abs=1e-5)
            assert m_exp and m_exp[0].avg_cost == pytest.approx(0.0, abs=1e-5)
            assert m_str and m_str[0].avg_cost == pytest.approx(0.0, abs=1e-5)
            # 短窗纯镜像也自动推断布局并零代价命中
            short_kw = {"query_mask": mask, "window_mask": mask[:14]} if use_mask else {}
            short_m, _ = _repeated_matches_with_best(
                feats, mir_feats[:14], 0, baseline=2.5, stop_evt=None, **short_kw
            )
            assert short_m and short_m[0].avg_cost == pytest.approx(0.0, abs=1e-5)

            with pytest.raises(ValueError, match="不一致"):
                multi_subsequence_matches(feats, feats, layout=bad_layout, **kw)

    with pytest.raises(ValueError, match="bool"):
        multi_subsequence_matches(x12, x12, query_mask=np.ones((30, 12), dtype=np.float32))
    with pytest.raises(ValueError, match="不一致"):
        multi_subsequence_matches(x12, x12, query_mask=np.ones((30, 22), dtype=bool))
