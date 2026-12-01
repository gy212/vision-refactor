# -*- coding: utf-8 -*-
"""考试系统 v2 左右式双向对称模板匹配回归测试（正面水平镜像与固定侧面归一化前互换左右关键点）。"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    load_template,
    match_templates,
    match_video,
    score_exam,
)
from core.evaluation.matching.engine import swap_raw_landmarks_lr
from core.pose import mirror_pose_features, normalize_pose_xy_v3_batch
from tests import golden_harness as H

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
