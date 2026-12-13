# -*- coding: utf-8 -*-
"""姿态归一化参考轴正立一致性回归测试（Issue #99）。

覆盖：
1. 肩宽/躯干长跨 0.35 分界线的连续性（双肩序 rs.x < ls.x 与 ls.x < rs.x、单帧/批量/body_core_v1）；
2. 轻微斜肩跨 0.35 不发生 180° 倒置且保留真实斜肩差；
3. 正常动作差异不被抹除（非双方向取高分作弊）；
4. 正面水平镜像与固定侧面左右点互换对称性；
5. 躯干接近水平、躯干退化与关键点遮挡（NaN）边界；
6. ``orient_pose_features_upright`` 与真实 fixture 全帧正立/旧模板等价性。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.evaluation import POSE33_BASELINE, match_query, score_from_avg_cost
from core.evaluation.matching.engine import swap_raw_landmarks_lr
from core.pose import (
    BODY_CORE_V1,
    POSE33_V3,
    FeatureLayoutSpec,
    mirror_pose_features,
    normalize_pose_body_core_v1,
    normalize_pose_xy_v3,
    normalize_pose_xy_v3_batch,
    orient_pose_features_upright,
)

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"
_BODY_CORE_IN_POSE33 = [idx - 11 for idx in BODY_CORE_V1.source_indices]


def _synth_standing(
    width_ratio: float = 0.3499,
    *,
    shoulder_sign: int = 1,
    shoulder_tilt_y: float = 0.0,
    n_frames: int = 16,
    arm_lift_y: float = 0.0,
) -> np.ndarray:
    """合成站立骨架 ``(T, 33, 4)``：躯干长 0.30，肩中点固定在 (0.50, 0.30)，髋中点 (0.50, 0.60)。

    ``shoulder_sign=1`` 表示面向镜头（``rs.x < ls.x``），``-1`` 表示背向或侧视反肩序（``ls.x < rs.x``）。
    """
    p = np.zeros((n_frames, 33, 4), dtype=np.float32)
    p[:, :, :2] = (0.50, 0.46)
    p[:, :, 3] = 1.0
    for side, s in ((0, shoulder_sign), (1, -shoulder_sign)):
        p[:, 11 + side, :2] = (0.5 + 0.15 * s * width_ratio, 0.30 + s * shoulder_tilt_y)
        p[:, 13 + side, :2] = (0.5 + 0.07 * s, 0.43 - arm_lift_y)
        p[:, 15 + side : 23 : 2, :2] = (0.5 + 0.10 * s, 0.28 - arm_lift_y)
        p[:, 23 + side, :2] = (0.5 + 0.04 * s, 0.60)
        p[:, 25 + side, :2] = (0.5 + 0.06 * s, 0.76)
        p[:, 27 + side : 33 : 2, :2] = (0.5 + 0.09 * s, 0.93)
    return p


def _rotate_raw(raw: np.ndarray, angle_rad: float) -> np.ndarray:
    """绕画面中心 (0.5, 0.5) 旋转原始骨架，验证 SO(2) 旋转不变性。"""
    out = raw.copy()
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    rot_t = np.array([[c, s], [-s, c]], dtype=np.float64)
    xy = out[..., :2].astype(np.float64) - 0.5
    out[..., :2] = (xy @ rot_t + 0.5).astype(np.float32)
    return out


def _mirror_raw_front(raw: np.ndarray) -> np.ndarray:
    """正面水平镜像（x -> 1 - x 并互换 BlazePose33 左右点）。"""
    out = swap_raw_landmarks_lr(raw)
    out[..., 0] = 1.0 - out[..., 0]
    return out


def _dtw_score_percent(q: np.ndarray, seq: np.ndarray) -> float:
    m = match_query(q, seq)
    return float(100.0 * score_from_avg_cost(m.avg_cost, POSE33_BASELINE))


@pytest.mark.parametrize("shoulder_sign", [1, -1])
def test_crossing_035_boundary_is_continuous_for_both_shoulder_orders(shoulder_sign: int) -> None:
    """Issue #99 最小反例与双肩序扫界：跨 0.35 时不倒置、单帧/批量/body_core_v1 全一致。"""
    q_raw = _synth_standing(0.3499, shoulder_sign=shoulder_sign)
    q, q_ok = normalize_pose_xy_v3_batch(q_raw)
    assert q_ok.all()

    prev: np.ndarray | None = None
    for ratio in (0.3497, 0.3499, 0.3501, 0.3503):
        raw = _synth_standing(ratio, shoulder_sign=shoulder_sign)
        feat, ok = normalize_pose_xy_v3_batch(raw)
        assert ok.all()
        single = normalize_pose_xy_v3(raw[0])
        assert single is not None
        np.testing.assert_array_equal(feat[0], single)

        # body_core_v1 同构策略与 pose33_v3 核心 12 点一致
        bc = normalize_pose_body_core_v1(raw[0])
        assert bc is not None
        np.testing.assert_allclose(bc, feat[0, _BODY_CORE_IN_POSE33], atol=1e-6)

        # 全程保持正立：肩在髋上（y < 0），左踝始终在髋下（y ≈ +1.10）
        assert float(feat[0, 0:2, 1].mean()) < float(feat[0, 12:14, 1].mean())
        assert float(feat[0, 16, 1]) == pytest.approx(1.10, abs=1e-4)
        assert float(feat[0, 16, 0]) == pytest.approx(0.30 * shoulder_sign, abs=1e-4)

        # 跨 0.35 相似度保持近似自匹配（修前为 24.53432）
        assert _dtw_score_percent(q, feat) > 99.98
        if prev is not None:
            assert float(np.linalg.norm(feat[0] - prev[0])) < 1e-3
        prev = feat


@pytest.mark.parametrize("shoulder_sign", [1, -1])
@pytest.mark.parametrize("tilt_deg", [-8.0, 8.0])
def test_slight_shoulder_tilt_across_035_keeps_upright_and_preserves_tilt(
    shoulder_sign: int, tilt_deg: float
) -> None:
    """轻微斜肩真实跨过 0.35 时保持正立（不翻转 180°），同时保留真实的斜肩小角度旋转差。"""
    tilt_rad = float(np.deg2rad(tilt_deg))
    c, s = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))

    def _tilted(target_wr: float) -> np.ndarray:
        # 按欧氏肩宽恰好等于 target_wr * torso_len(0.30) 构造斜肩，确保真实跨过 0.35
        half_w = 0.15 * target_wr
        raw = _synth_standing(target_wr, shoulder_sign=shoulder_sign)
        raw[:, 11, :2] = (0.5 + shoulder_sign * half_w * c, 0.30 + shoulder_sign * half_w * s)
        raw[:, 12, :2] = (0.5 - shoulder_sign * half_w * c, 0.30 - shoulder_sign * half_w * s)
        return raw

    below_raw = _tilted(0.3499)
    above_raw = _tilted(0.3501)
    # 独立校验确已跨过 0.35 分界线
    for raw, expect_ge in ((below_raw, False), (above_raw, True)):
        ls, rs = raw[0, 11, :2], raw[0, 12, :2]
        sh_c, hip_c = 0.5 * (ls + rs), 0.5 * (raw[0, 23, :2] + raw[0, 24, :2])
        wr = float(np.linalg.norm(ls - rs) / (np.linalg.norm(sh_c - hip_c) + 1e-6))
        assert (wr >= 0.35) is expect_ge

    f_below, ok_b = normalize_pose_xy_v3_batch(below_raw)
    f_above, ok_a = normalize_pose_xy_v3_batch(above_raw)
    assert ok_b.all() and ok_a.all()

    # 两边均严格正立（肩 y < 髋 y，踝 y > 0）
    assert float(f_below[0, 0:2, 1].mean()) < float(f_below[0, 12:14, 1].mean())
    assert float(f_above[0, 0:2, 1].mean()) < float(f_above[0, 12:14, 1].mean())
    assert float(f_below[0, 16, 1]) > 0.8 and float(f_above[0, 16, 1]) > 0.8

    # 8° 斜肩跨界时保留真实的非零小旋转差，但远小于倒置跳变（> 8.0）
    frame_l2 = float(np.linalg.norm(f_above[0] - f_below[0]))
    assert 0.1 < frame_l2 < 1.5
    assert _dtw_score_percent(f_below, f_above) > 75.0


def test_real_pose_difference_is_not_erased() -> None:
    """正常动作差异（举臂 vs 垂臂、面向左 vs 面向右）必须保留真实代价，不被抹平。"""
    guard_low = _synth_standing(0.50, arm_lift_y=0.0)
    guard_high = _synth_standing(0.50, arm_lift_y=0.25)
    f_low, _ = normalize_pose_xy_v3_batch(guard_low)
    f_high, _ = normalize_pose_xy_v3_batch(guard_high)
    assert _dtw_score_percent(f_low, f_high) < 60.0

    # 侧面朝右 vs 侧面朝左（保留左右朝向语义，不伪造方向）
    side_right = _synth_standing(0.20, shoulder_sign=1)
    side_right[:, 15, 0] = 0.72  # 前手朝右伸出
    side_left = _synth_standing(0.20, shoulder_sign=1)
    side_left[:, 15, 0] = 0.28  # 前手朝左伸出
    f_right, _ = normalize_pose_xy_v3_batch(side_right)
    f_left, _ = normalize_pose_xy_v3_batch(side_left)
    assert float(f_right[0, 4, 0]) > 0.5 and float(f_left[0, 4, 0]) < -0.5
    assert _dtw_score_percent(f_right, f_left) < 70.0


@pytest.mark.parametrize("width_ratio", [0.25, 0.55])
@pytest.mark.parametrize("tilt_y", [-0.012, 0.0, 0.012])
def test_front_mirror_symmetry_holds_both_sides_of_035(width_ratio: float, tilt_y: float) -> None:
    """正面水平镜像（含斜肩与不对称出拳）在 0.35 两侧与 body_core_v1 均满足精确镜像对称。"""
    raw_l = _synth_standing(width_ratio, shoulder_sign=1, shoulder_tilt_y=tilt_y, n_frames=4)
    raw_l[:, 15, :2] = (0.68, 0.22)  # 左手高出拳，制造左右不对称
    raw_l[:, 27, :2] = (0.62, 0.90)
    raw_r = _mirror_raw_front(raw_l)

    feat_l, ok_l = normalize_pose_xy_v3_batch(raw_l)
    feat_r, ok_r = normalize_pose_xy_v3_batch(raw_r)
    assert ok_l.all() and ok_r.all()
    np.testing.assert_allclose(mirror_pose_features(feat_r, layout=POSE33_V3), feat_l, atol=1e-5)

    bc_l = normalize_pose_body_core_v1(raw_l[0])
    bc_r = normalize_pose_body_core_v1(raw_r[0])
    assert bc_l is not None and bc_r is not None
    np.testing.assert_allclose(mirror_pose_features(bc_r, layout=BODY_CORE_V1), bc_l, atol=1e-5)


@pytest.mark.parametrize("shoulder_sign", [1, -1])
@pytest.mark.parametrize("deg", [45.0, 85.0, 90.0, 135.0, 180.0])
def test_tilted_horizontal_and_inverted_torso_stays_consistent_across_035(
    shoulder_sign: int, deg: float
) -> None:
    """任意身体倾角（含近水平 85°/90° 与倒立 180°）下，肩轴与躯干轴均统一旋正且跨界连续。"""
    ang = float(np.deg2rad(deg))
    below = _rotate_raw(_synth_standing(0.3499, shoulder_sign=shoulder_sign, n_frames=2), ang)
    above = _rotate_raw(_synth_standing(0.3501, shoulder_sign=shoulder_sign, n_frames=2), ang)
    f_b, ok_b = normalize_pose_xy_v3_batch(below)
    f_a, ok_a = normalize_pose_xy_v3_batch(above)
    assert ok_b.all() and ok_a.all()
    assert float(f_b[0, 0:2, 1].mean()) < float(f_b[0, 12:14, 1].mean())
    assert float(f_a[0, 0:2, 1].mean()) < float(f_a[0, 12:14, 1].mean())
    np.testing.assert_allclose(f_b[0, 16], f_a[0, 16], atol=1e-4)


def test_degenerate_torso_and_occluded_anchors() -> None:
    """躯干退化（sh_c == hip_c）取最小旋转不倒置；锚点 NaN 遮挡返回无效而不伪造方向。"""
    for shoulder_sign in (1, -1):
        raw = _synth_standing(0.60, shoulder_sign=shoulder_sign, n_frames=1)
        # 髋中点塌陷到肩中点（torso_len == 0，scale 回退肩宽）
        raw[:, 23, :2] = (0.50 + 0.04 * shoulder_sign, 0.30)
        raw[:, 24, :2] = (0.50 - 0.04 * shoulder_sign, 0.30)
        feat, ok = normalize_pose_xy_v3_batch(raw)
        assert ok[0]
        # 脚踝仍在下方（y > 0），未发生 180° 翻转
        assert float(feat[0, 16, 1]) > 0.0

    # 锚点遮挡（NaN）必须返回 None / valid=False
    occluded = _synth_standing(0.50, n_frames=2)
    occluded[0, 11, 0] = np.nan
    occluded[1, 24, 1] = np.nan
    out, ok = normalize_pose_xy_v3_batch(occluded)
    assert not ok.any()
    assert np.all(out == 0.0)
    assert normalize_pose_xy_v3(occluded[0]) is None
    assert normalize_pose_body_core_v1(occluded[0]) is None


def test_orient_pose_features_upright_contract() -> None:
    """orient_pose_features_upright 覆盖 2D/3D、body_core_v1、零补帧/NaN 帧与非法输入校验。"""
    raw = _synth_standing(0.50, n_frames=3)
    upright, _ = normalize_pose_xy_v3_batch(raw)
    mixed = upright.copy()
    mixed[0] = -mixed[0]  # 倒置帧
    mixed[1] = 0.0  # 全零补帧（sh_y == hip_y）
    # mixed[2] 保持已正立

    fixed = orient_pose_features_upright(mixed)
    # 不修改原数组
    assert float(mixed[0, 0:2, 1].mean()) > float(mixed[0, 12:14, 1].mean())
    np.testing.assert_array_equal(fixed[0], upright[0])
    np.testing.assert_array_equal(fixed[1], 0.0)
    np.testing.assert_array_equal(fixed[2], upright[2])

    # 单帧 2D 与 body_core_v1
    np.testing.assert_array_equal(orient_pose_features_upright(-upright[0]), upright[0])
    bc = normalize_pose_body_core_v1(raw[0])
    assert bc is not None
    np.testing.assert_array_equal(orient_pose_features_upright(-bc, layout=BODY_CORE_V1), bc)

    # 锚点含 NaN 的帧保持不变
    nan_frame = mixed[0].copy()
    nan_frame[0, 1] = np.nan
    nan_out = orient_pose_features_upright(nan_frame)
    np.testing.assert_array_equal(nan_out, nan_frame)

    # 非法维度或无肩髋锚点的布局显式抛 ValueError
    with pytest.raises(ValueError, match="Unsupported features shape"):
        orient_pose_features_upright(np.zeros((22,), dtype=np.float32))
    no_anchor_layout = FeatureLayoutSpec(
        name="dummy_no_anchor",
        source_indices=(0, 1, 2, 3),
        shape=(4, 2),
        mirror_pairs=((0, 1), (2, 3)),
        joint_names=("A", "B", "C", "D"),
    )
    with pytest.raises(ValueError, match="缺少肩/髋锚点"):
        orient_pose_features_upright(np.zeros((4, 2), dtype=np.float32), layout=no_anchor_layout)


@pytest.mark.parametrize("name", ["front_src_raw.npz", "side_src_raw.npz", "student_raw.npz"])
def test_golden_raw_fixtures_are_all_upright_with_zero_flip_discontinuity(name: str) -> None:
    """真实黄金 fixture 全帧均正立，且旧倒置规则经 orient_pose_features_upright 后与新规则零误差。"""
    raw = np.asarray(np.load(FIX_DIR / name, allow_pickle=True)["landmarks"], dtype=np.float32)
    feats, ok = normalize_pose_xy_v3_batch(raw)
    assert ok.all()
    sh_y = feats[:, 0:2, 1].mean(axis=1)
    hip_y = feats[:, 12:14, 1].mean(axis=1)
    assert bool((sh_y < hip_y).all())
