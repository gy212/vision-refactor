# -*- coding: utf-8 -*-
"""姿态归一化统一躯干正立定向回归测试（Issue #99）。

覆盖：
1. 水平肩与固定轻微斜肩跨 0.35 连续性（双肩序 rs.x < ls.x 与 ls.x < rs.x、单帧/批量/body_core_v1），
   且扰动缩小时非肩点误差保持零跳变、整帧距离随扰动同步缩小；
2. 宽长比 0.40 下肩线角度跨过 90°（89.99°→90.01°）不发生叉积换号翻转；
3. 固定肩宽时真实肩线倾角变化、抬臂与左右朝向差异保持可区分（不抹平真实动作差）；
4. 正面水平镜像与固定侧面左右点互换对称性；
5. 近水平/倒立/退化躯干与关键点遮挡（NaN）边界；
6. ``orient_pose_features_upright`` 将任意旧肩轴旋转（含倒置与斜肩）精确还原至躯干竖直坐标系，
   以及真实黄金原始 fixture 全帧躯干正立检验。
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
    shoulder_tilt_deg: float = 0.0,
    n_frames: int = 16,
    arm_lift_y: float = 0.0,
) -> np.ndarray:
    """合成站立骨架 ``(T, 33, 4)``：躯干长 0.30，肩中点固定 (0.50, 0.30)，髋中点 (0.50, 0.60)。

    按欧氏肩宽恰好等于 ``width_ratio * 0.30`` 与倾角 ``shoulder_tilt_deg`` 放置双肩；
    ``shoulder_sign=1`` 表示面向镜头（``rs.x < ls.x``），``-1`` 表示背向或侧视反肩序（``ls.x < rs.x``）。
    """
    p = np.zeros((n_frames, 33, 4), dtype=np.float32)
    p[:, :, :2] = (0.50, 0.46)
    p[:, :, 3] = 1.0
    rad = float(np.deg2rad(shoulder_tilt_deg))
    half_w = 0.15 * float(width_ratio)
    dx, dy = half_w * float(np.cos(rad)), half_w * float(np.sin(rad))
    for side, s in ((0, shoulder_sign), (1, -shoulder_sign)):
        p[:, 11 + side, :2] = (0.5 + s * dx, 0.30 + s * dy)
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

        bc = normalize_pose_body_core_v1(raw[0])
        assert bc is not None
        np.testing.assert_allclose(bc, feat[0, _BODY_CORE_IN_POSE33], atol=1e-6)

        # 全程保持躯干正立：肩中点位于髋中点正上方，左踝恒在 (0.30*sign, 1.10)
        assert float(feat[0, 0:2, 1].mean()) < float(feat[0, 12:14, 1].mean())
        assert float(feat[0, 16, 1]) == pytest.approx(1.10, abs=1e-4)
        assert float(feat[0, 16, 0]) == pytest.approx(0.30 * shoulder_sign, abs=1e-4)

        assert _dtw_score_percent(q, feat) > 99.98
        if prev is not None:
            assert float(np.linalg.norm(feat[0] - prev[0])) < 1e-3
        prev = feat


@pytest.mark.parametrize("shoulder_sign", [1, -1])
@pytest.mark.parametrize("tilt_deg", [-8.0, 8.0])
def test_tilted_shoulder_across_035_is_continuous_as_perturbation_shrinks(
    shoulder_sign: int, tilt_deg: float
) -> None:
    """固定轻微斜肩跨 0.35 时完全连续：非肩点零跳变，且缩小肩宽扰动后特征差同步缩小（双布局/双肩序）。"""
    coarse_a = _synth_standing(0.3499, shoulder_sign=shoulder_sign, shoulder_tilt_deg=tilt_deg)
    coarse_b = _synth_standing(0.3501, shoulder_sign=shoulder_sign, shoulder_tilt_deg=tilt_deg)
    fine_a = _synth_standing(0.34999, shoulder_sign=shoulder_sign, shoulder_tilt_deg=tilt_deg)
    fine_b = _synth_standing(0.35001, shoulder_sign=shoulder_sign, shoulder_tilt_deg=tilt_deg)

    # 独立校验样本确已跨过 0.35
    for raw, expect_ge in ((coarse_a, False), (coarse_b, True), (fine_a, False), (fine_b, True)):
        ls, rs = raw[0, 11, :2], raw[0, 12, :2]
        sh_c, hip_c = 0.5 * (ls + rs), 0.5 * (raw[0, 23, :2] + raw[0, 24, :2])
        wr = float(np.linalg.norm(ls - rs) / (np.linalg.norm(sh_c - hip_c) + 1e-6))
        assert (wr >= 0.35) is expect_ge

    fc_a, ok_ca = normalize_pose_xy_v3_batch(coarse_a)
    fc_b, ok_cb = normalize_pose_xy_v3_batch(coarse_b)
    ff_a, ok_fa = normalize_pose_xy_v3_batch(fine_a)
    ff_b, ok_fb = normalize_pose_xy_v3_batch(fine_b)
    assert ok_ca.all() and ok_cb.all() and ok_fa.all() and ok_fb.all()

    # 单帧与批量逐位一致
    np.testing.assert_array_equal(normalize_pose_xy_v3(fine_a[0]), ff_a[0])
    np.testing.assert_array_equal(normalize_pose_xy_v3(fine_b[0]), ff_b[0])

    # 非肩点（索引 2..21，含左踝）在跨 0.35 时零跳变
    np.testing.assert_allclose(fc_a[0, 2:], fc_b[0, 2:], atol=1e-6)
    np.testing.assert_allclose(ff_a[0, 2:], ff_b[0, 2:], atol=1e-6)
    assert float(ff_b[0, 16, 0]) == pytest.approx(0.30 * shoulder_sign, abs=1e-4)
    assert float(ff_b[0, 16, 1]) == pytest.approx(1.10, abs=1e-4)

    # 扰动缩小 10 倍，整帧距离同步按比例缩小，不再卡死在 0.64370 固定偏差
    l2_coarse = float(np.linalg.norm(fc_b[0] - fc_a[0]))
    l2_fine = float(np.linalg.norm(ff_b[0] - ff_a[0]))
    assert l2_coarse < 1e-3
    assert l2_fine < l2_coarse / 5.0
    assert _dtw_score_percent(fc_a, fc_b) > 99.98
    assert _dtw_score_percent(ff_a, ff_b) > 99.998

    # body_core_v1 同样满足跨界连续与扰动缩小同步收敛
    bc_ca = normalize_pose_body_core_v1(coarse_a[0])
    bc_cb = normalize_pose_body_core_v1(coarse_b[0])
    bc_fa = normalize_pose_body_core_v1(fine_a[0])
    bc_fb = normalize_pose_body_core_v1(fine_b[0])
    assert bc_ca is not None and bc_cb is not None and bc_fa is not None and bc_fb is not None
    np.testing.assert_allclose(bc_ca[2:], bc_cb[2:], atol=1e-6)
    np.testing.assert_allclose(bc_fa[2:], bc_fb[2:], atol=1e-6)
    bc_l2_coarse = float(np.linalg.norm(bc_cb - bc_ca))
    bc_l2_fine = float(np.linalg.norm(bc_fb - bc_fa))
    assert bc_l2_coarse < 1e-3
    assert bc_l2_fine < bc_l2_coarse / 5.0


@pytest.mark.parametrize("shoulder_sign", [1, -1])
def test_shoulder_crossing_90_deg_does_not_flip(shoulder_sign: int) -> None:
    """肩宽比 0.40、肩线倾角从 89.99° 跨过 90.01° 时无叉积换号 180° 翻转（双布局/双肩序）。"""
    raw_89 = _synth_standing(0.40, shoulder_sign=shoulder_sign, shoulder_tilt_deg=89.99)
    raw_90 = _synth_standing(0.40, shoulder_sign=shoulder_sign, shoulder_tilt_deg=90.01)

    f_89, ok_89 = normalize_pose_xy_v3_batch(raw_89)
    f_90, ok_90 = normalize_pose_xy_v3_batch(raw_90)
    assert ok_89.all() and ok_90.all()
    np.testing.assert_allclose(f_89[0, 2:], f_90[0, 2:], atol=1e-6)
    assert float(np.linalg.norm(f_90[0] - f_89[0])) < 1e-3
    assert _dtw_score_percent(f_89, f_90) > 99.98

    bc_89 = normalize_pose_body_core_v1(raw_89[0])
    bc_90 = normalize_pose_body_core_v1(raw_90[0])
    assert bc_89 is not None and bc_90 is not None
    np.testing.assert_allclose(bc_89[2:], bc_90[2:], atol=1e-6)
    assert float(np.linalg.norm(bc_90 - bc_89)) < 1e-3


def test_fixed_width_real_tilt_and_pose_differences_remain_distinguishable() -> None:
    """肩宽固定时真实肩倾角变化、实质性抬臂与左右朝向差异必须保留可观察代价。"""
    # 1) 固定肩宽比 0.50，真实肩线由 0° 变为 15°：肩点相对倾角被保留，不因对齐肩线而被抹除
    level = _synth_standing(0.50, shoulder_tilt_deg=0.0)
    tilted = _synth_standing(0.50, shoulder_tilt_deg=15.0)
    f_level, _ = normalize_pose_xy_v3_batch(level)
    f_tilted, _ = normalize_pose_xy_v3_batch(tilted)
    assert abs(float(f_level[0, 0, 1] - f_level[0, 1, 1])) < 1e-5
    assert abs(float(f_tilted[0, 0, 1] - f_tilted[0, 1, 1])) > 0.12
    assert float(np.linalg.norm(f_tilted[0] - f_level[0])) > 0.08
    assert _dtw_score_percent(f_level, f_tilted) < 98.0

    bc_level = normalize_pose_body_core_v1(level[0])
    bc_tilted = normalize_pose_body_core_v1(tilted[0])
    assert bc_level is not None and bc_tilted is not None
    assert float(np.linalg.norm(bc_tilted - bc_level)) > 0.08

    # 2) 实质性抬臂差异
    guard_low = _synth_standing(0.50, arm_lift_y=0.0)
    guard_high = _synth_standing(0.50, arm_lift_y=0.25)
    f_low, _ = normalize_pose_xy_v3_batch(guard_low)
    f_high, _ = normalize_pose_xy_v3_batch(guard_high)
    assert _dtw_score_percent(f_low, f_high) < 60.0

    # 3) 侧面朝右 vs 侧面朝左（保留左右朝向语义，不伪造方向）
    side_right = _synth_standing(0.20, shoulder_sign=1)
    side_right[:, 15, 0] = 0.72
    side_left = _synth_standing(0.20, shoulder_sign=1)
    side_left[:, 15, 0] = 0.28
    f_right, _ = normalize_pose_xy_v3_batch(side_right)
    f_left, _ = normalize_pose_xy_v3_batch(side_left)
    assert float(f_right[0, 4, 0]) > 0.5 and float(f_left[0, 4, 0]) < -0.5
    assert _dtw_score_percent(f_right, f_left) < 70.0


@pytest.mark.parametrize("width_ratio", [0.25, 0.55])
@pytest.mark.parametrize("tilt_deg", [-10.0, 0.0, 10.0])
def test_front_mirror_symmetry_holds_both_sides_of_035(width_ratio: float, tilt_deg: float) -> None:
    """正面水平镜像（含斜肩、体倾与不对称出拳）在 0.35 两侧与 body_core_v1 均满足精确镜像对称。"""
    raw_l = _synth_standing(width_ratio, shoulder_sign=1, shoulder_tilt_deg=tilt_deg, n_frames=4)
    raw_l[:, 15, :2] = (0.68, 0.22)
    raw_l[:, 27, :2] = (0.62, 0.90)
    raw_l = _rotate_raw(raw_l, float(np.deg2rad(12.0)))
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
    """任意身体倾角（含近水平 85°/90° 与倒立 180°）下，跨 0.35 统一躯干正立且连续。"""
    ang = float(np.deg2rad(deg))
    below = _rotate_raw(
        _synth_standing(0.3499, shoulder_sign=shoulder_sign, shoulder_tilt_deg=8.0, n_frames=2),
        ang,
    )
    above = _rotate_raw(
        _synth_standing(0.3501, shoulder_sign=shoulder_sign, shoulder_tilt_deg=8.0, n_frames=2),
        ang,
    )
    f_b, ok_b = normalize_pose_xy_v3_batch(below)
    f_a, ok_a = normalize_pose_xy_v3_batch(above)
    assert ok_b.all() and ok_a.all()
    assert float(f_b[0, 0:2, 1].mean()) < float(f_b[0, 12:14, 1].mean())
    assert float(f_a[0, 0:2, 1].mean()) < float(f_a[0, 12:14, 1].mean())
    np.testing.assert_allclose(f_b[0, 2:], f_a[0, 2:], atol=1e-5)


def test_degenerate_torso_and_occluded_anchors() -> None:
    """躯干退化（sh_c == hip_c）回退不旋转保持不倒置；锚点 NaN 遮挡返回无效而不伪造方向。"""
    for shoulder_sign in (1, -1):
        raw = _synth_standing(0.60, shoulder_sign=shoulder_sign, n_frames=1)
        raw[:, 23, :2] = (0.50 + 0.04 * shoulder_sign, 0.30)
        raw[:, 24, :2] = (0.50 - 0.04 * shoulder_sign, 0.30)
        feat, ok = normalize_pose_xy_v3_batch(raw)
        assert ok[0]
        assert float(feat[0, 16, 1]) > 0.0

    occluded = _synth_standing(0.50, n_frames=2)
    occluded[0, 11, 0] = np.nan
    occluded[1, 24, 1] = np.nan
    out, ok = normalize_pose_xy_v3_batch(occluded)
    assert not ok.any()
    assert np.all(out == 0.0)
    assert normalize_pose_xy_v3(occluded[0]) is None
    assert normalize_pose_body_core_v1(occluded[0]) is None


def test_orient_pose_features_upright_contract() -> None:
    """orient_pose_features_upright 将任意旧旋转角（180°/斜肩/90°）精确旋正至躯干 -Y，零补帧/NaN 不变。"""
    raw = _synth_standing(0.50, shoulder_tilt_deg=11.0, n_frames=4)
    upright, _ = normalize_pose_xy_v3_batch(raw)

    def _rot2d(frame: np.ndarray, deg: float) -> np.ndarray:
        rad = float(np.deg2rad(deg))
        c, s = float(np.cos(rad)), float(np.sin(rad))
        return (frame @ np.array([[c, s], [-s, c]], dtype=np.float32)).astype(np.float32)

    mixed = upright.copy()
    mixed[0] = _rot2d(upright[0], 180.0)  # 纯 180° 倒置
    mixed[1] = _rot2d(upright[1], 168.0)  # 倒置 + 12° 斜肩旋转差
    mixed[2] = _rot2d(upright[2], -23.0)  # 正立但带 -23° 旧肩轴倾角旋转差
    mixed[3] = 0.0  # 全零补帧

    snapshot = mixed.copy()
    fixed = orient_pose_features_upright(mixed)
    np.testing.assert_array_equal(mixed, snapshot)  # 不修改原数组
    np.testing.assert_allclose(fixed[0], upright[0], atol=1e-5)
    np.testing.assert_allclose(fixed[1], upright[1], atol=1e-5)
    np.testing.assert_allclose(fixed[2], upright[2], atol=1e-5)
    np.testing.assert_array_equal(fixed[3], 0.0)

    # 单帧 2D 与 body_core_v1 任意旋转角还原
    np.testing.assert_allclose(
        orient_pose_features_upright(_rot2d(upright[0], 137.0)), upright[0], atol=1e-5
    )
    bc = normalize_pose_body_core_v1(raw[0])
    assert bc is not None
    np.testing.assert_allclose(
        orient_pose_features_upright(_rot2d(bc, -165.0), layout=BODY_CORE_V1), bc, atol=1e-5
    )

    # 锚点含 NaN 的帧保持不变
    nan_frame = mixed[1].copy()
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
    """真实黄金原始 fixture 全帧躯干均精确对齐 -Y（sh_c.x == hip_c.x 且 sh_c.y < hip_c.y）。"""
    raw = np.asarray(np.load(FIX_DIR / name, allow_pickle=True)["landmarks"], dtype=np.float32)
    feats, ok = normalize_pose_xy_v3_batch(raw)
    assert ok.all()
    sh_c = feats[:, 0:2, :].mean(axis=1)
    hip_c = feats[:, 12:14, :].mean(axis=1)
    assert bool((sh_c[:, 1] < hip_c[:, 1]).all())
    assert float(np.max(np.abs(sh_c[:, 0] - hip_c[:, 0]))) < 1e-5
