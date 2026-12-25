# -*- coding: utf-8 -*-
"""单帧"正面程度"视角分数 ``pose_view_score``（正侧切分与模板视角判定用）。输入为 landmark 对象或 ``(33, 4)`` 数组行。"""

from __future__ import annotations

import numpy as np

from core.pose.normalize import pose_anchors_valid
from core.pose.validity import derive_valid_mask

_ANCHOR_INDICES: tuple[int, int, int, int] = (11, 12, 23, 24)


def pose_view_score_batch(
    landmarks: np.ndarray,
    detected: np.ndarray | None = None,
    *,
    valid_conf_thr: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """批量计算序列 ``(T, 33, 4)`` 的正面程度视角分数，返回 ``(scores[T], valid[T])``。

    无效或未检出帧在 ``scores`` 中填 ``NaN`` 且 ``valid`` 为 ``False``；
    数值口径与单帧 :func:`pose_view_score` 一致（float32 坐标范数转 float64 算比值与可见度平衡）。
    """
    arr = np.asarray(landmarks)
    if arr.ndim != 3 or arr.shape[1] < 33 or arr.shape[2] < 4:
        raise ValueError(f"landmarks 形状必须为 (T, >=33, >=4)，实际 {arr.shape}")
    n = int(arr.shape[0])
    scores = np.full((n,), np.nan, dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)
    if n == 0:
        return scores, valid

    if detected is None:
        det_idx = np.arange(n, dtype=np.intp)
    else:
        det = np.asarray(detected, dtype=bool)
        if det.shape != (n,):
            raise ValueError(f"detected 形状必须为 ({n},)，实际 {det.shape}")
        det_idx = np.flatnonzero(det)
    if det_idx.size == 0:
        return scores, valid

    with np.errstate(all="ignore"):
        if valid_conf_thr is not None:
            lm_valid = derive_valid_mask(arr[det_idx, :33, :4], float(valid_conf_thr))
            anchor_ok = lm_valid[:, _ANCHOR_INDICES].all(axis=1)
            det_idx = det_idx[anchor_ok]
            if det_idx.size == 0:
                return scores, valid

        sub = arr[det_idx]
        ls = np.asarray(sub[:, 11, :2], dtype=np.float32)
        rs = np.asarray(sub[:, 12, :2], dtype=np.float32)
        lh = np.asarray(sub[:, 23, :2], dtype=np.float32)
        rh = np.asarray(sub[:, 24, :2], dtype=np.float32)

        xy_fin = (
            np.isfinite(ls).all(axis=1)
            & np.isfinite(rs).all(axis=1)
            & np.isfinite(lh).all(axis=1)
            & np.isfinite(rh).all(axis=1)
        )
        keep = np.flatnonzero(xy_fin)
        if keep.size == 0:
            return scores, valid

        cand = det_idx[keep]
        ls_k, rs_k, lh_k, rh_k = ls[keep], rs[keep], lh[keep], rh[keep]
        shoulder_w = np.linalg.norm(ls_k - rs_k, axis=1).astype(np.float64)
        torso = np.linalg.norm((0.5 * (ls_k + rs_k)) - (0.5 * (lh_k + rh_k)), axis=1).astype(
            np.float64
        )
        geom_ok = np.isfinite(shoulder_w) & np.isfinite(torso) & (torso >= 1e-6)
        g_keep = np.flatnonzero(geom_ok)
        if g_keep.size == 0:
            return scores, valid

        cand = cand[g_keep]
        width_ratio = shoulder_w[g_keep] / (torso[g_keep] + 1e-6)

        vis_sub = arr[cand]
        v_ls = vis_sub[:, 11, 3].astype(np.float64)
        v_rs = vis_sub[:, 12, 3].astype(np.float64)
        v_lh = vis_sub[:, 23, 3].astype(np.float64)
        v_rh = vis_sub[:, 24, 3].astype(np.float64)

        sh_bal = 1.0 - (np.abs(v_ls - v_rs) / np.maximum(np.maximum(v_ls, v_rs), 1e-6))
        hip_bal = 1.0 - (np.abs(v_lh - v_rh) / np.maximum(np.maximum(v_lh, v_rh), 1e-6))
        vis_balance = 0.5 * (sh_bal + hip_bal)

        s = width_ratio * vis_balance
        s_fin = np.isfinite(s)
        if s_fin.any():
            ok_idx = cand[s_fin]
            scores[ok_idx] = s[s_fin].astype(np.float32)
            valid[ok_idx] = True
    return scores, valid


def pose_view_score(
    pose_landmarks,
    *,
    valid_conf_thr: float | None = None,
) -> float | None:
    """
    Heuristic "frontness" score for a single frame.

    Higher => more likely facing the camera (front view).
    Lower  => more likely side view.

    This uses only a few stable BlazePose landmarks (shoulders/hips) and combines:
      - normalized shoulder width (relative to torso length)
      - left/right visibility balance (front tends to be more symmetric)

    传入 ``valid_conf_thr`` 时先校验肩/髋锚点有效性，缺锚点帧按缺测返回 ``None``。
    """
    if pose_landmarks is None:
        return None
    if valid_conf_thr is not None and not pose_anchors_valid(
        pose_landmarks, valid_conf_thr=float(valid_conf_thr)
    ):
        return None

    lm = pose_landmarks

    # BlazePose indices
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24

    if isinstance(lm, np.ndarray):

        def xy(i: int) -> np.ndarray:
            return np.array([lm[i, 0], lm[i, 1]], dtype=np.float32)

        def vis(i: int) -> float:
            return float(lm[i, 3])
    else:

        def xy(i: int) -> np.ndarray:
            return np.array([lm[i].x, lm[i].y], dtype=np.float32)

        def vis(i: int) -> float:
            return float(getattr(lm[i], "visibility", 1.0))

    ls, rs = xy(L_SHOULDER), xy(R_SHOULDER)
    lh, rh = xy(L_HIP), xy(R_HIP)

    if (
        (not np.isfinite(ls).all())
        or (not np.isfinite(rs).all())
        or (not np.isfinite(lh).all())
        or (not np.isfinite(rh).all())
    ):
        return None

    shoulder_w = float(np.linalg.norm(ls - rs))
    torso = float(np.linalg.norm((0.5 * (ls + rs)) - (0.5 * (lh + rh))))
    if (not np.isfinite(shoulder_w)) or (not np.isfinite(torso)) or torso < 1e-6:
        return None

    width_ratio = shoulder_w / (torso + 1e-6)

    # Visibility balance helps when one side is occluded (typical in side view).
    v_ls, v_rs = vis(L_SHOULDER), vis(R_SHOULDER)
    v_lh, v_rh = vis(L_HIP), vis(R_HIP)

    def balance(a: float, b: float) -> float:
        denom = max(a, b, 1e-6)
        return 1.0 - (abs(a - b) / denom)

    vis_balance = 0.5 * (balance(v_ls, v_rs) + balance(v_lh, v_rh))

    s = float(width_ratio * vis_balance)
    if not np.isfinite(s):
        return None
    return s
