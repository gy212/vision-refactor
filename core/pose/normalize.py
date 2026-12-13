# -*- coding: utf-8 -*-
"""姿态归一化：v1/v2/v3 与 body_core_v1 归一化、左右镜像。输入为 landmark 对象序列或 ``(33, 4)`` 数组行。"""

from __future__ import annotations

import numpy as np

from core.pose.layouts import (
    BODY_CORE_V1,
    POSE33_V3,
    FeatureLayoutSpec,
    get_layout,
    resolve_layout_by_shape,
)
from core.pose.validity import DEFAULT_VALID_CONF_THR, derive_valid_mask

# 统一躯干正立坐标系约定标记（Issue #99）：统一将躯干向量 sh_c - hip_c 旋至 -Y 朝上，保留肩线相对倾角。
AXIS_ORIENTATION_KEY: str = "axis_orientation"
AXIS_ORIENTATION_UPRIGHT: str = "torso_upright_v1"
_ANCHOR_INDICES: tuple[int, int, int, int] = (11, 12, 23, 24)


def _resolve_layout_spec(
    frame_shape: tuple[int, ...],
    layout: FeatureLayoutSpec | str | None,
) -> FeatureLayoutSpec:
    spec: FeatureLayoutSpec | None
    if isinstance(layout, FeatureLayoutSpec):
        spec = layout
    elif isinstance(layout, str):
        spec = get_layout(layout)
    else:
        spec = resolve_layout_by_shape(tuple(int(x) for x in frame_shape))

    if spec is None:
        raise ValueError(
            f"无法为单帧 shape {tuple(int(x) for x in frame_shape)} 解析 feature layout；"
            "请显式传入 layout 名或注册对应布局。"
        )
    if tuple(int(x) for x in frame_shape) != tuple(int(x) for x in spec.shape):
        raise ValueError(
            f"features 单帧 shape {tuple(int(x) for x in frame_shape)} 与 layout "
            f"{spec.name!r} 的 shape {tuple(spec.shape)} 不一致"
        )
    return spec


def _anchor_joint_indices(spec: FeatureLayoutSpec) -> tuple[int, int, int, int]:
    """从布局关节名定位左/右肩与左/右髋下标，供正立朝向统一复用。"""
    index_by_name = {name: idx for idx, name in enumerate(spec.joint_names)}
    required = ("L_SHOULDER", "R_SHOULDER", "L_HIP", "R_HIP")
    missing = [name for name in required if name not in index_by_name]
    if missing:
        raise ValueError(f"layout {spec.name!r} 缺少肩/髋锚点关节 {missing}，无法判定上下朝向")
    return (
        index_by_name["L_SHOULDER"],
        index_by_name["R_SHOULDER"],
        index_by_name["L_HIP"],
        index_by_name["R_HIP"],
    )


def orient_pose_features_upright(
    features: np.ndarray,
    *,
    layout: FeatureLayoutSpec | str | None = None,
) -> np.ndarray:
    """将归一化特征按肩/髋中点向量 ``sh_c - hip_c`` 绕原点旋正至 ``-Y`` 朝上（躯干竖直）。

    输入 ``(T, J, 2)`` 或 ``(J, 2)``；与 ``normalize_pose_xy_v3`` / ``normalize_pose_body_core_v1``
    共用同一 ``_v3_rotation_transpose`` 旋转定义，可将按旧肩轴旋转（含倒置与斜肩旋转差）的
    历史模板还原至统一躯干正立坐标系；全零补帧与锚点非有限帧保持不变。
    """
    arr = np.asarray(features)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported features shape: {arr.shape}")
    is_single = arr.ndim == 2
    frame_shape = arr.shape if is_single else arr.shape[1:]
    spec = _resolve_layout_spec(frame_shape, layout)
    l_sh, r_sh, l_hip, r_hip = _anchor_joint_indices(spec)

    seq = arr[None, :, :].copy() if is_single else arr.copy()
    if seq.shape[0] == 0:
        return seq[0] if is_single else seq

    with np.errstate(all="ignore"):
        sh_c = 0.5 * (seq[:, l_sh, :].astype(np.float64) + seq[:, r_sh, :].astype(np.float64))
        hip_c = 0.5 * (seq[:, l_hip, :].astype(np.float64) + seq[:, r_hip, :].astype(np.float64))
        torso_f64 = np.linalg.norm(sh_c - hip_c, axis=1).astype(np.float64)
        torso_fin = np.isfinite(torso_f64)
        need = torso_fin & (torso_f64 >= 1e-6)
        if need.any():
            rot_t = _v3_rotation_transpose(
                sh_c[need], hip_c[need], torso_f64[need], torso_fin[need]
            )
            if np.issubdtype(seq.dtype, np.floating):
                rot_t = rot_t.astype(seq.dtype, copy=False)
                seq[need] = np.matmul(seq[need], rot_t)
            else:
                seq = seq.astype(np.float32, copy=False)
                seq[need] = np.matmul(seq[need], rot_t)
    return seq[0] if is_single else seq


def mirror_pose_features(
    features: np.ndarray,
    *,
    layout: FeatureLayoutSpec | str | None = None,
) -> np.ndarray:
    """
    Mirror normalized pose features along the X axis and swap left/right joints.

    Input: ``(T, J, 2)`` or ``(J, 2)``. 左右互换按 layout 的 ``mirror_pairs`` 进行，
    不再写死 22 点配对。

    layout 解析顺序：
      1. 显式传入的 ``layout``（``FeatureLayoutSpec`` 或已注册布局名）。
      2. 未传时按单帧 shape 反查唯一匹配的已注册布局
         （``pose33_v3`` 的 ``(22, 2)`` 即走此路径，行为与旧实现一致）。
      3. 仍无法解析则报清晰错误，不静默按 22 点处理。
    """
    if features.ndim not in (2, 3):
        raise ValueError(f"Unsupported features shape: {features.shape}")

    frame_shape = features.shape if features.ndim == 2 else features.shape[1:]
    spec = _resolve_layout_spec(frame_shape, layout)

    if features.ndim == 2:
        x = features.copy()
        x[:, 0] *= -1.0
        y = x.copy()
        for a, b in spec.mirror_pairs:
            y[a] = x[b]
            y[b] = x[a]
        return y

    x = features.copy()
    x[:, :, 0] *= -1.0
    y = x.copy()
    for a, b in spec.mirror_pairs:
        y[:, a] = x[:, b]
        y[:, b] = x[:, a]
    return y


def mirror_joint_valid_mask(
    valid_mask: np.ndarray,
    *,
    layout: FeatureLayoutSpec | str | None = None,
) -> np.ndarray:
    """按布局 ``mirror_pairs`` 互换逐关节有效掩码 ``(T, J)`` 或 ``(J,)`` 的左右列。"""
    arr = np.asarray(valid_mask, dtype=bool)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Unsupported valid_mask shape: {arr.shape}")
    n_joints = int(arr.shape[0] if arr.ndim == 1 else arr.shape[1])
    spec = _resolve_layout_spec((n_joints, 2), layout)
    out = arr.copy()
    if arr.ndim == 1:
        for a, b in spec.mirror_pairs:
            out[a] = arr[b]
            out[b] = arr[a]
        return out
    for a, b in spec.mirror_pairs:
        out[:, a] = arr[:, b]
        out[:, b] = arr[:, a]
    return out


def _single_frame_landmark_array(pose_landmarks) -> np.ndarray | None:
    """将单帧 landmark 转为 ``(33, 4)``（含 visibility）或 ``(33, 2)`` 数组，非法输入返回 ``None``。"""
    if pose_landmarks is None:
        return None
    if isinstance(pose_landmarks, np.ndarray) or (
        hasattr(pose_landmarks, "shape") and not hasattr(pose_landmarks, "__len__")
    ):
        arr = np.asarray(pose_landmarks)
        if arr.ndim != 2 or arr.shape[0] < 33 or arr.shape[1] < 2:
            return None
        cols = 4 if arr.shape[1] >= 4 else 2
        return np.asarray(arr[:33, :cols], dtype=np.float64)
    if len(pose_landmarks) < 33:
        return None
    if hasattr(pose_landmarks[0], "visibility"):
        arr = np.empty((33, 4), dtype=np.float64)
        for j in range(33):
            lm = pose_landmarks[j]
            arr[j, 0] = float(lm.x)
            arr[j, 1] = float(lm.y)
            arr[j, 2] = float(getattr(lm, "z", 0.0))
            arr[j, 3] = float(getattr(lm, "visibility", 0.0))
        return arr
    return _landmark_xy_array(pose_landmarks, range(33))


def pose_anchors_valid(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> bool:
    """判断单帧双肩/双髋归一化锚点 ``(11, 12, 23, 24)`` 是否全部有效且坐标有限。"""
    with np.errstate(all="ignore"):
        pts = _single_frame_landmark_array(pose_landmarks)
        if pts is None:
            return False
        if not np.isfinite(pts[list(_ANCHOR_INDICES), :2]).all():
            return False
        if pts.shape[1] >= 4:
            vm = derive_valid_mask(pts[:33, :4], float(valid_conf_thr))
            return bool(vm[list(_ANCHOR_INDICES)].all())
    return True


def _normalize_legacy_xy_with_mask(
    pose_landmarks,
    *,
    min_scale: float,
    clip: float | None,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray | None, np.ndarray]:
    """v1 / v2 共用单帧归一化：保留历史坐标变换，并统一校验锚点有效性、屏蔽无效非锚点。"""
    with np.errstate(all="ignore"):
        pts_raw = _single_frame_landmark_array(pose_landmarks)
        if pts_raw is None:
            return None, np.zeros((22,), dtype=bool)
        if pts_raw.shape[1] >= 4:
            lm_valid = derive_valid_mask(pts_raw[:33, :4], float(valid_conf_thr))
            if not bool(lm_valid[list(_ANCHOR_INDICES)].all()):
                return None, np.zeros((22,), dtype=bool)
            j_valid = lm_valid[11:33].copy()
        else:
            j_valid = np.ones((22,), dtype=bool)

        pts = np.asarray(pts_raw[:33, :2], dtype=np.float32)
        ls, rs, lh, rh = pts[11], pts[12], pts[23], pts[24]
        center = 0.5 * (lh + rh)
        if not np.isfinite(center).all():
            center = 0.5 * (ls + rs)
        scale = float(np.linalg.norm(ls - rs))
        if (not np.isfinite(scale)) or (scale < min_scale):
            scale = float(np.linalg.norm(lh - rh))
        if (not np.isfinite(scale)) or (scale < min_scale):
            return None, np.zeros((22,), dtype=bool)

        v = rs - ls
        ang = float(np.arctan2(v[1], v[0]))
        ca, sa = float(np.cos(-ang)), float(np.sin(-ang))
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

        raw_out = _transform_xy_points(pts[11:33], center=center, scale=scale, rot=rot, clip=None)
        masked = np.where(j_valid[:, None], raw_out, np.float32(0.0))
        if clip is not None:
            out = np.clip(masked, -float(clip), float(clip)).astype(np.float32, copy=False)
            if (not np.isfinite(out).all()) or float(np.max(np.abs(out))) > float(clip):
                return None, np.zeros((22,), dtype=bool)
        else:
            out = masked.astype(np.float32, copy=False)
            if not np.isfinite(out).all():
                return None, np.zeros((22,), dtype=bool)
    return out, j_valid


def normalize_pose_xy_v1_with_mask(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray | None, np.ndarray]:
    """v1 单帧归一化并返回 ``(features[(22,2)] 或 None, joint_valid[(22,)])``。"""
    return _normalize_legacy_xy_with_mask(
        pose_landmarks, min_scale=1e-6, clip=None, valid_conf_thr=valid_conf_thr
    )


def normalize_pose_xy_v1(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> np.ndarray | None:
    """Legacy normalization (v1) kept for backward compatibility with older templates."""
    out, _j_valid = normalize_pose_xy_v1_with_mask(pose_landmarks, valid_conf_thr=valid_conf_thr)
    return out


def normalize_pose_xy_with_mask(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray | None, np.ndarray]:
    """v2 单帧归一化并返回 ``(features[(22,2)] 或 None, joint_valid[(22,)])``。"""
    return _normalize_legacy_xy_with_mask(
        pose_landmarks, min_scale=0.02, clip=5.0, valid_conf_thr=valid_conf_thr
    )


def normalize_pose_xy(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> np.ndarray | None:
    """Convert pose landmarks into a normalized feature tensor (v2, shape ``(22, 2)``)."""
    out, _j_valid = normalize_pose_xy_with_mask(pose_landmarks, valid_conf_thr=valid_conf_thr)
    return out


def normalize_pose_xy_v3(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> np.ndarray | None:
    """v3 单帧姿态归一化（躯干主尺度 + 统一躯干正立对齐 ``-Y`` + 锚点有效性校验），输出 ``(22, 2)``。"""
    out, _j_valid = normalize_pose_xy_v3_with_mask(pose_landmarks, valid_conf_thr=valid_conf_thr)
    return out


def normalize_pose_xy_v3_with_mask(
    pose_landmarks,
    *,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray | None, np.ndarray]:
    """单帧 v3 归一化并返回 ``(features[(22,2)] 或 None, joint_valid[(22,)])``。"""
    with np.errstate(all="ignore"):
        pts = _single_frame_landmark_array(pose_landmarks)
    if pts is None:
        return None, np.zeros((22,), dtype=bool)
    out, valid, j_valid = normalize_pose_xy_v3_batch_with_mask(
        pts[None, :, :], valid_conf_thr=valid_conf_thr
    )
    return (out[0] if valid[0] else None), j_valid[0]


def _v3_rotation_transpose(
    sh_c: np.ndarray,
    hip_c: np.ndarray,
    torso_f64: np.ndarray,
    torso_fin: np.ndarray,
) -> np.ndarray:
    """按统一躯干正立策略计算每帧转置旋转矩阵 ``(M, 2, 2) float32``（与单帧 ``R.T`` 逐位一致）。

    统一将躯干向量 ``sh_c - hip_c`` 旋至 ``-Y``（``-pi/2``，肩在髋正上方），
    保留肩线相对倾角并消除宽长比跨阈值切轴导致的跳变；仅当躯干非有限或过短
    （``< 1e-6``）时回退单位矩阵不旋转。
    """
    torso_v = sh_c - hip_c
    no_rot = (~torso_fin) | (torso_f64 < 1e-6)
    ang = np.arctan2(torso_v[:, 1].astype(np.float64), torso_v[:, 0].astype(np.float64))
    rot = (-float(np.pi) / 2.0) - ang
    ca = np.where(no_rot, 1.0, np.cos(rot)).astype(np.float32)
    sa = np.where(no_rot, 0.0, np.sin(rot)).astype(np.float32)

    rot_t = np.empty((sh_c.shape[0], 2, 2), dtype=np.float32)
    rot_t[:, 0, 0] = ca
    rot_t[:, 0, 1] = sa
    rot_t[:, 1, 0] = -sa
    rot_t[:, 1, 1] = ca
    return rot_t


def _resolve_batch_landmark_valid_mask(
    arr: np.ndarray,
    det_idx: np.ndarray,
    *,
    valid_mask: np.ndarray | None,
    valid_conf_thr: float,
) -> np.ndarray:
    """解析检出帧的 ``(M, 33)`` 关键点有效掩码；有可见性通道时统一经 ``derive_valid_mask`` 判定。"""
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.ndim != 2 or vm.shape[0] != arr.shape[0] or vm.shape[1] < 33:
            raise ValueError(f"valid_mask 形状必须为 ({arr.shape[0]}, >=33)，实际 {vm.shape}")
        return vm[det_idx, :33]
    if arr.shape[2] >= 4:
        return derive_valid_mask(arr[det_idx, :33, :4], valid_conf_thr)
    return np.ones((det_idx.size, 33), dtype=bool)


def _normalize_v3_selected_batch(
    landmarks: np.ndarray,
    source_indices: tuple[int, ...],
    detected: np.ndarray | None = None,
    *,
    valid_mask: np.ndarray | None = None,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v3 与 ``body_core_v1`` 共用的批量归一化核：校验双肩/双髋锚点有效性并对无效非锚点置零。"""
    arr = np.asarray(landmarks)
    if arr.ndim != 3 or arr.shape[1] < 33 or arr.shape[2] < 2:
        raise ValueError(f"landmarks 形状必须为 (T, >=33, >=2)，实际 {arr.shape}")
    n = int(arr.shape[0])
    n_joints = len(source_indices)
    out = np.zeros((n, n_joints, 2), dtype=np.float32)
    ok = np.zeros((n,), dtype=bool)
    j_ok = np.zeros((n, n_joints), dtype=bool)
    if n == 0:
        return out, ok, j_ok

    if detected is None:
        det_idx = np.arange(n, dtype=np.intp)
    else:
        det = np.asarray(detected, dtype=bool)
        if det.shape != (n,):
            raise ValueError(f"detected 形状必须为 ({n},)，实际 {det.shape}")
        det_idx = np.flatnonzero(det)
    if det_idx.size == 0:
        return out, ok, j_ok

    src_idx = np.asarray(source_indices, dtype=np.intp)
    with np.errstate(all="ignore"):
        lm_valid = _resolve_batch_landmark_valid_mask(
            arr, det_idx, valid_mask=valid_mask, valid_conf_thr=valid_conf_thr
        )
        pts_all = np.asarray(arr[det_idx, :33, :2], dtype=np.float32)
        anchors_finite = np.isfinite(pts_all[:, _ANCHOR_INDICES, :]).all(axis=(1, 2))
        anchors_valid = lm_valid[:, _ANCHOR_INDICES].all(axis=1)
        keep = np.flatnonzero(anchors_finite & anchors_valid)
        if keep.size == 0:
            return out, ok, j_ok

        cand, pts = det_idx[keep], pts_all[keep]
        j_valid_keep = lm_valid[keep][:, src_idx]
        ls, rs, lh, rh = pts[:, 11, :], pts[:, 12, :], pts[:, 23, :], pts[:, 24, :]
        sh_c, hip_c = 0.5 * (ls + rs), 0.5 * (lh + rh)
        center = np.where(np.isfinite(hip_c).all(axis=1)[:, None], hip_c, sh_c)
        center_fin = np.isfinite(center).all(axis=1)

        sh_w_f64 = np.linalg.norm(ls - rs, axis=1).astype(np.float64)
        hip_w_f64 = np.linalg.norm(lh - rh, axis=1).astype(np.float64)
        torso_f64 = np.linalg.norm(sh_c - hip_c, axis=1).astype(np.float64)
        torso_fin = np.isfinite(torso_f64)

        min_scale = 0.02
        scale_f64 = np.where(
            torso_fin & (torso_f64 >= min_scale),
            torso_f64,
            np.maximum(sh_w_f64, hip_w_f64),
        )
        s_keep = np.flatnonzero(center_fin & np.isfinite(scale_f64) & (scale_f64 >= min_scale))
        if s_keep.size == 0:
            return out, ok, j_ok

        cand, pts = cand[s_keep], pts[s_keep]
        sub_j_valid = j_valid_keep[s_keep]
        rot_t = _v3_rotation_transpose(
            sh_c[s_keep],
            hip_c[s_keep],
            torso_f64[s_keep],
            torso_fin[s_keep],
        )
        scale = scale_f64[s_keep].astype(np.float32)
        shifted = (pts[:, src_idx, :] - center[s_keep][:, None, :]) / scale[:, None, None]
        raw_transformed = np.matmul(shifted, rot_t)
        masked_raw = np.where(sub_j_valid[:, :, None], raw_transformed, np.float32(0.0))
        transformed = np.clip(masked_raw, -5.0, 5.0).astype(np.float32, copy=False)
        f_keep = np.flatnonzero(
            np.isfinite(transformed).all(axis=(1, 2))
            & (np.max(np.abs(transformed), axis=(1, 2)) <= 5.0)
        )
        if f_keep.size > 0:
            out[cand[f_keep]] = transformed[f_keep]
            ok[cand[f_keep]] = True
            j_ok[cand[f_keep]] = sub_j_valid[f_keep]
    return out, ok, j_ok


def normalize_pose_xy_v3_batch_with_mask(
    landmarks: np.ndarray,
    detected: np.ndarray | None = None,
    *,
    valid_mask: np.ndarray | None = None,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """批量版 v3 姿态归一化，返回 ``(features[T,22,2], frame_valid[T], joint_valid[T,22])``。"""
    return _normalize_v3_selected_batch(
        landmarks,
        POSE33_V3.source_indices,
        detected,
        valid_mask=valid_mask,
        valid_conf_thr=valid_conf_thr,
    )


def normalize_pose_xy_v3_batch(
    landmarks: np.ndarray,
    detected: np.ndarray | None = None,
    *,
    valid_mask: np.ndarray | None = None,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> tuple[np.ndarray, np.ndarray]:
    """批量版 v3 姿态归一化，与单帧 ``normalize_pose_xy_v3`` 逐位（0 ULP）一致。"""
    out, ok, _j_ok = normalize_pose_xy_v3_batch_with_mask(
        landmarks,
        detected,
        valid_mask=valid_mask,
        valid_conf_thr=valid_conf_thr,
    )
    return out, ok


def _landmark_xy_array(pose_landmarks, indices) -> np.ndarray:
    """Return landmark ``(x, y)`` rows as float32 for vectorized normalizers.

    ``(33, 4)`` 数组与 landmark 对象给出同一组 float32 值（对象属性是 float32 精度，数组以 float64 无损保存）。
    """
    if isinstance(pose_landmarks, np.ndarray):
        idx = np.fromiter((int(i) for i in indices), dtype=np.intp)
        return np.asarray(pose_landmarks[idx, :2], dtype=np.float32)
    return np.asarray(
        [[float(pose_landmarks[int(i)].x), float(pose_landmarks[int(i)].y)] for i in indices],
        dtype=np.float32,
    )


def _transform_xy_points(
    points: np.ndarray,
    *,
    center: np.ndarray,
    scale: float,
    rot: np.ndarray,
    clip: float | None,
) -> np.ndarray:
    out = ((points.astype(np.float32, copy=False) - center) / float(scale)) @ rot.T
    if clip is not None:
        out = np.clip(out, -float(clip), float(clip))
    return out.astype(np.float32, copy=False)


def normalize_pose_body_core_v1(
    pose_landmarks,
    *,
    valid_mask: np.ndarray | None = None,
    valid_conf_thr: float = DEFAULT_VALID_CONF_THR,
) -> np.ndarray | None:
    """``body_core_v1`` 共享 normalizer（12 点核心布局），与 v3 复用同一躯干正立归一化与锚点校验核。"""
    with np.errstate(all="ignore"):
        pts = _single_frame_landmark_array(pose_landmarks)
    if pts is None:
        return None
    vm = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)[None, :]
    out, ok, _j_ok = _normalize_v3_selected_batch(
        pts[None, :, :],
        BODY_CORE_V1.source_indices,
        valid_mask=vm,
        valid_conf_thr=valid_conf_thr,
    )
    return out[0] if ok[0] else None
