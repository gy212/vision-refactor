# -*- coding: utf-8 -*-
"""姿态归一化：v1/v2/v3 与 body_core_v1 归一化、左右镜像。输入为 landmark 对象序列或 ``(33, 4)`` 数组行。"""

from __future__ import annotations

import numpy as np

from core.pose.layouts import FeatureLayoutSpec, get_layout, resolve_layout_by_shape

# 统一正立坐标系约定标记（Issue #99）：肩轴与躯干轴均保持 -Y 朝上（肩在髋上）。
AXIS_ORIENTATION_KEY: str = "axis_orientation"
AXIS_ORIENTATION_UPRIGHT: str = "upright_v1"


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
    """将归一化特征中倒置（肩中点 y > 髋中点 y）的帧绕原点旋转 180°（取反）统一为正立（-Y 朝上）。

    输入 ``(T, J, 2)`` 或 ``(J, 2)``；已正立帧、肩髋 y 相等（如全零补帧）及锚点非有限帧保持不变。
    """
    arr = np.asarray(features)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported features shape: {arr.shape}")
    frame_shape = arr.shape if arr.ndim == 2 else arr.shape[1:]
    spec = _resolve_layout_spec(frame_shape, layout)
    l_sh, r_sh, l_hip, r_hip = _anchor_joint_indices(spec)

    out = arr.copy()
    if arr.ndim == 2:
        sh_y = 0.5 * (float(out[l_sh, 1]) + float(out[r_sh, 1]))
        hip_y = 0.5 * (float(out[l_hip, 1]) + float(out[r_hip, 1]))
        if np.isfinite(sh_y) and np.isfinite(hip_y) and sh_y > hip_y:
            out = -out
        return out

    sh_y_arr = 0.5 * (out[:, l_sh, 1].astype(np.float64) + out[:, r_sh, 1].astype(np.float64))
    hip_y_arr = 0.5 * (out[:, l_hip, 1].astype(np.float64) + out[:, r_hip, 1].astype(np.float64))
    flipped = np.isfinite(sh_y_arr) & np.isfinite(hip_y_arr) & (sh_y_arr > hip_y_arr)
    if flipped.any():
        out[flipped] = -out[flipped]
    return out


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


def normalize_pose_xy_v1(pose_landmarks) -> np.ndarray | None:
    """
    Legacy normalization (v1) kept for backward compatibility with older templates.
    """
    if pose_landmarks is None:
        return None

    lm = pose_landmarks

    # BlazePose indices
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24

    pts = _landmark_xy_array(lm, range(33))
    ls, rs = pts[L_SHOULDER], pts[R_SHOULDER]
    lh, rh = pts[L_HIP], pts[R_HIP]

    center = 0.5 * (lh + rh)
    if not np.isfinite(center).all():
        center = 0.5 * (ls + rs)

    scale = float(np.linalg.norm(ls - rs))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.linalg.norm(lh - rh))
    if not np.isfinite(scale) or scale < 1e-6:
        return None

    v = rs - ls
    ang = float(np.arctan2(v[1], v[0]))
    ca, sa = float(np.cos(-ang)), float(np.sin(-ang))
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

    out = _transform_xy_points(pts[11:33], center=center, scale=scale, rot=R, clip=None)
    if not np.isfinite(out).all():
        return None
    return out


def normalize_pose_xy(pose_landmarks) -> np.ndarray | None:
    """
    Convert pose landmarks into a normalized feature tensor.

    Output shape: (22, 2) for landmark indices 11..32 (face removed).
    Normalization:
      - translate by hip center (or shoulder center fallback)
      - scale by shoulder width (or hip width fallback)
      - rotate to make shoulders horizontal (when available)
    """
    if pose_landmarks is None:
        return None

    lm = pose_landmarks

    # BlazePose indices
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24

    pts = _landmark_xy_array(lm, range(33))
    ls, rs = pts[L_SHOULDER], pts[R_SHOULDER]
    lh, rh = pts[L_HIP], pts[R_HIP]

    center = 0.5 * (lh + rh)
    if not np.isfinite(center).all():
        center = 0.5 * (ls + rs)

    # In normalized image coords, shoulder/hip width should not be extremely tiny.
    # A very small scale usually means a bad detection and causes numeric blow-ups.
    min_scale = 0.02
    scale = float(np.linalg.norm(ls - rs))
    if (not np.isfinite(scale)) or (scale < min_scale):
        scale = float(np.linalg.norm(lh - rh))
    if (not np.isfinite(scale)) or (scale < min_scale):
        return None

    # rotation (align shoulders horizontally)
    v = rs - ls
    ang = float(np.arctan2(v[1], v[0]))  # radians
    ca, sa = float(np.cos(-ang)), float(np.sin(-ang))
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

    out = _transform_xy_points(pts[11:33], center=center, scale=scale, rot=R, clip=5.0)
    if (not np.isfinite(out).all()) or float(np.max(np.abs(out))) > 5.0:
        return None
    return out


def normalize_pose_xy_v3(pose_landmarks) -> np.ndarray | None:
    """
    Normalization v3: more view-robust for side angles.

    Compared to v2, this prefers torso length as the scale (less dependent on yaw),
    and uses a hybrid rotation strategy:
      - front-ish: align shoulders to horizontal
      - side-ish:  align torso to vertical

    Output shape: (22, 2) for landmark indices 11..32.
    """
    if pose_landmarks is None:
        return None
    with np.errstate(all="ignore"):
        pts = _landmark_xy_array(pose_landmarks, range(33))
    out, valid = normalize_pose_xy_v3_batch(pts[None, :, :])
    return out[0] if valid[0] else None


def _v3_rotation_transpose(
    ls: np.ndarray,
    rs: np.ndarray,
    sh_c: np.ndarray,
    hip_c: np.ndarray,
    sh_w_f64: np.ndarray,
    torso_f64: np.ndarray,
    torso_fin: np.ndarray,
) -> np.ndarray:
    """按 v3 前/侧自适应策略计算每帧转置旋转矩阵 ``(M, 2, 2) float32``（与单帧 ``R.T`` 逐位一致）。

    两种参考轴统一保持正立（``-Y`` 朝上，肩在髋上）：
    - 侧视（``width_ratio < 0.35``）：将躯干向量 ``sh_c - hip_c`` 旋至 ``-Y``（``-pi/2``）；
    - 正/斜视（``width_ratio >= 0.35``）：将无向肩线 ``±(ls - rs)`` 旋至 ``+X``（``0``），
      选取满足 ``u × (sh_c - hip_c) < 0`` 的有向肩向量，使旋转后躯干落入 ``-Y`` 上半平面；
      当叉积为 0 或非有限（躯干退化/共线）时取 ``u_x >= 0`` 分支以最小旋转保持正立。
    """
    width_ratio = np.where(torso_fin, sh_w_f64 / (torso_f64 + 1e-6), 0.0)
    use_shoulders = width_ratio >= 0.35

    sh_v = ls - rs
    torso_v = sh_c - hip_c
    sh_x = sh_v[:, 0].astype(np.float64)
    sh_y = sh_v[:, 1].astype(np.float64)
    torso_x = torso_v[:, 0].astype(np.float64)
    torso_y = torso_v[:, 1].astype(np.float64)
    cross = sh_x * torso_y - sh_y * torso_x
    flip_sh = np.where(np.isfinite(cross) & (cross != 0.0), cross > 0.0, sh_x < 0.0)
    sh_aligned = np.where(flip_sh[:, None], rs - ls, sh_v)

    v = np.where(use_shoulders[:, None], sh_aligned, torso_v)
    target = np.where(use_shoulders, 0.0, -float(np.pi) / 2.0)

    v_norm_f64 = np.linalg.norm(v, axis=1).astype(np.float64)
    no_rot = (~np.isfinite(v_norm_f64)) | (v_norm_f64 < 1e-6)
    ang = np.arctan2(v[:, 1].astype(np.float64), v[:, 0].astype(np.float64))
    rot = target - ang
    ca = np.where(no_rot, 1.0, np.cos(rot)).astype(np.float32)
    sa = np.where(no_rot, 0.0, np.sin(rot)).astype(np.float32)

    rot_t = np.empty((ls.shape[0], 2, 2), dtype=np.float32)
    rot_t[:, 0, 0] = ca
    rot_t[:, 0, 1] = sa
    rot_t[:, 1, 0] = -sa
    rot_t[:, 1, 1] = ca
    return rot_t


def normalize_pose_xy_v3_batch(
    landmarks: np.ndarray,
    detected: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """批量版 v3 姿态归一化，与单帧 ``normalize_pose_xy_v3`` 逐位（0 ULP）一致。

    输入 ``landmarks`` 形状 ``(T, >=33, >=2)``（可为 float32/float64 或只读数组），
    可选 ``detected`` 形状 ``(T,)`` 布尔掩码。返回 ``(features[T, 22, 2] float32, valid[T] bool)``；
    ``T == 0`` 时安全返回 ``(0, 22, 2)`` 与 ``(0,)`` 空数组。
    """
    arr = np.asarray(landmarks)
    if arr.ndim != 3 or arr.shape[1] < 33 or arr.shape[2] < 2:
        raise ValueError(f"landmarks 形状必须为 (T, >=33, >=2)，实际 {arr.shape}")
    n = int(arr.shape[0])
    out = np.zeros((n, 22, 2), dtype=np.float32)
    ok = np.zeros((n,), dtype=bool)
    if n == 0:
        return out, ok

    if detected is None:
        det_idx = np.arange(n, dtype=np.intp)
    else:
        det = np.asarray(detected, dtype=bool)
        if det.shape != (n,):
            raise ValueError(f"detected 形状必须为 ({n},)，实际 {det.shape}")
        det_idx = np.flatnonzero(det)
    if det_idx.size == 0:
        return out, ok

    with np.errstate(all="ignore"):
        pts_all = np.asarray(arr[det_idx, :33, :2], dtype=np.float32)
        keep = np.flatnonzero(np.isfinite(pts_all[:, (11, 12, 23, 24), :]).all(axis=(1, 2)))
        if keep.size == 0:
            return out, ok

        cand, pts = det_idx[keep], pts_all[keep]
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
            return out, ok

        cand, pts = cand[s_keep], pts[s_keep]
        rot_t = _v3_rotation_transpose(
            ls[s_keep],
            rs[s_keep],
            sh_c[s_keep],
            hip_c[s_keep],
            sh_w_f64[s_keep],
            torso_f64[s_keep],
            torso_fin[s_keep],
        )
        scale = scale_f64[s_keep].astype(np.float32)
        shifted = (pts[:, 11:33, :] - center[s_keep][:, None, :]) / scale[:, None, None]
        transformed = np.clip(np.matmul(shifted, rot_t), -5.0, 5.0).astype(np.float32, copy=False)
        f_keep = np.flatnonzero(
            np.isfinite(transformed).all(axis=(1, 2))
            & (np.max(np.abs(transformed), axis=(1, 2)) <= 5.0)
        )
        if f_keep.size > 0:
            out[cand[f_keep]] = transformed[f_keep]
            ok[cand[f_keep]] = True
    return out, ok


def _blaze33_xy_getter(pose_landmarks):
    """返回一个 ``getter(i) -> (x, y) float32`` ，统一 MediaPipe landmark 对象与
    YOLO ``(33,4)`` numpy 行两种输入，供 ``body_core_v1`` 共享 normalizer 使用。

    - MediaPipe：``pose_landmarks`` 是一串带 ``.x/.y`` 属性的 landmark 对象。
    - YOLO：``pose_landmarks`` 是 ``(33,4)`` 的 ``(x, y, z, conf)`` numpy 行
      （由 ``core.pose.backends.yolo.map_coco17_to_blaze33`` 产出）。

    返回 ``None`` 表示输入无法识别。
    """
    if pose_landmarks is None:
        return None
    arr = None
    if isinstance(pose_landmarks, np.ndarray):
        arr = pose_landmarks
    elif hasattr(pose_landmarks, "shape") and not hasattr(pose_landmarks, "__len__"):
        arr = np.asarray(pose_landmarks)
    if arr is not None:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim != 2 or a.shape[0] < 33 or a.shape[1] < 2:
            return None

        def _get(i: int) -> np.ndarray:
            return np.array([a[i, 0], a[i, 1]], dtype=np.float32)

        return _get

    # MediaPipe landmark 对象序列。
    lm = pose_landmarks

    def _get_obj(i: int) -> np.ndarray:
        return np.array([float(lm[i].x), float(lm[i].y)], dtype=np.float32)

    return _get_obj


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


def normalize_pose_body_core_v1(pose_landmarks) -> np.ndarray | None:
    """``body_core_v1`` 共享 normalizer（YOLO 迁移 Issue #8 / S2）。

    只使用躯干四肢核心 12 点（肩/肘/腕 + 髋/膝/踝，BlazePose 11..16 / 23..28），
    输出 ``(12, 2)``。归一化策略与 ``normalize_pose_xy_v3`` 同构（躯干长度为主尺度、
    front/side 自适应旋转），但**索引、输出 shape 与关节顺序都来自 ``body_core_v1``
    layout**，因此 YOLO（COCO17 映射）与 MediaPipe 都能产出同一布局，供 #10 三方对比。

    输入兼容
    --------
    - MediaPipe：landmark 对象序列（带 ``.x/.y``）。
    - YOLO：``(33,4)`` numpy 行（``map_coco17_to_blaze33`` 的输出）。

    body_core_v1 的 12 点全部落在 COCO17 可映射点，因此 YOLO 路径下这些点是真实点
    （非合成缺失点）；缺失点不参与该布局，不会污染归一化。
    """
    from core.pose.layouts import BODY_CORE_V1

    get_xy = _blaze33_xy_getter(pose_landmarks)
    if get_xy is None:
        return None

    # BlazePose 索引（与 BODY_CORE_V1.source_indices 对应）。
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24

    ls, rs = get_xy(L_SHOULDER), get_xy(R_SHOULDER)
    lh, rh = get_xy(L_HIP), get_xy(R_HIP)

    if (
        (not np.isfinite(ls).all())
        or (not np.isfinite(rs).all())
        or (not np.isfinite(lh).all())
        or (not np.isfinite(rh).all())
    ):
        return None

    with np.errstate(all="ignore"):
        sh_c = 0.5 * (ls + rs)
        hip_c = 0.5 * (lh + rh)
        center = hip_c if np.isfinite(hip_c).all() else sh_c
        if not np.isfinite(center).all():
            return None

        shoulder_w = float(np.linalg.norm(ls - rs))
        hip_w = float(np.linalg.norm(lh - rh))
        torso_len = float(np.linalg.norm(sh_c - hip_c))

        # 与 v3 同构：优先用躯干长度作为尺度（对 yaw 更稳），回退到肩宽/髋宽。
        min_scale = 0.02
        scale = (
            torso_len
            if (np.isfinite(torso_len) and torso_len >= min_scale)
            else max(shoulder_w, hip_w)
        )
        if (not np.isfinite(scale)) or (scale < min_scale):
            return None

        # 与 v3 共用同一正立前/侧自适应旋转实现，避免分叉。
        rot_t = _v3_rotation_transpose(
            ls[None, :],
            rs[None, :],
            sh_c[None, :],
            hip_c[None, :],
            np.array([shoulder_w], dtype=np.float64),
            np.array([torso_len], dtype=np.float64),
            np.array([np.isfinite(torso_len)], dtype=bool),
        )[0]

        pts = np.stack([get_xy(int(src)) for src in BODY_CORE_V1.source_indices], axis=0)
        out = _transform_xy_points(pts, center=center, scale=float(scale), rot=rot_t.T, clip=5.0)
        if (not np.isfinite(out).all()) or float(np.max(np.abs(out))) > 5.0:
            return None
        return out
