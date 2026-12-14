# -*- coding: utf-8 -*-
"""模板 metadata 扩展 + 向后兼容回归（YOLO 迁移 S1 / Issue #6 Part B/C）。

覆盖
----
1. 新模板：通过 ``create_template_from_video``（确定性回放）生成模板，断言 Issue #6
   metadata 字段齐全且取值正确，且 ``feature_layout`` 写入注册表布局名。
2. 向后兼容：构造“缺新字段”的 legacy 模板（取已提交模板，剥掉新键后另存），
   断言 ``compare_video_to_template`` / ``compare_video_to_dual_templates`` 仍能加载并
   运行不报错，且 ``normalize_template_meta`` 能补齐默认值。

确定性
------
与 golden 回归一致，通过 ``tests/golden_harness.py`` 回放已提交的 ``(T,33,4)`` landmark
fixture，不依赖 MediaPipe 实际推理。

验收命令
--------
    .\\.venv\\Scripts\\python.exe -m pytest tests\\test_template_metadata.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.evaluation import (  # noqa: E402
    COMPARE,
    EXAM_POOL_TEMPLATES,
    LEGACY_DEFAULT_FEATURE_LAYOUT,
    ONLINE,
    TemplateError,
    compare_dual_templates as compare_video_to_dual_templates,
    load_template,
    match_video,
    normalize_template_meta,
)
from core.pose import (  # noqa: E402
    AXIS_ORIENTATION_KEY,
    AXIS_ORIENTATION_UPRIGHT,
    BODY_CORE_V1,
    normalize_pose_body_core_v1,
    normalize_pose_xy_v3_batch,
)
from core.services import compare_video as compare_video_to_template, create_template_from_video  # noqa: E402
from core.evaluation.templates import template_meta_defaults  # noqa: E402
from tests import golden_harness as H  # noqa: E402

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"

FRONT_SRC = "golden://front_src.mp4"
SIDE_SRC = "golden://side_src.mp4"
STUDENT = "golden://student.mp4"
FPS = 30.0

# 历史模板使用的 feature_layout 字符串（loader 需继续兼容）。
LEGACY_FEATURE_LAYOUT = "pose_indices_11_32_xy_rot_scale_norm_v3"
EXPECTED_FEATURE_LAYOUT = "pose33_v3"

# Issue #6 metadata 字段（含取值）。
_ISSUE6_FIELDS = {
    "backend": "mediapipe",
    "model_name": "pose_landmarker_full",
    "feature_layout": EXPECTED_FEATURE_LAYOUT,
    "normalizer_version": "v3",
    "confidence_kind": "visibility",
    "validity_policy": "visibility_thr",
    "valid_conf_thr": 0.5,
}


def _load_raw(name: str) -> np.ndarray:
    d = np.load(FIX_DIR / name, allow_pickle=True)
    return np.asarray(d["landmarks"], dtype=np.float32)


def _load_meta(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return dict(d["meta"].item())


# --------------------------------------------------------------------------- #
# 1) 新模板：Issue #6 字段齐全 + feature_layout 使用注册表布局名
# --------------------------------------------------------------------------- #
def test_new_template_has_all_metadata_fields(tmp_path):
    front_raw = _load_raw("front_src_raw.npz")
    out_path = tmp_path / "front_template_new.npz"

    H.clear_registry()
    H.register_video(FRONT_SRC, front_raw, fps=FPS)
    with H.replay_context():
        create_template_from_video(FRONT_SRC, pose_variant="full", out_path=out_path)
    H.clear_registry()

    meta = _load_meta(out_path)

    # Issue #6 字段齐全且取值正确
    assert meta["backend"] == "mediapipe"
    assert meta["model_name"] == "pose_landmarker_full"
    assert meta["feature_layout"] == EXPECTED_FEATURE_LAYOUT
    assert meta["normalizer_version"] == "v3"
    assert meta[AXIS_ORIENTATION_KEY] == AXIS_ORIENTATION_UPRIGHT
    assert meta["confidence_kind"] == "visibility"
    assert meta["validity_policy"] == "visibility_thr"
    assert float(meta["valid_conf_thr"]) == pytest.approx(0.5, abs=1e-9)
    assert "feature_layout_name" not in meta

    # feature_layout 使用 #4 注册表布局名，供 #7/#8 后续统一读取
    assert meta["feature_layout"] == EXPECTED_FEATURE_LAYOUT
    # 既有字段仍在
    assert meta["pose_variant"] == "full"
    assert meta["running_mode"] == "video"


def test_template_meta_defaults_and_normalize():
    defaults = template_meta_defaults()
    # 默认值与字段集合一致
    for key, value in _ISSUE6_FIELDS.items():
        assert key in defaults
        if isinstance(value, float):
            assert float(defaults[key]) == pytest.approx(value, abs=1e-9)
        else:
            assert defaults[key] == value
    assert "feature_layout_name" not in defaults

    # normalize 只补缺失键，不覆盖已存在的值
    legacy = {"feature_layout": LEGACY_FEATURE_LAYOUT, "backend": "custom"}
    normalized = normalize_template_meta(dict(legacy))
    assert normalized["feature_layout"] == LEGACY_FEATURE_LAYOUT  # 旧模板已有值不覆盖
    assert normalized["backend"] == "custom"  # 已存在不覆盖
    assert normalized["model_name"] == "pose_landmarker_full"  # 缺失补默认
    assert normalized["normalizer_version"] == "v3"
    assert normalized["validity_policy"] == "visibility_thr"
    assert float(normalized["valid_conf_thr"]) == pytest.approx(0.5, abs=1e-9)


def test_normalize_accepts_transitional_feature_layout_name():
    transitional = {"feature_layout_name": EXPECTED_FEATURE_LAYOUT}
    normalized = normalize_template_meta(dict(transitional))
    assert normalized["feature_layout"] == EXPECTED_FEATURE_LAYOUT
    assert "feature_layout_name" not in normalized


# --------------------------------------------------------------------------- #
# 2) 向后兼容：缺新字段的 legacy 模板仍能加载并比对
# --------------------------------------------------------------------------- #
def _make_legacy_template(src: Path, dst: Path) -> dict:
    """复制已提交模板，剥掉 Issue #6 与 #99 新增字段，另存为 legacy 模板。"""
    d = np.load(src, allow_pickle=True)
    features = d["features"]
    meta = dict(d["meta"].item())
    for key in (*_ISSUE6_FIELDS, AXIS_ORIENTATION_KEY):
        meta.pop(key, None)
    meta["feature_layout"] = LEGACY_FEATURE_LAYOUT
    np.savez_compressed(dst, features=features, meta=np.array(meta, dtype=object))
    return meta


def test_legacy_template_missing_fields_normalized():
    # 直接验证 normalize 能把“剥光新字段”的 meta 补齐。
    stripped = {
        k: v
        for k, v in _load_meta(FIX_DIR / "front_template.npz").items()
        if k not in _ISSUE6_FIELDS
    }
    for key in _ISSUE6_FIELDS:
        assert key not in stripped
    stripped["feature_layout"] = LEGACY_FEATURE_LAYOUT
    normalized = normalize_template_meta(dict(stripped))
    for key in _ISSUE6_FIELDS:
        assert key in normalized, f"normalize 未补齐 {key}"
    assert normalized["feature_layout"] == LEGACY_FEATURE_LAYOUT


def test_missing_feature_layout_metadata_preserves_legacy_runtime_fallback(tmp_path, monkeypatch):
    legacy_tpl = tmp_path / "missing_feature_layout.npz"
    d = np.load(FIX_DIR / "front_template.npz", allow_pickle=True)
    meta = dict(d["meta"].item())
    for key in _ISSUE6_FIELDS:
        meta.pop(key, None)
    meta.pop("feature_layout_name", None)
    np.savez_compressed(legacy_tpl, features=d["features"], meta=np.array(meta, dtype=object))

    captured: dict[str, str] = {}

    def fake_extract(video_path, *, normalizer, **kwargs):
        captured["normalizer"] = normalizer.__name__
        return np.zeros((40, 22, 2), dtype=np.float32), FPS, None

    monkeypatch.setattr(
        "core.evaluation.matching.engine.extract_features", fake_extract
    )  # P3：比对迁入 evaluation
    compare_video_to_template(legacy_tpl, STUDENT, pose_variant="full")

    # The normalized metadata is filled for downstream visibility, but runtime matching must still
    # preserve the pre-Issue #6 fallback for templates that had no feature_layout key at all.
    assert normalize_template_meta(dict(meta))["feature_layout"] == EXPECTED_FEATURE_LAYOUT
    assert LEGACY_DEFAULT_FEATURE_LAYOUT == "pose_indices_11_32_xy_rot_scale_norm"
    assert captured["normalizer"] == "normalize_pose_xy_v1"


def test_legacy_single_template_still_loads(tmp_path):
    legacy_tpl = tmp_path / "legacy_front_template.npz"
    legacy_meta = _make_legacy_template(FIX_DIR / "front_template.npz", legacy_tpl)
    # 确认 legacy 模板确实缺新字段
    for key in _ISSUE6_FIELDS:
        if key == "feature_layout":
            assert legacy_meta[key] == LEGACY_FEATURE_LAYOUT
        else:
            assert key not in legacy_meta

    student_raw = _load_raw("student_raw.npz")
    H.clear_registry()
    H.register_video(STUDENT, student_raw, fps=FPS)
    with H.replay_context():
        res = compare_video_to_template(legacy_tpl, STUDENT, pose_variant="full")
    H.clear_registry()

    # 数值断言保持宽松：只要返回结果对象、分数有限即可。
    assert res is not None
    assert np.isfinite(float(res.score))
    assert np.isfinite(float(res.avg_cost))


def test_legacy_dual_templates_still_load(tmp_path):
    legacy_front = tmp_path / "legacy_front.npz"
    legacy_side = tmp_path / "legacy_side.npz"
    _make_legacy_template(FIX_DIR / "front_template.npz", legacy_front)
    _make_legacy_template(FIX_DIR / "side_template.npz", legacy_side)

    student_raw = _load_raw("student_raw.npz")
    H.clear_registry()
    H.register_video(STUDENT, student_raw, fps=FPS)
    with H.replay_context():
        res = compare_video_to_dual_templates(
            legacy_front,
            legacy_side,
            STUDENT,
            pose_variant="full",
            enable_rules=True,
            enable_error_analysis=True,
        )
    H.clear_registry()

    assert res is not None
    assert 0 <= int(res.combined_percent) <= 100
    assert np.isfinite(float(res.front_score))
    assert np.isfinite(float(res.side_score))


def test_mixed_legacy_and_new_layout_aliases_match(tmp_path):
    legacy_front = tmp_path / "legacy_front.npz"
    _make_legacy_template(FIX_DIR / "front_template.npz", legacy_front)

    side_raw = _load_raw("side_src_raw.npz")
    new_side = tmp_path / "new_side.npz"
    H.clear_registry()
    H.register_video(SIDE_SRC, side_raw, fps=FPS)
    with H.replay_context():
        create_template_from_video(SIDE_SRC, pose_variant="full", out_path=new_side)
    H.clear_registry()

    assert _load_meta(legacy_front)["feature_layout"] == LEGACY_FEATURE_LAYOUT
    assert _load_meta(new_side)["feature_layout"] == EXPECTED_FEATURE_LAYOUT

    student_raw = _load_raw("student_raw.npz")
    H.clear_registry()
    H.register_video(STUDENT, student_raw, fps=FPS)
    with H.replay_context():
        res = compare_video_to_dual_templates(
            legacy_front,
            new_side,
            STUDENT,
            pose_variant="full",
            enable_rules=False,
            enable_error_analysis=False,
        )
    H.clear_registry()

    assert res is not None
    assert 0 <= int(res.combined_percent) <= 100


# --------------------------------------------------------------------------- #
# 3) Issue #99：旧版倒置/斜肩旋转 pose33_v3 / body_core_v1 模板读取自动旋正兼容
# --------------------------------------------------------------------------- #
def _legacy_pre99_features(raw: np.ndarray, *, source_indices: tuple[int, ...]) -> np.ndarray:
    """按修复前（origin/main）的旧 0.35 切轴与 rs-ls 规则生成真实历史模板特征（含倒置与斜肩旋转差）。"""
    pts = np.asarray(raw, dtype=np.float32)[:, :33, :2]
    ls, rs, lh, rh = pts[:, 11], pts[:, 12], pts[:, 23], pts[:, 24]
    sh_c, hip_c = 0.5 * (ls + rs), 0.5 * (lh + rh)
    sh_w = np.linalg.norm(ls - rs, axis=1).astype(np.float64)
    hip_w = np.linalg.norm(lh - rh, axis=1).astype(np.float64)
    torso = np.linalg.norm(sh_c - hip_c, axis=1).astype(np.float64)
    scale = np.where(torso >= 0.02, torso, np.maximum(sh_w, hip_w)).astype(np.float32)
    use_sh = (sh_w / (torso + 1e-6)) >= 0.35
    v = np.where(use_sh[:, None], rs - ls, sh_c - hip_c)
    target = np.where(use_sh, 0.0, -float(np.pi) / 2.0)
    ang = np.arctan2(v[:, 1].astype(np.float64), v[:, 0].astype(np.float64))
    rot = target - ang
    ca, sa = np.cos(rot).astype(np.float32), np.sin(rot).astype(np.float32)
    rot_t = np.empty((pts.shape[0], 2, 2), dtype=np.float32)
    rot_t[:, 0, 0] = ca
    rot_t[:, 0, 1] = sa
    rot_t[:, 1, 0] = -sa
    rot_t[:, 1, 1] = ca
    shifted = (pts[:, list(source_indices), :] - hip_c[:, None, :]) / scale[:, None, None]
    return np.clip(np.matmul(shifted, rot_t), -5.0, 5.0).astype(np.float32)


def _legacy_flipped_v3(raw: np.ndarray) -> np.ndarray:
    return _legacy_pre99_features(raw, source_indices=tuple(range(11, 33)))


@pytest.mark.parametrize(
    ("contract", "extra_meta"),
    [
        (COMPARE, {"feature_layout": EXPECTED_FEATURE_LAYOUT, "normalizer_version": "v3"}),
        (COMPARE, {"feature_layout": LEGACY_FEATURE_LAYOUT}),
        (
            EXAM_POOL_TEMPLATES,
            {
                "pose_variant": "heavy",
                "feature_layout": EXPECTED_FEATURE_LAYOUT,
                "normalizer_version": "v3",
            },
        ),
        (
            ONLINE,
            {
                "pose_variant": "heavy",
                "feature_layout": EXPECTED_FEATURE_LAYOUT,
                "normalizer_version": "v3",
            },
        ),
    ],
)
def test_load_template_canonicalizes_legacy_v3_flipped_frames(tmp_path, contract, extra_meta):
    """缺 axis_orientation 标记的旧版 v3 模板（含混合倒置、斜肩旋转与零补帧）读取后精确旋正至新坐标系。"""
    side_raw = _load_raw("side_src_raw.npz")[15:47]
    # 历史旧模板不含 valid_mask 且不把低可见关节置零，故以纯 (x, y) 坐标对照旋正精度
    expected_new, ok = normalize_pose_xy_v3_batch(side_raw[:, :, :2])
    assert ok.all()
    legacy_feats = _legacy_flipped_v3(side_raw)
    # 确认样本确实同时包含倒置帧（sh_y > hip_y）与正立帧（sh_y < hip_y）
    sh_y = legacy_feats[:, 0:2, 1].mean(axis=1)
    hip_y = legacy_feats[:, 12:14, 1].mean(axis=1)
    assert (sh_y > hip_y).any() and (sh_y < hip_y).any()

    # 头部拼一帧全零补帧，验证不触发误翻
    zero_pad = np.zeros((1, 22, 2), dtype=np.float32)
    disk_feats = np.concatenate([zero_pad, legacy_feats], axis=0)
    expected_full = np.concatenate([zero_pad, expected_new], axis=0)

    tpl_path = tmp_path / "legacy_side.npz"
    meta = {"fps": FPS, **extra_meta}
    assert AXIS_ORIENTATION_KEY not in meta
    np.savez_compressed(tpl_path, features=disk_feats, meta=np.array(meta, dtype=object))

    loaded = load_template(tpl_path, contract)
    assert AXIS_ORIENTATION_KEY not in loaded.raw_meta
    assert loaded.meta[AXIS_ORIENTATION_KEY] == AXIS_ORIENTATION_UPRIGHT
    np.testing.assert_allclose(loaded.features, expected_full, atol=1e-5)
    np.testing.assert_array_equal(loaded.features[0], 0.0)


def test_load_template_canonicalizes_legacy_body_core_v1(tmp_path):
    """缺 axis_orientation 标记的旧版 body_core_v1 模板（含斜肩旋转与倒置）读取时精确还原。"""
    front_raw = _load_raw("front_src_raw.npz")[:12]
    expected = np.stack([normalize_pose_body_core_v1(row[:, :2]) for row in front_raw], axis=0)
    legacy_feats = _legacy_pre99_features(front_raw, source_indices=BODY_CORE_V1.source_indices)
    tpl_path = tmp_path / "legacy_bc.npz"
    meta = {
        "feature_layout": BODY_CORE_V1.name,
        "normalizer_version": "body_core_v1",
        "backend": "mediapipe",
    }
    np.savez_compressed(tpl_path, features=legacy_feats, meta=np.array(meta, dtype=object))

    loaded = load_template(tpl_path, COMPARE)
    assert loaded.meta[AXIS_ORIENTATION_KEY] == AXIS_ORIENTATION_UPRIGHT
    np.testing.assert_allclose(loaded.features, expected, atol=1e-5)


def test_load_template_respects_upright_marker_and_leaves_v1_v2_untouched(tmp_path):
    """带新方向标记的模板与历史 v1/v2 模板不被旧版旋正规则改动。"""
    inverted = np.zeros((4, 22, 2), dtype=np.float32)
    inverted[:, 0:2, 1] = 1.0  # 显式 sh_y > hip_y
    inverted[:, 12:14, 1] = 0.0
    inverted[:, 16:18, 1] = -1.2

    marked_tpl = tmp_path / "marked_new.npz"
    np.savez_compressed(
        marked_tpl,
        features=inverted,
        meta=np.array(
            {
                "feature_layout": EXPECTED_FEATURE_LAYOUT,
                "normalizer_version": "v3",
                AXIS_ORIENTATION_KEY: AXIS_ORIENTATION_UPRIGHT,
            },
            dtype=object,
        ),
    )
    np.testing.assert_array_equal(load_template(marked_tpl, COMPARE).features, inverted)

    for fname, layout in (
        ("legacy_v1.npz", LEGACY_DEFAULT_FEATURE_LAYOUT),
        ("legacy_v2.npz", "pose_indices_11_32_xy_rot_scale_norm_v2"),
    ):
        p = tmp_path / fname
        np.savez_compressed(
            p,
            features=inverted,
            meta=np.array({"feature_layout": layout}, dtype=object),
        )
        np.testing.assert_array_equal(load_template(p, COMPARE).features, inverted)


def test_legacy_upside_down_template_matches_new_student_video_and_cross_stance(tmp_path):
    """历史倒置正面/侧面模板与新归一化学员视频（含正面镜像换架）直接匹配满分。"""
    front_raw = _load_raw("front_src_raw.npz")[60:90]
    side_raw = _load_raw("side_src_raw.npz")[15:47]

    legacy_front = tmp_path / "legacy_front_heavy.npz"
    legacy_side = tmp_path / "legacy_side_heavy.npz"
    for path, raw in ((legacy_front, front_raw), (legacy_side, side_raw)):
        legacy_feats = _legacy_flipped_v3(raw)
        np.savez_compressed(
            path,
            features=legacy_feats,
            meta=np.array(
                {
                    "pose_variant": "heavy",
                    "feature_layout": EXPECTED_FEATURE_LAYOUT,
                    "normalizer_version": "v3",
                    "running_mode": "video",
                    "stance": "left",
                    "fps": FPS,
                },
                dtype=object,
            ),
        )

    # 构造正面镜像右式学员视频（x -> 1 - x 且左右点互换）与侧面跨左右式学员视频（仅互换左右点）
    front_right_raw = front_raw.copy()
    front_right_raw[..., 0] = 1.0 - front_right_raw[..., 0]
    side_right_raw = side_raw.copy()
    for arr in (front_right_raw, side_right_raw):
        for a in range(11, 33, 2):
            tmp = arr[:, a].copy()
            arr[:, a] = arr[:, a + 1]
            arr[:, a + 1] = tmp

    H.clear_registry()
    H.register_video("golden://legacy_front_stu.mp4", front_raw, fps=FPS)
    H.register_video("golden://legacy_front_right.mp4", front_right_raw, fps=FPS)
    H.register_video("golden://legacy_side_stu.mp4", side_raw, fps=FPS)
    H.register_video("golden://legacy_side_right.mp4", side_right_raw, fps=FPS)
    try:
        with H.replay_context():
            m_front = match_video([legacy_front], "golden://legacy_front_stu.mp4", view="front")[0]
            m_side = match_video([legacy_side], "golden://legacy_side_stu.mp4", view="side")[0]
            m_cross_front = match_video(
                [legacy_front],
                "golden://legacy_front_right.mp4",
                target_stance="right",
                view="front",
            )[0]
            m_cross_side = match_video(
                [legacy_side],
                "golden://legacy_side_right.mp4",
                target_stance="right",
                view="side",
            )[0]
    finally:
        H.clear_registry()

    assert m_front.score == pytest.approx(1.0, abs=1e-4)
    assert m_side.score == pytest.approx(1.0, abs=1e-4)
    assert m_cross_front.score >= 0.999
    assert m_cross_side.score == pytest.approx(1.0, abs=1e-4)


def test_invalid_shoulder_placeholder_does_not_perturb_dual_template_split_or_score():
    """[P0-1] 单视频双模板中不可见肩髋占位坐标变化不得左右正侧切分、匹配区间与综合分。"""
    st_a = _load_raw("student_raw.npz").copy()
    st_b = st_a.copy()
    st_a[:50, 11, 3] = 0.0
    st_a[:50, 11, :2] = (0.38, 0.32)
    st_b[:50, 11, 3] = 0.0
    st_b[:50, 11, :2] = (0.90, 0.32)
    H.clear_registry()
    H.register_video("golden://p01_split_a.mp4", st_a, fps=FPS)
    H.register_video("golden://p01_split_b.mp4", st_b, fps=FPS)
    try:
        with H.replay_context():
            ra = compare_video_to_dual_templates(
                FIX_DIR / "front_template.npz",
                FIX_DIR / "side_template.npz",
                "golden://p01_split_a.mp4",
                pose_variant="full",
            )
            rb = compare_video_to_dual_templates(
                FIX_DIR / "front_template.npz",
                FIX_DIR / "side_template.npz",
                "golden://p01_split_b.mp4",
                pose_variant="full",
            )
    finally:
        H.clear_registry()
    assert ra.front_segment == rb.front_segment and ra.side_segment == rb.side_segment
    assert ra.front_score == rb.front_score and ra.side_score == rb.side_score
    assert ra.combined_percent == rb.combined_percent
    assert [(m.start_frame, m.end_frame) for m in ra.front_matches] == [
        (m.start_frame, m.end_frame) for m in rb.front_matches
    ]
    assert [(m.start_frame, m.end_frame) for m in ra.side_matches] == [
        (m.start_frame, m.end_frame) for m in rb.side_matches
    ]


def test_legacy_v1_and_v2_templates_ignore_hidden_wrist_and_reject_hidden_anchor(tmp_path):
    """[P0-2] 无布局元数据的 v1 模板与 v2 模板在学员侧统一校验锚点与逐关节有效性。"""
    from core.evaluation import ActionTemplateBinding, ExamScoringConfig, score_exam
    from core.pose import normalize_pose_xy, normalize_pose_xy_v1

    base = _load_raw("front_src_raw.npz")[10].copy()
    base[:, 3] = 0.95
    seq16 = np.repeat(base[None, :, :], 16, axis=0)
    t_v1 = tmp_path / "legacy_v1.npz"
    t_v2 = tmp_path / "legacy_v2.npz"
    np.savez_compressed(
        t_v1,
        features=np.stack([normalize_pose_xy_v1(r) for r in seq16], axis=0),
        meta=np.array({"pose_variant": "heavy", "fps": FPS}, dtype=object),
    )
    np.savez_compressed(
        t_v2,
        features=np.stack([normalize_pose_xy(r) for r in seq16], axis=0),
        meta=np.array(
            {
                "feature_layout": "pose_indices_11_32_xy_rot_scale_norm_v2",
                "pose_variant": "heavy",
                "fps": FPS,
            },
            dtype=object,
        ),
    )
    s_hid = seq16.copy()
    s_hid[:, 15, 3] = 0.0
    s_hid[:, 15, :2] = (0.02, 0.86)
    s_vis_moved = seq16.copy()
    s_vis_moved[:, 15, :2] = (0.02, 0.86)
    s_bad_sh = seq16.copy()
    s_bad_sh[:, 11, 3] = 0.0
    s_bad_sh[:, 11, :2] = (0.02, 0.86)

    H.clear_registry()
    for name, arr in (
        ("ok", seq16),
        ("hid", s_hid),
        ("moved", s_vis_moved),
        ("sh", s_bad_sh),
    ):
        H.register_video(f"golden://p02_{name}.mp4", arr, fps=FPS)
    cfg_v1 = ExamScoringConfig(
        scoring_mode="template_only",
        actions=("front_straight",),
        templates={
            "front_straight": ActionTemplateBinding(action="front_straight", front_template=t_v1)
        },
    )
    try:
        with H.replay_context():
            ex_ok = score_exam("golden://p02_ok.mp4", None, cfg_v1)
            ex_hid = score_exam("golden://p02_hid.mp4", None, cfg_v1)
            ex_moved = score_exam("golden://p02_moved.mp4", None, cfg_v1)
            ex_sh = score_exam("golden://p02_sh.mp4", None, cfg_v1)
            m_v2_ok = match_video([t_v2], "golden://p02_ok.mp4", pose_variant="heavy")[0]
            m_v2_hid = match_video([t_v2], "golden://p02_hid.mp4", pose_variant="heavy")[0]
            m_v2_moved = match_video([t_v2], "golden://p02_moved.mp4", pose_variant="heavy")[0]
            m_v2_sh = match_video([t_v2], "golden://p02_sh.mp4", pose_variant="heavy")[0]
    finally:
        H.clear_registry()

    assert ex_ok.combined_percent == 100 and ex_hid.combined_percent == 100
    assert ex_moved.combined_percent is not None and ex_moved.combined_percent < 70
    assert ex_sh.combined_percent is None
    assert m_v2_ok.score == pytest.approx(1.0, abs=1e-5)
    assert m_v2_hid.score == pytest.approx(1.0, abs=1e-5)
    assert m_v2_moved.score is not None and m_v2_moved.score < 0.7
    assert not m_v2_sh.available


def test_load_template_rejects_non_bool_and_nan_valid_mask(tmp_path):
    """[P1-3] 读取模板时拒绝非 bool / 含 NaN 的损坏 valid_mask，缺字段仍按历史模板读取。"""
    feats = np.zeros((16, 22, 2), dtype=np.float32)
    meta = np.array(
        {
            "feature_layout": EXPECTED_FEATURE_LAYOUT,
            "normalizer_version": "v3",
            "pose_variant": "heavy",
            AXIS_ORIENTATION_KEY: AXIS_ORIENTATION_UPRIGHT,
        },
        dtype=object,
    )
    nan_tpl = tmp_path / "nan_mask.npz"
    np.savez_compressed(
        nan_tpl, features=feats, valid_mask=np.full((16, 22), np.nan, dtype=np.float32), meta=meta
    )
    with pytest.raises(ValueError, match="bool"):
        load_template(nan_tpl, COMPARE)
    with pytest.raises(TemplateError, match="bool"):
        load_template(nan_tpl, EXAM_POOL_TEMPLATES)

    legacy_tpl = tmp_path / "no_mask.npz"
    np.savez_compressed(legacy_tpl, features=feats, meta=meta)
    assert load_template(legacy_tpl, COMPARE).valid_mask is None
