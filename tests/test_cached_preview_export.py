# -*- coding: utf-8 -*-
"""缓存关键点预览导出与 VideoSource 起始前 grab 跳帧的单元测试与回归测试。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.foundation.tasks import CancelToken, Cancelled
from core.media import DecodeOptions, open_video
from core.media import video_source as vs_mod
from core.pose import (
    FORMAL,
    POSE33_V3,
    EngineSpec,
    PoseSequence,
    SourceMeta,
    annotate_video,
    as_landmark_objects,
    draw_skeleton,
    extract as pose_extract,
    normalize_pose_xy_v3,
    render_pose,
)
from core.pose import annotate as annotate_mod
from core.pose.render import draw_joint_angles
from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY
from core.services import (
    compare_video,
    create_template_from_video,
    create_template_pair,
    export_match_preview,
    write_pose_preview,
)


def _write_test_video(
    path: Path, frames: int = 24, *, width: int = 96, height: int = 72, fps: float = 30.0
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()
    for idx in range(frames):
        frame = np.full((height, width, 3), 20 + (idx * 7) % 180, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _make_sample_landmarks(frame_idx: int) -> np.ndarray:
    """构造带可见与低置信度点的 (33, 4) 归一化关键点数组。"""
    lm = np.zeros((33, 4), dtype=np.float64)
    shift = 0.005 * (frame_idx % 10)
    # 躯干与四肢核心点（高可见度 >= DRAW_VIS_THR）
    coords = {
        11: (0.40 + shift, 0.30),  # L_SHOULDER
        12: (0.60 + shift, 0.30),  # R_SHOULDER
        13: (0.32 + shift, 0.45),  # L_ELBOW
        14: (0.68 + shift, 0.45),  # R_ELBOW
        15: (0.28 + shift, 0.58),  # L_WRIST
        16: (0.72 + shift, 0.58),  # R_WRIST
        23: (0.42 + shift, 0.56),  # L_HIP
        24: (0.58 + shift, 0.56),  # R_HIP
        25: (0.40 + shift, 0.74),  # L_KNEE
        26: (0.60 + shift, 0.74),  # R_KNEE
        27: (0.39 + shift, 0.90),  # L_ANKLE
        28: (0.61 + shift, 0.90),  # R_ANKLE
        29: (0.37 + shift, 0.93),  # L_HEEL
        30: (0.63 + shift, 0.93),  # R_HEEL
        31: (0.41 + shift, 0.94),  # L_FOOT_INDEX
        32: (0.59 + shift, 0.94),  # R_FOOT_INDEX
    }
    for idx, (x, y) in coords.items():
        lm[idx] = (x, y, 0.0, 0.95)
    # 故意把左手腕在某些帧置低可见度以验证 DRAW_VIS_THR 过滤一致
    if frame_idx % 2 == 1:
        lm[15, 3] = 0.1
    # 面部点（draw_face=False 时不应绘制）
    lm[0] = (0.50 + shift, 0.18, 0.0, 0.95)
    return lm


def _make_pose_sequence(
    video: Path,
    frame_indices: list[int],
    *,
    detected_mask: list[bool] | None = None,
    decoded_mask: list[bool] | None = None,
    fps: float = 30.0,
    width: int = 96,
    height: int = 72,
    pose_variant: str = "full",
) -> PoseSequence:
    n = len(frame_indices)
    landmarks = np.zeros((n, 33, 4), dtype=np.float64)
    detected = (
        np.ones((n,), dtype=bool)
        if detected_mask is None
        else np.asarray(detected_mask, dtype=bool)
    )
    decoded = (
        np.ones((n,), dtype=bool) if decoded_mask is None else np.asarray(decoded_mask, dtype=bool)
    )
    for row_idx, f_idx in enumerate(frame_indices):
        if detected[row_idx]:
            landmarks[row_idx] = _make_sample_landmarks(f_idx)
    idx_arr = np.asarray(frame_indices, dtype=np.int64)
    t_ms = (idx_arr * 1000.0 / fps).astype(np.int64)
    wh = np.tile(np.array([width, height], dtype=np.int64), (n, 1))
    meta = SourceMeta(
        video=str(video),
        fps=fps,
        fps_reported=fps,
        frame_count=max(frame_indices) + 1 if frame_indices else 0,
        width=width,
        height=height,
        engine=EngineSpec(pose_variant=pose_variant, running_mode="video", enable_hands=False),
        profile=FORMAL.name,
        tracking="sequential",
        validity_policy=MEDIAPIPE_VALIDITY_POLICY,
        valid_conf_thr=DEFAULT_VALID_CONF_THR,
        frames_scanned=n,
        stride=1,
        inference_size=(width, height),
    )
    return PoseSequence(
        landmarks=landmarks,
        detected=detected,
        decoded=decoded,
        frame_index=idx_arr,
        t_ms=t_ms,
        source_wh=wh,
        meta=meta,
    )


class _CapturingWriter:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.released = False

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True


class _SpyCapture:
    """包装真实 cv2.VideoCapture，记录每次 grab / retrieve / read 调用。"""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.ops: list[str] = []

    def grab(self) -> bool:
        self.ops.append("grab")
        return self._inner.grab()

    def retrieve(self):
        self.ops.append("retrieve")
        return self._inner.retrieve()

    def read(self):
        self.ops.append("read")
        return self._inner.read()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- #
# 1) VideoSource.__iter__ pre-start grab()-only skipping
# --------------------------------------------------------------------------- #
def test_video_source_iter_skips_pre_start_with_grab_without_retrieve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "grab_skip.avi", frames=12)
    real_open = vs_mod._open_capture
    spies: list[_SpyCapture] = []

    def spy_open(path: Path, decode_threads: int | None):
        spy = _SpyCapture(real_open(path, decode_threads))
        spies.append(spy)
        return spy

    monkeypatch.setattr(vs_mod, "_open_capture", spy_open)

    with open_video(video, DecodeOptions(start=5, end=8, seek=False)) as src:
        frames = list(src)
        assert [f.index for f in frames] == [5, 6, 7, 8]
        assert src.frames_scanned == 9
        assert not src.exhausted

    assert len(spies) == 1
    ops = spies[0].ops
    # 前 5 帧 (0..4) 仅 grab，不 retrieve / read；随后 4 帧 (5..8) 正常 read
    assert ops[:5] == ["grab"] * 5
    assert ops[5:] == ["read"] * 4
    assert "retrieve" not in ops


def test_video_source_iter_honors_cancel_during_pre_start_grab_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "grab_cancel.avi", frames=15)
    real_open = vs_mod._open_capture
    token = CancelToken()
    grab_count = 0

    class _CancellingCapture(_SpyCapture):
        def grab(self) -> bool:
            nonlocal grab_count
            grab_count += 1
            if grab_count == 3:
                token.cancel("stop_during_skip")
            return super().grab()

    monkeypatch.setattr(vs_mod, "_open_capture", lambda p, dt: _CancellingCapture(real_open(p, dt)))

    with open_video(video, DecodeOptions(start=10, end=14, seek=False), cancel=token) as src:
        with pytest.raises(Cancelled) as exc_info:
            list(src)
        assert exc_info.value.reason == "stop_during_skip"
        assert src.frames_scanned == 3


# --------------------------------------------------------------------------- #
# 2) annotate_video cached-landmark rendering & fallbacks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("draw_angles", [False, True])
def test_annotate_video_renders_from_cached_landmarks_without_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, draw_angles: bool
) -> None:
    video = _write_test_video(tmp_path / "cached.avi", frames=10)
    # 帧 4 故意标记 detected=False，验证跳过绘制
    detected_mask = [idx != 4 for idx in range(10)]
    pose_seq = _make_pose_sequence(video, list(range(10)), detected_mask=detected_mask)

    with open_video(video, DecodeOptions(start=3, end=6, seek=False)) as src:
        raw_frames = {f.index: f.bgr.copy() for f in src}

    monkeypatch.setattr(
        annotate_mod,
        "create_engine",
        lambda *_a, **_k: pytest.fail("cached landmarks 覆盖区间时不应构造 PoseEngine"),
    )

    captured = _CapturingWriter()
    engine = EngineSpec(
        pose_variant="full",
        running_mode="video",
        enable_hands=False,
        draw_joint_angles=draw_angles,
    )
    out_path, codec, count = annotate_video(
        video,
        tmp_path / "out.mp4",
        engine,
        decode=DecodeOptions(start=3, end=6, seek=False),
        open_writer=lambda p, *, fps, size: (captured, Path(p), "H264"),
        pose_sequence=pose_seq,
    )
    assert out_path == tmp_path / "out.mp4"
    assert codec == "H264"
    assert count == 4
    assert captured.released

    for pos, frame_idx in enumerate(range(3, 7)):
        expected = raw_frames[frame_idx].copy()
        if detected_mask[frame_idx]:
            draw_skeleton(expected, pose_seq.landmarks[frame_idx], draw_face=False)
            if draw_angles:
                draw_joint_angles(expected, pose_seq.landmarks[frame_idx])
            # 同时验证与 render_pose 输出逐像素一致
            ref_rendered, _ = render_pose(
                raw_frames[frame_idx],
                pose_seq.landmarks[frame_idx],
                [],
                draw_face=False,
                draw_joint_angles_overlay=draw_angles,
            )
            assert np.array_equal(expected, ref_rendered)
        assert np.array_equal(captured.frames[pos], expected)


def test_annotate_video_falls_back_to_engine_on_none_hands_or_uncovered_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "fallback.avi", frames=8)
    created_engines: list[EngineSpec] = []
    inferred_timestamps: list[int] = []

    class _FakeEngine:
        def __init__(self, spec: EngineSpec) -> None:
            self.spec = spec
            self.closed = False

        def annotate(self, frame_bgr: np.ndarray, *, timestamp_ms: int | None = None):
            inferred_timestamps.append(int(timestamp_ms or 0))
            out = frame_bgr.copy()
            out[0, 0] = (1, 2, 3)
            return out, []

        def close(self) -> None:
            self.closed = True

    def fake_create_engine(spec: EngineSpec, **_k):
        created_engines.append(spec)
        return _FakeEngine(spec)

    monkeypatch.setattr(annotate_mod, "create_engine", fake_create_engine)

    # 1) pose_sequence=None -> 回退 PoseEngine
    w1 = _CapturingWriter()
    _, _, n1 = annotate_video(
        video,
        tmp_path / "f1.mp4",
        EngineSpec(enable_hands=False),
        decode=DecodeOptions(start=2, end=4),
        open_writer=lambda p, **_k: (w1, Path(p), "H264"),
    )
    assert n1 == 3 and len(created_engines) == 1 and len(inferred_timestamps) == 3

    # 2) enable_hands=True -> 即使给了完整 PoseSequence 也回退 PoseEngine
    created_engines.clear()
    inferred_timestamps.clear()
    full_seq = _make_pose_sequence(video, list(range(8)))
    w2 = _CapturingWriter()
    _, _, n2 = annotate_video(
        video,
        tmp_path / "f2.mp4",
        EngineSpec(enable_hands=True),
        decode=DecodeOptions(start=2, end=4),
        open_writer=lambda p, **_k: (w2, Path(p), "H264"),
        pose_sequence=full_seq,
    )
    assert n2 == 3 and len(created_engines) == 1 and len(inferred_timestamps) == 3

    # 3) 部分覆盖（仅覆盖帧 2..3，缺失帧 4）-> 仅缺失帧触发 PoseEngine 回退
    created_engines.clear()
    inferred_timestamps.clear()
    partial_seq = _make_pose_sequence(video, [2, 3])
    w3 = _CapturingWriter()
    _, _, n3 = annotate_video(
        video,
        tmp_path / "f3.mp4",
        EngineSpec(enable_hands=False),
        decode=DecodeOptions(start=2, end=4),
        open_writer=lambda p, **_k: (w3, Path(p), "H264"),
        pose_sequence=partial_seq,
    )
    assert n3 == 3 and len(created_engines) == 1 and len(inferred_timestamps) == 1
    assert tuple(w3.frames[2][0, 0]) == (1, 2, 3)


# --------------------------------------------------------------------------- #
# 3) preview service backwards compatibility + H.264 output
# --------------------------------------------------------------------------- #
def test_preview_service_backwards_compatible_and_forwards_pose_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "svc.avi", frames=10)
    pose_seq = _make_pose_sequence(video, list(range(10)))

    monkeypatch.setattr(
        annotate_mod,
        "create_engine",
        lambda *_a, **_k: pytest.fail("传入 pose_sequence 时不应构造 PoseEngine"),
    )

    out_mp4 = tmp_path / "cached.preview.mp4"
    actual_path, codec = write_pose_preview(
        video,
        out_path=out_mp4,
        start_frame=2,
        end_frame=6,
        pose_variant="full",
        pose_sequence=pose_seq,
    )
    assert actual_path == out_mp4
    assert actual_path.is_file() and actual_path.stat().st_size > 0
    assert codec in {"avc1", "H264"}
    with open_video(actual_path) as check_src:
        assert len(list(check_src)) == 5

    # 不传 pose_sequence 时保持原有签名与回退行为
    engine_calls = 0

    class _StubEngine:
        def annotate(self, frame_bgr: np.ndarray, *, timestamp_ms: int | None = None):
            return frame_bgr.copy(), []

        def close(self) -> None:
            pass

    def count_engine(*_a, **_k):
        nonlocal engine_calls
        engine_calls += 1
        return _StubEngine()

    monkeypatch.setattr(annotate_mod, "create_engine", count_engine)
    out_legacy = tmp_path / "legacy.preview.mp4"
    legacy_path = export_match_preview(
        video,
        out_path=out_legacy,
        start_frame=1,
        end_frame=3,
        pose_variant="full",
    )
    assert legacy_path.is_file() and engine_calls == 1


# --------------------------------------------------------------------------- #
# 4) compare_video & template creation: zero PoseEngine calls during preview export
# --------------------------------------------------------------------------- #
def _fake_engine_factory(counter: list[str], stage_tag: str):
    class _FakePoseEngine:
        def __init__(self) -> None:
            self._idx = 0

        def infer(self, _frame_bgr: np.ndarray, *, timestamp_ms: int | None = None):
            lm = _make_sample_landmarks(self._idx)
            self._idx += 1
            return as_landmark_objects(lm), []

        def close(self) -> None:
            pass

    def _create(*_a, **_k):
        counter.append(stage_tag)
        return _FakePoseEngine()

    return _create


def test_compare_video_with_preview_instantiates_engine_only_during_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "student.avi", frames=24)
    # 先用确定性关键点生成合法 pose33_v3 模板
    tpl_path = tmp_path / "tpl.npz"
    pose_seq = _make_pose_sequence(video, list(range(24)))
    feats, mask = pose_seq.features_with_mask(normalize_pose_xy_v3, tuple(POSE33_V3.shape))
    meta = {
        "feature_layout": POSE33_V3.name,
        "normalizer_version": "v3",
        "pose_variant": "full",
        "running_mode": "video",
        "fps": 30.0,
    }
    np.savez_compressed(
        tpl_path,
        features=feats[4:16],
        valid_mask=mask[4:16],
        meta=np.array(meta, dtype=object),
    )

    extract_engine_calls: list[str] = []
    monkeypatch.setattr(
        pose_extract,
        "create_engine",
        _fake_engine_factory(extract_engine_calls, "extract"),
    )
    monkeypatch.setattr(
        annotate_mod,
        "create_engine",
        lambda *_a, **_k: pytest.fail("compare_video 预览导出阶段不应构造 PoseEngine"),
    )

    preview_out = tmp_path / "match.preview.mp4"
    result = compare_video(
        tpl_path,
        video,
        pose_variant="full",
        preview_out=preview_out,
    )
    assert result.available
    assert result.preview_path == preview_out
    assert preview_out.is_file() and preview_out.stat().st_size > 0
    assert extract_engine_calls == ["extract"]


def test_template_creation_and_pair_preview_export_zero_engine_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front_video = _write_test_video(tmp_path / "front.avi", frames=24)
    side_video = _write_test_video(tmp_path / "side.avi", frames=24)

    extract_calls: list[str] = []
    monkeypatch.setattr(
        pose_extract,
        "create_engine",
        _fake_engine_factory(extract_calls, "extract"),
    )
    monkeypatch.setattr(
        annotate_mod,
        "create_engine",
        lambda *_a, **_k: pytest.fail("模板预览导出阶段不应构造 PoseEngine"),
    )

    # 1) 单路模板建库 + 预览
    single_out = tmp_path / "single.npz"
    saved = create_template_from_video(
        front_video,
        pose_variant="full",
        start=4,
        end=19,
        out_path=single_out,
        preview=True,
        auto_crop=False,
    )
    assert saved == single_out
    assert (tmp_path / "single.preview.mp4").is_file()
    assert len(extract_calls) == 1

    # 2) 双路模板建库 + 预览（顺序模式确保同进程内可统计 create_engine）
    extract_calls.clear()
    pair_dir = tmp_path / "pair_tpls"
    results = create_template_pair(
        {"front": front_video, "side": side_video},
        action_name="直拳",
        frame_ranges={"front": (3, 18), "side": (5, 20)},
        out_dir=pair_dir,
        pose_variant="full",
        preview=True,
        parallel=False,
    )
    assert len(results) == 2
    assert all(r.preview_path is not None and r.preview_path.is_file() for r in results)
    assert len(extract_calls) == 2
