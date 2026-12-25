# -*- coding: utf-8 -*-
"""向量化姿态后处理与渲染开关的单元测试：覆盖视角分数批量核、HOLD_LAST_INVALID、
PreviewLandmarkSmoother、body_core_v1 批量归一化与提取、render_pose 开关与 angle_deg 临界判定。"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.live.stages as stages_mod
import core.pose.annotate as annotate_mod
import core.pose.backends.body_core as body_core_mod
import core.pose.render as render_mod
from core.evaluation import FeedbackConfig, series_from_raw
from core.evaluation.practice import evaluate_series
from core.evaluation.rules.spec import RuleContext
from core.evaluation.rules.stance_rules import measure_stance_knee
from core.foundation.geometry import angle_deg
from core.live.stages import FramePacket, LabelsStage, StageContext
from core.media import PRIMARY, SECONDARY
from core.pose import (
    BODY_CORE_V1,
    L_ANKLE,
    L_ELBOW,
    L_FOOT_INDEX,
    L_HEEL,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    MOUTH_L,
    MOUTH_R,
    NOSE,
    R_ANKLE,
    R_ELBOW,
    R_FOOT_INDEX,
    R_HEEL,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    Coords,
    EngineSpec,
    GapPolicy,
    PoseSequence,
    PreviewLandmarkSmoother,
    SmoothedLandmark,
    SourceMeta,
    annotate_video,
    normalize_pose_body_core_v1,
    normalize_pose_body_core_v1_batch,
    pose_view_score,
    pose_view_score_batch,
    render_pose,
)
from core.pose.backends import extract_body_core_features
from core.pose.engine import PipelineConfig, PoseEngine
from core.pose.sequence import SegmentWarmup


def _make_meta(n: int, *, valid_conf_thr: float = 0.5) -> SourceMeta:
    return SourceMeta(
        video=None,
        fps=30.0,
        fps_reported=30.0,
        frame_count=n,
        width=640,
        height=480,
        engine=None,
        profile="test",
        tracking="sequential",
        validity_policy="visibility_thr",
        valid_conf_thr=valid_conf_thr,
    )


def _make_landmarks(n: int, *, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lm = np.zeros((n, 33, 4), dtype=np.float64)
    lm[:, :, 0] = 0.5 + 0.08 * rng.standard_normal((n, 33))
    lm[:, :, 1] = 0.5 + 0.08 * rng.standard_normal((n, 33))
    lm[:, 11, :2] = [0.42, 0.30]
    lm[:, 12, :2] = [0.58, 0.30]
    lm[:, 23, :2] = [0.44, 0.62]
    lm[:, 24, :2] = [0.56, 0.62]
    lm[:, :, 3] = rng.uniform(0.6, 1.0, size=(n, 33))
    return lm


# --------------------------------------------------------------------------- #
# 1) pose_view_score_batch & PoseSequence._view_scores
# --------------------------------------------------------------------------- #
def test_pose_view_score_batch_matches_scalar_including_edge_cases() -> None:
    lm = _make_landmarks(12, seed=11)
    detected = np.ones((12,), dtype=bool)
    detected[0] = False  # undetected leading frame
    lm[2, 11, 0] = np.nan  # NaN xy
    lm[3, [11, 12, 23, 24], :2] = 0.5  # zero torso
    lm[4, 24, 3] = 0.1  # low anchor visibility
    lm[5, 11, 3] = np.nan  # NaN visibility
    lm[6, [11, 12, 23, 24], 3] = 0.0  # zero visibility (valid_conf_thr=None)
    detected[9] = False  # undetected middle frame

    for thr in (None, 0.5):
        scores, valid = pose_view_score_batch(lm, detected, valid_conf_thr=thr)
        assert scores.dtype == np.float32
        assert valid.dtype == bool
        for t in range(len(lm)):
            ref = pose_view_score(lm[t], valid_conf_thr=thr) if detected[t] else None
            if ref is None:
                assert not valid[t]
                assert np.isnan(scores[t])
            else:
                assert valid[t]
                assert float(scores[t]) == pytest.approx(float(np.float32(ref)), abs=1e-6)


def test_pose_view_score_batch_empty_and_all_undetected() -> None:
    empty_s, empty_v = pose_view_score_batch(np.zeros((0, 33, 4), dtype=np.float64))
    assert empty_s.shape == (0,) and empty_v.shape == (0,)

    lm = _make_landmarks(4)
    s, v = pose_view_score_batch(lm, np.zeros((4,), dtype=bool))
    assert not v.any() and np.isnan(s).all()


def test_pose_sequence_view_scores_segmented_resets_and_stops_at_undecoded() -> None:
    n = 10
    lm = _make_landmarks(n, seed=21)
    detected = np.array([False, True, True, False, True, False, True, True, True, True])
    decoded = np.array([True, True, True, True, False, True, True, True, False, True])
    segs = (
        SegmentWarmup(0, 4, np.zeros((0, 33, 4)), np.zeros((0,), dtype=bool)),
        SegmentWarmup(5, 9, np.zeros((0, 33, 4)), np.zeros((0,), dtype=bool)),
    )
    seq = PoseSequence(
        landmarks=lm,
        detected=detected,
        decoded=decoded,
        frame_index=np.arange(n, dtype=int),
        t_ms=np.arange(n, dtype=int) * 33,
        source_wh=np.tile(np.array([[640, 480]], dtype=int), (n, 1)),
        meta=_make_meta(n),
        segments=segs,
    )

    got = seq.view_scores(GapPolicy.HOLD_LAST, require_valid_anchors=True)
    assert got[0] == 0.0  # leading gap in segment 0
    assert got[3] == got[2]  # hold last within segment 0
    assert got[4] == 0.0  # undecoded early stop in segment 0
    assert got[5] == 0.0  # segment 1 resets last_seg to 0
    assert got[6] > 0.0 and got[7] > 0.0
    assert got[8] == 0.0 and got[9] == 0.0  # undecoded at 8 stops segment 1


# --------------------------------------------------------------------------- #
# 2) HOLD_LAST_INVALID vectorized gap filling
# --------------------------------------------------------------------------- #
def test_pose_sequence_raw_hold_last_invalid_gaps_and_visibility_zeroing() -> None:
    n = 7
    lm = _make_landmarks(n, seed=31)
    detected = np.array([False, False, True, False, False, True, False])
    lm[~detected] = 0.0
    seq = PoseSequence(
        landmarks=lm,
        detected=detected,
        decoded=np.ones((n,), dtype=bool),
        frame_index=np.arange(n, dtype=int),
        t_ms=np.arange(n, dtype=int) * 33,
        source_wh=np.tile(np.array([[640, 480]], dtype=int), (n, 1)),
        meta=_make_meta(n),
    )

    out = seq.raw(GapPolicy.HOLD_LAST_INVALID, Coords.NORMALIZED)
    assert out.dtype == np.float32
    assert np.all(out[:2] == 0.0)  # leading gap stays zero
    for t in (3, 4):
        assert np.array_equal(out[t, :, :3], out[2, :, :3])
        assert np.all(out[t, :, 3] == 0.0)
    assert np.array_equal(out[6, :, :3], out[5, :, :3])
    assert np.all(out[6, :, 3] == 0.0)
    assert np.all(out[2, :, 3] > 0.5) and np.all(out[5, :, 3] > 0.5)


# --------------------------------------------------------------------------- #
# 3) normalize_pose_body_core_v1_batch & extract_body_core_features batch parity
# --------------------------------------------------------------------------- #
def test_normalize_body_core_batch_and_extract_match_per_frame_reference(monkeypatch) -> None:
    lm = _make_landmarks(10, seed=41)
    mask = np.ones((10, 33), dtype=bool)
    mask[0, BODY_CORE_V1.source_indices[0]] = False  # leading invalid frame
    mask[4, BODY_CORE_V1.source_indices[5]] = False  # middle invalid frame
    lm[7, 11, 0] = np.nan  # NaN anchor

    core_idx = np.asarray(BODY_CORE_V1.source_indices, dtype=int)
    detected = np.all(mask[:, core_idx], axis=1)
    batch_feats, batch_ok = normalize_pose_body_core_v1_batch(
        lm,
        detected=detected,
        valid_mask=mask,
    )

    zero = np.zeros(BODY_CORE_V1.shape, dtype=np.float32)
    ref_list: list[np.ndarray] = []
    ref_ok = np.zeros((len(lm),), dtype=bool)
    for t in range(len(lm)):
        f = normalize_pose_body_core_v1(lm[t], valid_mask=mask[t]) if bool(detected[t]) else None
        if f is None:
            f = ref_list[-1].copy() if ref_list else zero.copy()
        else:
            ref_ok[t] = True
            assert np.array_equal(batch_feats[t], f)
        ref_list.append(f)
    ref_feats = np.stack(ref_list, axis=0).astype(np.float32)

    assert np.array_equal(batch_ok, ref_ok)

    monkeypatch.setattr(
        body_core_mod,
        "extract_pose_raw",
        lambda *_a, **_kw: (lm, {"fps": 30.0, "valid_mask": mask}),
    )
    got_feats, got_fps, got_meta = extract_body_core_features(
        Path("synthetic.mp4"),
        backend="mediapipe",
    )
    assert got_fps == 30.0
    assert got_meta["backend"] == "mediapipe"
    assert np.array_equal(got_feats, ref_feats)
    assert np.all(got_feats[0] == 0.0)


# --------------------------------------------------------------------------- #
# 4) Vectorized PreviewLandmarkSmoother parity
# --------------------------------------------------------------------------- #
def _scalar_one_euro_ref(
    frames: list[list[SimpleNamespace] | None],
    timestamps: list[float | None],
    *,
    min_cutoff: float = 1.0,
    beta: float = 2.0,
    d_cutoff: float = 1.0,
    vis_thr: float = 0.3,
    num_points: int = 33,
):
    def alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    x_hat = [[0.0, 0.0, 0.0] for _ in range(num_points)]
    dx_hat = [[0.0, 0.0, 0.0] for _ in range(num_points)]
    init = [False] * num_points
    prev_ms: float | None = None
    outputs = []

    for lms, ts in zip(frames, timestamps):
        if lms is None:
            x_hat = [[0.0, 0.0, 0.0] for _ in range(num_points)]
            dx_hat = [[0.0, 0.0, 0.0] for _ in range(num_points)]
            init = [False] * num_points
            prev_ms = None
            outputs.append(None)
            continue
        dt = (
            1.0 / 30.0
            if (prev_ms is None or ts is None)
            else max(1e-3, (float(ts) - prev_ms) / 1000.0)
        )
        prev_ms = float(ts) if ts is not None else None
        out = []
        for i, lm in enumerate(lms):
            vis = float(getattr(lm, "visibility", 1.0))
            if i < num_points and vis >= vis_thr:
                vals = (float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0)))
                if not init[i]:
                    x_hat[i] = list(vals)
                    dx_hat[i] = [0.0, 0.0, 0.0]
                    init[i] = True
                else:
                    a_d = alpha(d_cutoff, dt)
                    for c in range(3):
                        dx = (vals[c] - x_hat[i][c]) / dt
                        dxh = a_d * dx + (1.0 - a_d) * dx_hat[i][c]
                        cutoff = min_cutoff + beta * abs(dxh)
                        a = alpha(cutoff, dt)
                        xh = a * vals[c] + (1.0 - a) * x_hat[i][c]
                        x_hat[i][c] = xh
                        dx_hat[i][c] = dxh
                out.append(SmoothedLandmark(x_hat[i][0], x_hat[i][1], x_hat[i][2], vis))
            else:
                if i < num_points:
                    x_hat[i] = [0.0, 0.0, 0.0]
                    dx_hat[i] = [0.0, 0.0, 0.0]
                    init[i] = False
                out.append(lm)
        outputs.append(out)
    return outputs


def test_vectorized_smoother_matches_scalar_reference_bit_for_bit() -> None:
    rng = np.random.default_rng(123)
    frames: list[list[SimpleNamespace] | None] = []
    timestamps: list[float | None] = []
    for t in range(15):
        if t == 7:
            frames.append(None)
            timestamps.append(t * 33.0)
            continue
        lms = [
            SimpleNamespace(
                x=float(rng.uniform(0.1, 0.9)),
                y=float(rng.uniform(0.1, 0.9)),
                z=float(rng.uniform(-0.2, 0.2)),
                visibility=0.1 if (t in (3, 4) and i in (0, 5, 12)) else 0.95,
            )
            for i in range(35)  # extra points > num_points=33
        ]
        frames.append(lms)
        # include duplicate/non-monotonic timestamp at t=11
        timestamps.append(300.0 if t in (10, 11) else t * 33.0)

    sm = PreviewLandmarkSmoother()
    got = [sm.feed(f, timestamp_ms=ts) for f, ts in zip(frames, timestamps)]
    ref = _scalar_one_euro_ref(frames, timestamps)

    for g, r in zip(got, ref):
        if r is None:
            assert g is None
            continue
        assert g is not None and len(g) == len(r)
        for gp, rp in zip(g, r):
            if isinstance(rp, SmoothedLandmark):
                assert isinstance(gp, SmoothedLandmark)
                assert gp.x == pytest.approx(rp.x, abs=1e-12)
                assert gp.y == pytest.approx(rp.y, abs=1e-12)
                assert gp.z == pytest.approx(rp.z, abs=1e-12)
                assert gp.visibility == rp.visibility
            else:
                assert gp is rp


# --------------------------------------------------------------------------- #
# 5) render_pose flags, PoseEngine forwarding, LabelsStage & annotate_video
# --------------------------------------------------------------------------- #
def test_render_pose_in_place_and_classify_actions_flags(monkeypatch) -> None:
    called = {"classify": 0, "v_sign": 0}

    def fake_classify(*_args, **_kwargs):
        called["classify"] += 1
        return ["HANDS_UP"]

    def fake_v_sign(*_args, **_kwargs):
        called["v_sign"] += 1
        return True

    def fake_draw_skeleton(out_bgr, _landmarks, *, draw_face):
        out_bgr[0, 0] = (1, 2, 3)

    monkeypatch.setattr(render_mod, "classify_pose_actions", fake_classify)
    monkeypatch.setattr(render_mod, "is_v_sign", fake_v_sign)
    monkeypatch.setattr(render_mod, "draw_skeleton", fake_draw_skeleton)
    monkeypatch.setattr(render_mod, "draw_hands", lambda *_a, **_kw: None)

    frame_copy = np.zeros((16, 16, 3), dtype=np.uint8)
    out1, acts1 = render_pose(frame_copy, None, [object()])
    assert out1 is not frame_copy
    assert int(frame_copy[0, 0, 0]) == 0
    assert acts1 == ["V_SIGN", "HANDS_UP"]
    assert called == {"classify": 1, "v_sign": 1}

    frame_ip = np.zeros((16, 16, 3), dtype=np.uint8)
    out2, acts2 = render_pose(frame_ip, None, [object()], in_place=True, classify_actions=False)
    assert out2 is frame_ip
    assert tuple(frame_ip[0, 0]) == (1, 2, 3)
    assert acts2 == []
    assert called == {"classify": 1, "v_sign": 1}


def test_pose_engine_draw_and_annotate_forward_render_flags(monkeypatch) -> None:
    seen: list[tuple[bool, bool]] = []

    def fake_render_pose(frame_bgr, _pose, _hands, **kwargs):
        seen.append((bool(kwargs["in_place"]), bool(kwargs["classify_actions"])))
        return frame_bgr, []

    monkeypatch.setattr("core.pose.engine.render_pose", fake_render_pose)

    eng = PoseEngine.__new__(PoseEngine)
    eng.cfg = PipelineConfig()
    eng._frame_index = 0
    monkeypatch.setattr(eng, "infer", lambda _f, *, timestamp_ms=None: (None, []))

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    eng.draw(frame, None, [], in_place=True, classify_actions=False)
    eng.annotate(frame, timestamp_ms=0, in_place=True, classify_actions=False)
    assert seen == [(True, False), (True, False)]


def test_labels_stage_in_place_only_for_files_and_classifies_primary_only(monkeypatch) -> None:
    calls: list[tuple[str, bool, bool]] = []

    def fake_render(frame, _drawn, _hands, **kwargs):
        calls.append(
            (str(frame[0, 0, 0]), bool(kwargs["in_place"]), bool(kwargs["classify_actions"]))
        )
        return frame, ["HANDS_UP"] if kwargs["classify_actions"] else []

    monkeypatch.setattr(stages_mod, "render_pose", fake_render)

    for is_file in (False, True):
        calls.clear()
        cfg = SimpleNamespace(
            roles=(PRIMARY, SECONDARY),
            is_file=is_file,
            pose_variant="lite",
        )
        ctx = StageContext(config=cfg, controls=None, emit=lambda *_a: None)  # type: ignore[arg-type]
        stage = LabelsStage()
        stage.open(ctx)
        packet = FramePacket(
            index=0,
            timestamp_ms=0,
            frames={
                PRIMARY: np.full((4, 4, 3), 1, dtype=np.uint8),
                SECONDARY: np.full((4, 4, 3), 2, dtype=np.uint8),
            },
        )
        stage.process(packet, ctx)
        assert calls == [("1", is_file, True), ("2", is_file, False)]
        assert packet.actions[PRIMARY] == ["HANDS_UP"]
        assert packet.actions[SECONDARY] == []


def test_annotate_video_passes_in_place_and_no_classify(tmp_path, monkeypatch) -> None:
    seen_flags: list[tuple[bool, bool]] = []

    class _SpyEngine:
        def annotate(
            self,
            frame: np.ndarray,
            *,
            timestamp_ms: int | None = None,
            in_place: bool = False,
            classify_actions: bool = True,
        ):
            seen_flags.append((in_place, classify_actions))
            return frame, []

        def close(self) -> None:
            return None

    class _DummySource:
        meta = SimpleNamespace(fps=30.0, width=16, height=16, frame_count=2)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def __iter__(self):
            for i in range(2):
                yield SimpleNamespace(bgr=np.zeros((16, 16, 3), dtype=np.uint8), t_ms=i * 33)

    class _DummyWriter:
        def write(self, _frame):
            return None

        def release(self):
            return None

    monkeypatch.setattr(annotate_mod, "open_video", lambda *_a, **_kw: _DummySource())
    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _SpyEngine())

    out_path, codec, count = annotate_video(
        tmp_path / "in.mp4",
        tmp_path / "out.mp4",
        EngineSpec(pose_variant="lite"),
        open_writer=lambda p, **_kw: (_DummyWriter(), p, "avc1"),
    )
    assert out_path == tmp_path / "out.mp4" and codec == "avc1" and count == 2
    assert seen_flags == [(True, False), (True, False)]


# --------------------------------------------------------------------------- #
# 6) angle_deg float32 precision & shared knee-angle boundary parity
# --------------------------------------------------------------------------- #
def _make_knee_boundary_sequence(ankle_x: float, n_frames: int = 24) -> np.ndarray:
    arr = np.zeros((n_frames, 33, 4), dtype=np.float32)
    coords = {
        NOSE: (0.50, 0.10),
        MOUTH_L: (0.48, 0.13),
        MOUTH_R: (0.52, 0.13),
        L_SHOULDER: (0.42, 0.28),
        R_SHOULDER: (0.58, 0.28),
        L_ELBOW: (0.40, 0.42),
        R_ELBOW: (0.60, 0.42),
        L_WRIST: (0.44, 0.12),
        R_WRIST: (0.56, 0.12),
        L_HIP: (0.50, 0.55),
        L_KNEE: (0.50, 0.73),
        L_ANKLE: (ankle_x, 0.93),
        R_HIP: (0.55, 0.55),
        R_KNEE: (0.58, 0.73),
        R_ANKLE: (0.55, 0.93),
        L_HEEL: (0.49, 0.95),
        R_HEEL: (0.56, 0.95),
        L_FOOT_INDEX: (0.52, 0.96),
        R_FOOT_INDEX: (0.53, 0.96),
    }
    for idx, (x, y) in coords.items():
        arr[:, idx, 0] = x
        arr[:, idx, 1] = y
        arr[:, idx, 3] = 0.95
    return arr


@pytest.mark.parametrize(
    ("ankle_x", "expected_deg", "expected_bad_frames", "expected_status"),
    [
        (0.50345, 179.011662, 24, "candidate"),
        (0.503491, 179.000049, 24, "candidate"),
        (0.50355, 178.983167, 0, "not_observed"),
    ],
)
def test_angle_deg_preserves_float32_knee_boundary_verdicts(
    ankle_x: float,
    expected_deg: float,
    expected_bad_frames: int,
    expected_status: str,
) -> None:
    hip = np.array([0.5, 0.55], dtype=np.float32)
    knee = np.array([0.5, 0.73], dtype=np.float32)
    ankle = np.array([ankle_x, 0.93], dtype=np.float32)
    got_deg = angle_deg(hip, knee, ankle)
    assert got_deg == pytest.approx(expected_deg, abs=1e-5)

    cfg = FeedbackConfig()
    assert cfg.stance_knee_max == 179.0
    assert (got_deg > cfg.stance_knee_max) is (expected_bad_frames > 0)

    seq = _make_knee_boundary_sequence(ankle_x, n_frames=24)
    meta = {"width": 100, "height": 100, "fps": 30.0, "start_frame": 0}
    series = series_from_raw(seq, meta)
    mask = series["valid_mask"]
    for action in ("stance", "front_straight", "front_hook"):
        bad, valid, _details = measure_stance_knee(
            seq,
            mask,
            RuleContext(view="side", action=action, stance="left", params=cfg),
        )
        assert int(np.count_nonzero(valid)) == 24
        assert int(np.count_nonzero(bad & valid)) == expected_bad_frames

        res = evaluate_series(action, "left", {"front": series, "side": series}, cfg)
        by_phase = {c["phase"]: c["status"] for c in res["checks"] if c["code"] == "stance_knee"}
        assert by_phase["start"] == expected_status
        assert by_phase["end"] == expected_status


def test_angle_deg_zero_vector_and_nan() -> None:
    assert angle_deg(np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 90.0
    assert math.isnan(
        angle_deg(np.array([np.nan, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    )
