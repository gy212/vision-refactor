from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.pose.extract import FORMAL, ExtractionProfile
from core.pose.sequence import PoseSequence, SourceMeta
from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY
from core.services import (
    TemplateAutoCropReviewRequired,
    analyze_template_auto_crop,
    create_template_from_video,
)
from core.services import templates as services_templates


def _pose_sequence_from_energy(
    energy: np.ndarray,
    *,
    video: Path | str,
    engine: object,
    profile: ExtractionProfile,
    fps: float = 30.0,
) -> PoseSequence:
    """构造归一化与 ``masked_motion_energy`` 后精确复现 ``energy`` 的有效 ``PoseSequence``。"""
    e = np.asarray(energy, dtype=np.float64).reshape(-1)
    n_frames = int(e.size + 1)
    step = e * 0.3 * np.sqrt(44.0 / 36.0)
    offsets = np.zeros(n_frames, dtype=np.float64)
    for t in range(1, n_frames):
        direction = -1.0 if offsets[t - 1] > 0.0 else 1.0
        offsets[t] = offsets[t - 1] + direction * step[t - 1]
    lm = np.zeros((n_frames, 33, 4), dtype=np.float64)
    lm[:, 11, :2], lm[:, 12, :2] = (0.4, 0.3), (0.6, 0.3)
    lm[:, 23, :2], lm[:, 24, :2] = (0.4, 0.6), (0.6, 0.6)
    non_anchor = (*range(13, 23), *range(25, 33))
    lm[:, non_anchor, 0] = 0.5 + offsets[:, None]
    lm[:, non_anchor, 1] = 0.6 + offsets[:, None]
    lm[:, 11:, 3] = 0.95
    ok = np.ones(n_frames, dtype=bool)
    idx = np.arange(n_frames, dtype=np.int64)
    t_ms = np.rint(idx * (1000.0 / float(fps))).astype(np.int64)
    wh = np.tile(np.array([640, 480], dtype=np.int64), (n_frames, 1))
    meta = SourceMeta(
        video=str(video),
        fps=float(fps),
        fps_reported=float(fps),
        frame_count=n_frames,
        width=640,
        height=480,
        engine=engine,
        profile=profile.name,
        tracking="sequential",
        validity_policy=MEDIAPIPE_VALIDITY_POLICY,
        valid_conf_thr=DEFAULT_VALID_CONF_THR,
        frames_scanned=n_frames,
        stride=1,
        inference_size=(640, 480),
    )
    return PoseSequence(lm, ok, ok.copy(), idx, t_ms, wh, meta)


def _patch_extract_pose_sequence(
    monkeypatch: pytest.MonkeyPatch, energy: np.ndarray, *, fps: float = 30.0
) -> None:
    def fake_extract(
        video,
        engine,
        profile=FORMAL,
        *,
        workers=1,
        decode_threads=None,
        cancel=None,
        progress=None,
        engine_factory=None,
        on_frame=None,
    ):
        del decode_threads, cancel, progress, engine_factory, on_frame
        assert workers == 1
        assert engine.running_mode == "video"
        return _pose_sequence_from_energy(
            energy, video=video, engine=engine, profile=profile, fps=fps
        )

    monkeypatch.setattr(services_templates, "extract_pose_sequence", fake_extract)


def _multi_activity_energy(*, seconds: int = 120, fps: int = 30) -> np.ndarray:
    energy = np.full(seconds * fps - 1, 0.002, dtype=np.float32)
    for start_s in range(5, seconds - 5, 6):
        start = start_s * fps
        energy[start : start + int(1.5 * fps)] = 0.2
    return energy


def test_long_multi_activity_video_requires_manual_review() -> None:
    analysis = analyze_template_auto_crop(
        _multi_activity_energy(),
        fps=30.0,
    )

    assert analysis.requires_review is True
    assert analysis.duration_s == pytest.approx(120.0)
    assert analysis.selected_duration_s < 5.0
    assert len(analysis.activity_groups) > 1


def test_short_single_action_keeps_existing_auto_crop_behavior() -> None:
    fps = 30
    energy = np.full(12 * fps - 1, 0.002, dtype=np.float32)
    energy[4 * fps : 6 * fps] = 0.2

    analysis = analyze_template_auto_crop(energy, fps=float(fps))

    assert analysis.requires_review is False
    assert analysis.start_frame < 4 * fps
    assert analysis.end_frame > 6 * fps - 1


def test_under_30_seconds_is_not_blocked_even_with_multiple_groups() -> None:
    fps = 30
    energy = np.full(20 * fps - 1, 0.002, dtype=np.float32)
    energy[2 * fps : 3 * fps] = 0.2
    energy[10 * fps : 11 * fps] = 0.2

    analysis = analyze_template_auto_crop(energy, fps=float(fps))

    assert len(analysis.activity_groups) == 2
    assert analysis.selected_duration_s < 5.0
    assert analysis.requires_review is False


def test_create_template_rejects_suspicious_long_auto_crop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    energy = _multi_activity_energy()
    out_path = tmp_path / "unexpected.npz"
    _patch_extract_pose_sequence(monkeypatch, energy)

    with pytest.raises(TemplateAutoCropReviewRequired) as exc_info:
        create_template_from_video("long.mp4", out_path=out_path)

    assert "startFrame/endFrame" in str(exc_info.value)
    assert not out_path.exists()


def test_explicit_range_overrides_review_and_records_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    energy = _multi_activity_energy()
    out_path = tmp_path / "manual.npz"
    _patch_extract_pose_sequence(monkeypatch, energy)

    result = create_template_from_video(
        "long.mp4",
        start=90,
        end=300,
        out_path=out_path,
    )

    with np.load(result, allow_pickle=True) as data:
        meta = dict(data["meta"].item())
        assert data["features"].shape == (211, 22, 2)
    assert meta["crop_selection"] == "manual"
    assert meta["auto_review_required"] is True
    assert meta["selected_retained_ratio"] == pytest.approx(211 / (energy.size + 1))


def test_create_template_no_auto_crop_keeps_full_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    energy = np.full(40 * 30 - 1, 0.002, dtype=np.float32)
    energy[100:140] = 0.2
    energy[700:740] = 0.2
    _patch_extract_pose_sequence(monkeypatch, energy)

    out_path = create_template_from_video(
        "long.mp4", auto_crop=False, out_path=tmp_path / "full.npz"
    )
    with np.load(out_path, allow_pickle=True) as d:
        meta = dict(d["meta"].item())
        assert d["features"].shape[0] == energy.size + 1
        assert meta["crop_selection"] == "full"
