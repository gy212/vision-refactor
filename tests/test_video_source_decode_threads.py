# -*- coding: utf-8 -*-
"""L1 VideoSource 每视频文件解码线程控制、重开透传、后端拒绝回退与零全局污染单测（Issue #94）。"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.evaluation import compare_dual_streams, compare_dual_templates
from core.media import DecodeOptions, VideoOpenError, open_video, probe_video
from core.media import video_source as vs_mod
from core.pose import (
    FORMAL,
    extract_pose_pair,
    extract_pose_raw_series,
    extract_pose_sequence,
    formal_engine,
    pose_cache,
)
from core.pose import extract as extract_mod
from core.services import create_template_pair

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"
FRONT_TPL = FIX_DIR / "front_template.npz"
SIDE_TPL = FIX_DIR / "side_template.npz"


def _write_test_video(path: Path, *, fourcc: str = "MJPG", frames: int = 8) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 30.0, (64, 48))
    assert writer.isOpened()
    try:
        for i in range(frames):
            frame = np.full((48, 64, 3), (i * 29) % 256, dtype=np.uint8)
            frame[4:12, 4:12, 1] = (i * 17 + 40) % 256
            writer.write(frame)
    finally:
        writer.release()
    return path


def _decode_all(
    path: Path, options: DecodeOptions
) -> list[tuple[int, int, tuple[int, int], bytes]]:
    with open_video(path, options) as src:
        return [(f.index, f.t_ms, f.source_size, f.bgr.tobytes()) for f in src]


@pytest.mark.parametrize(("ext", "fourcc"), [("avi", "MJPG"), ("mp4", "mp4v")])
def test_decode_threads_matches_default_frames_and_leaves_global_cv2_threads_untouched(
    tmp_path: Path, ext: str, fourcc: str
) -> None:
    video = _write_test_video(tmp_path / f"sample.{ext}", fourcc=fourcc, frames=8)
    global_before = cv2.getNumThreads()
    baseline = _decode_all(video, DecodeOptions())

    for threads in (1, 2):
        got = _decode_all(video, DecodeOptions(decode_threads=threads))
        assert got == baseline
        assert cv2.getNumThreads() == global_before

    meta = probe_video(video)
    assert meta.frame_count == 8
    assert cv2.getNumThreads() == global_before


def test_decode_threads_applied_on_first_open_and_both_reopen_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "reopen.avi", fourcc="MJPG", frames=8)
    expected = _decode_all(video, DecodeOptions())
    real_cap = vs_mod.cv2.VideoCapture
    open_calls: list[tuple[tuple, int]] = []

    class _FlakySeekTrackedCapture:
        def __init__(self, *args) -> None:
            open_calls.append((args, len(open_calls)))
            self._inner = real_cap(*args)
            self._open_seq = len(open_calls)

        def set(self, prop: int, value: float) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                # 首次打开时故意让 seek=verified 与 rewind 均不可靠，强制走 _reopen_capture
                return False
            return self._inner.set(prop, value)

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_POS_FRAMES and self._open_seq == 1:
                return 0.0
            return self._inner.get(prop)

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr(vs_mod.cv2, "VideoCapture", _FlakySeekTrackedCapture)

    # 1) seek="verified" 重开路径
    got_seek = _decode_all(video, DecodeOptions(start=3, seek="verified", decode_threads=2))
    assert got_seek == expected[3:]
    assert len(open_calls) == 2
    for call_args, _ in open_calls:
        assert call_args == (str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])

    # 2) iter_at 游标回退重开路径
    open_calls.clear()
    with open_video(video, DecodeOptions(decode_threads=2)) as src:
        first = list(src.iter_at([2]))
        second = list(src.iter_at([0, 4]))
    assert [idx for idx, _ in first] == [2]
    assert [idx for idx, _ in second] == [0, 4]
    assert second[0][1].tobytes() == expected[0][3]
    assert second[1][1].tobytes() == expected[4][3]
    assert len(open_calls) == 2
    for call_args, _ in open_calls:
        assert call_args == (str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])


@pytest.mark.parametrize("failure_mode", ["type_error", "cv2_error", "not_opened", "missing_prop"])
def test_decode_threads_backend_rejection_logs_warning_and_falls_back_losslessly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_mode: str,
) -> None:
    video = _write_test_video(tmp_path / f"fb_{failure_mode}.avi", fourcc="MJPG", frames=6)
    expected = _decode_all(video, DecodeOptions())
    real_cap = vs_mod.cv2.VideoCapture
    seen_calls: list[tuple] = []
    closed_rejected: list[bool] = []

    class _ClosedCap:
        def isOpened(self) -> bool:  # noqa: N802
            return False

        def release(self) -> None:
            closed_rejected.append(True)

    def fake_capture(*args):
        seen_calls.append(args)
        if len(args) > 1:
            if failure_mode == "type_error":
                raise TypeError("params overload unsupported")
            if failure_mode == "cv2_error":
                raise cv2.error("ffmpeg backend rejected CAP_PROP_N_THREADS")
            if failure_mode == "not_opened":
                return _ClosedCap()
        return real_cap(*args)

    monkeypatch.setattr(vs_mod.cv2, "VideoCapture", fake_capture)
    if failure_mode == "missing_prop":
        monkeypatch.setattr(vs_mod.cv2, "CAP_PROP_N_THREADS", None)

    with caplog.at_level(logging.WARNING, logger="core.media.video_source"):
        got = _decode_all(video, DecodeOptions(decode_threads=2))

    assert got == expected
    assert any("回退默认打开" in rec.getMessage() for rec in caplog.records)
    if failure_mode == "missing_prop":
        assert seen_calls == [(str(video),)]
    else:
        assert len(seen_calls) == 2
        assert seen_calls[0] == (str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        assert seen_calls[1] == (str(video),)
    if failure_mode == "not_opened":
        assert closed_rejected == [True]


def test_decode_threads_validation_and_nonexistent_video_errors(tmp_path: Path) -> None:
    video = _write_test_video(tmp_path / "val.avi", frames=3)
    for bad_type in (True, False, 1.5, "2"):
        with pytest.raises(TypeError):
            DecodeOptions(decode_threads=bad_type)  # type: ignore[arg-type]
    for bad_value in (0, -1, -8):
        with pytest.raises(ValueError):
            DecodeOptions(decode_threads=bad_value)

    with pytest.raises(VideoOpenError):
        open_video(tmp_path / "missing_file.mp4", DecodeOptions(decode_threads=2))


def test_decode_threads_validation_fails_fast_even_on_pose_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_test_video(tmp_path / "cached.avi", frames=5)

    class _NoopPipe:
        def infer(self, _frame, *, timestamp_ms=None):
            return None, []

        def close(self) -> None:
            pass

    monkeypatch.setattr(extract_mod, "create_engine", lambda _spec, **_kw: _NoopPipe())
    spec = formal_engine("full")
    with pose_cache(isolated=True):
        seq = extract_pose_sequence(video, spec, FORMAL, decode_threads=2)
        assert len(seq) == 5
        with pytest.raises(ValueError):
            extract_pose_sequence(video, spec, FORMAL, decode_threads=0)
        with pytest.raises(ValueError):
            extract_pose_sequence(video, spec, FORMAL, decode_threads=-1)
        with pytest.raises(ValueError):
            extract_pose_pair(video, video, spec, FORMAL, decode_threads=0)


def test_decode_threads_passthrough_across_pose_dual_templates_and_cache_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front_v = _write_test_video(tmp_path / "front.avi", frames=20)
    side_v = _write_test_video(tmp_path / "side.avi", frames=20)
    real_cap = vs_mod.cv2.VideoCapture
    seen_threads: list[tuple[str, int | None]] = []

    def spy_capture(*args):
        name = Path(str(args[0])).name
        threads = args[2][1] if len(args) >= 3 and len(args[2]) >= 2 else None
        seen_threads.append((name, threads))
        return real_cap(*args)

    class _ValidPosePipe:
        def __init__(self) -> None:
            self.frame_idx = 0

        def infer(self, _frame, *, timestamp_ms=None):
            t = self.frame_idx * 0.01
            self.frame_idx += 1
            pts = [
                type(
                    "Lm",
                    (),
                    {
                        "x": 0.4 + 0.01 * (i % 5) + t,
                        "y": 0.2 + 0.02 * i,
                        "z": 0.0,
                        "visibility": 0.95,
                    },
                )()
                for i in range(33)
            ]
            return pts, []

        def close(self) -> None:
            pass

    created = [0]

    def fake_create(_spec, **_kw):
        created[0] += 1
        return _ValidPosePipe()

    monkeypatch.setattr(vs_mod.cv2, "VideoCapture", spy_capture)
    monkeypatch.setattr(extract_mod, "create_engine", fake_create)

    # 1) pose_cache 下按 decode_threads=2 提取后，后续默认 decode_threads=None 与 raw_series 100% 命中缓存
    with pose_cache(isolated=True):
        seq_f, seq_s = extract_pose_pair(
            front_v, side_v, formal_engine("full"), FORMAL, parallel=False, decode_threads=2
        )
        assert len(seq_f) == 20 and len(seq_s) == 20
        assert extract_pose_sequence(front_v, formal_engine("full"), FORMAL) is seq_f
        raw_f = extract_pose_raw_series(front_v, pose_variant="full")
        assert raw_f.landmarks.shape == (20, 33, 4)
    assert created[0] == 2
    assert ("front.avi", 2) in seen_threads
    assert ("side.avi", 2) in seen_threads

    # 2) create_template_pair / compare_dual_streams / compare_dual_templates 完整透传 decode_threads
    seen_threads.clear()
    tpls = create_template_pair(
        {"front": front_v, "side": side_v},
        out_paths={"front": tmp_path / "f_tpl.npz", "side": tmp_path / "s_tpl.npz"},
        pose_variant="full",
        auto_crop=False,
        validate_quality=False,
        parallel=False,
        decode_threads=2,
    )
    assert len(tpls) == 2
    assert ("front.avi", 2) in seen_threads and ("side.avi", 2) in seen_threads

    seen_threads.clear()
    res_dual = compare_dual_streams(
        FRONT_TPL, SIDE_TPL, front_v, side_v, pose_variant="full", parallel=False, decode_threads=2
    )
    assert res_dual.front_segment == (0, 19)
    assert ("front.avi", 2) in seen_threads and ("side.avi", 2) in seen_threads

    seen_threads.clear()
    res_single = compare_dual_templates(
        FRONT_TPL, SIDE_TPL, front_v, pose_variant="full", decode_threads=2
    )
    assert res_single.fps == pytest.approx(30.0)
    assert ("front.avi", 2) in seen_threads
