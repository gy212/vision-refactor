# -*- coding: utf-8 -*-
"""L1 VideoSource 每视频文件解码线程控制、重开透传、后端拒绝回退与零全局污染单测（Issue #94）。"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from batch import batch_dual_compare, body_core_compare
from core.evaluation import compare_dual_streams, compare_dual_templates, match_body_core_template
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
from core.pose.backends import extract_body_core_features
from core.pose.backends.yolo import adapter as yolo_adapter_mod
from core.pose.backends.yolo import extract_yolo_landmark_series
from core.services import create_body_core_template, create_template_pair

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


class _CaptureBudgetTracker:
    """包装真实 cv2.VideoCapture，区分仅探测元数据的句柄与实际读帧句柄并统计并发峰值。"""

    def __init__(self, real_cap) -> None:
        self._real_cap = real_cap
        self._lock = threading.Lock()
        self.records: list[dict[str, object]] = []
        self._active_readers = 0
        self.peak_active_readers = 0

    def open(self, *args):
        name = Path(str(args[0])).name
        threads = args[2][1] if len(args) >= 3 and len(args[2]) >= 2 else None
        inner = self._real_cap(*args)
        tracker = self

        class _SpyCap:
            def __init__(self) -> None:
                self._inner = inner
                self._reads = 0
                self._counted_reader = False
                self._released = False

            def _mark_read(self) -> None:
                self._reads += 1
                if not self._counted_reader:
                    self._counted_reader = True
                    with tracker._lock:
                        tracker._active_readers += 1
                        tracker.peak_active_readers = max(
                            tracker.peak_active_readers, tracker._active_readers
                        )

            def read(self):
                self._mark_read()
                return self._inner.read()

            def grab(self):
                self._mark_read()
                return self._inner.grab()

            def release(self) -> None:
                if self._released:
                    return
                self._released = True
                try:
                    self._inner.release()
                finally:
                    with tracker._lock:
                        if self._counted_reader:
                            tracker._active_readers -= 1
                        tracker.records.append(
                            {"name": name, "threads": threads, "reads": self._reads}
                        )

            def __getattr__(self, attr: str):
                return getattr(self._inner, attr)

        return _SpyCap()

    def reset(self) -> None:
        with self._lock:
            self.records.clear()
            self._active_readers = 0
            self.peak_active_readers = 0

    @property
    def reader_records(self) -> list[dict[str, object]]:
        return [r for r in self.records if int(r["reads"]) > 0]

    @property
    def probe_records(self) -> list[dict[str, object]]:
        return [r for r in self.records if int(r["reads"]) == 0]


def _make_deterministic_pose_pipe(*, sleep_per_frame: float = 0.0):
    class _DetPosePipe:
        def __init__(self) -> None:
            self.frame_idx = 0

        def infer(self, frame, *, timestamp_ms=None):
            if sleep_per_frame > 0:
                time.sleep(sleep_per_frame)
            seed = float(int(frame[0, 0, 0])) / 255.0
            t = self.frame_idx * 0.015 + seed * 0.02
            self.frame_idx += 1
            pts = [
                type(
                    "Lm",
                    (),
                    {
                        "x": 0.4 + 0.01 * (i % 5) + t,
                        "y": 0.2 + 0.02 * i + 0.005 * np.sin(t * 4.0),
                        "z": 0.0,
                        "visibility": 0.95,
                    },
                )()
                for i in range(33)
            ]
            return pts, []

        def close(self) -> None:
            pass

    return _DetPosePipe()


def _normalize_body_core_jsonl(out_dir: Path) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for line in (out_dir / "compare_results.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        rec["video_path"] = Path(rec["video_path"]).name
        for key in ("front_debug_match", "side_debug_match"):
            rec[key]["template_path"] = Path(rec[key]["template_path"]).name
            rec[key]["video_path"] = Path(rec[key]["video_path"]).name
        out.append(rec)
    return out


def test_single_stream_body_core_mediapipe_real_capture_threads_peak_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """单路 body_core 入口真实读帧遵守解码预算与并发上限，区分探测句柄与实际读帧句柄且产物无损一致。"""
    std_front = _write_test_video(tmp_path / "std_front.avi", frames=16)
    std_side = _write_test_video(tmp_path / "std_side.avi", frames=16)
    student_dir = tmp_path / "students"
    student_dir.mkdir()
    for i in range(1, 9):
        _write_test_video(student_dir / f"stu_{i:02d}.avi", frames=16)

    tracker = _CaptureBudgetTracker(vs_mod.cv2.VideoCapture)
    monkeypatch.setattr(vs_mod.cv2, "VideoCapture", tracker.open)
    monkeypatch.setattr(
        extract_mod,
        "create_engine",
        lambda _spec, **_kw: _make_deterministic_pose_pipe(sleep_per_frame=0.003),
    )
    monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: 15.0)
    monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: 15.0)
    global_threads_before = cv2.getNumThreads()

    def _run_case(
        label: str, *, cpus: int, workers: int | None, foreground_recording: bool = False
    ) -> tuple[Path, list[dict[str, object]], list[dict[str, object]], int]:
        monkeypatch.setattr("core.foundation.resources.process_available_cpus", lambda: cpus)
        monkeypatch.setattr("core.pose.pair_extract.process_available_cpus", lambda: cpus)
        tracker.reset()
        out_dir = tmp_path / f"out_{label}"
        out_dir.mkdir()
        args = SimpleNamespace(
            pose="full",
            rules=False,
            workers=workers,
            foreground_recording=foreground_recording,
        )
        body_core_compare.run_body_core_batch(
            args=args,
            backend="mediapipe",
            front_video=std_front,
            side_video=std_side,
            student_dir=student_dir,
            out_dir=out_dir,
        )
        return (
            out_dir,
            list(tracker.reader_records),
            list(tracker.probe_records),
            tracker.peak_active_readers,
        )

    # 1) 基线 --workers 1（22 核）
    base_dir, base_readers, base_probes, base_peak = _run_case("base_w1", cpus=22, workers=1)
    assert base_peak == 1
    assert len(base_readers) == 10  # 2 标准模板 + 8 学员实际读帧句柄
    assert all(r["threads"] == 2 for r in base_readers)
    assert base_probes and all(r["threads"] == 1 for r in base_probes)
    base_csv = list(csv.DictReader((base_dir / "compare_results.csv").open(encoding="utf-8-sig")))
    base_jsonl = _normalize_body_core_jsonl(base_dir)

    # 2) 22 核默认自动并发（workers=None）：最多 8 路，标准 + 8 学员全部实际读帧 threads=2
    auto22_dir, r22, p22, peak22 = _run_case("auto_22c", cpus=22, workers=None)
    assert 2 <= peak22 <= 8
    assert len(r22) == 10
    assert {str(r["name"]) for r in r22} == {
        "std_front.avi",
        "std_side.avi",
        *(f"stu_{i:02d}.avi" for i in range(1, 9)),
    }
    assert all(r["threads"] == 2 for r in r22)
    assert p22 and all(r["threads"] == 1 for r in p22)
    assert (
        list(csv.DictReader((auto22_dir / "compare_results.csv").open(encoding="utf-8-sig")))
        == base_csv
    )
    assert _normalize_body_core_jsonl(auto22_dir) == base_jsonl

    # 3) 4 核默认自动并发：自动收敛至最多 4 路、每路 1 解码线程，产物与基线完全一致
    auto4_dir, r4, p4, peak4 = _run_case("auto_4c", cpus=4, workers=None)
    assert 2 <= peak4 <= 4
    assert len(r4) == 10
    assert all(r["threads"] == 1 for r in r4)
    assert p4 and all(r["threads"] == 1 for r in p4)
    assert (
        list(csv.DictReader((auto4_dir / "compare_results.csv").open(encoding="utf-8-sig")))
        == base_csv
    )
    assert _normalize_body_core_jsonl(auto4_dir) == base_jsonl

    # 4) 前台录制保护：即使 22 核 + workers=8 也压回 1 路、每路 1 解码线程
    fg_dir, r_fg, _p_fg, peak_fg = _run_case(
        "fg_22c", cpus=22, workers=8, foreground_recording=True
    )
    assert peak_fg == 1
    assert len(r_fg) == 10
    assert all(r["threads"] == 1 for r in r_fg)
    assert _normalize_body_core_jsonl(fg_dir) == base_jsonl
    assert cv2.getNumThreads() == global_threads_before


def test_single_stream_body_core_yolo_and_pose33_decode_threads_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """YOLO body_core 全链路与 pose33 非配对单路批处理均遵守统一解码线程预算并拒绝非法值。"""
    std_front = _write_test_video(tmp_path / "std_f.avi", frames=16)
    std_side = _write_test_video(tmp_path / "std_s.avi", frames=16)
    stu_dir = tmp_path / "stu_single"
    stu_dir.mkdir()
    for i in range(1, 5):
        _write_test_video(stu_dir / f"v_{i:02d}.avi", frames=16)

    tracker = _CaptureBudgetTracker(vs_mod.cv2.VideoCapture)
    monkeypatch.setattr(vs_mod.cv2, "VideoCapture", tracker.open)
    monkeypatch.setattr("core.foundation.resources.process_available_cpus", lambda: 4)
    monkeypatch.setattr("core.pose.pair_extract.process_available_cpus", lambda: 4)
    monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: 15.0)
    monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: 15.0)

    class _FakeYoloAdapter:
        model_name = "fake-yolo.pt"
        confidence_kind = "yolo_conf"
        valid_conf_thr = 0.6
        imgsz = 640
        device = "cpu"
        half = False
        requested_half = False
        warmup = False
        warmup_shape = None

        def __init__(self, **_kw) -> None:
            self._idx = 0

        def reset_tracker(self) -> None:
            self._idx = 0

        def infer_arrays(self, _bgr):
            t = self._idx * 0.02
            self._idx += 1
            row = np.zeros((33, 4), dtype=np.float32)
            for k in range(33):
                row[k] = [0.4 + 0.01 * (k % 5) + t, 0.2 + 0.02 * k, 0.0, 0.95]
            mask = np.ones(33, dtype=bool)
            return row, mask, 1, 1

    # 1) YOLO 单函数与非正 decode_threads 快速校验
    fake_adapter = _FakeYoloAdapter()
    lm, valid, _meta = extract_yolo_landmark_series(
        std_front, yolo_model=fake_adapter, decode_threads=2
    )
    assert lm.shape == (16, 33, 4) and bool(valid.all())
    assert [r["threads"] for r in tracker.reader_records] == [2]
    with pytest.raises(ValueError):
        extract_yolo_landmark_series(std_front, yolo_model=fake_adapter, decode_threads=0)
    with pytest.raises(ValueError):
        extract_body_core_features(
            std_front, backend="yolo", yolo_model=fake_adapter, decode_threads=0
        )

    tracker.reset()
    tpl = create_body_core_template(
        std_front,
        backend="yolo",
        out_path=tmp_path / "yolo_tpl.npz",
        yolo_model=fake_adapter,
        decode_threads=2,
    )
    res_match = match_body_core_template(
        tpl, std_side, backend="yolo", yolo_model=fake_adapter, decode_threads=2
    )
    assert res_match.feature_layout == "body_core_v1"
    assert [r["threads"] for r in tracker.reader_records] == [2, 2]

    # 2) run_body_core_batch(backend="yolo") 4 核自动预算：标准建模 + 4 学员全部 threads=1、峰值 <= 4
    monkeypatch.setattr(yolo_adapter_mod, "YoloPoseAdapter", _FakeYoloAdapter)
    tracker.reset()
    out_yolo = tmp_path / "out_yolo"
    out_yolo.mkdir()
    body_core_compare.run_body_core_batch(
        args=SimpleNamespace(pose="full", rules=False, workers=None, foreground_recording=False),
        backend="yolo",
        front_video=std_front,
        side_video=std_side,
        student_dir=stu_dir,
        out_dir=out_yolo,
    )
    assert len(tracker.reader_records) == 6
    assert all(r["threads"] == 1 for r in tracker.reader_records)
    assert tracker.peak_active_readers <= 4

    # 3) pose33 非配对单路批处理（4 核）：标准双模板 threads=2，4 学员实际读帧 threads=1、峰值 <= 4
    monkeypatch.setattr(
        extract_mod, "create_engine", lambda _spec, **_kw: _make_deterministic_pose_pipe()
    )
    tracker.reset()
    out_p33 = tmp_path / "out_p33_single"
    (out_p33 / "templates").mkdir(parents=True)
    (out_p33 / "skeleton").mkdir(parents=True)
    batch_dual_compare.run_pose33_batch(
        SimpleNamespace(
            pose="full",
            paired=False,
            export_raw=False,
            rules=False,
            rule_action="stance",
            rule_stance="left",
            error_analysis=False,
            workers=None,
            foreground_recording=False,
        ),
        std_front,
        std_side,
        stu_dir,
        out_p33,
    )
    by_name = {str(r["name"]): r["threads"] for r in tracker.reader_records}
    assert by_name["std_f.avi"] == 2 and by_name["std_s.avi"] == 2
    for i in range(1, 5):
        assert by_name[f"v_{i:02d}.avi"] == 1
    assert tracker.peak_active_readers <= 4
