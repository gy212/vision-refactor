# -*- coding: utf-8 -*-
"""D-26：录像只存原始画面，带骨架的成片在录后生成——``RenderSkeleton`` 步骤、处理计划、单摄失败上报、
``annotate_video`` 与 CLI 摄像头 ``--out``。"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import apps.cli.main as cli_main
import core.pose.annotate as annotate_mod
from core.foundation.tasks import Cancelled, CancelToken
from core.media import PRIMARY, is_h264_mp4, open_video_writer
from core.pose import EngineSpec, annotate_video
from core.recording import (
    PostprocessError,
    ProcessingPlan,
    RenderSkeleton,
    SegmentFinalizer,
    SegmentUpdate,
    StepContext,
    Transcode,
    skeleton_engine,
)
from core.workflows import PlanSettings, build_segment_plan
from tests.segment_doubles import single_segment
from tests.test_recording_worker import FakeFeed

ENGINE = skeleton_engine("lite", False)


def _ctx(tmp_path: Path, views=("front",)) -> StepContext:
    sources = {}
    for view in views:
        sources[view] = tmp_path / f"{view}.mp4"
        sources[view].write_bytes(b"raw")
    return StepContext(
        "record_x",
        tmp_path,
        tuple(views),
        sources,
        {v: 3 for v in views},
        {},
        threading.Event(),
        lambda *_a: None,
    )


def _render_to(content: bytes, *, fail: Exception | None = None):
    calls = []

    def render(source: Path, target: Path, engine: EngineSpec, cancel: CancelToken) -> Path:
        calls.append((source, engine))
        actual = target.with_suffix(".avi")  # 模拟 H.264 不可用时 writer 回退 AVI
        actual.write_bytes(content)
        if fail is not None:
            raise fail
        return actual

    render.calls = calls
    return render


def _transcode(path: Path, _stop) -> Path:
    out = path.with_suffix(".mp4")
    out.write_bytes(path.read_bytes())
    path.unlink()
    return out


def test_render_replaces_raw_recording_with_skeleton_video_under_the_same_name(tmp_path):
    ctx = _ctx(tmp_path, ("front", "side"))
    render = _render_to(b"skeleton")
    step = RenderSkeleton(
        ENGINE, render=render, transcode=_transcode, validator=lambda p: p.is_file()
    )

    assert step.run(ctx, CancelToken()) is None
    for view in ("front", "side"):
        assert ctx.video(view) == tmp_path / f"{view}.mp4"
        assert (tmp_path / f"{view}.mp4").read_bytes() == b"skeleton"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.mp4", "side.mp4"]
    assert [engine for _src, engine in render.calls] == [ENGINE, ENGINE]


@pytest.mark.parametrize("case", ["render", "invalid"])
def test_render_failure_keeps_raw_recording_and_removes_temporaries(tmp_path, case):
    ctx = _ctx(tmp_path)
    render = _render_to(b"half", fail=RuntimeError("推理失败") if case == "render" else None)
    step = RenderSkeleton(ENGINE, render=render, transcode=_transcode, validator=lambda _p: False)

    with pytest.raises(PostprocessError) as exc:
        step.run(ctx, CancelToken())
    assert exc.value.code == "skeleton_render_failed" and "已保留原始录像" in str(exc.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.mp4"]
    assert (tmp_path / "front.mp4").read_bytes() == b"raw"


def test_render_cancel_keeps_raw_recording(tmp_path):
    ctx = _ctx(tmp_path)
    step = RenderSkeleton(
        ENGINE, render=_render_to(b"half", fail=Cancelled("app_close")), transcode=_transcode
    )
    with pytest.raises(Cancelled):
        step.run(ctx, CancelToken())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.mp4"]


def _segment(multi: bool):
    if multi:
        return SimpleNamespace(multi=True, ref=SimpleNamespace(meta=SimpleNamespace(context=None)))
    return SimpleNamespace(multi=False)


def test_plans_render_skeleton_only_when_recording_skeleton():
    plain = build_segment_plan(
        _segment(False), PlanSettings(record_skeleton=False, auto_compare=False)
    )
    assert [type(s) for s in plain.steps] == [Transcode] and plain.finish_on_close

    single = build_segment_plan(
        _segment(False),
        PlanSettings(
            record_skeleton=True, auto_compare=False, pose_variant="heavy", enable_hands=False
        ),
    )
    assert [type(s) for s in single.steps] == [RenderSkeleton]
    assert single.steps[0].engine == skeleton_engine("heavy", False)
    assert not single.finish_on_close  # 成片可能很久：关窗时取消，保留原始录像

    dual = build_segment_plan(_segment(True), PlanSettings(record_skeleton=True, auto_compare=True))
    kinds = [type(s).__name__ for s in dual.steps]
    assert "Transcode" not in kinds
    assert kinds.index("RenderSkeleton") == kinds.index("ValidateVideos") + 1
    assert kinds.index("CompareGate") == kinds.index("RenderSkeleton") + 1
    assert dual.steps[kinds.index("RenderSkeleton")].engine.enable_hands is False
    assert "RenderSkeleton" not in [
        type(s).__name__
        for s in build_segment_plan(
            _segment(True), PlanSettings(record_skeleton=False, auto_compare=True)
        ).steps
    ]


def test_single_segment_failure_is_reported_without_result_json(tmp_path):
    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)

    class Failing:
        lane = "analysis"

        def run(self, ctx, cancel):
            raise PostprocessError(
                "skeleton_render_failed", "正面骨架成片失败（已保留原始录像）：x"
            )

    class Passing:
        lane = "io"

        def run(self, ctx, cancel):
            return None

    assert finalizer.submit(
        single_segment("record_ok", tmp_path / "a.mp4"), ProcessingPlan((Passing(),))
    )
    assert finalizer.submit(
        single_segment("record_bad", tmp_path / "b.mp4"), ProcessingPlan((Failing(),))
    )
    assert finalizer.wait_idle(2.0)
    assert [(u.segment_id, u.status, u.error_code) for u in updates] == [
        ("record_bad", "failed", "skeleton_render_failed")
    ]
    assert not list(tmp_path.glob("*.json"))


class FakeEngine:
    def __init__(self) -> None:
        self.stamps: list[int] = []
        self.closed = False

    def annotate(self, frame, *, timestamp_ms=None):
        self.stamps.append(timestamp_ms)
        out = frame.copy()
        out[:, :8] = 255
        return out, []

    def close(self) -> None:
        self.closed = True


def _video(path: Path, frames: int = 6) -> Path:
    writer, actual, _codec = open_video_writer(path, fps=30.0, size=(32, 24))
    for value in range(frames):
        writer.write(np.full((24, 32, 3), value * 10, dtype=np.uint8))
    writer.release()
    return actual


def test_annotate_video_draws_every_frame_with_increasing_timestamps(tmp_path, monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: engine)
    source = _video(tmp_path / "raw.avi")
    path, _codec, frames = annotate_video(source, tmp_path / "out.avi", ENGINE)

    assert frames == 6 and engine.closed and engine.stamps == sorted(set(engine.stamps))
    capture = cv2.VideoCapture(str(path))
    count = 0
    while (got := capture.read())[0]:
        assert int(got[1][:, :8].min()) > 200
        count += 1
    capture.release()
    assert count == 6


def _recorded_cli_export(
    tmp_path: Path, monkeypatch, fake_annotate
) -> tuple[cli_main.CliExport, Path]:
    """录 0.4 s 原始画面后停在 ``finish`` 之前的 CLI 摄像头导出（``annotate_video`` 换成替身）。"""
    monkeypatch.setattr(cli_main, "annotate_video", fake_annotate)
    out = tmp_path / "out.mp4"
    export = cli_main.CliExport(str(out), ENGINE)
    feed = FakeFeed(roles=(PRIMARY,), shape=(24, 32, 3))
    try:
        export.begin_session({"front": (32, 24)}, 30.0, feed=feed)
        time.sleep(0.4)
        export.close_session()
    finally:
        feed.close()
    return export, out


def test_cli_camera_out_records_raw_then_renders_skeleton_video(tmp_path, monkeypatch):
    """CLI 摄像头 ``--out``：会话期间按真实时间录原始画面到临时文件，会话后画骨架并交付 H.264 MP4，
    校验通过后才删掉临时文件。"""
    rendered: list[tuple[Path, Path]] = []

    def fake_annotate(raw, out, engine, *, progress):
        rendered.append((Path(raw), Path(out)))
        writer, path, codec = open_video_writer(Path(out), fps=30.0, size=(32, 24))
        for val in (80, 120):
            writer.write(np.full((24, 32, 3), val, np.uint8))
        writer.release()
        return path, codec, 2

    export, out = _recorded_cli_export(tmp_path, monkeypatch, fake_annotate)
    assert export.error is None and not rendered  # 成片在会话之后才生成
    export.finish(progress=False)
    raw, staged = rendered[0]
    assert raw.name == ".out.raw.avi" and not raw.exists()
    assert staged.parent == out.parent and staged != out
    assert not staged.exists() and not staged.with_suffix(".avi").exists()
    assert export.error is None and export.delivered_path == out
    assert out.is_file() and out.stat().st_size > 0 and is_h264_mp4(out)


def test_cli_camera_out_keeps_raw_when_rendered_video_is_unreadable(tmp_path, monkeypatch):
    """成片返回正常但写出的文件读不出画面（静默写失败）时，保留原始录像并报错，不报成功（D-26）。"""

    def fake_annotate(raw, out, engine, *, progress):
        Path(out).write_bytes(b"")
        return Path(out), "H264", 12

    export, out = _recorded_cli_export(tmp_path, monkeypatch, fake_annotate)
    raw = out.with_name(".out.raw.avi")
    assert export.error is None and raw.exists()
    export.finish(progress=False)
    assert raw.exists() and raw.stat().st_size > 0
    assert not out.exists() and not list(tmp_path.glob("_tmp_*"))
    assert export.delivered_path is None
    assert export.error is not None and str(raw) in export.error
    assert "不存在或为空" in export.error or "不可解码" in export.error


def test_transcode_one_yields_while_foreground_recording_and_resumes(tmp_path: Path) -> None:
    """Transcode._one 在前台录像活跃期间退让，录像结束后立即恢复执行。"""
    src = tmp_path / "front.avi"
    src.write_bytes(b"raw-avi")
    recording = threading.Event()
    recording.set()
    transcode_started = threading.Event()
    done = threading.Event()
    errors: list[BaseException] = []

    def fake_transcode(path: Path, _stop: threading.Event) -> Path:
        assert not recording.is_set(), "前台录像期间不得启动初次转码"
        transcode_started.set()
        out = path.with_suffix(".mp4")
        out.write_bytes(b"mp4-data")
        path.unlink()
        return out

    ctx = StepContext(
        "record_yield",
        tmp_path,
        ("front",),
        {"front": src},
        {"front": 4},
        {},
        threading.Event(),
        lambda *_a: None,
        foreground_recording=recording.is_set,
    )
    step = Transcode(fake_transcode)

    def worker() -> None:
        try:
            step.run(ctx, CancelToken())
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert not transcode_started.wait(0.12)
        recording.clear()
        assert done.wait(2.0)
    finally:
        recording.clear()
        thread.join(2.0)

    assert not errors
    assert transcode_started.is_set()
    assert ctx.video("front") == tmp_path / "front.mp4"
    assert (tmp_path / "front.mp4").read_bytes() == b"mp4-data"


@pytest.mark.parametrize("views", [("front",), ("front", "side")])
def test_single_pass_skeleton_invokes_ffmpeg_once_per_view_and_removes_raw_avi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, views: tuple[str, ...]
) -> None:
    """单摄/双摄骨架成片直接从原始 MJPEG AVI 单趟管道编码 H.264，每路至多启动一次 ffmpeg 并删原始 AVI。"""
    import core.media.writer as media_writer

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: FakeEngine())
    sources = {view: _video(tmp_path / f"{view}.avi", frames=6) for view in views}
    ctx = StepContext(
        "record_single_pass",
        tmp_path,
        views,
        sources,
        {v: 6 for v in views},
        {},
        threading.Event(),
        lambda *_a: None,
    )

    ffmpeg_commands: list[list[str]] = []
    real_popen = media_writer.subprocess.Popen
    real_run = media_writer.subprocess.run

    def spy_popen(command, *args, **kwargs):
        ffmpeg_commands.append(list(command))
        return real_popen(command, *args, **kwargs)

    def spy_run(command, *args, **kwargs):
        ffmpeg_commands.append(list(command))
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(media_writer.subprocess, "Popen", spy_popen)
    monkeypatch.setattr(media_writer.subprocess, "run", spy_run)

    step = RenderSkeleton(ENGINE)
    assert step.run(ctx, CancelToken()) is None

    assert len(ffmpeg_commands) == len(views)
    for cmd in ffmpeg_commands:
        assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "libx264"
        assert "-pix_fmt" in cmd and "yuv420p" in cmd
        assert "-threads" in cmd
    for view in views:
        target = tmp_path / f"{view}.mp4"
        assert ctx.video(view) == target
        assert target.is_file() and is_h264_mp4(target)
        assert not (tmp_path / f"{view}.avi").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{v}.mp4" for v in views)


@pytest.mark.parametrize("fallback_transcode", [True, False])
def test_skeleton_render_failure_falls_back_to_raw_h264_mp4_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback_transcode: bool
) -> None:
    """渲染失败时清理暂存件并上报 skeleton_render_failed；启用回退转码时交付原始 H.264 MP4，禁用时保留原始 AVI。"""

    class _BoomEngine:
        def annotate(self, _frame, *, timestamp_ms=None):
            raise RuntimeError("pose boom")

        def close(self) -> None:
            pass

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _BoomEngine())
    raw_avi = _video(tmp_path / "front.avi", frames=5)
    ctx = StepContext(
        "record_fallback",
        tmp_path,
        ("front",),
        {"front": raw_avi},
        {"front": 5},
        {},
        threading.Event(),
        lambda *_a: None,
    )
    step = RenderSkeleton(ENGINE, fallback_transcode=fallback_transcode)
    with pytest.raises(PostprocessError) as exc_info:
        step.run(ctx, CancelToken())

    assert exc_info.value.code == "skeleton_render_failed"
    assert not list(tmp_path.glob("*.skeleton.*"))
    if fallback_transcode:
        delivered = tmp_path / "front.mp4"
        assert ctx.video("front") == delivered
        assert delivered.is_file() and is_h264_mp4(delivered)
        assert not raw_avi.exists()
    else:
        assert raw_avi.is_file()
        assert not (tmp_path / "front.mp4").exists()


def test_skeleton_single_pass_cancellation_stops_ffmpeg_and_keeps_raw_avi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """单趟骨架渲染中途取消时终止 ffmpeg 管道、删除暂存件且原始 AVI 完好保留。"""
    token = CancelToken()

    class _CancellingEngine:
        def __init__(self) -> None:
            self.calls = 0

        def annotate(self, frame, *, timestamp_ms=None):
            self.calls += 1
            if self.calls == 2:
                token.cancel("app_close")
            return frame.copy(), []

        def close(self) -> None:
            pass

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _CancellingEngine())
    raw_avi = _video(tmp_path / "front.avi", frames=6)
    raw_bytes = raw_avi.read_bytes()
    ctx = StepContext(
        "record_cancel_avi",
        tmp_path,
        ("front",),
        {"front": raw_avi},
        {"front": 6},
        {},
        threading.Event(),
        lambda *_a: None,
    )
    step = RenderSkeleton(ENGINE)
    with pytest.raises(Cancelled):
        step.run(ctx, token)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.avi"]
    assert raw_avi.read_bytes() == raw_bytes


def _corrupt_avi_jpeg_chunk(path: Path, frame_index: int) -> None:
    """仅破坏 MJPEG AVI movi 数据区中指定序号的 00dc 视频数据块载荷，保留块头、AVI 索引与后续帧。"""
    data = bytearray(path.read_bytes())
    movi = data.find(b"movi")
    assert movi >= 0, f"未在 {path} 找到 movi 列表"
    pos = movi + 4
    seen = 0
    while True:
        idx = data.find(b"00dc", pos)
        if idx < 0 or idx + 8 > len(data):
            raise AssertionError(f"未在 {path} 找到第 {frame_index} 个 00dc 块")
        size = int.from_bytes(data[idx + 4 : idx + 8], "little")
        payload_start = idx + 8
        payload_end = payload_start + size
        if seen == frame_index:
            assert size > 16
            data[payload_start:payload_end] = b"\x00" * size
            path.write_bytes(bytes(data))
            return
        seen += 1
        pos = payload_end + (size & 1)


def _write_dual_mjpeg_segment(base_dir: Path, stamp: str, frames: int = 12):
    from core.media import open_recording_writer
    from core.recording import FinishedSegment, SegmentMeta, SegmentRef, ViewRecording

    ref = SegmentRef(stamp, ("front", "side"), SegmentMeta(base_dir))
    assert ref.directory is not None
    ref.directory.mkdir(parents=True, exist_ok=True)
    videos: dict[str, ViewRecording] = {}
    for view, base_val in (("front", 30), ("side", 90)):
        writer, actual, _codec = open_recording_writer(ref.target(view), fps=30.0, size=(48, 32))
        for idx in range(frames):
            img = np.full((32, 48, 3), (base_val + idx * 10) % 250, dtype=np.uint8)
            writer.write(img)
        writer.release()
        videos[view] = ViewRecording(actual, frames, None)
    return FinishedSegment(ref, videos, True)


def test_single_pass_skeleton_rejects_midstream_corrupted_jpeg_and_preserves_raw_avi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """中段单个 JPEG 数据块损坏导致短读时，拒绝发布截短成片、报告视角与 4/12 帧数并逐字节保留原片；完整双路对照正常交付。"""
    import json

    import core.media.writer as media_writer
    from core.media import first_frame_ok, probe_video

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: FakeEngine())

    # 1. 正面第 5 帧（索引 4）JPEG 数据块损坏，保留索引与第 6..12 帧
    bad_seg = _write_dual_mjpeg_segment(tmp_path / "corrupt", "20261225_100000_000001", frames=12)
    bad_dir = bad_seg.directory
    assert bad_dir is not None
    front_avi = bad_dir / "front.avi"
    side_avi = bad_dir / "side.avi"
    _corrupt_avi_jpeg_chunk(front_avi, 4)
    raw_front_bytes = front_avi.read_bytes()
    raw_side_bytes = side_avi.read_bytes()

    plan_bad = build_segment_plan(bad_seg, PlanSettings(record_skeleton=True, auto_compare=False))
    updates_bad: list[SegmentUpdate] = []
    finalizer_bad = SegmentFinalizer(on_update=updates_bad.append)
    try:
        assert finalizer_bad.submit(bad_seg, plan_bad)
        assert finalizer_bad.wait_idle(30.0)
    finally:
        finalizer_bad.close(5.0)

    terms_bad = [
        u for u in updates_bad if u.status in {"completed", "skipped", "failed", "cancelled"}
    ]
    assert len(terms_bad) == 1
    assert terms_bad[0].status == "failed"
    assert terms_bad[0].error_code == "skeleton_render_failed"
    assert "正面" in terms_bad[0].message and "4/12" in terms_bad[0].message
    payload_bad = json.loads((bad_dir / "result.json").read_text(encoding="utf-8"))
    assert payload_bad["status"] == "failed"
    assert payload_bad["error"]["code"] == "skeleton_render_failed"
    assert "4/12" in payload_bad["error"]["message"]
    assert sorted(p.name for p in bad_dir.iterdir()) == ["front.avi", "result.json", "side.avi"]
    assert front_avi.read_bytes() == raw_front_bytes
    assert side_avi.read_bytes() == raw_side_bytes

    # 2. 完整 12 帧双路对照：每路仅执行一次 H.264 管道编码并清理原始 AVI
    ok_seg = _write_dual_mjpeg_segment(tmp_path / "healthy", "20261225_100000_000002", frames=12)
    ok_dir = ok_seg.directory
    assert ok_dir is not None
    ffmpeg_calls: list[list[str]] = []
    real_popen = media_writer.subprocess.Popen

    def spy_popen(command, *args, **kwargs):
        ffmpeg_calls.append(list(command))
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(media_writer.subprocess, "Popen", spy_popen)
    plan_ok = build_segment_plan(ok_seg, PlanSettings(record_skeleton=True, auto_compare=False))
    updates_ok: list[SegmentUpdate] = []
    finalizer_ok = SegmentFinalizer(on_update=updates_ok.append)
    try:
        assert finalizer_ok.submit(ok_seg, plan_ok)
        assert finalizer_ok.wait_idle(30.0)
    finally:
        finalizer_ok.close(5.0)

    terms_ok = [
        u for u in updates_ok if u.status in {"completed", "skipped", "failed", "cancelled"}
    ]
    assert len(terms_ok) == 1
    assert terms_ok[0].status == "skipped" and terms_ok[0].error_code == "annotated_recording"
    assert len(ffmpeg_calls) == 2
    assert sorted(p.name for p in ok_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    for view in ("front", "side"):
        mp4 = ok_dir / f"{view}.mp4"
        assert is_h264_mp4(mp4) and first_frame_ok(mp4) and probe_video(mp4).frame_count == 12


@pytest.mark.parametrize("cancel_at", ["second_view", "before_commit"])
def test_dual_fallback_cancel_preserves_both_raw_avis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_at: str
) -> None:
    """双路失败回退在第二路转码或整组提交前取消时，返回 cancelled/app_closing 且两路原始 AVI 逐字节保留、无半成品。"""
    import json

    import core.recording.skeleton as skeleton_mod

    class _BoomEngine:
        def annotate(self, _frame, *, timestamp_ms=None):
            raise RuntimeError("pose boom")

        def close(self) -> None:
            pass

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _BoomEngine())
    seg = _write_dual_mjpeg_segment(tmp_path / f"cancel_{cancel_at}", "20261225_100100_000001", 12)
    seg_dir = seg.directory
    assert seg_dir is not None
    front_avi = seg_dir / "front.avi"
    side_avi = seg_dir / "side.avi"
    raw_front = front_avi.read_bytes()
    raw_side = side_avi.read_bytes()

    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)

    if cancel_at == "second_view":
        real_staged = skeleton_mod.transcode_to_h264_staged

        def cancel_on_side(src: Path, dst: Path, *, stop_evt=None):
            if Path(src).name == "side.avi":
                finalizer.cancel_all()
            return real_staged(src, dst, stop_evt=stop_evt)

        monkeypatch.setattr(skeleton_mod, "transcode_to_h264_staged", cancel_on_side)
    else:
        real_commit = skeleton_mod.atomic_commit_staged

        def cancel_before_commit(pairs, **kwargs):
            finalizer.cancel_all()
            return real_commit(pairs, **kwargs)

        monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", cancel_before_commit)

    plan = build_segment_plan(seg, PlanSettings(record_skeleton=True, auto_compare=False))
    try:
        assert finalizer.submit(seg, plan)
        assert finalizer.wait_idle(30.0)
    finally:
        finalizer.close(5.0)

    terms = [u for u in updates if u.status in {"completed", "skipped", "failed", "cancelled"}]
    assert len(terms) == 1
    assert terms[0].status == "cancelled" and terms[0].error_code == "app_closing"
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.avi", "result.json", "side.avi"]
    assert front_avi.read_bytes() == raw_front
    assert side_avi.read_bytes() == raw_side


@pytest.mark.parametrize("failure_mode", ["second_view_fail", "commit_fail"])
def test_dual_fallback_write_or_commit_failure_preserves_both_raw_avis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    """双路回退在第二路写入失败或整组提交失败时，撤销全部暂存并逐字节保留两路原始 AVI，且保留骨架失败原因。"""
    import json

    import core.recording.skeleton as skeleton_mod

    class _BoomEngine:
        def annotate(self, _frame, *, timestamp_ms=None):
            raise RuntimeError("pose boom")

        def close(self) -> None:
            pass

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _BoomEngine())
    seg = _write_dual_mjpeg_segment(tmp_path / f"fail_{failure_mode}", "20261225_100200_000001", 12)
    seg_dir = seg.directory
    assert seg_dir is not None
    front_avi = seg_dir / "front.avi"
    side_avi = seg_dir / "side.avi"
    raw_front = front_avi.read_bytes()
    raw_side = side_avi.read_bytes()

    if failure_mode == "second_view_fail":
        real_staged = skeleton_mod.transcode_to_h264_staged

        def fail_on_side(src: Path, dst: Path, *, stop_evt=None):
            if Path(src).name == "side.avi":
                return None
            return real_staged(src, dst, stop_evt=stop_evt)

        monkeypatch.setattr(skeleton_mod, "transcode_to_h264_staged", fail_on_side)
    else:

        def fail_commit(*_args, **_kwargs):
            raise PermissionError("simulated commit failure")

        monkeypatch.setattr(skeleton_mod, "atomic_commit_staged", fail_commit)

    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    plan = build_segment_plan(seg, PlanSettings(record_skeleton=True, auto_compare=False))
    try:
        assert finalizer.submit(seg, plan)
        assert finalizer.wait_idle(30.0)
    finally:
        finalizer.close(5.0)

    terms = [u for u in updates if u.status in {"completed", "skipped", "failed", "cancelled"}]
    assert len(terms) == 1
    assert terms[0].status == "failed" and terms[0].error_code == "skeleton_render_failed"
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "skeleton_render_failed"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.avi", "result.json", "side.avi"]
    assert front_avi.read_bytes() == raw_front
    assert side_avi.read_bytes() == raw_side


def test_dual_fallback_normal_success_publishes_both_h264_mp4_and_keeps_failure_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """双路骨架渲染失败后正常回退：整组发布两份可解码 12 帧 H.264 MP4、清理原始 AVI 并保留骨架失败原因。"""
    import json

    from core.media import first_frame_ok, probe_video

    class _BoomEngine:
        def annotate(self, _frame, *, timestamp_ms=None):
            raise RuntimeError("pose boom")

        def close(self) -> None:
            pass

    monkeypatch.setattr(annotate_mod, "create_engine", lambda _spec: _BoomEngine())
    seg = _write_dual_mjpeg_segment(tmp_path / "fallback_ok", "20261225_100300_000001", 12)
    seg_dir = seg.directory
    assert seg_dir is not None

    updates: list[SegmentUpdate] = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    plan = build_segment_plan(seg, PlanSettings(record_skeleton=True, auto_compare=False))
    try:
        assert finalizer.submit(seg, plan)
        assert finalizer.wait_idle(30.0)
    finally:
        finalizer.close(5.0)

    terms = [u for u in updates if u.status in {"completed", "skipped", "failed", "cancelled"}]
    assert len(terms) == 1
    assert terms[0].status == "failed" and terms[0].error_code == "skeleton_render_failed"
    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "skeleton_render_failed"
    assert Path(payload["front_video_path"]) == seg_dir / "front.mp4"
    assert Path(payload["side_video_path"]) == seg_dir / "side.mp4"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    for view in ("front", "side"):
        mp4 = seg_dir / f"{view}.mp4"
        assert is_h264_mp4(mp4) and first_frame_ok(mp4) and probe_video(mp4).frame_count == 12
