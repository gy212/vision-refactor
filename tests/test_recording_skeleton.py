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
