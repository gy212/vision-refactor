# -*- coding: utf-8 -*-
"""录后双路骨架并行渲染与单一转码协调（Issue #92）：并发渲染、单转码名额互斥、资源/单路/前台开录退让、
全阶段单侧失败回滚、关窗取消及 ``RecordingService`` / ``SegmentFinalizer`` 跨线协作。"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.foundation.atomic_io as atomic_io
import core.pose.pair_extract as pair_extract
from core.foundation.tasks import Cancelled, CancelToken
from core.pose import EngineSpec
from core.recording import (
    PostprocessError,
    ProcessingPlan,
    RecordingService,
    RenderSkeleton,
    ResultSpec,
    SegmentFinalizer,
    SegmentMeta,
    SegmentRecorder,
    SegmentUpdate,
    StepContext,
    StepDeps,
    Transcode,
    TranscodeGate,
    dual_segment_steps,
    skeleton_engine,
)
from core.workflows import PlanSettings, build_segment_plan
from tests.segment_doubles import dual_segment, single_segment

ENGINE = skeleton_engine("lite", False)


def _fix_abundant_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """并发测试固定充足 CPU/内存，避免受宿主机瞬时负载或 CI 容器配额影响。"""
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: 8)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: 8.0)


def _dual_ctx(
    tmp_path: Path,
    *,
    foreground_recording=None,
    transcode_gate: TranscodeGate | None = None,
) -> StepContext:
    sources = {}
    for view in ("front", "side"):
        p = tmp_path / f"{view}.mp4"
        p.write_bytes(f"raw-{view}".encode())
        sources[view] = p
    kwargs: dict = {}
    if foreground_recording is not None:
        kwargs["foreground_recording"] = foreground_recording
    if transcode_gate is not None:
        kwargs["transcode_gate"] = transcode_gate
    return StepContext(
        "record_dual",
        tmp_path,
        ("front", "side"),
        sources,
        {"front": 12, "side": 12},
        {},
        threading.Event(),
        lambda *_a: None,
        **kwargs,
    )


def _transcode_mp4(path: Path, _stop: threading.Event) -> Path:
    out = path.with_suffix(".mp4")
    out.write_bytes(path.read_bytes())
    if path != out:
        path.unlink()
    return out


def _skeleton_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.is_alive() and "skeleton-render" in t.name]


def test_parallel_dual_render_serializes_transcode_and_validates_in_view_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空闲且资源充足时双路并行渲染，但二次转码严格互斥，校验按确定视角顺序执行。"""
    _fix_abundant_resources(monkeypatch)
    ctx = _dual_ctx(tmp_path)
    barrier = threading.Barrier(2, timeout=3.0)
    lock = threading.Lock()
    active_render = max_render = 0
    active_transcode = max_transcode = 0
    validated: list[str] = []
    seen_engines: list[EngineSpec] = []

    def render(source: Path, target: Path, engine: EngineSpec, _cancel: CancelToken) -> Path:
        nonlocal active_render, max_render
        with lock:
            active_render += 1
            max_render = max(max_render, active_render)
            seen_engines.append(engine)
        try:
            barrier.wait()
            actual = target.with_suffix(".avi")
            actual.write_bytes(f"skel-{source.stem}".encode())
            return actual
        finally:
            with lock:
                active_render -= 1

    def transcode(path: Path, _stop: threading.Event) -> Path:
        nonlocal active_transcode, max_transcode
        with lock:
            active_transcode += 1
            max_transcode = max(max_transcode, active_transcode)
        try:
            time.sleep(0.05)
            out = path.with_suffix(".mp4")
            out.write_bytes(path.read_bytes() + b"-h264")
            path.unlink()
            return out
        finally:
            with lock:
                active_transcode -= 1

    def validator(path: Path) -> bool:
        validated.append(path.name)
        return path.is_file()

    hands_engine = skeleton_engine("full", True)
    step = RenderSkeleton(hands_engine, render=render, transcode=transcode, validator=validator)
    assert step.run(ctx, CancelToken()) is None

    assert max_render == 2
    assert max_transcode == 1
    assert validated == ["front.skeleton.mp4", "side.skeleton.mp4"]
    assert seen_engines == [hands_engine, hands_engine]
    assert (tmp_path / "front.mp4").read_bytes() == b"skel-front-h264"
    assert (tmp_path / "side.mp4").read_bytes() == b"skel-side-h264"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.mp4", "side.mp4"]
    assert not _skeleton_threads()


@pytest.mark.parametrize(("cpus", "mem_gb"), [(1, 8.0), (8, 0.5)])
def test_low_resource_falls_back_to_sequential_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpus: int, mem_gb: float
) -> None:
    """CPU 不足或可用物理内存低于阈值时自动回退顺序执行，不并行拉起双引擎。"""
    monkeypatch.setattr(pair_extract, "process_available_cpus", lambda: cpus)
    monkeypatch.setattr(pair_extract, "available_memory_gb", lambda: mem_gb)
    ctx = _dual_ctx(tmp_path)
    caller_ident = threading.get_ident()
    render_order: list[tuple[str, int]] = []
    active = max_active = 0

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        render_order.append((source.stem, threading.get_ident()))
        time.sleep(0.02)
        actual = target.with_suffix(".avi")
        actual.write_bytes(f"seq-{source.stem}".encode())
        active -= 1
        return actual

    step = RenderSkeleton(
        ENGINE, render=render, transcode=_transcode_mp4, validator=lambda p: p.is_file()
    )
    assert step.run(ctx, CancelToken()) is None

    assert max_active == 1
    assert render_order == [("front", caller_ident), ("side", caller_ident)]
    assert (tmp_path / "front.mp4").read_bytes() == b"seq-front"
    assert (tmp_path / "side.mp4").read_bytes() == b"seq-side"


def test_single_view_runs_sequentially_on_caller_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """单路即使宿主机资源充足也直接顺序执行，不派生并行工作线程。"""
    _fix_abundant_resources(monkeypatch)
    src = tmp_path / "front.mp4"
    src.write_bytes(b"raw")
    ctx = StepContext(
        "record_single",
        tmp_path,
        ("front",),
        {"front": src},
        {"front": 6},
        {},
        threading.Event(),
        lambda *_a: None,
    )
    caller_ident = threading.get_ident()
    seen_threads: list[int] = []

    def render(_source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        seen_threads.append(threading.get_ident())
        actual = target.with_suffix(".avi")
        actual.write_bytes(b"single-skel")
        return actual

    step = RenderSkeleton(
        ENGINE, render=render, transcode=_transcode_mp4, validator=lambda p: p.is_file()
    )
    assert step.run(ctx, CancelToken()) is None
    assert seen_threads == [caller_ident]
    assert src.read_bytes() == b"single-skel"


def test_build_segment_plan_preserves_hands_toggle_and_raw_modes() -> None:
    """手部开关透传到 RenderSkeleton；关闭骨架时无骨架步骤。"""
    seg = SimpleNamespace(multi=True, ref=SimpleNamespace(meta=SimpleNamespace(context=None)))
    hands_plan = build_segment_plan(
        seg,
        PlanSettings(
            record_skeleton=True, auto_compare=False, pose_variant="full", enable_hands=True
        ),
    )
    render_step = next(s for s in hands_plan.steps if isinstance(s, RenderSkeleton))
    assert render_step.engine == skeleton_engine("full", True)

    plain_dual = build_segment_plan(seg, PlanSettings(record_skeleton=False, auto_compare=True))
    assert not any(isinstance(s, RenderSkeleton) for s in plain_dual.steps)


def test_foreground_recording_forces_sequential_render_and_yields_before_transcode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """前台开录时：回退顺序渲染且在进入二次转码前退让，前台结束后立即恢复。"""
    _fix_abundant_resources(monkeypatch)
    recording = threading.Event()
    recording.set()
    front_rendered = threading.Event()
    transcode_started = threading.Event()
    render_order: list[str] = []
    done = threading.Event()
    errors: list[BaseException] = []

    ctx = _dual_ctx(tmp_path, foreground_recording=recording.is_set)

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        render_order.append(source.stem)
        actual = target.with_suffix(".avi")
        actual.write_bytes(f"fg-{source.stem}".encode())
        if source.stem == "front":
            front_rendered.set()
        return actual

    def transcode(path: Path, stop: threading.Event) -> Path:
        assert not recording.is_set(), "前台录像期间不得进入二次转码"
        transcode_started.set()
        return _transcode_mp4(path, stop)

    step = RenderSkeleton(
        ENGINE, render=render, transcode=transcode, validator=lambda p: p.is_file()
    )

    def worker() -> None:
        try:
            step.run(ctx, CancelToken())
        except BaseException as exc:  # pragma: no cover - 仅失败诊断
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert front_rendered.wait(2.0)
        assert not transcode_started.wait(0.12)
        assert render_order == ["front"]
        recording.clear()
        assert done.wait(3.0)
    finally:
        recording.clear()
        thread.join(2.0)

    assert not errors
    assert render_order == ["front", "side"]
    assert (tmp_path / "front.mp4").read_bytes() == b"fg-front"
    assert (tmp_path / "side.mp4").read_bytes() == b"fg-side"


def test_mid_render_foreground_recording_yields_transcode_and_cancels_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """并行渲染途中前台开录时，两路渲染完毕后在转码闸门前退让；取消时立即唤醒清理不死锁。"""
    _fix_abundant_resources(monkeypatch)
    recording = threading.Event()
    both_rendering = threading.Barrier(2, timeout=3.0)
    both_done_render = threading.Barrier(2, timeout=3.0)
    waiting_at_gate = threading.Event()
    transcode_called = threading.Event()
    token = CancelToken()
    ctx = _dual_ctx(tmp_path, foreground_recording=recording.is_set)

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        both_rendering.wait()
        recording.set()
        actual = target.with_suffix(".avi")
        actual.write_bytes(f"mid-{source.stem}".encode())
        if both_done_render.wait() == 0:
            waiting_at_gate.set()
        return actual

    def transcode(path: Path, stop: threading.Event) -> Path:
        transcode_called.set()
        return _transcode_mp4(path, stop)

    step = RenderSkeleton(
        ENGINE, render=render, transcode=transcode, validator=lambda p: p.is_file()
    )
    outcome: list[BaseException] = []
    finished = threading.Event()

    def worker() -> None:
        try:
            step.run(ctx, token)
        except BaseException as exc:
            outcome.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert waiting_at_gate.wait(2.0)
        assert not transcode_called.wait(0.12)
        t0 = time.monotonic()
        token.cancel("app_close")
        ctx.transcode_gate.notify()
        assert finished.wait(1.0)
        assert time.monotonic() - t0 < 0.8
    finally:
        token.cancel("cleanup")
        ctx.transcode_gate.notify()
        thread.join(2.0)

    assert len(outcome) == 1 and isinstance(outcome[0], Cancelled)
    assert not transcode_called.is_set()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.mp4", "side.mp4"]
    assert (tmp_path / "front.mp4").read_bytes() == b"raw-front"
    assert (tmp_path / "side.mp4").read_bytes() == b"raw-side"
    assert not _skeleton_threads()


@pytest.mark.parametrize(
    ("failure_stage", "expected_stage_text"),
    [
        ("render", "渲染阶段"),
        ("transcode_exc", "转码阶段"),
        ("transcode_avi", "转码阶段"),
        ("transcode_none", "转码阶段"),
        ("validate", "校验阶段"),
        ("commit", "替换阶段"),
    ],
)
def test_single_side_failure_rolls_back_all_views_and_reports_view_and_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
    expected_stage_text: str,
) -> None:
    """任一侧在渲染/转码(异常、回退AVI、返回None)/校验/替换失败时，取消同组、清理全部临时件并保住双路原片。"""
    _fix_abundant_resources(monkeypatch)
    ctx = _dual_ctx(tmp_path)
    front_in_transcode = threading.Event()
    front_cancelled = threading.Event()

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        actual = target.with_suffix(".avi")
        actual.write_bytes(f"temp-{source.stem}".encode())
        if source.stem == "side" and failure_stage == "render":
            assert front_in_transcode.wait(2.0)
            raise RuntimeError("侧面推理崩了")
        return actual

    def transcode(path: Path, stop: threading.Event) -> Path | None:
        if path.stem.startswith("front") and failure_stage == "render":
            front_in_transcode.set()
            if stop.wait(2.0):
                front_cancelled.set()
                raise InterruptedError("sibling failed")
            raise AssertionError("正面转码未收到同组取消信号")
        if path.stem.startswith("side"):
            if failure_stage == "transcode_exc":
                raise RuntimeError("ffmpeg 崩溃")
            if failure_stage == "transcode_avi":
                return path  # 模拟 ffmpeg 失败回退 AVI：必须拒绝交付
            if failure_stage == "transcode_none":
                return None
        return _transcode_mp4(path, stop)

    def validator(path: Path) -> bool:
        if failure_stage == "validate" and path.stem.startswith("side"):
            return False
        return path.is_file()

    if failure_stage == "commit":
        real_replace = atomic_io.os.replace

        def flaky_replace(src, dst) -> None:
            if Path(src).name == "side.mp4":
                raise PermissionError(13, "side locked", str(src), str(dst))
            real_replace(src, dst)

        monkeypatch.setattr(atomic_io.os, "replace", flaky_replace)
        monkeypatch.setattr(atomic_io, "REPLACE_RETRIES", 0)

    step = RenderSkeleton(ENGINE, render=render, transcode=transcode, validator=validator)
    with pytest.raises(PostprocessError) as exc_info:
        step.run(ctx, CancelToken())

    msg = str(exc_info.value)
    assert exc_info.value.code == "skeleton_render_failed"
    assert "侧面" in msg and expected_stage_text in msg and "已保留原始录像" in msg
    if failure_stage == "render":
        assert front_cancelled.is_set()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["front.mp4", "side.mp4"]
    assert (tmp_path / "front.mp4").read_bytes() == b"raw-front"
    assert (tmp_path / "side.mp4").read_bytes() == b"raw-side"
    assert ctx.videos == {}
    assert not _skeleton_threads()


def test_finalizer_shares_single_transcode_slot_across_lanes_and_back_to_back_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SegmentFinalizer 在 io 初次转码与 analysis 骨架二次转码间共用单一转码名额，连跑两段无泄漏。"""
    _fix_abundant_resources(monkeypatch)
    lock = threading.Lock()
    active_transcodes = max_transcodes = 0
    seg1_skel_in_transcode = threading.Event()
    release_seg1_skel = threading.Event()
    seg2_io_attempted = threading.Event()
    updates: list[SegmentUpdate] = []

    def shared_transcode(path: Path, _stop: threading.Event) -> Path:
        nonlocal active_transcodes, max_transcodes
        with lock:
            active_transcodes += 1
            max_transcodes = max(max_transcodes, active_transcodes)
        try:
            if (
                path.parent.name == "seg1"
                and ".skeleton." in path.name
                and not seg1_skel_in_transcode.is_set()
            ):
                seg1_skel_in_transcode.set()
                assert release_seg1_skel.wait(3.0)
            else:
                time.sleep(0.03)
            out = path.with_suffix(".mp4")
            out.write_bytes(path.read_bytes() + b"|mp4")
            if path != out:
                path.unlink()
            return out
        finally:
            with lock:
                active_transcodes -= 1

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        actual = target.with_suffix(".avi")
        actual.write_bytes(source.read_bytes() + b"|skel")
        return actual

    def make_segment_and_plan(seg_id: str, *, record_skeleton: bool):
        seg_dir = tmp_path / seg_id
        seg_dir.mkdir(parents=True)
        front = seg_dir / "front.avi"
        side = seg_dir / "side.avi"
        front.write_bytes(f"{seg_id}-front".encode())
        side.write_bytes(f"{seg_id}-side".encode())
        seg = dual_segment(seg_id, seg_dir, front, side)
        deps = StepDeps(transcode=shared_transcode, video_validator=lambda p: p.is_file())
        skel = (
            RenderSkeleton(
                ENGINE, render=render, transcode=shared_transcode, validator=lambda p: p.is_file()
            )
            if record_skeleton
            else None
        )
        steps = dual_segment_steps(
            record_skeleton=record_skeleton, auto_compare=False, deps=deps, skeleton=skel
        )
        return seg, ProcessingPlan(
            steps, result=ResultSpec(record_skeleton=record_skeleton, auto_compare=False)
        )

    def on_update(update: SegmentUpdate) -> None:
        updates.append(update)
        if update.segment_id == "seg2" and update.status == "transcoding":
            seg2_io_attempted.set()

    finalizer = SegmentFinalizer(on_update=on_update)
    try:
        seg1, plan1 = make_segment_and_plan("seg1", record_skeleton=True)
        seg2, plan2 = make_segment_and_plan("seg2", record_skeleton=False)
        assert finalizer.submit(seg1, plan1)
        assert seg1_skel_in_transcode.wait(3.0)
        assert finalizer.submit(seg2, plan2)
        assert seg2_io_attempted.wait(3.0)
        time.sleep(0.08)
        with lock:
            assert active_transcodes == 1
        release_seg1_skel.set()
        assert finalizer.wait_idle(5.0)
    finally:
        release_seg1_skel.set()
        finalizer.close(2.0)

    assert max_transcodes == 1
    terminals = {
        u.segment_id: u.status for u in updates if u.status in {"skipped", "failed", "cancelled"}
    }
    assert terminals == {"seg1": "skipped", "seg2": "skipped"}
    seg1_dir = tmp_path / "seg1"
    assert sorted(p.name for p in seg1_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert (seg1_dir / "front.mp4").read_bytes() == b"seg1-front|skel|mp4"
    assert (seg1_dir / "side.mp4").read_bytes() == b"seg1-side|skel|mp4"
    seg2_dir = tmp_path / "seg2"
    assert sorted(p.name for p in seg2_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert (seg2_dir / "front.mp4").read_bytes() == b"seg2-front|mp4"
    assert (seg2_dir / "side.mp4").read_bytes() == b"seg2-side|mp4"
    assert not _skeleton_threads()


def test_finalizer_close_cancels_parallel_skeleton_and_unblocks_finish_on_close_single(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """关窗取消并回收双路骨架任务，同时释放转码名额让 finish_on_close 单摄转码顺利收尾。"""
    _fix_abundant_resources(monkeypatch)
    seg_dir = tmp_path / "seg_close"
    seg_dir.mkdir(parents=True)
    front = seg_dir / "front.mp4"
    side = seg_dir / "side.mp4"
    front.write_bytes(b"orig-front")
    side.write_bytes(b"orig-side")
    single_avi = tmp_path / "single.avi"
    single_avi.write_bytes(b"single-raw")

    dual_holding_gate = threading.Event()
    single_finished = threading.Event()
    updates: list[SegmentUpdate] = []

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        actual = target.with_suffix(".avi")
        actual.write_bytes(f"part-{source.stem}".encode())
        return actual

    def transcode(path: Path, stop: threading.Event) -> Path:
        if path.parent == seg_dir and ".skeleton." in path.name:
            dual_holding_gate.set()
            if stop.wait(5.0):
                raise InterruptedError("app_close")
            raise AssertionError("双路骨架转码未收到关窗取消")
        if path == single_avi:
            out = _transcode_mp4(path, stop)
            single_finished.set()
            return out
        return path

    seg = dual_segment("seg_close", seg_dir, front, side)
    deps = StepDeps(transcode=transcode, video_validator=lambda p: p.is_file())
    skel = RenderSkeleton(ENGINE, render=render, transcode=transcode)
    steps = dual_segment_steps(record_skeleton=True, auto_compare=False, deps=deps, skeleton=skel)
    dual_plan = ProcessingPlan(steps, result=ResultSpec(record_skeleton=True, auto_compare=False))
    single_plan = ProcessingPlan((Transcode(transcode),), finish_on_close=True)

    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, dual_plan)
        assert dual_holding_gate.wait(3.0)
        assert finalizer.submit(single_segment("single_ok", single_avi), single_plan)
        time.sleep(0.05)
        assert not single_finished.is_set()
        assert finalizer.close(2.0)
    finally:
        finalizer.close(1.0)

    assert single_finished.is_set()
    assert (tmp_path / "single.mp4").read_bytes() == b"single-raw"
    terminal = [
        u
        for u in updates
        if u.segment_id == "seg_close"
        and u.status in {"cancelled", "failed", "skipped", "completed"}
    ]
    assert len(terminal) == 1
    assert terminal[0].status == "cancelled" and terminal[0].error_code == "app_closing"
    assert sorted(p.name for p in seg_dir.iterdir()) == ["front.mp4", "result.json", "side.mp4"]
    assert front.read_bytes() == b"orig-front"
    assert side.read_bytes() == b"orig-side"
    assert not _skeleton_threads()


def test_recording_service_end_to_end_skeleton_yields_during_second_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端：RecordingService 首段骨架成片期间启动次段录像时退让转码，次段结束后立即完成。"""
    _fix_abundant_resources(monkeypatch)
    seg1_rendering = threading.Event()
    both_rendering = threading.Barrier(2, timeout=3.0)
    release_seg1_render = threading.Event()
    seg1_transcode_started = threading.Event()
    seg1_done = threading.Event()
    updates: list[SegmentUpdate] = []

    class StubWriter:
        def __init__(self, path: Path) -> None:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(b"stub-raw")

        def write(self, _frame) -> None:
            pass

        def release(self) -> None:
            pass

    def render(source: Path, target: Path, _engine: EngineSpec, _cancel: CancelToken) -> Path:
        if both_rendering.wait() == 0:
            seg1_rendering.set()
        assert release_seg1_render.wait(3.0)
        actual = target.with_suffix(".avi")
        actual.write_bytes(b"stub-skel")
        return actual

    def transcode(path: Path, stop: threading.Event) -> Path:
        if ".skeleton." in path.name:
            seg1_transcode_started.set()
            return _transcode_mp4(path, stop)
        return path

    def plan_for(_segment) -> ProcessingPlan:
        deps = StepDeps(transcode=transcode, video_validator=lambda p: p.is_file())
        skel = RenderSkeleton(
            ENGINE, render=render, transcode=transcode, validator=lambda p: p.is_file()
        )
        steps = dual_segment_steps(
            record_skeleton=True, auto_compare=False, deps=deps, skeleton=skel
        )
        return ProcessingPlan(steps, result=ResultSpec(record_skeleton=True, auto_compare=False))

    def on_update(update: SegmentUpdate) -> None:
        updates.append(update)
        if update.status == "skipped":
            seg1_done.set()

    finalizer = SegmentFinalizer(on_update=on_update)
    service = RecordingService(
        finalizer,
        plan_for=plan_for,
        recorder=SegmentRecorder(lambda p, _fps, _size, _rot: (StubWriter(p), Path(p), "fake")),
    )
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    try:
        service.begin_session({"front": (16, 16), "side": (16, 16)}, 30.0)
        assert service.start(SegmentMeta(tmp_path / "rec"))
        service.write({"front": frame, "side": frame})
        service.finish()
        assert seg1_rendering.wait(3.0)
        # 首段正在渲染骨架时，前台开启第二段录像
        assert service.start(SegmentMeta(tmp_path / "rec"))
        assert service.state == "recording"
        release_seg1_render.set()
        assert not seg1_transcode_started.wait(0.15)
        # 结束第二段录像（discard）→ 前台恢复 idle，首段骨架二次转码立即放行完成
        service.finish(discard=True)
        assert seg1_done.wait(3.0)
        assert seg1_transcode_started.is_set()
    finally:
        release_seg1_render.set()
        service.close_session()
        finalizer.close(2.0)

    assert any(u.status == "skipped" for u in updates)
    assert not _skeleton_threads()


def test_transcode_gate_yield_does_not_block_non_yielding_waiter_and_validates_args() -> None:
    """退让等待者不占用转码名额，不阻塞无需退让的初次转码；非法轮询间隔立即失败。"""
    with pytest.raises(ValueError):
        TranscodeGate(poll_interval_s=0)
    with pytest.raises(TypeError):
        TranscodeGate(poll_interval_s=True)  # type: ignore[arg-type]

    gate = TranscodeGate(poll_interval_s=0.01)
    fg_active = threading.Event()
    fg_active.set()
    yielding_entered = threading.Event()
    yielding_done = threading.Event()
    non_yielding_done = threading.Event()

    def yielding_worker() -> None:
        with gate.acquire(yield_while=fg_active.is_set):
            yielding_entered.set()
        yielding_done.set()

    t1 = threading.Thread(target=yielding_worker)
    t1.start()
    try:
        time.sleep(0.05)
        assert not yielding_entered.is_set()
        with gate.acquire():
            non_yielding_done.set()
        assert non_yielding_done.is_set()
        assert not yielding_entered.is_set()
        fg_active.clear()
        assert yielding_done.wait(1.0)
        assert yielding_entered.is_set()
    finally:
        fg_active.clear()
        t1.join(1.0)
