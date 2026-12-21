# -*- coding: utf-8 -*-
"""模板预览帧号精度分离、后台顺读核对、代次取消与长视频耗时回归测试。"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from apps.tk.controllers import template_preview as tp_mod
from apps.tk.controllers.template_builder import TemplateBuilderController
from apps.tk.controllers.template_preview import (
    NUDGE_DELTAS,
    PreviewFrame,
    TemplatePreviewSession,
    format_preview_title,
)
from core.foundation import CancelToken
from core.media import (
    DecodeOptions,
    VideoMeta,
    VideoSource,
    ffmpeg_executable,
    iter_frames_at,
    open_video,
)
from tests.tk_headless_doubles import (
    FakeWidget,
    HeadlessTclError,
    isolated_fake_tk_views,
    make_fake_tk,
)


def _encode_frame(idx: int, w: int = 64, h: int = 48, out: np.ndarray | None = None) -> np.ndarray:
    img = out if out is not None else np.empty((h, w, 3), dtype=np.uint8)
    img.fill(16)
    bw, bh = w // 4, h // 3
    for bit in range(12):
        if (idx >> bit) & 1:
            row, col = divmod(bit, 4)
            img[row * bh : (row + 1) * bh, col * bw : (col + 1) * bw] = 240
    return img


def _decode_frame(img: np.ndarray) -> int:
    h, w = img.shape[:2]
    bw, bh = w // 4, h // 3
    px, py = max(1, bw // 8), max(1, bh // 8)
    val = 0
    for bit in range(12):
        row, col = divmod(bit, 4)
        patch = img[row * bh + py : (row + 1) * bh - py, col * bw + px : (col + 1) * bw - px]
        if float(patch.mean()) > 128.0:
            val |= 1 << bit
    return val


def _write_h264(
    path: Path,
    count: int,
    *,
    w: int = 64,
    h: int = 48,
    fps: int = 30,
    vf: str | None = None,
    crf: int = 18,
    gop: int = 24,
    preset: str = "medium",
) -> Path:
    cmd = [ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "rawvideo"]
    cmd += ["-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if vf:
        cmd += ["-vf", vf, "-fps_mode", "passthrough", "-video_track_timescale", str(fps)]
    cmd += ["-c:v", "libx264", "-preset", preset, "-pix_fmt", "yuv420p"]
    cmd += ["-g", str(gop), "-crf", str(crf), str(path)]
    buf = np.empty((h, w, 3), dtype=np.uint8)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx in range(count):
            _encode_frame(idx, w, h, out=buf)
            proc.stdin.write(memoryview(buf))
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg 合成失败 ({path.name}): {err}")
    return path


def _write_mp4v(path: Path, count: int, w: int = 64, h: int = 48, fps: float = 30.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    buf = np.empty((h, w, 3), dtype=np.uint8)
    for idx in range(count):
        _encode_frame(idx, w, h, out=buf)
        writer.write(buf)
    writer.release()
    return path


class _Queue:
    def __init__(self) -> None:
        self.items: list[Any] = []
        self.lock = threading.Lock()

    def post(self, cb: Any) -> None:
        with self.lock:
            self.items.append(cb)

    def drain(self) -> int:
        with self.lock:
            items, self.items = self.items, []
        for cb in items:
            cb()
        return len(items)


class _RecordingView:
    def __init__(self) -> None:
        self.previews: list[dict[str, PreviewFrame]] = []

    def set_running(self, running: bool) -> None: ...

    def set_status(self, text: str) -> None: ...

    def show_progress(self, stage: str, done: int, total: int) -> None: ...

    def on_generated(self, results: list[Any], summary: str) -> None: ...

    def on_cancelled(self) -> None: ...

    def on_failed(self, message: str) -> None: ...

    def on_preview_frames(self, frames: dict[str, PreviewFrame]) -> None:
        self.previews.append(dict(frames))


def _wait_drain(ctrl: TemplateBuilderController, queue: _Queue, timeout: float = 5.0) -> None:
    assert ctrl.wait_preview_idle(timeout)
    queue.drain()


def _confirm_exact(
    ctrl: TemplateBuilderController, view: _RecordingView, queue: _Queue, t_s: float
) -> PreviewFrame:
    res = ctrl.confirm_preview_frames(t_s)["front"]
    if res.status == "confirming":
        _wait_drain(ctrl, queue)
        res = view.previews[-1]["front"]
    assert res.status == "exact"
    return res


@contextmanager
def _session_ctrl(
    **kwargs: Any,
) -> Iterator[tuple[TemplateBuilderController, _RecordingView, _Queue]]:
    view, queue = _RecordingView(), _Queue()
    ctrl = TemplateBuilderController(view, queue.post, **kwargs)
    try:
        yield ctrl, view, queue
    finally:
        ctrl.close()


class _CountingIter:
    def __init__(self, inner: Any = iter_frames_at) -> None:
        self.inner, self.calls, self.lock = inner, [], threading.Lock()

    def __call__(
        self, path: Path, indices: Iterable[int], *, cancel: CancelToken | None = None
    ) -> Iterable[tuple[int, Any]]:
        wanted = [int(i) for i in indices]
        with self.lock:
            self.calls.append((Path(path), wanted))
        yield from self.inner(path, wanted, cancel=cancel)


class _GatedIter:
    """可门控的 ``iter_frames`` 替身：严格响应 ``cancel.wait`` 并统计并发解码上限。"""

    def __init__(self, *, offset_fn: Any = None, block_pred: Any = None) -> None:
        self.cond = threading.Condition()
        self.entered = threading.Event()
        self.active = self.max_active = self.closed_count = 0
        self.records: list[tuple[Path, CancelToken | None, threading.Event]] = []
        self.offset_fn, self.block_pred = offset_fn, block_pred

    def __call__(
        self, path: Path, indices: Iterable[int], *, cancel: CancelToken | None = None
    ) -> Iterable[tuple[int, Any]]:
        target, gate = Path(path), threading.Event()
        with self.cond:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.records.append((target, cancel, gate))
            self.entered.set()
            self.cond.notify_all()
        offset = int(self.offset_fn(target)) if self.offset_fn else 0
        block = True if self.block_pred is None else bool(self.block_pred(target))
        try:
            for idx in indices:
                if block and cancel is not None:
                    while not gate.is_set():
                        if cancel.wait(0.05):
                            cancel.raise_if_cancelled()
                yield int(idx), _encode_frame(int(idx) + offset)
        finally:
            with self.cond:
                self.active -= 1
                self.closed_count += 1

    def wait_count(self, expected: int, timeout: float = 2.0) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: len(self.records) >= expected, timeout)

    def release_all(self) -> None:
        with self.cond:
            gates = [g for _, _, g in self.records]
        for g in gates:
            g.set()

    def last_token(self) -> CancelToken:
        with self.cond:
            tok = self.records[-1][1]
        assert tok is not None
        return tok


class _StubSource:
    def __init__(
        self, path: Path, *, fps: float = 30.0, frame_count: int = 90, empty: bool = False
    ) -> None:
        self.meta = VideoMeta(Path(path), fps, fps, frame_count, 64, 48)
        self.empty = empty

    def read_at(self, index: int) -> np.ndarray | None:
        return None if self.empty else _encode_frame(index)

    def close(self) -> None: ...


class _MetaOverrideSource:
    def __init__(self, path: Path, frame_count: int) -> None:
        self.inner = VideoSource(path, DecodeOptions(), None)
        m = self.inner.meta
        self.meta = VideoMeta(m.path, m.fps, m.fps_reported, frame_count, m.width, m.height)

    def read_at(self, index: int) -> Any:
        return self.inner.read_at(index)

    def close(self) -> None:
        self.inner.close()


@pytest.fixture(scope="module")
def media_samples(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("preview_media")
    dual = base / "dual"
    dual.mkdir()
    return {
        "vfr_72": _write_h264(base / "vfr_72.mp4", 72, vf="setpts=if(gte(N\\,20)\\,(N+1)\\,N)"),
        "vfr_nonzero": _write_h264(
            base / "vfr_nz.mp4", 72, vf="setpts=if(gte(N\\,20)\\,(N+6)\\,(N+5))"
        ),
        "vfr_drop": _write_h264(base / "vfr_drop.mp4", 73, vf="select=not(eq(n\\,10)),setpts=N"),
        "cfr_h264": _write_h264(base / "cfr_h264.mp4", 72),
        "cfr_mp4v": _write_mp4v(base / "cfr_mp4v.mp4", 72),
        "dual_dir": dual,
        "dual_front": _write_h264(dual / "front.mp4", 72, fps=30),
        "dual_side": _write_h264(dual / "side.mp4", 60, fps=25, gop=25),
        "long_60s": _write_h264(
            base / "long_60s.mp4", 1800, w=640, h=480, fps=30, crf=23, gop=30, preset="ultrafast"
        ),
    }


def verify_preview_close_zero_thread_leak(work_dir: Path) -> list[str]:
    """在独立进程中核验关闭控制器后不存在残留 ``template-preview*`` 工作线程。"""
    clip = work_dir / "leak_check.mp4"
    clip.write_bytes(b"v")
    gated = _GatedIter()
    with _session_ctrl(open_source=_StubSource, iter_frames=gated) as (ctrl, _v, _q):
        ctrl.load_single_file(clip, "front")
        ctrl.confirm_preview_frames(1.0)
        assert gated.entered.wait(2.0)
    assert ctrl.wait_preview_idle(2.0) and gated.closed_count == 1
    return [t.name for t in threading.enumerate() if t.name.startswith("template-preview")]


def _make_scheduler_fake_tk() -> tuple[Any, dict[str, tuple[int, Any]], list[str], Any]:
    timers: dict[str, tuple[int, Any]] = {}
    cancelled: list[str] = []
    seq = 0

    class _Widget(FakeWidget):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.bindings: dict[str, list[Any]] = {}

        def bind(self, sequence: str, func: Any, add: str | None = None) -> None:
            if add == "+":
                self.bindings.setdefault(sequence, []).append(func)
            else:
                self.bindings[sequence] = [func]

        def fire(self, sequence: str, event: Any = None) -> None:
            for fn in list(self.bindings.get(sequence, ())):
                fn(event)

        def after(self, ms: int, cb: Any) -> str:
            nonlocal seq
            seq += 1
            tid = f"t-{seq}"
            timers[tid] = (int(ms), cb)
            return tid

        def after_cancel(self, tid: str) -> None:
            cancelled.append(tid)
            timers.pop(tid, None)

        def invoke(self) -> None:
            if str(self.cget("state")) == "disabled":
                return
            if "variable" in self.attrs and "value" in self.attrs:
                self.attrs["variable"].set(self.attrs["value"])
            if self.command is not None:
                self.command()

    def fire_delay(delay_ms: int) -> int:
        due = [tid for tid, (ms, _cb) in list(timers.items()) if ms == delay_ms]
        for tid in due:
            timers.pop(tid)[1]()
        return len(due)

    fake_tk = make_fake_tk(
        HeadlessTclError,
        ttk_overrides={"Scale": _Widget, "Button": _Widget, "Radiobutton": _Widget},
    )
    fake_tk.Toplevel = _Widget
    return fake_tk, timers, cancelled, fire_delay


def test_t1_vfr_repro_and_exact_confirmation(media_samples: dict[str, Path]) -> None:
    vfr = media_samples["vfr_72"]
    with open_video(vfr) as src:
        seq_ref = [f.bgr.copy() for f in src]
    assert [_decode_frame(f) for f in seq_ref] == list(range(72))
    with VideoSource(vfr, DecodeOptions(), None) as vs:
        raw49 = vs.read_at(49)
        assert raw49 is not None and _decode_frame(raw49) == 48

    with _session_ctrl() as (ctrl, view, queue):
        fps = float(ctrl.load_single_file(vfr, "front")["front"].fps)
        assert ctrl.confirm_preview_frames(0.0)["front"].status == "confirming"
        _wait_drain(ctrl, queue)
        assert _decode_frame(view.previews[-1]["front"].bgr) == 0

        t49 = 49.0 / fps
        fast = ctrl.read_preview_frames(t49)["front"]
        fast_title = format_preview_title(fast, fps)
        assert fast.status == "preview" and not fast.exact and not fast.confirming
        assert "快速预览" in fast_title and "未核对" in fast_title and "帧 49（" not in fast_title

        pending = ctrl.confirm_preview_frames(t49)["front"]
        assert pending.status == "confirming" and pending.confirming and not pending.exact
        assert "正在核对帧 49" in format_preview_title(pending, fps)

        _wait_drain(ctrl, queue)
        exact = view.previews[-1]["front"]
        assert exact.status == "exact" and exact.exact and exact.frame_index == 49
        assert format_preview_title(exact, fps) == f"帧 49（{49 / fps:.2f}s，已核对）"
        assert _decode_frame(exact.bgr) == 49 and np.array_equal(exact.bgr, seq_ref[49])


def test_t2_vfr_jumps_prefetch_tight_budget_and_nonzero_pts(media_samples: dict[str, Path]) -> None:
    vfr = media_samples["vfr_72"]
    counter = _CountingIter()
    with _session_ctrl(iter_frames=counter) as (ctrl, view, queue):
        fps = float(ctrl.load_single_file(vfr, "front")["front"].fps)
        for idx in (0, 49, 50, 48, 44, 54, 12, 71):
            res = _confirm_exact(ctrl, view, queue, idx / fps)
            assert res.frame_index == idx and _decode_frame(res.bgr) == idx
            if idx == 49:
                calls_at_49 = len(counter.calls)
                for near in (44, 48, 50, 54):
                    hit = ctrl.confirm_preview_frames(near / fps)["front"]
                    assert hit.status == "exact" and _decode_frame(hit.bgr) == near
                assert len(counter.calls) == calls_at_49

    for key, expected in (
        ("vfr_nonzero", list(range(72))),
        ("vfr_drop", [i for i in range(73) if i != 10]),
    ):
        with _session_ctrl() as (c2, v2, q2):
            fps2 = float(c2.load_single_file(media_samples[key], "front")["front"].fps)
            for idx in (0, 15, 49, len(expected) - 1):
                assert _decode_frame(_confirm_exact(c2, v2, q2, idx / fps2).bgr) == expected[idx]

    tight_counter, tight_out, tight_q = _CountingIter(), [], _Queue()
    with VideoSource(vfr, DecodeOptions(), None) as vs:
        raw0 = vs.read_at(0)
        assert raw0 is not None
        session = TemplatePreviewSession(
            tight_q.post,
            tight_out.append,
            iter_frames=tight_counter,
            max_cache_bytes=int(raw0.nbytes),
            max_cache_entries=24,
        )
        try:
            session.confirm(49.0 / vs.meta.fps, {"front": vs.meta}, {"front": vs})
            assert session.wait_idle(5.0)
            tight_q.drain()
            assert _decode_frame(tight_out[-1]["front"].bgr) == 49
            before = len(tight_counter.calls)
            hit49 = session.confirm(49.0 / vs.meta.fps, {"front": vs.meta}, {"front": vs})["front"]
            assert hit49.status == "exact" and _decode_frame(hit49.bgr) == 49
            assert len(tight_counter.calls) == before
        finally:
            session.close()

    with _session_ctrl(open_source=lambda p: _MetaOverrideSource(p, 80)) as (c3, v3, q3):
        fps3 = float(c3.load_single_file(vfr, "front")["front"].fps)
        tail = _confirm_exact(c3, v3, q3, 71.0 / fps3)
        assert tail.frame_index == 71 and _decode_frame(tail.bgr) == 71


def test_t3_cfr_h264_mp4v_and_dual_fps(media_samples: dict[str, Path]) -> None:
    for key in ("cfr_h264", "cfr_mp4v"):
        with _session_ctrl() as (ctrl, view, queue):
            fps = float(ctrl.load_single_file(media_samples[key], "front")["front"].fps)
            for idx in (0, 35, 10, 71, 22):
                assert _decode_frame(_confirm_exact(ctrl, view, queue, idx / fps).bgr) == idx

    with _session_ctrl() as (ctrl, view, queue):
        ctrl.load_directory(media_samples["dual_dir"])
        ctrl.confirm_preview_frames(1.0)
        _wait_drain(ctrl, queue)
        dual = view.previews[-1]
        assert dual["front"].status == "exact" and _decode_frame(dual["front"].bgr) == 30
        assert dual["side"].status == "exact" and _decode_frame(dual["side"].bgr) == 25


def test_t4_repeat_locate_cache_hit_and_inflight_dedup(media_samples: dict[str, Path]) -> None:
    gated = _GatedIter()
    with _session_ctrl(iter_frames=gated) as (ctrl, view, queue):
        try:
            fps = float(ctrl.load_single_file(media_samples["vfr_72"], "front")["front"].fps)
            t49 = 49.0 / fps
            assert ctrl.confirm_preview_frames(t49)["front"].status == "confirming"
            assert gated.entered.wait(2.0)
            assert ctrl.confirm_preview_frames(t49)["front"].status == "confirming"
            assert len(gated.records) == 1 and not gated.last_token().cancelled
            gated.release_all()
            _wait_drain(ctrl, queue)
            assert len(view.previews) == 1 and _decode_frame(view.previews[0]["front"].bgr) == 49
            hit = ctrl.confirm_preview_frames(t49)["front"]
            assert hit.status == "exact" and _decode_frame(hit.bgr) == 49
            assert len(gated.records) == 1
        finally:
            gated.release_all()


def test_t5_cancel_latest_wins_and_stale_callback_guard(media_samples: dict[str, Path]) -> None:
    gated = _GatedIter()
    with _session_ctrl(iter_frames=gated) as (ctrl, view, queue):

        def start(t_s: float) -> CancelToken:
            gated.entered.clear()
            ctrl.confirm_preview_frames(t_s)
            assert gated.entered.wait(2.0)
            return gated.last_token()

        try:
            fps = float(ctrl.load_single_file(media_samples["vfr_72"], "front")["front"].fps)
            t49, t12 = 49.0 / fps, 12.0 / fps
            tok1 = start(t49)
            assert ctrl.read_preview_frames(t12)["front"].status == "preview" and tok1.cancelled
            gated.release_all()
            _wait_drain(ctrl, queue)
            assert view.previews == []

            tok2 = start(t49)
            prev_len = len(gated.records)
            ctrl.confirm_preview_frames(t12)
            assert tok2.cancelled
            gated.release_all()
            assert gated.wait_count(prev_len + 1)
            gated.release_all()
            _wait_drain(ctrl, queue)
            assert len(view.previews) == 1 and _decode_frame(view.previews[0]["front"].bgr) == 12

            start(t49)
            gated.release_all()
            assert ctrl.wait_preview_idle(5.0) and len(queue.items) == 1
            start(30.0 / fps)
            gated.release_all()
            _wait_drain(ctrl, queue)
            assert len(view.previews) == 2 and view.previews[-1]["front"].frame_index == 30

            tok4 = start(60.0 / fps)
            ctrl.cancel_preview_confirm()
            assert tok4.cancelled
            gated.release_all()
            _wait_drain(ctrl, queue)
            assert view.previews[-1]["front"].frame_index == 30 and gated.max_active <= 1
        finally:
            gated.release_all()


def test_t6_source_switch_view_switch_generate_isolation_and_empty(
    media_samples: dict[str, Path], tmp_path: Path
) -> None:
    video_a, video_b = media_samples["vfr_72"], media_samples["cfr_h264"]
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"x")
    gated = _GatedIter(
        offset_fn=lambda p: 100 if p == video_b else 0, block_pred=lambda p: p == video_a
    )
    with _session_ctrl(
        open_source=lambda p: _StubSource(p, frame_count=0)
        if p == bad
        else VideoSource(p, DecodeOptions(), None),
        create_pair=lambda *_a, **_k: [],
        iter_frames=gated,
    ) as (ctrl, view, queue):
        try:
            assert ctrl.read_preview_frames(0.0) == {} and ctrl.confirm_preview_frames(0.0) == {}
            fps_a = float(ctrl.load_single_file(video_a, "front")["front"].fps)
            ctrl.confirm_preview_frames(20.0 / fps_a)
            assert gated.entered.wait(2.0)
            assert ctrl.preview_busy is True and ctrl.busy is False
            with pytest.raises(ValueError):
                ctrl.load_single_file(bad, "front")
            assert ctrl.metas["front"].path == video_a and not gated.last_token().cancelled

            fps_b = float(ctrl.load_single_file(video_b, "front")["front"].fps)
            assert gated.last_token().cancelled
            gated.release_all()
            assert _decode_frame(_confirm_exact(ctrl, view, queue, 20.0 / fps_b).bgr) == 120
            assert all(
                _decode_frame(p["front"].bgr) != 20
                for p in view.previews
                if p["front"].bgr is not None
            )

            before_calls = len(gated.records)
            ctrl.set_single_view("side")
            queue.drain()
            hit = ctrl.confirm_preview_frames(20.0 / fps_b)
            assert list(hit) == ["side"] and hit["side"].status == "exact"
            assert _decode_frame(hit["side"].bgr) == 120 and len(gated.records) == before_calls
        finally:
            gated.release_all()

    gated_g = _GatedIter()
    with _session_ctrl(
        open_source=_StubSource, create_pair=lambda *_a, **_k: [], iter_frames=gated_g
    ) as (c2, v2, q2):
        try:
            c2.load_single_file(video_a, "front")
            c2.confirm_preview_frames(10.0 / 30.0)
            assert gated_g.entered.wait(2.0)
            gated_g.release_all()
            _wait_drain(c2, q2)
            gated_g.entered.clear()
            c2.confirm_preview_frames(40.0 / 30.0)
            assert gated_g.entered.wait(2.0)
            tok_gen = gated_g.last_token()
            assert (
                c2.start_generate(action_name="直拳", start_s=0.0, end_s=1.0) and tok_gen.cancelled
            )
            while c2.busy:
                threading.Event().wait(0.01)
            _wait_drain(c2, q2)
            calls_after = len(gated_g.records)
            assert c2.confirm_preview_frames(10.0 / 30.0)["front"].status == "exact"
            assert len(gated_g.records) == calls_after
        finally:
            gated_g.release_all()


def test_t7_decode_errors_generator_close_and_thread_cleanup(
    media_samples: dict[str, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    vfr = media_samples["vfr_72"]
    with _session_ctrl(open_source=lambda p: _StubSource(p, frame_count=72, empty=True)) as s1:
        c1, v1, q1 = s1
        c1.load_single_file(vfr, "front")
        assert c1.confirm_preview_frames(49.0 / 30.0)["front"].status == "confirming"
        _wait_drain(c1, q1)
        f1 = v1.previews[-1]["front"]
        assert f1.status == "exact" and _decode_frame(f1.bgr) == 49

    with _session_ctrl(open_source=lambda p: _MetaOverrideSource(p, 100)) as (c2, v2, q2):
        fps = float(c2.load_single_file(vfr, "front")["front"].fps)
        c2.confirm_preview_frames(95.0 / fps)
        _wait_drain(c2, q2)
        miss = v2.previews[-1]["front"]
        assert miss.status == "unavailable" and miss.bgr is None
        assert "无法解码" in format_preview_title(miss, fps)

    def boom_iter(_path: Path, _indices: Iterable[int], *, cancel: CancelToken | None = None):
        raise RuntimeError("boom-decode")

    with _session_ctrl(iter_frames=boom_iter) as (c3, v3, q3), caplog.at_level(logging.WARNING):
        c3.load_single_file(vfr, "front")
        c3.confirm_preview_frames(0.5)
        _wait_drain(c3, q3)
        err = v3.previews[-1]["front"]
        assert err.status == "unavailable" and err.bgr is None
        assert any("boom-decode" in rec.getMessage() for rec in caplog.records)

    assert verify_preview_close_zero_thread_leak(tmp_path) == []


def test_t8_headless_tk_dialog_wiring_and_timers(
    monkeypatch: pytest.MonkeyPatch, media_samples: dict[str, Path], tmp_path: Path
) -> None:
    fake_tk, timers, cancelled, fire_delay = _make_scheduler_fake_tk()
    queue, photos = _Queue(), []
    with isolated_fake_tk_views(
        monkeypatch,
        fake_tk,
        "apps.tk.views.widgets",
        "apps.tk.views.template_builder_dialog",
        photo_image_factory=lambda pil_img, master=None: photos.append((pil_img.size, master))
        or len(photos),
    ) as (_widgets_mod, tbd_mod):
        monkeypatch.setattr(tbd_mod.messagebox, "askyesno", lambda *_a, **_k: True)
        dialog = tbd_mod.TemplateBuilderDialog(
            fake_tk.Toplevel(),
            queue.post,
            controller_factory=lambda v, p: TemplateBuilderController(
                v, p, create_pair=lambda *_a, **_k: [], out_dir=tmp_path / "tpls"
            ),
        )
        assert tuple(NUDGE_DELTAS) == (-5, -1, 1, 5)
        dialog.load_directory(media_samples["dual_dir"])
        slot = dialog.preview_panel.slots["front"]
        assert "正在核对帧 0" in slot.title_var.get()
        _wait_drain(dialog.controller, queue)
        assert slot.title_var.get().endswith("已核对）") and photos

        dialog.start_scale.fire("<ButtonPress-1>")
        dialog.start_scale.command("1.0")
        delays = [ms for ms, _ in timers.values()]
        assert 30 in delays and 200 not in delays
        assert fire_delay(30) == 1
        assert "快速预览" in slot.title_var.get() and "未核对" in slot.title_var.get()
        assert "帧 30（" not in slot.title_var.get()

        dialog.start_scale.fire("<ButtonRelease-1>")
        assert "正在核对帧 30" in slot.title_var.get()
        _wait_drain(dialog.controller, queue)
        assert "帧 30（" in slot.title_var.get() and "已核对" in slot.title_var.get()

        dialog.start_scale.fire("<KeyRelease>")
        assert not timers
        dialog.start_scale.command("0.5")
        assert {ms for ms, _ in timers.values()} == {30, 200}
        dialog.start_scale.fire("<KeyRelease>")
        assert not timers and "正在核对帧 15" in slot.title_var.get()
        _wait_drain(dialog.controller, queue)

        dialog.start_scale.command("0.2")
        assert fire_delay(200) == 1 and "正在核对" in slot.title_var.get()
        _wait_drain(dialog.controller, queue)

        dialog.nudge_buttons[("start", 5)].invoke()
        assert "帧 11（" in slot.title_var.get() and "已核对" in slot.title_var.get()
        dialog.range_panel.widgets[1].invoke()
        assert dialog.anchor_var.get() == "end" and "正在核对" in slot.title_var.get()
        _wait_drain(dialog.controller, queue)

        dialog.start_scale.command("0.4")
        assert timers
        dialog.set_running(True)
        before_title = slot.title_var.get()
        dialog.start_scale.fire("<ButtonRelease-1>")
        dialog.start_scale.fire("<KeyRelease>")
        dialog.start_scale.command("0.8")
        assert not timers and slot.title_var.get() == before_title

        dialog.set_running(False)
        dialog.action_name_var.set("直拳")
        dialog.start_scale.command("0.6")
        dialog.start_generate()
        assert not timers
        while dialog.controller.busy:
            threading.Event().wait(0.01)
        _wait_drain(dialog.controller, queue)

        dialog.start_scale.command("0.7")
        assert timers
        dialog.close()
        assert not timers and cancelled and not dialog.is_open()
        queue.drain()


def test_t9_long_video_confirm_timing_and_cancel(media_samples: dict[str, Path]) -> None:
    with _session_ctrl() as (ctrl, view, queue):
        fps = float(ctrl.load_single_file(media_samples["long_60s"], "front")["front"].fps)
        t0 = time.perf_counter()
        pending = ctrl.confirm_preview_frames(1799.0 / fps)["front"]
        dispatch_ms = (time.perf_counter() - t0) * 1000.0
        assert pending.status == "confirming" and dispatch_ms < 100.0

        t1 = time.perf_counter()
        _wait_drain(ctrl, queue, timeout=10.0)
        confirm_ms = (time.perf_counter() - t1) * 1000.0
        exact = view.previews[-1]["front"]
        assert exact.status == "exact" and exact.frame_index == 1799
        assert _decode_frame(exact.bgr) == 1799 and confirm_ms < 5000.0

        hits = []
        for idx in (1799, 1798, 1794):
            th = time.perf_counter()
            hit = ctrl.confirm_preview_frames(idx / fps)["front"]
            hits.append((time.perf_counter() - th) * 1000.0)
            assert hit.status == "exact" and _decode_frame(hit.bgr) == idx
        assert max(hits) < 5.0

        ctrl.confirm_preview_frames(1500.0 / fps)
        tc = time.perf_counter()
        ctrl.cancel_preview_confirm()
        assert ctrl.wait_preview_idle(2.0)
        cancel_ms = (time.perf_counter() - tc) * 1000.0
        assert cancel_ms < 500.0
        print(
            f"LONG_VIDEO_BENCH: dispatch={dispatch_ms:.2f}ms confirm_1799={confirm_ms:.1f}ms "
            f"nudge_hits={[round(x, 3) for x in hits]}ms cancel_exit={cancel_ms:.1f}ms"
        )


def test_t10_worker_exit_gap_confirm_not_orphaned(monkeypatch: pytest.MonkeyPatch) -> None:
    src = _StubSource(Path("/tmp/gap.mp4"), frame_count=100)
    metas, sources = {"front": src.meta}, {"front": src}
    real_lock, factory = threading.Lock, {"cls": threading.Lock}
    monkeypatch.setattr(
        tp_mod, "threading", SimpleNamespace(Lock=lambda: factory["cls"](), Event=threading.Event)
    )
    for stop_exit in (1, 2):
        at_gap, resume, queue, delivered = threading.Event(), threading.Event(), _Queue(), []
        lock, state = real_lock(), {"tid": 0, "exits": 0}

        class _GapLock:
            def __enter__(self) -> _GapLock:
                lock.acquire()
                return self

            def __exit__(self, *_a: Any) -> None:
                lock.release()
                if state["tid"] == threading.get_ident():
                    state["exits"] += 1
                    if state["exits"] == stop_exit:
                        at_gap.set()
                        assert resume.wait(3.0)

        def post(cb: Any) -> None:
            queue.post(cb)
            state["tid"] = state["tid"] or threading.get_ident()

        factory["cls"] = _GapLock
        sess = TemplatePreviewSession(
            post,
            lambda f: delivered.append(f["front"].frame_index),
            iter_frames=lambda _p, idxs, *, cancel=None: ((i, _encode_frame(i)) for i in idxs),
        )
        try:
            sess.confirm(10.0 / 30.0, metas, sources)
            deadline = time.monotonic() + 3.0
            while not at_gap.is_set() and sess.busy and time.monotonic() < deadline:
                threading.Event().wait(0.002)
            assert stop_exit != 1 or at_gap.is_set()
            assert sess.confirm(50.0 / 30.0, metas, sources)["front"].status == "confirming"
            resume.set()
            assert sess.wait_idle(2.0)
            queue.drain()
            assert delivered == [50]
            assert sess.confirm(50.0 / 30.0, metas, sources)["front"].status == "exact"
        finally:
            resume.set()
            sess.close()
