"""``main`` CLI：摄像头或视频文件的实时骨架预览与导出，逐帧处理都经 ``core.live.SessionRunner``。

- 默认：顺序 VIDEO 推理；``--workers`` > 1 时并行推理（摄像头满则丢帧，视频保序）。
- ``--realtime-latest-frame``：采集与推理分线程、推理只取最新帧，结束时打印延迟与吞吐指标（冒烟用）。
- 导出经媒体层统一输出为 H.264 MP4 到 ``--out``：视频文件逐帧写叠加帧；摄像头先按真实时间录原始画面，
  会话结束后再画骨架写成 ``--out``（D-26）。按 ``q`` 退出预览窗口。

Run (camera):  .venv\\Scripts\\python.exe apps/main.py
Run (video):   .venv\\Scripts\\python.exe apps/main.py --source demo.mp4 --out out.mp4
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from collections.abc import Callable, Mapping

import cv2
import numpy as np

from core.foundation import CancelToken
from core.live import (
    CameraInput,
    FrameInput,
    FramePacket,
    SessionConfig,
    SessionEvent,
    SessionOutcome,
    SessionRunner,
    VideoFileInput,
    build_stages,
    camera_session,
    video_session,
)
from core.media import (
    NS_PER_S,
    PRIMARY,
    CameraService,
    CaptureSpec,
    H264VideoWriter,
    VideoExportError,
    capture_clock_ns,
    finalize_h264_video,
    open_recording_writer,
    staged_video_path,
)
from core.pose import EngineSpec, annotate_video
from core.recording import SegmentMeta, SegmentRecorder, skeleton_engine

WINDOW_TITLE = "MediaPipe (Video/Camera)"
PARALLEL_TITLE = "MediaPipe (Realtime Parallel)"
SMOKE_TITLE = "MediaPipe (Latest Frame Smoke)"


@dataclass(frozen=True)
class RealtimeLatestFrameMetrics:
    captured_frames: int
    processed_frames: int
    rendered_frames: int
    dropped_frames: int
    capture_fps: float | None
    infer_fps: float | None
    render_fps: float | None
    latency_p90_ms: float | None


class _ServiceCameraInput(CameraInput):
    """CLI 自带一个 ``CameraService``：打开失败或会话结束时连同服务一起幂等关闭。"""

    def __init__(self, service: CameraService, specs: Mapping[str, CaptureSpec]) -> None:
        try:
            stream = service.open_stream(specs)
            super().__init__(stream)
        except BaseException:
            service.close()
            raise
        self._service = service
        self._closed = False

    def close(self, *, keep_warm: bool) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            super().close(keep_warm=False)
        finally:
            self._service.close()


def parse_cli_source(source: str | int | Path) -> CaptureSpec | Path:
    """对 CLI 输入源做唯一一次纯词法分类（不探测当前工作目录文件系统）。"""
    if isinstance(source, bool) or not isinstance(source, (int, str, Path)):
        raise TypeError(f"输入源类型不受支持: {type(source).__name__}")
    if isinstance(source, int):
        return CaptureSpec(source)
    if not str(source).strip():
        raise ValueError("输入源不能为空")
    if isinstance(source, str) and source.isascii() and source.isdigit():
        return CaptureSpec(int(source))
    target = source if isinstance(source, Path) else Path(source)
    if target == Path("."):
        raise ValueError("输入源不能为空")
    return target


def build_session_config(
    source: str | int | Path,
    *,
    pose_variant: str = "full",
    enable_hands: bool = False,
    workers: int = 1,
    delegate: str = "cpu",
) -> SessionConfig:
    """将 CLI 输入源分类一次并冻结为 ``SessionConfig``。"""
    parsed = parse_cli_source(source)
    common = {
        "pose_variant": pose_variant,
        "enable_hands": enable_hands,
        "workers": workers,
        "hud": "cli",
        "delegate": delegate,
    }
    if isinstance(parsed, CaptureSpec):
        return camera_session(
            {PRIMARY: parsed},
            skeleton=True,
            online_match=False,
            smoothing=False,
            loading_raw_preview=False,
            **common,
        )
    return video_session(parsed, **common)


def open_input(config: SessionConfig) -> FrameInput:
    """只消费冻结的 ``SessionConfig`` 打开帧输入，拒绝非配置对象。"""
    if not isinstance(config, SessionConfig):
        raise TypeError(f"open_input 需要 SessionConfig，收到 {type(config).__name__}")
    if config.is_file and config.video_path is not None:
        return VideoFileInput(config.video_path)
    assert config.cameras is not None
    return _ServiceCameraInput(CameraService(), config.cameras)


class CliExport:
    """CLI 的 ``--out`` 导出；``path`` 为空时什么都不做。

    - 视频文件：会话线程经 ``H264VideoWriter`` 逐帧写主路叠加帧，会话结束后 ``finish`` 按需转码校验并
      原子交付 H.264 MP4。
    - 摄像头：录制层的录像线程按真实时间把原始画面录到 ``--out`` 旁的临时文件；会话结束后 ``finish``
      再画骨架并经 ``finalize_h264_video`` 交付 H.264 MP4，校验通过后才删除临时文件，失败时保留它（D-26）。
    """

    def __init__(self, path: str | None, engine: EngineSpec) -> None:
        self._path = Path(path) if path else None
        self._engine = engine
        self._writer: H264VideoWriter | None = None
        self._recorder: SegmentRecorder | None = None
        self._raw: Path | None = None
        self.delivered_path: Path | None = None
        self.error: str | None = None

    def begin_session(
        self,
        sizes: Mapping[str, tuple[int, int]],
        fps: float,
        *,
        feed=None,
        rotation_of: Callable[[str], int] | None = None,
    ) -> None:
        if self._path is None:
            return
        if feed is None:
            self._writer = H264VideoWriter(self._path, fps=fps, size=tuple(sizes["front"]))
            return
        temporary = self._path.with_name(f".{self._path.stem}.raw.avi")
        self._recorder = SegmentRecorder(
            lambda _target, rate, size, rotation: open_recording_writer(
                temporary, fps=rate, size=size, rotation=rotation
            )
        )
        self._recorder.begin_session(sizes, fps, feed=feed, rotation_of=rotation_of)
        if not self._recorder.start_segment(SegmentMeta(self._path.parent), self._confirmed):
            self._recorder.close_session()
            self._recorder = None
            raise RuntimeError("无法开始录制摄像头画面")

    def _confirmed(self, _segment, error: str | None) -> None:
        """开录确认（录制的任务线程）：没能写出首帧时录制端已结束这一段，记下原因。"""
        if error is not None:
            self.error = f"摄像头录像没有开始：{error}"

    def write(self, frames: Mapping[str, np.ndarray]) -> None:
        if self._writer is not None:
            self._writer.write(frames["front"])

    def close_session(self) -> None:
        if self._writer is not None:
            try:
                self._writer.stop_writing()
            except Exception as exc:
                self.error = f"视频导出失败：{exc}"
        if self._recorder is not None:
            finished = self._recorder.close_session()
            self._recorder = None
            view = None if finished is None else finished.views.get("front")
            if self.error is not None:
                return
            if view is None or view.path is None or view.frames <= 0:
                self.error = "摄像头录像没有写出画面"
            elif view.error:
                self.error = f"摄像头录像失败：{view.error}（原始录像保留在 {view.path}）"
            else:
                self._raw = view.path

    def discard(self) -> None:
        """幂等清理未交付的逐帧导出暂存件；绝不删除摄像头原始录像。"""
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.abort()

    def finish(self, progress: bool = True) -> None:
        """会话结束后交付最终 H.264 MP4（视频文件转码提交，摄像头画骨架后转码提交）。"""
        writer, self._writer = self._writer, None
        if writer is not None:
            self._finish_file(writer)
            return
        raw, self._raw = self._raw, None
        if raw is None or self._path is None:
            return
        self._finish_camera(raw, progress=progress)

    def _finish_file(self, writer: H264VideoWriter) -> None:
        if self.error is not None:
            writer.abort()
            return
        try:
            exported = writer.close()
        except (VideoExportError, OSError) as exc:
            self.error = f"视频导出失败：{exc}"
            return
        self.delivered_path = exported.path

    def _finish_camera(self, raw: Path, *, progress: bool) -> None:
        assert self._path is not None

        def report(done: int, total: int) -> None:
            if progress:
                print(f"\r骨架成片 {done}/{total}", end="", flush=True)

        try:
            with staged_video_path(self._path) as work:
                try:
                    actual, codec, frames = annotate_video(raw, work, self._engine, progress=report)
                finally:
                    if progress:
                        print()
                exported = finalize_h264_video(actual, self._path, codec=codec, frames=frames)
        except Exception as exc:
            self.error = f"骨架成片失败（原始录像保留在 {raw}）：{exc}"
            return
        self.delivered_path = exported.path
        raw.unlink(missing_ok=True)


def _fmt_seconds(s: float) -> str:
    s = max(0.0, float(s))
    m, sec = divmod(int(s + 0.5), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:d}:{sec:02d}"


def _print_progress(done: int, total: int, t0: float) -> None:
    if total <= 0:
        elapsed = time.monotonic() - t0
        rate = done / max(1e-9, elapsed)
        msg = f"processed={done}  {rate:5.1f} fps  elapsed {_fmt_seconds(elapsed)}"
        print("\r" + msg, end="", flush=True)
        return

    frac = min(1.0, max(0.0, done / total))
    width = 28
    filled = int(frac * width)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.monotonic() - t0
    rate = done / max(1e-9, elapsed)
    eta = (total - done) / max(1e-9, rate)
    msg = f"[{bar}] {done}/{total} ({frac * 100:5.1f}%)  {rate:5.1f} fps  ETA {_fmt_seconds(eta)}"
    print("\r" + msg, end="", flush=True)
    if done >= total:
        print()


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (float(pct) / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _rate(count: int, seconds: float) -> float | None:
    if count <= 0 or seconds <= 1e-9:
        return None
    return round(count / seconds, 3)


def _round_ms(value: float | None) -> float | None:
    return None if value is None else round(value * 1000.0, 3)


def _metrics_to_dict(metrics: RealtimeLatestFrameMetrics) -> dict[str, Any]:
    return asdict(metrics)


def _window(title: str, show: bool, on_frame=None):
    """预览窗口回调：显示主路叠加帧，按 q 返回 False 结束会话。"""

    def display(packet: FramePacket) -> bool:
        if on_frame is not None:
            on_frame(packet)
        if not show:
            return True
        cv2.imshow(title, packet.out[PRIMARY])
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    return display


def _run_session(
    config: SessionConfig, *, out_path: str | None, display, progress: bool
) -> tuple[SessionOutcome, SessionRunner]:
    """在当前线程跑完一个会话；窗口在结束时关闭。"""
    t0 = time.monotonic()

    def on_event(event: SessionEvent) -> None:
        if progress and event.kind == "progress" and event.payload[1] > 0 and event.payload[0] > 0:
            _print_progress(*event.payload, t0)

    pose, stages = build_stages(config)
    export = CliExport(out_path, skeleton_engine(config.pose_variant, config.enable_hands))
    frame_input = open_input(config)
    try:
        args = (config, frame_input, pose, stages, export, None, on_event, 1, CancelToken())
        runner = SessionRunner(*args, display=display)
    except BaseException:
        frame_input.close(keep_warm=False)
        raise
    try:
        try:
            outcome = runner.run()
        finally:
            cv2.destroyAllWindows()
        if not outcome.failed:
            export.finish()
    finally:
        export.discard()
    if export.error is not None and not outcome.failed:
        outcome = replace(
            outcome, outcome="failed", status=export.error, error=RuntimeError(export.error)
        )
    return outcome, runner


def _raise_on_failure(outcome: SessionOutcome, message: str | None = None) -> None:
    if outcome.failed:
        raise RuntimeError(message or outcome.status or "session failed") from outcome.error


def run(
    source: str | int | Path,
    *,
    show: bool = True,
    out_path: str | None = None,
    pose_variant: str = "full",
    enable_hands: bool = False,
    delegate: str = "cpu",
) -> None:
    """顺序 VIDEO 推理的预览/导出。"""
    config = build_session_config(
        source, pose_variant=pose_variant, enable_hands=enable_hands, delegate=delegate
    )
    outcome, _ = _run_session(
        config,
        out_path=out_path,
        display=_window(WINDOW_TITLE, show),
        progress=bool(out_path) and config.is_file,
    )
    _raise_on_failure(outcome)


def run_parallel(
    source: str | int | Path,
    *,
    show: bool = True,
    out_path: str | None = None,
    pose_variant: str = "full",
    enable_hands: bool = False,
    workers: int = 4,
    delegate: str = "cpu",
) -> None:
    """多 worker 并行推理（IMAGE 模式）：摄像头满则丢帧控制延迟，视频按帧序导出。"""
    workers = max(2, max(1, int(workers)))
    config = build_session_config(
        source,
        pose_variant=pose_variant,
        enable_hands=enable_hands,
        workers=workers,
        delegate=delegate,
    )
    title = WINDOW_TITLE if config.is_file else PARALLEL_TITLE
    outcome, _ = _run_session(
        config,
        out_path=out_path,
        display=_window(title, show),
        progress=bool(out_path) and config.is_file,
    )
    _raise_on_failure(
        outcome, None if config.is_file else "Realtime parallel inference worker failed"
    )


def run_realtime_latest_frame_smoke(
    source: str | int | Path,
    *,
    show: bool = True,
    pose_variant: str = "full",
    enable_hands: bool = False,
    delegate: str = "cpu",
    limit_frames: int | None = None,
) -> RealtimeLatestFrameMetrics:
    """latest-frame 冒烟：采集与推理分线程，推理只取最新帧；返回吞吐与延迟指标。"""
    config = replace(
        build_session_config(
            source, pose_variant=pose_variant, enable_hands=enable_hands, delegate=delegate
        ),
        latest_frame=True,
        hud_hint=False,
        hud_title="Latest-frame smoke FPS",
        limit_frames=None if limit_frames is None else max(0, int(limit_frames)),
    )
    latency: list[float] = []
    rendered: list[float] = []

    def on_frame(packet: FramePacket) -> None:
        rendered.append(time.monotonic())
        latency.append((capture_clock_ns() - packet.captured_at_ns) / NS_PER_S)

    outcome, runner = _run_session(
        config, out_path=None, display=_window(SMOKE_TITLE, show, on_frame), progress=False
    )
    _raise_on_failure(outcome, "Latest-frame smoke worker failed")
    stats = runner.stats
    capture_s = stats["capture_ended"] - stats["capture_started"]
    render_s = rendered[-1] - rendered[0] if rendered else 0.0
    return RealtimeLatestFrameMetrics(
        captured_frames=int(stats["captured"]),
        processed_frames=outcome.frames,
        rendered_frames=len(rendered),
        dropped_frames=int(stats["dropped"]),
        capture_fps=_rate(int(stats["captured"]), capture_s),
        infer_fps=_rate(outcome.frames, render_s),
        render_fps=_rate(len(rendered), render_s),
        latency_p90_ms=_round_ms(_percentile(latency, 90)),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source", default="0", help="Camera index like 0/1, or a video file path like demo.mp4"
    )
    p.add_argument(
        "--pose", default="full", choices=["lite", "full", "heavy"], help="Pose model variant"
    )
    p.add_argument(
        "--hands",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable hand landmarker for V-sign / hand skeleton (default: disabled; --no-hands kept for compatibility)",
    )
    p.add_argument(
        "--no-show", action="store_true", help="Disable preview window (useful for batch)"
    )
    p.add_argument("--out", default=None, help="Optional output video path, e.g. out.mp4")
    p.add_argument(
        "--realtime-latest-frame",
        action="store_true",
        help="Opt-in smoke mode: capture/infer/render use latest-frame queues and print latency metrics.",
    )
    p.add_argument(
        "--limit-frames", type=int, default=None, help="Optional frame cap for smoke modes"
    )
    p.add_argument(
        "--delegate",
        default="cpu",
        choices=["cpu", "gpu"],
        help="Explicit MediaPipe delegate opt-in. Defaults to cpu; gpu falls back to cpu if unavailable.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker threads (>=1). For >1, uses per-frame IMAGE mode (better throughput on "
        "many-core CPUs, less temporal smoothing). Works for both offline videos and live cameras; "
        "the camera path drops frames under load to keep latency bounded.",
    )
    args = p.parse_args()

    if args.realtime_latest_frame:
        metrics = run_realtime_latest_frame_smoke(
            args.source,
            show=not args.no_show,
            pose_variant=args.pose,
            enable_hands=args.hands,
            delegate=args.delegate,
            limit_frames=args.limit_frames,
        )
        print(_metrics_to_dict(metrics))
        return

    if args.workers and args.workers > 1:
        run_parallel(
            args.source,
            show=not args.no_show,
            out_path=args.out,
            pose_variant=args.pose,
            enable_hands=args.hands,
            workers=max(1, int(args.workers)),
            delegate=args.delegate,
        )
    else:
        run(
            args.source,
            show=not args.no_show,
            out_path=args.out,
            pose_variant=args.pose,
            enable_hands=args.hands,
            delegate=args.delegate,
        )


if __name__ == "__main__":
    main()
