# -*- coding: utf-8 -*-
"""录后骨架成片步骤 ``RenderSkeleton``：采集期间只录原始画面，需要带骨架的成片时在录后从原始录像生成（D-26）。

空闲且资源充足的双路场景下，经 ``TaskGroup`` 为各视角并行启动独立 ``PoseEngine`` 渲染到各自临时文件，
二次转码经 ``StepContext.transcode_gate`` 共享录制域单一转码名额并响应取消与前台开录退让；单路、
低资源（``can_parallel_pose_pair`` 为假）或前台正在录像时自动回退顺序执行。全部视角暂存转码完成后，
按确定视角顺序统一校验并原子替换最终 MP4；任一路失败或取消时立即取消同组任务、完整清理临时文件并保留原始录像，
严禁交付回退 AVI，失败抛 ``PostprocessError("skeleton_render_failed")`` 并明确指出视角与步骤。
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from core.foundation.atomic_io import atomic_commit_staged
from core.foundation.paths import models_dir
from core.foundation.tasks import Cancelled, CancelToken, TaskGroup, from_stopped
from core.media import (
    VideoError,
    first_frame_ok,
    is_h264_mp4,
    open_h264_pipe_writer,
    probe_video,
    transcode_to_h264_staged,
)
from core.pose import EngineSpec, annotate_video, can_parallel_pose_pair
from core.recording.steps import (
    VIEW_LABELS,
    Lane,
    PostprocessError,
    StepContext,
    Terminal,
    TranscodeFn,
    VideoValidator,
    default_transcode,
)

_logger = logging.getLogger(__name__)

SkeletonRenderer = Callable[
    [Path, Path, EngineSpec, CancelToken], Path
]  # (源, 目标, 引擎, 取消) -> 实际路径


def default_skeleton_validator(path: Path) -> bool:
    """校验暂存骨架成片为有效 H.264 MP4（avc1/avc3）、首帧可解码且帧数 > 0。"""
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    if not is_h264_mp4(path):
        return False
    if not first_frame_ok(path):
        return False
    try:
        return probe_video(path).frame_count > 0
    except VideoError:
        return False


def _render_default_skeleton(
    source: Path,
    target: Path,
    engine: EngineSpec,
    cancel: CancelToken,
    *,
    stop_evt: threading.Event | None = None,
) -> tuple[Path, int]:
    def open_writer(path: Path, *, fps: float, size: tuple[int, int]):
        return open_h264_pipe_writer(
            path,
            fps=fps,
            size=size,
            stop_evt=stop_evt,
            cancel_check=lambda: cancel.cancelled,
        )

    path, _codec, frames = annotate_video(
        source,
        target,
        engine,
        cancel=cancel,
        open_writer=open_writer,
    )
    return Path(path), int(frames)


def default_skeleton_renderer(
    source: Path,
    target: Path,
    engine: EngineSpec,
    cancel: CancelToken,
    *,
    stop_evt: threading.Event | None = None,
) -> Path:
    path, _frames = _render_default_skeleton(source, target, engine, cancel, stop_evt=stop_evt)
    return path


def skeleton_engine(pose_variant: str, enable_hands: bool) -> EngineSpec:
    """成片用会话的模型与手部设置，VIDEO 模式跟踪，和实时预览的骨架一致。"""
    return EngineSpec(
        pose_variant=pose_variant, running_mode="video", enable_hands=bool(enable_hands)
    )


class _LinkedStopEvent(threading.Event):
    """合成局部取消、外部 ``stop_evt`` 与 ``CancelToken``，供转码底层及时中断子进程。"""

    _POLL_INTERVAL_S = 0.02

    def __init__(self, parent_evt: threading.Event, token: CancelToken) -> None:
        super().__init__()
        self._parent_evt = parent_evt
        self._token = token

    def is_set(self) -> bool:
        if super().is_set():
            return True
        if self._parent_evt.is_set() or self._token.cancelled:
            self.set()
            return True
        return False

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while True:
            if self.is_set():
                return True
            remaining = (
                self._POLL_INTERVAL_S
                if deadline is None
                else min(self._POLL_INTERVAL_S, deadline - time.monotonic())
            )
            if remaining <= 0:
                return self.is_set()
            if super().wait(remaining):
                return True


@dataclass(frozen=True)
class _StagedView:
    view: str
    source: Path
    final: Path
    written_frames: int | None = None


class _SkeletonTruncatedError(PostprocessError):
    """短读或成片缺帧错误：必须清理暂存并保留原片，禁止进入会删源的回退转码。"""


class _FallbackAborted(RuntimeError):
    """回退转码阶段任一路失败或校验不通过：撤销全部暂存并保留两路原片。"""


def _stage_error(view: str, stage: str, detail: object) -> PostprocessError:
    label = VIEW_LABELS.get(view, view)
    return PostprocessError(
        "skeleton_render_failed",
        f"{label}骨架成片失败（{stage}阶段，已保留原始录像）：{detail}",
    )


def _truncated_error(view: str, stage: str, actual: int, expected: int) -> _SkeletonTruncatedError:
    label = VIEW_LABELS.get(view, view)
    if expected > 0:
        detail = f"实际写入 {actual}/{expected} 帧，少于预期录制帧数"
    else:
        detail = f"实际写入 {actual} 帧，未产出有效画面"
    return _SkeletonTruncatedError(
        "skeleton_render_failed",
        f"{label}骨架成片失败（{stage}阶段，已保留原始录像）：{detail}",
    )


def _initial_temps(source: Path) -> list[Path]:
    # 渲染中途失败时实际路径未知：按 writer 可能用的两种后缀预先登记清理
    return [source.with_name(f"{source.stem}.skeleton{suffix}") for suffix in (".mp4", ".avi")]


def _allow_parallel(ctx: StepContext) -> bool:
    if len(ctx.views) < 2 or ctx.foreground_recording():
        return False
    return can_parallel_pose_pair(foreground_recording=False)


def _wait_for_cancel(cancel: CancelToken, stop_evt: threading.Event, delay_s: float) -> None:
    """替换重试间隙的可中断等待：``cancel`` 置位立即唤醒，``stop_evt`` 置位至多 20 ms 唤醒。"""
    deadline = time.monotonic() + max(0.0, float(delay_s))
    while not (cancel.cancelled or stop_evt.is_set()):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if cancel.wait(min(0.02, remaining)):
            return


def _remove(paths: Iterable[Path], *, keep: set[Path]) -> None:
    keep_resolved = {p.resolve(strict=False) for p in keep}
    for path in dict.fromkeys(paths):
        if path in keep or path.resolve(strict=False) in keep_resolved:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _logger.warning("清理骨架成片临时文件失败（%s）：%s", path, exc)


def _cleanup_view_temps(view_temps: dict[str, list[Path]], *, keep: set[Path]) -> None:
    all_paths = [path for paths in view_temps.values() for path in paths]
    _remove(all_paths, keep=keep)


def _attribute_commit_view(
    exc: BaseException,
    views: tuple[str, ...],
    staged: dict[str, _StagedView],
    targets: dict[str, Path],
) -> str:
    if isinstance(exc, OSError):
        raw_names = {
            Path(name).resolve(strict=False)
            for name in (exc.filename, exc.filename2)
            if isinstance(name, (str, Path)) and name
        }
        for view in views:
            candidates = {
                staged[view].final.resolve(strict=False),
                targets[view].resolve(strict=False),
            }
            if raw_names & candidates:
                return VIEW_LABELS.get(view, view)
    return "、".join(VIEW_LABELS.get(view, view) for view in views)


@dataclass(frozen=True)
class RenderSkeleton:
    """把各路原始录像渲染并转码为 H.264 骨架成片，校验后原子替换原片。"""

    engine: EngineSpec
    render: SkeletonRenderer = default_skeleton_renderer
    transcode: TranscodeFn = default_transcode
    validator: VideoValidator = default_skeleton_validator
    fallback_transcode: bool = True
    lane: Lane = "analysis"

    def run(self, ctx: StepContext, cancel: CancelToken) -> Terminal | None:
        stopped = from_stopped(lambda: cancel.cancelled or ctx.stop_evt.is_set())
        assert stopped is not None
        if stopped.cancelled:
            raise Cancelled(cancel.reason or "骨架成片已取消")
        ctx.publish("rendering", "正在生成骨架成片")
        if not ctx.views:
            return None

        sources = {view: Path(ctx.sources[view]) for view in ctx.views}
        keep_sources = set(sources.values())
        view_temps = {view: _initial_temps(sources[view]) for view in ctx.views}
        stop_evt = _LinkedStopEvent(ctx.stop_evt, stopped)
        parallel = _allow_parallel(ctx)
        if parallel and self.render is default_skeleton_renderer:
            # 父线程单次解析/播种模型目录，避免冻结包首次并行启动双引擎时竞态复制模型
            models_dir()

        try:
            if parallel:
                staged = self._stage_parallel(ctx, sources, view_temps, stopped, stop_evt, cancel)
            else:
                staged = self._stage_sequential(ctx, sources, view_temps, stopped, stop_evt, cancel)
            self._raise_if_cancelled(ctx, cancel, stopped)
            self._validate_all(ctx, staged, cancel, stopped)
            self._raise_if_cancelled(ctx, cancel, stopped)
            targets = self._commit_all(ctx, staged, cancel, stopped)
        except (Cancelled, InterruptedError):
            _cleanup_view_temps(view_temps, keep=keep_sources)
            raise
        except _SkeletonTruncatedError:
            _cleanup_view_temps(view_temps, keep=keep_sources)
            raise
        except Exception:
            _cleanup_view_temps(view_temps, keep=keep_sources)
            if self.fallback_transcode:
                self._fallback_transcode_raw(ctx, sources, cancel)
            raise
        except BaseException:
            _cleanup_view_temps(view_temps, keep=keep_sources)
            raise

        for view in ctx.views:
            ctx.videos[view] = targets[view]
        _cleanup_view_temps(view_temps, keep=set(targets.values()))
        for view in ctx.views:
            if targets[view] != sources[view]:
                _remove((sources[view],), keep=set(targets.values()))
        return None

    def _stage_fallback_one(
        self,
        ctx: StepContext,
        view: str,
        source: Path,
        fallback_temps: list[Path],
        fallback_stopped: CancelToken,
        fallback_stop_evt: _LinkedStopEvent,
    ) -> _StagedView:
        label = VIEW_LABELS.get(view, view)
        staged_mp4 = source.with_name(f"{source.stem}.fallback.mp4")
        fallback_temps.append(staged_mp4)
        with ctx.transcode_gate.acquire(
            fallback_stopped,
            stop_evt=fallback_stop_evt,
            yield_while=ctx.foreground_recording,
        ):
            if self.transcode is default_transcode:
                result = transcode_to_h264_staged(source, staged_mp4, stop_evt=fallback_stop_evt)
            else:
                staged_avi = source.with_name(f"{source.stem}.fallback.avi")
                fallback_temps.append(staged_avi)
                shutil.copy2(source, staged_avi)
                result = self.transcode(staged_avi, fallback_stop_evt)
                if result is not None:
                    fallback_temps.append(Path(result))
        if result is None:
            raise _FallbackAborted(f"{label}录像 H.264 回退转码失败，已保留原始 AVI")
        final_path = Path(result)
        if final_path.suffix.lower() != ".mp4" or not final_path.is_file():
            raise _FallbackAborted(f"{label}录像 H.264 回退转码失败，已保留原始 AVI")
        return _StagedView(view=view, source=source, final=final_path)

    def _validate_fallback_all(
        self,
        ctx: StepContext,
        avi_views: tuple[str, ...],
        staged: dict[str, _StagedView],
        cancel: CancelToken,
        fallback_stopped: CancelToken,
    ) -> None:
        for view in avi_views:
            self._raise_if_cancelled(ctx, cancel, fallback_stopped)
            label = VIEW_LABELS.get(view, view)
            final = staged[view].final
            try:
                valid = bool(self.validator(final))
            except Exception as exc:
                raise _FallbackAborted(f"{label}录像 H.264 回退校验失败，已保留原始 AVI") from exc
            if not valid:
                raise _FallbackAborted(f"{label}录像 H.264 回退成片不可读，已保留原始 AVI")
            if self.validator is default_skeleton_validator:
                expected = int(ctx.frames.get(view, 0) or 0)
                try:
                    probed_frames = probe_video(final).frame_count
                except VideoError as exc:
                    raise _FallbackAborted(
                        f"{label}录像 H.264 回退帧数校验失败，已保留原始 AVI"
                    ) from exc
                if probed_frames <= 0 or (expected > 0 and probed_frames < expected):
                    raise _FallbackAborted(
                        f"{label}录像 H.264 回退成片缺帧（{probed_frames}/{expected}），已保留原始 AVI"
                    )

    def _fallback_transcode_raw(
        self,
        ctx: StepContext,
        sources: dict[str, Path],
        cancel: CancelToken,
    ) -> None:
        """骨架成片失败后先逐路写暂存 MP4，全部校验通过后原子整组提交并清理原始 AVI。"""
        fallback_stopped = from_stopped(lambda: cancel.cancelled or ctx.stop_evt.is_set())
        assert fallback_stopped is not None
        self._raise_if_cancelled(ctx, cancel, fallback_stopped)
        avi_views = tuple(
            view
            for view in ctx.views
            if sources[view].suffix.lower() == ".avi" and sources[view].is_file()
        )
        if not avi_views:
            return

        fallback_stop_evt = _LinkedStopEvent(ctx.stop_evt, fallback_stopped)
        keep_sources = set(sources.values())
        fallback_temps: list[Path] = []
        staged: dict[str, _StagedView] = {}
        try:
            for view in avi_views:
                self._raise_if_cancelled(ctx, cancel, fallback_stopped)
                staged[view] = self._stage_fallback_one(
                    ctx, view, sources[view], fallback_temps, fallback_stopped, fallback_stop_evt
                )
            self._raise_if_cancelled(ctx, cancel, fallback_stopped)
            self._validate_fallback_all(ctx, avi_views, staged, cancel, fallback_stopped)
            self._raise_if_cancelled(ctx, cancel, fallback_stopped)
            targets = self._commit_staged_views(ctx, avi_views, staged, cancel, fallback_stopped)
        except (Cancelled, InterruptedError) as exc:
            _remove(fallback_temps, keep=keep_sources)
            raise Cancelled(cancel.reason or "骨架成片已取消") from exc
        except _FallbackAborted as exc:
            _remove(fallback_temps, keep=keep_sources)
            ctx.warnings.append(str(exc))
            _logger.warning("骨架成片失败后回退转码未提交，已保留原始录像：%s", exc)
            return
        except Exception as exc:
            _remove(fallback_temps, keep=keep_sources)
            ctx.warnings.append("录像 H.264 回退转码提交失败，已保留原始 AVI")
            _logger.warning("骨架成片失败后回退转码异常，已保留原始录像：%s", exc)
            return
        except BaseException:
            _remove(fallback_temps, keep=keep_sources)
            raise

        for view in avi_views:
            ctx.videos[view] = targets[view]
        _remove(fallback_temps, keep=set(targets.values()))
        for view in avi_views:
            if targets[view] != sources[view]:
                _remove((sources[view],), keep=set(targets.values()))

    def _raise_if_cancelled(
        self, ctx: StepContext, cancel: CancelToken, stopped: CancelToken
    ) -> None:
        if cancel.cancelled or ctx.stop_evt.is_set():
            raise Cancelled(cancel.reason or "骨架成片已取消")
        if stopped.cancelled:
            raise Cancelled(stopped.reason or "骨架成片已取消")

    def _stage_sequential(
        self,
        ctx: StepContext,
        sources: dict[str, Path],
        view_temps: dict[str, list[Path]],
        stopped: CancelToken,
        stop_evt: _LinkedStopEvent,
        cancel: CancelToken,
    ) -> dict[str, _StagedView]:
        staged: dict[str, _StagedView] = {}
        for view in ctx.views:
            self._raise_if_cancelled(ctx, cancel, stopped)
            try:
                staged[view] = self._stage_one(
                    ctx, view, sources[view], view_temps[view], stopped, stop_evt
                )
            except InterruptedError as exc:
                raise Cancelled(cancel.reason or "骨架成片已取消") from exc
        return staged

    def _stage_parallel(
        self,
        ctx: StepContext,
        sources: dict[str, Path],
        view_temps: dict[str, list[Path]],
        stopped: CancelToken,
        stop_evt: _LinkedStopEvent,
        cancel: CancelToken,
    ) -> dict[str, _StagedView]:
        staged: dict[str, _StagedView] = {}
        errors: dict[str, BaseException] = {}
        group = TaskGroup("skeleton-render")

        def cancel_siblings(reason: str) -> None:
            stopped.cancel(reason)
            stop_evt.set()
            ctx.transcode_gate.notify()

        def run_view(view: str) -> None:
            try:
                staged[view] = self._stage_one(
                    ctx, view, sources[view], view_temps[view], stopped, stop_evt
                )
            except Cancelled as exc:
                cancel_siblings(exc.reason or "cancelled")
            except InterruptedError:
                cancel_siblings(cancel.reason or "cancelled")
            except BaseException as exc:
                errors[view] = exc
                cancel_siblings("error")

        handles = []
        try:
            for view in ctx.views:
                handles.append(
                    group.spawn(
                        f"view-{view}",
                        lambda _token, v=view: run_view(v),
                        owner="render-skeleton",
                    )
                )
        except BaseException:
            cancel_siblings("error")
            for handle in handles:
                handle.join()
            raise
        for handle in handles:
            handle.join()

        if cancel.cancelled or ctx.stop_evt.is_set():
            raise Cancelled(cancel.reason or "骨架成片已取消")
        for view in ctx.views:
            if view in errors:
                raise errors[view]
        if stopped.cancelled:
            raise Cancelled(stopped.reason or "骨架成片已取消")
        missing = [view for view in ctx.views if view not in staged]
        if missing:
            raise _stage_error(missing[0], "渲染", "未返回骨架成片结果")
        return staged

    def _stage_one(
        self,
        ctx: StepContext,
        view: str,
        source: Path,
        temporaries: list[Path],
        stopped: CancelToken,
        stop_evt: _LinkedStopEvent,
    ) -> _StagedView:
        stopped.raise_if_cancelled()
        preferred = source.with_name(f"{source.stem}.skeleton.mp4")
        if self.render is default_skeleton_renderer:
            with ctx.transcode_gate.acquire(
                stopped,
                stop_evt=stop_evt,
                yield_while=ctx.foreground_recording,
            ):
                try:
                    rendered, written_frames = _render_default_skeleton(
                        source, preferred, self.engine, stopped, stop_evt=stop_evt
                    )
                except (Cancelled, InterruptedError):
                    raise
                except Exception as exc:
                    raise _stage_error(view, "渲染", exc) from exc
            temporaries.append(rendered)
            stopped.raise_if_cancelled()
            if stop_evt.is_set():
                raise Cancelled(stopped.reason or "骨架成片已取消")
            if rendered.suffix.lower() != ".mp4":
                raise _stage_error(
                    view, "渲染", f"H.264 管道编码失败，禁止交付非 MP4 成片：{rendered.name}"
                )
            expected = int(ctx.frames.get(view, 0) or 0)
            if written_frames <= 0 or (expected > 0 and written_frames < expected):
                raise _truncated_error(view, "渲染", written_frames, expected)
            return _StagedView(
                view=view, source=source, final=rendered, written_frames=written_frames
            )

        try:
            rendered = Path(self.render(source, preferred, self.engine, stopped))
        except (Cancelled, InterruptedError):
            raise
        except Exception as exc:
            raise _stage_error(view, "渲染", exc) from exc
        temporaries.append(rendered)
        stopped.raise_if_cancelled()

        with ctx.transcode_gate.acquire(
            stopped,
            stop_evt=stop_evt,
            yield_while=ctx.foreground_recording,
        ):
            try:
                transcoded = self.transcode(rendered, stop_evt)
            except (Cancelled, InterruptedError):
                raise
            except Exception as exc:
                raise _stage_error(view, "转码", exc) from exc

        if transcoded is not None:
            temporaries.append(Path(transcoded))
        stopped.raise_if_cancelled()
        if stop_evt.is_set():
            raise Cancelled(stopped.reason or "骨架成片已取消")
        if transcoded is None:
            raise _stage_error(view, "转码", "转码未返回文件路径")
        final = Path(transcoded)
        if final.suffix.lower() != ".mp4":
            raise _stage_error(view, "转码", f"H.264 转码失败，禁止交付非 MP4 成片：{final.name}")
        return _StagedView(view=view, source=source, final=final)

    def _validate_all(
        self,
        ctx: StepContext,
        staged: dict[str, _StagedView],
        cancel: CancelToken,
        stopped: CancelToken,
    ) -> None:
        for view in ctx.views:
            self._raise_if_cancelled(ctx, cancel, stopped)
            final = staged[view].final
            try:
                valid = bool(self.validator(final))
            except Exception as exc:
                raise _stage_error(view, "校验", exc) from exc
            if not valid:
                raise _stage_error(view, "校验", f"成片不存在、为空或无法读取：{final.name}")
            if self.validator is default_skeleton_validator:
                try:
                    probed_frames = probe_video(final).frame_count
                except VideoError as exc:
                    raise _stage_error(view, "校验", exc) from exc
                expected = int(ctx.frames.get(view, 0) or 0)
                required = max(expected, staged[view].written_frames or 0)
                if probed_frames <= 0 or (required > 0 and probed_frames < required):
                    raise _truncated_error(view, "校验", probed_frames, required)

    def _commit_staged_views(
        self,
        ctx: StepContext,
        views: tuple[str, ...],
        staged: dict[str, _StagedView],
        cancel: CancelToken,
        stopped: CancelToken,
    ) -> dict[str, Path]:
        targets = {
            view: staged[view].source.with_suffix(staged[view].final.suffix) for view in views
        }
        pairs = [
            (staged[view].final, targets[view])
            for view in views
            if staged[view].final.resolve(strict=False) != targets[view].resolve(strict=False)
        ]

        def check_cancel() -> None:
            self._raise_if_cancelled(ctx, cancel, stopped)

        def on_commit() -> None:
            check_cancel()
            if ctx.commit_point is not None:
                ctx.commit_point()

        atomic_commit_staged(
            pairs,
            check_cancelled=check_cancel,
            wait_retry=lambda delay_s: _wait_for_cancel(cancel, ctx.stop_evt, delay_s),
            on_commit=on_commit,
        )
        return targets

    def _commit_all(
        self,
        ctx: StepContext,
        staged: dict[str, _StagedView],
        cancel: CancelToken,
        stopped: CancelToken,
    ) -> dict[str, Path]:
        targets = {
            view: staged[view].source.with_suffix(staged[view].final.suffix) for view in ctx.views
        }
        try:
            return self._commit_staged_views(ctx, ctx.views, staged, cancel, stopped)
        except (Cancelled, InterruptedError):
            raise
        except Exception as exc:
            label = _attribute_commit_view(exc, ctx.views, staged, targets)
            raise PostprocessError(
                "skeleton_render_failed",
                f"{label}骨架成片失败（替换阶段，已保留原始录像）：{exc}",
            ) from exc


__all__ = [
    "RenderSkeleton",
    "SkeletonRenderer",
    "default_skeleton_renderer",
    "default_skeleton_validator",
    "skeleton_engine",
]
