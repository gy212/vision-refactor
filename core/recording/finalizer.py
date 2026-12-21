# -*- coding: utf-8 -*-
"""录后处理执行器 ``SegmentFinalizer``：按处理计划在 io 线与 analysis 线上执行步骤，保证终态唯一、可取消。

一个任务 = 已结束的片段 + ``ProcessingPlan``。io 线做裁剪、转码、可读性校验；analysis 线串行做比对评分；
各条线各自 FIFO，可以并行（一个片段在比对时，下一个片段可以转码）。计划带 ``result`` 时，每次状态变化都原子写
``<片段目录>/result.json`` 并通知订阅者；同一片段只发布一次终态，取消后的再次取消只补写路径不再通知。
``cancel_all`` 取消尚未终态的任务并拒绝新提交，发布 ``app_closing`` 取消终态；``finish_on_close`` 的任务
（单摄转码，V-4）不取消，走单独的非守护 io 线 ``io-finish``，进程退出前会做完；其余任务（普通双摄、考试裁剪）的
io 线与 analysis 线都是守护线程，超出关窗预算也不拖住进程退出（issue #10）。由 ``DualRecordingPostProcessor`` 演化而来（P4）。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.foundation.atomic_io import atomic_write_json
from core.foundation.jsonable import to_jsonable
from core.foundation.tasks import Cancelled, CancelToken, TaskGroup
from core.media.segment_layout import DirectoryKey, SegmentLayout
from core.recording.segment_types import FinishedSegment
from core.recording.steps import (
    TERMINAL_STATUSES,
    CompareGate,
    RecordingActiveFn,
    SegmentStatus,
    Step,
    StepContext,
    PostprocessError,
    Terminal,
    TranscodeGate,
)

_logger = logging.getLogger(__name__)

_EXAM_KEYS = ("exam_run_id", "student_id", "student_name", "student_order", "attempt_index")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class ResultSpec:
    """结果 JSON 中由计划构建方给定的字段。"""

    record_skeleton: bool = False
    auto_compare: bool = True
    front_template: Path = Path("")
    side_template: Path = Path("")
    exam: Mapping[str, Any] | None = None
    exam_config: Mapping[str, Any] | None = None
    front_templates: tuple[Path, ...] = ()
    side_templates: tuple[Path, ...] = ()


@dataclass(frozen=True)
class ProcessingPlan:
    """处理计划：步骤列表；``result`` 为 None 时不写结果 JSON，只在失败时发一次更新（单摄）。"""

    steps: tuple[Step, ...]
    result: ResultSpec | None = None
    finish_on_close: bool = False
    close_budget_s: float = 0.0


@dataclass(frozen=True)
class SegmentUpdate:
    segment_id: str
    status: SegmentStatus
    message: str
    front_score: float | None = None
    side_score: float | None = None
    combined_percent: int | None = None
    error_code: str | None = None
    # 逐动作子分明细：({"name","view","score","start","end"}, ...)
    action_scores: tuple[dict[str, Any], ...] = ()
    # 当前最新的视频路径（学生练习等消费方用）
    front_video: Path | None = None
    side_video: Path | None = None
    # 考试片段所属的场次（按它回填台账）；非考试片段为 None
    exam_run_id: str | None = None
    exam_scoring: Mapping[str, Any] | None = None
    rule_checks: Any = None
    rule_error: str | None = None
    front_video_path: str = ""
    side_video_path: str = ""


UpdateCallback = Callable[[SegmentUpdate], None]
ResultWriter = Callable[[Path, dict[str, Any]], None]


def write_result_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload, trailing_newline=True)


@dataclass(eq=False)
class _Job:
    segment: FinishedSegment
    plan: ProcessingPlan
    created_at: str
    token: CancelToken
    stop_evt: threading.Event = field(default_factory=threading.Event)
    ctx: StepContext | None = None
    index: int = 0
    started: bool = False
    commit_protected: bool = False


def _only_terminal_gate_remains(job: _Job) -> bool:
    """当前步骤之后仅剩即时终结闸门或已到计划末尾（跨过不可回滚提交点后应立即落盘真实终态）。"""
    remaining = job.plan.steps[job.index + 1 :]
    if not remaining:
        return True
    first = remaining[0]
    return isinstance(first, CompareGate) and (first.record_skeleton or not first.auto_compare)


class _Lane:
    """一条 FIFO 执行线。有活时才有线程，队列空了线程就结束（不常驻、不阻塞进程退出）。"""

    def __init__(
        self, name: str, tasks: TaskGroup, run: Callable[[_Job], None], *, daemon: bool
    ) -> None:
        self.name = name
        self._tasks = tasks
        self._run = run
        self._daemon = daemon
        self._lock = threading.Lock()
        self._queue: deque[_Job] = deque()
        self._running = False

    def put(self, job: _Job) -> None:
        with self._lock:
            self._queue.append(job)
            if self._running:
                return
            self._running = True
        try:
            self._tasks.spawn(
                self.name, self._drain, owner="segment-finalizer", daemon=self._daemon
            )
        except BaseException:
            with self._lock:
                if job in self._queue:
                    self._queue.remove(job)
                self._running = False
            raise

    @property
    def idle(self) -> bool:
        with self._lock:
            return not self._running and not self._queue

    def jobs(self) -> list[_Job]:
        with self._lock:
            return list(self._queue)

    def _drain(self, _token: CancelToken) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._running = False
                    return
                job = self._queue.popleft()
            try:
                self._run(job)
            except BaseException:
                with self._lock:
                    self._running = False
                raise
            finally:
                del job


class SegmentFinalizer:
    def __init__(
        self,
        *,
        on_update: UpdateCallback | None = None,
        write_result: ResultWriter = write_result_json,
        tasks: TaskGroup | None = None,
        is_recording: RecordingActiveFn | None = None,
    ) -> None:
        self._on_update = on_update
        self._write_result = write_result
        self._is_recording: RecordingActiveFn | None = is_recording
        tasks = tasks or TaskGroup("finalizer")
        # 键是 (步骤所在的线, 是否 finish_on_close)；只有 finish_on_close 的 io 线是非守护线程（V-4）
        self._lanes = {
            ("io", False): _Lane("io", tasks, lambda job: self._advance(job, "io"), daemon=True),
            ("io", True): _Lane(
                "io-finish", tasks, lambda job: self._advance(job, "io"), daemon=False
            ),
            ("analysis", False): _Lane(
                "analysis", tasks, lambda job: self._advance(job, "analysis"), daemon=True
            ),
        }
        self._lock = threading.RLock()
        self._persistence_lock = threading.Lock()
        self._transcode_gate = TranscodeGate()
        # 轻量去重/终态表仅保存标量标识；_jobs 仅存放在途任务，结束后立即注销释放对象。
        self._submitted: set[str] = set()
        self._dir_owners: set[DirectoryKey] = set()
        self._jobs: dict[str, _Job] = {}
        self._closing_cancelled: set[str] = set()
        self._terminal: dict[str, SegmentStatus] = {}
        self._closed = False

    # ------------------------------------------------------------------ 公共接口
    def bind_recording_probe(self, probe: RecordingActiveFn) -> None:
        """绑定前台录制活跃探针（由 ``RecordingService`` 注入，不覆盖构造时显式传入的探针）。"""
        with self._lock:
            if self._is_recording is None:
                self._is_recording = probe

    def _recording_active(self) -> bool:
        probe = self._is_recording
        return bool(probe is not None and probe())

    def submit(self, segment: FinishedSegment, plan: ProcessingPlan) -> bool:
        """提交一个片段；同一片段 id 或同一片段目录只接受一次。关闭后只接受 ``finish_on_close`` 的计划。"""
        try:
            keys = (
                SegmentLayout.directory_keys(segment.directory)
                if segment.directory is not None
                else ()
            )
        except (OSError, RuntimeError):
            return False
        with self._lock:
            if self._closed and not plan.finish_on_close:
                return False
            if segment.segment_id in self._submitted or not self._dir_owners.isdisjoint(keys):
                return False
            job = _Job(segment, plan, utc_timestamp(), CancelToken())
            job.ctx = self._context(job)
            self._submitted.add(segment.segment_id)
            self._dir_owners.update(keys)
            self._jobs[segment.segment_id] = job
            try:
                self._lane_for(job, "io").put(job)
            except BaseException:
                self._submitted.discard(segment.segment_id)
                self._dir_owners.difference_update(keys)
                self._retire_job(job)
                raise
        return True

    def cancel_all(self) -> None:
        """取消尚未终态的任务（``finish_on_close`` 的除外）并拒绝之后的提交；不等待。"""
        with self._lock:
            self._closed = True
            for sid, job in self._jobs.items():
                if sid in self._terminal or job.plan.finish_on_close or job.commit_protected:
                    continue
                self._closing_cancelled.add(sid)
                job.stop_evt.set()
                job.token.cancel("app_close")
        self._transcode_gate.notify()

    def close(self, timeout: float) -> bool:
        """``cancel_all`` 后最多等 ``timeout`` 秒到两条线都空闲；返回是否已空闲。"""
        self.cancel_all()
        return self.wait_idle(timeout)

    def wait_idle(self, timeout: float) -> bool:
        end = time.monotonic() + max(0.0, float(timeout))
        while not self.idle:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.01, remaining))
        return True

    @property
    def idle(self) -> bool:
        with self._lock:
            return not self._jobs and all(lane.idle for lane in self._lanes.values())

    def close_budget_s(self) -> float:
        """尚未终态的任务里最大的关窗预算（如考试裁剪）。"""
        with self._lock:
            pending = [job for sid, job in self._jobs.items() if sid not in self._terminal]
        return max((job.plan.close_budget_s for job in pending), default=0.0)

    # ------------------------------------------------------------------ 执行
    def _advance(self, job: _Job, lane: str) -> None:
        handed_off = False
        try:
            if not job.started:
                job.started = True
                with self._lock:
                    closing = self._closed and not job.plan.finish_on_close
                if closing:
                    self._publish_terminal_safely(
                        job, "cancelled", "应用关闭，后台比对已取消", "app_closing"
                    )
                    return
            steps = job.plan.steps
            while job.index < len(steps):
                step = steps[job.index]
                if not job.commit_protected and self._has_cancel_signal(job):
                    raise Cancelled(job.token.reason)
                if step.lane != lane and not job.commit_protected:
                    self._lane_for(job, step.lane).put(job)
                    handed_off = True
                    return
                outcome = step.run(job.ctx, job.token)
                job.index += 1
                if outcome is not None:
                    self._finish(job, outcome)
                    return
            if job.plan.result is not None:
                if not job.commit_protected and self._has_cancel_signal(job):
                    raise Cancelled(job.token.reason)
                self._finish(job, Terminal("completed", "后台处理完成"))
        except (Cancelled, InterruptedError):
            self._publish_cancelled(job)
        except PostprocessError as exc:
            self._publish_failure(job, str(exc), exc.code)
        except Exception as exc:  # noqa: BLE001 - 后台任务必须失败隔离
            self._publish_failure(job, f"后台比对失败：{exc}", "compare_failed")
        finally:
            if not handed_off:
                self._retire_job(job)

    def _retire_job(self, job: _Job) -> None:
        sid = job.segment.segment_id
        with self._lock:
            if self._jobs.get(sid) is job:
                del self._jobs[sid]
        job.ctx = None

    def _has_cancel_signal(self, job: _Job) -> bool:
        with self._lock:
            return (
                job.segment.segment_id in self._closing_cancelled
                or job.token.cancelled
                or job.stop_evt.is_set()
            )

    def _publish_failure(self, job: _Job, message: str, code: str) -> None:
        if self._is_closing_cancelled(job):
            self._publish_cancelled(job)
        else:
            self._publish_terminal_safely(job, "failed", message, code)

    def _lane_for(self, job: _Job, lane: str) -> _Lane:
        if lane == "io":
            return self._lanes[("io", job.plan.finish_on_close)]
        return self._lanes[(lane, False)]

    def _context(self, job: _Job) -> StepContext:
        segment = job.segment
        views = tuple(segment.views)
        return StepContext(
            segment_id=segment.segment_id,
            segment_dir=segment.directory,
            views=views,
            sources={view: segment.source(view) for view in views},
            frames={view: rec.frames for view, rec in segment.views.items()},
            errors=segment.errors,
            stop_evt=job.stop_evt,
            publish=lambda status, message: self._publish(job, status, message),
            foreground_recording=self._recording_active,
            transcode_gate=self._transcode_gate,
            commit_point=lambda: self._commit_job_output(job),
        )

    def _commit_job_output(self, job: _Job) -> None:
        """与 ``cancel_all`` 共用 ``self._lock`` 线性化不可回滚提交临界点。

        在锁内复核取消：若已取消则立即抛 ``Cancelled`` 由事务回滚原片；否则对仅余终结闸门或末尾步骤的任务
        登记 ``commit_protected``，确保后续关窗不再将已提交产物误写为 ``cancelled/app_closing``。
        """
        with self._lock:
            if job.segment.segment_id in self._terminal or self._has_cancel_signal(job):
                raise Cancelled(job.token.reason or "app_close")
            if _only_terminal_gate_remains(job):
                job.commit_protected = True

    def _finish(self, job: _Job, outcome: Terminal) -> None:
        if job.plan.result is None:
            return
        self._publish(
            job,
            outcome.status,
            outcome.message,
            error_code=outcome.error_code,
            result=outcome.result,
        )

    def _is_closing_cancelled(self, job: _Job) -> bool:
        with self._lock:
            return job.segment.segment_id in self._closing_cancelled

    def _publish_cancelled(self, job: _Job) -> None:
        closing = self._is_closing_cancelled(job)
        self._publish_terminal_safely(
            job,
            "cancelled",
            "应用关闭，后台比对已取消" if closing else "后台比对已取消",
            "app_closing" if closing else "cancelled",
        )

    # ------------------------------------------------------------------ 发布
    def _payload(
        self,
        job: _Job,
        status: SegmentStatus,
        message: str,
        error_code: str | None,
        result: dict[str, Any] | None,
    ) -> dict[str, Any]:
        spec = job.plan.result
        ctx = job.ctx
        warnings = list(ctx.warnings)
        for note in ctx.notes:
            if note not in warnings:
                warnings.append(str(note))
        exam = dict(spec.exam or {})
        has_exam = (
            any(exam.get(key) is not None for key in _EXAM_KEYS)
            or bool(ctx.notes)
            or spec.exam_config is not None
        )
        exam_payload: dict[str, Any] | None = None
        if has_exam:
            exam_payload = {key: exam.get(key) for key in _EXAM_KEYS}
            if spec.exam_config is not None:
                exam_payload["exam_config"] = to_jsonable(spec.exam_config)
        front_tpl_path = _resolve_template_path(spec.front_template, spec.front_templates)
        side_tpl_path = _resolve_template_path(spec.side_template, spec.side_templates)
        result_out = dict(result) if result is not None else None
        if result_out is not None and (
            spec.exam_config is not None or "exam_scoring" in result_out
        ):
            result_out.setdefault("front_video_path", str(ctx.video("front")))
            result_out.setdefault("side_video_path", str(ctx.video("side")))
        return {
            "schema_version": 1,
            "status": status,
            "segment_id": job.segment.segment_id,
            "created_at": job.created_at,
            "completed_at": utc_timestamp() if status in TERMINAL_STATUSES else None,
            "record_skeleton": bool(spec.record_skeleton),
            "auto_compare": bool(spec.auto_compare),
            "front_video_path": str(ctx.video("front")),
            "side_video_path": str(ctx.video("side")),
            "front_template_path": front_tpl_path,
            "side_template_path": side_tpl_path,
            "warnings": warnings,
            "result": result_out,
            "error": None if error_code is None else {"code": error_code, "message": message},
            "exam": exam_payload,
        }

    def _publish(
        self,
        job: _Job,
        status: SegmentStatus,
        message: str,
        *,
        error_code: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        if job.plan.result is None or job.segment.directory is None:
            if (
                job.plan.result is None
                and status == "failed"
                and self._mark_terminal_once(job.segment.segment_id, status)
            ):  # 单摄不写结果 JSON，只把失败告诉订阅者（D-26）
                self._notify(
                    SegmentUpdate(job.segment.segment_id, status, message, error_code=error_code)
                )
            return
        segment_id = job.segment.segment_id
        payload = self._payload(job, status, message, error_code, result)
        update: SegmentUpdate | None = None
        with self._persistence_lock:
            enrichment = self._check_publishable(segment_id, status)
            if enrichment is None:
                return
            try:
                self._write_result(job.segment.directory / "result.json", payload)
            except Exception as exc:
                if enrichment:
                    return
                raise PostprocessError("result_write_failed", f"结果文件写入失败：{exc}") from exc
            with self._lock:  # 终检与终态提交同锁，cancel_all 不能插进中间
                enrichment = self._check_publishable(segment_id, status)
                if enrichment is None:
                    return
                if status in TERMINAL_STATUSES:
                    self._terminal[segment_id] = status
            if not enrichment:
                update = _update_from_payload(payload, message)
        if update is not None:
            self._notify(update)

    def _check_publishable(self, segment_id: str, status: SegmentStatus) -> bool | None:
        """None：已有终态，丢弃；True：取消后的再次取消（只补写路径，不通知）；False：正常发布。

        已被 ``cancel_all`` 取消的片段只能发布 cancelled，其他状态抛 ``Cancelled``。
        """
        with self._lock:
            existing = self._terminal.get(segment_id)
            enrichment = existing == "cancelled" and status == "cancelled"
            if existing is not None and not enrichment:
                return None
            if segment_id in self._closing_cancelled and status != "cancelled":
                raise Cancelled("app_close")
            return enrichment

    def _publish_terminal_safely(
        self, job: _Job, status: SegmentStatus, message: str, error_code: str | None = None
    ) -> None:
        try:
            self._publish(job, status, message, error_code=error_code)
        except Cancelled:
            try:
                self._publish(
                    job, "cancelled", "应用关闭，后台比对已取消", error_code="app_closing"
                )
            except Exception as exc:  # noqa: BLE001 - 持久化失败不得杀死执行线
                self._notify_write_failure(job, exc)
        except Exception as exc:  # noqa: BLE001 - 持久化失败不得杀死执行线
            self._notify_write_failure(job, exc)

    def _mark_terminal_once(self, segment_id: str, status: SegmentStatus) -> bool:
        with self._lock:
            if segment_id in self._terminal:
                return False
            self._terminal[segment_id] = status
            return True

    def _notify_write_failure(self, job: _Job, exc: BaseException) -> None:
        if job.plan.result is None or not self._mark_terminal_once(
            job.segment.segment_id, "failed"
        ):
            return
        self._notify(
            SegmentUpdate(
                segment_id=job.segment.segment_id,
                status="failed",
                message=f"结果文件写入失败：{exc}",
                error_code="result_write_failed",
                exam_run_id=(job.plan.result.exam or {}).get("exam_run_id"),
            )
        )

    def _notify(self, update: SegmentUpdate) -> None:
        if self._on_update is None:
            return
        try:
            self._on_update(update)
        except Exception:
            _logger.warning("录后处理进度订阅回调执行失败：%s", update.segment_id, exc_info=True)


def _resolve_template_path(single: Path, pool: tuple[Path, ...]) -> str:
    if pool and single == Path(""):
        return str(pool[0])
    return str(single)


def _update_from_payload(payload: dict[str, Any], message: str) -> SegmentUpdate:
    result = payload.get("result") or {}
    error = payload.get("error") or {}
    front_raw = result.get("front_video_path") or payload.get("front_video_path")
    side_raw = result.get("side_video_path") or payload.get("side_video_path")
    raw_rule_error = result.get("rule_error")
    return SegmentUpdate(
        segment_id=str(payload["segment_id"]),
        status=payload["status"],
        message=message,
        front_score=result.get("front_score"),
        side_score=result.get("side_score"),
        combined_percent=result.get("combined_percent"),
        error_code=error.get("code"),
        action_scores=tuple(result.get("action_scores") or ()),
        front_video=Path(str(front_raw)) if front_raw else None,
        side_video=Path(str(side_raw)) if side_raw else None,
        exam_run_id=(payload.get("exam") or {}).get("exam_run_id"),
        exam_scoring=result.get("exam_scoring"),
        rule_checks=result.get("rule_checks"),
        rule_error=str(raw_rule_error) if raw_rule_error else None,
        front_video_path=str(front_raw or ""),
        side_video_path=str(side_raw or ""),
    )
