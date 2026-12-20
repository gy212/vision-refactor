# -*- coding: utf-8 -*-
"""录后执行器 ``SegmentFinalizer`` 对象释放、轻量去重与移交取消契约的弱引用回归测试。"""

from __future__ import annotations

import gc
import json
import threading
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from core.foundation.tasks import Cancelled, CancelToken, TaskGroup
from core.recording import (
    TERMINAL_STATUSES,
    CompareGate,
    FinishedSegment,
    PostprocessError,
    ProcessingPlan,
    ResultSpec,
    SegmentFinalizer,
    SegmentMeta,
    SegmentRef,
    SegmentUpdate,
    Step,
    StepContext,
    Terminal,
    Transcode,
    ViewRecording,
    write_result_json,
)
from tests.segment_doubles import dual_segment

Refs = list[tuple[str, weakref.ReferenceType[Any]]]
Action = Callable[[StepContext, CancelToken], Terminal | None]


class _Payload:
    """挂在元数据或步骤闭包里的可弱引用载荷。"""

    def __init__(self, tag: str) -> None:
        self.tag = tag


class _SyncTaskGroup:
    """同步执行且不持有任务引用的最小 TaskGroup 替身。"""

    def spawn(self, name: str, fn: Callable[[CancelToken], Any], **_: Any) -> None:
        del name
        fn(CancelToken())


class _FailFirstTaskGroup:
    """首调 spawn 抛异常、后续委托真实 TaskGroup 的故障注入替身。"""

    def __init__(self) -> None:
        self._failed = False
        self._inner = TaskGroup("reclaim-retry")

    def spawn(self, name: str, fn: Callable[[CancelToken], Any], **kwargs: Any) -> Any:
        if not self._failed:
            self._failed = True
            raise RuntimeError("spawn failed")
        return self._inner.spawn(name, fn, **kwargs)


class _TrackedStep:
    """可弱引用且支持门控与事件打点的步骤替身。"""

    def __init__(
        self,
        lane: str,
        action: Action | None = None,
        entered: threading.Event | None = None,
        gate: threading.Event | None = None,
        exited: threading.Event | None = None,
        payload: _Payload | None = None,
    ) -> None:
        self.lane = lane
        self._action = action
        self._entered = entered
        self._gate = gate
        self._exited = exited
        self._payload = payload

    def run(self, ctx: StepContext, cancel: CancelToken) -> Terminal | None:
        if self._entered is not None:
            self._entered.set()
        if self._gate is not None:
            assert self._gate.wait(5.0), f"gate timeout on lane={self.lane}"
        try:
            return None if self._action is None else self._action(ctx, cancel)
        finally:
            if self._exited is not None:
                self._exited.set()


class _UpdateRecorder:
    """线程安全地收集终态 SegmentUpdate 并提供计数与等待辅助。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[SegmentUpdate] = []

    def __call__(self, update: SegmentUpdate) -> None:
        if update.status in TERMINAL_STATUSES:
            with self._lock:
                self._items.append(update)

    def wait_count(self, count: int, timeout: float = 15.0) -> list[SegmentUpdate]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if len(self._items) >= count:
                    return list(self._items)
            time.sleep(0.01)
        with self._lock:
            raise AssertionError(f"expected {count} terminals, got {len(self._items)}")

    def for_id(self, sid: str) -> list[tuple[str, str | None]]:
        with self._lock:
            return [(u.status, u.error_code) for u in self._items if u.segment_id == sid]

    def snapshot(self) -> list[tuple[str, str, str | None]]:
        with self._lock:
            return [(u.segment_id, u.status, u.error_code) for u in self._items]


def _track(refs: Refs, label: str, obj: Any) -> None:
    refs.append((label, weakref.ref(obj)))


def _assert_collected(refs: Refs, ctx: str) -> None:
    gc.collect()
    gc.collect()
    alive = [f"{name}:{type(ref()).__name__}" for name, ref in refs if ref() is not None]
    assert not alive, f"retained ({ctx}): {alive[:12]} (total={len(alive)})"


def _assert_alive(refs: Refs, ctx: str) -> None:
    dead = [name for name, ref in refs if ref() is None]
    assert not dead, f"released early ({ctx}): {dead}"


def _make_step(
    lane: str,
    tag: str,
    inner: Action | None = None,
    *,
    entered: threading.Event | None = None,
    gate: threading.Event | None = None,
    exited: threading.Event | None = None,
) -> tuple[_TrackedStep, Refs]:
    sp, cp = _Payload(f"step-{tag}"), _Payload(f"closure-{tag}")

    def action(ctx: StepContext, cancel: CancelToken) -> Terminal | None:
        _ = cp.tag
        return None if inner is None else inner(ctx, cancel)

    step = _TrackedStep(lane, action, entered, gate, exited, sp)
    refs: Refs = []
    for name, obj in (("step", step), ("sp", sp), ("cp", cp)):
        _track(refs, f"{tag}.{name}", obj)
    return step, refs


def _make_segment(
    base: Path, stamp: str, tag: str, single: bool = False, suffix: str = ".mp4"
) -> tuple[FinishedSegment, Refs]:
    payload = _Payload(f"meta-{tag}")
    meta = SegmentMeta(base_dir=base, context=payload)
    views = ("front",) if single else ("front", "side")
    ref = SegmentRef(stamp=stamp, views=views, meta=meta)
    seg_dir = ref.directory
    recordings: dict[str, ViewRecording] = {}
    for view in views:
        if single:
            path = ref.target(view)
        else:
            assert seg_dir is not None
            path = seg_dir / f"{view}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(view.encode("ascii"))
        recordings[view] = ViewRecording(path, 12, None)
    seg = FinishedSegment(ref=ref, views=recordings, started=True)
    refs: Refs = []
    for name, obj in (("seg", seg), ("ref", ref), ("meta", meta), ("payload", payload)):
        _track(refs, f"{tag}.{name}", obj)
    return seg, refs


def _submit(
    fin: SegmentFinalizer,
    base: Path,
    stamp: str,
    tag: str,
    steps: tuple[Step, ...] = (),
    result: ResultSpec | None = None,
    *,
    finish_on_close: bool = False,
    budget_s: float = 0.0,
    single: bool = False,
    suffix: str = ".mp4",
    extra: Refs | None = None,
    expect: bool = True,
) -> tuple[str, Path | None, Refs]:
    seg, refs = _make_segment(base, stamp, tag, single, suffix)
    plan = ProcessingPlan(
        steps, result=result, finish_on_close=finish_on_close, close_budget_s=budget_s
    )
    _track(refs, f"{tag}.plan", plan)
    if result is not None:
        _track(refs, f"{tag}.result", result)
    refs.extend(extra or ())
    assert fin.submit(seg, plan) is expect, f"{tag}: unexpected submit result"
    return seg.segment_id, seg.directory, refs


def _dup_probe(fin: SegmentFinalizer, sid: str, directory: Path) -> bool:
    seg = dual_segment(sid, directory, directory / "front.mp4", directory / "side.mp4")
    return fin.submit(seg, ProcessingPlan((), close_budget_s=1.0))


def _assert_dup_rejected(
    fin: SegmentFinalizer, base: Path, sid: str, seg_dir: Path, tag: str, *, symlink: bool = False
) -> None:
    fresh = base / f"{tag}_fresh"
    fresh.mkdir()
    assert not _dup_probe(fin, sid, fresh)
    assert not _dup_probe(fin, f"{tag}_dup", seg_dir)
    assert not _dup_probe(fin, f"{tag}_alias", seg_dir / ".." / seg_dir.name)
    if symlink:
        link = base / f"{tag}_link"
        try:
            link.symlink_to(seg_dir, target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        assert not _dup_probe(fin, f"{tag}_symlink", link)


def _read_json(seg_dir: Path) -> dict[str, Any]:
    return json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))


def _raise_post(_ctx: StepContext, _cancel: CancelToken) -> Terminal | None:
    raise PostprocessError("step_boom", "步骤失败")


def _raise_runtime(_ctx: StepContext, _cancel: CancelToken) -> Terminal | None:
    raise RuntimeError("unexpected boom")


def _fail_write(_path: Path, _payload: dict[str, Any]) -> None:
    raise OSError("disk full")


# --------------------------------------------------------------------------- T1 / T2


@pytest.mark.parametrize("mode", ["sync", "threaded"])
def test_100_empty_plans_release_objects_and_keep_dedup(tmp_path: Path, mode: str) -> None:
    fin = SegmentFinalizer(tasks=_SyncTaskGroup()) if mode == "sync" else SegmentFinalizer()
    refs: Refs = []
    items: list[tuple[str, Path]] = []
    for i in range(100):
        sid, seg_dir, r = _submit(
            fin, tmp_path, f"20261220_100000_{i:06d}", f"{mode}-{i}", budget_s=15.0
        )
        assert seg_dir is not None
        items.append((sid, seg_dir))
        refs.extend(r)

    assert fin.wait_idle(5.0) and fin.close_budget_s() == 0.0
    _assert_collected(refs, f"T1-{mode}")
    for idx in (0, 50, 99):
        sid, seg_dir = items[idx]
        _assert_dup_rejected(fin, tmp_path, sid, seg_dir, f"t1_{idx}")
        assert not (seg_dir / "result.json").exists()


def test_100_result_plans_release_objects_and_keep_dedup(tmp_path: Path) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec)
    refs: Refs = []
    items: list[tuple[str, Path]] = []
    for i in range(100):
        io_s, io_r = _make_step("io", f"r{i}.io")
        an_s, an_r = _make_step("analysis", f"r{i}.an")
        sid, seg_dir, r = _submit(
            fin,
            tmp_path,
            f"20261220_110000_{i:06d}",
            f"r{i}",
            (io_s, an_s),
            ResultSpec(),
            budget_s=15.0,
            extra=[*io_r, *an_r],
        )
        del io_s, io_r, an_s, an_r
        assert seg_dir is not None
        items.append((sid, seg_dir))
        refs.extend(r)

    terminals = rec.wait_count(100)
    assert fin.wait_idle(5.0) and fin.close_budget_s() == 0.0
    assert {u.segment_id for u in terminals} == {sid for sid, _ in items}
    assert len(terminals) == 100 and all(u.status == "completed" for u in terminals)
    _assert_collected(refs, "T2")
    for idx in (0, 50, 99):
        sid, seg_dir = items[idx]
        original = (seg_dir / "result.json").read_text(encoding="utf-8")
        assert json.loads(original)["status"] == "completed"
        _assert_dup_rejected(fin, tmp_path, sid, seg_dir, f"t2_{idx}", symlink=True)
        assert (seg_dir / "result.json").read_text(encoding="utf-8") == original


# --------------------------------------------------------------------------- T3 / T4

_T3_CASES: dict[str, tuple[Action | None, bool, bool, list[tuple[str, str | None]]]] = {
    "completed": (None, False, True, [("completed", None)]),
    "failed_postprocess": (_raise_post, False, True, [("failed", "step_boom")]),
    "failed_runtime": (_raise_runtime, False, True, [("failed", "compare_failed")]),
    "failed_write_result": (None, False, False, [("failed", "result_write_failed")]),
    "single_finish_ok": (None, True, False, []),
    "single_finish_failed": (_raise_post, True, False, [("failed", "step_boom")]),
}


def _submit_t3_case(
    fin: SegmentFinalizer, tmp_path: Path, case: str
) -> tuple[str, Path | None, bool, list[tuple[str, str | None]], Refs]:
    step_refs: Refs = []
    if case in ("skipped_skeleton", "skipped_no_compare"):
        skel = case == "skipped_skeleton"
        auto_cmp = skel
        gate = CompareGate(record_skeleton=skel, auto_compare=auto_cmp)
        _track(step_refs, "gate", gate)
        steps: tuple[Step, ...] = (gate,)
        spec: ResultSpec | None = ResultSpec(record_skeleton=skel, auto_compare=auto_cmp)
        single, expect_file = False, True
        code = "annotated_recording" if skel else "auto_compare_disabled"
        expected = [("skipped", code)]
    else:
        action, single, expect_file, expected = _T3_CASES[case]
        step, step_refs = _make_step("io", case, action)
        steps, spec = (step,), None if single else ResultSpec()
    sid, seg_dir, refs = _submit(
        fin,
        tmp_path,
        "20261220_120000_000001",
        case,
        steps,
        spec,
        finish_on_close=single,
        budget_s=10.0,
        single=single,
        extra=step_refs,
    )
    return sid, seg_dir, expect_file, expected, refs


@pytest.mark.parametrize("case", [*_T3_CASES, "skipped_skeleton", "skipped_no_compare"])
def test_all_terminal_paths_release_objects_and_notify_once(tmp_path: Path, case: str) -> None:
    rec = _UpdateRecorder()
    writer = _fail_write if case == "failed_write_result" else write_result_json
    fin = SegmentFinalizer(on_update=rec, write_result=writer)
    sid, seg_dir, expect_file, expected, refs = _submit_t3_case(fin, tmp_path, case)
    assert fin.wait_idle(5.0)
    fin.cancel_all()
    fin.cancel_all()
    assert fin.wait_idle(5.0) and fin.close_budget_s() == 0.0
    assert rec.for_id(sid) == expected
    if expect_file and seg_dir is not None:
        assert _read_json(seg_dir)["status"] == expected[0][0]
    elif seg_dir is not None:
        assert not (seg_dir / "result.json").exists()
    _assert_collected(refs, f"T3-{case}")


def test_failed_job_blocks_same_id_and_dir_but_allows_new_retry(tmp_path: Path) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec)
    s1, r1 = _make_step("io", "r1", _raise_post)
    sid1, dir1, refs1 = _submit(
        fin, tmp_path, "20261220_130000_000001", "r1", (s1,), ResultSpec(), budget_s=12.0, extra=r1
    )
    del s1, r1
    assert dir1 is not None and fin.wait_idle(5.0)
    assert rec.for_id(sid1) == [("failed", "step_boom")]
    first_json = (dir1 / "result.json").read_text(encoding="utf-8")
    _assert_collected(refs1, "T4-r1")

    _assert_dup_rejected(fin, tmp_path, sid1, dir1, "t4")
    assert (dir1 / "result.json").read_text(encoding="utf-8") == first_json
    assert len(rec.snapshot()) == 1

    s2, r2 = _make_step("io", "r2")
    sid2, dir2, refs2 = _submit(
        fin, tmp_path, "20261220_130000_000002", "r2", (s2,), ResultSpec(), budget_s=12.0, extra=r2
    )
    del s2, r2
    assert dir2 is not None and fin.wait_idle(5.0)
    assert rec.for_id(sid2) == [("completed", None)]
    assert _read_json(dir2)["status"] == "completed" and len(rec.snapshot()) == 2
    _assert_collected(refs2, "T4-r2")


# --------------------------------------------------------------------------- T5 / T6


def _stage_queued(
    fin: SegmentFinalizer,
    base: Path,
    direction: str,
    budget_s: float,
    tail: tuple[Step, Refs] | None = None,
) -> tuple[str, Path, threading.Event, threading.Event, Refs]:
    release, tgt_entered = threading.Event(), threading.Event()
    t_steps = (tail[0],) if tail is not None else ()
    t_refs = tail[1] if tail is not None else []
    if direction == "io_to_analysis":
        a_in = threading.Event()
        a_s, a_r = _make_step("analysis", "blk", entered=a_in, gate=release)
        _submit(
            fin,
            base,
            "20261220_140000_000001",
            "blk",
            (a_s,),
            ResultSpec(),
            budget_s=1.0,
            extra=a_r,
        )
        assert a_in.wait(5.0)
        b_io, b_io_r = _make_step("io", "t.io")
        b_an, b_an_r = _make_step("analysis", "t.an", entered=tgt_entered)
        sid_b, dir_b, refs = _submit(
            fin,
            base,
            "20261220_140000_000002",
            "tgt",
            (b_io, b_an, *t_steps),
            ResultSpec(),
            budget_s=budget_s,
            extra=[*b_io_r, *b_an_r, *t_refs],
        )
        c_done = threading.Event()
        c_s, c_r = _make_step("io", "sent", entered=c_done)
        _submit(
            fin,
            base,
            "20261220_140000_000003",
            "sent",
            (c_s,),
            ResultSpec(),
            budget_s=0.5,
            extra=c_r,
        )
        assert c_done.wait(5.0)
    else:
        b_in, b_rel, b_out = threading.Event(), threading.Event(), threading.Event()
        b_io1, b_io1_r = _make_step("io", "t.io1")
        b_an, b_an_r = _make_step("analysis", "t.an", entered=b_in, gate=b_rel, exited=b_out)
        b_io2, b_io2_r = _make_step("io", "t.io2", entered=tgt_entered)
        sid_b, dir_b, refs = _submit(
            fin,
            base,
            "20261220_140000_000002",
            "tgt",
            (b_io1, b_an, b_io2, *t_steps),
            ResultSpec(),
            budget_s=budget_s,
            extra=[*b_io1_r, *b_an_r, *b_io2_r, *t_refs],
        )
        assert b_in.wait(5.0)
        a_in = threading.Event()
        a_s, a_r = _make_step("io", "blk", entered=a_in, gate=release)
        _submit(
            fin,
            base,
            "20261220_140000_000001",
            "blk",
            (a_s,),
            ResultSpec(),
            budget_s=1.0,
            extra=a_r,
        )
        assert a_in.wait(5.0)
        b_rel.set()
        assert b_out.wait(5.0)
        time.sleep(0.05)
    assert dir_b is not None
    return sid_b, dir_b, release, tgt_entered, refs


@pytest.mark.parametrize("direction", ["io_to_analysis", "analysis_to_io"])
def test_handoff_keeps_job_alive_and_budget_until_final_completion(
    tmp_path: Path, direction: str
) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec)
    sid_b, dir_b, release, tgt_entered, b_refs = _stage_queued(fin, tmp_path, direction, 42.0)
    assert not tgt_entered.is_set() and not fin.idle and fin.close_budget_s() == 42.0
    _assert_alive(b_refs, f"T5-queued-{direction}")

    release.set()
    assert tgt_entered.wait(5.0) and fin.wait_idle(5.0)
    assert fin.idle and fin.close_budget_s() == 0.0
    assert rec.for_id(sid_b) == [("completed", None)]
    assert _read_json(dir_b)["status"] == "completed"
    _assert_collected(b_refs, f"T5-done-{direction}")


def _build_t6_steps(
    direction: str,
    timing: str,
    entered: threading.Event,
    gate: threading.Event,
    down: Step,
    dr: Refs,
) -> tuple[tuple[Step, ...], Refs]:
    seq = {
        ("io_to_analysis", "in_source"): ("io",),
        ("io_to_analysis", "in_target"): ("io", "analysis"),
        ("analysis_to_io", "in_source"): ("io", "analysis"),
        ("analysis_to_io", "in_target"): ("io", "analysis", "io"),
    }[(direction, timing)]
    steps: list[Step] = []
    refs: Refs = list(dr)
    for idx, lane in enumerate(seq):
        is_last = idx == len(seq) - 1
        s, r = _make_step(
            lane, f"s{idx}", entered=entered if is_last else None, gate=gate if is_last else None
        )
        steps.append(s)
        refs.extend(r)
    steps.append(down)
    return tuple(steps), refs


@pytest.mark.parametrize("direction", ["io_to_analysis", "analysis_to_io"])
@pytest.mark.parametrize("timing", ["in_source", "queued_target", "in_target"])
def test_cancel_during_handoff_prevents_downstream_and_releases_objects(
    tmp_path: Path, direction: str, timing: str
) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec)
    down_ran = threading.Event()
    down, down_r = _make_step(
        "analysis" if direction == "io_to_analysis" else "io", "down", entered=down_ran
    )

    if timing == "queued_target":
        sid, seg_dir, release, tgt_entered, refs = _stage_queued(
            fin, tmp_path, direction, 30.0, tail=(down, down_r)
        )
        del down, down_r
        assert not tgt_entered.is_set()
        fin.cancel_all()
        release.set()
    else:
        entered, gate, tgt_entered = threading.Event(), threading.Event(), threading.Event()
        steps, extra = _build_t6_steps(direction, timing, entered, gate, down, down_r)
        del down, down_r
        sid, seg_dir, refs = _submit(
            fin,
            tmp_path,
            "20261220_150000_000001",
            f"{direction}-{timing}",
            steps,
            ResultSpec(),
            budget_s=30.0,
            extra=extra,
        )
        del steps, extra
        assert entered.wait(5.0)
        fin.cancel_all()
        gate.set()

    assert seg_dir is not None and fin.close(5.0)
    fin.cancel_all()
    assert not down_ran.is_set() and (timing != "queued_target" or not tgt_entered.is_set())
    assert rec.for_id(sid) == [("cancelled", "app_closing")]
    payload = _read_json(seg_dir)
    assert payload["status"] == "cancelled" and payload["error"]["code"] == "app_closing"
    assert fin.close_budget_s() == 0.0
    _assert_collected(refs, f"T6-{direction}-{timing}")


# --------------------------------------------------------------------------- T7 / T8 / T9


@pytest.mark.parametrize("fail_second_write", [False, True])
def test_cancelled_path_enrichment_preserves_contract_and_releases(
    tmp_path: Path, fail_second_write: bool
) -> None:
    rec = _UpdateRecorder()
    writes = 0

    def controlled_writer(path: Path, payload: dict[str, Any]) -> None:
        nonlocal writes
        writes += 1
        if fail_second_write and writes >= 2:
            raise OSError("disk full on enrichment")
        write_result_json(path, payload)

    def publish_then_enrich(ctx: StepContext, _cancel: CancelToken) -> Terminal | None:
        initial = ctx.sources["front"]
        ctx.videos["front"] = initial
        ctx.publish("cancelled", "先发布取消")
        final_mp4 = initial.with_suffix(".mp4")
        final_mp4.write_bytes(b"h264")
        ctx.videos["front"] = final_mp4
        raise Cancelled("manual_cancel")

    fin = SegmentFinalizer(on_update=rec, write_result=controlled_writer)
    step, step_r = _make_step("io", "enrich", publish_then_enrich)
    sid, seg_dir, refs = _submit(
        fin,
        tmp_path,
        "20261220_160000_000001",
        f"t7-{fail_second_write}",
        (step,),
        ResultSpec(),
        suffix=".avi",
        extra=step_r,
    )
    del step, step_r
    assert seg_dir is not None and fin.wait_idle(5.0)
    assert rec.for_id(sid) == [("cancelled", None)]
    payload = _read_json(seg_dir)
    assert payload["status"] == "cancelled"
    if fail_second_write:
        assert payload["error"] is None
        assert Path(payload["front_video_path"]).name == "front.avi"
    else:
        assert Path(payload["front_video_path"]).name == "front.mp4"
    assert fin.close_budget_s() == 0.0
    _assert_collected(refs, f"T7-{fail_second_write}")


def _make_tracked_transcode(
    ready: threading.Event, allow: threading.Event
) -> tuple[Transcode, Refs]:
    payload = _Payload("transcode-closure")

    def fake_transcode(path: Path, _stop_evt: threading.Event) -> Path:
        _ = payload.tag
        out = path.with_suffix(".mp4")
        out.write_bytes(b"h264")
        path.unlink()
        ready.set()
        assert allow.wait(5.0)
        return out

    step = Transcode(transcode=fake_transcode)
    refs: Refs = []
    _track(refs, "tx.step", step)
    _track(refs, "tx.payload", payload)
    return step, refs


def test_inflight_cancel_all_enriches_transcode_path_and_releases(tmp_path: Path) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec)
    ready, allow, down_ran = threading.Event(), threading.Event(), threading.Event()
    tx_step, tx_r = _make_tracked_transcode(ready, allow)
    down, down_r = _make_step("analysis", "after_tx", entered=down_ran)
    sid, seg_dir, refs = _submit(
        fin,
        tmp_path,
        "20261220_160000_000002",
        "t7c",
        (tx_step, down),
        ResultSpec(),
        suffix=".avi",
        extra=[*tx_r, *down_r],
    )
    del tx_step, tx_r, down, down_r
    assert seg_dir is not None and ready.wait(5.0)
    fin.cancel_all()
    assert _read_json(seg_dir)["status"] == "transcoding"

    allow.set()
    assert fin.close(5.0) and not down_ran.is_set()
    assert rec.for_id(sid) == [("cancelled", "app_closing")]
    payload = _read_json(seg_dir)
    assert payload["status"] == "cancelled" and payload["error"]["code"] == "app_closing"
    assert payload["front_video_path"] == str(seg_dir / "front.mp4")
    assert fin.close_budget_s() == 0.0
    _assert_collected(refs, "T7c")


def test_finish_on_close_accepts_after_cancel_and_releases_objects(tmp_path: Path) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec)
    fin.cancel_all()
    _, _, rej_refs = _submit(
        fin, tmp_path, "20261220_170000_000001", "rej", (), ResultSpec(), expect=False
    )
    _assert_collected(rej_refs, "T8-rejected")

    threads: list[tuple[str, bool]] = []

    def rec_ok(_ctx: StepContext, _cancel: CancelToken) -> Terminal | None:
        cur = threading.current_thread()
        threads.append((cur.name, cur.daemon))
        return None

    def rec_fail(_ctx: StepContext, _cancel: CancelToken) -> Terminal | None:
        rec_ok(_ctx, _cancel)
        raise PostprocessError("single_err", "单摄失败")

    ok_s, ok_r = _make_step("io", "ok", rec_ok)
    fail_s, fail_r = _make_step("io", "fail", rec_fail)
    _, _, refs_ok = _submit(
        fin,
        tmp_path,
        "20261220_170000_000002",
        "ok",
        (ok_s,),
        finish_on_close=True,
        single=True,
        extra=ok_r,
    )
    fail_sid, _, refs_fail = _submit(
        fin,
        tmp_path,
        "20261220_170000_000003",
        "fail",
        (fail_s,),
        finish_on_close=True,
        single=True,
        extra=fail_r,
    )
    del ok_s, ok_r, fail_s, fail_r
    assert fin.wait_idle(5.0)
    fin.cancel_all()
    assert threads == [("finalizer/segment-finalizer/io-finish", False)] * 2
    assert rec.snapshot() == [(fail_sid, "failed", "single_err")]
    assert fin.close_budget_s() == 0.0
    _assert_collected([*refs_ok, *refs_fail], "T8-finish")


def _submit_expecting_spawn_error(fin: SegmentFinalizer, base: Path, stamp: str) -> Refs:
    step, step_r = _make_step("io", "sf")
    seg, refs = _make_segment(base, stamp, "sf")
    spec = ResultSpec()
    plan = ProcessingPlan((step,), result=spec, close_budget_s=20.0)
    _track(refs, "sf.plan", plan)
    _track(refs, "sf.result", spec)
    refs.extend(step_r)
    with pytest.raises(RuntimeError, match="spawn failed"):
        fin.submit(seg, plan)
    return refs


def test_spawn_failure_rolls_back_and_releases_without_polluting_dedup(tmp_path: Path) -> None:
    rec = _UpdateRecorder()
    fin = SegmentFinalizer(on_update=rec, tasks=_FailFirstTaskGroup())
    stamp = "20261220_180000_000001"

    refs1 = _submit_expecting_spawn_error(fin, tmp_path, stamp)
    assert fin.idle and fin.close_budget_s() == 0.0
    _assert_collected(refs1, "T9-fail")

    ok_s, ok_r = _make_step("io", "sr")
    sid, seg_dir, refs2 = _submit(
        fin, tmp_path, stamp, "sr", (ok_s,), ResultSpec(), budget_s=20.0, extra=ok_r
    )
    del ok_s, ok_r
    assert seg_dir is not None and fin.wait_idle(5.0)
    assert rec.for_id(sid) == [("completed", None)]
    assert _read_json(seg_dir)["status"] == "completed" and fin.close_budget_s() == 0.0
    _assert_collected(refs2, "T9-retry")
