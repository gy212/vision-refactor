"""SegmentFinalizer 按双路处理计划（检查 → 转码 → 校验 → 比对开关 → 考试池评分）执行录后处理。

P4 前这些用例针对 ``apps.recording_postprocess.DualRecordingPostProcessor``；迁移后用下面的
``DualRecordingJob`` / ``DualRecordingPostProcessor`` 测试替身保留原任务形状（片段 + 模板 + 开关），
内部换成片段替身 + ``ProcessingPlan`` 提交给 ``SegmentFinalizer``，断言不变（D-13）。
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.media.segment_layout as segment_layout
import core.recording.steps as recording_steps
from core.recording import (
    PostprocessError,
    ProcessingPlan,
    ResultSpec,
    SegmentFinalizer,
    SegmentUpdate as PostprocessUpdate,
    StepDeps,
    default_template_paths,
    dual_segment_steps,
    validate_auto_compare_template_lists,
    validate_auto_compare_templates,
    validate_template_pair,
    write_result_json,
)
from core.recording.steps import default_model_available, default_transcode, default_video_validator
from core.evaluation.matching.engine import match_video
from tests.segment_doubles import dual_segment


@dataclass(frozen=True)
class DualRecordingJob:
    segment_id: str
    segment_dir: Path
    front_source: Path
    side_source: Path
    front_frames: int
    side_frames: int
    front_template: Path
    side_template: Path
    record_skeleton: bool = False
    auto_compare: bool = True
    front_error: str | None = None
    side_error: str | None = None

    def segment(self):
        return dual_segment(
            self.segment_id,
            self.segment_dir,
            self.front_source,
            self.side_source,
            front_frames=self.front_frames,
            side_frames=self.side_frames,
            front_error=self.front_error,
            side_error=self.side_error,
        )

    def plan(self, deps: StepDeps) -> ProcessingPlan:
        steps = dual_segment_steps(
            record_skeleton=self.record_skeleton,
            auto_compare=self.auto_compare,
            front_templates=(self.front_template,),
            side_templates=(self.side_template,),
            deps=deps,
        )
        return ProcessingPlan(
            steps,
            result=ResultSpec(
                record_skeleton=self.record_skeleton,
                auto_compare=self.auto_compare,
                front_template=self.front_template,
                side_template=self.side_template,
            ),
        )


class DualRecordingPostProcessor:
    """把旧任务形状提交给 ``SegmentFinalizer``；``write_result_json`` 可在构造后替换。"""

    def __init__(
        self,
        *,
        on_update=None,
        transcode=default_transcode,
        compare=match_video,
        video_validator=default_video_validator,
        model_available=default_model_available,
    ) -> None:
        self.deps = StepDeps(
            transcode=transcode,
            video_validator=video_validator,
            compare=compare,
            model_available=model_available,
        )
        self.write_result_json = write_result_json
        self.finalizer = SegmentFinalizer(
            on_update=on_update,
            write_result=lambda path, payload: self.write_result_json(path, payload),
        )

    def submit(self, job: DualRecordingJob) -> bool:
        return self.finalizer.submit(job.segment(), job.plan(self.deps))

    def cancel_all(self) -> None:
        self.finalizer.cancel_all()

    def close(self, timeout: float) -> bool:
        return self.finalizer.close(timeout)

    def wait_idle(self) -> None:
        assert self.finalizer.wait_idle(3.0)

    @property
    def busy(self) -> bool:
        return not self.finalizer.idle

    def publish_cancelled(self, job: DualRecordingJob) -> None:
        """模拟另一处先发布了取消终态（如关窗路径）。"""
        finalizer = self.finalizer
        finalizer._publish_terminal_safely(
            finalizer._jobs[job.segment_id], "cancelled", "后台比对已取消", "cancelled"
        )


_IO_THREAD = "finalizer/segment-finalizer/io"


def _job(
    root: Path,
    segment_id: str,
    *,
    skeleton: bool = False,
    auto_compare: bool = True,
    front_frames: int = 12,
    side_frames: int = 12,
    suffix: str = ".mp4",
) -> DualRecordingJob:
    segment_dir = root / segment_id
    segment_dir.mkdir(parents=True)
    front = segment_dir / f"front{suffix}"
    side = segment_dir / f"side{suffix}"
    front.write_bytes(b"front-video")
    side.write_bytes(b"side-video")
    # 用临时 heavy 正/侧模板，避免依赖仓库 templates/ 是否齐全（仅一侧存在会走真实单流比对）。
    front_template = segment_dir / "front_template.npz"
    side_template = segment_dir / "side_template.npz"
    _write_template(front_template)
    _write_template(side_template)
    return DualRecordingJob(
        segment_id=segment_id,
        segment_dir=segment_dir,
        front_source=front,
        side_source=side,
        front_frames=front_frames,
        side_frames=side_frames,
        front_template=front_template,
        side_template=side_template,
        record_skeleton=skeleton,
        auto_compare=auto_compare,
    )


def _result(score: float = 0.86):
    """单模板比对结果（CompareResult 形状）：score + 匹配窗口。"""
    return SimpleNamespace(
        score=score,
        start_frame=0,
        end_frame=10,
    )


def _pool_result(template_paths, score: float = 0.86):
    """池级比对结果：与 template_paths 同序的 CompareResult 列表。"""
    return [_result(score) for _ in template_paths]


def _wait(event: threading.Event) -> None:
    assert event.wait(3.0), "postprocess worker did not reach a terminal state"


def test_fixed_templates_default_paths_and_auto_compare_contract(tmp_path: Path) -> None:
    """默认路径名固定；一条龙仅当两侧都缺才 template_missing。"""
    front, side = default_template_paths()
    assert front.name == "standard_front_heavy.npz"
    assert side.name == "standard_side_heavy.npz"
    # 两侧都缺 → 报错
    with pytest.raises(PostprocessError) as both_missing:
        validate_auto_compare_templates(tmp_path / "no_front.npz", tmp_path / "no_side.npz")
    assert both_missing.value.code == "template_missing"
    # 仅一侧可用 → 通过
    only = tmp_path / "only_side.npz"
    _write_template(only)
    f, s = validate_auto_compare_templates(tmp_path / "no_front.npz", only)
    assert f is None
    assert s == only


def test_template_pool_skips_template_with_malformed_meta(tmp_path: Path) -> None:
    """meta 不是字典的坏模板只跳过，不拖垮同池的可用模板。"""
    good = tmp_path / "good.npz"
    _write_template(good, shape=(5, 22, 2))
    bad = tmp_path / "bad_meta.npz"
    np.savez(bad, features=np.zeros((5, 22, 2), dtype=np.float32), meta="not-a-dict")
    front, side = validate_auto_compare_template_lists([bad, good], [bad])
    assert front == [good]
    assert side == []


def test_fifo_single_consumer_and_atomic_completed_results(tmp_path: Path) -> None:
    updates: list[PostprocessUpdate] = []
    terminal = threading.Event()
    order: list[str] = []
    concurrency = 0
    max_concurrency = 0
    lock = threading.Lock()

    def compare(template_paths, video, **kwargs):
        nonlocal concurrency, max_concurrency
        assert kwargs == {
            "pose_variant": "heavy",
            "workers": 1,
            "stop_evt": kwargs["stop_evt"],
        }
        with lock:
            concurrency += 1
            max_concurrency = max(max_concurrency, concurrency)
        order.append(Path(video).parent.name)
        time.sleep(0.03)
        with lock:
            concurrency -= 1
        return _pool_result(template_paths)

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if sum(item.status == "completed" for item in updates) == 2:
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    first = _job(tmp_path, "record_first")
    second = _job(tmp_path, "record_second")
    try:
        assert processor.submit(first)
        assert processor.submit(second)
        assert not processor.submit(first)
        _wait(terminal)
    finally:
        processor.close(1.0)

    # 每个 job 正/侧各一池 → 各调一次池比对；FIFO 保证 first 两次全部先于 second。
    assert order == ["record_first", "record_first", "record_second", "record_second"]
    assert max_concurrency == 1
    assert [item.segment_id for item in updates if item.status == "queued"] == [
        "record_first",
        "record_second",
    ]
    for segment_id in ("record_first", "record_second"):
        segment_updates = [item for item in updates if item.segment_id == segment_id]
        assert segment_updates[0].status == "queued"
    for job in (first, second):
        result_path = job.segment_dir / "result.json"
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 1
        assert set(payload) == {
            "schema_version",
            "status",
            "segment_id",
            "created_at",
            "completed_at",
            "record_skeleton",
            "auto_compare",
            "front_video_path",
            "side_video_path",
            "front_template_path",
            "side_template_path",
            "warnings",
            "result",
            "error",
            "exam",
        }
        assert payload["status"] == "completed"
        assert payload["segment_id"] == job.segment_id
        assert payload["created_at"]
        assert payload["completed_at"]
        assert payload["record_skeleton"] is False
        assert payload["auto_compare"] is True
        assert payload["front_video_path"] == str(job.front_source)
        assert payload["side_video_path"] == str(job.side_source)
        assert payload["front_template_path"] == str(job.front_template)
        assert payload["side_template_path"] == str(job.side_template)
        assert payload["warnings"] == []
        assert set(payload["result"]) == {
            "front_score",
            "side_score",
            "combined_score",
            "combined_percent",
            "front_matches",
            "side_matches",
            "front_segment",
            "side_segment",
            "action_scores",
            "rule_checks",
            "rule_error",
        }
        # 正/侧各 1 模板，各出 0.86 → 加权综合仍 0.86 → 86
        assert payload["result"]["front_score"] == pytest.approx(0.86)
        assert payload["result"]["side_score"] == pytest.approx(0.86)
        assert payload["result"]["combined_percent"] == 86
        assert payload["result"]["front_segment"] == {"start": 0, "end": 10}
        assert len(payload["result"]["action_scores"]) == 2
        assert payload["error"] is None
        assert list(job.segment_dir.glob(".result.*.tmp")) == []


def test_submit_reserves_resolved_segment_directory_for_processor_lifetime(
    tmp_path: Path,
) -> None:
    completed = threading.Event()
    compare_ids: list[str] = []
    updates: list[PostprocessUpdate] = []

    first = _job(tmp_path, "record_directory_owner")
    alias_dir = first.segment_dir / ".." / first.segment_dir.name
    second = DualRecordingJob(
        segment_id="record_directory_intruder",
        segment_dir=alias_dir,
        front_source=alias_dir / first.front_source.name,
        side_source=alias_dir / first.side_source.name,
        front_frames=first.front_frames,
        side_frames=first.side_frames,
        front_template=first.front_template,
        side_template=first.side_template,
    )

    def compare(template_paths, video, **_kwargs):
        compare_ids.append(Path(video).parent.name)
        return _pool_result(template_paths)

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.segment_id == first.segment_id and update.status == "completed":
            completed.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(first)
        _wait(completed)
        result_path = first.segment_dir / "result.json"
        original_result = result_path.read_text(encoding="utf-8")

        assert alias_dir.resolve() == first.segment_dir.resolve()
        assert not processor.submit(second)
        processor.wait_idle()
    finally:
        processor.close(1.0)

    # 正/侧各一模板 → 比对两次，均属 first
    assert compare_ids == [first.segment_id, first.segment_id]
    assert {update.segment_id for update in updates} == {first.segment_id}
    assert result_path.read_text(encoding="utf-8") == original_result
    assert json.loads(original_result)["segment_id"] == first.segment_id


@pytest.mark.skipif(os.name != "nt", reason="Windows namespace alias contract")
def test_submit_reserves_windows_extended_path_directory_identity(
    tmp_path: Path,
) -> None:
    completed = threading.Event()
    compare_calls = 0
    first = _job(tmp_path, "record_windows_directory_owner")
    extended_dir = Path("\\\\?\\" + str(first.segment_dir.resolve()))
    assert os.path.samefile(first.segment_dir, extended_dir)

    def alias_job(segment_id: str) -> DualRecordingJob:
        return DualRecordingJob(
            segment_id=segment_id,
            segment_dir=extended_dir,
            front_source=extended_dir / first.front_source.name,
            side_source=extended_dir / first.side_source.name,
            front_frames=first.front_frames,
            side_frames=first.side_frames,
            front_template=first.front_template,
            side_template=first.side_template,
        )

    def compare(*_args, **_kwargs):
        nonlocal compare_calls
        compare_calls += 1
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        on_update=lambda update: completed.set()
        if update.segment_id == first.segment_id and update.status == "completed"
        else None,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(first)
        assert not processor.submit(alias_job("record_windows_alias_concurrent"))
        _wait(completed)
        result_path = first.segment_dir / "result.json"
        original_result = result_path.read_text(encoding="utf-8")
        assert not processor.submit(alias_job("record_windows_alias_late"))
        processor.wait_idle()
    finally:
        processor.close(1.0)

    assert compare_calls == 2  # 正/侧各一模板，各比对一次
    assert result_path.read_text(encoding="utf-8") == original_result
    assert json.loads(original_result)["segment_id"] == first.segment_id


@pytest.mark.skipif(os.name != "nt", reason="Windows namespace fallback contract")
def test_submit_reserves_windows_alias_when_filesystem_has_no_inode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    completed = threading.Event()
    compare_calls = 0
    first = _job(tmp_path, "record_zero_inode_owner")
    extended_dir = Path("\\\\?\\" + str(first.segment_dir.resolve()))
    monkeypatch.setattr(
        segment_layout,
        "_directory_stat",
        lambda _path: SimpleNamespace(st_dev=17, st_ino=0),
    )

    def alias_job(segment_id: str) -> DualRecordingJob:
        return DualRecordingJob(
            segment_id=segment_id,
            segment_dir=extended_dir,
            front_source=extended_dir / first.front_source.name,
            side_source=extended_dir / first.side_source.name,
            front_frames=first.front_frames,
            side_frames=first.side_frames,
            front_template=first.front_template,
            side_template=first.side_template,
        )

    def compare(*_args, **_kwargs):
        nonlocal compare_calls
        compare_calls += 1
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        on_update=lambda update: completed.set()
        if update.segment_id == first.segment_id and update.status == "completed"
        else None,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(first)
        assert not processor.submit(alias_job("record_zero_inode_concurrent"))
        _wait(completed)
        result_path = first.segment_dir / "result.json"
        original_result = result_path.read_text(encoding="utf-8")
        assert not processor.submit(alias_job("record_zero_inode_late"))
        processor.wait_idle()
    finally:
        processor.close(1.0)

    assert compare_calls == 2  # 正/侧各一模板，各比对一次
    assert result_path.read_text(encoding="utf-8") == original_result
    assert json.loads(original_result)["segment_id"] == first.segment_id


@pytest.mark.skipif(os.name != "nt", reason="Windows namespace fallback contract")
@pytest.mark.parametrize(
    ("extended", "normal"),
    [
        (r"\\?\C:\recordings\segment", r"C:\recordings\segment"),
        (r"\\?\unc\server\share\segment", r"\\server\share\segment"),
    ],
)
def test_windows_namespace_text_fallback_is_case_insensitive(
    extended: str,
    normal: str,
) -> None:
    assert segment_layout._directory_text_key(Path(extended)) == (
        segment_layout._directory_text_key(Path(normal))
    )


@pytest.mark.parametrize(
    ("first_mode", "later_mode"),
    [
        pytest.param("stat_error", "inode", id="stat-error-to-inode"),
        pytest.param("zero_inode", "inode", id="zero-inode-to-inode"),
        pytest.param("inode", "stat_error", id="inode-to-stat-error"),
        pytest.param("inode", "zero_inode", id="inode-to-zero-inode"),
    ],
)
def test_submit_reserves_directory_when_identity_mode_changes(
    tmp_path: Path,
    monkeypatch,
    first_mode: str,
    later_mode: str,
) -> None:
    compare_started = threading.Event()
    release_compare = threading.Event()
    completed = threading.Event()
    compare_calls = 0
    stat_calls = 0
    first = _job(tmp_path, f"record_identity_transition_{first_mode}_{later_mode}")

    def changing_stat(_path: Path):
        nonlocal stat_calls
        stat_calls += 1
        mode = first_mode if stat_calls == 1 else later_mode
        if mode == "stat_error":
            raise OSError("transient stat failure")
        if mode == "zero_inode":
            return SimpleNamespace(st_dev=17, st_ino=0)
        return SimpleNamespace(st_dev=17, st_ino=23)

    monkeypatch.setattr(segment_layout, "_directory_stat", changing_stat)

    def duplicate_job(segment_id: str) -> DualRecordingJob:
        return DualRecordingJob(
            segment_id=segment_id,
            segment_dir=first.segment_dir,
            front_source=first.front_source,
            side_source=first.side_source,
            front_frames=first.front_frames,
            side_frames=first.side_frames,
            front_template=first.front_template,
            side_template=first.side_template,
        )

    def compare(*_args, **_kwargs):
        nonlocal compare_calls
        compare_calls += 1
        compare_started.set()
        assert release_compare.wait(2.0)
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        on_update=lambda update: completed.set()
        if update.segment_id == first.segment_id and update.status == "completed"
        else None,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(first)
        _wait(compare_started)
        assert not processor.submit(duplicate_job("record_identity_transition_concurrent"))
        release_compare.set()
        _wait(completed)
        result_path = first.segment_dir / "result.json"
        original_result = result_path.read_text(encoding="utf-8")
        assert not processor.submit(duplicate_job("record_identity_transition_late"))
        processor.wait_idle()
    finally:
        release_compare.set()
        processor.close(1.0)

    assert compare_calls == 2  # 正/侧各一模板，各比对一次
    assert result_path.read_text(encoding="utf-8") == original_result
    assert json.loads(original_result)["segment_id"] == first.segment_id


def test_submit_returns_before_blocking_queued_callback_runs(tmp_path: Path) -> None:
    queued_callback_started = threading.Event()
    release_callback = threading.Event()
    callback_threads: list[str] = []

    def on_update(update: PostprocessUpdate) -> None:
        if update.status != "queued":
            return
        callback_threads.append(threading.current_thread().name)
        queued_callback_started.set()
        assert release_callback.wait(2.0)

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_nonblocking_submit")
    started_at = time.monotonic()
    try:
        assert processor.submit(job)
        elapsed = time.monotonic() - started_at
        assert elapsed < 0.1
        _wait(queued_callback_started)
        payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
        assert payload["status"] == "queued"
        assert callback_threads == [_IO_THREAD]
        cancel_started_at = time.monotonic()
        processor.cancel_all()
        assert time.monotonic() - cancel_started_at < 0.1
    finally:
        release_callback.set()
        processor.close(1.0)


def test_submit_returns_while_another_result_write_is_blocked(tmp_path: Path) -> None:
    write_started = threading.Event()
    release_write = threading.Event()
    submit_returned = threading.Event()
    two_completed = threading.Event()
    submitted: list[bool] = []
    completed_ids: list[str] = []

    def on_update(update: PostprocessUpdate) -> None:
        if update.status != "completed":
            return
        completed_ids.append(update.segment_id)
        if len(completed_ids) == 2:
            two_completed.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    first = _job(tmp_path, "record_blocked_write")
    second = _job(tmp_path, "record_submit_during_write")
    original_write = processor.write_result_json

    def blocking_write(path: Path, payload: dict) -> None:
        if payload["segment_id"] == first.segment_id and payload["status"] == "queued":
            write_started.set()
            assert release_write.wait(2.0)
        original_write(path, payload)

    def submit_second() -> None:
        submitted.append(processor.submit(second))
        submit_returned.set()

    processor.write_result_json = blocking_write
    submit_thread = threading.Thread(target=submit_second)
    try:
        assert processor.submit(first)
        _wait(write_started)
        submit_thread.start()
        assert submit_returned.wait(0.5), "submit was blocked by result persistence"
        assert submitted == [True]
        assert not release_write.is_set()
        release_write.set()
        _wait(two_completed)
    finally:
        release_write.set()
        submit_thread.join(1.0)
        processor.close(1.0)

    assert completed_ids == [first.segment_id, second.segment_id]
    for job in (first, second):
        payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
        assert payload["status"] == "completed"


@pytest.mark.parametrize("blocked_status", ["queued", "completed"])
def test_cancel_all_returns_during_result_write_and_wins_publication_race(
    tmp_path: Path,
    blocked_status: str,
) -> None:
    write_started = threading.Event()
    release_write = threading.Event()
    cancel_returned = threading.Event()
    cancelled = threading.Event()
    updates: list[PostprocessUpdate] = []

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.status == "cancelled":
            cancelled.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, f"record_cancel_during_{blocked_status}_write")
    original_write = processor.write_result_json

    def blocking_write(path: Path, payload: dict) -> None:
        original_write(path, payload)
        if payload["status"] == blocked_status:
            write_started.set()
            assert release_write.wait(2.0)

    def cancel() -> None:
        processor.cancel_all()
        cancel_returned.set()

    processor.write_result_json = blocking_write
    cancel_thread = threading.Thread(target=cancel)
    try:
        assert processor.submit(job)
        _wait(write_started)
        cancel_thread.start()
        assert cancel_returned.wait(0.5), "cancel_all was blocked by result persistence"
        assert not release_write.is_set()
        release_write.set()
        _wait(cancelled)
        processor.wait_idle()
    finally:
        release_write.set()
        cancel_thread.join(1.0)
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"
    assert payload["result"] is None
    assert [
        update.status
        for update in updates
        if update.status in {"completed", "failed", "skipped", "cancelled"}
    ] == ["cancelled"]
    assert all(update.status != blocked_status for update in updates)


def test_cancel_all_cannot_slip_between_final_check_and_terminal_commit(tmp_path: Path) -> None:
    """终检之后、终态提交之前插入 cancel_all：要么取消赢（发布 cancelled），要么等发布完成后不再取消。"""
    in_gap = threading.Event()
    cancel_done = threading.Event()
    terminal = threading.Event()
    updates: list[PostprocessUpdate] = []

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.status in {"completed", "cancelled"}:
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    finalizer = processor.finalizer
    original_check = finalizer._check_publishable
    completed_checks = 0

    def gated_check(segment_id: str, status: str):
        nonlocal completed_checks
        enrichment = original_check(segment_id, status)
        if status == "completed":
            completed_checks += 1
            if completed_checks == 2:
                in_gap.set()
                # 修复后 cancel_all 被锁挡住，这里只等到超时；修复前它会在缺口里完成
                cancel_done.wait(0.3)
        return enrichment

    finalizer._check_publishable = gated_check
    job = _job(tmp_path, "record_cancel_in_commit_gap")
    cancel_thread = threading.Thread(target=lambda: (processor.cancel_all(), cancel_done.set()))
    try:
        assert processor.submit(job)
        _wait(in_gap)
        cancel_thread.start()
        _wait(terminal)
        cancel_thread.join(2.0)
        processor.wait_idle()
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    terminal_updates = [
        u.status for u in updates if u.status in {"completed", "failed", "skipped", "cancelled"}
    ]
    if job.segment_id in finalizer._closing_cancelled:
        assert finalizer._terminal[job.segment_id] == "cancelled"
        assert payload["status"] == "cancelled"
        assert terminal_updates == ["cancelled"]
    else:
        assert finalizer._terminal[job.segment_id] == "completed"
        assert payload["status"] == "completed"
        assert terminal_updates == ["completed"]


def test_annotated_recording_is_transcoded_then_skipped(tmp_path: Path) -> None:
    terminal = threading.Event()
    calls: list[Path] = []
    updates: list[PostprocessUpdate] = []

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.status == "skipped":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: calls.append(path) or path,
        compare=lambda *_args, **_kwargs: pytest.fail("annotated video must not be compared"),
        video_validator=lambda _path: True,
        model_available=lambda: pytest.fail("skipped job must not require a model"),
    )
    job = _job(tmp_path, "record_annotated", skeleton=True)
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    assert calls == [job.front_source, job.side_source]
    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "skipped"
    assert payload["error"]["code"] == "annotated_recording"
    assert payload["result"] is None


def test_auto_compare_disabled_is_transcoded_then_skipped(tmp_path: Path) -> None:
    terminal = threading.Event()
    calls: list[Path] = []

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "skipped":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: calls.append(path) or path,
        compare=lambda *_args, **_kwargs: pytest.fail("record-only mode must not be compared"),
        video_validator=lambda _path: True,
        model_available=lambda: pytest.fail("record-only job must not require a model"),
    )
    job = _job(tmp_path, "record_only", auto_compare=False)
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    assert calls == [job.front_source, job.side_source]
    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "skipped"
    assert payload["auto_compare"] is False
    assert payload["error"]["code"] == "auto_compare_disabled"
    assert payload["result"] is None


def test_annotated_recording_cancelled_during_validation_is_not_skipped(
    tmp_path: Path,
) -> None:
    validating = threading.Event()
    release_validation = threading.Event()
    cancelled = threading.Event()
    validation_calls = 0

    def validate(_path: Path) -> bool:
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 2:
            validating.set()
            assert release_validation.wait(2.0)
        return True

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "cancelled":
            cancelled.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=validate,
        model_available=lambda: pytest.fail("annotated job must not require a model"),
    )
    job = _job(tmp_path, "record_annotated_cancel", skeleton=True)
    try:
        assert processor.submit(job)
        _wait(validating)
        processor.cancel_all()
        release_validation.set()
        _wait(cancelled)
    finally:
        release_validation.set()
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"


def test_invalid_recording_snapshot_fails_before_transcode(tmp_path: Path) -> None:
    terminal = threading.Event()
    updates: list[PostprocessUpdate] = []

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.status == "failed":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda *_args: pytest.fail("invalid recording must not transcode"),
        compare=lambda *_args, **_kwargs: pytest.fail("invalid recording must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_mismatch", front_frames=12, side_frames=11)
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "frame_count_mismatch"


@pytest.mark.parametrize("mismatched_view", ["front", "side"])
def test_recording_source_outside_segment_fails_before_transcode(
    tmp_path: Path,
    mismatched_view: str,
) -> None:
    terminal = threading.Event()
    transcode_calls: list[Path] = []
    compare_calls = 0
    base = _job(tmp_path, f"record_path_mismatch_{mismatched_view}")
    foreign_dir = tmp_path / "other_segment"
    foreign_dir.mkdir(exist_ok=True)
    foreign_source = foreign_dir / f"{mismatched_view}.mp4"
    foreign_source.write_bytes(b"foreign-video")
    job = DualRecordingJob(
        **{
            **base.__dict__,
            f"{mismatched_view}_source": foreign_source,
        }
    )

    def compare(*_args, **_kwargs):
        nonlocal compare_calls
        compare_calls += 1
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=lambda path, _stop: transcode_calls.append(path) or path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "recording_path_mismatch"
    assert transcode_calls == []
    assert compare_calls == 0


def test_zero_frame_recording_has_stable_failure_code(tmp_path: Path) -> None:
    terminal = threading.Event()
    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=lambda *_args: pytest.fail("empty recording must not transcode"),
        compare=lambda *_args, **_kwargs: pytest.fail("empty recording must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_empty", front_frames=0, side_frames=0)
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "recording_empty"


def test_writer_error_has_stable_side_failure_code(tmp_path: Path) -> None:
    terminal = threading.Event()
    base = _job(tmp_path, "record_side_writer_failed")
    job = DualRecordingJob(
        **{
            **base.__dict__,
            "side_error": "side writer unavailable",
        }
    )
    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=lambda *_args: pytest.fail("writer failure must not transcode"),
        compare=lambda *_args, **_kwargs: pytest.fail("writer failure must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"] == {
        "code": "side_recording_failed",
        "message": "侧面录像失败：side writer unavailable",
    }


def test_avi_fallback_is_compared_and_recorded_as_warning(tmp_path: Path) -> None:
    terminal = threading.Event()

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "completed":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_avi", suffix=".avi")
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert len(payload["warnings"]) == 2
    assert all("回退使用 AVI" in item for item in payload["warnings"])


def test_transcode_dependency_error_has_stage_specific_failure_code(
    tmp_path: Path,
) -> None:
    terminal = threading.Event()
    compare_calls = 0

    def transcode(_path: Path, _stop: threading.Event) -> Path:
        raise OSError("ffmpeg unavailable")

    def compare(*_args, **_kwargs):
        nonlocal compare_calls
        compare_calls += 1
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=transcode,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_transcode_error")
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "transcode_failed"
    assert "正面录像转码失败" in payload["error"]["message"]
    assert compare_calls == 0


def test_missing_model_fails_without_calling_compare(tmp_path: Path) -> None:
    terminal = threading.Event()

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "failed":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda *_args, **_kwargs: pytest.fail("missing model must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: False,
    )
    job = _job(tmp_path, "record_no_model")
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "model_missing"


@pytest.mark.parametrize("validator_mode", ["false", "raises"])
def test_unreadable_video_has_stable_failure_code(tmp_path: Path, validator_mode: str) -> None:
    terminal = threading.Event()

    def validate(_path: Path) -> bool:
        if validator_mode == "raises":
            raise OSError("decoder unavailable")
        return False

    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=lambda path, _stop: path,
        compare=lambda *_args, **_kwargs: pytest.fail("unreadable video must not compare"),
        video_validator=validate,
        model_available=lambda: True,
    )
    job = _job(tmp_path, f"record_unreadable_{validator_mode}")
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "video_unreadable"
    assert payload["result"] is None


def test_compare_exception_fails_one_job_and_fifo_continues(tmp_path: Path) -> None:
    terminal = threading.Event()

    def compare(template_paths, video, **_kwargs):
        if Path(video).parent.name == "record_compare_fails":
            raise RuntimeError("DTW crashed")
        return _pool_result(template_paths)

    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set()
        if update.segment_id == "record_after_compare_failure" and update.status == "completed"
        else None,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    failed = _job(tmp_path, "record_compare_fails")
    following = _job(tmp_path, "record_after_compare_failure")
    try:
        assert processor.submit(failed)
        assert processor.submit(following)
        _wait(terminal)
    finally:
        processor.close(1.0)

    failed_payload = json.loads((failed.segment_dir / "result.json").read_text(encoding="utf-8"))
    following_payload = json.loads(
        (following.segment_dir / "result.json").read_text(encoding="utf-8")
    )
    assert failed_payload["status"] == "failed"
    assert failed_payload["error"]["code"] == "compare_failed"
    assert failed_payload["result"] is None
    assert following_payload["status"] == "completed"


def test_failure_after_transcode_keeps_final_paths(tmp_path: Path) -> None:
    terminal = threading.Event()

    def transcode(path: Path, _stop: threading.Event) -> Path:
        final_path = path.with_suffix(".mp4")
        final_path.write_bytes(b"h264")
        return final_path

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "failed":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("missing model must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: False,
    )
    job = _job(tmp_path, "record_final_paths", suffix=".avi")
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["error"]["code"] == "model_missing"
    assert payload["front_video_path"].endswith("front.mp4")
    assert payload["side_video_path"].endswith("side.mp4")


def test_failure_after_avi_fallback_keeps_transcode_warnings(tmp_path: Path) -> None:
    terminal = threading.Event()
    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=lambda path, _stop: path,
        compare=lambda *_args, **_kwargs: pytest.fail("missing model must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: False,
    )
    job = _job(tmp_path, "record_fallback_then_fail", suffix=".avi")
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "model_missing"
    assert len(payload["warnings"]) == 2
    assert all("回退使用 AVI" in warning for warning in payload["warnings"])


def test_close_cancels_active_transcode_and_writes_cancelled_result(tmp_path: Path) -> None:
    started = threading.Event()
    cancelled = threading.Event()

    def transcode(_path: Path, stop_evt: threading.Event):
        started.set()
        assert stop_evt.wait(2.0)
        raise InterruptedError("cancelled")

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "cancelled":
            cancelled.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_cancelled")
    assert processor.submit(job)
    _wait(started)
    processor.close(2.0)
    _wait(cancelled)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"
    assert not processor.submit(_job(tmp_path, "record_after_close"))


def test_cancel_all_marks_active_and_queued_jobs_cancelled(tmp_path: Path) -> None:
    active_started = threading.Event()
    two_cancelled = threading.Event()
    cancelled_ids: list[str] = []
    callback_threads: list[str] = []
    transcode_calls: list[str] = []

    def transcode(path: Path, stop_evt: threading.Event):
        transcode_calls.append(path.parent.name)
        active_started.set()
        assert stop_evt.wait(2.0)
        raise InterruptedError("cancelled")

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "cancelled":
            cancelled_ids.append(update.segment_id)
            callback_threads.append(threading.current_thread().name)
            if len(cancelled_ids) == 2:
                two_cancelled.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled jobs must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    active = _job(tmp_path, "record_active")
    queued = _job(tmp_path, "record_queued")
    assert processor.submit(active)
    assert processor.submit(queued)
    _wait(active_started)

    processor.cancel_all()
    _wait(two_cancelled)
    processor.close(1.0)

    assert transcode_calls == ["record_active"]
    assert cancelled_ids == [active.segment_id, queued.segment_id]
    assert callback_threads == [_IO_THREAD] * 2
    for job in (active, queued):
        payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
        assert payload["status"] == "cancelled"
        assert payload["result"] is None
    assert not processor.submit(_job(tmp_path, "record_rejected"))


def test_cancel_after_successful_transcode_keeps_final_video_path(tmp_path: Path) -> None:
    cancelled = threading.Event()
    calls = 0

    def transcode(path: Path, stop_evt: threading.Event) -> Path:
        nonlocal calls
        calls += 1
        final_path = path.with_suffix(".mp4")
        final_path.write_bytes(b"h264")
        path.unlink()
        stop_evt.set()
        return final_path

    processor = DualRecordingPostProcessor(
        on_update=lambda update: cancelled.set() if update.status == "cancelled" else None,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_cancel_after_transcode", suffix=".avi")
    try:
        assert processor.submit(job)
        _wait(cancelled)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert calls == 1
    assert payload["status"] == "cancelled"
    assert payload["front_video_path"].endswith("front.mp4")
    assert Path(payload["front_video_path"]).is_file()


def test_cancel_all_defers_terminal_until_worker_finalizes_transcode_path(
    tmp_path: Path,
) -> None:
    output_ready = threading.Event()
    allow_return = threading.Event()
    calls = 0

    def transcode(path: Path, _stop_evt: threading.Event) -> Path:
        nonlocal calls
        calls += 1
        final_path = path.with_suffix(".mp4")
        final_path.write_bytes(b"h264")
        path.unlink()
        output_ready.set()
        assert allow_return.wait(2.0)
        return final_path

    processor = DualRecordingPostProcessor(
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_cancel_inflight_transcode", suffix=".avi")
    assert processor.submit(job)
    _wait(output_ready)

    processor.cancel_all()
    immediate = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert immediate["status"] == "transcoding"

    allow_return.set()
    processor.close(1.0)
    final = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert calls == 1
    assert final["status"] == "cancelled"
    assert final["error"]["code"] == "app_closing"
    assert final["front_video_path"].endswith("front.mp4")
    assert Path(final["front_video_path"]).is_file()


def test_cancelled_result_path_enrichment_does_not_notify_twice(
    tmp_path: Path,
) -> None:
    terminal = threading.Event()
    cancelled_updates: list[PostprocessUpdate] = []
    callback_threads: list[str] = []
    job = _job(tmp_path, "record_cancelled_enrichment", suffix=".avi")
    processor: DualRecordingPostProcessor

    def transcode(path: Path, stop_evt: threading.Event) -> Path:
        final_path = path.with_suffix(".mp4")
        final_path.write_bytes(b"h264")
        path.unlink()
        processor.publish_cancelled(job)
        stop_evt.set()
        return final_path

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "cancelled":
            cancelled_updates.append(update)
            callback_threads.append(threading.current_thread().name)
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(job)
        _wait(terminal)
        processor.wait_idle()
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["front_video_path"].endswith("front.mp4")
    assert Path(payload["front_video_path"]).is_file()
    assert [update.segment_id for update in cancelled_updates] == [job.segment_id]
    assert callback_threads == [_IO_THREAD]


def test_close_from_worker_callback_returns_and_allows_callback_to_finish(
    tmp_path: Path,
) -> None:
    callback_finished = threading.Event()
    cancelled = threading.Event()
    callback_steps: list[str] = []
    processor: DualRecordingPostProcessor

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "queued":
            callback_steps.append("before-close")
            processor.close(1.0)
            callback_steps.append("after-close")
            callback_finished.set()
        elif update.status == "cancelled":
            cancelled.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda *_args, **_kwargs: pytest.fail("closed job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_callback_close")

    assert processor.submit(job)
    _wait(callback_finished)
    _wait(cancelled)
    processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert callback_steps == ["before-close", "after-close"]
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"
    assert not processor.busy


def test_cancelled_enrichment_write_failure_preserves_original_terminal(
    tmp_path: Path,
) -> None:
    terminal = threading.Event()
    enrichment_attempted = threading.Event()
    terminal_updates: list[PostprocessUpdate] = []
    original_result: list[str] = []
    job = _job(tmp_path, "record_enrichment_write_failure", suffix=".avi")
    processor: DualRecordingPostProcessor

    def transcode(path: Path, stop_evt: threading.Event) -> Path:
        final_path = path.with_suffix(".mp4")
        final_path.write_bytes(b"h264")
        path.unlink()
        processor.publish_cancelled(job)
        stop_evt.set()
        return final_path

    def on_update(update: PostprocessUpdate) -> None:
        if update.status in {"completed", "failed", "skipped", "cancelled"}:
            terminal_updates.append(update)
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    original_write = processor.write_result_json

    def fail_enrichment(path: Path, payload: dict) -> None:
        if payload["status"] == "cancelled" and payload["front_video_path"].endswith("front.mp4"):
            original_result.append(path.read_text(encoding="utf-8"))
            enrichment_attempted.set()
            raise OSError("disk unavailable during enrichment")
        original_write(path, payload)

    processor.write_result_json = fail_enrichment
    try:
        assert processor.submit(job)
        _wait(terminal)
        _wait(enrichment_attempted)
        processor.wait_idle()
    finally:
        processor.close(1.0)

    result_path = job.segment_dir / "result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_path.read_text(encoding="utf-8") == original_result[0]
    assert payload["status"] == "cancelled"
    assert payload["front_video_path"].endswith("front.avi")
    assert [update.status for update in terminal_updates] == ["cancelled"]
    assert terminal_updates[0].error_code == "cancelled"


def test_cancel_all_returns_before_slow_terminal_callback_and_notifies_once(
    tmp_path: Path,
) -> None:
    transcode_started = threading.Event()
    callback_started = threading.Event()
    release_callback = threading.Event()
    callback_threads: list[str] = []
    cancelled_updates: list[PostprocessUpdate] = []

    def transcode(_path: Path, stop_evt: threading.Event) -> Path:
        transcode_started.set()
        assert stop_evt.wait(2.0)
        raise InterruptedError("cancelled")

    def on_update(update: PostprocessUpdate) -> None:
        if update.status != "cancelled":
            return
        cancelled_updates.append(update)
        callback_threads.append(threading.current_thread().name)
        callback_started.set()
        assert release_callback.wait(2.0)

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=transcode,
        compare=lambda *_args, **_kwargs: pytest.fail("cancelled job must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_nonblocking_cancel")
    assert processor.submit(job)
    _wait(transcode_started)

    started_at = time.monotonic()
    processor.cancel_all()
    elapsed = time.monotonic() - started_at
    assert elapsed < 0.1
    _wait(callback_started)
    assert callback_threads == [_IO_THREAD]

    release_callback.set()
    processor.close(1.0)
    assert [update.segment_id for update in cancelled_updates] == [job.segment_id]


def test_cancel_between_scoring_and_terminal_publish_still_finishes_cancelled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    terminal = threading.Event()
    cancelled_updates: list[PostprocessUpdate] = []

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "cancelled":
            cancelled_updates.append(update)
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_cancel_before_terminal")
    original_result_payload = recording_steps.result_payload

    def cancel_before_terminal(result):
        processor.cancel_all()
        return original_result_payload(result)

    monkeypatch.setattr(recording_steps, "result_payload", cancel_before_terminal)
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["error"]["code"] == "app_closing"
    assert payload["result"] is None
    assert [update.segment_id for update in cancelled_updates] == [job.segment_id]


@pytest.mark.parametrize("compare_outcome", ["returns", "raises"])
def test_cancel_all_marks_task_while_compare_is_still_blocked(
    tmp_path: Path, compare_outcome: str
) -> None:
    compare_started = threading.Event()
    release_compare = threading.Event()

    def compare(*_args, **_kwargs):
        compare_started.set()
        assert release_compare.wait(2.0)
        if compare_outcome == "raises":
            raise RuntimeError("late DTW failure")
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, f"record_blocked_compare_{compare_outcome}")
    assert processor.submit(job)
    _wait(compare_started)

    processor.close(0.05)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert processor.busy
    assert payload["status"] == "comparing"
    assert payload["error"] is None

    release_compare.set()
    processor.close(1.0)
    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert not processor.busy
    assert payload["status"] == "cancelled"
    assert payload["result"] is None


def test_missing_template_has_stable_failure_code(tmp_path: Path) -> None:
    """正/侧模板都缺时一条龙失败；仅缺一侧不走 template_missing。"""
    terminal = threading.Event()

    def on_update(update: PostprocessUpdate) -> None:
        if update.status == "failed":
            terminal.set()

    job = _job(tmp_path, "record_no_template")
    job = DualRecordingJob(
        **{
            **job.__dict__,
            "front_template": tmp_path / "missing-front.npz",
            "side_template": tmp_path / "missing-side.npz",
        }
    )
    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda *_args, **_kwargs: pytest.fail("missing template must not compare"),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "template_missing"


def test_auto_compare_runs_with_only_side_template(tmp_path: Path, monkeypatch) -> None:
    """仅侧面模板填入时仍可完成一条龙（单流比对）。"""
    terminal = threading.Event()
    updates: list[PostprocessUpdate] = []
    single_calls: list[tuple[str, str]] = []

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.status in {"completed", "failed", "skipped", "cancelled"}:
            terminal.set()

    side_tpl = tmp_path / "side_only.npz"
    _write_template(side_tpl)
    job = _job(tmp_path, "record_side_only")
    job = DualRecordingJob(
        **{
            **job.__dict__,
            "front_template": tmp_path / "missing-front.npz",
            "side_template": side_tpl,
        }
    )

    def fake_pool(template_paths, video_path, **kwargs):
        for tp in template_paths:
            single_calls.append((str(tp), str(video_path)))
        return [SimpleNamespace(score=0.77, start_frame=1, end_frame=10) for _ in template_paths]

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=fake_pool,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["result"]["front_score"] is None
    assert payload["result"]["side_score"] == pytest.approx(0.77)
    assert payload["result"]["combined_percent"] == 77
    assert single_calls and "side" in single_calls[0][1]
    assert any(u.status == "completed" for u in updates)


def _write_template(
    path: Path,
    *,
    shape: tuple[int, ...] = (3, 22, 2),
    pose_variant: str = "heavy",
    layout: str = "pose33_v3",
    nonfinite: bool = False,
) -> None:
    features = np.zeros(shape, dtype=np.float32)
    if nonfinite:
        features.reshape(-1)[0] = np.nan
    np.savez(
        path,
        features=features,
        meta={"pose_variant": pose_variant, "feature_layout": layout},
    )


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("shape", "template_invalid"),
        ("nonfinite", "template_invalid"),
        ("pose_variant", "template_invalid"),
        ("layout_mismatch", "template_incompatible"),
    ],
)
def test_template_pair_rejects_invalid_metadata_and_features(
    tmp_path: Path, mutation: str, expected_code: str
) -> None:
    front = tmp_path / f"front_{mutation}.npz"
    side = tmp_path / f"side_{mutation}.npz"
    _write_template(front)
    _write_template(side)
    if mutation == "shape":
        _write_template(front, shape=(3, 21, 2))
    elif mutation == "nonfinite":
        _write_template(front, nonfinite=True)
    elif mutation == "pose_variant":
        _write_template(front, pose_variant="full")
    else:
        _write_template(side, layout="other_layout")

    with pytest.raises(PostprocessError) as exc_info:
        validate_template_pair(front, side)

    assert exc_info.value.code == expected_code


def test_result_write_failure_does_not_stop_fifo_worker(tmp_path: Path) -> None:
    terminal = threading.Event()
    updates: list[PostprocessUpdate] = []

    def on_update(update: PostprocessUpdate) -> None:
        updates.append(update)
        if update.segment_id == "record_second" and update.status == "completed":
            terminal.set()

    processor = DualRecordingPostProcessor(
        on_update=on_update,
        transcode=lambda path, _stop: path,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    first = _job(tmp_path, "record_first")
    second = _job(tmp_path, "record_second")
    original_write = processor.write_result_json

    def flaky_write(path: Path, payload: dict) -> None:
        if path.parent.name == "record_first":
            raise OSError("disk full")
        original_write(path, payload)

    processor.write_result_json = flaky_write
    try:
        assert processor.submit(first)
        assert processor.submit(second)
        _wait(terminal)
    finally:
        processor.close(1.0)

    assert any(
        item.segment_id == "record_first" and item.error_code == "result_write_failed"
        for item in updates
    )
    payload = json.loads((second.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "completed"


def test_one_shot_result_write_failure_has_stable_error_code(tmp_path: Path) -> None:
    terminal = threading.Event()
    compare_calls = 0

    def compare(*_args, **_kwargs):
        nonlocal compare_calls
        compare_calls += 1
        return _pool_result(_args[0])

    processor = DualRecordingPostProcessor(
        on_update=lambda update: terminal.set() if update.status == "failed" else None,
        transcode=lambda path, _stop: path,
        compare=compare,
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    job = _job(tmp_path, "record_one_shot_write_failure")
    original_write = processor.write_result_json
    failed_once = False

    def flaky_write(path: Path, payload: dict) -> None:
        nonlocal failed_once
        if payload["status"] == "comparing" and not failed_once:
            failed_once = True
            raise OSError("disk hiccup")
        original_write(path, payload)

    processor.write_result_json = flaky_write
    try:
        assert processor.submit(job)
        _wait(terminal)
    finally:
        processor.close(1.0)

    payload = json.loads((job.segment_dir / "result.json").read_text(encoding="utf-8"))
    assert failed_once is True
    assert compare_calls == 0
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "result_write_failed"


def test_repeated_close_keeps_exit_sentinel(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def transcode(path: Path, _stop: threading.Event) -> Path:
        started.set()
        release.wait(2.0)
        return path

    processor = DualRecordingPostProcessor(
        transcode=transcode,
        compare=lambda tpls, _video, **_kwargs: _pool_result(tpls),
        video_validator=lambda _path: True,
        model_available=lambda: True,
    )
    assert processor.submit(_job(tmp_path, "record_repeated_close"))
    _wait(started)
    processor.close(0.0)
    processor.close(0.0)
    release.set()
    processor.close(2.0)
    assert not processor.busy


def _synth_raw_series(action: str, stance: str, view: str, seed: int = 7):
    from core.pose import Pose33RawSeries
    from tests.eval_diff import synth_practice as sp

    lm, detected = sp.landmarks(action, stance, view, seed)
    lm = lm.astype(np.float32)
    lm[~detected, :, 3] = 0.0
    return Pose33RawSeries(
        landmarks=lm,
        meta={
            "video": f"{action}_{stance}_{view}.mp4",
            "fps": sp.FPS,
            "frame_count": len(lm),
            "width": sp.W,
            "height": sp.H,
            "start_frame": 0,
            "valid_conf_thr": 0.5,
        },
    )


def test_single_action_rules_only_passes_compare_gate_and_populates_segment_update(
    tmp_path: Path,
) -> None:
    """单动作 rules_only 免模板穿过 CompareGate 与 ScoreExamPool，写出 exam_scoring 并透传到 SegmentUpdate。"""
    from core.evaluation import ExamScoringConfig

    seg_dir = tmp_path / "record_rules_only"
    seg_dir.mkdir(parents=True)
    front_avi = seg_dir / "front.avi"
    side_avi = seg_dir / "side.avi"
    front_avi.write_bytes(b"front-avi")
    side_avi.write_bytes(b"side-avi")
    front_mp4 = seg_dir / "front.mp4"
    side_mp4 = seg_dir / "side.mp4"

    def fake_transcode(path: Path, _stop: threading.Event) -> Path:
        out = path.with_suffix(".mp4")
        out.write_bytes(b"h264")
        return out

    front_s = _synth_raw_series("front_straight", "left", "front")
    side_s = _synth_raw_series("front_straight", "left", "side")
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="left",
        scoring_mode="rules_only",
        default_deduction=5.0,
    )
    deps = StepDeps(
        transcode=fake_transcode,
        video_validator=lambda _p: True,
        compare=lambda *_a, **_k: pytest.fail("rules_only 免模板不应触发模板比对"),
        model_available=lambda: True,
        raw_series=lambda video, **_k: front_s if "front" in Path(video).name else side_s,
    )
    # 单动作 rules_only 免模板在 auto_compare=True 下穿过 CompareGate 与 ScoreExamPool
    steps = dual_segment_steps(
        record_skeleton=False,
        auto_compare=True,
        deps=deps,
        exam_config=cfg,
    )
    plan = ProcessingPlan(
        steps,
        result=ResultSpec(
            record_skeleton=False,
            auto_compare=True,
            exam={"exam_run_id": "run_rules_1", "student_id": "S1", "student_name": "甲"},
            exam_config={"actions": ["front_straight"], "scoring_mode": "rules_only"},
        ),
    )

    updates: list[PostprocessUpdate] = []
    done = threading.Event()

    def on_update(u: PostprocessUpdate) -> None:
        updates.append(u)
        if u.status in {"completed", "failed", "skipped", "cancelled"}:
            done.set()

    finalizer = SegmentFinalizer(on_update=on_update)
    try:
        seg = dual_segment(
            "record_rules_only",
            seg_dir,
            front_avi,
            side_avi,
            front_frames=12,
            side_frames=12,
        )
        assert finalizer.submit(seg, plan)
        _wait(done)
    finally:
        finalizer.close(1.0)

    terminal_update = updates[-1]
    assert terminal_update.status == "completed"
    assert terminal_update.front_score is None
    assert terminal_update.side_score is None
    assert terminal_update.exam_run_id == "run_rules_1"
    assert terminal_update.front_video_path == str(front_mp4)
    assert terminal_update.side_video_path == str(side_mp4)
    assert terminal_update.rule_checks is not None
    assert terminal_update.rule_error is None
    assert isinstance(terminal_update.exam_scoring, dict)
    assert terminal_update.exam_scoring["scoring_mode"] == "rules_only"
    assert terminal_update.exam_scoring["actions"][0]["action"] == "front_straight"

    payload = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    res = payload["result"]
    assert res["combined_score"] == pytest.approx(terminal_update.exam_scoring["combined_score"])
    assert res["front_score"] is None
    assert res["side_score"] is None
    assert res["front_video_path"] == str(front_mp4)
    assert res["side_video_path"] == str(side_mp4)
    assert res["exam_scoring"]["combined_percent"] == terminal_update.combined_percent
    assert len(res["rule_checks"]) == 2


def test_build_segment_plan_freezes_exam_config_snapshot_and_forwards_multi_action(
    tmp_path: Path,
) -> None:
    """SegmentIntent 冻结开考 exam_config 快照；多动作 hybrid 透传给 ResultSpec 与 SegmentUpdate。"""
    from core.evaluation import ActionTemplateBinding, ExamScoringConfig
    from core.workflows import PlanSettings, SegmentIntent, build_segment_plan

    t1 = tmp_path / "t1.npz"
    t2 = tmp_path / "t2.npz"
    _write_template(t1)
    _write_template(t2)
    frozen_cfg = ExamScoringConfig(
        actions=("front_straight", "front_low_kick"),
        stance="left",
        scoring_mode="hybrid",
        similarity_weight=0.5,
        rule_weight=0.5,
        templates={
            "front_straight": ActionTemplateBinding("front_straight", front_template=t1),
            "front_low_kick": ActionTemplateBinding("front_low_kick", side_template=t2),
        },
    )
    later_cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")

    seg_dir = tmp_path / "record_multi"
    seg_dir.mkdir(parents=True)
    front = seg_dir / "front.mp4"
    side = seg_dir / "side.mp4"
    front.write_bytes(b"f")
    side.write_bytes(b"s")
    seg = dual_segment(
        "record_multi",
        seg_dir,
        front,
        side,
        front_frames=12,
        side_frames=12,
    )
    seg_with_intent = SimpleNamespace(
        multi=True,
        ref=SimpleNamespace(
            meta=SimpleNamespace(
                context=SegmentIntent(
                    auto_compare=True,
                    exam={"exam_run_id": "run_m", "student_id": "S2", "student_name": "乙"},
                    exam_config=frozen_cfg,
                )
            )
        ),
    )
    plan = build_segment_plan(
        seg_with_intent,
        PlanSettings(record_skeleton=False, auto_compare=False, exam_config=later_cfg),
    )
    assert plan.result is not None
    assert plan.result.exam_config is not None
    assert plan.result.exam_config["actions"] == ["front_straight", "front_low_kick"]
    assert plan.result.front_templates == (t1,)
    assert plan.result.side_templates == (t2,)

    front_s = _synth_raw_series("front_straight", "left", "front")
    side_s = _synth_raw_series("front_straight", "left", "side")
    score_step = next(s for s in plan.steps if type(s).__name__ == "ScoreExamPool")
    assert score_step.exam_config == frozen_cfg

    custom_steps = dual_segment_steps(
        record_skeleton=False,
        auto_compare=True,
        deps=StepDeps(
            transcode=lambda p, _e: p,
            video_validator=lambda _p: True,
            compare=lambda tpls, *_a, **_k: [
                _result(0.88 if i == 0 else 0.76) for i, _ in enumerate(tpls)
            ],
            compare_windows=None,
            model_available=lambda: True,
            raw_series=lambda video, **_k: front_s if "front" in Path(video).name else side_s,
        ),
        exam_config=frozen_cfg,
    )
    updates: list[PostprocessUpdate] = []
    done = threading.Event()
    finalizer = SegmentFinalizer(
        on_update=lambda u: (
            updates.append(u),
            done.set() if u.status in {"completed", "failed"} else None,
        )
    )
    try:
        assert finalizer.submit(seg, ProcessingPlan(custom_steps, result=plan.result))
        _wait(done)
    finally:
        finalizer.close(1.0)

    assert updates[-1].status == "completed"
    assert updates[-1].exam_scoring is not None
    assert [a["action"] for a in updates[-1].exam_scoring["actions"]] == [
        "front_straight",
        "front_low_kick",
    ]
    assert updates[-1].front_video_path == str(front)
    assert updates[-1].side_video_path == str(side)


def test_p1_5_plan_and_steps_isolate_exam_config_and_call_score_exam_directly(
    tmp_path: Path, monkeypatch
) -> None:
    """build_segment_plan 仅在 exam+auto_compare 下启用 exam_config；ScoreExamPool 直调 score_exam。"""
    import dataclasses
    import threading
    import core.evaluation.scoring.exam_pool as exam_pool_mod
    from core.evaluation.scoring.exam_config import ActionTemplateBinding, ExamScoringConfig
    from core.evaluation.scoring.exam_pool import ExamPoolResult
    from core.foundation.tasks import CancelToken
    from core.recording.segment_types import FinishedSegment, SegmentMeta, SegmentRef, ViewRecording
    from core.recording.steps import CompareGate, ScoreExamPool, StepContext, Terminal
    from core.workflows.plans import PlanSettings, SegmentIntent, build_segment_plan

    manual_f = tmp_path / "manual_front.npz"
    manual_s = tmp_path / "manual_side.npz"
    cfg_f = tmp_path / "cfg_front.npz"
    cfg_s = tmp_path / "cfg_side.npz"
    for p in (manual_f, manual_s, cfg_f, cfg_s):
        _write_template(p)

    front_v = tmp_path / "front.mp4"
    side_v = tmp_path / "side.mp4"
    front_v.write_bytes(b"vid")
    side_v.write_bytes(b"vid")

    cfg = ExamScoringConfig(
        actions=("front_straight",),
        templates={"front_straight": ActionTemplateBinding("front_straight", cfg_f, cfg_s)},
    )

    def _seg(intent: SegmentIntent | None) -> FinishedSegment:
        return FinishedSegment(
            ref=SegmentRef(
                stamp="seg_p15",
                views=("front", "side"),
                meta=SegmentMeta(base_dir=tmp_path, context=intent),
            ),
            views={
                "front": ViewRecording(path=front_v, frames=30, error=None),
                "side": ViewRecording(path=side_v, frames=30, error=None),
            },
            started=True,
        )

    def _ctx() -> StepContext:
        return StepContext(
            segment_id="seg_p15",
            segment_dir=tmp_path,
            views=("front", "side"),
            sources={"front": front_v, "side": side_v},
            frames={"front": 30, "side": 30},
            errors={},
            stop_evt=threading.Event(),
            publish=lambda *_a: None,
            videos={"front": front_v, "side": side_v},
        )

    # 1. 练习禁用自动比对（auto_compare=False, exam=None）即使传入 exam_config 也必须被 CompareGate 拦截且忽略 exam_config
    plan_disabled = build_segment_plan(
        _seg(SegmentIntent(auto_compare=False, exam=None)),
        PlanSettings(
            record_skeleton=False,
            auto_compare=True,
            front_templates=(manual_f,),
            side_templates=(manual_s,),
            exam_config=cfg,
        ),
    )
    gate1 = next(s for s in plan_disabled.steps if isinstance(s, CompareGate))
    pool1 = next(s for s in plan_disabled.steps if isinstance(s, ScoreExamPool))
    out1 = gate1.run(_ctx(), CancelToken())
    assert isinstance(out1, Terminal)
    assert out1.status == "skipped" and out1.error_code == "auto_compare_disabled"
    assert pool1.exam_config is None
    assert pool1.front_templates == (manual_f,)

    # 2. 普通双摄（auto_compare=None, exam=None）不得被 settings.exam_config 劫持
    plan_manual = build_segment_plan(
        _seg(SegmentIntent(auto_compare=None, exam=None)),
        PlanSettings(
            record_skeleton=False,
            auto_compare=True,
            front_templates=(manual_f,),
            side_templates=(manual_s,),
            exam_config=cfg,
        ),
    )
    pool2 = next(s for s in plan_manual.steps if isinstance(s, ScoreExamPool))
    assert pool2.exam_config is None
    assert pool2.front_templates == (manual_f,)
    assert pool2.side_templates == (manual_s,)

    called: list[str] = []

    def fake_pools(front_tpls, side_tpls, fv, sv, **kw):
        called.append(f"pools:{'exam_config' in kw}")
        return ExamPoolResult(
            front_score=0.9, side_score=0.8, combined_score=0.85, combined_percent=85
        )

    def fake_score_exam(fv, sv, exam_config, **kw):
        called.append(f"exam:{exam_config.actions}")
        return ExamPoolResult(
            front_score=0.9,
            side_score=0.8,
            combined_score=0.85,
            combined_percent=85,
            exam_scoring={"scoring_mode": "hybrid", "actions": []},
        )

    monkeypatch.setattr(exam_pool_mod, "score_exam_pools", fake_pools)
    monkeypatch.setattr(exam_pool_mod, "score_exam", fake_score_exam)
    dataclasses.replace(pool2, model_available=lambda: True).run(_ctx(), CancelToken())
    assert called == ["pools:False"]

    # 3. 考试片段（auto_compare=True, exam={...}）：以 exam_config.templates 为唯一真源并直调 score_exam
    called.clear()
    plan_exam = build_segment_plan(
        _seg(SegmentIntent(auto_compare=True, exam={"exam_run_id": "r1"}, exam_config=cfg)),
        PlanSettings(
            record_skeleton=False,
            auto_compare=False,
            front_templates=(manual_f,),
            side_templates=(manual_s,),
        ),
    )
    pool3 = next(s for s in plan_exam.steps if isinstance(s, ScoreExamPool))
    assert pool3.exam_config is cfg
    assert pool3.front_templates == (cfg_f,)
    assert pool3.side_templates == (cfg_s,)
    dataclasses.replace(pool3, model_available=lambda: True).run(_ctx(), CancelToken())
    assert called == ["exam:('front_straight',)"]


def test_p1_5_compare_gate_and_dual_steps_enforce_direct_guards(tmp_path: Path) -> None:
    """CompareGate(auto_compare=False) 即使带 exam_config 也必须跳过；dual_segment_steps 以 exam_config.templates 为唯一源。"""
    from core.evaluation.scoring.exam_config import ActionTemplateBinding, ExamScoringConfig
    from core.evaluation.scoring.exam_pool import score_exam_pools
    from core.evaluation.scoring.exam_targets import call_compare
    from core.foundation.tasks import CancelToken
    from core.recording.steps import CompareGate, ScoreExamPool, StepContext, Terminal

    manual_f = tmp_path / "manual_front.npz"
    manual_s = tmp_path / "manual_side.npz"
    cfg_f = tmp_path / "cfg_front.npz"
    cfg_s = tmp_path / "cfg_side.npz"
    for path in (manual_f, manual_s, cfg_f, cfg_s):
        _write_template(path)

    front_v = tmp_path / "front.mp4"
    side_v = tmp_path / "side.mp4"
    front_v.write_bytes(b"vid")
    side_v.write_bytes(b"vid")

    cfg = ExamScoringConfig(
        actions=("front_straight",),
        templates={"front_straight": ActionTemplateBinding("front_straight", cfg_f, cfg_s)},
    )
    ctx = StepContext(
        segment_id="seg_direct",
        segment_dir=tmp_path,
        views=("front", "side"),
        sources={"front": front_v, "side": side_v},
        frames={"front": 30, "side": 30},
        errors={},
        stop_evt=threading.Event(),
        publish=lambda *_a: None,
        videos={"front": front_v, "side": side_v},
    )

    gate = CompareGate(record_skeleton=False, auto_compare=False, exam_config=cfg)
    gated = gate.run(ctx, CancelToken())
    assert isinstance(gated, Terminal)
    assert gated.status == "skipped"
    assert gated.error_code == "auto_compare_disabled"

    steps_disabled = dual_segment_steps(
        record_skeleton=False,
        auto_compare=False,
        front_templates=(manual_f,),
        side_templates=(manual_s,),
        exam_config=cfg,
    )
    gate_step = next(s for s in steps_disabled if isinstance(s, CompareGate))
    gated_from_steps = gate_step.run(ctx, CancelToken())
    assert isinstance(gated_from_steps, Terminal)
    assert gated_from_steps.status == "skipped"
    assert gated_from_steps.error_code == "auto_compare_disabled"

    steps_enabled = dual_segment_steps(
        record_skeleton=False,
        auto_compare=True,
        front_templates=(manual_f,),
        side_templates=(manual_s,),
        exam_config=cfg,
    )
    pool_step = next(s for s in steps_enabled if isinstance(s, ScoreExamPool))
    assert pool_step.front_templates == (cfg_f,)
    assert pool_step.side_templates == (cfg_s,)

    # 旧双池路径（target_stance=None）不向自定义 compare / compare_windows 传 view 或 target_stance
    from core.evaluation.action_catalog import ACTIONS
    from core.evaluation.scoring.exam_targets import stepwise_pool_matches

    step_tpl = tmp_path / f"{ACTIONS['step_straight_combo']}.npz"
    _write_template(step_tpl)
    seen_legacy_kwargs: list[dict] = []
    seen_win_kwargs: list[dict] = []

    def legacy_compare(tpls, _vid, **kwargs):
        seen_legacy_kwargs.append(dict(kwargs))
        return _pool_result(tpls)

    def legacy_compare_windows(tpls, _vid, _wins, **kwargs):
        seen_win_kwargs.append(dict(kwargs))
        return [_pool_result(tpls) for _ in tpls]

    raw_side = _synth_raw_series("step_straight_combo", "left", "side")
    score_exam_pools(
        [manual_f],
        [step_tpl],
        front_v,
        side_v,
        compare=legacy_compare,
        compare_windows=legacy_compare_windows,
        raw_series=lambda *_a, **_k: raw_side,
    )
    assert len(seen_legacy_kwargs) >= 1
    assert all("view" not in kw and "target_stance" not in kw for kw in seen_legacy_kwargs)

    stepwise_pool_matches(
        [step_tpl],
        side_v,
        [0],
        ["step_straight_combo"],
        [(0.2, 0.8)],
        None,
        legacy_compare_windows,
        lambda *_a, **_k: raw_side,
        threading.Event(),
        pose_variant="heavy",
        target_stance=None,
        view="side",
    )
    assert len(seen_win_kwargs) == 1
    assert "view" not in seen_win_kwargs[0] and "target_stance" not in seen_win_kwargs[0]

    call_compare(
        legacy_compare_windows,
        [manual_s],
        side_v,
        [(0, 10)],
        target_stance="right",
        view="side",
        pose_variant="heavy",
        workers=1,
    )
    assert seen_win_kwargs[-1]["view"] == "side"
    assert seen_win_kwargs[-1]["target_stance"] == "right"
