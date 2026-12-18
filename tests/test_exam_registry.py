# -*- coding: utf-8 -*-
"""考试台账注册表所有权校验、空闲释放、统一移交落盘与失败重试释放测试（Issue #115）。"""

from __future__ import annotations

from collections.abc import Callable, Generator
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from core.recording import SegmentUpdate
from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ScorebookOwnershipError,
    ScorebookRegistry,
    close_scorebook_no_flush,
    load_exam_session,
    write_scorebook_xlsx,
)


def _cand(order: int, sid: str, name: str) -> ExamCandidate:
    return ExamCandidate(order=order, student_id=sid, name=name)


def _writer_thread_idents() -> set[int | None]:
    return {t.ident for t in threading.enumerate() if "exam-scorebook-writer" in t.name}


@pytest.fixture
def tracked_books() -> Generator[Callable[[Any], Any], None, None]:
    """追踪用例创建的所有台账并在结束后无写盘兜底关闭，并校验本用例零新增 writer 线程泄漏。"""
    before = _writer_thread_idents()
    books: list[Any] = []

    def track(book: Any) -> Any:
        books.append(book)
        return book

    try:
        yield track
    finally:
        for book in books:
            close_scorebook_no_flush(book)
        assert _writer_thread_idents() - before == set()


def test_detach_clean_readonly_zero_writes_and_dirty_finished_success_and_retry(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """干净只读 detach 零写盘；已完结脏台账首次 detach 成功落盘返回 False 并可重读 94 分；锁死失败则保留重试。"""
    run_dir = tmp_path / "exam_ro"
    xlsx_path = run_dir / "成绩汇总.xlsx"
    snap_path = run_dir / EXAM_SESSION_FILENAME
    seed = tracked_books(ExamScorebook(path=xlsx_path, run_dir=run_dir, run_id="ro"))
    seed.load_candidates([_cand(1, "S1", "甲")])
    seed.update_row(seed.rows[0], status="completed", combined_percent=85, combined_score=0.85)
    seed.flush()
    seed.close()

    fixed_ts = 1_600_000_000.0
    os.utime(xlsx_path, (fixed_ts, fixed_ts))
    os.utime(snap_path, (fixed_ts, fixed_ts))
    xlsx_mtime = xlsx_path.stat().st_mtime_ns
    snap_bytes = snap_path.read_bytes()

    # 1) 干净只读台账 -> detach 零写盘且立即注销关闭
    loaded = load_exam_session(run_dir)
    tracked_books(loaded.scorebook)
    reg = ScorebookRegistry()
    reg.mount(loaded.scorebook)
    assert reg.detach(loaded.scorebook) is False
    assert reg.has_run_id("ro") is False
    assert reg.has_detached is False
    assert xlsx_path.stat().st_mtime_ns == xlsx_mtime
    assert snap_path.read_bytes() == snap_bytes

    # 2) 已完结脏台账首次 detach 即落盘成功 -> 返回 False、注销关闭、磁盘重读可见 94 分
    ok_dir = tmp_path / "exam_dirty_ok"
    ok_book = tracked_books(
        ExamScorebook(
            path=ok_dir / "成绩汇总.xlsx",
            run_dir=ok_dir,
            run_id="dirty_ok",
            throttle_s=60.0,
        )
    )
    ok_book.load_candidates([_cand(1, "S1", "乙")])
    ok_book.update_row(ok_book.rows[0], status="completed", combined_percent=94)
    reg.register("dirty_ok", ok_book)
    assert reg.detach(ok_book) is False
    assert reg.has_run_id("dirty_ok") is False
    assert reg.has_detached is False
    assert (ok_dir / "成绩汇总.xlsx").is_file()
    reloaded_ok = load_exam_session(ok_dir)
    tracked_books(reloaded_ok.scorebook)
    assert reloaded_ok.scorebook.rows[0].status == "completed"
    assert reloaded_ok.scorebook.rows[0].combined_percent == 94

    # 3) 已完结脏台账写盘被锁 -> detach 保留登记，解锁后 flush_detached 落盘释放且重读可见 94 分
    locked = [True]

    def gated_write(path: Path, rows: list[ExamResultRow]) -> None:
        if locked[0]:
            raise PermissionError("excel locked")
        write_scorebook_xlsx(path, rows)

    dirty_dir = tmp_path / "exam_dirty_locked"
    dirty_book = tracked_books(
        ExamScorebook(
            path=dirty_dir / "成绩汇总.xlsx",
            run_dir=dirty_dir,
            run_id="dirty_locked",
            write_fn=gated_write,
            throttle_s=60.0,
        )
    )
    dirty_book.load_candidates([_cand(1, "S1", "乙")])
    dirty_book.update_row(dirty_book.rows[0], status="completed", combined_percent=94)
    flush_calls = [0]
    orig_dirty_flush = dirty_book.flush

    def spy_dirty_flush(*args: Any, **kwargs: Any) -> None:
        flush_calls[0] += 1
        orig_dirty_flush(*args, **kwargs)

    dirty_book.flush = spy_dirty_flush  # type: ignore[method-assign]
    reg.register("dirty_locked", dirty_book)
    assert reg.detach(dirty_book) is True
    assert flush_calls[0] == 1
    dirty_book.flush = orig_dirty_flush  # type: ignore[method-assign]
    assert reg.has_run_id("dirty_locked") is True
    assert reg.has_detached is True
    assert reg.inspect_owner("dirty_locked", dirty_dir).is_in_flight is True

    locked[0] = False
    assert reg.flush_detached(run_id="dirty_locked") == 0
    assert reg.has_run_id("dirty_locked") is False
    assert reg.has_detached is False
    reloaded_locked = load_exam_session(dirty_dir)
    tracked_books(reloaded_locked.scorebook)
    assert reloaded_locked.scorebook.rows[0].combined_percent == 94


def test_exam_scorebook_subclass_overriding_flush_obeys_is_dirty_without_double_json_write(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """[P2-1] 重写 flush() 的 ExamScorebook 子类遵循 is_dirty 协议且不双写 JSON；极简无 is_dirty 桩也能移交落盘。"""
    flush_calls: list[int] = []
    save_calls: list[int] = []

    class _TrackedScorebook(ExamScorebook):
        def flush(self, *, timeout: float = 5.0, **kwargs: Any) -> None:
            flush_calls.append(1)
            super().flush(timeout=timeout, **kwargs)

        def save_session(self, **kwargs: Any) -> Path | None:
            save_calls.append(1)
            return super().save_session(**kwargs)

    run_dir = tmp_path / "exam_sub_dirty"
    sub = tracked_books(
        _TrackedScorebook(
            path=run_dir / "成绩汇总.xlsx",
            run_dir=run_dir,
            run_id="sub_dirty",
            throttle_s=60.0,
        )
    )
    sub.flush()  # 锚定 _last_write，确保后续 load_candidates(force=False) 留在节流窗内不与后台线程竞态
    flush_calls.clear()
    save_calls.clear()
    (run_dir / "成绩汇总.xlsx").unlink()
    sub.load_candidates([_cand(1, "S1", "子类生")])
    assert sub.is_dirty is True

    reg = ScorebookRegistry()
    reg.register("sub_dirty", sub)

    # 脏非 processing 子类台账 detach：必须单次 flush、不双写 save_session、写出 xlsx 并释放
    assert reg.detach(sub) is False
    assert len(flush_calls) == 1
    assert len(save_calls) == 1
    assert (run_dir / "成绩汇总.xlsx").is_file()
    assert reg.has_run_id("sub_dirty") is False
    assert reg.has_detached is False

    # 无 is_dirty 属性但带 path 的非 ExamScorebook 极简桩：非 processing detach 仍落盘一次并支持失败重试
    stub_flushes: list[int] = []
    stub_closes: list[int] = []
    stub_fail = [True]

    class _MinimalStub:
        def __init__(self, path: Path) -> None:
            self.path = path
            self.run_id = "stub_1"
            self.rows = [SimpleNamespace(status="completed")]

        def flush(self) -> None:
            stub_flushes.append(1)
            if stub_fail[0]:
                raise OSError("stub busy")

        def close(self) -> None:
            stub_closes.append(1)

    stub = _MinimalStub(tmp_path / "stub_dir" / "scores.xlsx")
    reg.register("stub_1", stub)  # type: ignore[arg-type]
    assert reg.detach(stub) is True  # type: ignore[arg-type]
    assert len(stub_flushes) == 1 and stub_closes == []
    stub_fail[0] = False
    assert reg.flush_detached(run_id="stub_1") == 0
    assert len(stub_flushes) == 2 and stub_closes == [1]


def test_detached_multi_processing_releases_only_after_last_persists_and_retries_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracked_books: Callable[[Any], Any]
) -> None:
    """移交后多条 processing 须等末条完结；Excel/JSON 任一落盘失败须保留登记并可重试释放。"""
    import core.workflows.exam.records as records_mod

    run_dir = tmp_path / "exam_multi"
    excel_locked = [False]
    json_locked = [False]
    orig_atomic_json = records_mod.atomic_write_json

    def gated_xlsx(path: Path, rows: list[ExamResultRow]) -> None:
        if excel_locked[0]:
            raise PermissionError("xlsx busy")
        write_scorebook_xlsx(path, rows)

    def gated_json(path: Path, payload: Any, **kw: Any) -> Path:
        if json_locked[0] and Path(path).name == EXAM_SESSION_FILENAME:
            raise OSError("disk full")
        return orig_atomic_json(path, payload, **kw)

    monkeypatch.setattr(records_mod, "atomic_write_json", gated_json)

    book = tracked_books(
        ExamScorebook(
            path=run_dir / "成绩汇总.xlsx",
            run_dir=run_dir,
            run_id="multi",
            write_fn=gated_xlsx,
            throttle_s=60.0,
        )
    )
    c1, c2 = _cand(1, "S1", "甲"), _cand(2, "S2", "乙")
    book.restore_rows(
        [
            ExamResultRow(candidate=c1, status="processing", segment_id="seg_1"),
            ExamResultRow(candidate=c2, status="processing", segment_id="seg_2"),
        ],
        roster=[c1, c2],
        run_id="multi",
    )

    flush_count = [0]
    orig_flush = book.flush

    def spy_flush(*args: Any, **kwargs: Any) -> None:
        flush_count[0] += 1
        orig_flush(*args, **kwargs)

    book.flush = spy_flush  # type: ignore[method-assign]
    reg = ScorebookRegistry()
    try:
        reg.register("multi", book)
        assert reg.detach(book) is True
        assert flush_count[0] == 1
        book.flush = orig_flush  # type: ignore[method-assign]

        assert reg.apply(
            SegmentUpdate("seg_1", "completed", "ok", combined_percent=88, exam_run_id="multi")
        ) == (book, book.rows[0])
        assert reg.has_detached is True
        assert reg.has_processing is True
        assert reg.has_run_id("multi") is True

        excel_locked[0] = True
        assert reg.apply(
            SegmentUpdate("seg_2", "completed", "ok", combined_percent=96, exam_run_id="multi")
        ) == (book, book.rows[1])
        assert book.rows[1].status == "completed"
        assert book.rows[1].combined_percent == 96
        assert book.write_error and book.write_error.startswith("scorebook_locked:")
        assert reg.has_processing is False
        assert reg.has_detached is True
        assert reg.has_run_id("multi") is True
        own = reg.inspect_owner("multi", run_dir)
        assert own.status == "same_session_in_flight"
        assert own.can_mount is False
        assert own.is_detached is True
        assert own.has_processing is False
        assert own.write_error and own.write_error.startswith("scorebook_locked:")

        assert reg.flush_detached(run_id="multi") == 1
        assert reg.has_run_id("multi") is True

        excel_locked[0] = False
        json_locked[0] = True
        assert reg.flush_detached(run_id="multi") == 1
        assert book.write_error and book.write_error.startswith("session_write_failed:")
        assert reg.has_run_id("multi") is True

        json_locked[0] = False
        assert reg.flush_detached(run_id="multi") == 0
        assert reg.has_run_id("multi") is False
        assert reg.has_detached is False
        assert reg.inspect_owner("multi", run_dir).status == "free"

        reloaded = load_exam_session(run_dir)
        tracked_books(reloaded.scorebook)
        assert [r.status for r in reloaded.scorebook.rows] == ["completed", "completed"]
        assert [r.combined_percent for r in reloaded.scorebook.rows] == [88, 96]
    finally:
        reg.close_all()


def test_detached_targetless_book_and_narrow_subclass_release_without_thread_leak(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """无落盘目标台账与窄签名子类均能正确移交、失败重试并关闭后台写盘线程。"""
    mem_book = tracked_books(ExamScorebook(path=None, run_dir=None, run_id="mem_run"))
    mem_book.load_candidates([_cand(1, "M1", "内存生")])
    mem_book.bind_segment(mem_book.rows[0], segment_id="seg_m", segment_dir=None)
    mem_book.update_row(mem_book.rows[0], status="processing")

    reg = ScorebookRegistry()
    reg.register("mem_run", mem_book)
    assert reg.detach(mem_book) is True
    reg.apply(SegmentUpdate("seg_m", "failed", "err", error_code="e1", exam_run_id="mem_run"))
    assert mem_book.rows[0].status == "failed"
    assert reg.has_run_id("mem_run") is False
    assert reg.has_detached is False

    flushes: list[str] = []
    closes: list[str] = []
    fail_flush = [False]

    class _NarrowBook(ExamScorebook):
        def flush(self, *, timeout: float = 5.0) -> None:  # type: ignore[override]
            flushes.append("flush")
            if fail_flush[0]:
                raise OSError("narrow flush fail")
            super().flush(timeout=timeout)

        def close(self) -> None:  # type: ignore[override]
            closes.append("close")
            super().close(flush=False)

    narrow = tracked_books(
        _NarrowBook(path=tmp_path / "narrow" / "scores.xlsx", run_id="narrow_1", throttle_s=60.0)
    )
    narrow.load_candidates([_cand(1, "N1", "窄生")])
    narrow.bind_segment(narrow.rows[0], segment_id="seg_n", segment_dir=None)
    narrow.update_row(narrow.rows[0], status="processing")

    reg.register("narrow_1", narrow)
    assert reg.detach(narrow) is True
    assert flushes == ["flush"]
    assert closes == []

    fail_flush[0] = True
    reg.apply(
        SegmentUpdate("seg_n", "completed", "ok", combined_percent=90, exam_run_id="narrow_1")
    )
    assert reg.has_detached is True
    assert reg.has_run_id("narrow_1") is True
    assert closes == []

    fail_flush[0] = False
    assert reg.flush_detached(run_id="narrow_1") == 0
    assert reg.has_detached is False
    assert reg.has_run_id("narrow_1") is False
    assert closes == ["close"]
    assert len(flushes) == 3


def test_flush_detached_reaps_already_clean_book_without_extra_write_and_blocks_degraded_error(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """后台线程已写干净时 flush_detached 零额外写盘直接释放；degraded_snapshot 写失败时仍禁止释放。"""
    run_dir = tmp_path / "exam_clean_reap"
    writes = [0]
    fail = [True]

    def gated_write(path: Path, rows: list[ExamResultRow]) -> None:
        writes[0] += 1
        if fail[0]:
            raise PermissionError("locked")
        write_scorebook_xlsx(path, rows)

    book = tracked_books(
        ExamScorebook(
            path=run_dir / "成绩汇总.xlsx",
            run_dir=run_dir,
            run_id="clean_reap",
            write_fn=gated_write,
            throttle_s=60.0,
        )
    )
    book.restore_rows(
        [ExamResultRow(candidate=_cand(1, "C1", "丙"), status="processing", segment_id="seg_c")],
        run_id="clean_reap",
    )
    reg = ScorebookRegistry()
    try:
        reg.register("clean_reap", book)
        assert reg.detach(book) is True
        reg.apply(
            SegmentUpdate("seg_c", "completed", "ok", combined_percent=91, exam_run_id="clean_reap")
        )
        assert reg.has_detached is True

        fail[0] = False
        book.flush()
        assert book.is_dirty is False and book.write_error is None
        writes_before_reap = writes[0]

        assert reg.flush_detached(run_id="clean_reap") == 0
        assert writes[0] == writes_before_reap
        assert reg.has_detached is False
        assert reg.has_run_id("clean_reap") is False

        deg_dir = tmp_path / "exam_deg_fail"
        deg_fail = [True]

        def deg_write(path: Path, rows: list[ExamResultRow]) -> None:
            if deg_fail[0]:
                raise PermissionError("deg locked")
            write_scorebook_xlsx(path, rows)

        deg_book = tracked_books(
            ExamScorebook(
                path=deg_dir / "成绩汇总.xlsx",
                run_dir=deg_dir,
                run_id="deg_fail",
                write_fn=deg_write,
                degraded_snapshot=True,
                throttle_s=60.0,
            )
        )
        deg_book.restore_rows(
            [
                ExamResultRow(
                    candidate=_cand(1, "D1", "丁"), status="processing", segment_id="seg_d"
                )
            ],
            run_id="deg_fail",
            degraded_snapshot=True,
        )
        reg.register("deg_fail", deg_book)
        assert reg.detach(deg_book) is True
        reg.apply(
            SegmentUpdate("seg_d", "completed", "ok", combined_percent=80, exam_run_id="deg_fail")
        )
        assert deg_book.write_error and deg_book.write_error.startswith("scorebook_locked:")
        assert reg.has_run_id("deg_fail") is True
        assert reg.has_detached is True

        deg_fail[0] = False
        assert reg.flush_detached(run_id="deg_fail") == 0
        assert reg.has_run_id("deg_fail") is False
        assert reg.has_detached is False
    finally:
        reg.close_all()


def test_same_dir_idle_replacement_closes_old_book_across_different_or_empty_run_id(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """[P1-1] 同目录空闲台账在不同 run_id 或空 run_id 重挂载替换时必须移除并关闭旧台账，杜绝双写手。"""
    dir_a = tmp_path / "exam_same_a"
    dir_a.mkdir()
    closed: list[str] = []

    b1 = tracked_books(ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1"))
    b1.restore_rows(
        [ExamResultRow(candidate=_cand(1, "S1", "甲"), status="completed", segment_id="seg_old")],
        run_id="r1",
    )
    orig_b1_close = b1.close
    b1.close = lambda *, flush=True: (
        closed.append(f"b1:{flush}"),
        orig_b1_close(flush=flush),
    )  # type: ignore[method-assign]

    b2 = tracked_books(ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r2"))
    b2.restore_rows(
        [ExamResultRow(candidate=_cand(1, "S1", "甲"), status="completed", segment_id="seg_new")],
        run_id="r2",
    )

    reg = ScorebookRegistry()
    try:
        reg.register("r1", b1)
        reg.register("r2", b2)
        assert closed == ["b1:False"]
        assert reg.has_run_id("r1") is False
        assert reg.has_run_id("r2") is True
        assert reg.inspect_owner("r2", dir_a).owner_run_id == "r2"
        assert reg.apply(SegmentUpdate("seg_old", "completed", "late", combined_percent=70)) is None

        dir_b = tmp_path / "empty_id_dir"
        dir_b.mkdir()
        b3 = tracked_books(ExamScorebook(path=dir_b / "s.xlsx"))
        b3.restore_rows(
            [
                ExamResultRow(
                    candidate=_cand(1, "E1", "空一"), status="completed", segment_id="seg_e1"
                )
            ]
        )
        orig_b3_close = b3.close
        b3.close = lambda *, flush=True: (
            closed.append(f"b3:{flush}"),
            orig_b3_close(flush=flush),
        )  # type: ignore[method-assign]

        b4 = tracked_books(ExamScorebook(path=dir_b / "s.xlsx"))
        b4.restore_rows(
            [
                ExamResultRow(
                    candidate=_cand(1, "E1", "空一"), status="completed", segment_id="seg_e2"
                )
            ]
        )

        reg.mount(b3)
        reg.mount(b4)
        assert closed == ["b1:False", "b3:False"]
        assert reg.apply(SegmentUpdate("seg_e1", "completed", "late", combined_percent=60)) is None
        assert reg.apply(SegmentUpdate("seg_e2", "completed", "ok", combined_percent=95)) == (
            b4,
            b4.rows[0],
        )
    finally:
        reg.close_all()


def test_detach_returns_ground_truth_false_when_concurrent_release_wins_followup(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """[P1-2] detach 追刷期间若并发流程已释放该台账，detach 必须按实态返回 False 且零线程泄漏。"""
    reg = ScorebookRegistry()
    calls = [0]

    class _RaceBook(ExamScorebook):
        def flush(self, *, timeout: float = 5.0) -> None:  # type: ignore[override]
            _ = timeout
            calls[0] += 1
            if calls[0] == 1:
                self.update_row(self.rows[0], status="completed", combined_percent=93)
                raise OSError("transient error on initial detach flush")
            reg.unregister("race_run", close=False)

        def close(self) -> None:  # type: ignore[override]
            super().close(flush=False)

    book = tracked_books(
        _RaceBook(path=tmp_path / "race" / "scores.xlsx", run_id="race_run", throttle_s=60.0)
    )
    book.load_candidates([_cand(1, "R1", "竞态生")])
    book.bind_segment(book.rows[0], segment_id="seg_r", segment_dir=None)
    book.update_row(book.rows[0], status="processing")

    reg.register("race_run", book)
    retained = reg.detach(book)
    book.close()
    assert calls[0] == 2
    assert retained is False
    assert reg.has_detached is False
    assert reg.has_run_id("race_run") is False


def test_by_run_uses_matches_session_dir_and_apply_strips_exam_run_id(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """[P2] 同父目录不同独立 xlsx 同号注册报冲突；apply 对带首尾空白的 exam_run_id 正常命中路由并释放。"""
    before_writers = _writer_thread_idents()
    reg = ScorebookRegistry()
    try:
        a_book = tracked_books(ExamScorebook(path=tmp_path / "a.xlsx", run_id="same_id"))
        b_book = tracked_books(ExamScorebook(path=tmp_path / "b.xlsx", run_id="same_id"))
        reg.register("same_id", a_book)
        with pytest.raises(ScorebookOwnershipError) as exc_info:
            reg.register("same_id", b_book)
        assert exc_info.value.ownership.status == "run_id_conflict"
        b_book.close(flush=False)
    finally:
        reg.close_all()

    run_dir = tmp_path / "exam_trim"
    trim_book = tracked_books(
        ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="trim_1")
    )
    trim_book.restore_rows(
        [
            ExamResultRow(
                candidate=_cand(1, "T1", "空格生"), status="processing", segment_id="seg_t"
            )
        ],
        run_id="trim_1",
    )
    reg.register("  trim_1  ", trim_book)
    assert reg.detach(trim_book) is True
    applied = reg.apply(
        SegmentUpdate("seg_t", "completed", "ok", combined_percent=89, exam_run_id="  trim_1  ")
    )
    assert applied == (trim_book, trim_book.rows[0])
    assert trim_book.rows[0].status == "completed"
    assert reg.has_run_id("trim_1") is False
    assert reg.has_detached is False
    assert _writer_thread_idents() - before_writers == set()


def test_release_idle_owner_does_not_resurrect_book_released_concurrently_after_detach(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """[P2-2] detach 返回 True 后若并发流程已释放关闭该台账，release_idle_owner 绝不将其复活回注册表。"""
    before_writers = _writer_thread_idents()
    locked = [True]

    def gated_xlsx(path: Path, rows: list[ExamResultRow]) -> None:
        if locked[0]:
            raise PermissionError("locked")
        write_scorebook_xlsx(path, rows)

    run_dir = tmp_path / "exam_race_idle"
    book = tracked_books(
        ExamScorebook(
            path=run_dir / "成绩汇总.xlsx",
            run_dir=run_dir,
            run_id="race_idle",
            write_fn=gated_xlsx,
            throttle_s=60.0,
        )
    )
    book.load_candidates([_cand(1, "RI1", "并发空闲生")])
    book.update_row(book.rows[0], status="completed", combined_percent=95)

    reg = ScorebookRegistry()
    orig_detach = reg.detach

    def racing_detach(target: ExamScorebook) -> bool:
        retained = orig_detach(target)
        assert retained is True
        # 模拟 detach 返回 True 后、release_idle_owner 重取锁前的并发释放与关闭
        locked[0] = False
        assert reg.flush_detached(run_id="race_idle") == 0
        return retained

    reg.detach = racing_detach  # type: ignore[method-assign]
    try:
        reg.register("race_idle", book)
        res = reg.release_idle_owner("race_idle", run_dir, keep_mounted_on_failure=book)
        assert res.released is True
        assert res.released_books == (book,)
        assert res.blocked_ownership is None
        assert reg.has_run_id("race_idle") is False
        assert reg.has_detached is False
        assert reg.inspect_owner("race_idle", run_dir).status == "free"
    finally:
        reg.detach = orig_detach  # type: ignore[method-assign]
        reg.close_all()
    assert _writer_thread_idents() - before_writers == set()
