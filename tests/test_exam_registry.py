# -*- coding: utf-8 -*-
"""考试台账注册表所有权校验、轻量身份解析、统一移交落盘与失败重试释放测试（Issue #115）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from core.recording import SegmentUpdate
from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSessionIdentity,
    ScorebookOwnership,
    ScorebookOwnershipError,
    ScorebookRegistry,
    inspect_exam_session_identity as top_inspect_identity,
    load_exam_session,
    write_scorebook_xlsx,
)
from core.workflows.exam import (
    ExamSessionIdentity as ExamPkgIdentity,
    ScorebookOwnership as ExamPkgOwnership,
    ScorebookOwnershipError as ExamPkgOwnershipError,
    inspect_exam_session_identity as exam_inspect_identity,
)
from core.workflows.exam.registry import (
    inspect_exam_session_identity as reg_inspect_identity,
)


def _cand(order: int, sid: str, name: str) -> ExamCandidate:
    return ExamCandidate(order=order, student_id=sid, name=name)


def test_inspect_exam_session_identity_exports_and_zero_scorebook_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """轻量身份解析三处同源导出，支持目录/文件/BOM/自定义 run_id/坏 JSON，且绝不构造 ExamScorebook。"""
    assert top_inspect_identity is exam_inspect_identity is reg_inspect_identity
    assert ExamSessionIdentity is ExamPkgIdentity
    assert ScorebookOwnership is ExamPkgOwnership
    assert ScorebookOwnershipError is ExamPkgOwnershipError

    created: list[Any] = []
    monkeypatch.setattr(
        ExamScorebook,
        "__init__",
        lambda *_a, **_k: created.append(True),
    )

    # 1) exam_session.json 内带显式 run_id（保留 exam_ 前缀）+ UTF-8 BOM
    dir_custom = tmp_path / "exam_p07"
    dir_custom.mkdir()
    snap_custom = dir_custom / EXAM_SESSION_FILENAME
    snap_custom.write_bytes(
        (
            "\ufeff" + json.dumps({"schemaVersion": 1, "run_id": "exam_p07"}, ensure_ascii=False)
        ).encode("utf-8")
    )
    assert top_inspect_identity(dir_custom) == ExamSessionIdentity("exam_p07", dir_custom)
    assert top_inspect_identity(snap_custom) == ExamSessionIdentity("exam_p07", dir_custom)
    assert top_inspect_identity(dir_custom / "成绩汇总.xlsx") == ExamSessionIdentity(
        "exam_p07", dir_custom
    )

    # 2) 目录拷贝后 JSON 仍记录原 run_id -> 以 JSON run_id 为准
    copied = tmp_path / "backup_copy" / "exam_other_folder"
    copied.mkdir(parents=True)
    (copied / EXAM_SESSION_FILENAME).write_text(
        json.dumps({"run_id": "20261201_120000"}, ensure_ascii=False), encoding="utf-8"
    )
    assert top_inspect_identity(copied) == ExamSessionIdentity("20261201_120000", copied)

    # 3) 坏 JSON / 非 dict / 缺失目录 -> 稳定回落目录名去 exam_ 前缀
    corrupt = tmp_path / "exam_20261201_130000"
    corrupt.mkdir()
    (corrupt / EXAM_SESSION_FILENAME).write_text("{broken json", encoding="utf-8")
    assert top_inspect_identity(corrupt) == ExamSessionIdentity("20261201_130000", corrupt)

    list_json = tmp_path / "exam_20261201_140000"
    list_json.mkdir()
    (list_json / EXAM_SESSION_FILENAME).write_text('["not", "dict"]', encoding="utf-8")
    assert top_inspect_identity(list_json) == ExamSessionIdentity("20261201_140000", list_json)

    missing = tmp_path / "exam_absent"
    assert top_inspect_identity(missing) == ExamSessionIdentity("absent", missing)
    assert created == []


def test_inspect_owner_and_register_guards_distinguish_inflight_idle_and_dir_conflict(
    tmp_path: Path,
) -> None:
    """按 (run_id, 规范化 session_dir) 精确区分 free/same_session_idle/same_session_in_flight/run_id_conflict。"""
    dir_a = tmp_path / "rec_a" / "exam_r1"
    dir_b = tmp_path / "rec_b" / "exam_r1"
    dir_other = tmp_path / "rec_a" / "exam_r2"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    dir_other.mkdir(parents=True)

    reg = ScorebookRegistry()
    free = reg.inspect_owner("r1", dir_a)
    assert free.status == "free"
    assert free.can_mount is True

    # 1) 在途活跃台账（未移交，含 processing 行）
    book_a = ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
    book_a.restore_rows(
        [ExamResultRow(candidate=_cand(1, "S1", "甲"), status="processing", segment_id="seg_1")],
        run_id="r1",
    )
    reg.register("r1", book_a)

    # 相对路径与软链接等价归一化 -> same_session_in_flight
    rel_dir_a = dir_a / ".." / "exam_r1"
    same_rel = reg.inspect_owner("r1", rel_dir_a)
    assert same_rel.status == "same_session_in_flight"
    assert same_rel.can_mount is False
    assert same_rel.is_in_flight is True
    assert same_rel.has_processing is True
    assert same_rel.is_detached is False

    link_dir_a = tmp_path / "link_exam_r1"
    try:
        link_dir_a.symlink_to(dir_a, target_is_directory=True)
    except OSError:
        link_dir_a = rel_dir_a
    assert reg.inspect_owner("r1", link_dir_a).status == "same_session_in_flight"

    # 同 run_id 不同目录 -> run_id_conflict
    conflict = reg.inspect_owner("r1", dir_b)
    assert conflict.status == "run_id_conflict"
    assert conflict.can_mount is False
    assert conflict.is_conflict is True
    assert conflict.owner_dir == dir_a
    assert conflict.target_dir == dir_b

    # 不同 run_id 但指向同一在途目录 -> same_session_in_flight
    same_dir_diff_id = reg.inspect_owner("r_alias", dir_a)
    assert same_dir_diff_id.status == "same_session_in_flight"
    assert same_dir_diff_id.owner_run_id == "r1"

    # 跨场不同 run_id 不同目录 -> free
    assert reg.inspect_owner("r2", dir_other).status == "free"

    # register/mount 强守卫：同对象幂等；同场新对象或跨目录新对象均抛 ScorebookOwnershipError 且不关闭原台账
    reg.register("r1", book_a)
    same_dir_dup = ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
    diff_dir_dup = ExamScorebook(path=dir_b / "成绩汇总.xlsx", run_dir=dir_b, run_id="r1")
    with pytest.raises(ScorebookOwnershipError) as e_same:
        reg.mount(same_dir_dup, run_id="r1")
    assert e_same.value.ownership.is_in_flight is True
    with pytest.raises(ScorebookOwnershipError) as e_diff:
        reg.register("r1", diff_dir_dup)
    assert e_diff.value.ownership.is_conflict is True
    same_dir_dup.close(flush=False)
    diff_dir_dup.close(flush=False)

    # 2) 完成在先（0 processing 行、未移交）-> 同目录 same_session_idle 允许重开，跨目录仍报 conflict
    book_a.update_row(book_a.rows[0], status="completed", combined_percent=90, combined_score=0.9)
    idle = reg.inspect_owner("r1", dir_a)
    assert idle.status == "same_session_idle"
    assert idle.can_mount is True
    assert idle.has_processing is False
    assert reg.inspect_owner("r1", dir_b).status == "run_id_conflict"

    # 空闲同场允许新台账接管并关闭旧台账；跨目录同号仍拒绝
    diff_dir_dup2 = ExamScorebook(path=dir_b / "成绩汇总.xlsx", run_dir=dir_b, run_id="r1")
    with pytest.raises(ScorebookOwnershipError) as e_idle_conflict:
        reg.register("r1", diff_dir_dup2)
    assert e_idle_conflict.value.ownership.is_conflict is True
    diff_dir_dup2.close(flush=False)

    reopened = ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
    reg.register("r1", reopened)
    assert reg.inspect_owner("r1", dir_a).status == "same_session_idle"
    reg.close_all()


def test_detach_clean_readonly_zero_writes_and_dirty_finished_flushes_once(tmp_path: Path) -> None:
    """干净只读台账 detach 零写盘即注销关闭；已完结脏台账 detach 单次落盘后释放，失败则保留重试。"""
    run_dir = tmp_path / "exam_ro"
    xlsx_path = run_dir / "成绩汇总.xlsx"
    snap_path = run_dir / EXAM_SESSION_FILENAME
    seed = ExamScorebook(path=xlsx_path, run_dir=run_dir, run_id="ro")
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
    reg = ScorebookRegistry()
    reg.mount(loaded.scorebook)
    assert reg.detach(loaded.scorebook) is False
    assert reg.has_run_id("ro") is False
    assert reg.has_detached is False
    assert xlsx_path.stat().st_mtime_ns == xlsx_mtime
    assert snap_path.read_bytes() == snap_bytes

    # 2) 已完结但未落盘脏台账：写盘被锁时 detach 仅调用一次 flush 并保留登记，解锁后 flush_detached 落盘并释放
    locked = [True]

    def gated_write(path: Path, rows: list[ExamResultRow]) -> None:
        if locked[0]:
            raise PermissionError("excel locked")
        write_scorebook_xlsx(path, rows)

    dirty_dir = tmp_path / "exam_dirty_done"
    dirty_book = ExamScorebook(
        path=dirty_dir / "成绩汇总.xlsx",
        run_dir=dirty_dir,
        run_id="dirty_done",
        write_fn=gated_write,
        throttle_s=60.0,
    )
    dirty_book.load_candidates([_cand(1, "S1", "乙")])
    dirty_book.update_row(dirty_book.rows[0], status="completed", combined_percent=94)
    flush_calls = [0]
    orig_dirty_flush = dirty_book.flush

    def spy_dirty_flush(*args: Any, **kwargs: Any) -> None:
        flush_calls[0] += 1
        orig_dirty_flush(*args, **kwargs)

    dirty_book.flush = spy_dirty_flush  # type: ignore[method-assign]
    reg.register("dirty_done", dirty_book)

    assert reg.detach(dirty_book) is True
    assert flush_calls[0] == 1
    dirty_book.flush = orig_dirty_flush  # type: ignore[method-assign]
    assert reg.has_run_id("dirty_done") is True
    assert reg.has_detached is True
    assert reg.inspect_owner("dirty_done", dirty_dir).is_in_flight is True

    locked[0] = False
    assert reg.flush_detached(run_id="dirty_done") == 0
    assert reg.has_run_id("dirty_done") is False
    assert reg.has_detached is False
    assert (dirty_dir / "成绩汇总.xlsx").is_file()


def test_detached_multi_processing_releases_only_after_last_persists_and_retries_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        run_id="multi",
        write_fn=gated_xlsx,
        throttle_s=60.0,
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

    # 仅测试移交阶段单次 flush，随后还原原生 flush 以便校验 is_dirty 语义
    book.flush = spy_flush  # type: ignore[method-assign]
    reg = ScorebookRegistry()
    reg.register("multi", book)
    assert reg.detach(book) is True
    assert flush_count[0] == 1
    book.flush = orig_flush  # type: ignore[method-assign]

    # 第 1 条完成：仍有第 2 条 processing -> 保持移交登记不释放
    assert reg.apply(
        SegmentUpdate("seg_1", "completed", "ok", combined_percent=88, exam_run_id="multi")
    ) == (book, book.rows[0])
    assert reg.has_detached is True
    assert reg.has_processing is True
    assert reg.has_run_id("multi") is True

    # 第 2 条到达时模拟 Excel 锁死 -> 更新内存但落盘失败 -> 严禁释放登记、继续拦截同场重开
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

    # Excel 仍锁死时重试仍保留登记
    assert reg.flush_detached(run_id="multi") == 1
    assert reg.has_run_id("multi") is True

    # Excel 解锁但 exam_session.json 写盘失败 -> 依然保留登记不可释放
    excel_locked[0] = False
    json_locked[0] = True
    assert reg.flush_detached(run_id="multi") == 1
    assert book.write_error and book.write_error.startswith("session_write_failed:")
    assert reg.has_run_id("multi") is True

    # 写盘恢复正常 -> flush_detached 落盘成功、注销并关闭台账
    json_locked[0] = False
    assert reg.flush_detached(run_id="multi") == 0
    assert reg.has_run_id("multi") is False
    assert reg.has_detached is False
    assert reg.inspect_owner("multi", run_dir).status == "free"

    # 重读磁盘验证两条结果均完整落盘
    reloaded = load_exam_session(run_dir)
    assert [r.status for r in reloaded.scorebook.rows] == ["completed", "completed"]
    assert [r.combined_percent for r in reloaded.scorebook.rows] == [88, 96]
    reloaded.scorebook.close(flush=False)


def test_detached_targetless_book_and_narrow_fake_double_release_cleanly(tmp_path: Path) -> None:
    """无落盘目标台账与窄签名桩台账（flush/close 无额外参数）均能正确移交、失败重试与释放。"""
    # 1) 无 path/run_dir 的纯内存台账：末条完成应释放不卡在 is_dirty=True
    mem_book = ExamScorebook(path=None, run_dir=None, run_id="mem_run")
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

    # 2) 窄签名测试替身（同 test_tk_close._Book）：flush 只接 timeout，close 不接参数
    flushes: list[str] = []
    closes: list[str] = []
    fail_flush = [False]

    class _NarrowBook(ExamScorebook):
        def flush(self, *, timeout: float = 5.0) -> None:  # type: ignore[override]
            _ = timeout
            flushes.append("flush")
            if fail_flush[0]:
                raise OSError("narrow flush fail")

        def close(self) -> None:  # type: ignore[override]
            closes.append("close")

    narrow = _NarrowBook(path=tmp_path / "narrow" / "scores.xlsx", run_id="narrow_1")
    narrow.load_candidates([_cand(1, "N1", "窄生")])
    narrow.bind_segment(narrow.rows[0], segment_id="seg_n", segment_dir=None)
    narrow.update_row(narrow.rows[0], status="processing")

    reg.register("narrow_1", narrow)
    assert reg.detach(narrow) is True
    assert flushes == ["flush"]
    assert closes == []

    # 末条更新遇到 flush 异常 -> 保留登记；错误消除后 flush_detached 重试并释放关闭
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
    assert len(flushes) == 3  # detach + failed final apply + successful retry


def test_flush_detached_reaps_already_clean_book_without_extra_write_and_blocks_degraded_error(
    tmp_path: Path,
) -> None:
    """后台线程已写干净时 flush_detached 零额外写盘直接释放；degraded_snapshot 写失败时仍禁止释放。"""
    # 1) 失败后通过手动 flush 恢复干净 -> flush_detached 直接注销关闭，不触发额外写盘
    run_dir = tmp_path / "exam_clean_reap"
    writes = [0]
    fail = [True]

    def gated_write(path: Path, rows: list[ExamResultRow]) -> None:
        writes[0] += 1
        if fail[0]:
            raise PermissionError("locked")
        write_scorebook_xlsx(path, rows)

    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        run_id="clean_reap",
        write_fn=gated_write,
        throttle_s=60.0,
    )
    book.restore_rows(
        [ExamResultRow(candidate=_cand(1, "C1", "丙"), status="processing", segment_id="seg_c")],
        run_id="clean_reap",
    )
    reg = ScorebookRegistry()
    reg.register("clean_reap", book)
    assert reg.detach(book) is True
    reg.apply(
        SegmentUpdate("seg_c", "completed", "ok", combined_percent=91, exam_run_id="clean_reap")
    )
    assert reg.has_detached is True

    # 模拟后台 writer 写盘恢复成功（清空 is_dirty 与 write_error）
    fail[0] = False
    book.flush()
    assert book.is_dirty is False and book.write_error is None
    writes_before_reap = writes[0]

    assert reg.flush_detached(run_id="clean_reap") == 0
    assert writes[0] == writes_before_reap
    assert reg.has_detached is False
    assert reg.has_run_id("clean_reap") is False

    # 2) degraded_snapshot=True 但 Excel 写失败（write_error 非空）-> 绝不提前释放
    deg_dir = tmp_path / "exam_deg_fail"
    deg_fail = [True]

    def deg_write(path: Path, rows: list[ExamResultRow]) -> None:
        if deg_fail[0]:
            raise PermissionError("deg locked")
        write_scorebook_xlsx(path, rows)

    deg_book = ExamScorebook(
        path=deg_dir / "成绩汇总.xlsx",
        run_dir=deg_dir,
        run_id="deg_fail",
        write_fn=deg_write,
        degraded_snapshot=True,
        throttle_s=60.0,
    )
    deg_book.restore_rows(
        [ExamResultRow(candidate=_cand(1, "D1", "丁"), status="processing", segment_id="seg_d")],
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


def test_same_dir_idle_replacement_closes_old_book_across_different_or_empty_run_id(
    tmp_path: Path,
) -> None:
    """[P1-1] 同目录空闲台账在不同 run_id 或空 run_id 重挂载替换时必须移除并关闭旧台账，杜绝双写手。"""
    dir_a = tmp_path / "exam_same_a"
    dir_a.mkdir()
    closed: list[str] = []

    b1 = ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
    b1.restore_rows(
        [ExamResultRow(candidate=_cand(1, "S1", "甲"), status="completed", segment_id="seg_old")],
        run_id="r1",
    )
    orig_b1_close = b1.close
    b1.close = lambda *, flush=True: (
        closed.append(f"b1:{flush}"),
        orig_b1_close(flush=flush),
    )  # type: ignore[method-assign]

    b2 = ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r2")
    b2.restore_rows(
        [ExamResultRow(candidate=_cand(1, "S1", "甲"), status="completed", segment_id="seg_new")],
        run_id="r2",
    )

    reg = ScorebookRegistry()
    reg.register("r1", b1)
    reg.register("r2", b2)
    assert closed == ["b1:False"]
    assert reg.has_run_id("r1") is False
    assert reg.has_run_id("r2") is True
    assert reg.inspect_owner("r2", dir_a).owner_run_id == "r2"
    assert reg.apply(SegmentUpdate("seg_old", "completed", "late", combined_percent=70)) is None

    # 空 run_id 挂载同一非场次 xlsx 文件时，旧空闲台账同样被移除并关闭
    dir_b = tmp_path / "empty_id_dir"
    dir_b.mkdir()
    b3 = ExamScorebook(path=dir_b / "s.xlsx")
    b3.restore_rows(
        [ExamResultRow(candidate=_cand(1, "E1", "空一"), status="completed", segment_id="seg_e1")]
    )
    orig_b3_close = b3.close
    b3.close = lambda *, flush=True: (
        closed.append(f"b3:{flush}"),
        orig_b3_close(flush=flush),
    )  # type: ignore[method-assign]

    b4 = ExamScorebook(path=dir_b / "s.xlsx")
    b4.restore_rows(
        [ExamResultRow(candidate=_cand(1, "E1", "空一"), status="completed", segment_id="seg_e2")]
    )

    reg.mount(b3)
    reg.mount(b4)
    assert closed == ["b1:False", "b3:False"]
    assert reg.apply(SegmentUpdate("seg_e1", "completed", "late", combined_percent=60)) is None
    assert reg.apply(SegmentUpdate("seg_e2", "completed", "ok", combined_percent=95)) == (
        b4,
        b4.rows[0],
    )
    reg.close_all()


def test_detach_returns_ground_truth_false_when_concurrent_release_wins_followup(
    tmp_path: Path,
) -> None:
    """[P1-2] detach 追刷期间若并发流程已释放该台账，detach 必须按实态返回 False 而非反转成 True。"""
    reg = ScorebookRegistry()
    calls = [0]

    class _RaceBook(ExamScorebook):
        def flush(self, *, timeout: float = 5.0) -> None:  # type: ignore[override]
            _ = timeout
            calls[0] += 1
            if calls[0] == 1:
                # 首次移交落盘期间并发完成末行并触发落盘失败，进入 needs_followup 追刷
                self.update_row(self.rows[0], status="completed", combined_percent=93)
                raise OSError("transient error on initial detach flush")
            # 追刷期间并发收尾流程已先一步注销释放该台账
            reg.unregister("race_run", close=False)

        def close(self) -> None:  # type: ignore[override]
            pass

    book = _RaceBook(path=tmp_path / "race" / "scores.xlsx", run_id="race_run")
    book.load_candidates([_cand(1, "R1", "竞态生")])
    book.bind_segment(book.rows[0], segment_id="seg_r", segment_dir=None)
    book.update_row(book.rows[0], status="processing")

    reg.register("race_run", book)
    retained = reg.detach(book)
    assert calls[0] == 2
    assert retained is False
    assert reg.has_detached is False
    assert reg.has_run_id("race_run") is False


def test_by_run_uses_matches_session_dir_and_apply_strips_exam_run_id(tmp_path: Path) -> None:
    """[P2] 同父目录不同独立 xlsx 同号注册报冲突；apply 对带首尾空白的 exam_run_id 正常命中路由并释放。"""
    reg = ScorebookRegistry()
    a_book = ExamScorebook(path=tmp_path / "a.xlsx", run_id="same_id")
    b_book = ExamScorebook(path=tmp_path / "b.xlsx", run_id="same_id")
    reg.register("same_id", a_book)
    with pytest.raises(ScorebookOwnershipError) as exc_info:
        reg.register("same_id", b_book)
    assert exc_info.value.ownership.status == "run_id_conflict"
    b_book.close(flush=False)
    reg.close_all()

    run_dir = tmp_path / "exam_trim"
    trim_book = ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="trim_1")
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
