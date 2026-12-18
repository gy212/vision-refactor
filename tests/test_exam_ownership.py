# -*- coding: utf-8 -*-
"""考试场次身份解析、目录等价键（扩展前缀/inode 别名）与安全无写盘关闭契约测试（Issue #115）。"""

from __future__ import annotations

from collections.abc import Callable, Generator
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSessionIdentity,
    IdleReleaseResult,
    ScorebookOwnership,
    ScorebookOwnershipError,
    ScorebookRegistry,
    close_scorebook_no_flush as top_close_no_flush,
    inspect_exam_session_identity as top_inspect_identity,
    load_exam_session,
    summarize_exam_session,
    write_scorebook_xlsx,
)
from core.workflows.exam import (
    ExamSessionIdentity as ExamPkgIdentity,
    IdleReleaseResult as ExamPkgIdleReleaseResult,
    ScorebookOwnership as ExamPkgOwnership,
    ScorebookOwnershipError as ExamPkgOwnershipError,
    close_scorebook_no_flush as exam_close_no_flush,
    inspect_exam_session_identity as exam_inspect_identity,
)
from core.workflows.exam.ownership import (
    resolve_exam_session_target,
    same_path_identity,
    session_dir_keys,
)
from core.workflows.exam.registry import (
    IdleReleaseResult as RegIdleReleaseResult,
    close_scorebook_no_flush as reg_close_no_flush,
    inspect_exam_session_identity as reg_inspect_identity,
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
            top_close_no_flush(book)
        assert _writer_thread_idents() - before == set()


def test_identity_and_ownership_exports_and_zero_scorebook_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """所有新公开符号三处同源导出；inspect_exam_session_identity 绝不构造 ExamScorebook。"""
    assert top_inspect_identity is exam_inspect_identity is reg_inspect_identity
    assert top_close_no_flush is exam_close_no_flush is reg_close_no_flush
    assert ExamSessionIdentity is ExamPkgIdentity
    assert IdleReleaseResult is ExamPkgIdleReleaseResult is RegIdleReleaseResult
    assert ScorebookOwnership is ExamPkgOwnership
    assert ScorebookOwnershipError is ExamPkgOwnershipError

    created: list[Any] = []
    monkeypatch.setattr(ExamScorebook, "__init__", lambda *_a, **_k: created.append(True))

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

    missing = tmp_path / "exam_absent"
    assert top_inspect_identity(missing) == ExamSessionIdentity("absent", missing)
    assert created == []


@pytest.mark.parametrize(
    ("folder", "raw_payload", "expected_run_id"),
    [
        (
            "exam_20261201_090000",
            {"schemaVersion": 1, "run_id": "20261201_090000"},
            "20261201_090000",
        ),
        ("exam_p07", {"schemaVersion": 1, "run_id": "exam_p07"}, "exam_p07"),
        ("exam_copied", {"schemaVersion": 1, "run_id": "orig_run_99"}, "orig_run_99"),
        ("exam_padded", {"schemaVersion": 1, "run_id": "  trimmed_id  "}, "trimmed_id"),
        ("exam_blank", {"schemaVersion": 1, "run_id": "   "}, "blank"),
        ("exam_bool_t", {"schemaVersion": 1, "run_id": True}, "bool_t"),
        ("exam_bool_f", {"schemaVersion": 1, "run_id": False}, "bool_f"),
        ("exam_int", {"schemaVersion": 1, "run_id": 12345}, "int"),
        ("exam_list", {"schemaVersion": 1, "run_id": ["bad"]}, "list"),
        ("exam_corrupt", "{broken json", "corrupt"),
        ("exam_top_list", '["not", "dict"]', "top_list"),
        ("exam_bom", "\ufeff" + json.dumps({"schemaVersion": 1, "run_id": "bom_id"}), "bom_id"),
    ],
)
def test_inspect_identity_matches_load_and_summarize_exam_session_ssot(
    tmp_path: Path,
    folder: str,
    raw_payload: Any,
    expected_run_id: str,
) -> None:
    """inspect_exam_session_identity / load_exam_session / summarize_exam_session 对各种 run_id 变体严格同源一致。"""
    run_dir = tmp_path / folder
    run_dir.mkdir()
    snap = run_dir / EXAM_SESSION_FILENAME
    if isinstance(raw_payload, str):
        snap.write_text(raw_payload, encoding="utf-8")
    else:
        snap.write_text(json.dumps(raw_payload, ensure_ascii=False), encoding="utf-8")

    for target in (run_dir, snap, run_dir / "成绩汇总.xlsx"):
        ident = top_inspect_identity(target)
        loaded = load_exam_session(target)
        try:
            assert ident.run_id == expected_run_id
            assert loaded.run_id == expected_run_id
            assert ident.run_dir == loaded.run_dir == run_dir
        finally:
            top_close_no_flush(loaded.scorebook)

    summary = summarize_exam_session(run_dir)
    assert summary.run_id == expected_run_id


def test_resolve_exam_session_target_handles_is_file_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """目标路径 is_file() 触发 OSError 时安全降级而不崩溃。"""
    bad = tmp_path / "exam_oserror"

    def boom_is_file(_self: Path) -> bool:
        raise OSError("invalid filename")

    monkeypatch.setattr(Path, "is_file", boom_is_file)
    run_dir, session_file = resolve_exam_session_target(bad)
    assert run_dir == bad
    assert session_file == bad / EXAM_SESSION_FILENAME


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path namespace contract")
@pytest.mark.parametrize(
    ("extended", "normal"),
    [
        (r"\\?\C:\recordings\exam_r1", r"C:\recordings\exam_r1"),
        (r"\\?\unc\server\share\exam_r1", r"\\server\share\exam_r1"),
    ],
)
def test_windows_extended_path_prefixes_match_via_l1_directory_keys(
    extended: str, normal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows 扩展路径前缀（\\\\?\\ 与 \\\\?\\UNC\\）经 L1 directory_keys 判定等价（隔离网络 UNC 解析）。"""
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: self)

    def offline_stat(_self: Path, *_args: Any, **_kwargs: Any) -> Any:
        raise OSError("offline path")

    monkeypatch.setattr(Path, "stat", offline_stat)
    assert same_path_identity(extended, normal) is True
    assert bool(session_dir_keys(extended) & session_dir_keys(normal)) is True


def test_inode_alias_and_trailing_space_directory_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不同文本路径共享 (st_dev, st_ino) 别名时判定为同场；非空路径尾随空格不被 strip 篡改。"""
    dir_real = tmp_path / "real_mount" / "exam_alias"
    dir_alias = tmp_path / "bind_mount" / "exam_alias"
    dir_real.mkdir(parents=True)
    dir_alias.mkdir(parents=True)

    # 模拟两个不同文本路径映射到同一 (st_dev, st_ino)（经由标准库 Path.stat，零私有钩子）
    fake_stat = SimpleNamespace(st_dev=99, st_ino=7777)
    orig_stat = Path.stat
    alias_targets = {dir_real.resolve(), dir_alias.resolve()}

    def alias_stat(self: Path, *args: Any, **kwargs: Any):
        if self in alias_targets:
            return fake_stat
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", alias_stat)

    reg = ScorebookRegistry()
    book = ExamScorebook(path=dir_real / "成绩汇总.xlsx", run_dir=dir_real, run_id="alias_1")
    try:
        book.restore_rows(
            [
                ExamResultRow(
                    candidate=_cand(1, "A1", "别名生"), status="processing", segment_id="s1"
                )
            ],
            run_id="alias_1",
        )
        reg.register("alias_1", book)
        own = reg.inspect_owner("alias_1", dir_alias)
        assert own.status == "same_session_in_flight"
        assert own.is_in_flight is True
        assert reg.inspect_owner("other_id", dir_alias).status == "same_session_in_flight"
    finally:
        reg.close_all()

    # 跨平台前导空格目录名（NTFS 与 POSIX 均合法）及 POSIX 尾随空格目录名不可被 strip 误合并
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    dir_plain = Path("exam_space")
    dir_leading = Path(" exam_space")
    dir_plain.mkdir()
    dir_leading.mkdir()
    assert same_path_identity(dir_plain, dir_leading) is False
    assert session_dir_keys("   ") == frozenset()

    book_plain = ExamScorebook(path=dir_plain / "成绩汇总.xlsx", run_dir=dir_plain, run_id="sp1")
    try:
        reg.register("sp1", book_plain)
        assert reg.inspect_owner("sp1", dir_leading).status == "run_id_conflict"
        assert reg.inspect_owner("sp1", dir_plain).status == "same_session_idle"
        if os.name != "nt":
            dir_trailing = Path("exam_space ")
            dir_trailing.mkdir()
            assert same_path_identity(dir_plain, dir_trailing) is False
            assert reg.inspect_owner("sp1", dir_trailing).status == "run_id_conflict"
    finally:
        reg.close_all()


def test_close_scorebook_no_flush_inspects_signature_without_fallback_to_flush_true() -> None:
    """close_scorebook_no_flush 按签名选择 close(flush=False)/close()，内部 TypeError 绝不回退刷盘。"""
    calls: list[str] = []

    class _WithFlushArg:
        def close(self, *, flush: bool = True) -> None:
            calls.append(f"flush={flush}")

    class _WithVarKw:
        def close(self, **kwargs: Any) -> None:
            calls.append(f"kw={kwargs.get('flush')}")

    class _NoFlushArg:
        def close(self) -> None:
            calls.append("no_arg")

    class _InternalTypeError:
        def close(self, *, flush: bool = True) -> None:
            calls.append(f"err_flush={flush}")
            raise TypeError("internal bug inside close")

    top_close_no_flush(_WithFlushArg())
    top_close_no_flush(_WithVarKw())
    top_close_no_flush(_NoFlushArg())
    top_close_no_flush(_InternalTypeError())
    top_close_no_flush(None)

    assert calls == ["flush=False", "kw=False", "no_arg", "err_flush=False"]


def test_inspect_owner_and_register_guards_distinguish_inflight_idle_and_dir_conflict(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """按 (run_id, 目录身份键) 精确区分 free/same_session_idle/same_session_in_flight/run_id_conflict。"""
    dir_a = tmp_path / "rec_a" / "exam_r1"
    dir_b = tmp_path / "rec_b" / "exam_r1"
    dir_other = tmp_path / "rec_a" / "exam_r2"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    dir_other.mkdir(parents=True)

    reg = ScorebookRegistry()
    try:
        free = reg.inspect_owner("r1", dir_a)
        assert free.status == "free"
        assert free.can_mount is True

        book_a = tracked_books(
            ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
        )
        book_a.restore_rows(
            [
                ExamResultRow(
                    candidate=_cand(1, "S1", "甲"), status="processing", segment_id="seg_1"
                )
            ],
            run_id="r1",
        )
        reg.register("r1", book_a)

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

        conflict = reg.inspect_owner("r1", dir_b)
        assert conflict.status == "run_id_conflict"
        assert conflict.can_mount is False
        assert conflict.is_conflict is True
        assert conflict.owner_dir == dir_a
        assert conflict.target_dir == dir_b

        same_dir_diff_id = reg.inspect_owner("r_alias", dir_a)
        assert same_dir_diff_id.status == "same_session_in_flight"
        assert same_dir_diff_id.owner_run_id == "r1"

        assert reg.inspect_owner("r2", dir_other).status == "free"

        reg.register("r1", book_a)
        same_dir_dup = tracked_books(
            ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
        )
        diff_dir_dup = tracked_books(
            ExamScorebook(path=dir_b / "成绩汇总.xlsx", run_dir=dir_b, run_id="r1")
        )
        with pytest.raises(ScorebookOwnershipError) as e_same:
            reg.mount(same_dir_dup, run_id="r1")
        assert e_same.value.ownership.is_in_flight is True
        with pytest.raises(ScorebookOwnershipError) as e_diff:
            reg.register("r1", diff_dir_dup)
        assert e_diff.value.ownership.is_conflict is True

        book_a.update_row(
            book_a.rows[0], status="completed", combined_percent=90, combined_score=0.9
        )
        idle = reg.inspect_owner("r1", dir_a)
        assert idle.status == "same_session_idle"
        assert idle.can_mount is True
        assert idle.has_processing is False
        assert reg.inspect_owner("r1", dir_b).status == "run_id_conflict"

        diff_dir_dup2 = tracked_books(
            ExamScorebook(path=dir_b / "成绩汇总.xlsx", run_dir=dir_b, run_id="r1")
        )
        with pytest.raises(ScorebookOwnershipError) as e_idle_conflict:
            reg.register("r1", diff_dir_dup2)
        assert e_idle_conflict.value.ownership.is_conflict is True

        reopened = tracked_books(
            ExamScorebook(path=dir_a / "成绩汇总.xlsx", run_dir=dir_a, run_id="r1")
        )
        reg.register("r1", reopened)
        assert reg.inspect_owner("r1", dir_a).status == "same_session_idle"
    finally:
        reg.close_all()


def test_release_idle_owner_handles_matching_ids_aliases_clean_dirty_and_failure_restore(
    tmp_path: Path, tracked_books: Callable[[Any], Any]
) -> None:
    """[P1-1/P2-5] release_idle_owner 覆盖 free/在途/冲突/同号异号空号/软链接别名/干净零写/脏成功/失败保活。"""
    before_writers = _writer_thread_idents()
    reg = ScorebookRegistry()
    try:
        dir_free = tmp_path / "exam_free"
        res_free = reg.release_idle_owner("free_id", dir_free)
        assert res_free.released is True
        assert res_free.released_books == ()
        assert res_free.blocked_ownership is None

        dir_busy = tmp_path / "exam_busy"
        dir_conflict = tmp_path / "other_parent" / "exam_busy"
        dir_busy.mkdir(parents=True)
        dir_conflict.mkdir(parents=True)
        busy_book = tracked_books(
            ExamScorebook(path=dir_busy / "成绩汇总.xlsx", run_dir=dir_busy, run_id="busy_1")
        )
        busy_book.restore_rows(
            [ExamResultRow(candidate=_cand(1, "B1", "忙生"), status="processing", segment_id="sb")],
            run_id="busy_1",
        )
        reg.register("busy_1", busy_book)
        res_busy = reg.release_idle_owner("busy_1", dir_busy)
        assert res_busy.released is False
        assert res_busy.blocked_ownership is not None
        assert res_busy.blocked_ownership.is_in_flight is True
        res_conf = reg.release_idle_owner("busy_1", dir_conflict)
        assert res_conf.released is False
        assert res_conf.blocked_ownership is not None
        assert res_conf.blocked_ownership.is_conflict is True
        reg.unregister("busy_1", close=True)

        dir_clean = tmp_path / "exam_clean_idle"
        seed = tracked_books(
            ExamScorebook(path=dir_clean / "成绩汇总.xlsx", run_dir=dir_clean, run_id="clean_1")
        )
        seed.load_candidates([_cand(1, "C1", "净生")])
        seed.update_row(seed.rows[0], status="completed", combined_percent=86)
        seed.flush()
        seed.close()
        snap = dir_clean / EXAM_SESSION_FILENAME
        snap_before = snap.read_bytes()

        link_clean = tmp_path / "link_clean_idle"
        try:
            link_clean.symlink_to(dir_clean, target_is_directory=True)
        except OSError:
            link_clean = dir_clean / ".." / "exam_clean_idle"

        for mount_run_id, query_run_id, query_dir in (
            ("clean_1", "clean_1", link_clean),
            ("clean_old", "clean_new", dir_clean),
            ("", "any_id", dir_clean),
        ):
            loaded = load_exam_session(dir_clean)
            tracked_books(loaded.scorebook)
            if mount_run_id:
                reg.register(mount_run_id, loaded.scorebook)
            else:
                loaded.scorebook.run_id = ""
                reg.register("", loaded.scorebook)
            before_seen: list[Any] = []
            res = reg.release_idle_owner(query_run_id, query_dir, before_release=before_seen.append)
            assert res.released is True
            assert res.released_books == (loaded.scorebook,)
            assert res.blocked_ownership is None
            assert before_seen == [loaded.scorebook]
            assert reg.inspect_owner(query_run_id, dir_clean).status == "free"
        assert snap.read_bytes() == snap_before

        locked = [True]

        def gated_xlsx(path: Path, rows: list[ExamResultRow]) -> None:
            if locked[0]:
                raise PermissionError("locked by excel")
            write_scorebook_xlsx(path, rows)

        dir_dirty = tmp_path / "exam_idle_dirty"
        dirty = tracked_books(
            ExamScorebook(
                path=dir_dirty / "成绩汇总.xlsx",
                run_dir=dir_dirty,
                run_id="idle_dirty",
                write_fn=gated_xlsx,
                throttle_s=60.0,
            )
        )
        dirty.load_candidates([_cand(1, "D1", "脏生")])
        dirty.update_row(dirty.rows[0], status="completed", combined_percent=91)
        reg.register("idle_dirty", dirty)

        # keep_mounted_on_failure=dirty：落盘失败保留挂载态（绝不滞留 _detached）
        res_keep = reg.release_idle_owner("idle_dirty", dir_dirty, keep_mounted_on_failure=dirty)
        assert res_keep.released is False
        assert res_keep.released_books == ()
        assert res_keep.blocked_ownership is not None
        assert res_keep.blocked_ownership.status == "same_session_in_flight"
        assert res_keep.blocked_ownership.write_error and (
            res_keep.blocked_ownership.write_error.startswith("scorebook_locked:")
        )
        assert reg.has_run_id("idle_dirty") is True
        assert reg.has_detached is False

        # keep_mounted_on_failure=None：落盘失败转入 _detached 以便 flush_detached 重试
        res_det = reg.release_idle_owner("idle_dirty", dir_dirty)
        assert res_det.released is False
        assert reg.has_detached is True
        locked[0] = False
        assert reg.flush_detached(run_id="idle_dirty") == 0
        assert reg.has_run_id("idle_dirty") is False
        assert reg.has_detached is False

        reloaded = load_exam_session(dir_dirty)
        try:
            assert reloaded.scorebook.rows[0].combined_percent == 91
        finally:
            reloaded.scorebook.close(flush=False)
    finally:
        reg.close_all()
    assert _writer_thread_idents() - before_writers == set()
